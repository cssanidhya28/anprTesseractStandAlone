"""
detection.py - YOLO inference pipeline for Indian ANPR System

Wraps model inference, crops licence-plate regions,
calls OCR, draws bounding boxes, and persists results.
"""

import cv2
import numpy as np

from config import DETECTION_CONF, MIN_PLATE_W, MIN_PLATE_H, PLATE_CROP_PAD
from ocr import ocr_plate
from database import save_plate

# Model is loaded once externally and passed in to avoid circular imports.


# ─── Helpers ──────────────────────────────────────────────────────────────────

_READABLE_STATUSES = {"UNREADABLE", "EMPTY", "OCR_ERROR"}

_FONT      = cv2.FONT_HERSHEY_DUPLEX
_FONT_SCALE= 0.7
_THICKNESS = 2


def _draw_label(frame: np.ndarray, text: str, x1: int, y1: int,
                color: tuple) -> None:
    label_size, _ = cv2.getTextSize(text, _FONT, _FONT_SCALE, _THICKNESS)
    lw, lh = label_size
    cv2.rectangle(frame,
                  (x1, y1 - lh - 10),
                  (x1 + lw, y1),
                  color, -1)
    cv2.putText(frame, text, (x1, y1 - 5),
                _FONT, _FONT_SCALE, (255, 255, 255), _THICKNESS)


# ─── Core Detection ───────────────────────────────────────────────────────────

def detect_and_ocr(model, image: np.ndarray, source: str = "image"):
    """
    Run YOLO detection + OCR on a single frame (NumPy array, RGB).

    Returns
    -------
    annotated : np.ndarray   RGB annotated image
    info      : str          Human-readable summary string
    """
    if image is None:
        return None, "No image provided"

    try:
        # Normalise to BGR for YOLO + OpenCV
        if image.ndim == 2:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif image.shape[2] == 3:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = image

        results    = model(img_bgr, conf=DETECTION_CONF, verbose=False)[0]
        annotated  = img_bgr.copy()
        found      = []
        saved_count = 0

        if results.boxes is None or len(results.boxes) == 0:
            return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "No licence plate detected"

        h_img, w_img = img_bgr.shape[:2]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf)

            # Padded crop
            cx1 = max(0, x1 - PLATE_CROP_PAD)
            cy1 = max(0, y1 - PLATE_CROP_PAD)
            cx2 = min(w_img, x2 + PLATE_CROP_PAD)
            cy2 = min(h_img, y2 + PLATE_CROP_PAD)
            crop = img_bgr[cy1:cy2, cx1:cx2]

            if crop.shape[0] < MIN_PLATE_H or crop.shape[1] < MIN_PLATE_W:
                continue

            text  = ocr_plate(crop)
            color = (0, 255, 0) if text not in _READABLE_STATUSES else (0, 0, 255)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            _draw_label(annotated, f"{text} ({conf:.2f})", x1, y1, color)
            found.append(f"{text} ({conf:.2f})")

            # Persist valid detections
            clean = text.replace(" ", "")
            if text not in _READABLE_STATUSES and len(clean) >= 6:
                if save_plate(text, conf, source):
                    saved_count += 1
                    print(f"[SAVED] {text}  conf={conf:.2f}  source={source}")

        if saved_count:
            print(f"[detect_and_ocr] Saved {saved_count} plate(s) from {source}")

        info = "Detected: " + " | ".join(found) if found else "No valid plate"
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), info

    except Exception as e:
        import traceback; traceback.print_exc()
        return image, f"Error: {e}"


# ─── Video Processing ─────────────────────────────────────────────────────────

def process_video(model, video_path: str, source: str = "video",
                  flip: bool = False):
    """
    Process a video file: run detection on every Nth frame,
    write an annotated output video to /tmp, return (out_path, summary).
    """
    from config import VIDEO_FRAMES_PER_SEC_TO_PROCESS, VIDEO_OUTPUT_PATH

    if video_path is None:
        return None, "No video provided"

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "Cannot open video"

        fps          = cap.get(cv2.CAP_PROP_FPS) or 30
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_skip   = max(1, int(fps / VIDEO_FRAMES_PER_SEC_TO_PROCESS))

        out = cv2.VideoWriter(VIDEO_OUTPUT_PATH,
                              cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        frame_count = processed_count = 0
        print(f"Video: {total_frames} frames @ {fps:.1f} fps  |  "
              f"Processing 1 in every {frame_skip} frames")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if flip:
                frame = cv2.flip(frame, 1)

            if frame_count % frame_skip == 0:
                frame_rgb           = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                processed_rgb, _    = detect_and_ocr(model, frame_rgb, source=source)
                out.write(cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR))
                processed_count += 1

                if processed_count % 10 == 0:
                    print(f"  … {processed_count} frames analysed "
                          f"({frame_count}/{total_frames})")
            else:
                out.write(frame)

        cap.release()
        out.release()
        print(f"Video processing done: {processed_count}/{frame_count} frames analysed")
        return VIDEO_OUTPUT_PATH, (
            f"Done! Analysed {processed_count} frames. "
            f"Results saved to plates.db"
        )

    except Exception as e:
        import traceback; traceback.print_exc()
        return None, f"Error: {e}"
