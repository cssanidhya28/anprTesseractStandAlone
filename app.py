"""
app.py - Gradio web interface for Indian ANPR System

Run with:
    python app.py
"""

import cv2
import gradio as gr

from config import DB_PATH
from database import init_db, fetch_recent
from ml_model import load_model
from detection import detect_and_ocr, process_video

# ─── Initialise ───────────────────────────────────────────────────────────────
init_db()
model = load_model()


# ─── Gradio Callbacks ─────────────────────────────────────────────────────────

def _detect_image(image):
    """Called by the Image Upload tab."""
    return detect_and_ocr(model, image, source="image")


def _process_video_upload(video_path):
    """Called by the Video Upload tab."""
    return process_video(model, video_path, source="video", flip=False)


def _process_webcam_recording(video_path):
    """Called by the Record & Process tab."""
    return process_video(model, video_path, source="webcam", flip=True)


def _live_webcam_frame(frame):
    """Called on every streaming frame in the Live Detection tab."""
    if frame is None:
        return None, "No frame"
    flipped = cv2.flip(frame, 1)
    return detect_and_ocr(model, flipped, source="live_webcam")


def _capture_and_detect(frame):
    """Called by the Webcam Capture tab's button."""
    if frame is None:
        return None, None, "No image captured"
    flipped          = cv2.flip(frame, 1)
    processed, info  = detect_and_ocr(model, flipped, source="webcam_capture")
    return flipped, processed, info


def _show_db():
    """Render database contents as an HTML table."""
    rows = fetch_recent(100)

    if not rows:
        return ("<p style='text-align:center;color:gray;'>"
                "No plates detected yet. Upload an image or video to start.</p>")

    html = f"""
    <style>
        table {{width:100%;border-collapse:collapse;font-family:Arial;font-size:14px;margin-top:10px;}}
        th    {{background:#222;color:#fff;padding:12px;position:sticky;top:0;}}
        td    {{padding:10px;text-align:center;border-bottom:1px solid #ddd;}}
        tr:hover            {{background:#f5f5f5;}}
        tr:nth-child(even)  {{background:#fafafa;}}
        .stats {{background:#f0f0f0;padding:10px;margin-bottom:10px;border-radius:5px;}}
    </style>
    <div class="stats"><strong>Total records shown:</strong> {len(rows)}</div>
    <table>
        <tr>
            <th>ID</th><th>Plate Number</th>
            <th>Confidence</th><th>Timestamp</th><th>Source</th>
        </tr>
    """
    for r in rows:
        html += (
            f"<tr>"
            f"<td>{r['id']}</td>"
            f"<td><strong>{r['plate_text'] or 'UNREADABLE'}</strong></td>"
            f"<td>{r['confidence']:.3f}</td>"
            f"<td>{r['timestamp']}</td>"
            f"<td>{r['image_name'] or 'image'}</td>"
            f"</tr>"
        )
    html += "</table>"
    return html


# ─── UI ───────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Indian ANPR System") as demo:
    gr.Markdown("# 🚗 Indian Licence Plate Recognition System")
    gr.Markdown(
        "Supports **standard** (DL 01 AB 1234) and **BH series** (21 BH 1234 PA) plates. "
        f"Detections are saved locally to `{DB_PATH}`"
    )

    with gr.Tabs():

        # ── Image Upload ──────────────────────────────────────────────────────
        with gr.Tab("📷 Image Upload"):
            gr.Markdown("Upload a vehicle image with a visible licence plate.")
            with gr.Row():
                inp_img = gr.Image(type="numpy", label="Upload Image")
                out_img = gr.Image(label="Detection Result")
            info_img = gr.HTML()
            inp_img.change(_detect_image,
                           inputs=[inp_img],
                           outputs=[out_img, info_img])

        # ── Video Upload ──────────────────────────────────────────────────────
        with gr.Tab("🎬 Video Upload"):
            gr.Markdown("Upload a video. Detection runs on every 10th frame.")
            with gr.Row():
                inp_vid = gr.Video(label="Upload Video", sources=["upload"])
                out_vid = gr.Video(label="Processed Video")
            info_vid = gr.HTML()
            inp_vid.change(_process_video_upload,
                           inputs=[inp_vid],
                           outputs=[out_vid, info_vid])

        # ── Webcam Record & Process ───────────────────────────────────────────
        with gr.Tab("📹 Record & Process"):
            gr.Markdown("Record from your webcam, then processing starts automatically.")
            with gr.Row():
                inp_cam = gr.Video(label="Record from Webcam",
                                   sources=["webcam"], include_audio=False)
                out_cam = gr.Video(label="Processed Video")
            info_cam = gr.HTML()
            inp_cam.change(_process_webcam_recording,
                           inputs=[inp_cam],
                           outputs=[out_cam, info_cam])

        # ── Webcam Capture ────────────────────────────────────────────────────
        with gr.Tab("📸 Webcam Capture"):
            gr.Markdown("Capture a single frame and run detection.")
            with gr.Row():
                with gr.Column():
                    wc_input = gr.Image(sources=["webcam"], type="numpy",
                                        label="Live Webcam")
                    cap_btn  = gr.Button("Capture & Detect", variant="primary")
                with gr.Column():
                    wc_captured  = gr.Image(label="Captured Frame")
                    wc_processed = gr.Image(label="Detection Result")
            cap_info = gr.HTML()
            cap_btn.click(_capture_and_detect,
                          inputs=[wc_input],
                          outputs=[wc_captured, wc_processed, cap_info])

        # ── Live Detection ────────────────────────────────────────────────────
        with gr.Tab("🔴 Live Detection"):
            gr.Markdown("**Real-time** detection — results are saved as detected.")
            gr.Markdown("Hold the plate steady for 2–3 seconds for best accuracy.")
            with gr.Row():
                live_in  = gr.Image(sources=["webcam"], type="numpy",
                                    label="Live Feed", streaming=True)
                live_out = gr.Image(label="Annotated Feed", streaming=True)
            live_info = gr.HTML()
            live_in.stream(_live_webcam_frame,
                           inputs=[live_in],
                           outputs=[live_out, live_info],
                           show_progress="hidden")

        # ── Database ──────────────────────────────────────────────────────────
        with gr.Tab("🗄️ Database"):
            gr.Markdown(f"All detections stored in: `{DB_PATH}`")
            db_html   = gr.HTML()
            refresh   = gr.Button("🔄 Refresh", variant="primary")
            refresh.click(_show_db, outputs=db_html)

    # Load DB view on startup
    demo.load(_show_db, outputs=db_html)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",   # accessible on LAN
        server_port=7860,
        share=False,             # set True to get a public Gradio link
        debug=True,
    )
