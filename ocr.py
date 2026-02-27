"""
ocr.py - License plate OCR for Indian ANPR System

Handles:
  - Image enhancement (grayscale, bilateral filter, resize)
  - Deskewing
  - Multi-strategy Tesseract OCR
  - Indian plate format validation (standard + BH series)
  - Character-level OCR error correction
  - Candidate scoring and selection
  - Output formatting
"""

import re
import cv2
import numpy as np
import pytesseract

from config import OCR_TARGET_HEIGHT, OCR_PSM_MODES


# ─── Image Enhancement ────────────────────────────────────────────────────────

def deskew_image(image: np.ndarray) -> np.ndarray:
    """Rotate image to correct skew, improving OCR accuracy."""
    coords = np.column_stack(np.where(image > 0))
    if len(coords) == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    h, w  = image.shape[:2]
    M     = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def enhance_plate_image(img: np.ndarray):
    """
    Convert plate crop to a clean grayscale image suitable for OCR.
    Returns None on failure.
    """
    if img is None or img.size == 0:
        return None
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if h < OCR_TARGET_HEIGHT:
            scale = OCR_TARGET_HEIGHT / h
            gray  = cv2.resize(gray, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        return gray
    except Exception as e:
        print(f"[enhance_plate_image] {e}")
        return None


def _build_preprocessed_images(enhanced: np.ndarray):
    """Yield (name, binary_image) pairs using several thresholding strategies."""
    # Otsu
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield "otsu",     otsu
    yield "otsu_inv", cv2.bitwise_not(otsu)

    # Adaptive
    adaptive = cv2.adaptiveThreshold(enhanced, 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)
    yield "adaptive",     adaptive
    yield "adaptive_inv", cv2.bitwise_not(adaptive)

    # Fixed thresholds
    for val in [100, 130, 160, 190]:
        _, binary = cv2.threshold(enhanced, val, 255, cv2.THRESH_BINARY)
        yield f"binary_{val}",     binary
        yield f"binary_inv_{val}", cv2.bitwise_not(binary)


# ─── Validation ───────────────────────────────────────────────────────────────

_PLATE_PATTERNS = [
    r'^[A-Z]{2}\d{2}[A-HJ-NP-Z]{1}\d{1,4}$',
    r'^[A-Z]{2}\d{2}[A-HJ-NP-Z]{2}\d{1,4}$',
    r'^[A-Z]{2}\d{2}[A-HJ-NP-Z]{3}\d{1,4}$',
    r'^\d{2}BH\d{4}[A-HJ-NP-Z]{1}$',
    r'^\d{2}BH\d{4}[A-HJ-NP-Z]{2}$',
]
_COMPILED_PATTERNS = [re.compile(p) for p in _PLATE_PATTERNS]


def validate_indian_plate(text: str) -> bool:
    """Return True if text matches a known Indian licence-plate format."""
    if not text or len(text) < 6:
        return False
    clean = text.replace(" ", "").upper()
    return any(p.match(clean) for p in _COMPILED_PATTERNS)


# ─── Character Correction ─────────────────────────────────────────────────────

_L2D = {"O": "0", "Q": "0", "D": "0", "U": "0",
        "I": "1", "l": "1", "|": "1",
        "Z": "2", "z": "2",
        "S": "5", "s": "5",
        "G": "6", "g": "6",
        "T": "7", "t": "7",
        "B": "8", "b": "8"}

_D2L = {"0": "O", "1": "I", "2": "Z",
        "3": "B", "5": "S", "6": "G", "8": "B"}


def correct_ocr_character(char: str, position: int, context: str) -> str:
    """
    Apply position-aware OCR character correction.

    Standard format  : AA ## AA ####
    BH series format : ## BH #### AA
    """
    is_bh = "BH" in context or (len(context) >= 2 and context[:2].isdigit())

    if is_bh:
        if position < 2:                        # year → digits
            return _L2D.get(char, char)
        elif position < 4:                      # "BH" literal
            if char in ("8", "3"):  return "B"
            if char in ("4", "H"):  return "H"
            return char
        elif position < 8:                      # unique number → digits
            return _L2D.get(char, char)
        else:                                   # category letters
            if char in ("0", "1"):
                return _D2L.get(char, char)
            if char == "I":  return "J"
            if char == "O":  return "P"
            return char
    else:
        if position < 2:                        # state code → letters
            return _D2L.get(char, char) if char.isdigit() else char
        elif position < 4:                      # RTO code → digits
            return _L2D.get(char, char)
        elif position < 7:                      # series code → letters, no I/O
            corrected = _D2L.get(char, char) if char.isdigit() else char
            if corrected == "I":  return "J"
            if corrected == "O":  return "P"
            return corrected
        else:                                   # unique number → digits
            return _L2D.get(char, char)

    return char


# ─── Text Extraction ──────────────────────────────────────────────────────────

def extract_and_correct_text(raw_text: str) -> list[str]:
    """
    Parse raw Tesseract output, attempt character-level correction,
    and return a de-duplicated list of valid plate candidates.
    """
    if not raw_text:
        return []

    text = re.sub(r"[^A-Z0-9]", "", raw_text.upper().strip())
    if len(text) < 6:
        return []

    candidates = []

    def _apply_and_validate(substring: str) -> str | None:
        is_bh  = "BH" in substring or (len(substring) >= 4 and substring[2:4] == "BH")
        corrected = "".join(correct_ocr_character(c, i, substring) for i, c in enumerate(substring))
        return corrected if validate_indian_plate(corrected) else None

    # BH series search
    for m in re.finditer(r"\d{2}BH\d{4}[A-Z]{1,2}", text):
        result = _apply_and_validate(m.group())
        if result:
            candidates.append(result)

    # Standard format search
    for m in re.finditer(r"[A-Z]{2}\d{2}[A-Z]{1,3}\d{1,4}", text):
        result = _apply_and_validate(m.group())
        if result:
            candidates.append(result)

    # Sliding window
    for start in range(len(text)):
        for length in range(7, 13):
            end = start + length
            if end > len(text):
                break
            result = _apply_and_validate(text[start:end])
            if result:
                candidates.append(result)

    # De-duplicate while preserving order
    seen, unique = set(), []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


# ─── Scoring ──────────────────────────────────────────────────────────────────

def _score_candidate(candidate: str) -> int:
    score = 0
    clean = candidate.replace(" ", "")

    if validate_indian_plate(candidate):
        score += 200

    is_bh = "BH" in clean and len(clean) >= 4 and clean[2:4] == "BH"
    ideal = {10: 100, 9: 95, 11: 80} if is_bh else {10: 100, 11: 95, 9: 90}
    score += ideal.get(len(clean), 0)

    if re.match(r"^[A-Z]{2}\d{2}[A-HJ-NP-Z]{1,3}\d{1,4}$", clean):
        score += 80
    elif re.match(r"^\d{2}BH\d{4}[A-HJ-NP-Z]{1,2}$", clean):
        score += 85

    series_part = clean[8:] if is_bh else clean[4:7]
    if "I" not in series_part and "O" not in series_part:
        score += 50

    return score


# ─── Formatting ───────────────────────────────────────────────────────────────

def format_plate_number(plate_text: str) -> str:
    """Add human-readable spaces to a plate string."""
    clean = plate_text.replace(" ", "").upper()

    if "BH" in clean and len(clean) >= 4 and clean[2:4] == "BH":
        year     = clean[:2]
        number   = clean[4:8]
        category = clean[8:]
        return f"{year} BH {number} {category}"

    state = clean[:2]
    rto   = clean[2:4]

    series_end = 4
    for i in range(4, len(clean)):
        if clean[i].isdigit():
            series_end = i
            break

    series = clean[4:series_end]
    number = clean[series_end:]
    return f"{state} {rto} {series} {number}"


# ─── Main OCR Entry-Point ─────────────────────────────────────────────────────

def ocr_plate(img: np.ndarray) -> str:
    """
    Given a BGR crop of a licence plate, return the best recognised
    plate string, or one of:  "EMPTY"  "UNREADABLE"  "OCR_ERROR"
    """
    if img is None or img.size == 0:
        return "EMPTY"

    try:
        enhanced = enhance_plate_image(img)
        if enhanced is None:
            return "EMPTY"

        all_ocr_results = []
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

        for _name, processed in _build_preprocessed_images(enhanced):
            try:
                deskewed = deskew_image(processed)
            except Exception:
                deskewed = processed

            cleaned = cv2.morphologyEx(deskewed, cv2.MORPH_CLOSE, kernel, iterations=1)

            for psm in OCR_PSM_MODES:
                text = pytesseract.image_to_string(
                    cleaned, config=f"--oem 3 --psm {psm}"
                ).strip()
                if text and len(text) >= 4:
                    all_ocr_results.append(text)

        all_candidates = []
        for raw in all_ocr_results:
            all_candidates.extend(extract_and_correct_text(raw))

        if not all_candidates:
            return "UNREADABLE"

        unique_candidates = list(set(all_candidates))
        best = max(unique_candidates, key=_score_candidate)
        return format_plate_number(best)

    except Exception as e:
        print(f"[ocr_plate] {e}")
        import traceback; traceback.print_exc()
        return "OCR_ERROR"
