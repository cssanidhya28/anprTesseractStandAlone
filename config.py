"""
config.py - Central configuration for Indian ANPR System
All paths and settings are defined here.
"""

import os

# ─── Project Root ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Directory Paths ──────────────────────────────────────────────────────────
MODELS_DIR   = os.path.join(BASE_DIR, "models")
DATA_DIR     = os.path.join(BASE_DIR, "data")
OUTPUTS_DIR  = os.path.join(BASE_DIR, "outputs")

# ─── File Paths ───────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join(MODELS_DIR, "indian_plate_best.pt")
DB_PATH      = os.path.join(BASE_DIR,   "plates.db")

# ─── Roboflow Settings ────────────────────────────────────────────────────────
ROBOFLOW_API_KEY  = "wrp8ADcUhcQ43UTTtmm4"
ROBOFLOW_WORKSPACE = "license-plate-detection-khhkb"
ROBOFLOW_PROJECT   = "indian-license-plate-detection-6tmbr"
ROBOFLOW_VERSION   = 1
ROBOFLOW_FORMAT    = "yolov8"

# ─── Training Settings ────────────────────────────────────────────────────────
TRAIN_EPOCHS    = 30
TRAIN_IMG_SIZE  = 640
TRAIN_BATCH     = 16
TRAIN_PATIENCE  = 10
TRAIN_DEVICE    = "0"   # "0" for first GPU, "cpu" for CPU-only machines

# ─── Detection Settings ───────────────────────────────────────────────────────
DETECTION_CONF  = 0.25
MIN_PLATE_W     = 50
MIN_PLATE_H     = 20
PLATE_CROP_PAD  = 5

# ─── OCR Settings ─────────────────────────────────────────────────────────────
OCR_TARGET_HEIGHT = 120
OCR_PSM_MODES     = [7, 8, 6, 11, 13]

# ─── Video Settings ───────────────────────────────────────────────────────────
VIDEO_FRAMES_PER_SEC_TO_PROCESS = 10   # How many frames/sec to actually run detection on
VIDEO_OUTPUT_PATH = os.path.join("/tmp", "processed_output.mp4")

# ─── Create directories on import ─────────────────────────────────────────────
for _d in [MODELS_DIR, DATA_DIR, OUTPUTS_DIR]:
    os.makedirs(_d, exist_ok=True)
