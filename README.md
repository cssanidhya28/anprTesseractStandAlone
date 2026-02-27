# Indian ANPR System – Local Setup

A YOLOv8-based **Automatic Number Plate Recognition** system for Indian vehicles,
running fully on your local machine with a Gradio web interface.

---

## Project Structure

```
indian_anpr/
├── app.py           ← Main entry-point  (Gradio UI)
├── config.py        ← All settings & paths in one place
├── ml_model.py      ← Dataset download + YOLOv8 training / loading
├── ocr.py           ← Image enhancement + Tesseract OCR + correction
├── detection.py     ← YOLO inference + OCR pipeline + DB save
├── database.py      ← SQLite helpers (init / save / query)
├── requirements.txt ← Python dependencies
├── models/          ← Trained model weights (auto-created)
├── data/            ← Roboflow dataset (auto-downloaded)
├── outputs/         ← Any output files
└── plates.db        ← SQLite database (auto-created on first run)
```

---

## Prerequisites

### 1 · Python
Python 3.10 or 3.11 is recommended.

### 2 · Tesseract OCR
Tesseract must be installed at the OS level.

**Ubuntu / Debian**
```bash
sudo apt update && sudo apt install -y tesseract-ocr libtesseract-dev
```

**macOS (Homebrew)**
```bash
brew install tesseract
```

**Windows**
Download and run the installer from:
https://github.com/UB-Mannheim/tesseract/wiki

Then add the Tesseract folder to your `PATH` environment variable, e.g.:
```
C:\Program Files\Tesseract-OCR
```

### 3 · CUDA (optional but recommended)
If you have an NVIDIA GPU, install the matching CUDA toolkit for 3–10× faster training.
CPU-only training will still work but takes longer.

---

## Installation

```bash
# 1. Clone / copy this folder to your machine
cd indian_anpr

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Linux / macOS
venv\Scripts\activate             # Windows

# 3. Install Python packages
pip install -r requirements.txt
```

---

## First Run

```bash
python app.py
```

On the very first run the system will:

1. **Download the Roboflow dataset** (~Indian licence plate images) into `data/`
2. **Train a YOLOv8s model** for 30 epochs and save it to `models/indian_plate_best.pt`
3. **Launch the Gradio interface** at http://localhost:7860

Every subsequent run skips training and loads the saved model directly.

---

## Training Only (optional)

```bash
python ml_model.py
```

Prompts you before retraining if a model already exists.

---

## Configuration

All tuneable settings live in **`config.py`**:

| Setting | Default | Description |
|---|---|---|
| `TRAIN_EPOCHS` | 30 | Training epochs |
| `TRAIN_DEVICE` | `"0"` | `"0"` for GPU, `"cpu"` for CPU |
| `TRAIN_BATCH` | 16 | Batch size (reduce to 8 if OOM) |
| `DETECTION_CONF` | 0.25 | YOLO confidence threshold |
| `VIDEO_FRAMES_PER_SEC_TO_PROCESS` | 10 | Frames/sec analysed in videos |
| `ROBOFLOW_API_KEY` | (set) | Your Roboflow key |

---

## Usage Tabs

| Tab | What it does |
|---|---|
| 📷 Image Upload | Upload a single vehicle photo |
| 🎬 Video Upload | Upload a video file |
| 📹 Record & Process | Record from webcam, then process |
| 📸 Webcam Capture | Snap a single frame from webcam |
| 🔴 Live Detection | Real-time streaming detection |
| 🗄️ Database | View all saved detections |

All detections are stored in `plates.db` (SQLite) in the project folder.

---

## Troubleshooting

**`tesseract is not installed or it's not in your PATH`**
→ Install Tesseract (see Prerequisites above) and restart your terminal.

**CUDA out of memory during training**
→ In `config.py` set `TRAIN_BATCH = 8` (or lower).

**Model keeps getting retrained**
→ Check that `models/indian_plate_best.pt` exists and is not zero bytes.

**Webcam not detected in Gradio**
→ Allow camera access in your browser when prompted.
   Chrome works best; try http://localhost:7860 (not 127.0.0.1).

**`share=True` for public URL**
→ In `app.py`, change `share=False` to `share=True` in the last line.
