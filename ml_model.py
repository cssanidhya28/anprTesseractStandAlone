"""
ml_model.py - YOLOv8 model training and loading for Indian ANPR System

Run directly to train:
    python ml_model.py
"""

import os
import shutil
import torch
from ultralytics import YOLO
from config import (
    ROBOFLOW_API_KEY, ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT,
    ROBOFLOW_VERSION, ROBOFLOW_FORMAT,
    MODEL_PATH, DATA_DIR,
    TRAIN_EPOCHS, TRAIN_IMG_SIZE, TRAIN_BATCH, TRAIN_PATIENCE, TRAIN_DEVICE,
)


# ─── Fix for torch safe globals (needed for YOLO model loading) ───────────────
def _patch_torch_safe_globals():
    try:
        import ultralytics.nn.tasks
        from torch.serialization import add_safe_globals
        add_safe_globals([ultralytics.nn.tasks.DetectionModel])
    except Exception:
        pass


_patch_torch_safe_globals()


# ─── Dataset ──────────────────────────────────────────────────────────────────
def download_dataset() -> str:
    """
    Download the Roboflow dataset if not already present.
    Returns the local dataset path.
    """
    from roboflow import Roboflow

    # Check if already downloaded
    existing_dirs = [
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d)) and "indian" in d.lower()
    ]
    if existing_dirs:
        dataset_path = os.path.join(DATA_DIR, existing_dirs[0])
        yaml_path    = os.path.join(dataset_path, "data.yaml")
        if os.path.exists(yaml_path):
            print(f"Dataset already present: {dataset_path}")
            return dataset_path

    print("Downloading dataset from Roboflow …")
    rf      = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset = project.version(ROBOFLOW_VERSION).download(ROBOFLOW_FORMAT, location=DATA_DIR)
    print(f"Dataset downloaded: {dataset.location}")
    return dataset.location


# ─── Training ─────────────────────────────────────────────────────────────────
def train_model(dataset_path: str) -> str:
    """
    Train a YOLOv8s model on the given dataset.
    Returns path to the saved best weights.
    """
    # Determine device
    device = TRAIN_DEVICE
    if device == "0" and not torch.cuda.is_available():
        print("GPU not available – falling back to CPU (training will be slower).")
        device = "cpu"

    print(f"Training YOLOv8s for {TRAIN_EPOCHS} epochs on device='{device}' …")
    model = YOLO("yolov8s.pt")
    model.train(
        data    = os.path.join(dataset_path, "data.yaml"),
        epochs  = TRAIN_EPOCHS,
        imgsz   = TRAIN_IMG_SIZE,
        batch   = TRAIN_BATCH,
        name    = "indian_anpr",
        device  = device,
        patience= TRAIN_PATIENCE,
    )

    # Locate best weights produced by the run
    run_dir  = os.path.join("runs", "detect", "indian_anpr", "weights")
    best_src = os.path.join(run_dir, "best.pt")
    last_src = os.path.join(run_dir, "last.pt")
    src      = best_src if os.path.exists(best_src) else last_src

    shutil.copy(src, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")
    return MODEL_PATH


# ─── Loading ──────────────────────────────────────────────────────────────────
def load_model() -> YOLO:
    """
    Load the trained model.  If it doesn't exist, download the dataset
    and train automatically.
    """
    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Starting training pipeline …")
        dataset_path = download_dataset()
        train_model(dataset_path)

    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("Model loaded successfully.")
    return model


# ─── CLI entry-point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Indian ANPR – Model Training")
    print("=" * 60)

    if os.path.exists(MODEL_PATH):
        ans = input(f"Model already exists at {MODEL_PATH}.\nRetrain? [y/N]: ").strip().lower()
        if ans != "y":
            print("Keeping existing model. Exiting.")
            raise SystemExit(0)

    dataset_path = download_dataset()
    train_model(dataset_path)
    print("\nTraining complete! You can now run the app:  python app.py")
