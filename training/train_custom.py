"""
Step 5 — Fine-tune YOLOv8 on your labeled child/adult dataset.

Fine-tuning starts from the pre-trained yolov8n.pt weights
(which already know what people look like) and teaches it to
distinguish adults from children using YOUR footage.

Usage:
    python training/train_custom.py

Output:
    training/runs/detect/pool_safety_v1/weights/best.pt   ← use this

Requirements:
    pip install ultralytics
    Dataset prepared via training/prepare_dataset.py
"""
import os
import sys
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL   = "yolov8n.pt"      # start from nano (fast). Use yolov8s.pt for better accuracy.
DATASET_YAML = "training/dataset.yaml"
RUN_NAME     = "pool_safety_v1"
EPOCHS       = 60                # 60 epochs is a good starting point
IMG_SIZE     = 640
BATCH        = 16                # reduce to 8 if you run out of memory
PATIENCE     = 15                # early stopping: stop if no improvement for 15 epochs
DEVICE       = "0" if _gpu_available() else "cpu"   # auto-detect GPU


def _gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def main():
    dataset = Path(DATASET_YAML)
    if not dataset.exists():
        print(f"\n✗  Dataset config not found: {dataset}")
        print("  Did you run training/prepare_dataset.py first?")
        sys.exit(1)

    train_dir = Path("training/dataset/images/train")
    val_dir   = Path("training/dataset/images/val")
    if not train_dir.exists() or not any(train_dir.iterdir()):
        print(f"\n✗  No training images found in {train_dir}")
        print("  Did you run training/prepare_dataset.py first?")
        sys.exit(1)

    from ultralytics import YOLO

    n_train = len(list(train_dir.glob("*.jpg")))
    n_val   = len(list(val_dir.glob("*.jpg"))) if val_dir.exists() else 0

    print("\n" + "="*55)
    print("  Pool Safety — Custom Model Training")
    print("="*55)
    print(f"  Base model:   {BASE_MODEL}")
    print(f"  Dataset:      {DATASET_YAML}")
    print(f"  Train images: {n_train}")
    print(f"  Val images:   {n_val}")
    print(f"  Epochs:       {EPOCHS}  (early stop after {PATIENCE} no-improve)")
    print(f"  Device:       {'GPU ✓' if DEVICE == '0' else 'CPU (slow — consider Colab GPU)'}")
    print(f"  Image size:   {IMG_SIZE}")
    print("="*55 + "\n")

    if DEVICE == "cpu":
        print("⚠  Training on CPU. This will take 2–6 hours.")
        print("   For faster training, use Google Colab (free GPU).")
        print("   See: https://colab.research.google.com\n")
        input("   Press Enter to continue or Ctrl+C to cancel...\n")

    model = YOLO(BASE_MODEL)

    results = model.train(
        data      = str(dataset.resolve()),
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH,
        patience  = PATIENCE,
        device    = DEVICE,
        name      = RUN_NAME,
        project   = "training/runs/detect",
        # Augmentation — helps generalise across lighting and distances
        hsv_h     = 0.015,   # hue variation
        hsv_s     = 0.7,     # saturation variation
        hsv_v     = 0.4,     # brightness variation
        flipud    = 0.0,     # don't flip upside down (people stand up)
        fliplr    = 0.5,     # horizontal flip — fine for pool scenes
        mosaic    = 1.0,     # mosaic augmentation (combines 4 images)
        mixup     = 0.1,     # slight mixup augmentation
        scale     = 0.5,     # random scale ± 50% (simulates distance variation)
        translate = 0.1,
        degrees   = 5.0,     # slight rotation (camera tilt)
        perspective= 0.0005,
        # Optimizer
        optimizer = "AdamW",
        lr0       = 0.001,
        lrf       = 0.01,
        weight_decay = 0.0005,
        warmup_epochs = 3,
        # Logging
        verbose   = True,
        save      = True,
        save_period = 10,
    )

    # ── Report ────────────────────────────────────────────────────────────────
    best_model = Path(f"training/runs/detect/{RUN_NAME}/weights/best.pt")
    print("\n" + "="*55)
    if best_model.exists():
        print(f"  ✓ Training complete!")
        print(f"  Best model: {best_model}")
        print(f"\n  Next: integrate model into the system")
        print(f"  Run: python training/integrate_model.py")
    else:
        print(f"  ✗ Training may have failed — check output above")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
