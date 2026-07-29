"""
Step 4b — Split labeled frames into train/val sets (80/20).

Run this AFTER labeling with labelImg and BEFORE training.
It reads all images+labels from training/frames/ and training/labels/
and organises them into training/dataset/images/train|val and
training/dataset/labels/train|val.

Usage:
    python training/prepare_dataset.py
"""
import shutil
import random
from pathlib import Path

FRAMES_DIR  = Path("training/frames")
LABELS_DIR  = Path("training/labels")
DATASET_DIR = Path("training/dataset")
VAL_SPLIT   = 0.20
RANDOM_SEED = 42


def main():
    random.seed(RANDOM_SEED)

    # Find all frames that have a corresponding label
    all_stems = []
    for img in sorted(FRAMES_DIR.glob("*.jpg")):
        lbl = LABELS_DIR / (img.stem + ".txt")
        if lbl.exists():
            all_stems.append(img.stem)

    if not all_stems:
        print(f"\n⚠  No labeled frames found.")
        print(f"  Images must be in:  {FRAMES_DIR}/")
        print(f"  Labels must be in:  {LABELS_DIR}/")
        print(f"  Did you label the frames with labelImg?")
        return

    random.shuffle(all_stems)
    n_val   = max(1, int(len(all_stems) * VAL_SPLIT))
    n_train = len(all_stems) - n_val
    val_stems   = set(all_stems[:n_val])
    train_stems = set(all_stems[n_val:])

    print(f"\nDataset split: {n_train} train | {n_val} val  ({len(all_stems)} total labeled)\n")

    for split, stems in [("train", train_stems), ("val", val_stems)]:
        img_out = DATASET_DIR / "images" / split
        lbl_out = DATASET_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for stem in stems:
            src_img = FRAMES_DIR  / f"{stem}.jpg"
            src_lbl = LABELS_DIR  / f"{stem}.txt"
            shutil.copy2(src_img, img_out / f"{stem}.jpg")
            shutil.copy2(src_lbl, lbl_out / f"{stem}.txt")

        print(f"  [{split}] {len(stems)} images → {img_out}/")

    print(f"\n✓ Dataset prepared at {DATASET_DIR}/")
    print(f"  Run validate:  python training/validate_dataset.py")
    print(f"  Run training:  python training/train_custom.py")


if __name__ == "__main__":
    main()
