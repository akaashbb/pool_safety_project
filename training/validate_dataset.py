"""
Step 4 — Validate your dataset before training.

Checks:
  - All images have corresponding label files
  - All label files have valid YOLO format
  - Class IDs are 0 (adult) or 1 (child)
  - Train/val split exists and is non-empty
  - Reports class balance

Usage:
    python training/validate_dataset.py
"""
import sys
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("training/dataset")
CLASSES     = {0: "adult", 1: "child"}

def safe_print(msg: str):
    try:
        print(msg)
    except UnicodeEncodeError:
        msg = (msg.replace("█", "#")
                  .replace("⚠", "[!]")
                  .replace("✓", "[OK]")
                  .replace("✗", "[FAILED]")
                  .replace("—", "-"))
        print(msg)


def validate():
    errors   = []
    warnings = []
    class_counts = Counter()
    split_counts = {}

    for split in ["train", "val"]:
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split

        if not img_dir.exists():
            errors.append(f"Missing directory: {img_dir}")
            continue
        if not lbl_dir.exists():
            errors.append(f"Missing directory: {lbl_dir}")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        if not images:
            errors.append(f"No images found in {img_dir}")
            continue

        split_counts[split] = {"images": len(images), "labels": 0, "boxes": 0}
        orphan_images = []

        for img_path in images:
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                orphan_images.append(img_path.name)
                continue

            split_counts[split]["labels"] += 1
            lines = lbl_path.read_text().strip().split("\n")
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                parts = line.strip().split()
                if len(parts) != 5:
                    errors.append(f"{lbl_path.name} line {i+1}: expected 5 values, got {len(parts)}")
                    continue
                cls_id = int(parts[0])
                if cls_id not in CLASSES:
                    errors.append(f"{lbl_path.name} line {i+1}: unknown class {cls_id} (valid: 0=adult, 1=child)")
                    continue
                # Check bbox values in [0,1]
                vals = [float(v) for v in parts[1:]]
                if any(v < 0 or v > 1 for v in vals):
                    errors.append(f"{lbl_path.name} line {i+1}: bbox values out of range [0,1]")
                class_counts[cls_id] += 1
                split_counts[split]["boxes"] += 1

        if orphan_images:
            warnings.append(
                f"{split}: {len(orphan_images)} images have no label file "
                f"(they'll be ignored): {orphan_images[:3]}{'...' if len(orphan_images)>3 else ''}"
            )

    # ── Print report ──────────────────────────────────────────────────────────
    safe_print("\n" + "="*55)
    safe_print("  Dataset Validation Report")
    safe_print("="*55)

    for split, counts in split_counts.items():
        pct = counts["labels"] / max(counts["images"], 1) * 100
        safe_print(f"\n  [{split.upper()}]")
        safe_print(f"    Images:       {counts['images']}")
        safe_print(f"    Labeled:      {counts['labels']}  ({pct:.0f}%)")
        safe_print(f"    Bounding boxes: {counts['boxes']}")

    safe_print(f"\n  Class balance:")
    total_boxes = sum(class_counts.values())
    for cls_id, name in CLASSES.items():
        count = class_counts.get(cls_id, 0)
        pct   = count / max(total_boxes, 1) * 100
        bar   = "█" * int(pct / 5)
        status = "⚠ " if count < 100 else "✓ "
        safe_print(f"    {status} [{cls_id}] {name:<8} {count:>4} boxes  ({pct:.0f}%)  {bar}")

    if class_counts.get(0, 0) < 100:
        warnings.append("Fewer than 100 'adult' boxes - consider labeling more footage")
    if class_counts.get(1, 0) < 100:
        warnings.append("Fewer than 100 'child' boxes - consider labeling more footage")

    if class_counts:
        imbalance = max(class_counts.values()) / max(min(class_counts.values()), 1)
        if imbalance > 3:
            warnings.append(f"Class imbalance ratio {imbalance:.1f}x - try to get more of the minority class")

    if warnings:
        safe_print("\n  ⚠  Warnings:")
        for w in warnings:
            safe_print(f"    - {w}")

    if errors:
        safe_print("\n  ✗  Errors (must fix before training):")
        for e in errors:
            safe_print(f"    - {e}")
        safe_print("\n  ✗ Validation FAILED")
        sys.exit(1)
    else:
        safe_print("\n  ✓ Validation PASSED - ready to train!")
        safe_print("  Run: python training/train_custom.py\n")


if __name__ == "__main__":
    validate()
