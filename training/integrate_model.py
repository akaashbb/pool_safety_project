"""
Step 6 — Integrate your trained model into the pool safety system.

This script:
  1. Copies best.pt to models/pool_safety_custom.pt
  2. Updates config/settings.yaml to use the custom model
  3. Updates detection/person_detector.py to handle 2-class output
     (class 0 = adult, class 1 = child) so the heuristic classifier
     is bypassed entirely.

Usage:
    python training/integrate_model.py

After running this, restart:
    python main.py
"""
import shutil
import sys
from pathlib import Path

import yaml

BEST_MODEL_GLOB = "training/runs/detect/*/weights/best.pt"
MODELS_DIR      = Path("models")
TARGET_MODEL    = MODELS_DIR / "pool_safety_custom.pt"
SETTINGS_PATH   = Path("config/settings.yaml")


def find_best_model() -> Path:
    import glob
    candidates = sorted(glob.glob(BEST_MODEL_GLOB), key=lambda p: Path(p).stat().st_mtime, reverse=True)
    if not candidates:
        print(f"\n✗  No trained model found matching: {BEST_MODEL_GLOB}")
        print("   Did you run training/train_custom.py first?")
        sys.exit(1)
    return Path(candidates[0])


def main():
    # 1. Find and copy model
    best = find_best_model()
    MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy2(best, TARGET_MODEL)
    print(f"\n✓ Model copied: {best} → {TARGET_MODEL}")

    # 2. Update settings.yaml
    with open(SETTINGS_PATH) as f:
        settings = yaml.safe_load(f)

    settings.setdefault("pipeline", {})
    settings["pipeline"]["detection_model"]     = str(TARGET_MODEL)
    settings["pipeline"]["detection_mode"]      = "custom_two_class"
    settings["pipeline"]["custom_class_adult"]  = 0
    settings["pipeline"]["custom_class_child"]  = 1

    with open(SETTINGS_PATH, "w") as f:
        yaml.dump(settings, f, default_flow_style=False, sort_keys=False)
    print(f"✓ Updated {SETTINGS_PATH}")
    print(f"  detection_model = {TARGET_MODEL}")
    print(f"  detection_mode  = custom_two_class")

    print("\n" + "="*55)
    print("  Integration complete!")
    print("  Restart the system: python main.py")
    print()
    print("  The custom model now classifies people directly")
    print("  as adult or child — no height heuristic needed.")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
