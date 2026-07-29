# Custom YOLOv8 Training Pipeline

## Overview

This folder contains everything needed to fine-tune YOLOv8 to detect **adults**
and **children** as separate classes from YOUR specific camera angle.

After training, the model replaces the height-heuristic classifier entirely.
Detection accuracy will be far higher because the model learns from YOUR actual footage.

---

## Step-by-step workflow

```
Step 1 — Record video     (you do this)
Step 2 — Extract frames   (run: python training/extract_frames.py)
Step 3 — Label frames     (use labelImg tool)
Step 4 — Validate dataset (run: python training/validate_dataset.py)
Step 5 — Train            (run: python training/train_custom.py)
Step 6 — Integrate        (run: python training/integrate_model.py)
Step 7 — Run system       (python main.py — now uses your custom model)
```

---

## Step 1 — What videos to record

Record from the **actual camera position** you will use in production.
A desk webcam demo is OK for testing but not ideal for training.

### Required footage

| Video file | Content | Minimum length |
|---|---|---|
| `training/videos/adults.mp4` | Adults only — standing, walking, various distances | 5 min |
| `training/videos/children.mp4` | Children only — same scene, same distances | 5 min |
| `training/videos/mixed.mp4` | Adults and children together (optional but helpful) | 3 min |

### Tips for good training data
- Film from the **same height and angle** the camera will be mounted at
- Include a range of distances (close, medium, far from camera)
- Include different clothing colors
- Include different lighting (natural, indoor, shadows)
- Walk in and out of the frame — don't just stand still
- Film with at least 2 different adults and 2 different children if possible

---

## Step 3 — Labeling with labelImg

Install the labeling tool:
```
pip install labelImg
```

Launch it:
```
labelImg training/frames training/labels
```

### How to label
1. Open `training/frames/` folder
2. For each person in the image, draw a bounding box
3. Set class to:
   - `adult` — any person confirmed adult
   - `child` — any person confirmed child
4. Skip frames where you're not sure
5. Save in **YOLO format** (not Pascal VOC)

Aim for at least **300 labeled images per class** (600 total minimum).
More is always better — 1000+ per class gives excellent results.

---

## Class map

```
0 = adult
1 = child
```

This replaces the single `person` class (class 0) from the base YOLOv8 model.

---

## Hardware note

Training on CPU is slow (~2–4 hours for 50 epochs).
If you have an NVIDIA GPU, training takes ~10–20 minutes.
Google Colab (free) with GPU runtime also works — see training/colab_train.ipynb (coming soon).
