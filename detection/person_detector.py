"""
YOLOv8 person detector + ByteTrack tracker wrapper.

Supports two modes:

MODE 1 — Standard (default):
  Uses yolov8n.pt (COCO pretrained). Detects class 0 = "person".
  Classification is handled separately by zone_logic/classifier.py.

MODE 2 — Custom two-class (after training):
  Uses your fine-tuned model from training/runs/.
  Directly detects class 0 = "adult" and class 1 = "child".
  Classifier heuristic is BYPASSED — model output is used directly.
  Activate by running: python training/integrate_model.py

Detection only:  detector.detect(frame)  -> List[Detection]
Detection+Track: detector.track(frame)   -> List[Detection]  (with persistent track_id)
"""
import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from tracking.track_state import PersonClass

logger = logging.getLogger(__name__)

# COCO dataset: class 0 = "person"
PERSON_CLASS_ID = 0

# Custom two-class model: class 0 = adult, class 1 = child
CUSTOM_CLASS_ADULT = 0
CUSTOM_CLASS_CHILD = 1


@dataclass
class Detection:
    """Single detected (and optionally tracked) person in one frame."""
    bbox:             np.ndarray        # [x1, y1, x2, y2] pixel coordinates
    confidence:       float
    track_id:         Optional[int]     = None
    keypoints:        Optional[np.ndarray] = None  # [17, 2] COCO keypoints if available
    # Set only in custom two-class mode — skips the heuristic classifier
    direct_class:     Optional[PersonClass] = None


class PersonDetector:
    """
    Wraps a YOLOv8 model to detect and optionally track persons.

    Args:
        model_path:   Path to YOLOv8 weights (.pt file).
        confidence:   Minimum detection confidence threshold.
        mode:         "standard" or "custom_two_class"
        class_adult:  Class ID for adult in custom model (default 0)
        class_child:  Class ID for child in custom model (default 1)
    """

    def __init__(
        self,
        model_path:  str   = "yolov8n.pt",
        confidence:  float = 0.40,
        mode:        str   = "standard",
        class_adult: int   = CUSTOM_CLASS_ADULT,
        class_child: int   = CUSTOM_CLASS_CHILD,
    ):
        from ultralytics import YOLO
        logger.info(f"Loading detection model: {model_path}  mode={mode}")
        self.model       = YOLO(model_path)
        self.confidence  = confidence
        self.mode        = mode
        self.class_adult = class_adult
        self.class_child = class_child
        self._custom     = (mode == "custom_two_class")

        if self._custom:
            logger.info("✓ Custom two-class model active — adult/child classified by model directly")
        else:
            logger.info("Standard person detection mode — heuristic classifier active")

    # ── Detection + tracking ──────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection only (no tracking, no persistent IDs)."""
        classes = None if self._custom else [PERSON_CLASS_ID]
        results = self.model(
            frame,
            classes=classes,
            conf=self.confidence,
            verbose=False,
        )
        return self._parse_results(results, with_ids=False)

    def track(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection + ByteTrack tracking.
        Returns detections with persistent track_id across frames.
        """
        classes = None if self._custom else [PERSON_CLASS_ID]
        results = self.model.track(
            frame,
            classes=classes,
            conf=self.confidence,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )
        return self._parse_results(results, with_ids=True)

    # ── Result parsing ────────────────────────────────────────────────────────

    def _parse_results(self, results, with_ids: bool) -> List[Detection]:
        detections: List[Detection] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                bbox     = box.xyxy[0].cpu().numpy().astype(float)
                conf     = float(box.conf[0].cpu())
                cls_id   = int(box.cls[0].cpu())
                track_id = None

                if with_ids and box.id is not None:
                    track_id = int(box.id[0].cpu())

                # Standard mode: only keep "person" class
                if not self._custom and cls_id != PERSON_CLASS_ID:
                    continue

                # Custom two-class mode: map class ID → PersonClass directly
                direct_class = None
                if self._custom:
                    if cls_id == self.class_adult:
                        direct_class = PersonClass.ADULT_CONFIRMED
                    elif cls_id == self.class_child:
                        direct_class = PersonClass.CHILD_LIKELY
                    else:
                        continue  # unknown class — skip

                detections.append(Detection(
                    bbox=bbox,
                    confidence=conf,
                    track_id=track_id,
                    direct_class=direct_class,
                ))

        return detections
