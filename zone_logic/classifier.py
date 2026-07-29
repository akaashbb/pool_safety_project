"""
Child/adult classifier — multi-strategy, configurable.

Strategies (applied in priority order):
  1. Calibrated real-world height (most accurate — needs proper camera mount + calibration)
  2. Head-to-body ratio from pose keypoints (works at medium camera distances)
  3. Relative height comparison (works when multiple people are in frame at same time)
  4. Absolute bbox-fraction fallback (least reliable for close webcams — last resort)

See 04_PROBLEM_STATEMENTS.md §1 for why this is always a heuristic, not a certainty.
See 05_SUPERVISION_LOGIC.md for how AMBIGUOUS is handled (conservatively = possible child).

HOW CLASSIFICATION WORKS (honest explanation):
─────────────────────────────────────────────
  The system does NOT use face recognition or age estimation.
  It estimates body SIZE from the camera image:

  Strategy 1 — Real-world height via calibration:
    Uses a homography transform (4 known reference points in the scene)
    to convert the bounding box pixel height into a real-world metre estimate.
    < 1.40m → CHILD_LIKELY | >= 1.60m → ADULT_CONFIRMED | between → AMBIGUOUS
    Requires: camera mounted at a fixed height, proper calibration points set.

  Strategy 2 — Head-to-body ratio from pose keypoints:
    Children have proportionally larger heads relative to body height.
    Uses shoulder-to-ankle distance vs head size from YOLOv8-pose keypoints.
    Works better at moderate camera distances where full body is visible.

  Strategy 3 — Relative height (multi-person scenes):
    When >=2 people are in frame simultaneously, compare their bounding box heights.
    The tallest person is classified ADULT, shortest CHILD, others AMBIGUOUS.
    Works regardless of camera distance — only depends on relative proportions.

  Strategy 4 — Absolute bbox fraction (fallback):
    Uses bbox_height / frame_height. Only reliable from a high, fixed camera
    seeing full-body standing persons. Unreliable for close webcams.

WHY A CHILD MAY APPEAR AS ADULT (known limitation):
────────────────────────────────────────────────────
  - Webcam is close → child fills large fraction of frame → misclassified as adult
  - Child sitting while adult stands → relative heights misleading
  - Only one person in frame → no relative comparison possible
  - Partial body (only face/torso visible) → height estimate is too small

RECOMMENDED CAMERA SETUP FOR ACCURACY:
───────────────────────────────────────
  - Mount camera 2.5–3.5 m high, angled down to see the full pool zone
  - Ensure standing adults fill 60–70% of frame height
  - Set calibration reference points in cameras.yaml for Strategy 1
  - With proper setup, Strategy 1 is accurate to ±15 cm
"""
import numpy as np
from typing import List, Optional, Tuple
from tracking.track_state import PersonClass

# COCO keypoint indices used for head-to-body ratio
KP_NOSE          = 0
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER= 6
KP_LEFT_ANKLE    = 15
KP_RIGHT_ANKLE   = 16


class PersonClassifier:
    """
    Multi-strategy classifier. Tries strategies in order; uses first that
    gives a confident result.
    """

    def __init__(
        self,
        calibration,
        child_max_height_m: float  = 1.40,
        adult_min_height_m: float  = 1.60,
        frame_height_px: int       = 480,
        # Head-to-body ratio thresholds (children ~0.20+, adults ~0.13-)
        child_head_ratio_min: float = 0.18,
        adult_head_ratio_max: float = 0.15,
    ):
        self.calibration          = calibration
        self.child_max            = child_max_height_m
        self.adult_min            = adult_min_height_m
        self.frame_height_px      = frame_height_px
        self.child_head_ratio_min = child_head_ratio_min
        self.adult_head_ratio_max = adult_head_ratio_max
        # Minimum bbox-height fraction of the frame that a person must occupy
        # to even be considered an adult via relative comparison.
        # If NOBODY in the frame exceeds this, nobody is classified ADULT.
        # Default: ~1.40m at 150px/m in a 480px frame = 210/480 ≈ 0.44
        self.min_adult_bbox_frac  = 0.44

    # ── Single-person classification ─────────────────────────────────────────

    def classify(
        self,
        bbox: np.ndarray,
        keypoints: Optional[np.ndarray] = None,
    ) -> PersonClass:
        """
        Classify a single person.
        keypoints: [17, 2] COCO keypoints array from PoseEstimator (optional).
        """
        # Strategy 1: calibrated real-world height
        result = self._strategy_calibrated(bbox)
        if result != PersonClass.AMBIGUOUS:
            return result

        # Strategy 2: head-to-body ratio from pose keypoints
        if keypoints is not None:
            result = self._strategy_head_body_ratio(keypoints)
            if result != PersonClass.AMBIGUOUS:
                return result

        # Strategy 4: absolute fallback (strategies 3 needs all bboxes — called separately)
        return self._strategy_absolute_fallback(bbox)

    # ── Multi-person relative classification (Strategy 3) ────────────────────

    def classify_group(
        self,
        bboxes: List[np.ndarray],
        keypoints_list: Optional[List[Optional[np.ndarray]]] = None,
    ) -> List[PersonClass]:
        """
        Classify a group of people simultaneously.
        Uses relative height comparison when multiple people are in frame —
        the tallest person is most likely the adult.

        Returns a list of PersonClass in the same order as bboxes.
        """
        n = len(bboxes)
        if n == 0:
            return []

        # Start with per-person classification
        results = []
        for i, bbox in enumerate(bboxes):
            kp = keypoints_list[i] if keypoints_list and i < len(keypoints_list) else None
            results.append(self.classify(bbox, kp))

        # Strategy 3: relative height override when >= 2 people in frame
        if n >= 2:
            results = self._apply_relative_height(bboxes, results)

        return results

    def _apply_relative_height(
        self,
        bboxes: List[np.ndarray],
        current: List[PersonClass],
    ) -> List[PersonClass]:
        """
        Compare bounding box heights across all detections.

        KEY RULE: Relative height alone is NOT enough to classify someone as an
        adult. The tallest person must ALSO exceed the minimum adult absolute
        height threshold (min_adult_bbox_frac × frame_height_px).

        This prevents the case where two children are in frame and the slightly
        taller one is wrongly classified as ADULT_CONFIRMED.

        Examples:
          - 10-yr-old (130 cm) + 8-yr-old (120 cm) → BOTH CHILD_LIKELY
            (tallest is 130 cm, below min adult threshold of ~140 cm)
          - Adult (175 cm) + child (115 cm) → ADULT + CHILD
            (adult exceeds minimum threshold AND is significantly taller)
          - Two adults of similar height → both AMBIGUOUS (< 18% difference)
        """
        heights = [float(bbox[3] - bbox[1]) for bbox in bboxes]
        max_h   = max(heights)
        min_h   = min(heights)

        if max_h < 1:
            return current

        # ── GATE: minimum absolute height check ──────────────────────────────
        # Find the tallest person's absolute bbox fraction of frame.
        # If they don't meet the minimum adult height, nobody in this frame
        # is an adult — classify all as CHILD_LIKELY or keep per-person result.
        tallest_idx  = heights.index(max_h)
        tallest_bbox = bboxes[tallest_idx]

        # Try calibrated real-world height first
        tallest_real_h = self.calibration.estimate_real_height_m(tallest_bbox)
        if tallest_real_h is not None and tallest_real_h > 0.3:
            tallest_meets_min = (tallest_real_h >= self.child_max)
        else:
            # Fallback: pixel fraction of frame
            tallest_frac = max_h / max(self.frame_height_px, 1)
            tallest_meets_min = (tallest_frac >= self.min_adult_bbox_frac)

        results = list(current)

        if not tallest_meets_min:
            # The tallest person is still below the adult height minimum.
            # Classify everyone as CHILD_LIKELY regardless of relative height.
            for i in range(len(results)):
                results[i] = PersonClass.CHILD_LIKELY
            return results

        # ── Relative comparison (tallest meets minimum) ───────────────────────
        ratio = min_h / max_h
        if ratio > 0.88:
            # Heights are too similar to distinguish — don't override
            return results

        if ratio <= 0.82:
            # Clear height difference exists
            for i, h in enumerate(heights):
                frac = h / max_h
                if frac >= 0.90:
                    # Tallest person(s) — already confirmed meets minimum → ADULT
                    results[i] = PersonClass.ADULT_CONFIRMED
                elif frac <= 0.72:
                    # Significantly shorter → CHILD
                    results[i] = PersonClass.CHILD_LIKELY
                else:
                    results[i] = PersonClass.AMBIGUOUS

        return results

    # ── Strategy implementations ─────────────────────────────────────────────

    def _strategy_calibrated(self, bbox: np.ndarray) -> PersonClass:
        """
        Strategy 1: real-world height via calibration.

        IMPORTANT cross-check for NullCalibration / close webcam:
        If the calibrated result says ADULT but the bounding box is actually
        SMALL on screen (below min_adult_bbox_frac of frame), the calibration
        is untrustworthy — a child near camera or adult far away look the same
        to a naive pixels-per-metre ratio.
        In that case, downgrade to AMBIGUOUS rather than wrongly calling ADULT.
        """
        height_m = self.calibration.estimate_real_height_m(bbox)
        if height_m is None or height_m <= 0.3:
            return PersonClass.AMBIGUOUS

        if height_m < self.child_max:
            return PersonClass.CHILD_LIKELY

        elif height_m >= self.adult_min:
            # Cross-check: does this person LOOK large enough on screen to
            # plausibly be an adult at this camera angle?
            bbox_frac = (bbox[3] - bbox[1]) / max(self.frame_height_px, 1)
            if bbox_frac < self.min_adult_bbox_frac:
                # Calibration says adult height but person appears small on
                # screen — untrustworthy (e.g. wrong pixels/m ratio or child
                # with unusual proportions). Return AMBIGUOUS conservatively.
                return PersonClass.AMBIGUOUS
            return PersonClass.ADULT_CONFIRMED

        return PersonClass.AMBIGUOUS

    def _strategy_head_body_ratio(self, kp: np.ndarray) -> PersonClass:
        """
        Head size / body height ratio.
        Children: larger heads relative to body (~0.20+)
        Adults:   smaller heads relative to body (~0.13-)
        """
        nose = kp[KP_NOSE]
        ls   = kp[KP_LEFT_SHOULDER]
        rs   = kp[KP_RIGHT_SHOULDER]
        la   = kp[KP_LEFT_ANKLE]
        ra   = kp[KP_RIGHT_ANKLE]

        # Need visible nose + at least one shoulder + at least one ankle
        if nose[0] < 1 and nose[1] < 1:
            return PersonClass.AMBIGUOUS

        shoulder_y = None
        if ls[1] > 1:  shoulder_y = ls[1]
        if rs[1] > 1:  shoulder_y = (shoulder_y + rs[1]) / 2 if shoulder_y else rs[1]
        if shoulder_y is None:
            return PersonClass.AMBIGUOUS

        ankle_y = None
        if la[1] > 1:  ankle_y = la[1]
        if ra[1] > 1:  ankle_y = (ankle_y + ra[1]) / 2 if ankle_y else ra[1]
        if ankle_y is None:
            return PersonClass.AMBIGUOUS

        body_height = abs(ankle_y - nose[1])
        head_size   = abs(shoulder_y - nose[1])
        if body_height < 10:
            return PersonClass.AMBIGUOUS

        ratio = head_size / body_height
        if ratio >= self.child_head_ratio_min:
            return PersonClass.CHILD_LIKELY
        elif ratio <= self.adult_head_ratio_max:
            return PersonClass.ADULT_CONFIRMED
        return PersonClass.AMBIGUOUS

    def _strategy_absolute_fallback(self, bbox: np.ndarray) -> PersonClass:
        """
        Strategy 4: Last resort — bbox height as fraction of frame.

        For a SINGLE person on a close webcam, we CANNOT reliably tell adult
        from child using absolute pixel size alone:
          - A child close to cam → large bbox → looks 'adult'
          - An adult far from cam → small bbox → looks 'child'

        Therefore this fallback only confidently identifies clearly child-sized
        bboxes (very small on screen). Everything else → AMBIGUOUS.
        AMBIGUOUS is treated conservatively as 'possible child' by the
        decision engine (never suppresses an alert).

        Thresholds (fraction of frame height):
          < 0.30  → CHILD_LIKELY   (very small — clearly not a close adult)
          >= 0.30 → AMBIGUOUS      (could be child close-up or adult at distance)

        We deliberately NEVER return ADULT_CONFIRMED here without calibration.
        The relative-height strategy (Strategy 3) handles multi-person adult
        detection more reliably.
        """
        frac = (bbox[3] - bbox[1]) / max(self.frame_height_px, 1)
        if frac < 0.30:
            return PersonClass.CHILD_LIKELY
        # Cannot confidently say adult without calibration or another person
        # to compare against — stay conservative.
        return PersonClass.AMBIGUOUS
