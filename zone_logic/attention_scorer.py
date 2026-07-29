"""
Rolling attention scorer for adult→child supervision quality.

Computes a weighted score each frame from:
  - orientation (is adult's torso facing the child zone?)
  - proximity  (is adult within N metres of the child?)
  - line-of-sight (simplified: always 1.0 for now)

Maintains a rolling window average per (adult_id, child_zone_name) pair.
See 05_SUPERVISION_LOGIC.md §3c for the design rationale.
"""
import time
from collections import deque
from typing import Dict, Optional, Set, Tuple

import numpy as np
from detection.head_pose_estimator import is_facing_zone


# ─── Rolling window ───────────────────────────────────────────────────────────

class _AttentionWindow:
    """Fixed-duration rolling average of frame scores."""

    def __init__(self, window_seconds: float):
        self._window = window_seconds
        self._samples: deque = deque()  # [(timestamp, score)]

    def add(self, score: float) -> None:
        now = time.monotonic()
        self._samples.append((now, score))
        cutoff = now - self._window
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    @property
    def mean(self) -> Optional[float]:
        if not self._samples:
            return None
        return sum(s for _, s in self._samples) / len(self._samples)

    @property
    def sample_count(self) -> int:
        return len(self._samples)


# ─── Main scorer ─────────────────────────────────────────────────────────────

class AttentionScorer:
    """
    Per-frame attention score updater with rolling window mean.
    One instance per camera; maintains state for all tracked adult-child pairs.
    """

    def __init__(
        self,
        w_orientation: float = 0.50,
        w_proximity: float = 0.35,
        w_los: float = 0.15,
        proximity_threshold_m: float = 3.5,
        max_angle_deg: float = 75.0,
        window_seconds: float = 8.0,
        score_threshold: float = 0.45,
    ):
        self.w_orientation = w_orientation
        self.w_proximity = w_proximity
        self.w_los = w_los
        self.proximity_m = proximity_threshold_m
        self.max_angle_deg = max_angle_deg
        self.window_s = window_seconds
        self.threshold = score_threshold

        self._windows: Dict[Tuple[int, str], _AttentionWindow] = {}

    # ── Per-frame update ─────────────────────────────────────────────────────

    def update(
        self,
        adult_id: int,
        child_zone_name: str,
        adult_bbox: np.ndarray,
        adult_keypoints: Optional[np.ndarray],
        zone_centroid: Tuple[float, float],
        distance_m: float,
    ) -> float:
        """
        Compute a frame-level attention score and record it.
        Returns the raw (single-frame) score.
        """
        adult_cx = float((adult_bbox[0] + adult_bbox[2]) / 2)
        adult_cy = float((adult_bbox[1] + adult_bbox[3]) / 2)

        # Signal 1: Orientation
        if adult_keypoints is not None:
            facing = 1.0 if is_facing_zone(
                adult_keypoints,
                (adult_cx, adult_cy),
                zone_centroid,
                self.max_angle_deg,
            ) else 0.0
        else:
            facing = 0.0  # conservative: invisible face → not facing

        # Signal 2: Proximity
        proximity = 1.0 if distance_m <= self.proximity_m else max(
            0.0, 1.0 - (distance_m - self.proximity_m) / self.proximity_m
        )  # soft falloff beyond threshold

        # Signal 3: Line-of-sight (simplified)
        los = 1.0

        score = (
            self.w_orientation * facing
            + self.w_proximity * proximity
            + self.w_los * los
        )

        key = (adult_id, child_zone_name)
        if key not in self._windows:
            self._windows[key] = _AttentionWindow(self.window_s)
        self._windows[key].add(score)

        return score

    # ── Queries ──────────────────────────────────────────────────────────────

    def rolling_score(self, adult_id: int, child_zone_name: str) -> Optional[float]:
        w = self._windows.get((adult_id, child_zone_name))
        return w.mean if w else None

    def is_attentive(self, adult_id: int, child_zone_name: str) -> bool:
        score = self.rolling_score(adult_id, child_zone_name)
        if score is None:
            return False
        return score >= self.threshold

    # ── Maintenance ──────────────────────────────────────────────────────────

    def prune(self, active_adult_ids: Set[int]) -> None:
        """Remove windows for adults no longer being tracked."""
        stale = [k for k in self._windows if k[0] not in active_adult_ids]
        for k in stale:
            del self._windows[k]
