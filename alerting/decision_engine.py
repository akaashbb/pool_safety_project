"""
Alert Decision Engine.

Implements the 8-row decision table from 05_SUPERVISION_LOGIC.md:

 Adults | Children | Attention state          | Alert?
 -------+----------+--------------------------+-------
 0      | 0        | N/A                      | No
 >=1    | 0        | N/A                      | No
 0      | >=1      | N/A                      | YES (no adult)
 >=1    | >=1      | SUPERVISED               | No
 >=1    | >=1      | INATTENTIVE (timer OK)   | No
 >=1    | >=1      | INATTENTIVE (expired)    | YES
 water  | deck >=1 | —                        | YES (adult can't supervise deck from water)
 AMBIGU | >=1      | Any                      | YES (no confirmed adult)

For each zone per frame:
  1. Classify persons in zone (children / adults / ambiguous)
  2. Determine if any adult can supervise that zone
  3. Update attention scorer for each adult-child pair
  4. Run the zone's supervision state machine
  5. If state machine fires → save snapshot + push to alert queue
"""
import logging
import queue
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from tracking.track_state import PersonClass, TrackRecord, TrackStateStore
from zone_logic.zones import ZoneManager
from zone_logic.attention_scorer import AttentionScorer
from zone_logic.supervision_state import ZoneSupervisionRecord, SupervisionState

logger = logging.getLogger(__name__)

SNAPSHOT_DIR = Path("storage/snapshots")


# ─── Alert event ─────────────────────────────────────────────────────────────

class AlertEvent:
    __slots__ = (
        "camera_id", "event_type", "snapshot_path",
        "details", "timestamp", "acknowledged",
    )

    def __init__(
        self,
        camera_id: str,
        event_type: str,
        snapshot_path: str,
        details: dict,
    ):
        self.camera_id = camera_id
        self.event_type = event_type
        self.snapshot_path = snapshot_path
        self.details = details
        self.timestamp = datetime.utcnow().isoformat()
        self.acknowledged = False


# ─── Decision engine ─────────────────────────────────────────────────────────

class DecisionEngine:
    """
    Processes one frame worth of tracking data and fires alerts when warranted.
    One instance per camera.
    """

    def __init__(
        self,
        camera_id: str,
        zone_manager: ZoneManager,
        attention_scorer: AttentionScorer,
        alert_queue: "queue.Queue[AlertEvent]",
        settings: dict,
    ):
        self.camera_id = camera_id
        self.zones = zone_manager
        self.scorer = attention_scorer
        self.alert_queue = alert_queue
        self.settings = settings

        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        Path("storage").mkdir(exist_ok=True)

        # One supervision state machine per zone
        self._zone_states: Dict[str, ZoneSupervisionRecord] = {
            zone.name: ZoneSupervisionRecord(
                zone_name=zone.name,
                inattention_window_s=settings.get("inattention_alert_window_seconds", 8.0),
                unmonitored_dwell_s=settings.get("unmonitored_alert_dwell_seconds", 5.0),
                alert_cooldown_s=settings.get("alert_cooldown_seconds", 30.0),
            )
            for zone in zone_manager.all_zones()
        }

    # ── Main entry ────────────────────────────────────────────────────────────

    def process(
        self,
        frame: np.ndarray,
        track_store: TrackStateStore,
        keypoints_by_id: Dict[int, Optional[np.ndarray]],
    ) -> np.ndarray:
        """
        Evaluate supervision for every zone, fire alerts as needed.
        Returns the frame (unchanged — annotation is done in main.py).
        """
        records = track_store.all_records()
        active_adult_ids = {
            r.track_id for r in records
            if r.classification == PersonClass.ADULT_CONFIRMED
        }
        self.scorer.prune(active_adult_ids)

        for zone in self.zones.all_zones():
            self._process_zone(frame, zone, records, keypoints_by_id)

        return frame

    def _process_zone(self, frame, zone, records, keypoints_by_id):
        # ── Classify who is in this zone ─────────────────────────────────────
        children  = [r for r in records if r.in_zone and r.current_zone_name == zone.name
                     and r.classification == PersonClass.CHILD_LIKELY]
        ambiguous = [r for r in records if r.in_zone and r.current_zone_name == zone.name
                     and r.classification == PersonClass.AMBIGUOUS]
        adults    = [r for r in records if r.in_zone and r.current_zone_name == zone.name
                     and r.classification == PersonClass.ADULT_CONFIRMED]

        # Conservative: ambiguous counts as a possible child
        effective_children = children + ambiguous

        # No children → nothing to protect
        if not effective_children:
            self._zone_states[zone.name].resolve()
            return

        # ── Adults who CAN supervise this zone ────────────────────────────────
        supervising_adults: List[TrackRecord] = []
        for r in records:
            if r.classification != PersonClass.ADULT_CONFIRMED:
                continue
            adult_zone = r.current_zone_name
            # If adult is not in any zone, they can't supervise
            if adult_zone is None:
                continue
            if self.zones.can_adult_supervise(adult_zone, zone.name):
                supervising_adults.append(r)

        adult_present  = len(supervising_adults) > 0
        adult_attentive = False
        zone_centroid  = zone.centroid()

        # ── Attention scoring ─────────────────────────────────────────────────
        if adult_present:
            nearest_child = effective_children[0]
            child_bbox = (
                np.array(nearest_child.smoothed_bbox)
                if nearest_child.smoothed_bbox
                else nearest_child.recent_bboxes[-1]
                if nearest_child.recent_bboxes
                else np.zeros(4)
            )

            for adult in supervising_adults:
                adult_bbox = (
                    np.array(adult.smoothed_bbox)
                    if adult.smoothed_bbox
                    else adult.recent_bboxes[-1]
                    if adult.recent_bboxes
                    else np.zeros(4)
                )
                kp = keypoints_by_id.get(adult.track_id)
                dist_m = self._calibrated_dist(adult_bbox, child_bbox)

                self.scorer.update(
                    adult_id=adult.track_id,
                    child_zone_name=zone.name,
                    adult_bbox=adult_bbox,
                    adult_keypoints=kp,
                    zone_centroid=zone_centroid,
                    distance_m=dist_m,
                )

                if self.scorer.is_attentive(adult.track_id, zone.name):
                    adult_attentive = True
                    break

        # ── Proximity-based dynamic dwell ─────────────────────────────────────
        # How close is the nearest child to the water zone?
        # Closer = shorter timer before alert fires.
        water_zone = self.zones.get_zone("pool_water")
        min_dist_px = float("inf")
        for child in effective_children:
            child_bbox = (
                np.array(child.smoothed_bbox) if child.smoothed_bbox
                else child.recent_bboxes[-1] if child.recent_bboxes
                else None
            )
            if child_bbox is None:
                continue
            if water_zone is not None:
                dist_px = water_zone.distance_to_boundary_px(child_bbox)
                min_dist_px = min(min_dist_px, dist_px)
            elif zone.name == "pool_water":
                # Already in water → treat as distance 0
                min_dist_px = 0.0

        dwell_override      = self._proximity_dwell(min_dist_px)
        inattention_override = self._proximity_inattention(min_dist_px)

        # ── State machine tick ────────────────────────────────────────────────
        should_alert = self._zone_states[zone.name].update(
            adult_present=adult_present,
            adult_attentive=adult_attentive,
            dwell_override_s=dwell_override,
            inattention_override_s=inattention_override,
        )

        if should_alert:
            event_type = (
                "INATTENTIVE_ADULT"
                if adult_present and not adult_attentive
                else "UNMONITORED_CHILD"
            )
            snapshot_path = self._save_snapshot(frame, event_type)
            event = AlertEvent(
                camera_id=self.camera_id,
                event_type=event_type,
                snapshot_path=snapshot_path,
                details={
                    "zone":             zone.name,
                    "children_count":   len(effective_children),
                    "adults_count":     len(adults),
                    "adult_facing":     adult_attentive,
                    "child_dist_px":    round(min_dist_px, 1) if min_dist_px != float("inf") else None,
                    "dwell_used_s":     round(dwell_override, 2),
                    "supervision_state": str(self._zone_states[zone.name].state),
                },
            )
            try:
                self.alert_queue.put_nowait(event)
            except queue.Full:
                logger.error("Alert queue full — dropping event")

    def _calibrated_dist(self, bbox1, bbox2) -> float:
        """Rough pixel-based distance in metres (100px ≈ 1m default)."""
        c1x = float((bbox1[0] + bbox1[2]) / 2)
        c1y = float(bbox1[3])
        c2x = float((bbox2[0] + bbox2[2]) / 2)
        c2y = float(bbox2[3])
        px = ((c1x - c2x) ** 2 + (c1y - c2y) ** 2) ** 0.5
        return px / 100.0

    def _proximity_dwell(self, dist_px: float) -> float:
        """
        Map pixel distance from child to water zone boundary → alert dwell seconds.
        Closer child = shorter timer before UNMONITORED_CHILD alert fires.

        Distance scale (approx, 100px ≈ 1m with default calibration):
          Already in water (0px)    → 0.0 s  (immediate)
          Very close  (< 50px)     → 0.5 s
          Close       (< 100px)    → 1.5 s
          Medium      (< 200px)    → 3.0 s
          Far         (>= 200px)   → 5.0 s  (default)
        """
        if dist_px == float("inf") or dist_px is None:
            return self._zone_states[next(iter(self._zone_states))].unmonitored_dwell_s
        if dist_px == 0:
            return 0.0
        if dist_px < 50:
            return 0.5
        if dist_px < 100:
            return 1.5
        if dist_px < 200:
            return 3.0
        return 5.0

    def _proximity_inattention(self, dist_px: float) -> float:
        """
        Map pixel distance → inattention window seconds.
        Child close to water = adult must be watching NOW.

          0px (in water)   → 0.0 s  (immediate)
          < 50px           → 1.0 s
          < 100px          → 3.0 s
          < 200px          → 5.0 s
          >= 200px         → 8.0 s  (default)
        """
        if dist_px == float("inf") or dist_px is None:
            return self._zone_states[next(iter(self._zone_states))].inattention_window_s
        if dist_px == 0:
            return 0.0
        if dist_px < 50:
            return 1.0
        if dist_px < 100:
            return 3.0
        if dist_px < 200:
            return 5.0
        return 8.0

    def _save_snapshot(self, frame: np.ndarray, event_type: str) -> str:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        fname = f"{self.camera_id}_{event_type}_{ts}.jpg"
        path = SNAPSHOT_DIR / fname
        cv2.imwrite(str(path), frame)
        return str(path)

    def zone_state(self, zone_name: str) -> Optional[ZoneSupervisionRecord]:
        return self._zone_states.get(zone_name)
