"""
Per-track state: dwell time, zone membership, classification history.
"""
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Import here to avoid circular — classifier sets this after init
from enum import Enum


class PersonClass(str, Enum):
    CHILD_LIKELY    = "CHILD_LIKELY"
    ADULT_CONFIRMED = "ADULT_CONFIRMED"
    AMBIGUOUS       = "AMBIGUOUS"


@dataclass
class TrackRecord:
    """All runtime state for one tracked person (identified by track_id)."""

    track_id: int
    classification: PersonClass = PersonClass.AMBIGUOUS

    # Zone membership
    in_zone: bool = False                    # in the primary danger zone
    in_water_zone: bool = False              # in the pool-water sub-zone
    current_zone_name: Optional[str] = None

    # Dwell timing
    zone_entry_time: Optional[float] = None
    last_seen: float = field(default_factory=time.monotonic)

    # Recent bounding boxes (last 30 frames) for smoothing
    recent_bboxes: deque = field(default_factory=lambda: deque(maxlen=30))

    def update_bbox(self, bbox) -> None:
        self.recent_bboxes.append(bbox)
        self.last_seen = time.monotonic()

    def enter_zone(self, zone_name: str) -> None:
        if not self.in_zone:
            self.in_zone = True
            self.current_zone_name = zone_name
            self.zone_entry_time = time.monotonic()
        if zone_name == "pool_water":
            self.in_water_zone = True

    def exit_zone(self) -> None:
        self.in_zone = False
        self.in_water_zone = False
        self.current_zone_name = None
        self.zone_entry_time = None

    @property
    def dwell_seconds(self) -> float:
        if self.in_zone and self.zone_entry_time is not None:
            return time.monotonic() - self.zone_entry_time
        return 0.0

    @property
    def smoothed_bbox(self):
        """Average of recent bounding boxes for stable measurements."""
        if not self.recent_bboxes:
            return None
        arr = list(self.recent_bboxes)
        return [sum(b[i] for b in arr) / len(arr) for i in range(4)]


class TrackStateStore:
    """
    Dict of {track_id: TrackRecord} for all currently active tracks.
    Automatically prunes records for tracks not seen recently.
    """

    STALE_TIMEOUT_S = 5.0  # seconds before a lost track is removed

    def __init__(self):
        self._records: Dict[int, TrackRecord] = {}

    def get_or_create(self, track_id: int) -> TrackRecord:
        if track_id not in self._records:
            self._records[track_id] = TrackRecord(track_id=track_id)
        return self._records[track_id]

    def prune_stale(self) -> None:
        now = time.monotonic()
        stale = [
            tid for tid, r in self._records.items()
            if now - r.last_seen > self.STALE_TIMEOUT_S
        ]
        for tid in stale:
            del self._records[tid]

    def all_records(self) -> List[TrackRecord]:
        return list(self._records.values())

    def active_ids(self) -> List[int]:
        return list(self._records.keys())

    def __getitem__(self, track_id: int) -> TrackRecord:
        return self.get_or_create(track_id)

    def __len__(self) -> int:
        return len(self._records)
