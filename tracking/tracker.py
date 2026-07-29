"""
Tracker: thin wrapper kept for architectural clarity.
ByteTrack is invoked via PersonDetector.track() directly
(ultralytics handles ByteTrack internally via model.track()).

This module re-exports the tracking interface so zone_logic and
decision_engine can import from a single tracking namespace.
"""
from detection.person_detector import PersonDetector, Detection
from tracking.track_state      import TrackStateStore, TrackRecord, PersonClass

__all__ = ["PersonDetector", "Detection", "TrackStateStore", "TrackRecord", "PersonClass"]
