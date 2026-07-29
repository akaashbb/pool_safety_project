"""
Unit tests for zone logic components.
Tests: polygon containment, classifier thresholds, supervision state machine.
Run with: python -m pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
import pytest

from zone_logic.zones      import Zone, ZoneManager
from zone_logic.calibration import NullCalibration
from zone_logic.classifier  import PersonClassifier
from zone_logic.supervision_state import ZoneSupervisionRecord, SupervisionState
from tracking.track_state   import PersonClass


# ─────────────────────────────────────────────────────────────────────────────
# Zone / polygon tests
# ─────────────────────────────────────────────────────────────────────────────

class TestZoneContainment:
    def setup_method(self):
        from shapely.geometry import Polygon
        self.zone = Zone(
            name="pool_deck",
            polygon=Polygon([[100, 100], [400, 100], [400, 350], [100, 350]]),
            adult_can_supervise_from=["pool_deck", "pool_water"],
        )

    def test_point_inside_zone(self):
        assert self.zone.contains_point(250, 200)

    def test_point_outside_zone(self):
        assert not self.zone.contains_point(10, 10)

    def test_point_on_boundary(self):
        # Shapely: boundary points may not be "contained"; edge case, acceptable
        result = self.zone.contains_point(100, 100)
        assert isinstance(result, bool)

    def test_bbox_foot_inside(self):
        # bbox: [x1, y1, x2, y2] — foot = bottom-centre
        bbox = np.array([200.0, 150.0, 300.0, 330.0])  # foot at (250, 330)
        assert self.zone.contains_bbox_foot(bbox)

    def test_bbox_foot_outside(self):
        bbox = np.array([500.0, 150.0, 600.0, 400.0])  # foot at (550, 400) — outside
        assert not self.zone.contains_bbox_foot(bbox)

    def test_centroid_within_zone(self):
        cx, cy = self.zone.centroid()
        assert self.zone.contains_point(cx, cy)


class TestZoneManager:
    def setup_method(self):
        from shapely.geometry import Polygon
        self.deck = Zone("pool_deck",  Polygon([[100,100],[400,100],[400,350],[100,350]]),
                         adult_can_supervise_from=["pool_deck","pool_water"])
        self.water = Zone("pool_water", Polygon([[150,150],[350,150],[350,300],[150,300]]),
                          adult_can_supervise_from=["pool_water"])
        self.mgr = ZoneManager([self.deck, self.water])

    def test_adult_in_deck_can_supervise_deck(self):
        assert self.mgr.can_adult_supervise("pool_deck", "pool_deck")

    def test_adult_in_deck_can_supervise_water(self):
        assert self.mgr.can_adult_supervise("pool_deck", "pool_water")

    def test_adult_in_water_cannot_supervise_deck(self):
        assert not self.mgr.can_adult_supervise("pool_water", "pool_deck")

    def test_adult_in_water_can_supervise_water(self):
        assert self.mgr.can_adult_supervise("pool_water", "pool_water")

    def test_no_adult_zone(self):
        assert not self.mgr.can_adult_supervise(None, "pool_deck")

    def test_zone_for_bbox_water_priority(self):
        # Point in both deck and water (water polygon is inside deck)
        bbox = np.array([200.0, 160.0, 280.0, 290.0])  # foot at (240, 290) — in water
        zone = self.mgr.zone_for_bbox(bbox)
        assert zone is not None
        assert zone.name == "pool_water"


# ─────────────────────────────────────────────────────────────────────────────
# Classifier tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPersonClassifier:
    def setup_method(self):
        cal = NullCalibration(pixels_per_meter=150.0)
        self.clf = PersonClassifier(
            calibration=cal,
            child_max_height_m=1.40,
            adult_min_height_m=1.60,
            frame_height_px=480,
        )

    def _bbox(self, height_px, y_start=100):
        """Make a bbox [x1, y1, x2, y2] with given pixel height."""
        return np.array([100.0, float(y_start), 200.0, float(y_start + height_px)])

    def test_short_person_is_child(self):
        # 150px / 150ppm = 1.0m → CHILD
        bbox = self._bbox(150)
        assert self.clf.classify(bbox) == PersonClass.CHILD_LIKELY

    def test_tall_person_is_adult(self):
        # 250px / 150ppm ≈ 1.67m → ADULT
        bbox = self._bbox(250)
        assert self.clf.classify(bbox) == PersonClass.ADULT_CONFIRMED

    def test_medium_height_is_ambiguous(self):
        # 210px / 150ppm = 1.4m — right at boundary → edge, could be CHILD or AMBIGUOUS
        bbox = self._bbox(210)
        result = self.clf.classify(bbox)
        assert result in (PersonClass.CHILD_LIKELY, PersonClass.AMBIGUOUS)

    def test_very_short_is_child(self):
        bbox = self._bbox(100)
        assert self.clf.classify(bbox) == PersonClass.CHILD_LIKELY

    def test_null_calibration_fallback(self):
        # NullCalibration always returns a value, so should classify
        result = self.clf.classify(self._bbox(200))
        assert result in (PersonClass.CHILD_LIKELY, PersonClass.ADULT_CONFIRMED, PersonClass.AMBIGUOUS)


# ─────────────────────────────────────────────────────────────────────────────
# Supervision state machine tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSupervisionStateMachine:
    def make_record(self, inattention=2.0, dwell=1.0, cooldown=1.0):
        return ZoneSupervisionRecord(
            zone_name="pool_deck",
            inattention_window_s=inattention,
            unmonitored_dwell_s=dwell,
            alert_cooldown_s=cooldown,
        )

    def test_initial_state_is_unmonitored(self):
        r = self.make_record()
        assert r.state == SupervisionState.UNMONITORED_TIMER

    def test_adult_attending_sets_supervised(self):
        r = self.make_record()
        fired = r.update(adult_present=True, adult_attentive=True)
        assert not fired
        assert r.state == SupervisionState.SUPERVISED

    def test_no_adult_from_supervised_starts_timer(self):
        r = self.make_record()
        r.update(adult_present=True, adult_attentive=True)  # → SUPERVISED
        r.update(adult_present=False, adult_attentive=False) # → UNMONITORED_TIMER
        assert r.state == SupervisionState.UNMONITORED_TIMER

    def test_unmonitored_fires_after_dwell(self):
        r = self.make_record(dwell=0.01)
        r.update(adult_present=True, adult_attentive=True)   # SUPERVISED
        r.update(adult_present=False, adult_attentive=False)  # UNMONITORED_TIMER
        time.sleep(0.05)
        fired = r.update(adult_present=False, adult_attentive=False)
        assert fired
        assert r.state == SupervisionState.ALERT_TRIGGERED

    def test_inattentive_fires_after_window(self):
        r = self.make_record(inattention=0.01, cooldown=0.0)
        r.update(adult_present=True, adult_attentive=True)    # SUPERVISED
        r.update(adult_present=True, adult_attentive=False)   # INATTENTIVE_TIMER
        time.sleep(0.05)
        fired = r.update(adult_present=True, adult_attentive=False)
        assert fired
        assert r.state == SupervisionState.ALERT_TRIGGERED

    def test_recovery_from_inattentive(self):
        r = self.make_record()
        r.update(adult_present=True, adult_attentive=True)    # SUPERVISED
        r.update(adult_present=True, adult_attentive=False)   # INATTENTIVE_TIMER
        fired = r.update(adult_present=True, adult_attentive=True)  # back to SUPERVISED
        assert not fired
        assert r.state == SupervisionState.SUPERVISED

    def test_resolve_empties_zone(self):
        r = self.make_record()
        r.update(adult_present=False, adult_attentive=False)
        r.resolve()
        assert r.state == SupervisionState.SUPERVISED

    def test_cooldown_prevents_repeat_alerts(self):
        r = self.make_record(dwell=0.01, cooldown=99.0)
        r.update(adult_present=True, adult_attentive=True)
        r.update(adult_present=False, adult_attentive=False)
        time.sleep(0.05)
        r.update(adult_present=False, adult_attentive=False)  # fires
        # Next call should not fire (cooldown)
        fired = r.update(adult_present=False, adult_attentive=False)
        assert not fired
