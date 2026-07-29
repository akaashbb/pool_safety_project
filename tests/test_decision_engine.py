"""
Unit tests for the alert decision table (all 8 rows from 05_SUPERVISION_LOGIC.md).

These tests use the supervision state machine and zone manager directly,
without requiring a camera or YOLO model.

Run with: python -m pytest tests/ -v
"""
import sys, os, queue, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from zone_logic.supervision_state import ZoneSupervisionRecord, SupervisionState


# ─────────────────────────────────────────────────────────────────────────────
# Helper: fast record with tiny timers
# ─────────────────────────────────────────────────────────────────────────────

def fast_record(zone="pool_deck"):
    return ZoneSupervisionRecord(
        zone_name=zone,
        inattention_window_s=0.01,
        unmonitored_dwell_s=0.01,
        alert_cooldown_s=0.0,
    )


def tick_until_alert(record, adult_present, adult_attentive, max_ticks=20):
    """Tick the state machine up to max_ticks times; return True if alert fired."""
    for _ in range(max_ticks):
        if record.update(adult_present=adult_present, adult_attentive=adult_attentive):
            return True
        time.sleep(0.02)
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Decision table: all 8 rows
# ─────────────────────────────────────────────────────────────────────────────

class TestDecisionTable:
    """
    Tests correspond directly to the 8-row table in 05_SUPERVISION_LOGIC.md.

    Row | Adults | Children | Attention state       | Alert?
    1   |   0    |    0     | N/A                   | No
    2   |  >=1   |    0     | N/A                   | No
    3   |   0    |   >=1    | N/A                   | YES
    4   |  >=1   |   >=1    | SUPERVISED            | No
    5   |  >=1   |   >=1    | INATTENTIVE (ok)      | No
    6   |  >=1   |   >=1    | INATTENTIVE (expired) | YES
    7   | water  | deck >=1 | —                     | YES (zone rule)
    8   | AMBIG  |   >=1    | Any                   | YES (no confirmed adult)
    """

    # Row 1: no adults, no children → no alert (zone resolved)
    def test_row1_no_adults_no_children_no_alert(self):
        r = fast_record()
        r.resolve()  # simulate empty zone
        # resolve() sets SUPERVISED; no children means engine calls resolve() each frame
        assert r.state == SupervisionState.SUPERVISED

    # Row 2: adults present, no children → no alert
    def test_row2_adults_only_no_alert(self):
        r = fast_record()
        # Engine resolves zone if no children; SUPERVISED = no alert
        r.update(adult_present=True, adult_attentive=True)
        assert r.state == SupervisionState.SUPERVISED

    # Row 3: no adult, children present → alert after dwell
    def test_row3_no_adult_children_alert(self):
        r = fast_record()
        # Start supervised, then adult leaves
        r.update(adult_present=True, adult_attentive=True)
        r.update(adult_present=False, adult_attentive=False)
        time.sleep(0.05)
        fired = r.update(adult_present=False, adult_attentive=False)
        assert fired, "Should alert: no adult, children in zone"

    # Row 4: adult present and attentive → no alert
    def test_row4_supervised_no_alert(self):
        r = fast_record()
        r.update(adult_present=True, adult_attentive=True)
        fired = r.update(adult_present=True, adult_attentive=True)
        assert not fired
        assert r.state == SupervisionState.SUPERVISED

    # Row 5: adult present but not yet expired inattentive timer → no alert
    def test_row5_inattentive_timer_not_expired_no_alert(self):
        r = ZoneSupervisionRecord(
            zone_name="pool_deck",
            inattention_window_s=99.0,  # very long timer — won't expire
            unmonitored_dwell_s=0.01,
            alert_cooldown_s=0.0,
        )
        r.update(adult_present=True, adult_attentive=True)   # SUPERVISED
        fired = r.update(adult_present=True, adult_attentive=False)  # INATTENTIVE_TIMER
        assert not fired
        assert r.state == SupervisionState.INATTENTIVE_TIMER

    # Row 6: adult present but inattentive timer expired → YES alert
    def test_row6_inattentive_timer_expired_alert(self):
        r = fast_record()
        r.update(adult_present=True, adult_attentive=True)
        r.update(adult_present=True, adult_attentive=False)
        time.sleep(0.05)
        fired = r.update(adult_present=True, adult_attentive=False)
        assert fired, "Should alert: adult inattentive beyond window"

    # Row 7: adult in water, children on deck → YES alert (tested via zone manager)
    def test_row7_adult_water_cannot_supervise_deck(self):
        from zone_logic.zones import Zone, ZoneManager
        from shapely.geometry import Polygon
        deck  = Zone("pool_deck",  Polygon([[0,0],[400,0],[400,300],[0,300]]),
                     adult_can_supervise_from=["pool_deck", "pool_water"])
        water = Zone("pool_water", Polygon([[50,50],[350,50],[350,250],[50,250]]),
                     adult_can_supervise_from=["pool_water"])  # NOT pool_deck
        mgr = ZoneManager([deck, water])

        # Adult in water cannot supervise deck
        assert not mgr.can_adult_supervise("pool_water", "pool_deck")
        # But adult in deck CAN supervise water
        assert mgr.can_adult_supervise("pool_deck", "pool_water")

    # Row 8: only AMBIGUOUS adult → treated as no confirmed adult → alert
    def test_row8_ambiguous_only_adult_alerts(self):
        # AMBIGUOUS adults don't count as supervising adults in the engine.
        # This is enforced in decision_engine.py: only ADULT_CONFIRMED counts.
        # Here we verify: if no confirmed adult, state machine fires.
        r = fast_record()
        r.update(adult_present=True, adult_attentive=True)  # was supervised
        # Adult leaves (ambiguous person doesn't count as adult)
        r.update(adult_present=False, adult_attentive=False)
        time.sleep(0.05)
        fired = r.update(adult_present=False, adult_attentive=False)
        assert fired, "AMBIGUOUS person should not suppress alert"


# ─────────────────────────────────────────────────────────────────────────────
# Extra: adult-in-water special case via zone supervision rules
# ─────────────────────────────────────────────────────────────────────────────

class TestAdultInWaterSpecialCase:
    def test_water_zone_cannot_supervise_deck(self):
        from zone_logic.zones import Zone, ZoneManager
        from shapely.geometry import Polygon
        deck  = Zone("pool_deck",  Polygon([[0,0],[400,0],[400,300],[0,300]]),
                     adult_can_supervise_from=["pool_deck"])  # NOT water
        water = Zone("pool_water", Polygon([[50,50],[350,50],[350,250],[50,250]]),
                     adult_can_supervise_from=["pool_water"])
        mgr = ZoneManager([deck, water])

        # Settings: adult_in_water_supervises_deck = False
        assert not mgr.can_adult_supervise("pool_water", "pool_deck")

    def test_water_adult_can_supervise_water(self):
        from zone_logic.zones import Zone, ZoneManager
        from shapely.geometry import Polygon
        water = Zone("pool_water", Polygon([[50,50],[350,50],[350,250],[50,250]]),
                     adult_can_supervise_from=["pool_water"])
        mgr = ZoneManager([water])
        assert mgr.can_adult_supervise("pool_water", "pool_water")


# ─────────────────────────────────────────────────────────────────────────────
# Alert cooldown prevents alert fatigue
# ─────────────────────────────────────────────────────────────────────────────

class TestAlertCooldown:
    def test_cooldown_suppresses_repeat(self):
        r = ZoneSupervisionRecord(
            zone_name="pool_deck",
            unmonitored_dwell_s=0.01,
            inattention_window_s=0.01,
            alert_cooldown_s=99.0,  # very long cooldown
        )
        r.update(adult_present=True, adult_attentive=True)
        r.update(adult_present=False, adult_attentive=False)
        time.sleep(0.05)
        first  = r.update(adult_present=False, adult_attentive=False)  # fires
        second = r.update(adult_present=False, adult_attentive=False)  # suppressed
        assert first
        assert not second

    def test_cooldown_allows_after_expiry(self):
        r = ZoneSupervisionRecord(
            zone_name="pool_deck",
            unmonitored_dwell_s=0.01,
            inattention_window_s=0.01,
            alert_cooldown_s=0.02,
        )
        r.update(adult_present=True, adult_attentive=True)
        r.update(adult_present=False, adult_attentive=False)
        time.sleep(0.05)
        r.update(adult_present=False, adult_attentive=False)  # first alert
        time.sleep(0.05)                                       # cooldown expires
        second = r.update(adult_present=False, adult_attentive=False)
        assert second
