"""
Supervision state machine per zone.

States (from 05_SUPERVISION_LOGIC.md):
  SUPERVISED        — adult confirmed attending; no alert
  INATTENTIVE_TIMER — adult present but rolling attention below threshold; timer running
  UNMONITORED_TIMER — no adult in zone; timer running
  ALERT_TRIGGERED   — timer expired; alert fired; continues alerting periodically

Transitions:
  adult_present + adult_attentive  → SUPERVISED (reset timer)
  adult_present + not attentive    → INATTENTIVE_TIMER → ALERT_TRIGGERED
  no adult                         → UNMONITORED_TIMER  → ALERT_TRIGGERED
  alert fired                      → ALERT_TRIGGERED (re-fires after cooldown)
  zone becomes empty of children   → resolve() → SUPERVISED
"""
import time
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class SupervisionState(str, Enum):
    SUPERVISED        = "SUPERVISED"
    INATTENTIVE_TIMER = "INATTENTIVE_TIMER"
    UNMONITORED_TIMER = "UNMONITORED_TIMER"
    ALERT_TRIGGERED   = "ALERT_TRIGGERED"


@dataclass
class ZoneSupervisionRecord:
    """State machine for one zone's supervision status."""

    zone_name: str
    state: SupervisionState = SupervisionState.UNMONITORED_TIMER

    # Configurable thresholds (populated from settings.yaml)
    inattention_window_s: float = 8.0   # seconds inattentive before alert
    unmonitored_dwell_s:  float = 5.0   # seconds with no adult before alert
    alert_cooldown_s:     float = 30.0  # minimum seconds between re-alerts

    _timer_start:          Optional[float] = field(default=None, repr=False)
    _last_alert_ts:        Optional[float] = field(default=None, repr=False)
    _current_dwell:        float = field(default=5.0,  repr=False)
    _current_inattention:  float = field(default=8.0,  repr=False)

    # ── Public interface ──────────────────────────────────────────────────────

    def update(
        self,
        adult_present: bool,
        adult_attentive: bool,
        dwell_override_s: Optional[float] = None,
        inattention_override_s: Optional[float] = None,
    ) -> bool:
        """
        Feed current supervision signals. Returns True if an alert should fire.

        dwell_override_s:        If set, overrides unmonitored_dwell_s for THIS
                                 frame only. Used to shorten the timer when a child
                                 is close to the water zone boundary.
        inattention_override_s:  Same but for the inattention window.
        """
        self._current_dwell      = dwell_override_s      or self.unmonitored_dwell_s
        self._current_inattention= inattention_override_s or self.inattention_window_s

        if adult_present and adult_attentive:
            return self._transition_to_supervised()

        elif adult_present and not adult_attentive:
            return self._handle_inattentive()

        else:  # no adult
            return self._handle_no_adult()


    def resolve(self) -> None:
        """Zone is now empty of children — reset to supervised state."""
        self.state = SupervisionState.SUPERVISED
        self._timer_start = None

    # ── Private transitions ──────────────────────────────────────────────────

    def _transition_to_supervised(self) -> bool:
        prev = self.state
        self.state = SupervisionState.SUPERVISED
        self._timer_start = None
        if prev != SupervisionState.SUPERVISED:
            logger.info(f"[{self.zone_name}] → SUPERVISED (adult attending)")
        return False

    def _handle_inattentive(self) -> bool:
        if self.state == SupervisionState.SUPERVISED:
            self.state = SupervisionState.INATTENTIVE_TIMER
            self._timer_start = time.monotonic()
            logger.info(f"[{self.zone_name}] → INATTENTIVE_TIMER (adult not attending)")
            return False

        if self.state == SupervisionState.UNMONITORED_TIMER:
            # Adult arrived but isn't attending yet
            self.state = SupervisionState.INATTENTIVE_TIMER
            self._timer_start = time.monotonic()
            return False

        if self.state == SupervisionState.INATTENTIVE_TIMER:
            if self._timer_expired(self._current_inattention):
                return self._fire_alert("INATTENTIVE_ADULT")
            return False

        if self.state == SupervisionState.ALERT_TRIGGERED:
            return self._maybe_re_alert()

        return False

    def _handle_no_adult(self) -> bool:
        if self.state in (
            SupervisionState.SUPERVISED,
            SupervisionState.INATTENTIVE_TIMER,
        ):
            self.state = SupervisionState.UNMONITORED_TIMER
            self._timer_start = time.monotonic()
            logger.info(f"[{self.zone_name}] → UNMONITORED_TIMER (no adult in zone)")
            return False

        if self.state == SupervisionState.UNMONITORED_TIMER:
            if self._timer_expired(self._current_dwell):
                return self._fire_alert("UNMONITORED_CHILD")
            return False

        if self.state == SupervisionState.ALERT_TRIGGERED:
            return self._maybe_re_alert()

        return False

    def _fire_alert(self, reason: str) -> bool:
        if not self._can_alert():
            return False
        self.state = SupervisionState.ALERT_TRIGGERED
        self._last_alert_ts = time.monotonic()
        logger.warning(f"[{self.zone_name}] ALERT FIRED — {reason}")
        return True

    def _maybe_re_alert(self) -> bool:
        if self._can_alert():
            self._last_alert_ts = time.monotonic()
            logger.warning(f"[{self.zone_name}] ALERT RE-FIRED")
            return True
        return False

    def _timer_expired(self, threshold: float) -> bool:
        if self._timer_start is None:
            return False
        return (time.monotonic() - self._timer_start) >= threshold

    def _can_alert(self) -> bool:
        if self._last_alert_ts is None:
            return True
        return (time.monotonic() - self._last_alert_ts) >= self.alert_cooldown_s

    @property
    def timer_elapsed_s(self) -> float:
        if self._timer_start is None:
            return 0.0
        return time.monotonic() - self._timer_start
