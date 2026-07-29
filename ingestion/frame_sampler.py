"""
FPS throttle: limits how many frames per second are sent for processing.
Avoids over-saturating the GPU/CPU while still catching events in time.
"""
import time


class FrameSampler:
    """
    Returns True from should_process() at most `target_fps` times per second.
    All other calls return False immediately (no sleep, no blocking).
    """

    def __init__(self, target_fps: float = 8.0):
        self.target_fps = target_fps
        self._interval = 1.0 / max(target_fps, 0.1)
        self._last_pass = 0.0
        self._processed = 0
        self._start = time.monotonic()

    def should_process(self) -> bool:
        now = time.monotonic()
        if now - self._last_pass >= self._interval:
            self._last_pass = now
            self._processed += 1
            return True
        return False

    @property
    def actual_fps(self) -> float:
        elapsed = time.monotonic() - self._start
        if elapsed < 0.001:
            return 0.0
        return self._processed / elapsed
