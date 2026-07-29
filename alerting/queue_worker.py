"""
Alert queue worker.

Runs in a background daemon thread. Drains the alert queue and dispatches
each AlertEvent to:
  1. In-memory alert log  (read by FastAPI dashboard endpoint)
  2. Firebase push (stub)
  3. Twilio SMS (stub)
  4. SQLite database (if db_session_factory is provided)

Using a queue decouples the real-time video pipeline from potentially slow
notification delivery (see 03_ARCHITECTURE_AND_STRUCTURE.md §6).
"""
import logging
import queue
import threading
from typing import Callable, List, Optional

from alerting.notifier_firebase import send_push
from alerting.notifier_twilio import send_sms

logger = logging.getLogger(__name__)

# ─── Shared in-memory alert log (thread-safe) ────────────────────────────────
# FastAPI reads from this list. Newest alert is at index 0.

_alert_log: List[dict] = []
_log_lock   = threading.Lock()
_next_id    = 1


def get_alert_log(limit: int = 100) -> List[dict]:
    with _log_lock:
        return list(_alert_log[:limit])


def acknowledge_alert(alert_id: int) -> bool:
    with _log_lock:
        for a in _alert_log:
            if a["id"] == alert_id:
                a["acknowledged"] = True
                return True
    return False


# ─── Worker ──────────────────────────────────────────────────────────────────

def start_worker(
    alert_queue: "queue.Queue",
    db_session_factory: Optional[Callable] = None,
) -> threading.Thread:
    """Start the queue consumer in a daemon thread. Returns the thread."""
    t = threading.Thread(
        target=_loop,
        args=(alert_queue, db_session_factory),
        daemon=True,
        name="alert-worker",
    )
    t.start()
    logger.info("Alert queue worker started")
    return t


def _loop(alert_queue: "queue.Queue", db_session_factory):
    while True:
        try:
            event = alert_queue.get(timeout=1.0)
            _dispatch(event, db_session_factory)
        except queue.Empty:
            continue
        except Exception:
            logger.exception("Unhandled error in alert worker")


def _dispatch(event, db_session_factory):
    global _next_id

    # 1. Write to in-memory log
    with _log_lock:
        record = {
            "id":            _next_id,
            "timestamp":     event.timestamp,
            "camera_id":     event.camera_id,
            "event_type":    event.event_type,
            "snapshot_path": event.snapshot_path,
            "details":       event.details,
            "acknowledged":  False,
        }
        _alert_log.insert(0, record)
        _next_id += 1
        if len(_alert_log) > 500:
            _alert_log.pop()

    # 2. Push notification (stub)
    try:
        send_push(event)
    except Exception:
        logger.exception("Firebase push failed")

    # 3. SMS (stub)
    try:
        send_sms(event)
    except Exception:
        logger.exception("Twilio SMS failed")

    # 4. DB persistence
    if db_session_factory is not None:
        try:
            _persist(event, db_session_factory)
        except Exception:
            logger.exception("DB persist failed")

    logger.info(
        f"Alert dispatched: {event.event_type} | "
        f"camera={event.camera_id} | {event.timestamp}"
    )


def _persist(event, db_session_factory):
    from api.models.db import AlertModel
    with db_session_factory() as session:
        row = AlertModel(
            timestamp=event.timestamp,
            camera_id=event.camera_id,
            event_type=event.event_type,
            snapshot_path=event.snapshot_path,
            details=str(event.details),
            acknowledged=False,
        )
        session.add(row)
        session.commit()
