"""
Camera status API routes.

GET /api/cameras — list all cameras and their online/fps status
"""
import threading
from fastapi import APIRouter

router = APIRouter(prefix="/api/cameras", tags=["cameras"])

_status: dict = {}
_lock = threading.Lock()


def update_camera_status(camera_id: str, online: bool, fps: float = 0.0) -> None:
    """Called by the camera loop in main.py to report current status."""
    with _lock:
        _status[camera_id] = {
            "camera_id": camera_id,
            "online":    online,
            "fps":       round(fps, 1),
        }


def get_all_statuses() -> list:
    with _lock:
        return list(_status.values())


@router.get("")
def list_cameras():
    """Return status for all known cameras."""
    return get_all_statuses()
