"""
FastAPI application.

Serves:
  - GET /                  → dashboard HTML
  - GET /video_feed        → MJPEG live camera stream
  - GET /snapshots/{file}  → alert snapshot images
  - GET /api/alerts        → alert list (JSON)
  - GET /api/cameras       → camera status (JSON)

The MJPEG stream reads from a shared `latest_frame` bytearray that is
written by the camera processing loop running in a background thread.
"""
import io
import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api.routes.alerts  import router as alerts_router
from api.routes.cameras import router as cameras_router

app = FastAPI(title="Pool Safety Monitor", version="1.0.0")

# ── Shared state (written by camera thread, read by MJPEG endpoint) ──────────
_frame_lock  = threading.Lock()
_latest_jpeg: Optional[bytes] = None   # latest annotated frame as JPEG bytes


def update_latest_frame(jpeg_bytes: Optional[bytes]) -> None:
    global _latest_jpeg
    with _frame_lock:
        _latest_jpeg = jpeg_bytes


def get_latest_frame() -> Optional[bytes]:
    with _frame_lock:
        return _latest_jpeg


# ── Routes ────────────────────────────────────────────────────────────────────

app.include_router(alerts_router)
app.include_router(cameras_router)

# Serve snapshot images
_snapshot_dir = Path("storage/snapshots")
_snapshot_dir.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(_snapshot_dir)), name="snapshots")


@app.get("/", response_class=HTMLResponse)
def dashboard():
    """Serve the security staff dashboard."""
    html_path = Path(__file__).parent.parent / "dashboard" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/video_feed")
def video_feed():
    """MJPEG live stream endpoint."""
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def _mjpeg_generator():
    import time
    from api.routes.cameras import get_all_statuses
    
    start_time = time.time()
    while True:
        statuses = get_all_statuses()
        is_any_cam_online = any(cam.get("online", False) for cam in statuses)
        
        jpeg = get_latest_frame()
        if jpeg is None:
            # If camera is registered and offline, or timeout waiting (10s)
            if (statuses and not is_any_cam_online) or (time.time() - start_time > 10.0):
                break
            time.sleep(0.05)
            continue
            
        # Reset timeout once we get a frame
        start_time = time.time()
        
        # Stop stream if camera goes offline during streaming
        if statuses and not is_any_cam_online:
            break
            
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg
            + b"\r\n"
        )
        time.sleep(1 / 15)  # stream at up to 15 fps
