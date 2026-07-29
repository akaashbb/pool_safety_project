"""
Alert API routes.

GET  /api/alerts                — list most recent alerts
GET  /api/alerts/{id}           — single alert detail
POST /api/alerts/{id}/acknowledge
"""
from fastapi import APIRouter, HTTPException

from alerting.queue_worker import get_alert_log, acknowledge_alert, _alert_log, _log_lock

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


@router.get("")
def list_alerts(limit: int = 50):
    """Return the most recent `limit` alerts, newest first."""
    return get_alert_log(limit=limit)


@router.get("/{alert_id}")
def get_alert(alert_id: int):
    with _log_lock:
        for a in _alert_log:
            if a["id"] == alert_id:
                return a
    raise HTTPException(status_code=404, detail="Alert not found")


@router.post("/{alert_id}/acknowledge")
def ack_alert(alert_id: int):
    if acknowledge_alert(alert_id):
        return {"status": "ok", "id": alert_id}
    raise HTTPException(status_code=404, detail="Alert not found")
