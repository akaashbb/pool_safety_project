"""
Pool Safety Monitoring System — Main Entry Point

Usage:
    python main.py

Starts:
  1. Camera processing loop (background thread)
  2. FastAPI server + dashboard (main thread, port 8000)

Open http://localhost:8000 in your browser after starting.
Press Ctrl+C to stop.

Demo uses your webcam (device 0). To use an IP camera, set source in
config/cameras.yaml to your RTSP URL.
"""
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import yaml

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ── Load config ───────────────────────────────────────────────────────────────
def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

_cfg_dir = Path(__file__).parent / "config"
CAM_CFG  = load_yaml(str(_cfg_dir / "cameras.yaml"))
SETTINGS = load_yaml(str(_cfg_dir / "settings.yaml"))

PIPE_SETTINGS = SETTINGS.get("pipeline", {})
SUP_SETTINGS  = SETTINGS.get("supervision", {})
CLF_SETTINGS  = SETTINGS.get("classification", {})

TARGET_FPS    = float(PIPE_SETTINGS.get("target_fps", 8.0))
DET_CONF      = float(PIPE_SETTINGS.get("detection_confidence", 0.40))

_proj_root    = Path(__file__).parent
DET_MODEL     = PIPE_SETTINGS.get("detection_model", "yolov8n.pt")
POSE_MODEL    = PIPE_SETTINGS.get("pose_model", "yolov8n-pose.pt")

if not Path(DET_MODEL).is_absolute():
    DET_MODEL = str(_proj_root / DET_MODEL)
if not Path(POSE_MODEL).is_absolute():
    POSE_MODEL = str(_proj_root / POSE_MODEL)

# ── Imports (after sys.path is correct) ──────────────────────────────────────
from ingestion.camera_stream import CameraStream
from ingestion.frame_sampler  import FrameSampler
from detection.person_detector import PersonDetector
from detection.pose_estimator  import PoseEstimator
from tracking.track_state      import TrackStateStore, PersonClass
from zone_logic.calibration    import Calibration, NullCalibration
from zone_logic.zones          import Zone, ZoneManager
from zone_logic.classifier     import PersonClassifier
from zone_logic.attention_scorer import AttentionScorer
from zone_logic.supervision_state import ZoneSupervisionRecord
from alerting.decision_engine  import DecisionEngine
from alerting.queue_worker     import start_worker
from api.routes.cameras        import update_camera_status
from api.main                  import app, update_latest_frame
from api.models.db             import init_db, get_session

# ── Colour palette for annotations ───────────────────────────────────────────
COLOUR = {
    PersonClass.CHILD_LIKELY:    (0,  80, 255),  # red-orange
    PersonClass.ADULT_CONFIRMED: (0, 200,  80),  # green
    PersonClass.AMBIGUOUS:       (0, 200, 220),  # yellow
}
STATE_COLOUR = {
    "SUPERVISED":        (0, 200, 80),
    "INATTENTIVE_TIMER": (0, 180, 230),
    "UNMONITORED_TIMER": (0, 130, 255),
    "ALERT_TRIGGERED":   (0,  50, 240),
}


# ── Build components for one camera ──────────────────────────────────────────
def build_zone_manager(cam_cfg: dict) -> ZoneManager:
    zones = []
    for name, zcfg in cam_cfg.get("zones", {}).items():
        zones.append(Zone.from_config(name, zcfg))
    return ZoneManager(zones)


def build_calibration(cam_cfg: dict):
    cal_cfg = cam_cfg.get("calibration", {})
    px_pts  = cal_cfg.get("pixel_points", [])
    wd_pts  = cal_cfg.get("world_points", [])
    if len(px_pts) >= 4 and len(wd_pts) >= 4:
        return Calibration(px_pts, wd_pts)
    ppm = float(CLF_SETTINGS.get("pixels_per_meter_fallback", 150.0))
    logger.warning(f"[{cam_cfg['id']}] No calibration points — using NullCalibration ({ppm}px/m)")
    return NullCalibration(ppm)


# ── Frame annotation ─────────────────────────────────────────────────────────
def annotate_frame(
    frame: np.ndarray,
    track_store: TrackStateStore,
    zone_manager: ZoneManager,
    decision_engine: DecisionEngine,
    sampler: FrameSampler,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # Draw zones
    for zone in zone_manager.all_zones():
        pts = np.array(zone.draw_points(), dtype=np.int32)
        state_rec = decision_engine.zone_state(zone.name)
        state_str = state_rec.state if state_rec else "SUPERVISED"
        colour = STATE_COLOUR.get(state_str, (100, 100, 100))

        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], colour)
        cv2.addWeighted(overlay, 0.10, out, 0.90, 0, out)
        cv2.polylines(out, [pts], True, colour, 2)

        # Zone label
        cx, cy = zone.centroid()
        cv2.putText(out, f"{zone.name} [{state_str}]",
                    (int(cx) - 60, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, colour, 1, cv2.LINE_AA)

    # Draw tracked persons
    for rec in track_store.all_records():
        if not rec.recent_bboxes:
            continue
        bbox = list(rec.recent_bboxes[-1])
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        col = COLOUR.get(rec.classification, (150, 150, 150))

        # Bounding box
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)

        # Label
        label = f"ID:{rec.track_id} {rec.classification.split('_')[0]}"
        if rec.in_zone:
            label += f" {rec.dwell_seconds:.1f}s"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.rectangle(out, (x1, y1 - lh - 8), (x1 + lw + 4, y1), col, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    # HUD
    fps_txt = f"Pipeline: {sampler.actual_fps:.1f} fps"
    count_c = sum(1 for r in track_store.all_records() if r.classification == PersonClass.CHILD_LIKELY)
    count_a = sum(1 for r in track_store.all_records() if r.classification == PersonClass.ADULT_CONFIRMED)
    cv2.putText(out, fps_txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
    cv2.putText(out, f"Children:{count_c}  Adults:{count_a}", (8, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

    return out


# ── Camera processing loop ────────────────────────────────────────────────────
def camera_loop(cam_cfg: dict, alert_queue: queue.Queue):
    cam_id = cam_cfg["id"]
    source = cam_cfg.get("source", 0)
    # Convert "0" strings from YAML to int
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    elif isinstance(source, str) and "://" not in source:
        # Resolve relative file path relative to project root
        resolved = Path(__file__).parent / source
        if resolved.exists():
            source = str(resolved)

    logger.info(f"[{cam_id}] Initialising components…")

    detector    = PersonDetector(
        DET_MODEL,
        DET_CONF,
        mode=PIPE_SETTINGS.get("detection_mode", "standard"),
        class_adult=int(PIPE_SETTINGS.get("custom_class_adult", 0)),
        class_child=int(PIPE_SETTINGS.get("custom_class_child", 1)),
    )
    pose_est    = PoseEstimator(POSE_MODEL, DET_CONF)
    track_store = TrackStateStore()
    calibration = build_calibration(cam_cfg)
    zone_mgr    = build_zone_manager(cam_cfg)
    classifier  = PersonClassifier(
        calibration,
        child_max_height_m=float(CLF_SETTINGS.get("child_max_height_m", 1.40)),
        adult_min_height_m=float(CLF_SETTINGS.get("adult_min_height_m", 1.60)),
    )
    scorer = AttentionScorer(
        w_orientation=float(SUP_SETTINGS.get("attention_score_weights", {}).get("orientation", 0.50)),
        w_proximity=float(SUP_SETTINGS.get("attention_score_weights", {}).get("proximity", 0.35)),
        w_los=float(SUP_SETTINGS.get("attention_score_weights", {}).get("line_of_sight", 0.15)),
        proximity_threshold_m=float(SUP_SETTINGS.get("adult_proximity_threshold_meters", 3.5)),
        max_angle_deg=float(SUP_SETTINGS.get("adult_facing_max_angle_deg", 75.0)),
        window_seconds=float(SUP_SETTINGS.get("inattention_alert_window_seconds", 8.0)),
        score_threshold=float(SUP_SETTINGS.get("attention_score_threshold", 0.45)),
    )
    engine = DecisionEngine(cam_id, zone_mgr, scorer, alert_queue, SUP_SETTINGS)
    sampler = FrameSampler(TARGET_FPS)

    stream = CameraStream(source, cam_id)
    if not stream.open():
        logger.error(f"[{cam_id}] Cannot open camera. Check config/cameras.yaml source.")
        update_camera_status(cam_id, online=False)
        update_latest_frame(None)
        return

    frame_w, frame_h = stream.frame_size()
    classifier.frame_height_px = frame_h

    logger.info(f"[{cam_id}] Camera loop running — {frame_w}x{frame_h} @ target {TARGET_FPS}fps")
    update_camera_status(cam_id, online=True, fps=0.0)

    while True:
        ok, frame = stream.read()
        if not ok:
            logger.warning(f"[{cam_id}] Stream lost — retrying in 3s…")
            update_camera_status(cam_id, online=False)
            update_latest_frame(None)
            time.sleep(3)
            stream.release()
            if not stream.open():
                continue
            update_camera_status(cam_id, online=True)
            continue

        if not sampler.should_process():
            # Still update MJPEG stream with raw frame at low cost
            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            update_latest_frame(jpeg.tobytes())
            continue

        # ── Detection + tracking ──────────────────────────────────────────
        detections = detector.track(frame)

        # ── Pose estimation ───────────────────────────────────────────────
        bboxes = [d.bbox for d in detections]
        kp_map: Dict[int, Optional[np.ndarray]] = {}  # track_id → keypoints

        if bboxes:
            idx_to_kp = pose_est.match_to_bboxes(frame, bboxes)
            for i, det in enumerate(detections):
                if det.track_id is not None:
                    kp_map[det.track_id] = idx_to_kp.get(i)

        # ── Update track state ────────────────────────────────────────────
        track_store.prune_stale()

        valid_dets = [d for d in detections if d.track_id is not None]

        # Build keypoints list aligned with valid_dets
        kp_list_for_group = []
        for det in valid_dets:
            kp_list_for_group.append(kp_map.get(det.track_id))

        # classify_group uses relative height (Strategy 3) when >= 2 people in frame
        # If detector is in custom_two_class mode, direct_class overrides classifier.
        has_direct = any(d.direct_class is not None for d in valid_dets)

        if has_direct:
            # Custom model — use its classification directly
            group_classes = [
                d.direct_class if d.direct_class is not None else PersonClass.AMBIGUOUS
                for d in valid_dets
            ]
        else:
            # Heuristic classifier (standard mode)
            group_classes = classifier.classify_group(
                [d.bbox for d in valid_dets],
                kp_list_for_group,
            )

        for det, cls in zip(valid_dets, group_classes):
            rec = track_store[det.track_id]
            rec.update_bbox(det.bbox)
            rec.classification = cls

            # Zone membership
            zone = zone_mgr.zone_for_bbox(det.bbox)
            if zone:
                rec.enter_zone(zone.name)
            else:
                rec.exit_zone()

        # ── Decision engine ───────────────────────────────────────────────
        engine.process(frame, track_store, kp_map)

        # ── Annotate + stream ─────────────────────────────────────────────
        annotated = annotate_frame(frame, track_store, zone_mgr, engine, sampler)
        _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        update_latest_frame(jpeg.tobytes())

        # Update camera status with current FPS
        update_camera_status(cam_id, online=True, fps=sampler.actual_fps)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("  Pool Safety Monitoring System")
    logger.info("  Dashboard: http://localhost:8000")
    logger.info("=" * 60)

    # Ensure storage dirs exist
    Path("storage/snapshots").mkdir(parents=True, exist_ok=True)

    # Init database
    init_db()
    logger.info("Database initialised")

    # Alert queue (bounded to prevent memory bloat)
    alert_queue: queue.Queue = queue.Queue(maxsize=100)

    # Start alert worker
    start_worker(alert_queue, db_session_factory=get_session)

    # Start one camera thread per camera in config
    cam_threads = []
    for cam_cfg in CAM_CFG.get("cameras", []):
        t = threading.Thread(
            target=camera_loop,
            args=(cam_cfg, alert_queue),
            daemon=True,
            name=f"cam-{cam_cfg['id']}",
        )
        t.start()
        cam_threads.append(t)
        logger.info(f"Camera thread started: {cam_cfg['id']}")

    # Start FastAPI (blocks until Ctrl+C)
    import uvicorn
    api_cfg = SETTINGS.get("api", {})
    host    = api_cfg.get("host", "0.0.0.0")
    port    = int(api_cfg.get("port", 8000))

    logger.info(f"Starting API server on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
