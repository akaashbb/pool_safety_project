"""
YOLOv8-Pose keypoint estimator.
Extracts 17 COCO body keypoints per person and matches them to
bounding boxes from the person detector by centroid proximity.
"""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# COCO keypoint indices (used across the codebase)
KP_NOSE           = 0
KP_LEFT_EYE       = 1
KP_RIGHT_EYE      = 2
KP_LEFT_EAR       = 3
KP_RIGHT_EAR      = 4
KP_LEFT_SHOULDER  = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW     = 7
KP_RIGHT_ELBOW    = 8
KP_LEFT_WRIST     = 9
KP_RIGHT_WRIST    = 10
KP_LEFT_HIP       = 11
KP_RIGHT_HIP      = 12
KP_LEFT_KNEE      = 13
KP_RIGHT_KNEE     = 14
KP_LEFT_ANKLE     = 15
KP_RIGHT_ANKLE    = 16

MATCH_TOLERANCE_PX = 120  # max centroid distance for bbox↔keypoint matching


class PoseEstimator:
    """
    Runs YOLOv8-pose inference and optionally matches keypoints to
    bounding boxes provided by the PersonDetector.
    """

    def __init__(self, model_path: str = "yolov8n-pose.pt", confidence: float = 0.40):
        from ultralytics import YOLO
        logger.info(f"Loading pose model: {model_path} (may download on first run)")
        self.model = YOLO(model_path)
        self.confidence = confidence

    def estimate(self, frame: np.ndarray) -> List[Optional[np.ndarray]]:
        """
        Run pose estimation on frame.
        Returns list of [17, 2] keypoint arrays (x, y) in pixel coordinates.
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        kps_list: List[np.ndarray] = []
        for r in results:
            if r.keypoints is None:
                continue
            kps = r.keypoints.xy.cpu().numpy()  # shape: [N, 17, 2]
            for kp in kps:
                kps_list.append(kp)
        return kps_list

    def match_to_bboxes(
        self,
        frame: np.ndarray,
        bboxes: List[np.ndarray],
    ) -> Dict[int, Optional[np.ndarray]]:
        """
        Matches pose keypoints to bounding boxes by shoulder-midpoint proximity.
        Returns {bbox_index: keypoints_array_or_None}.
        """
        matched: Dict[int, Optional[np.ndarray]] = {i: None for i in range(len(bboxes))}
        all_kps = self.estimate(frame)

        for kp in all_kps:
            ls = kp[KP_LEFT_SHOULDER]
            rs = kp[KP_RIGHT_SHOULDER]
            # Skip if both shoulders are zero (not detected)
            if ls[0] < 1 and rs[0] < 1:
                # Fall back to hip midpoint
                lh, rh = kp[KP_LEFT_HIP], kp[KP_RIGHT_HIP]
                if lh[0] < 1 and rh[0] < 1:
                    continue
                centroid_x = (lh[0] + rh[0]) / 2
                centroid_y = (lh[1] + rh[1]) / 2
            else:
                centroid_x = (ls[0] + rs[0]) / 2
                centroid_y = (ls[1] + rs[1]) / 2

            best_idx, best_dist = -1, float("inf")
            for i, bbox in enumerate(bboxes):
                bx = (bbox[0] + bbox[2]) / 2
                by = (bbox[1] + bbox[3]) / 2
                dist = ((bx - centroid_x) ** 2 + (by - centroid_y) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i

            if best_idx >= 0 and best_dist <= MATCH_TOLERANCE_PX:
                matched[best_idx] = kp

        return matched
