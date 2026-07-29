"""
Pixel-to-real-world coordinate mapping via OpenCV homography.

Calibration reference points are specified per-camera in cameras.yaml.
A NullCalibration fallback is provided for webcam demos without measured points.
"""
import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class Calibration:
    """
    Maps pixel coordinates to real-world metres using a homography
    computed from 4 known pixel↔world point pairs.

    Reference: cameras.yaml calibration.pixel_points / calibration.world_points
    """

    def __init__(
        self,
        pixel_points: List[List[float]],
        world_points: List[List[float]],
    ):
        if len(pixel_points) < 4 or len(world_points) < 4:
            logger.warning("Fewer than 4 calibration points — falling back to NullCalibration")
            self._H = None
            return

        src = np.array(pixel_points, dtype=np.float32)
        dst = np.array(world_points, dtype=np.float32)
        self._H, status = cv2.findHomography(src, dst)

        if self._H is None:
            logger.error("findHomography failed — falling back to pixel distances")
        else:
            logger.info("Camera calibration homography computed successfully")

    def pixel_to_world(self, px: float, py: float) -> Tuple[float, float]:
        """Convert a pixel (x, y) to real-world metres (x, y)."""
        if self._H is None:
            return px / 100.0, py / 100.0  # crude fallback
        pt = np.array([[[px, py]]], dtype=np.float32)
        world = cv2.perspectiveTransform(pt, self._H)
        return float(world[0, 0, 0]), float(world[0, 0, 1])

    def bbox_height_pixels(self, bbox: np.ndarray) -> float:
        return float(bbox[3] - bbox[1])

    def estimate_real_height_m(self, bbox: np.ndarray) -> Optional[float]:
        """
        Estimates real-world standing height from bounding box.
        Uses foot point (bottom-centre) and head point (top-centre).
        """
        if self._H is None:
            return None
        foot_x = float((bbox[0] + bbox[2]) / 2)
        foot_y = float(bbox[3])
        head_x = float((bbox[0] + bbox[2]) / 2)
        head_y = float(bbox[1])

        fw = self.pixel_to_world(foot_x, foot_y)
        hw = self.pixel_to_world(head_x, head_y)
        h = ((fw[0] - hw[0]) ** 2 + (fw[1] - hw[1]) ** 2) ** 0.5
        return h if h > 0 else None

    def distance_m(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """Real-world distance (metres) between foot points of two bboxes."""
        c1 = self.pixel_to_world((bbox1[0] + bbox1[2]) / 2, float(bbox1[3]))
        c2 = self.pixel_to_world((bbox2[0] + bbox2[2]) / 2, float(bbox2[3]))
        return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5


class NullCalibration(Calibration):
    """
    Fallback when no real calibration data is provided.
    Converts pixel distances to metres using a fixed pixels-per-metre ratio.
    Results are approximate — use for webcam demos only.
    """

    def __init__(self, pixels_per_meter: float = 150.0):
        self._H = None
        self._ppm = max(pixels_per_meter, 1.0)

    def pixel_to_world(self, px: float, py: float) -> Tuple[float, float]:
        return px / self._ppm, py / self._ppm

    def estimate_real_height_m(self, bbox: np.ndarray) -> Optional[float]:
        return float(bbox[3] - bbox[1]) / self._ppm

    def distance_m(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        c1x = (bbox1[0] + bbox1[2]) / 2
        c1y = float(bbox1[3])
        c2x = (bbox2[0] + bbox2[2]) / 2
        c2y = float(bbox2[3])
        px_dist = ((c1x - c2x) ** 2 + (c1y - c2y) ** 2) ** 0.5
        return px_dist / self._ppm
