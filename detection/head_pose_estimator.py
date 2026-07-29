"""
Torso-orientation estimator using shoulder keypoints from YOLOv8-Pose.

Estimates which direction a person's body is facing and whether they
are oriented toward a target zone. Used for the adult attention signal.

Why torso, not face: from poolside cameras (overhead, wide-angle),
face landmarks are often unreliable. Shoulder orientation is visible
from many more angles and camera heights.
"""
import math
from typing import Optional, Tuple

import numpy as np

# COCO keypoint indices (re-exported for convenience)
KP_LEFT_SHOULDER  = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP       = 11
KP_RIGHT_HIP      = 12


def estimate_facing_angle(keypoints: np.ndarray) -> Optional[float]:
    """
    Estimates the direction the person's torso is facing.

    Uses the perpendicular to the left→right shoulder vector as the
    forward-facing direction.

    Returns angle in degrees [0, 360):
      0   = facing right  (+x axis)
      90  = facing up     (-y axis in image coords)
      180 = facing left   (-x axis)
      270 = facing down   (+y axis)

    Returns None if shoulder keypoints are not visible.
    """
    if keypoints is None:
        return None

    ls = keypoints[KP_LEFT_SHOULDER]   # [x, y]
    rs = keypoints[KP_RIGHT_SHOULDER]  # [x, y]

    # Both shoulders must be detected (non-zero)
    if ls[0] < 1 and ls[1] < 1:
        return None
    if rs[0] < 1 and rs[1] < 1:
        return None

    # Shoulder vector: left → right
    dx = float(rs[0] - ls[0])
    dy = float(rs[1] - ls[1])  # positive = downward in image space

    # Forward direction = 90° counter-clockwise rotation of shoulder vector
    # Rotation: (dx, dy) → (-dy, dx)  [standard math convention]
    # But image y-axis is flipped, so "up" = negative y
    forward_x = -dy
    forward_y = dx  # in image coords (positive = downward)

    # Convert to standard math angle (y-axis up)
    angle = math.degrees(math.atan2(-forward_y, forward_x))
    return angle % 360


def angle_difference(a: float, b: float) -> float:
    """Smallest absolute angular difference between two angles [0, 180]."""
    diff = abs(a - b) % 360
    return diff if diff <= 180 else 360 - diff


def angle_toward_target(
    person_center: Tuple[float, float],
    target_center: Tuple[float, float],
) -> float:
    """
    Compute the angle (in degrees) from person_center toward target_center.
    Returns value in [0, 360) using standard math convention (y-axis up).
    """
    dx = target_center[0] - person_center[0]
    dy = target_center[1] - person_center[1]  # image coords
    return math.degrees(math.atan2(-dy, dx)) % 360


def is_facing_zone(
    keypoints: np.ndarray,
    person_center: Tuple[float, float],
    zone_centroid: Tuple[float, float],
    max_angle_deg: float = 75.0,
) -> bool:
    """
    Returns True if the person's torso is oriented within max_angle_deg
    of the direction toward zone_centroid.

    False (conservative) when keypoints are not visible.
    """
    facing = estimate_facing_angle(keypoints)
    if facing is None:
        return False  # unknown = treat as not facing (conservative)

    target = angle_toward_target(person_center, zone_centroid)
    diff = angle_difference(facing, target)
    return diff <= max_angle_deg
