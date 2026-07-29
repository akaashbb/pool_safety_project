"""
Zone definitions using Shapely polygons.
Each zone is a named polygon with supervision-pair rules (from 05_SUPERVISION_LOGIC.md).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon


@dataclass
class Zone:
    """A named spatial zone with a polygon boundary."""
    name: str
    polygon: ShapelyPolygon
    adult_can_supervise_from: List[str] = field(default_factory=list)

    # ─── Geometry ────────────────────────────────────────────────────────────

    def contains_point(self, x: float, y: float) -> bool:
        return self.polygon.contains(Point(x, y))

    def contains_bbox_foot(self, bbox: np.ndarray) -> bool:
        """Check using foot point (bottom-centre of bounding box)."""
        foot_x = float((bbox[0] + bbox[2]) / 2)
        foot_y = float(bbox[3])
        return self.contains_point(foot_x, foot_y)

    def distance_to_boundary_px(self, bbox: np.ndarray) -> float:
        """
        Returns pixel distance from the bbox foot point to the nearest edge
        of this zone's polygon boundary.
        Returns 0.0 if the point is already inside the zone.
        """
        foot_x = float((bbox[0] + bbox[2]) / 2)
        foot_y = float(bbox[3])
        pt = Point(foot_x, foot_y)
        if self.polygon.contains(pt):
            return 0.0
        return float(pt.distance(self.polygon.boundary))

    def centroid(self) -> Tuple[float, float]:
        c = self.polygon.centroid
        return float(c.x), float(c.y)

    def draw_points(self) -> List[Tuple[int, int]]:
        """Return polygon vertices as integer (x, y) tuples for cv2 drawing."""
        return [(int(x), int(y)) for x, y in self.polygon.exterior.coords[:-1]]

    # ─── Factory ─────────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, name: str, cfg: dict) -> "Zone":
        polygon = ShapelyPolygon(cfg["polygon"])
        supervise_from = cfg.get("adult_can_supervise_from_here", [name])
        return cls(name=name, polygon=polygon, adult_can_supervise_from=supervise_from)



class ZoneManager:
    """Manages all zones for a single camera."""

    def __init__(self, zones: List[Zone]):
        self._zones: Dict[str, Zone] = {z.name: z for z in zones}

    def get_zone(self, name: str) -> Optional[Zone]:
        return self._zones.get(name)

    def zone_for_bbox(self, bbox: np.ndarray) -> Optional[Zone]:
        """Return the first zone whose polygon contains the bbox foot point."""
        # Pool-water zone takes priority (more specific)
        priority = ["pool_water", "pool_deck"]
        for name in priority:
            if name in self._zones and self._zones[name].contains_bbox_foot(bbox):
                return self._zones[name]
        # Then any remaining zones
        for zone in self._zones.values():
            if zone.name not in priority and zone.contains_bbox_foot(bbox):
                return zone
        return None

    def all_zones(self) -> List[Zone]:
        return list(self._zones.values())

    def can_adult_supervise(
        self, adult_zone_name: Optional[str], child_zone_name: str
    ) -> bool:
        """
        True if an adult standing in adult_zone_name can supervise
        a child in child_zone_name, per the supervision-pair rules.
        """
        if adult_zone_name is None:
            return False
        zone = self._zones.get(adult_zone_name)
        if zone is None:
            return False
        return child_zone_name in zone.adult_can_supervise_from
