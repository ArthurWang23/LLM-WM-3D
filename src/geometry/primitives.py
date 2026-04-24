"""Lightweight 3D geometry primitives.

The Phase 1 implementation uses axis-aligned boxes so the world-model and query
API can run without heavyweight geometry dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable, Tuple


Vec3 = Tuple[float, float, float]


def _as_vec3(values: Iterable[float]) -> Vec3:
    x, y, z = values
    return (float(x), float(y), float(z))


@dataclass(frozen=True)
class AABB:
    """Axis-aligned bounding box in a right-handed z-up world frame."""

    min_xyz: Vec3
    max_xyz: Vec3

    def __post_init__(self) -> None:
        min_xyz = _as_vec3(self.min_xyz)
        max_xyz = _as_vec3(self.max_xyz)
        if any(lo > hi for lo, hi in zip(min_xyz, max_xyz)):
            raise ValueError(f"Invalid AABB min={min_xyz} max={max_xyz}")
        object.__setattr__(self, "min_xyz", min_xyz)
        object.__setattr__(self, "max_xyz", max_xyz)

    @property
    def centroid(self) -> Vec3:
        return tuple((lo + hi) * 0.5 for lo, hi in zip(self.min_xyz, self.max_xyz))  # type: ignore[return-value]

    @property
    def dimensions(self) -> Vec3:
        return tuple(hi - lo for lo, hi in zip(self.min_xyz, self.max_xyz))  # type: ignore[return-value]

    @property
    def volume(self) -> float:
        dx, dy, dz = self.dimensions
        return dx * dy * dz

    @property
    def bottom_z(self) -> float:
        return self.min_xyz[2]

    @property
    def top_z(self) -> float:
        return self.max_xyz[2]

    def contains_point(self, point: Vec3) -> bool:
        return all(lo <= value <= hi for value, lo, hi in zip(point, self.min_xyz, self.max_xyz))

    def contains_box(self, other: "AABB", tolerance: float = 1e-9) -> bool:
        return all(
            lo - tolerance <= other_lo and other_hi <= hi + tolerance
            for lo, hi, other_lo, other_hi in zip(
                self.min_xyz, self.max_xyz, other.min_xyz, other.max_xyz
            )
        )

    def intersects(self, other: "AABB", tolerance: float = 0.0) -> bool:
        return all(
            max(lo, other_lo) < min(hi, other_hi) + tolerance
            for lo, hi, other_lo, other_hi in zip(
                self.min_xyz, self.max_xyz, other.min_xyz, other.max_xyz
            )
        )

    def intersection_volume(self, other: "AABB") -> float:
        spans = []
        for lo, hi, other_lo, other_hi in zip(
            self.min_xyz, self.max_xyz, other.min_xyz, other.max_xyz
        ):
            spans.append(max(0.0, min(hi, other_hi) - max(lo, other_lo)))
        return spans[0] * spans[1] * spans[2]

    def xy_overlap_area(self, other: "AABB") -> float:
        x_span = max(0.0, min(self.max_xyz[0], other.max_xyz[0]) - max(self.min_xyz[0], other.min_xyz[0]))
        y_span = max(0.0, min(self.max_xyz[1], other.max_xyz[1]) - max(self.min_xyz[1], other.min_xyz[1]))
        return x_span * y_span

    def surface_distance(self, other: "AABB") -> float:
        """Shortest Euclidean distance between two axis-aligned boxes."""

        gaps = []
        for lo, hi, other_lo, other_hi in zip(
            self.min_xyz, self.max_xyz, other.min_xyz, other.max_xyz
        ):
            if hi < other_lo:
                gaps.append(other_lo - hi)
            elif other_hi < lo:
                gaps.append(lo - other_hi)
            else:
                gaps.append(0.0)
        return sqrt(sum(gap * gap for gap in gaps))

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "min_xyz": list(self.min_xyz),
            "max_xyz": list(self.max_xyz),
            "centroid": list(self.centroid),
            "dimensions": list(self.dimensions),
        }


def euclidean_distance(a: Vec3, b: Vec3) -> float:
    return sqrt(sum((av - bv) * (av - bv) for av, bv in zip(a, b)))
