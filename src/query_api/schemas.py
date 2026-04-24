"""Dataclass schemas for structured world-model queries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class PoseResult:
    object_id: str
    category: str
    centroid: list[float]
    aabb_min: list[float]
    aabb_max: list[float]
    frame: str = "world"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DistanceResult:
    a: str
    b: str
    distance_m: float
    surface_distance_m: float
    metric: str = "centroid_euclidean"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RelationResult:
    a: str
    b: str
    relations: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RegionOccupancyResult:
    region: str
    status: str
    occupancy_ratio: Optional[float]
    occupied_voxels: int
    total_voxels: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ObjectsInRegionResult:
    region: str
    objects: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SupportResult:
    object_id: str
    supported_by: Optional[str]
    confidence: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
