"""Simple voxel occupancy world model for static scenes."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import floor
from typing import Iterable, Iterator, Optional

from src.geometry.primitives import AABB, Vec3
from src.wm.scene import SceneObject


VoxelIndex = tuple[int, int, int]


@dataclass(frozen=True)
class OccupancySummary:
    voxel_size_m: float
    bounds: AABB
    total_occupied_voxels: int
    object_voxel_counts: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "voxel_size_m": self.voxel_size_m,
            "bounds": self.bounds.to_dict(),
            "total_occupied_voxels": self.total_occupied_voxels,
            "object_voxel_counts": self.object_voxel_counts,
        }


@dataclass
class OccupancyWorldModel:
    voxel_size_m: float
    bounds: AABB
    occupied_voxels: set[VoxelIndex] = field(default_factory=set)
    object_voxels: dict[str, set[VoxelIndex]] = field(default_factory=dict)

    @classmethod
    def from_objects(
        cls,
        objects: Iterable[SceneObject],
        voxel_size_m: float = 0.05,
        padding_m: float = 0.05,
    ) -> "OccupancyWorldModel":
        object_list = list(objects)
        if not object_list:
            raise ValueError("Cannot build an occupancy world model without objects.")

        bounds = _bounds_from_objects(object_list, padding_m)
        model = cls(voxel_size_m=voxel_size_m, bounds=bounds)
        for obj in object_list:
            voxels = set(model.voxels_for_aabb(obj.aabb))
            model.object_voxels[obj.object_id] = voxels
            model.occupied_voxels.update(voxels)
        return model

    def summary(self) -> OccupancySummary:
        return OccupancySummary(
            voxel_size_m=self.voxel_size_m,
            bounds=self.bounds,
            total_occupied_voxels=len(self.occupied_voxels),
            object_voxel_counts={
                object_id: len(voxels) for object_id, voxels in sorted(self.object_voxels.items())
            },
        )

    def voxel_center(self, index: VoxelIndex) -> Vec3:
        return tuple((axis + 0.5) * self.voxel_size_m for axis in index)  # type: ignore[return-value]

    def index_for_point(self, point: Vec3) -> VoxelIndex:
        return tuple(floor(axis / self.voxel_size_m) for axis in point)  # type: ignore[return-value]

    def voxels_for_aabb(self, aabb: AABB) -> Iterator[VoxelIndex]:
        min_idx = self.index_for_point(aabb.min_xyz)
        max_idx = self.index_for_point(aabb.max_xyz)
        for ix in range(min_idx[0], max_idx[0] + 1):
            for iy in range(min_idx[1], max_idx[1] + 1):
                for iz in range(min_idx[2], max_idx[2] + 1):
                    index = (ix, iy, iz)
                    if aabb.contains_point(self.voxel_center(index)):
                        yield index

    def count_region_voxels(self, region: AABB) -> int:
        return sum(1 for _ in self.voxels_for_aabb(region))

    def count_occupied_in_region(self, region: AABB) -> int:
        return sum(1 for index in self.voxels_for_aabb(region) if index in self.occupied_voxels)

    def occupancy_ratio(self, region: AABB) -> Optional[float]:
        total = self.count_region_voxels(region)
        if total == 0:
            return None
        return self.count_occupied_in_region(region) / total

    def occupancy_status(self, region: AABB, occupied_threshold: float = 0.50) -> str:
        ratio = self.occupancy_ratio(region)
        if ratio is None:
            return "unknown"
        if ratio == 0:
            return "free"
        if ratio >= occupied_threshold:
            return "occupied"
        return "partially_occupied"


def _bounds_from_objects(objects: list[SceneObject], padding_m: float) -> AABB:
    min_xyz = tuple(
        min(obj.aabb.min_xyz[axis] for obj in objects) - padding_m for axis in range(3)
    )
    max_xyz = tuple(
        max(obj.aabb.max_xyz[axis] for obj in objects) + padding_m for axis in range(3)
    )
    return AABB(min_xyz=min_xyz, max_xyz=max_xyz)
