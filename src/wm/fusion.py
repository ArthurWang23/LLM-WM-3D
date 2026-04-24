"""Fusion from rendered RGB-D/instance observations to occupancy memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.geometry.primitives import AABB
from src.wm.occupancy import OccupancyWorldModel


@dataclass(frozen=True)
class FusionSummary:
    observation_count: int
    fused_point_count: int
    fused_object_ids: list[str]
    object_point_counts: dict[str, int]
    voxel_size_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_count": self.observation_count,
            "fused_point_count": self.fused_point_count,
            "fused_object_ids": self.fused_object_ids,
            "object_point_counts": self.object_point_counts,
            "voxel_size_m": self.voxel_size_m,
        }


@dataclass
class RGBDFusionResult:
    world_model: OccupancyWorldModel
    points_by_object: dict[str, list[tuple[float, float, float]]]
    summary: FusionSummary


def fuse_rgbd_observations(
    observations: list[Any],
    voxel_size_m: float = 0.05,
    padding_m: float = 0.05,
) -> RGBDFusionResult:
    points_by_object: dict[str, list[tuple[float, float, float]]] = {}

    for observation in observations:
        origin = np.array(observation.camera.origin, dtype=float)
        for pixel_y in range(observation.intrinsics.height):
            for pixel_x in range(observation.intrinsics.width):
                depth_m = float(observation.depth_m[pixel_y, pixel_x])
                if depth_m <= 0.0:
                    continue

                object_id = str(observation.instance_ids[pixel_y, pixel_x])
                if not object_id:
                    continue

                ray = observation.camera.ray_direction(pixel_x, pixel_y, observation.intrinsics)
                point = origin + ray * depth_m
                points_by_object.setdefault(object_id, []).append(
                    (float(point[0]), float(point[1]), float(point[2]))
                )

    world_model = occupancy_from_labeled_points(points_by_object, voxel_size_m, padding_m)
    point_counts = {object_id: len(points) for object_id, points in sorted(points_by_object.items())}
    summary = FusionSummary(
        observation_count=len(observations),
        fused_point_count=sum(point_counts.values()),
        fused_object_ids=sorted(points_by_object),
        object_point_counts=point_counts,
        voxel_size_m=voxel_size_m,
    )
    return RGBDFusionResult(
        world_model=world_model,
        points_by_object=points_by_object,
        summary=summary,
    )


def occupancy_from_labeled_points(
    points_by_object: dict[str, list[tuple[float, float, float]]],
    voxel_size_m: float,
    padding_m: float,
) -> OccupancyWorldModel:
    all_points = [point for points in points_by_object.values() for point in points]
    if not all_points:
        raise ValueError("Cannot fuse occupancy from zero RGB-D points.")

    min_xyz = tuple(min(point[axis] for point in all_points) - padding_m for axis in range(3))
    max_xyz = tuple(max(point[axis] for point in all_points) + padding_m for axis in range(3))
    world_model = OccupancyWorldModel(
        voxel_size_m=voxel_size_m,
        bounds=AABB(min_xyz=min_xyz, max_xyz=max_xyz),
    )

    for object_id, points in points_by_object.items():
        object_voxels = {world_model.index_for_point(point) for point in points}
        world_model.object_voxels[object_id] = object_voxels
        world_model.occupied_voxels.update(object_voxels)

    return world_model
