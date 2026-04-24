"""Minimal AABB raycaster for synthetic RGB-D/instance observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from src.geometry.camera import CameraIntrinsics, CameraPose
from src.geometry.primitives import AABB
from src.wm.scene import Scene


BACKGROUND_ID = ""


OBJECT_COLORS: dict[str, tuple[int, int, int]] = {
    "table": (130, 120, 105),
    "mug": (220, 70, 70),
    "plate": (230, 230, 210),
    "bowl": (70, 130, 220),
    "open_box": (180, 145, 70),
}


@dataclass
class RGBDObservation:
    camera: CameraPose
    intrinsics: CameraIntrinsics
    depth_m: np.ndarray
    instance_ids: np.ndarray
    rgb: np.ndarray

    def valid_mask(self) -> np.ndarray:
        return self.depth_m > 0.0

    def visible_instance_counts(self) -> dict[str, int]:
        values, counts = np.unique(self.instance_ids[self.valid_mask()], return_counts=True)
        return {str(value): int(count) for value, count in zip(values, counts) if str(value)}

    def summary(self) -> dict[str, Any]:
        valid_depth = self.depth_m[self.valid_mask()]
        return {
            "camera": self.camera.to_dict(),
            "intrinsics": self.intrinsics.to_dict(),
            "valid_depth_pixels": int(valid_depth.size),
            "depth_min_m": None if valid_depth.size == 0 else round(float(valid_depth.min()), 4),
            "depth_max_m": None if valid_depth.size == 0 else round(float(valid_depth.max()), 4),
            "visible_instance_counts": self.visible_instance_counts(),
        }


def render_rgbd_observation(
    scene: Scene,
    camera: CameraPose,
    intrinsics: CameraIntrinsics,
    near_m: float = 0.05,
    far_m: float = 5.0,
) -> RGBDObservation:
    depth = np.zeros((intrinsics.height, intrinsics.width), dtype=float)
    instance_ids = np.full((intrinsics.height, intrinsics.width), BACKGROUND_ID, dtype=object)
    rgb = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.uint8)
    origin = np.array(camera.origin, dtype=float)
    objects = list(scene.objects.values())

    for pixel_y in range(intrinsics.height):
        for pixel_x in range(intrinsics.width):
            ray = camera.ray_direction(pixel_x, pixel_y, intrinsics)
            nearest_t = far_m
            nearest_object = None
            for obj in objects:
                hit_t = ray_aabb_intersection(origin, ray, obj.aabb, near_m=near_m, far_m=far_m)
                if hit_t is not None and hit_t < nearest_t:
                    nearest_t = hit_t
                    nearest_object = obj

            if nearest_object is None:
                continue

            depth[pixel_y, pixel_x] = nearest_t
            instance_ids[pixel_y, pixel_x] = nearest_object.object_id
            rgb[pixel_y, pixel_x] = OBJECT_COLORS.get(nearest_object.category, (200, 200, 200))

    return RGBDObservation(
        camera=camera,
        intrinsics=intrinsics,
        depth_m=depth,
        instance_ids=instance_ids,
        rgb=rgb,
    )


def ray_aabb_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    aabb: AABB,
    near_m: float = 0.0,
    far_m: float = 5.0,
) -> Optional[float]:
    t_min = near_m
    t_max = far_m
    bounds_min = np.array(aabb.min_xyz, dtype=float)
    bounds_max = np.array(aabb.max_xyz, dtype=float)

    for axis in range(3):
        if abs(float(direction[axis])) < 1e-12:
            if origin[axis] < bounds_min[axis] or origin[axis] > bounds_max[axis]:
                return None
            continue

        inv_d = 1.0 / float(direction[axis])
        t1 = (bounds_min[axis] - origin[axis]) * inv_d
        t2 = (bounds_max[axis] - origin[axis]) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1

        t_min = max(t_min, float(t1))
        t_max = min(t_max, float(t2))
        if t_min > t_max:
            return None

    if t_min < near_m or t_min > far_m:
        return None
    return t_min
