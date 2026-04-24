"""Pinhole camera utilities for controllable rendered observations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import radians, tan
from typing import Iterable

import numpy as np


Array3 = np.ndarray


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(cls, width: int, height: int, fov_degrees: float) -> "CameraIntrinsics":
        focal = width / (2.0 * tan(radians(fov_degrees) * 0.5))
        return cls(
            width=width,
            height=height,
            fx=focal,
            fy=focal,
            cx=(width - 1) * 0.5,
            cy=(height - 1) * 0.5,
        )

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class CameraPose:
    camera_id: str
    origin: tuple[float, float, float]
    target: tuple[float, float, float]
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def basis(self) -> tuple[Array3, Array3, Array3]:
        """Return right, up, forward basis vectors in world coordinates."""

        origin = _as_array(self.origin)
        target = _as_array(self.target)
        up_hint = _normalize(_as_array(self.up_hint))

        forward = _normalize(target - origin)
        right = np.cross(forward, up_hint)
        if np.linalg.norm(right) < 1e-9:
            right = np.array([1.0, 0.0, 0.0], dtype=float)
        right = _normalize(right)
        up = _normalize(np.cross(right, forward))
        return right, up, forward

    def ray_direction(self, pixel_x: int, pixel_y: int, intrinsics: CameraIntrinsics) -> Array3:
        """Return a normalized world-space ray through the pixel center."""

        x_cam = (pixel_x - intrinsics.cx) / intrinsics.fx
        y_cam = -(pixel_y - intrinsics.cy) / intrinsics.fy
        right, up, forward = self.basis()
        direction = right * x_cam + up * y_cam + forward
        return _normalize(direction)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _as_array(values: Iterable[float]) -> Array3:
    return np.array(tuple(values), dtype=float)


def _normalize(vector: Array3) -> Array3:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector / norm
