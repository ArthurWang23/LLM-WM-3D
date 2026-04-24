"""Synthetic controllable RGB-D observations for the tabletop scene."""

from __future__ import annotations

from src.geometry.camera import CameraIntrinsics, CameraPose
from src.geometry.raycast_renderer import RGBDObservation, render_rgbd_observation
from src.wm.scene import Scene


def build_default_rgbd_cameras() -> tuple[CameraIntrinsics, list[CameraPose]]:
    intrinsics = CameraIntrinsics.from_fov(width=80, height=60, fov_degrees=70.0)
    cameras = [
        CameraPose(
            camera_id="front_high",
            origin=(0.0, -2.05, 1.45),
            target=(0.0, 0.0, 0.82),
        ),
        CameraPose(
            camera_id="right_high",
            origin=(1.85, -0.15, 1.35),
            target=(0.15, 0.02, 0.84),
        ),
        CameraPose(
            camera_id="left_oblique_high",
            origin=(-1.65, 0.85, 1.45),
            target=(0.05, 0.05, 0.84),
        ),
    ]
    return intrinsics, cameras


def render_default_observations(scene: Scene) -> list[RGBDObservation]:
    intrinsics, cameras = build_default_rgbd_cameras()
    return [render_rgbd_observation(scene, camera, intrinsics) for camera in cameras]
