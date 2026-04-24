"""Rendered view assets and view-set protocol for image-only baselines."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.geometry.raycast_renderer import RGBDObservation


INSTANCE_COLORS: dict[str, tuple[int, int, int]] = {
    "table_1": (130, 120, 105),
    "mug_1": (220, 70, 70),
    "plate_1": (230, 230, 210),
    "bowl_1": (70, 130, 220),
    "box_1": (180, 145, 70),
}


@dataclass(frozen=True)
class ViewAsset:
    image_id: str
    camera_id: str
    view_split: str
    rgb_png: str
    depth_png: str
    instance_png: str
    visible_instance_counts: dict[str, int]
    camera: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ViewSet:
    view_set_id: str
    label: str
    robustness_split: str
    camera_ids: list[str]
    intended_use: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ViewProtocol:
    scene_id: str
    protocol_version: str
    assets: list[ViewAsset]
    view_sets: list[ViewSet]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "protocol_version": self.protocol_version,
            "assets": [asset.to_dict() for asset in self.assets],
            "view_sets": [view_set.to_dict() for view_set in self.view_sets],
            "notes": self.notes,
        }


def build_view_protocol(
    scene_id: str,
    observations: list[RGBDObservation],
    output_dir: Path,
    repo_root: Path,
) -> ViewProtocol:
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    view_split_by_camera = {
        "front_high": "common",
        "right_high": "common",
        "left_oblique_high": "uncommon",
    }

    assets = [
        _export_observation_asset(
            observation=observation,
            image_dir=image_dir,
            repo_root=repo_root,
            view_split=view_split_by_camera.get(observation.camera.camera_id, "unassigned"),
        )
        for observation in observations
    ]

    view_sets = [
        ViewSet(
            view_set_id="common_multiview",
            label="Common multi-view image-only input",
            robustness_split="common",
            camera_ids=["front_high", "right_high"],
            intended_use="Baseline A common-view condition",
        ),
        ViewSet(
            view_set_id="uncommon_oblique_single",
            label="Uncommon oblique single-view image-only input",
            robustness_split="uncommon",
            camera_ids=["left_oblique_high"],
            intended_use="Baseline A uncommon-view robustness condition",
        ),
        ViewSet(
            view_set_id="all_multiview",
            label="All rendered views",
            robustness_split="diagnostic",
            camera_ids=[asset.camera_id for asset in assets],
            intended_use="Debugging and ablation only",
        ),
    ]

    return ViewProtocol(
        scene_id=scene_id,
        protocol_version="phase2_view_protocol_v1",
        assets=assets,
        view_sets=view_sets,
        notes=[
            "PNG assets are for LMM/image-only adapter input; raw RGB-D arrays remain available from Phase 1.",
            "Only Baseline A changes across common/uncommon view sets in this protocol.",
            "Explicit WM query baselines should keep the same task and metric contracts.",
        ],
    )


def image_assets_for_view_set(protocol: ViewProtocol, view_set_id: str) -> list[dict[str, Any]]:
    view_set = protocol_view_set(protocol, view_set_id)
    by_camera = {asset.camera_id: asset for asset in protocol.assets}
    image_assets = []
    for camera_id in view_set.camera_ids:
        asset = by_camera[camera_id]
        image_assets.append(
            {
                "image_id": asset.image_id,
                "path": asset.rgb_png,
                "media_type": "image/png",
                "metadata": {
                    "camera_id": asset.camera_id,
                    "view_split": asset.view_split,
                    "view_set_id": view_set.view_set_id,
                    "robustness_split": view_set.robustness_split,
                    "visible_instance_counts": asset.visible_instance_counts,
                },
            }
        )
    return image_assets


def protocol_view_set(protocol: ViewProtocol, view_set_id: str) -> ViewSet:
    for view_set in protocol.view_sets:
        if view_set.view_set_id == view_set_id:
            return view_set
    raise KeyError(f"Unknown view_set_id: {view_set_id}")


def view_task_rows(protocol: ViewProtocol, task_ids: list[str]) -> list[dict[str, Any]]:
    rows = []
    for view_set in protocol.view_sets:
        if view_set.robustness_split == "diagnostic":
            continue
        images = image_assets_for_view_set(protocol, view_set.view_set_id)
        for task_id in task_ids:
            rows.append(
                {
                    "task_id": task_id,
                    "view_set_id": view_set.view_set_id,
                    "robustness_split": view_set.robustness_split,
                    "camera_ids": ",".join(view_set.camera_ids),
                    "image_count": len(images),
                }
            )
    return rows


def _export_observation_asset(
    observation: RGBDObservation,
    image_dir: Path,
    repo_root: Path,
    view_split: str,
) -> ViewAsset:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/3dllm_mplconfig")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib.image as mpimg

    camera_id = observation.camera.camera_id
    rgb_path = image_dir / f"{camera_id}.rgb.png"
    depth_path = image_dir / f"{camera_id}.depth.png"
    instance_path = image_dir / f"{camera_id}.instance.png"

    mpimg.imsave(rgb_path, observation.rgb)
    mpimg.imsave(depth_path, _depth_to_rgb(observation.depth_m))
    mpimg.imsave(instance_path, _instance_to_rgb(observation.instance_ids))

    return ViewAsset(
        image_id=f"{camera_id}_rgb",
        camera_id=camera_id,
        view_split=view_split,
        rgb_png=str(rgb_path.relative_to(repo_root)),
        depth_png=str(depth_path.relative_to(repo_root)),
        instance_png=str(instance_path.relative_to(repo_root)),
        visible_instance_counts=observation.visible_instance_counts(),
        camera=observation.camera.to_dict(),
    )


def _depth_to_rgb(depth_m: np.ndarray) -> np.ndarray:
    valid = depth_m > 0.0
    normalized = np.zeros_like(depth_m, dtype=float)
    if np.any(valid):
        valid_depth = depth_m[valid]
        min_depth = float(valid_depth.min())
        max_depth = float(valid_depth.max())
        span = max(max_depth - min_depth, 1e-9)
        normalized[valid] = (valid_depth - min_depth) / span
    channel = (normalized * 255.0).astype(np.uint8)
    return np.stack([channel, channel, channel], axis=-1)


def _instance_to_rgb(instance_ids: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*instance_ids.shape, 3), dtype=np.uint8)
    for object_id, color in INSTANCE_COLORS.items():
        rgb[instance_ids == object_id] = np.asarray(color, dtype=np.uint8)
    return rgb
