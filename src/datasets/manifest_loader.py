"""Load RGB-D observations and scene annotations from a dataset manifest."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.datasets.manifest import (
    DatasetManifest,
    FrameRecord,
    ManifestValidationResult,
    load_manifest,
    validate_manifest,
)
from src.geometry.camera import CameraIntrinsics, CameraPose
from src.geometry.primitives import AABB
from src.geometry.raycast_renderer import RGBDObservation
from src.wm.scene import Scene, SceneObject, SceneRegion


@dataclass(frozen=True)
class ResolvedFramePaths:
    frame_id: str
    rgb_path: Optional[str]
    depth_path: str
    instance_path: Optional[str]
    semantic_path: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ManifestRGBDLoadResult:
    manifest: DatasetManifest
    validation: ManifestValidationResult
    scene: Scene
    observations: list[RGBDObservation]
    resolved_frame_paths: list[ResolvedFramePaths]

    def summary(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest.summary(),
            "validation": self.validation.to_dict(),
            "scene_id": self.scene.scene_id,
            "object_count": len(self.scene.objects),
            "region_count": len(self.scene.regions),
            "observation_count": len(self.observations),
            "observation_summaries": [observation.summary() for observation in self.observations],
            "resolved_frame_paths": [paths.to_dict() for paths in self.resolved_frame_paths],
        }


@dataclass
class ManifestRGBDLoader:
    manifest_path: str | Path
    base_dir: str | Path
    check_paths: bool = True

    def load(self) -> ManifestRGBDLoadResult:
        manifest = load_manifest(self.manifest_path)
        validation = validate_manifest(
            manifest,
            base_dir=self.base_dir,
            check_paths=self.check_paths,
        )
        if not validation.valid:
            raise ValueError(f"Invalid manifest: {validation.errors}")

        scene = self.load_scene(manifest)
        observations: list[RGBDObservation] = []
        resolved_paths: list[ResolvedFramePaths] = []
        for frame in manifest.frames:
            observation, paths = self.load_observation(manifest, frame)
            observations.append(observation)
            resolved_paths.append(paths)

        return ManifestRGBDLoadResult(
            manifest=manifest,
            validation=validation,
            scene=scene,
            observations=observations,
            resolved_frame_paths=resolved_paths,
        )

    def load_scene(self, manifest: DatasetManifest) -> Scene:
        if manifest.annotations.object_table_path is None:
            raise ValueError("Manifest annotations must include object_table_path for Phase 1.6.")

        object_table = _load_json(self.resolve_path(manifest, manifest.annotations.object_table_path))
        region_table = []
        if manifest.annotations.region_table_path:
            region_table = _load_json(self.resolve_path(manifest, manifest.annotations.region_table_path))

        objects = {
            row["object_id"]: SceneObject(
                object_id=row["object_id"],
                category=row["category"],
                aabb=_aabb_from_row(row["aabb"]),
                attributes=dict(row.get("attributes", {})),
            )
            for row in object_table
        }
        regions = {
            row["region_id"]: SceneRegion(
                region_id=row["region_id"],
                label=row["label"],
                aabb=_aabb_from_row(row["aabb"]),
            )
            for row in region_table
        }
        return Scene(
            scene_id=manifest.scene_id,
            objects=objects,
            regions=regions,
            metadata={
                "source": "dataset_manifest",
                "manifest_id": manifest.manifest_id,
                "dataset_name": manifest.dataset_name,
                "source_type": manifest.source_type,
                "coordinate_frame": manifest.coordinate_frame,
                "unit_scale_to_meters": manifest.unit_scale_to_meters,
            },
        )

    def load_observation(
        self,
        manifest: DatasetManifest,
        frame: FrameRecord,
    ) -> tuple[RGBDObservation, ResolvedFramePaths]:
        intrinsics = CameraIntrinsics(
            width=frame.intrinsics.width,
            height=frame.intrinsics.height,
            fx=frame.intrinsics.fx,
            fy=frame.intrinsics.fy,
            cx=frame.intrinsics.cx,
            cy=frame.intrinsics.cy,
        )
        camera = camera_pose_from_matrix(frame.camera_id, frame.camera_to_world)

        depth_path = self.resolve_path(manifest, frame.depth_path)
        depth = np.load(depth_path, allow_pickle=False).astype(float)
        depth *= frame.depth_scale_to_meters * manifest.unit_scale_to_meters

        if frame.instance_path is None:
            instance_ids = np.full((intrinsics.height, intrinsics.width), "", dtype=object)
            instance_path = None
        else:
            instance_path = self.resolve_path(manifest, frame.instance_path)
            instance_ids = np.load(instance_path, allow_pickle=True)

        if frame.rgb_path is None:
            rgb = np.zeros((intrinsics.height, intrinsics.width, 3), dtype=np.uint8)
            rgb_path = None
        else:
            rgb_path = self.resolve_path(manifest, frame.rgb_path)
            rgb = np.load(rgb_path, allow_pickle=False)

        semantic_path = None
        if frame.semantic_path is not None:
            semantic_path = self.resolve_path(manifest, frame.semantic_path)

        _validate_array_shapes(frame, intrinsics, depth, instance_ids, rgb)
        return (
            RGBDObservation(
                camera=camera,
                intrinsics=intrinsics,
                depth_m=depth,
                instance_ids=instance_ids.astype(object),
                rgb=rgb.astype(np.uint8),
            ),
            ResolvedFramePaths(
                frame_id=frame.frame_id,
                rgb_path=None if rgb_path is None else str(rgb_path),
                depth_path=str(depth_path),
                instance_path=None if instance_path is None else str(instance_path),
                semantic_path=None if semantic_path is None else str(semantic_path),
            ),
        )

    def resolve_path(self, manifest: DatasetManifest, path_text: str) -> Path:
        path = Path(path_text)
        if path.is_absolute():
            return path
        return Path(self.base_dir) / manifest.data_root / path


def camera_pose_from_matrix(camera_id: str, camera_to_world: list[list[float]]) -> CameraPose:
    matrix = np.array(camera_to_world, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError(f"{camera_id}: camera_to_world must be a 4x4 matrix.")

    origin = tuple(float(value) for value in matrix[:3, 3])
    forward = matrix[:3, 2]
    up = matrix[:3, 1]
    target = tuple(float(value) for value in matrix[:3, 3] + forward)
    up_hint = tuple(float(value) for value in up)
    return CameraPose(camera_id=camera_id, origin=origin, target=target, up_hint=up_hint)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _aabb_from_row(payload: dict[str, Any]) -> AABB:
    return AABB(min_xyz=tuple(payload["min_xyz"]), max_xyz=tuple(payload["max_xyz"]))


def _validate_array_shapes(
    frame: FrameRecord,
    intrinsics: CameraIntrinsics,
    depth: np.ndarray,
    instance_ids: np.ndarray,
    rgb: np.ndarray,
) -> None:
    expected_hw = (intrinsics.height, intrinsics.width)
    if depth.shape != expected_hw:
        raise ValueError(f"{frame.frame_id}: depth shape {depth.shape} != {expected_hw}.")
    if instance_ids.shape != expected_hw:
        raise ValueError(f"{frame.frame_id}: instance shape {instance_ids.shape} != {expected_hw}.")
    if rgb.shape != (intrinsics.height, intrinsics.width, 3):
        raise ValueError(
            f"{frame.frame_id}: rgb shape {rgb.shape} != {(intrinsics.height, intrinsics.width, 3)}."
        )
