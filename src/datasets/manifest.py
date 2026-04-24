"""Dataset manifest schema for rendered or public RGB-D scene inputs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.geometry.camera import CameraIntrinsics, CameraPose


SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class IntrinsicsRecord:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_camera_intrinsics(cls, intrinsics: CameraIntrinsics) -> "IntrinsicsRecord":
        return cls(
            width=intrinsics.width,
            height=intrinsics.height,
            fx=intrinsics.fx,
            fy=intrinsics.fy,
            cx=intrinsics.cx,
            cy=intrinsics.cy,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IntrinsicsRecord":
        return cls(
            width=int(payload["width"]),
            height=int(payload["height"]),
            fx=float(payload["fx"]),
            fy=float(payload["fy"]),
            cx=float(payload["cx"]),
            cy=float(payload["cy"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FrameRecord:
    frame_id: str
    camera_id: str
    rgb_path: Optional[str]
    depth_path: str
    instance_path: Optional[str]
    semantic_path: Optional[str]
    intrinsics: IntrinsicsRecord
    camera_to_world: list[list[float]]
    depth_scale_to_meters: float = 1.0
    timestamp: Optional[float] = None
    split: str = "default"
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FrameRecord":
        return cls(
            frame_id=str(payload["frame_id"]),
            camera_id=str(payload["camera_id"]),
            rgb_path=payload.get("rgb_path"),
            depth_path=str(payload["depth_path"]),
            instance_path=payload.get("instance_path"),
            semantic_path=payload.get("semantic_path"),
            intrinsics=IntrinsicsRecord.from_dict(payload["intrinsics"]),
            camera_to_world=[
                [float(value) for value in row] for row in payload["camera_to_world"]
            ],
            depth_scale_to_meters=float(payload.get("depth_scale_to_meters", 1.0)),
            timestamp=None if payload.get("timestamp") is None else float(payload["timestamp"]),
            split=str(payload.get("split", "default")),
            tags=[str(tag) for tag in payload.get("tags", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def referenced_paths(self) -> list[str]:
        return [
            path
            for path in [self.rgb_path, self.depth_path, self.instance_path, self.semantic_path]
            if path
        ]


@dataclass(frozen=True)
class AnnotationFiles:
    mesh_path: Optional[str] = None
    object_table_path: Optional[str] = None
    region_table_path: Optional[str] = None
    relation_table_path: Optional[str] = None
    semantic_label_map_path: Optional[str] = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AnnotationFiles":
        return cls(
            mesh_path=payload.get("mesh_path"),
            object_table_path=payload.get("object_table_path"),
            region_table_path=payload.get("region_table_path"),
            relation_table_path=payload.get("relation_table_path"),
            semantic_label_map_path=payload.get("semantic_label_map_path"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def referenced_paths(self) -> list[str]:
        return [path for path in asdict(self).values() if path]


@dataclass(frozen=True)
class DatasetManifest:
    manifest_id: str
    dataset_name: str
    scene_id: str
    source_type: str
    data_root: str
    frames: list[FrameRecord]
    annotations: AnnotationFiles = field(default_factory=AnnotationFiles)
    schema_version: str = SCHEMA_VERSION
    coordinate_frame: str = "right_handed_z_up"
    unit_scale_to_meters: float = 1.0
    license: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DatasetManifest":
        return cls(
            manifest_id=str(payload["manifest_id"]),
            dataset_name=str(payload["dataset_name"]),
            scene_id=str(payload["scene_id"]),
            source_type=str(payload["source_type"]),
            data_root=str(payload.get("data_root", ".")),
            frames=[FrameRecord.from_dict(frame) for frame in payload["frames"]],
            annotations=AnnotationFiles.from_dict(payload.get("annotations", {})),
            schema_version=str(payload.get("schema_version", SCHEMA_VERSION)),
            coordinate_frame=str(payload.get("coordinate_frame", "right_handed_z_up")),
            unit_scale_to_meters=float(payload.get("unit_scale_to_meters", 1.0)),
            license=payload.get("license"),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> dict[str, Any]:
        frame_splits: dict[str, int] = {}
        for frame in self.frames:
            frame_splits[frame.split] = frame_splits.get(frame.split, 0) + 1
        return {
            "manifest_id": self.manifest_id,
            "schema_version": self.schema_version,
            "dataset_name": self.dataset_name,
            "scene_id": self.scene_id,
            "source_type": self.source_type,
            "coordinate_frame": self.coordinate_frame,
            "unit_scale_to_meters": self.unit_scale_to_meters,
            "frame_count": len(self.frames),
            "frame_splits": frame_splits,
            "has_instance_labels": any(frame.instance_path for frame in self.frames),
            "has_semantic_labels": any(frame.semantic_path for frame in self.frames),
            "annotation_files": self.annotations.to_dict(),
        }

    def referenced_paths(self) -> list[str]:
        paths: list[str] = []
        for frame in self.frames:
            paths.extend(frame.referenced_paths())
        paths.extend(self.annotations.referenced_paths())
        return paths


@dataclass(frozen=True)
class ManifestValidationResult:
    valid: bool
    errors: list[str]
    warnings: list[str]
    missing_paths: list[str]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_manifest(
    manifest: DatasetManifest,
    base_dir: str | Path = ".",
    check_paths: bool = False,
) -> ManifestValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    missing_paths: list[str] = []

    if manifest.schema_version != SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version={manifest.schema_version}; expected {SCHEMA_VERSION}."
        )
    if not manifest.frames:
        errors.append("Manifest must contain at least one frame.")
    if manifest.unit_scale_to_meters <= 0:
        errors.append("unit_scale_to_meters must be positive.")

    frame_ids: set[str] = set()
    for frame in manifest.frames:
        if frame.frame_id in frame_ids:
            errors.append(f"Duplicate frame_id: {frame.frame_id}")
        frame_ids.add(frame.frame_id)
        _validate_frame(frame, errors, warnings)

    if not any(frame.instance_path or frame.semantic_path for frame in manifest.frames):
        warnings.append("No instance_path or semantic_path fields found; object abstraction may need external labels.")

    if check_paths:
        root = Path(base_dir) / manifest.data_root
        for path_text in manifest.referenced_paths():
            path = Path(path_text)
            candidate = path if path.is_absolute() else root / path
            if not candidate.exists():
                missing_paths.append(str(path_text))
        if missing_paths:
            errors.append(f"{len(missing_paths)} referenced paths are missing.")

    return ManifestValidationResult(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        missing_paths=missing_paths,
        summary=manifest.summary(),
    )


def load_manifest(path: str | Path) -> DatasetManifest:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return DatasetManifest.from_dict(payload)


def save_manifest(manifest: DatasetManifest, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def camera_to_world_matrix(camera: CameraPose) -> list[list[float]]:
    right, up, forward = camera.basis()
    origin = np.array(camera.origin, dtype=float)
    matrix = np.eye(4, dtype=float)
    matrix[:3, 0] = right
    matrix[:3, 1] = up
    matrix[:3, 2] = forward
    matrix[:3, 3] = origin
    return [[float(value) for value in row] for row in matrix.tolist()]


def _validate_frame(frame: FrameRecord, errors: list[str], warnings: list[str]) -> None:
    if frame.intrinsics.width <= 0 or frame.intrinsics.height <= 0:
        errors.append(f"{frame.frame_id}: intrinsics width/height must be positive.")
    if frame.intrinsics.fx <= 0 or frame.intrinsics.fy <= 0:
        errors.append(f"{frame.frame_id}: intrinsics fx/fy must be positive.")
    if frame.depth_scale_to_meters <= 0:
        errors.append(f"{frame.frame_id}: depth_scale_to_meters must be positive.")

    if len(frame.camera_to_world) != 4 or any(len(row) != 4 for row in frame.camera_to_world):
        errors.append(f"{frame.frame_id}: camera_to_world must be a 4x4 matrix.")
    else:
        bottom = frame.camera_to_world[3]
        if any(abs(value - expected) > 1e-6 for value, expected in zip(bottom, [0, 0, 0, 1])):
            errors.append(f"{frame.frame_id}: camera_to_world bottom row must be [0, 0, 0, 1].")

    if not frame.depth_path:
        errors.append(f"{frame.frame_id}: depth_path is required.")
    if frame.rgb_path is None:
        warnings.append(f"{frame.frame_id}: rgb_path is missing; image-only baselines cannot use this frame.")
