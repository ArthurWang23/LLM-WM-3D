"""Runnable synthetic adapter that demonstrates the dataset adapter contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.datasets.adapter import DatasetAdapter, DatasetAdapterConfig
from src.datasets.manifest import (
    AnnotationFiles,
    DatasetManifest,
    FrameRecord,
    IntrinsicsRecord,
    camera_to_world_matrix,
)
from src.datasets.synthetic_rgbd import render_default_observations
from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.graph.relations import derive_relation_table


class SyntheticRenderedRGBDAdapter(DatasetAdapter):
    adapter_name = "synthetic_rendered_rgbd_adapter"
    source_type = "controllable_rendered_rgbd"

    def build_manifest(
        self,
        config: DatasetAdapterConfig,
        base_dir: Path,
    ) -> tuple[DatasetManifest, dict[str, str], list[str]]:
        scene = build_tabletop_scene()
        observations = render_default_observations(scene)
        output_dir = base_dir / config.output_dir
        arrays_dir = output_dir / "arrays"
        annotations_dir = output_dir / "annotations"
        arrays_dir.mkdir(parents=True, exist_ok=True)
        annotations_dir.mkdir(parents=True, exist_ok=True)

        array_rows = _write_observation_arrays(observations, arrays_dir, base_dir)
        annotations = _write_annotation_files(scene, annotations_dir, base_dir)

        frames = []
        for index, observation in enumerate(observations):
            paths = array_rows[index]
            frames.append(
                FrameRecord(
                    frame_id=f"{scene.scene_id}_{observation.camera.camera_id}",
                    camera_id=observation.camera.camera_id,
                    rgb_path=paths["rgb_path"],
                    depth_path=paths["depth_path"],
                    instance_path=paths["instance_path"],
                    semantic_path=None,
                    intrinsics=IntrinsicsRecord.from_camera_intrinsics(observation.intrinsics),
                    camera_to_world=camera_to_world_matrix(observation.camera),
                    depth_scale_to_meters=1.0,
                    split=config.split,
                    tags=["synthetic", "rendered_rgbd", "adapter_template"],
                )
            )

        manifest = DatasetManifest(
            manifest_id=f"{scene.scene_id}_synthetic_adapter_manifest_v1",
            dataset_name="synthetic_tabletop_rendered_rgbd",
            scene_id=scene.scene_id,
            source_type=self.source_type,
            data_root=config.data_root,
            frames=frames,
            annotations=annotations,
            coordinate_frame="right_handed_z_up",
            unit_scale_to_meters=1.0,
            license="internal synthetic fixture",
            metadata={
                "adapter_name": self.adapter_name,
                "purpose": "Phase 1.7 dataset adapter template smoke test",
                **config.metadata,
            },
        )

        output_files = {
            "arrays_dir": _repo_relative(arrays_dir, base_dir),
            "annotations_dir": _repo_relative(annotations_dir, base_dir),
            "object_table": annotations.object_table_path or "",
            "region_table": annotations.region_table_path or "",
            "relation_table": annotations.relation_table_path or "",
        }
        notes = [
            "This adapter demonstrates the contract; it does not read an external dataset.",
            "Future public dataset adapters should emit the same DatasetManifest fields.",
        ]
        return manifest, output_files, notes


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_observation_arrays(observations: list[Any], arrays_dir: Path, base_dir: Path) -> list[dict[str, str]]:
    rows = []
    for observation in observations:
        stem = arrays_dir / observation.camera.camera_id
        rgb_path = stem.with_suffix(".rgb.npy")
        depth_path = stem.with_suffix(".depth.npy")
        instance_path = stem.with_suffix(".instance.npy")
        np.save(rgb_path, observation.rgb)
        np.save(depth_path, observation.depth_m)
        np.save(instance_path, observation.instance_ids)
        rows.append(
            {
                "camera_id": observation.camera.camera_id,
                "rgb_path": _repo_relative(rgb_path, base_dir),
                "depth_path": _repo_relative(depth_path, base_dir),
                "instance_path": _repo_relative(instance_path, base_dir),
            }
        )
    return rows


def _write_annotation_files(scene: Any, annotations_dir: Path, base_dir: Path) -> AnnotationFiles:
    object_table_path = annotations_dir / "object_table.json"
    region_table_path = annotations_dir / "region_table.json"
    relation_table_path = annotations_dir / "relation_table.json"

    _write_json(object_table_path, scene.object_table())
    _write_json(region_table_path, scene.region_table())
    _write_json(relation_table_path, [relation.to_dict() for relation in derive_relation_table(scene)])

    return AnnotationFiles(
        object_table_path=_repo_relative(object_table_path, base_dir),
        region_table_path=_repo_relative(region_table_path, base_dir),
        relation_table_path=_repo_relative(relation_table_path, base_dir),
    )


def _repo_relative(path: Path, base_dir: Path) -> str:
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return str(path)
