"""Phase 1.5 smoke test for rendered/public dataset manifest schema."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.manifest import (  # noqa: E402
    AnnotationFiles,
    DatasetManifest,
    FrameRecord,
    IntrinsicsRecord,
    camera_to_world_matrix,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from src.datasets.synthetic_rgbd import render_default_observations  # noqa: E402
from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.graph.relations import derive_relation_table  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_manifest"


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    detail: str


def _repo_relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_manifest_table(path: Path, manifest: DatasetManifest, validation: dict[str, Any]) -> None:
    lines = [
        "# Phase 1.5 Dataset Manifest Summary",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| manifest_id | `{manifest.manifest_id}` |",
        f"| dataset_name | `{manifest.dataset_name}` |",
        f"| scene_id | `{manifest.scene_id}` |",
        f"| source_type | `{manifest.source_type}` |",
        f"| frame_count | `{len(manifest.frames)}` |",
        f"| valid | `{validation['valid']}` |",
        f"| warnings | `{len(validation['warnings'])}` |",
        "",
        "## Frames",
        "",
        "| Frame ID | Camera | RGB | Depth | Instance | Split | Tags |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for frame in manifest.frames:
        lines.append(
            "| "
            f"`{frame.frame_id}` | `{frame.camera_id}` | `{frame.rgb_path}` | "
            f"`{frame.depth_path}` | `{frame.instance_path}` | `{frame.split}` | "
            f"`{', '.join(frame.tags)}` |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_observation_arrays(observations: list[Any]) -> list[dict[str, str]]:
    array_dir = OUTPUT_DIR / "arrays"
    array_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for observation in observations:
        stem = array_dir / observation.camera.camera_id
        rgb_path = stem.with_suffix(".rgb.npy")
        depth_path = stem.with_suffix(".depth.npy")
        instance_path = stem.with_suffix(".instance.npy")
        np.save(rgb_path, observation.rgb)
        np.save(depth_path, observation.depth_m)
        np.save(instance_path, observation.instance_ids)
        rows.append(
            {
                "camera_id": observation.camera.camera_id,
                "rgb_path": _repo_relative(rgb_path),
                "depth_path": _repo_relative(depth_path),
                "instance_path": _repo_relative(instance_path),
            }
        )
    return rows


def _write_annotation_files(scene: Any) -> AnnotationFiles:
    annotation_dir = OUTPUT_DIR / "annotations"
    object_table_path = annotation_dir / "object_table.json"
    region_table_path = annotation_dir / "region_table.json"
    relation_table_path = annotation_dir / "relation_table.json"

    _write_json(object_table_path, scene.object_table())
    _write_json(region_table_path, scene.region_table())
    _write_json(relation_table_path, [relation.to_dict() for relation in derive_relation_table(scene)])

    return AnnotationFiles(
        object_table_path=_repo_relative(object_table_path),
        region_table_path=_repo_relative(region_table_path),
        relation_table_path=_repo_relative(relation_table_path),
    )


def build_example_manifest() -> DatasetManifest:
    scene = build_tabletop_scene()
    observations = render_default_observations(scene)
    array_rows = _write_observation_arrays(observations)
    annotations = _write_annotation_files(scene)

    frames = []
    for index, observation in enumerate(observations):
        paths = array_rows[index]
        frame = FrameRecord(
            frame_id=f"{scene.scene_id}_{observation.camera.camera_id}",
            camera_id=observation.camera.camera_id,
            rgb_path=paths["rgb_path"],
            depth_path=paths["depth_path"],
            instance_path=paths["instance_path"],
            semantic_path=None,
            intrinsics=IntrinsicsRecord.from_camera_intrinsics(observation.intrinsics),
            camera_to_world=camera_to_world_matrix(observation.camera),
            depth_scale_to_meters=1.0,
            split="smoke",
            tags=["synthetic", "rendered_rgbd", "phase1_5"],
        )
        frames.append(frame)

    return DatasetManifest(
        manifest_id=f"{scene.scene_id}_rendered_rgbd_manifest_v1",
        dataset_name="synthetic_tabletop_rendered_rgbd",
        scene_id=scene.scene_id,
        source_type="controllable_rendered_rgbd",
        data_root=".",
        frames=frames,
        annotations=annotations,
        coordinate_frame="right_handed_z_up",
        unit_scale_to_meters=1.0,
        license="internal synthetic fixture",
        metadata={
            "purpose": "Phase 1.5 manifest schema smoke test",
            "future_adapters": ["Habitat/Replica rendered scenes", "ScanNet RGB-D sequences"],
        },
    )


def run_manifest_smoke() -> dict[str, Any]:
    manifest = build_example_manifest()
    manifest_path = OUTPUT_DIR / "example_manifest.json"
    save_manifest(manifest, manifest_path)

    reloaded = load_manifest(manifest_path)
    validation = validate_manifest(reloaded, base_dir=REPO_ROOT, check_paths=True)
    validation_dict = validation.to_dict()

    assertions = [
        AssertionResult(
            name="manifest_validates",
            passed=validation.valid,
            detail="The example manifest should pass schema and path validation.",
        ),
        AssertionResult(
            name="manifest_has_three_frames",
            passed=len(reloaded.frames) == 3,
            detail="The synthetic rendered fixture should export three frame records.",
        ),
        AssertionResult(
            name="manifest_has_instance_labels",
            passed=reloaded.summary()["has_instance_labels"] is True,
            detail="Instance paths are needed for object-level WM abstraction.",
        ),
        AssertionResult(
            name="manifest_round_trip_preserves_scene",
            passed=reloaded.scene_id == manifest.scene_id,
            detail="JSON load/save should preserve manifest identity.",
        ),
    ]

    summary = {
        "status": "pass" if all(item.passed for item in assertions) else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": _repo_relative(manifest_path),
        "validation": validation_dict,
        "outputs": {
            "example_manifest": "outputs/phase1_manifest/example_manifest.json",
            "validation": "outputs/phase1_manifest/validation.json",
            "manifest_summary": "outputs/phase1_manifest/manifest_summary.md",
            "arrays": "outputs/phase1_manifest/arrays/",
            "annotations": "outputs/phase1_manifest/annotations/",
        },
        "assertions": [asdict(item) for item in assertions],
    }

    _write_json(OUTPUT_DIR / "validation.json", validation_dict)
    _write_manifest_table(OUTPUT_DIR / "manifest_summary.md", reloaded, validation_dict)
    _write_json(OUTPUT_DIR / "summary.json", summary)
    return summary


def main() -> int:
    summary = run_manifest_smoke()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
