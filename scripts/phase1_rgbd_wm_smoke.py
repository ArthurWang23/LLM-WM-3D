"""Phase 1.3 smoke test: rendered RGB-D observations -> occupancy WM."""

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

from src.datasets.synthetic_rgbd import build_default_rgbd_cameras, render_default_observations  # noqa: E402
from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.fusion import fuse_rgbd_observations  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_rgbd_wm"


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    detail: str


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_markdown(path: Path, query_results: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# Phase 1.3 RGB-D Generated WM Query Results",
        "",
        "| Query | Key Result |",
        "| --- | --- |",
    ]
    for query_name, result in query_results.items():
        lines.append(f"| `{query_name}` | `{json.dumps(result, sort_keys=True)}` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _save_observation_arrays(observations: list[Any]) -> list[dict[str, str]]:
    manifests = []
    arrays_dir = OUTPUT_DIR / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    for observation in observations:
        prefix = arrays_dir / observation.camera.camera_id
        depth_file = prefix.with_suffix(".depth.npy")
        instance_file = prefix.with_suffix(".instance.npy")
        rgb_file = prefix.with_suffix(".rgb.npy")
        np.save(depth_file, observation.depth_m)
        np.save(instance_file, observation.instance_ids)
        np.save(rgb_file, observation.rgb)
        manifests.append(
            {
                "camera_id": observation.camera.camera_id,
                "depth_npy": str(depth_file.relative_to(REPO_ROOT)),
                "instance_npy": str(instance_file.relative_to(REPO_ROOT)),
                "rgb_npy": str(rgb_file.relative_to(REPO_ROOT)),
            }
        )
    return manifests


def run_rgbd_wm_smoke() -> dict[str, Any]:
    scene = build_tabletop_scene()
    intrinsics, cameras = build_default_rgbd_cameras()
    observations = render_default_observations(scene)
    fusion = fuse_rgbd_observations(observations, voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=fusion.world_model)

    observation_summaries = [observation.summary() for observation in observations]
    array_manifest = _save_observation_arrays(observations)

    query_results = {
        "QueryRegionOccupancy(left_free_region)": query_api.query_region_occupancy(
            "left_free_region"
        ).to_dict(),
        "QueryRegionOccupancy(center_occupied_region)": query_api.query_region_occupancy(
            "center_occupied_region"
        ).to_dict(),
        "QueryDistance(mug_1, bowl_1)": query_api.query_distance("mug_1", "bowl_1").to_dict(),
        "QueryRelation(bowl_1, box_1)": query_api.query_relation("bowl_1", "box_1").to_dict(),
        "QuerySupport(mug_1)": query_api.query_support("mug_1").to_dict(),
    }

    fused_counts = fusion.summary.object_point_counts
    left_status = query_results["QueryRegionOccupancy(left_free_region)"]["status"]
    center_ratio = query_results["QueryRegionOccupancy(center_occupied_region)"]["occupancy_ratio"]
    assertions = [
        AssertionResult(
            name="rendered_three_views",
            passed=len(observations) == 3,
            detail="The controlled renderer should emit three RGB-D observations.",
        ),
        AssertionResult(
            name="all_core_objects_observed",
            passed={"table_1", "mug_1", "plate_1", "bowl_1", "box_1"}.issubset(fused_counts),
            detail="Every core synthetic object should receive at least one rendered instance pixel.",
        ),
        AssertionResult(
            name="fused_wm_has_occupancy",
            passed=fusion.world_model.summary().total_occupied_voxels > 0,
            detail="Depth fusion should produce non-empty occupied voxels.",
        ),
        AssertionResult(
            name="left_region_still_free",
            passed=left_status == "free",
            detail="A free region above the tabletop should remain free after RGB-D fusion.",
        ),
        AssertionResult(
            name="center_region_has_observed_occupancy",
            passed=center_ratio is not None and center_ratio > 0.0,
            detail="The bowl-overlapping region should contain fused observed occupancy.",
        ),
    ]

    summary = {
        "status": "pass" if all(item.passed for item in assertions) else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene.scene_id,
        "camera_count": len(cameras),
        "intrinsics": intrinsics.to_dict(),
        "fusion_summary": fusion.summary.to_dict(),
        "occupancy_summary": fusion.world_model.summary().to_dict(),
        "outputs": {
            "camera_manifest": "outputs/phase1_rgbd_wm/camera_manifest.json",
            "observation_summary": "outputs/phase1_rgbd_wm/observation_summary.json",
            "array_manifest": "outputs/phase1_rgbd_wm/array_manifest.json",
            "fusion_summary": "outputs/phase1_rgbd_wm/fusion_summary.json",
            "occupancy_summary": "outputs/phase1_rgbd_wm/occupancy_summary.json",
            "query_results": "outputs/phase1_rgbd_wm/query_results.json",
            "query_results_markdown": "outputs/phase1_rgbd_wm/query_results.md",
        },
        "assertions": [asdict(item) for item in assertions],
        "query_results": query_results,
    }

    _write_json(
        OUTPUT_DIR / "camera_manifest.json",
        {"intrinsics": intrinsics.to_dict(), "cameras": [camera.to_dict() for camera in cameras]},
    )
    _write_json(OUTPUT_DIR / "observation_summary.json", observation_summaries)
    _write_json(OUTPUT_DIR / "array_manifest.json", array_manifest)
    _write_json(OUTPUT_DIR / "fusion_summary.json", fusion.summary.to_dict())
    _write_json(OUTPUT_DIR / "occupancy_summary.json", fusion.world_model.summary().to_dict())
    _write_json(OUTPUT_DIR / "query_results.json", query_results)
    _write_markdown(OUTPUT_DIR / "query_results.md", query_results)
    _write_json(OUTPUT_DIR / "smoke_result.json", summary)

    return summary


def main() -> int:
    summary = run_rgbd_wm_smoke()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
