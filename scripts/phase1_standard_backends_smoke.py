"""Phase 1.9 smoke test for optional standard 3D backend adapters."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.synthetic_rgbd import render_default_observations  # noqa: E402
from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.fusion import fuse_rgbd_observations  # noqa: E402
from src.wm.standard_backends import (  # noqa: E402
    Open3DVoxelBackend,
    OptionalBackendUnavailableError,
    TrimeshGeometryBackend,
    standard_backend_report,
)


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_standard_backends"


def run_phase1_standard_backends_smoke() -> dict[str, Any]:
    scene = build_tabletop_scene()
    observations = render_default_observations(scene)
    scaffold_fusion = fuse_rgbd_observations(observations, voxel_size_m=0.05)
    scaffold_api = WorldModelQueryAPI(scene=scene, world_model=scaffold_fusion.world_model)

    report = standard_backend_report()
    scaffold_query_results = _query_results(scaffold_api)
    optional_results: dict[str, Any] = {}

    if Open3DVoxelBackend.available():
        optional_results["open3d_voxel"] = _run_open3d_voxel_path(
            scene=scene,
            points_by_object=scaffold_fusion.points_by_object,
            scaffold_query_results=scaffold_query_results,
        )
    else:
        optional_results["open3d_voxel"] = {
            "status": "skipped",
            "reason": "Open3D is not installed. Run `make setup-3d` to enable this backend.",
        }

    if TrimeshGeometryBackend.available():
        optional_results["trimesh_geometry"] = {
            "status": "pass",
            "mesh_summary": TrimeshGeometryBackend.scene_mesh_summary(scene),
        }
    else:
        optional_results["trimesh_geometry"] = {
            "status": "skipped",
            "reason": "Trimesh is not installed. Run `make setup-3d` to enable this backend.",
        }

    summary = {
        "status": "pass",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene.scene_id,
        "phase": "1.9",
        "scope": "optional_standard_backend_compatibility",
        "standard_backend_report": report.to_dict(),
        "scaffold_backend": {
            "status": "pass",
            "role": "default deterministic smoke-test backend",
            "fusion_summary": scaffold_fusion.summary.to_dict(),
            "occupancy_summary": scaffold_fusion.world_model.summary().to_dict(),
            "query_results": scaffold_query_results,
        },
        "optional_results": optional_results,
        "outputs": {
            "summary": "outputs/phase1_standard_backends/summary.json",
            "summary_markdown": "outputs/phase1_standard_backends/summary.md",
        },
        "notes": [
            "Missing optional packages do not fail Phase 1.9.",
            "The Phase 2 interface remains the same regardless of backend choice.",
            "Install optional 3D packages with `make setup-3d` before formal large-scale runs.",
        ],
    }

    _write_json(OUTPUT_DIR / "summary.json", summary)
    _write_markdown(OUTPUT_DIR / "summary.md", summary)
    return summary


def _run_open3d_voxel_path(
    scene: Any,
    points_by_object: dict[str, list[tuple[float, float, float]]],
    scaffold_query_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    try:
        world_model = Open3DVoxelBackend.build_occupancy_from_labeled_points(
            points_by_object,
            voxel_size_m=0.05,
        )
    except OptionalBackendUnavailableError as exc:
        return {"status": "skipped", "reason": str(exc)}

    api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    query_results = _query_results(api)
    parity = {
        key: query_results[key]["status"] == scaffold_query_results[key]["status"]
        for key in [
            "QueryRegionOccupancy(left_free_region)",
            "QueryRegionOccupancy(center_occupied_region)",
        ]
    }
    return {
        "status": "pass" if all(parity.values()) else "warning",
        "occupancy_summary": world_model.summary().to_dict(),
        "query_results": query_results,
        "parity_with_scaffold_on_region_status": parity,
    }


def _query_results(api: WorldModelQueryAPI) -> dict[str, dict[str, Any]]:
    return {
        "QueryRegionOccupancy(left_free_region)": api.query_region_occupancy(
            "left_free_region"
        ).to_dict(),
        "QueryRegionOccupancy(center_occupied_region)": api.query_region_occupancy(
            "center_occupied_region"
        ).to_dict(),
        "QueryDistance(mug_1, bowl_1)": api.query_distance("mug_1", "bowl_1").to_dict(),
        "QuerySupport(mug_1)": api.query_support("mug_1").to_dict(),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Phase 1.9 Standard Backend Compatibility",
        "",
        f"Status: `{summary['status']}`",
        f"Scene: `{summary['scene_id']}`",
        "",
        "## Package Availability",
        "",
        "| Package | Available | Role | Install |",
        "| --- | --- | --- | --- |",
    ]
    for status in summary["standard_backend_report"]["statuses"]:
        lines.append(
            f"| {status['package']} | {status['available']} | {status['role']} | `{status['install_hint']}` |"
        )
    lines.extend(
        [
            "",
            "## Backend Results",
            "",
            "| Backend | Status | Note |",
            "| --- | --- | --- |",
            "| scaffold_occupancy | pass | Default deterministic smoke-test backend. |",
        ]
    )
    for name, result in summary["optional_results"].items():
        lines.append(f"| {name} | {result['status']} | {result.get('reason', '')} |")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            summary["standard_backend_report"]["boundary"],
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    summary = run_phase1_standard_backends_smoke()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
