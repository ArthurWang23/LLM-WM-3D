"""Phase 1 smoke test for the static explicit 3D world model."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.graph.relations import derive_relation_table  # noqa: E402
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.occupancy import OccupancyWorldModel  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_static_wm"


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
        "# Phase 1 Static WM Query Results",
        "",
        "| Query | Key Result |",
        "| --- | --- |",
    ]
    for query_name, result in query_results.items():
        key_result = json.dumps(result, sort_keys=True)
        lines.append(f"| `{query_name}` | `{key_result}` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_phase1_smoke() -> dict[str, Any]:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=world_model)

    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    query_results = {
        "QueryPose(mug_1)": query_api.query_pose("mug_1").to_dict(),
        "QueryDistance(mug_1, plate_1)": query_api.query_distance("mug_1", "plate_1").to_dict(),
        "QueryRelation(mug_1, plate_1)": query_api.query_relation("mug_1", "plate_1").to_dict(),
        "QueryRelation(mug_1, table_1)": query_api.query_relation("mug_1", "table_1").to_dict(),
        "QueryRegionOccupancy(left_free_region)": query_api.query_region_occupancy(
            "left_free_region"
        ).to_dict(),
        "QueryRegionOccupancy(center_occupied_region)": query_api.query_region_occupancy(
            "center_occupied_region"
        ).to_dict(),
        "QueryObjectsInRegion(center_occupied_region)": query_api.query_objects_in_region(
            "center_occupied_region"
        ).to_dict(),
        "QuerySupport(mug_1)": query_api.query_support("mug_1").to_dict(),
    }

    assertions = [
        AssertionResult(
            name="mug_is_left_of_plate",
            passed="left_of" in query_results["QueryRelation(mug_1, plate_1)"]["relations"],
            detail="mug_1 should be left of plate_1 in the world x-axis.",
        ),
        AssertionResult(
            name="mug_is_supported_by_table",
            passed=query_results["QuerySupport(mug_1)"]["supported_by"] == "table_1",
            detail="mug_1 bottom touches table_1 top with XY overlap.",
        ),
        AssertionResult(
            name="left_region_is_free",
            passed=query_results["QueryRegionOccupancy(left_free_region)"]["status"] == "free",
            detail="left_free_region should contain no occupied voxels above the table surface.",
        ),
        AssertionResult(
            name="center_region_contains_bowl",
            passed="bowl_1" in query_results["QueryObjectsInRegion(center_occupied_region)"]["objects"],
            detail="center_occupied_region overlaps bowl_1 geometry.",
        ),
    ]

    smoke_result = {
        "status": "pass" if all(item.passed for item in assertions) else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene.scene_id,
        "object_count": len(scene.objects),
        "region_count": len(scene.regions),
        "relation_count": len(relation_table),
        "outputs": {
            "object_table": "outputs/phase1_static_wm/object_table.json",
            "region_table": "outputs/phase1_static_wm/region_table.json",
            "relation_table": "outputs/phase1_static_wm/relation_table.json",
            "occupancy_summary": "outputs/phase1_static_wm/occupancy_summary.json",
            "query_results": "outputs/phase1_static_wm/query_results.json",
            "query_results_markdown": "outputs/phase1_static_wm/query_results.md",
        },
        "assertions": [asdict(item) for item in assertions],
        "query_results": query_results,
    }

    _write_json(OUTPUT_DIR / "object_table.json", scene.object_table())
    _write_json(OUTPUT_DIR / "region_table.json", scene.region_table())
    _write_json(OUTPUT_DIR / "relation_table.json", relation_table)
    _write_json(OUTPUT_DIR / "occupancy_summary.json", world_model.summary().to_dict())
    _write_json(OUTPUT_DIR / "query_results.json", query_results)
    _write_markdown(OUTPUT_DIR / "query_results.md", query_results)
    _write_json(OUTPUT_DIR / "smoke_result.json", smoke_result)

    return smoke_result


def main() -> int:
    result = run_phase1_smoke()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
