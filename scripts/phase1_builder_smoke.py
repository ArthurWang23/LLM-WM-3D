"""Phase 1.4 smoke test for the unified world-model builder."""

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

from src.datasets.synthetic_rgbd import render_default_observations  # noqa: E402
from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.wm.builder import WorldModelBuilder  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_builder"


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    detail: str


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _query_snapshot(artifact: Any) -> dict[str, Any]:
    api = artifact.query_api()
    return {
        "source": artifact.source,
        "QueryRegionOccupancy(left_free_region)": api.query_region_occupancy(
            "left_free_region"
        ).to_dict(),
        "QueryRegionOccupancy(center_occupied_region)": api.query_region_occupancy(
            "center_occupied_region"
        ).to_dict(),
        "QueryRelation(mug_1, plate_1)": api.query_relation("mug_1", "plate_1").to_dict(),
        "QuerySupport(mug_1)": api.query_support("mug_1").to_dict(),
    }


def _write_comparison_table(path: Path, snapshots: list[dict[str, Any]]) -> None:
    rows = [
        "# Phase 1.4 Builder Query Comparison",
        "",
        "| Source | Left Region | Center Ratio | Mug Relation | Mug Support |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for snapshot in snapshots:
        left = snapshot["QueryRegionOccupancy(left_free_region)"]["status"]
        center = snapshot["QueryRegionOccupancy(center_occupied_region)"]["occupancy_ratio"]
        relation = snapshot["QueryRelation(mug_1, plate_1)"]["relations"]
        support = snapshot["QuerySupport(mug_1)"]["supported_by"]
        rows.append(
            f"| `{snapshot['source']}` | `{left}` | {center:.4f} | `{relation}` | `{support}` |"
        )
    rows.append("")
    path.write_text("\n".join(rows), encoding="utf-8")


def run_builder_smoke() -> dict[str, Any]:
    scene = build_tabletop_scene()
    observations = render_default_observations(scene)
    builder = WorldModelBuilder()

    object_artifact = builder.from_objects(scene)
    rgbd_artifact = builder.from_rendered_rgbd(scene, observations)
    artifacts = [object_artifact, rgbd_artifact]
    snapshots = [_query_snapshot(artifact) for artifact in artifacts]

    object_left = snapshots[0]["QueryRegionOccupancy(left_free_region)"]["status"]
    rgbd_left = snapshots[1]["QueryRegionOccupancy(left_free_region)"]["status"]
    object_center = snapshots[0]["QueryRegionOccupancy(center_occupied_region)"]["occupancy_ratio"]
    rgbd_center = snapshots[1]["QueryRegionOccupancy(center_occupied_region)"]["occupancy_ratio"]

    assertions = [
        AssertionResult(
            name="builder_exposes_two_sources",
            passed={artifact.source for artifact in artifacts} == {"objects", "rendered_rgbd"},
            detail="The unified builder should expose object and rendered-RGB-D construction paths.",
        ),
        AssertionResult(
            name="both_artifacts_queryable",
            passed=all(snapshot["QuerySupport(mug_1)"]["supported_by"] == "table_1" for snapshot in snapshots),
            detail="Both build artifacts should produce a working query API.",
        ),
        AssertionResult(
            name="free_region_consistent",
            passed=object_left == "free" and rgbd_left == "free",
            detail="Both construction paths should preserve the known free region.",
        ),
        AssertionResult(
            name="occupied_region_positive",
            passed=object_center is not None
            and object_center > 0.0
            and rgbd_center is not None
            and rgbd_center > 0.0,
            detail="Both construction paths should detect occupancy in the bowl-overlapping region.",
        ),
        AssertionResult(
            name="rgbd_artifact_records_generation_path",
            passed=rgbd_artifact.metadata.get("generation_path") == "multi_view_rgbd_to_occupancy",
            detail="The rendered-RGB-D artifact should record its WM generation path.",
        ),
    ]

    summaries = {artifact.source: artifact.summary() for artifact in artifacts}
    tables = {artifact.source: artifact.tables() for artifact in artifacts}
    summary = {
        "status": "pass" if all(item.passed for item in assertions) else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene.scene_id,
        "builder_sources": sorted(summaries),
        "outputs": {
            "artifact_summaries": "outputs/phase1_builder/artifact_summaries.json",
            "artifact_tables": "outputs/phase1_builder/artifact_tables.json",
            "query_comparison": "outputs/phase1_builder/query_comparison.json",
            "query_comparison_markdown": "outputs/phase1_builder/query_comparison.md",
        },
        "assertions": [asdict(item) for item in assertions],
        "query_comparison": snapshots,
    }

    _write_json(OUTPUT_DIR / "artifact_summaries.json", summaries)
    _write_json(OUTPUT_DIR / "artifact_tables.json", tables)
    _write_json(OUTPUT_DIR / "query_comparison.json", snapshots)
    _write_comparison_table(OUTPUT_DIR / "query_comparison.md", snapshots)
    _write_json(OUTPUT_DIR / "smoke_result.json", summary)
    return summary


def main() -> int:
    summary = run_builder_smoke()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
