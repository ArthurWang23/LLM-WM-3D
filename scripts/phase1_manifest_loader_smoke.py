"""Phase 1.6 smoke test: manifest -> RGB-D observations -> WM builder."""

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

from src.datasets.manifest_loader import ManifestRGBDLoader  # noqa: E402
from src.wm.builder import WorldModelBuilder  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_manifest_loader"
MANIFEST_PATH = REPO_ROOT / "outputs" / "phase1_manifest" / "example_manifest.json"


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    detail: str


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_query_table(path: Path, query_results: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# Phase 1.6 Manifest Loader Query Results",
        "",
        "| Query | Result |",
        "| --- | --- |",
    ]
    for query_name, result in query_results.items():
        lines.append(f"| `{query_name}` | `{json.dumps(result, sort_keys=True)}` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_manifest_loader_smoke() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MANIFEST_PATH}. Run `make phase1-manifest` before this smoke test."
        )

    loader = ManifestRGBDLoader(manifest_path=MANIFEST_PATH, base_dir=REPO_ROOT)
    load_result = loader.load()
    artifact = WorldModelBuilder().from_rendered_rgbd(
        load_result.scene,
        load_result.observations,
    )
    api = artifact.query_api()

    query_results = {
        "QueryRegionOccupancy(left_free_region)": api.query_region_occupancy(
            "left_free_region"
        ).to_dict(),
        "QueryRegionOccupancy(center_occupied_region)": api.query_region_occupancy(
            "center_occupied_region"
        ).to_dict(),
        "QuerySupport(mug_1)": api.query_support("mug_1").to_dict(),
        "QueryRelation(mug_1, plate_1)": api.query_relation("mug_1", "plate_1").to_dict(),
    }
    fusion_summary = artifact.metadata["fusion_summary"]

    assertions = [
        AssertionResult(
            name="manifest_loaded",
            passed=load_result.validation.valid,
            detail="The manifest should validate before loading observations.",
        ),
        AssertionResult(
            name="observations_loaded",
            passed=len(load_result.observations) == 3,
            detail="The loader should reconstruct three RGB-D observations.",
        ),
        AssertionResult(
            name="scene_loaded_from_annotations",
            passed=len(load_result.scene.objects) == 5 and len(load_result.scene.regions) == 3,
            detail="Scene object and region tables should load from manifest annotations.",
        ),
        AssertionResult(
            name="loaded_observations_build_wm",
            passed=fusion_summary["fused_point_count"] > 0
            and set(fusion_summary["fused_object_ids"])
            == {"table_1", "mug_1", "plate_1", "bowl_1", "box_1"},
            detail="Loaded observations should fuse into a populated occupancy WM.",
        ),
        AssertionResult(
            name="query_api_works_after_manifest_load",
            passed=query_results["QueryRegionOccupancy(left_free_region)"]["status"] == "free"
            and query_results["QueryRegionOccupancy(center_occupied_region)"]["occupancy_ratio"] > 0.0
            and query_results["QuerySupport(mug_1)"]["supported_by"] == "table_1",
            detail="The manifest-loaded WM artifact should support the same query API.",
        ),
    ]

    summary = {
        "status": "pass" if all(item.passed for item in assertions) else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(MANIFEST_PATH.relative_to(REPO_ROOT)),
        "scene_id": load_result.scene.scene_id,
        "observation_count": len(load_result.observations),
        "artifact_source": artifact.source,
        "outputs": {
            "load_summary": "outputs/phase1_manifest_loader/load_summary.json",
            "artifact_summary": "outputs/phase1_manifest_loader/artifact_summary.json",
            "query_results": "outputs/phase1_manifest_loader/query_results.json",
            "query_results_markdown": "outputs/phase1_manifest_loader/query_results.md",
        },
        "assertions": [asdict(item) for item in assertions],
        "query_results": query_results,
    }

    _write_json(OUTPUT_DIR / "load_summary.json", load_result.summary())
    _write_json(OUTPUT_DIR / "artifact_summary.json", artifact.summary())
    _write_json(OUTPUT_DIR / "query_results.json", query_results)
    _write_query_table(OUTPUT_DIR / "query_results.md", query_results)
    _write_json(OUTPUT_DIR / "smoke_result.json", summary)
    return summary


def main() -> int:
    summary = run_manifest_loader_smoke()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
