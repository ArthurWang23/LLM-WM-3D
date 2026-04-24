"""Phase 1.7 smoke test for dataset adapter template contract."""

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

from src.datasets.adapter import DatasetAdapterConfig, ExternalRGBDAdapterTemplate  # noqa: E402
from src.datasets.manifest_loader import ManifestRGBDLoader  # noqa: E402
from src.datasets.synthetic_adapter import SyntheticRenderedRGBDAdapter  # noqa: E402
from src.wm.builder import WorldModelBuilder  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_adapter"


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    detail: str


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_adapter_report(path: Path, adapter_result: dict[str, Any], query_results: dict[str, Any]) -> None:
    lines = [
        "# Phase 1.7 Dataset Adapter Smoke",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| adapter | `{adapter_result['adapter_name']}` |",
        f"| status | `{adapter_result['status']}` |",
        f"| manifest | `{adapter_result['manifest_path']}` |",
        f"| frames | `{adapter_result['manifest_summary']['frame_count']}` |",
        f"| scene | `{adapter_result['manifest_summary']['scene_id']}` |",
        "",
        "## Query Results",
        "",
        "| Query | Result |",
        "| --- | --- |",
    ]
    for query_name, result in query_results.items():
        lines.append(f"| `{query_name}` | `{json.dumps(result, sort_keys=True)}` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_adapter_smoke() -> dict[str, Any]:
    config = DatasetAdapterConfig(
        output_dir="outputs/phase1_adapter/synthetic_rendered_rgbd",
        split="adapter_smoke",
        metadata={"phase": "1.7"},
    )
    adapter = SyntheticRenderedRGBDAdapter()
    adapter_result = adapter.run(config=config, base_dir=REPO_ROOT)

    loader = ManifestRGBDLoader(
        manifest_path=REPO_ROOT / adapter_result.manifest_path,
        base_dir=REPO_ROOT,
    )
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

    template_description = ExternalRGBDAdapterTemplate().describe()
    assertions = [
        AssertionResult(
            name="adapter_result_valid",
            passed=adapter_result.validation.valid and adapter_result.status == "pass",
            detail="Synthetic adapter output manifest should pass validation.",
        ),
        AssertionResult(
            name="adapter_manifest_has_required_modalities",
            passed=adapter_result.manifest.summary()["has_instance_labels"]
            and adapter_result.manifest.summary()["frame_count"] == 3,
            detail="Adapter manifest should contain three RGB-D/instance frames.",
        ),
        AssertionResult(
            name="adapter_output_loads",
            passed=len(load_result.observations) == 3 and len(load_result.scene.objects) == 5,
            detail="Manifest loader should consume adapter output without custom logic.",
        ),
        AssertionResult(
            name="adapter_output_builds_queryable_wm",
            passed=artifact.metadata["fusion_summary"]["fused_point_count"] > 0
            and query_results["QuerySupport(mug_1)"]["supported_by"] == "table_1"
            and query_results["QueryRegionOccupancy(left_free_region)"]["status"] == "free",
            detail="Adapter output should build a queryable rendered-RGB-D WM artifact.",
        ),
        AssertionResult(
            name="external_template_describes_contract",
            passed="emit DatasetManifest" in template_description["contract"],
            detail="The external adapter template should document the manifest conversion contract.",
        ),
    ]

    adapter_result_dict = adapter_result.to_dict()
    summary = {
        "status": "pass" if all(item.passed for item in assertions) else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "adapter": adapter.describe(),
        "template": template_description,
        "outputs": {
            "adapter_result": "outputs/phase1_adapter/adapter_result.json",
            "load_summary": "outputs/phase1_adapter/load_summary.json",
            "artifact_summary": "outputs/phase1_adapter/artifact_summary.json",
            "query_results": "outputs/phase1_adapter/query_results.json",
            "adapter_report": "outputs/phase1_adapter/adapter_report.md",
        },
        "assertions": [asdict(item) for item in assertions],
        "query_results": query_results,
    }

    _write_json(OUTPUT_DIR / "adapter_result.json", adapter_result_dict)
    _write_json(OUTPUT_DIR / "load_summary.json", load_result.summary())
    _write_json(OUTPUT_DIR / "artifact_summary.json", artifact.summary())
    _write_json(OUTPUT_DIR / "query_results.json", query_results)
    _write_adapter_report(OUTPUT_DIR / "adapter_report.md", adapter_result_dict, query_results)
    _write_json(OUTPUT_DIR / "smoke_result.json", summary)
    return summary


def main() -> int:
    summary = run_adapter_smoke()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
