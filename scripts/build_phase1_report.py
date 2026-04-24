"""Build a Phase 1 acceptance report from generated outputs."""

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


OUTPUT_DIR = REPO_ROOT / "outputs"


@dataclass(frozen=True)
class PhaseCheck:
    name: str
    status: str
    source_file: str
    key_metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_phase1_report() -> dict[str, Any]:
    checks = [
        _phase0_check(),
        _static_wm_check(),
        _reasoning_fixture_check(),
        _rgbd_wm_check(),
        _builder_check(),
        _manifest_check(),
        _loader_check(),
        _adapter_check(),
        _standard_backends_check(),
    ]
    report = {
        "status": "pass" if all(check.status == "pass" for check in checks) else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 1",
        "scope": {
            "in_scope": [
                "static explicit 3D world model scaffold",
                "multi-view RGB-D/instance observation path",
                "occupancy fusion",
                "object and relation abstraction",
                "structured query API",
                "manifest and adapter contracts",
                "optional standard 3D backend compatibility",
                "small reasoning fixture with oracle metrics",
            ],
            "out_of_scope": [
                "real robot execution",
                "low-level control",
                "tactile or deformable reasoning",
                "large world-model training",
                "LLM fine-tuning",
            ],
        },
        "checks": [check.to_dict() for check in checks],
        "acceptance": {
            "query_api_answers_sample_questions": _check_passed(checks, "Static WM Query API"),
            "rgbd_observations_generate_occupancy": _check_passed(checks, "RGB-D Generated WM"),
            "manifest_loader_connects_to_builder": _check_passed(checks, "Manifest Loader"),
            "adapter_contract_connects_to_pipeline": _check_passed(checks, "Dataset Adapter"),
            "standard_backend_contract_available": _check_passed(checks, "Standard 3D Backends"),
            "reasoning_fixture_available": _check_passed(checks, "Reasoning Fixture"),
        },
        "next_phase_recommendation": (
            "Start Phase 2 with baseline runner skeletons over the existing reasoning fixture: "
            "serialized graph/JSON, graph-only query, and explicit 3D WM query. Keep image-only "
            "baseline gated behind rendered RGB frame selection. Use the same Query API if a "
            "standard Open3D/Trimesh backend is enabled for formal runs."
        ),
    }

    _write_json(OUTPUT_DIR / "phase1_report.json", report)
    _write_markdown(OUTPUT_DIR / "phase1_report.md", report)
    return report


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _phase0_check() -> PhaseCheck:
    path = OUTPUT_DIR / "smoke" / "smoke_result.json"
    payload = _read_json(path)
    return PhaseCheck(
        name="Phase 0 Scaffold",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={
            "checked_paths": len(payload["checked_paths"]),
            "missing_paths": len(payload["missing_paths"]),
        },
    )


def _static_wm_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_static_wm" / "smoke_result.json"
    payload = _read_json(path)
    return PhaseCheck(
        name="Static WM Query API",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={
            "object_count": payload["object_count"],
            "region_count": payload["region_count"],
            "relation_count": payload["relation_count"],
            "assertions": _assertion_count(payload),
        },
    )


def _reasoning_fixture_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_reasoning_fixture" / "summary.json"
    payload = _read_json(path)
    return PhaseCheck(
        name="Reasoning Fixture",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={"task_count": payload["task_count"], "oracle_accuracy": payload["oracle_accuracy"]},
    )


def _rgbd_wm_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_rgbd_wm" / "smoke_result.json"
    payload = _read_json(path)
    fusion = payload["fusion_summary"]
    occupancy = payload["occupancy_summary"]
    return PhaseCheck(
        name="RGB-D Generated WM",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={
            "camera_count": payload["camera_count"],
            "fused_point_count": fusion["fused_point_count"],
            "fused_object_count": len(fusion["fused_object_ids"]),
            "occupied_voxels": occupancy["total_occupied_voxels"],
            "assertions": _assertion_count(payload),
        },
    )


def _builder_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_builder" / "smoke_result.json"
    payload = _read_json(path)
    return PhaseCheck(
        name="WorldModelBuilder",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={"builder_sources": payload["builder_sources"], "assertions": _assertion_count(payload)},
    )


def _manifest_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_manifest" / "summary.json"
    payload = _read_json(path)
    validation = payload["validation"]
    return PhaseCheck(
        name="Dataset Manifest",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={
            "frame_count": validation["summary"]["frame_count"],
            "has_instance_labels": validation["summary"]["has_instance_labels"],
            "missing_paths": len(validation["missing_paths"]),
            "assertions": _assertion_count(payload),
        },
    )


def _loader_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_manifest_loader" / "smoke_result.json"
    payload = _read_json(path)
    return PhaseCheck(
        name="Manifest Loader",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={
            "observation_count": payload["observation_count"],
            "artifact_source": payload["artifact_source"],
            "assertions": _assertion_count(payload),
        },
    )


def _adapter_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_adapter" / "smoke_result.json"
    payload = _read_json(path)
    return PhaseCheck(
        name="Dataset Adapter",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={
            "adapter": payload["adapter"]["adapter_name"],
            "source_type": payload["adapter"]["source_type"],
            "assertions": _assertion_count(payload),
        },
    )


def _standard_backends_check() -> PhaseCheck:
    path = OUTPUT_DIR / "phase1_standard_backends" / "summary.json"
    payload = _read_json(path)
    statuses = payload["standard_backend_report"]["statuses"]
    return PhaseCheck(
        name="Standard 3D Backends",
        status=payload["status"],
        source_file=_relative(path),
        key_metrics={
            "optional_packages": {
                status["package"]: status["available"] for status in statuses
            },
            "open3d_status": payload["optional_results"]["open3d_voxel"]["status"],
            "trimesh_status": payload["optional_results"]["trimesh_geometry"]["status"],
        },
    )


def _assertion_count(payload: dict[str, Any]) -> dict[str, int]:
    assertions = payload.get("assertions", [])
    passed = sum(1 for item in assertions if item.get("passed") is True)
    return {"passed": passed, "total": len(assertions)}


def _check_passed(checks: list[PhaseCheck], name: str) -> bool:
    return any(check.name == name and check.status == "pass" for check in checks)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = ["# Phase 1 Acceptance Report", "", f"Status: `{report['status']}`", ""]
    lines.extend(["## Scope", "", "In scope:"])
    lines.extend(f"- {item}" for item in report["scope"]["in_scope"])
    lines.extend(["", "Out of scope:"])
    lines.extend(f"- {item}" for item in report["scope"]["out_of_scope"])
    lines.extend(["", "## Checks", "", "| Check | Status | Key Metrics | Source |", "| --- | --- | --- | --- |"])
    for check in report["checks"]:
        metrics = json.dumps(check["key_metrics"], sort_keys=True)
        lines.append(f"| {check['name']} | `{check['status']}` | `{metrics}` | `{check['source_file']}` |")
    lines.extend(["", "## Acceptance", "", "| Criterion | Passed |", "| --- | --- |"])
    for criterion, passed in report["acceptance"].items():
        lines.append(f"| `{criterion}` | `{passed}` |")
    lines.extend(["", "## Next", "", report["next_phase_recommendation"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    report = build_phase1_report()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
