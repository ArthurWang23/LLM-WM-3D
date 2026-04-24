"""Build the Phase 1.2 3D reasoning fixture and oracle metrics."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.eval.baseline_payloads import build_baseline_manifests  # noqa: E402
from src.eval.metrics import evaluate_predictions  # noqa: E402
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks, oracle_predictions  # noqa: E402
from src.graph.relations import derive_relation_table  # noqa: E402
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.occupancy import OccupancyWorldModel  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1_reasoning_fixture"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    path.write_text(content + "\n", encoding="utf-8")


def _write_task_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Phase 1.2 Reasoning Fixture Tasks",
        "",
        "| Task ID | Type | Question | Answer | Required Queries |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        answer = json.dumps(row["answer"], sort_keys=True)
        required = ", ".join(row["required_queries"])
        lines.append(
            f"| `{row['task_id']}` | `{row['task_type']}` | {row['question']} | `{answer}` | `{required}` |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_metrics_table(path: Path, metrics: dict[str, Any]) -> None:
    lines = [
        "# Phase 1.2 Oracle Metrics",
        "",
        "| Slice | Accuracy | Correct | Total |",
        "| --- | ---: | ---: | ---: |",
        f"| all | {metrics['accuracy']:.3f} | {metrics['correct']} | {metrics['total']} |",
    ]
    for task_type, values in metrics["by_task_type"].items():
        lines.append(
            f"| {task_type} | {values['accuracy']:.3f} | {values['correct']} | {values['total']} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_metrics_csv(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["slice", "accuracy", "correct", "total"])
        writer.writeheader()
        writer.writerow(
            {
                "slice": "all",
                "accuracy": metrics["accuracy"],
                "correct": metrics["correct"],
                "total": metrics["total"],
            }
        )
        for task_type, values in metrics["by_task_type"].items():
            writer.writerow(
                {
                    "slice": task_type,
                    "accuracy": values["accuracy"],
                    "correct": values["correct"],
                    "total": values["total"],
                }
            )


def build_fixture() -> dict[str, Any]:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    relation_table = derive_relation_table(scene)

    tasks = build_phase1_reasoning_tasks(query_api)
    predictions = oracle_predictions(tasks)
    metrics = evaluate_predictions(tasks, predictions)
    manifests = build_baseline_manifests(scene, tasks, relation_table)

    task_rows = [task.to_dict() for task in tasks]
    prediction_rows = [prediction.to_dict() for prediction in predictions]

    _write_json(OUTPUT_DIR / "tasks.json", task_rows)
    _write_jsonl(OUTPUT_DIR / "tasks.jsonl", task_rows)
    _write_json(OUTPUT_DIR / "oracle_predictions.json", prediction_rows)
    _write_jsonl(OUTPUT_DIR / "oracle_predictions.jsonl", prediction_rows)
    _write_json(OUTPUT_DIR / "oracle_metrics.json", metrics)
    _write_json(OUTPUT_DIR / "baseline_manifests.json", manifests)
    _write_task_table(OUTPUT_DIR / "task_table.md", task_rows)
    _write_metrics_table(OUTPUT_DIR / "oracle_metrics.md", metrics)
    _write_metrics_csv(OUTPUT_DIR / "oracle_metrics.csv", metrics)

    summary = {
        "status": "pass" if metrics["accuracy"] == 1.0 else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene.scene_id,
        "task_count": len(tasks),
        "oracle_accuracy": metrics["accuracy"],
        "outputs": {
            "tasks_json": "outputs/phase1_reasoning_fixture/tasks.json",
            "tasks_jsonl": "outputs/phase1_reasoning_fixture/tasks.jsonl",
            "oracle_predictions": "outputs/phase1_reasoning_fixture/oracle_predictions.jsonl",
            "oracle_metrics_json": "outputs/phase1_reasoning_fixture/oracle_metrics.json",
            "oracle_metrics_markdown": "outputs/phase1_reasoning_fixture/oracle_metrics.md",
            "oracle_metrics_csv": "outputs/phase1_reasoning_fixture/oracle_metrics.csv",
            "baseline_manifests": "outputs/phase1_reasoning_fixture/baseline_manifests.json",
            "task_table": "outputs/phase1_reasoning_fixture/task_table.md",
        },
    }
    _write_json(OUTPUT_DIR / "summary.json", summary)
    return summary


def main() -> int:
    summary = build_fixture()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
