"""Phase 2.3 robustness-aware result table scaffold."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.eval.baseline_runners import (  # noqa: E402
    ExplicitWMQueryRunner,
    GraphOnlyQueryBaselineRunner,
    ImageOnlyBaselineStub,
    SerializedGraphBaselineRunner,
)
from src.eval.metrics import evaluate_predictions  # noqa: E402
from src.eval.reasoning_tasks import Prediction, ReasoningTask, build_phase1_reasoning_tasks  # noqa: E402
from src.eval.result_export import (  # noqa: E402
    write_csv,
    write_json,
    write_jsonl,
    write_latex_table,
    write_markdown_table,
)
from src.graph.relations import derive_relation_table  # noqa: E402
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.occupancy import OccupancyWorldModel  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase2_robustness_tables"
VIEW_PROTOCOL_PATH = REPO_ROOT / "outputs" / "phase2_view_protocol" / "view_protocol.json"

VIEW_CONDITIONED_METHODS = {"baseline_a_image_only_stub"}
VIEW_INVARIANT_METHODS = {
    "baseline_b_serialized_graph_json",
    "baseline_c_graph_only_query",
    "ours_explicit_3d_wm_query",
}


def run_phase2_robustness_tables() -> dict[str, Any]:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    tasks = build_phase1_reasoning_tasks(query_api)
    view_protocol = _load_view_protocol()
    conditions = _condition_rows(view_protocol)

    predictions_by_method = _run_baseline_predictions(
        tasks=tasks,
        query_api=query_api,
        relation_table=relation_table,
    )
    prediction_rows = _prediction_rows_by_condition(
        tasks=tasks,
        conditions=conditions,
        predictions_by_method=predictions_by_method,
    )
    metric_rows = _metric_rows_by_condition(tasks, prediction_rows, conditions)
    by_task_type_rows = _by_task_type_rows(tasks, prediction_rows, conditions)
    delta_rows = _delta_rows(metric_rows)

    summary = {
        "status": "pass",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "2.3",
        "scene_id": scene.scene_id,
        "task_count": len(tasks),
        "condition_count": len(conditions),
        "prediction_count": len(prediction_rows),
        "robustness_splits": sorted({row["robustness_split"] for row in conditions}),
        "methods": sorted({row["method"] for row in conditions}),
        "outputs": {
            "condition_matrix": "outputs/phase2_robustness_tables/condition_matrix.csv",
            "predictions": "outputs/phase2_robustness_tables/predictions_by_condition.jsonl",
            "main_table": "outputs/phase2_robustness_tables/main_table.csv",
            "delta_table": "outputs/phase2_robustness_tables/robustness_delta_table.csv",
            "by_task_type": "outputs/phase2_robustness_tables/by_task_type.csv",
            "summary": "outputs/phase2_robustness_tables/summary.json",
        },
        "notes": [
            "Phase 2.3 fixes common/uncommon result aggregation; it does not call an LMM/LLM.",
            "Image-only rows are view-conditioned and still use pending stub predictions.",
            "Graph, graph-query, and WM-query rows are duplicated across splits as view-invariant baselines.",
        ],
    }

    condition_columns = [
        "condition_id",
        "method",
        "robustness_split",
        "view_set_id",
        "camera_ids",
        "input_modality",
        "condition_source",
        "prediction_source",
    ]
    metric_columns = [
        "robustness_split",
        "method",
        "condition_id",
        "view_set_id",
        "camera_ids",
        "input_modality",
        "condition_source",
        "accuracy",
        "correct",
        "total",
        "unsupported_or_pending",
        "query_count",
    ]
    delta_columns = [
        "method",
        "common_accuracy",
        "uncommon_accuracy",
        "uncommon_minus_common",
        "common_unsupported_or_pending",
        "uncommon_unsupported_or_pending",
    ]
    by_type_columns = [
        "robustness_split",
        "method",
        "task_type",
        "accuracy",
        "correct",
        "total",
    ]

    write_json(OUTPUT_DIR / "summary.json", summary)
    write_csv(OUTPUT_DIR / "condition_matrix.csv", conditions, condition_columns)
    write_markdown_table(
        OUTPUT_DIR / "condition_matrix.md",
        conditions,
        condition_columns,
        "Phase 2.3 Robustness Condition Matrix",
    )
    write_jsonl(OUTPUT_DIR / "predictions_by_condition.jsonl", prediction_rows)
    write_json(OUTPUT_DIR / "metrics.json", {"rows": metric_rows})
    write_csv(OUTPUT_DIR / "main_table.csv", metric_rows, metric_columns)
    write_markdown_table(
        OUTPUT_DIR / "main_table.md",
        metric_rows,
        metric_columns,
        "Phase 2.3 Robustness-Aware Main Table",
    )
    write_latex_table(OUTPUT_DIR / "main_table.tex", metric_rows, metric_columns)
    write_csv(OUTPUT_DIR / "robustness_delta_table.csv", delta_rows, delta_columns)
    write_markdown_table(
        OUTPUT_DIR / "robustness_delta_table.md",
        delta_rows,
        delta_columns,
        "Phase 2.3 Common-Uncommon Delta Table",
    )
    write_latex_table(OUTPUT_DIR / "robustness_delta_table.tex", delta_rows, delta_columns)
    write_csv(OUTPUT_DIR / "by_task_type.csv", by_task_type_rows, by_type_columns)
    write_markdown_table(
        OUTPUT_DIR / "by_task_type.md",
        by_task_type_rows,
        by_type_columns,
        "Phase 2.3 Metrics by Task Type",
    )
    _write_markdown_summary(OUTPUT_DIR / "summary.md", summary)
    return summary


def _load_view_protocol() -> dict[str, Any]:
    if not VIEW_PROTOCOL_PATH.exists():
        raise FileNotFoundError(
            "Phase 2.3 requires outputs/phase2_view_protocol/view_protocol.json. "
            "Run `make phase2-view-protocol` first."
        )
    return json.loads(VIEW_PROTOCOL_PATH.read_text(encoding="utf-8"))


def _condition_rows(view_protocol: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    active_view_sets = [
        view_set for view_set in view_protocol["view_sets"] if view_set["robustness_split"] != "diagnostic"
    ]
    for view_set in active_view_sets:
        camera_ids = ",".join(view_set["camera_ids"])
        rows.append(
            {
                "condition_id": f"{view_set['robustness_split']}::baseline_a_image_only_stub",
                "method": "baseline_a_image_only_stub",
                "robustness_split": view_set["robustness_split"],
                "view_set_id": view_set["view_set_id"],
                "camera_ids": camera_ids,
                "input_modality": "images",
                "condition_source": "view_conditioned",
                "prediction_source": "pending_lmm_stub",
            }
        )
        for method in sorted(VIEW_INVARIANT_METHODS):
            rows.append(
                {
                    "condition_id": f"{view_set['robustness_split']}::{method}",
                    "method": method,
                    "robustness_split": view_set["robustness_split"],
                    "view_set_id": "view_invariant",
                    "camera_ids": "",
                    "input_modality": _input_modality(method),
                    "condition_source": "view_invariant_scene_context",
                    "prediction_source": "deterministic_scaffold_runner",
                }
            )
    return rows


def _run_baseline_predictions(
    tasks: list[ReasoningTask],
    query_api: WorldModelQueryAPI,
    relation_table: list[dict[str, Any]],
) -> dict[str, list[Prediction]]:
    runners = [
        ImageOnlyBaselineStub(),
        SerializedGraphBaselineRunner(scene=query_api.scene, relation_table=relation_table),
        GraphOnlyQueryBaselineRunner(query_api=query_api),
        ExplicitWMQueryRunner(query_api=query_api),
    ]
    return {runner.method: runner.run(tasks).predictions for runner in runners}


def _prediction_rows_by_condition(
    tasks: list[ReasoningTask],
    conditions: list[dict[str, Any]],
    predictions_by_method: dict[str, list[Prediction]],
) -> list[dict[str, Any]]:
    task_by_id = {task.task_id: task for task in tasks}
    rows = []
    for condition in conditions:
        for prediction in predictions_by_method[condition["method"]]:
            task = task_by_id[prediction.task_id]
            rows.append(
                {
                    "condition_id": condition["condition_id"],
                    "robustness_split": condition["robustness_split"],
                    "method": condition["method"],
                    "task_id": prediction.task_id,
                    "task_type": task.task_type,
                    "answer": prediction.answer,
                    "expected": task.answer,
                    "metadata": prediction.metadata,
                    "view_set_id": condition["view_set_id"],
                    "condition_source": condition["condition_source"],
                }
            )
    return rows


def _metric_rows_by_condition(
    tasks: list[ReasoningTask],
    prediction_rows: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in prediction_rows:
        rows_by_condition[row["condition_id"]].append(row)

    metric_rows = []
    for condition in conditions:
        predictions = [
            Prediction(
                task_id=row["task_id"],
                answer=row["answer"],
                method=row["method"],
                metadata=row["metadata"],
            )
            for row in rows_by_condition[condition["condition_id"]]
        ]
        metrics = evaluate_predictions(tasks, predictions)
        unsupported_count = sum(
            1
            for prediction in predictions
            if prediction.metadata.get("status") in {"pending", "unsupported"} or prediction.answer is None
        )
        metric_rows.append(
            {
                "robustness_split": condition["robustness_split"],
                "method": condition["method"],
                "condition_id": condition["condition_id"],
                "view_set_id": condition["view_set_id"],
                "camera_ids": condition["camera_ids"],
                "input_modality": condition["input_modality"],
                "condition_source": condition["condition_source"],
                "accuracy": metrics["accuracy"],
                "correct": metrics["correct"],
                "total": metrics["total"],
                "unsupported_or_pending": unsupported_count,
                "query_count": _query_count(predictions),
            }
        )
    return metric_rows


def _by_task_type_rows(
    tasks: list[ReasoningTask],
    prediction_rows: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in prediction_rows:
        rows_by_condition[row["condition_id"]].append(row)

    rows = []
    for condition in conditions:
        predictions = [
            Prediction(
                task_id=row["task_id"],
                answer=row["answer"],
                method=row["method"],
                metadata=row["metadata"],
            )
            for row in rows_by_condition[condition["condition_id"]]
        ]
        by_type = evaluate_predictions(tasks, predictions)["by_task_type"]
        for task_type, metrics in by_type.items():
            rows.append(
                {
                    "robustness_split": condition["robustness_split"],
                    "method": condition["method"],
                    "task_type": task_type,
                    "accuracy": metrics["accuracy"],
                    "correct": metrics["correct"],
                    "total": metrics["total"],
                }
            )
    return rows


def _delta_rows(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method = defaultdict(dict)
    for row in metric_rows:
        by_method[row["method"]][row["robustness_split"]] = row

    rows = []
    for method in sorted(by_method):
        common = by_method[method].get("common")
        uncommon = by_method[method].get("uncommon")
        if not common or not uncommon:
            continue
        rows.append(
            {
                "method": method,
                "common_accuracy": common["accuracy"],
                "uncommon_accuracy": uncommon["accuracy"],
                "uncommon_minus_common": uncommon["accuracy"] - common["accuracy"],
                "common_unsupported_or_pending": common["unsupported_or_pending"],
                "uncommon_unsupported_or_pending": uncommon["unsupported_or_pending"],
            }
        )
    return rows


def _query_count(predictions: list[Prediction]) -> int:
    return sum(int(prediction.metadata.get("query_count", 0)) for prediction in predictions)


def _input_modality(method: str) -> str:
    if method == "baseline_b_serialized_graph_json":
        return "serialized_graph_json"
    if method == "baseline_c_graph_only_query":
        return "graph_query_api"
    if method == "ours_explicit_3d_wm_query":
        return "explicit_3d_wm_query_api"
    return "unknown"


def _write_markdown_summary(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Phase 2.3 Robustness Tables",
        "",
        f"Status: `{summary['status']}`",
        f"Scene: `{summary['scene_id']}`",
        f"Conditions: `{summary['condition_count']}`",
        f"Predictions: `{summary['prediction_count']}`",
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {note}" for note in summary["notes"])
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    summary = run_phase2_robustness_tables()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
