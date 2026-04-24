"""Phase 2.4 external response-ingestion scaffold."""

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
from src.llm import build_request_packages, ingest_response_rows, response_template_rows  # noqa: E402
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.occupancy import OccupancyWorldModel  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase2_response_ingestion"
VIEW_PROTOCOL_PATH = REPO_ROOT / "outputs" / "phase2_view_protocol" / "view_protocol.json"

VIEW_INVARIANT_METHODS = {
    "baseline_b_serialized_graph_json",
    "baseline_c_graph_only_query",
    "ours_explicit_3d_wm_query",
}


def run_phase2_response_ingestion() -> dict[str, Any]:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    tasks = build_phase1_reasoning_tasks(query_api)
    view_protocol = _load_view_protocol()

    request_rows = _condition_request_rows(
        tasks=tasks,
        scene=scene,
        relation_table=relation_table,
        view_protocol=view_protocol,
    )
    template_rows = response_template_rows(request_rows)
    mock_response_rows = _mock_response_rows(
        request_rows=request_rows,
        tasks=tasks,
        query_api=query_api,
        relation_table=relation_table,
    )
    ingestion = ingest_response_rows(
        request_rows=request_rows,
        response_rows=mock_response_rows,
        model="phase2_mock_response_ingestion",
    )
    parsed_prediction_rows = _parsed_prediction_rows(tasks, ingestion.predictions)
    metric_rows = _metric_rows(tasks, parsed_prediction_rows, request_rows)
    delta_rows = _delta_rows(metric_rows)
    by_task_type_rows = _by_task_type_rows(tasks, parsed_prediction_rows, request_rows)

    summary = {
        "status": ingestion.status,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "2.4",
        "scene_id": scene.scene_id,
        "task_count": len(tasks),
        "request_count": len(request_rows),
        "mock_response_count": len(mock_response_rows),
        "parsed_response_count": len(ingestion.responses),
        "parsed_prediction_count": len(ingestion.predictions),
        "error_count": len(ingestion.errors),
        "missing_response_count": len(ingestion.missing_request_ids),
        "extra_response_count": len(ingestion.extra_response_ids),
        "outputs": {
            "request_manifest": "outputs/phase2_response_ingestion/request_manifest.jsonl",
            "response_template": "outputs/phase2_response_ingestion/response_template.jsonl",
            "mock_responses": "outputs/phase2_response_ingestion/mock_responses.jsonl",
            "parsed_responses": "outputs/phase2_response_ingestion/parsed_responses.jsonl",
            "parsed_predictions": "outputs/phase2_response_ingestion/parsed_predictions.jsonl",
            "ingestion_errors": "outputs/phase2_response_ingestion/ingestion_errors.jsonl",
            "main_table": "outputs/phase2_response_ingestion/main_table.csv",
            "delta_table": "outputs/phase2_response_ingestion/robustness_delta_table.csv",
        },
        "notes": [
            "Phase 2.4 ingests model-response JSONL files; it does not call a model API.",
            "response_template.jsonl is the handoff file for external LMM/LLM calls.",
            "mock_responses.jsonl verifies ingestion and table generation with deterministic scaffold predictions.",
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

    write_jsonl(OUTPUT_DIR / "request_manifest.jsonl", request_rows)
    write_jsonl(OUTPUT_DIR / "response_template.jsonl", template_rows)
    write_jsonl(OUTPUT_DIR / "mock_responses.jsonl", mock_response_rows)
    write_jsonl(OUTPUT_DIR / "parsed_responses.jsonl", [response.to_dict() for response in ingestion.responses])
    write_jsonl(OUTPUT_DIR / "parsed_predictions.jsonl", parsed_prediction_rows)
    write_jsonl(OUTPUT_DIR / "ingestion_errors.jsonl", [error.to_dict() for error in ingestion.errors])
    write_json(OUTPUT_DIR / "ingestion_summary.json", ingestion.to_dict())
    write_json(OUTPUT_DIR / "summary.json", summary)
    condition_rows = _condition_rows_from_requests(request_rows)
    write_csv(OUTPUT_DIR / "condition_matrix.csv", condition_rows, condition_columns)
    write_markdown_table(
        OUTPUT_DIR / "condition_matrix.md",
        condition_rows,
        condition_columns,
        "Phase 2.4 Ingestion Condition Matrix",
    )
    write_csv(OUTPUT_DIR / "main_table.csv", metric_rows, metric_columns)
    write_markdown_table(
        OUTPUT_DIR / "main_table.md",
        metric_rows,
        metric_columns,
        "Phase 2.4 Ingested Response Main Table",
    )
    write_latex_table(OUTPUT_DIR / "main_table.tex", metric_rows, metric_columns)
    write_csv(OUTPUT_DIR / "robustness_delta_table.csv", delta_rows, delta_columns)
    write_markdown_table(
        OUTPUT_DIR / "robustness_delta_table.md",
        delta_rows,
        delta_columns,
        "Phase 2.4 Ingested Response Delta Table",
    )
    write_latex_table(OUTPUT_DIR / "robustness_delta_table.tex", delta_rows, delta_columns)
    write_csv(OUTPUT_DIR / "by_task_type.csv", by_task_type_rows, by_type_columns)
    write_markdown_table(
        OUTPUT_DIR / "by_task_type.md",
        by_task_type_rows,
        by_type_columns,
        "Phase 2.4 Ingested Metrics by Task Type",
    )
    _write_markdown_summary(OUTPUT_DIR / "summary.md", summary)
    return summary


def _load_view_protocol() -> dict[str, Any]:
    if not VIEW_PROTOCOL_PATH.exists():
        raise FileNotFoundError(
            "Phase 2.4 requires outputs/phase2_view_protocol/view_protocol.json. "
            "Run `make phase2-view-protocol` first."
        )
    return json.loads(VIEW_PROTOCOL_PATH.read_text(encoding="utf-8"))


def _condition_request_rows(
    tasks: list[ReasoningTask],
    scene: Any,
    relation_table: list[dict[str, Any]],
    view_protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for view_set in view_protocol["view_sets"]:
        if view_set["robustness_split"] == "diagnostic":
            continue
        requests = build_request_packages(
            tasks=tasks,
            scene=scene,
            relation_table=relation_table,
            image_assets=_image_assets_for_view_set(view_protocol, view_set),
            view_set_id=view_set["view_set_id"],
        )
        for request in requests:
            row = request.to_dict()
            condition_id = f"{view_set['robustness_split']}::{row['method']}"
            row["condition_id"] = condition_id
            row["robustness_split"] = view_set["robustness_split"]
            row["condition_source"] = (
                "view_conditioned"
                if row["method"] == "baseline_a_image_only_stub"
                else "view_invariant_scene_context"
            )
            row["input_modality"] = _input_modality(row["method"])
            if row["method"] in VIEW_INVARIANT_METHODS:
                row["request_id"] = f"{row['method']}::{view_set['robustness_split']}::{row['task_id']}"
                row["view_set_id"] = "view_invariant"
                row["camera_ids"] = ""
            else:
                row["view_set_id"] = view_set["view_set_id"]
                row["camera_ids"] = ",".join(view_set["camera_ids"])
            row["metadata"] = dict(row.get("metadata", {}))
            row["metadata"].update(
                {
                    "condition_id": row["condition_id"],
                    "robustness_split": row["robustness_split"],
                    "view_set_id": row["view_set_id"],
                    "condition_source": row["condition_source"],
                }
            )
            rows.append(row)
    return rows


def _image_assets_for_view_set(view_protocol: dict[str, Any], view_set: dict[str, Any]) -> list[dict[str, Any]]:
    assets_by_camera = {asset["camera_id"]: asset for asset in view_protocol["assets"]}
    assets = []
    for camera_id in view_set["camera_ids"]:
        asset = assets_by_camera[camera_id]
        assets.append(
            {
                "image_id": asset["image_id"],
                "path": asset["rgb_png"],
                "media_type": "image/png",
                "metadata": {
                    "camera_id": asset["camera_id"],
                    "view_split": asset["view_split"],
                    "view_set_id": view_set["view_set_id"],
                    "robustness_split": view_set["robustness_split"],
                    "visible_instance_counts": asset["visible_instance_counts"],
                },
            }
        )
    return assets


def _mock_response_rows(
    request_rows: list[dict[str, Any]],
    tasks: list[ReasoningTask],
    query_api: WorldModelQueryAPI,
    relation_table: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    predictions_by_key = _deterministic_predictions_by_key(tasks, query_api, relation_table)
    task_by_id = {task.task_id: task for task in tasks}
    rows = []
    for request in request_rows:
        prediction = predictions_by_key[(request["method"], request["task_id"])]
        task = task_by_id[request["task_id"]]
        payload = {
            "task_id": request["task_id"],
            "answer": prediction.answer,
            "confidence": 1.0 if prediction.answer is not None else 0.0,
            "tool_calls": _mock_tool_calls(request, task, prediction),
            "notes": prediction.metadata.get("reason") or prediction.metadata.get("status", "answered"),
        }
        rows.append(
            {
                "request_id": request["request_id"],
                "task_id": request["task_id"],
                "method": request["method"],
                "condition_id": request["condition_id"],
                "robustness_split": request["robustness_split"],
                "raw_text": json.dumps(payload, sort_keys=True),
            }
        )
    return rows


def _deterministic_predictions_by_key(
    tasks: list[ReasoningTask],
    query_api: WorldModelQueryAPI,
    relation_table: list[dict[str, Any]],
) -> dict[tuple[str, str], Prediction]:
    runners = [
        ImageOnlyBaselineStub(),
        SerializedGraphBaselineRunner(scene=query_api.scene, relation_table=relation_table),
        GraphOnlyQueryBaselineRunner(query_api=query_api),
        ExplicitWMQueryRunner(query_api=query_api),
    ]
    predictions = {}
    for runner in runners:
        for prediction in runner.run(tasks).predictions:
            predictions[(prediction.method, prediction.task_id)] = prediction
    return predictions


def _mock_tool_calls(
    request: dict[str, Any],
    task: ReasoningTask,
    prediction: Prediction,
) -> list[dict[str, Any]]:
    if request["adapter_type"] != "llm_tool_calling":
        return []
    if prediction.metadata.get("status") == "unsupported":
        return []
    allowed = {tool["name"] for tool in request.get("tools", [])}
    calls = _planned_tool_calls(task)
    return [call for call in calls if call["name"] in allowed]


def _planned_tool_calls(task: ReasoningTask) -> list[dict[str, Any]]:
    calls = []
    for query_name in task.required_queries:
        if query_name == "QueryDistance" and "anchor" in task.inputs:
            for candidate in task.inputs.get("candidates", []):
                calls.append({"name": query_name, "arguments": {"a": task.inputs["anchor"], "b": candidate}})
            continue
        if query_name == "QueryRegionOccupancy" and "regions" in task.inputs:
            for region in task.inputs["regions"]:
                calls.append({"name": query_name, "arguments": {"region": region}})
            continue
        calls.append({"name": query_name, "arguments": _query_arguments(query_name, task)})
    return calls


def _query_arguments(query_name: str, task: ReasoningTask) -> dict[str, Any]:
    inputs = task.inputs
    if query_name in {"QueryRelation", "QueryDistance"}:
        if "a" in inputs and "b" in inputs:
            return {"a": inputs["a"], "b": inputs["b"]}
    if query_name in {"QueryPose", "QuerySupport"}:
        return {"object_id": inputs.get("object_id", inputs.get("a", inputs.get("anchor")))}
    if query_name in {"QueryRegionOccupancy", "QueryObjectsInRegion"}:
        if "region" in inputs:
            return {"region": inputs["region"]}
    return dict(inputs)


def _parsed_prediction_rows(
    tasks: list[ReasoningTask],
    predictions: list[Prediction],
) -> list[dict[str, Any]]:
    task_by_id = {task.task_id: task for task in tasks}
    rows = []
    for prediction in predictions:
        task = task_by_id[prediction.task_id]
        rows.append(
            {
                "condition_id": prediction.metadata.get("condition_id"),
                "robustness_split": prediction.metadata.get("robustness_split"),
                "method": prediction.method,
                "task_id": prediction.task_id,
                "task_type": task.task_type,
                "answer": prediction.answer,
                "expected": task.answer,
                "metadata": prediction.metadata,
                "view_set_id": prediction.metadata.get("view_set_id"),
                "condition_source": prediction.metadata.get("condition_source"),
            }
        )
    return rows


def _metric_rows(
    tasks: list[ReasoningTask],
    prediction_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    condition_by_id = _condition_by_id(request_rows)
    for row in prediction_rows:
        rows_by_condition[str(row["condition_id"])].append(row)

    rows = []
    for condition_id, condition in condition_by_id.items():
        predictions = _prediction_objects(rows_by_condition[condition_id])
        metrics = evaluate_predictions(tasks, predictions)
        rows.append(
            {
                "robustness_split": condition["robustness_split"],
                "method": condition["method"],
                "condition_id": condition_id,
                "view_set_id": condition["view_set_id"],
                "camera_ids": condition["camera_ids"],
                "input_modality": condition["input_modality"],
                "condition_source": condition["condition_source"],
                "accuracy": metrics["accuracy"],
                "correct": metrics["correct"],
                "total": metrics["total"],
                "unsupported_or_pending": _unsupported_count(predictions),
                "query_count": _query_count(predictions),
            }
        )
    return rows


def _by_task_type_rows(
    tasks: list[ReasoningTask],
    prediction_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    condition_by_id = _condition_by_id(request_rows)
    for row in prediction_rows:
        rows_by_condition[str(row["condition_id"])].append(row)

    rows = []
    for condition_id, condition in condition_by_id.items():
        by_type = evaluate_predictions(tasks, _prediction_objects(rows_by_condition[condition_id]))["by_task_type"]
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


def _prediction_objects(rows: list[dict[str, Any]]) -> list[Prediction]:
    return [
        Prediction(
            task_id=row["task_id"],
            answer=row["answer"],
            method=row["method"],
            metadata=row["metadata"],
        )
        for row in rows
    ]


def _condition_by_id(request_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    conditions = {}
    for row in request_rows:
        condition_id = row["condition_id"]
        conditions.setdefault(
            condition_id,
            {
                "condition_id": condition_id,
                "method": row["method"],
                "robustness_split": row["robustness_split"],
                "view_set_id": row["view_set_id"],
                "camera_ids": row["camera_ids"],
                "input_modality": row["input_modality"],
                "condition_source": row["condition_source"],
            },
        )
    return dict(sorted(conditions.items()))


def _condition_rows_from_requests(request_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(_condition_by_id(request_rows).values())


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


def _unsupported_count(predictions: list[Prediction]) -> int:
    return sum(
        1
        for prediction in predictions
        if prediction.answer is None or "pending" in str(prediction.metadata.get("notes", ""))
    )


def _query_count(predictions: list[Prediction]) -> int:
    return sum(len(prediction.metadata.get("tool_calls", [])) for prediction in predictions)


def _input_modality(method: str) -> str:
    if method == "baseline_a_image_only_stub":
        return "images"
    if method == "baseline_b_serialized_graph_json":
        return "serialized_graph_json"
    if method == "baseline_c_graph_only_query":
        return "graph_query_api"
    if method == "ours_explicit_3d_wm_query":
        return "explicit_3d_wm_query_api"
    return "unknown"


def _write_markdown_summary(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Phase 2.4 Response Ingestion",
        "",
        f"Status: `{summary['status']}`",
        f"Scene: `{summary['scene_id']}`",
        f"Requests: `{summary['request_count']}`",
        f"Parsed responses: `{summary['parsed_response_count']}`",
        f"Errors: `{summary['error_count']}`",
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {note}" for note in summary["notes"])
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    summary = run_phase2_response_ingestion()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
