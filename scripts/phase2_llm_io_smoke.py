"""Phase 2.1 offline LLM/LMM I/O contract smoke run."""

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
from src.llm import (  # noqa: E402
    ModelRequest,
    build_request_packages,
    parse_model_response,
    query_tool_schemas,
    response_to_prediction,
)
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.occupancy import OccupancyWorldModel  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase2_llm_io"
RGB_ARRAY_DIR = REPO_ROOT / "outputs" / "phase1_rgbd_wm" / "arrays"
RGB_PNG_DIR = REPO_ROOT / "outputs" / "phase2_view_protocol" / "images"
VIEW_PROTOCOL_PATH = REPO_ROOT / "outputs" / "phase2_view_protocol" / "view_protocol.json"


def run_phase2_llm_io_smoke() -> dict[str, Any]:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    tasks = build_phase1_reasoning_tasks(query_api)
    image_assets = _discover_rgb_image_assets()
    requests = build_request_packages(
        tasks=tasks,
        scene=scene,
        relation_table=relation_table,
        image_assets=image_assets,
        view_set_id="common_multiview" if image_assets else None,
    )

    predictions_by_key = _deterministic_predictions_by_key(
        tasks=tasks,
        query_api=query_api,
        relation_table=relation_table,
    )
    task_by_id = {task.task_id: task for task in tasks}

    mock_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    parsed_predictions: list[Prediction] = []
    usage_rows: list[dict[str, Any]] = []

    for request in requests:
        prediction = predictions_by_key[(request.method, request.task_id)]
        raw_text = _mock_raw_response(request, task_by_id[request.task_id], prediction)
        response = parse_model_response(request, raw_text=raw_text, model="offline_contract_mock")
        parsed_prediction = response_to_prediction(response)

        mock_rows.append(
            {
                "request_id": request.request_id,
                "method": request.method,
                "task_id": request.task_id,
                "raw_text": raw_text,
            }
        )
        response_rows.append(response.to_dict())
        parsed_predictions.append(parsed_prediction)
        usage_rows.append(_usage_row(request, response.to_dict()))

    metric_rows = _metric_rows(tasks, parsed_predictions, usage_rows)
    summary = {
        "status": "pass",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene.scene_id,
        "task_count": len(tasks),
        "request_count": len(requests),
        "image_asset_count": len(image_assets),
        "methods": sorted({request.method for request in requests}),
        "outputs": {
            "requests_jsonl": "outputs/phase2_llm_io/requests.jsonl",
            "mock_responses_jsonl": "outputs/phase2_llm_io/mock_responses.jsonl",
            "parsed_responses_jsonl": "outputs/phase2_llm_io/parsed_responses.jsonl",
            "parsed_predictions_jsonl": "outputs/phase2_llm_io/parsed_predictions.jsonl",
            "usage_csv": "outputs/phase2_llm_io/usage_records.csv",
            "usage_markdown": "outputs/phase2_llm_io/usage_records.md",
            "main_table_csv": "outputs/phase2_llm_io/main_table.csv",
            "main_table_markdown": "outputs/phase2_llm_io/main_table.md",
            "main_table_latex": "outputs/phase2_llm_io/main_table.tex",
            "tool_schemas": "outputs/phase2_llm_io/tool_schemas.json",
        },
        "notes": [
            "Phase 2.1 is an offline contract smoke test, not a real LLM/LMM evaluation.",
            "Token counts are deterministic estimates used for adapter parity checks.",
            "Mock responses are generated from the deterministic baseline runners.",
        ],
    }

    request_rows = [request.to_dict() for request in requests]
    prediction_rows = [prediction.to_dict() for prediction in parsed_predictions]
    usage_columns = [
        "method",
        "request_id",
        "task_id",
        "adapter_type",
        "input_tokens_est",
        "output_tokens_est",
        "total_tokens_est",
        "latency_ms",
        "tool_schema_count",
        "image_count",
        "tool_call_count",
    ]
    metric_columns = [
        "method",
        "accuracy",
        "correct",
        "total",
        "unsupported_or_pending",
        "input_tokens_est",
        "output_tokens_est",
        "total_tokens_est",
        "latency_ms",
        "request_count",
        "tool_call_count",
    ]

    write_jsonl(OUTPUT_DIR / "requests.jsonl", request_rows)
    write_jsonl(OUTPUT_DIR / "mock_responses.jsonl", mock_rows)
    write_jsonl(OUTPUT_DIR / "parsed_responses.jsonl", response_rows)
    write_jsonl(OUTPUT_DIR / "parsed_predictions.jsonl", prediction_rows)
    write_json(OUTPUT_DIR / "usage_records.json", {"rows": usage_rows})
    write_csv(OUTPUT_DIR / "usage_records.csv", usage_rows, usage_columns)
    write_markdown_table(OUTPUT_DIR / "usage_records.md", usage_rows, usage_columns, "Phase 2.1 Usage Records")
    write_json(OUTPUT_DIR / "metrics.json", {"rows": metric_rows})
    write_csv(OUTPUT_DIR / "main_table.csv", metric_rows, metric_columns)
    write_markdown_table(OUTPUT_DIR / "main_table.md", metric_rows, metric_columns, "Phase 2.1 Offline LLM IO Contract")
    write_latex_table(OUTPUT_DIR / "main_table.tex", metric_rows, metric_columns)
    write_json(
        OUTPUT_DIR / "tool_schemas.json",
        {
            "graph_only": [tool.to_dict() for tool in query_tool_schemas(include_dense_wm=False)],
            "explicit_3d_wm": [tool.to_dict() for tool in query_tool_schemas(include_dense_wm=True)],
        },
    )
    write_json(OUTPUT_DIR / "summary.json", summary)
    return summary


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
    predictions: dict[tuple[str, str], Prediction] = {}
    for runner in runners:
        for prediction in runner.run(tasks).predictions:
            predictions[(prediction.method, prediction.task_id)] = prediction
    return predictions


def _mock_raw_response(request: ModelRequest, task: ReasoningTask, prediction: Prediction) -> str:
    status = str(prediction.metadata.get("status", "answered"))
    answer = prediction.answer
    payload = {
        "task_id": request.task_id,
        "answer": answer,
        "confidence": 1.0 if answer is not None else 0.0,
        "tool_calls": _mock_tool_calls(request, task, prediction),
        "notes": prediction.metadata.get("reason") or status,
    }
    return json.dumps(payload, sort_keys=True)


def _mock_tool_calls(
    request: ModelRequest,
    task: ReasoningTask,
    prediction: Prediction,
) -> list[dict[str, Any]]:
    if request.adapter_type != "llm_tool_calling":
        return []
    if prediction.metadata.get("status") == "unsupported":
        return []

    allowed = {tool.name for tool in request.tools}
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
        if "anchor" in inputs and "candidates" in inputs:
            return {"a": inputs["anchor"], "b": inputs["candidates"][0]}
    if query_name in {"QueryPose", "QuerySupport"}:
        return {"object_id": inputs.get("object_id", inputs.get("a", inputs.get("anchor")))}
    if query_name in {"QueryRegionOccupancy", "QueryObjectsInRegion"}:
        if "region" in inputs:
            return {"region": inputs["region"]}
        if "regions" in inputs:
            return {"region": inputs["regions"][0]}
    return dict(inputs)


def _usage_row(request: ModelRequest, response_payload: dict[str, Any]) -> dict[str, Any]:
    usage = response_payload["usage"]
    tool_calls = response_payload["metadata"].get("tool_calls", [])
    return {
        "method": request.method,
        "request_id": request.request_id,
        "task_id": request.task_id,
        "adapter_type": request.adapter_type,
        "input_tokens_est": usage["input_tokens_est"],
        "output_tokens_est": usage["output_tokens_est"],
        "total_tokens_est": usage["total_tokens_est"],
        "latency_ms": usage["latency_ms"],
        "tool_schema_count": len(request.tools),
        "image_count": len(request.images),
        "tool_call_count": len(tool_calls),
    }


def _metric_rows(
    tasks: list[ReasoningTask],
    predictions: list[Prediction],
    usage_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    predictions_by_method: dict[str, list[Prediction]] = defaultdict(list)
    usage_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        predictions_by_method[prediction.method].append(prediction)
    for usage_row in usage_rows:
        usage_by_method[usage_row["method"]].append(usage_row)

    rows = []
    for method in sorted(predictions_by_method):
        metrics = evaluate_predictions(tasks, predictions_by_method[method])
        method_usage = usage_by_method[method]
        unsupported_count = sum(
            1
            for prediction in predictions_by_method[method]
            if prediction.answer is None
        )
        rows.append(
            {
                "method": method,
                "accuracy": metrics["accuracy"],
                "correct": metrics["correct"],
                "total": metrics["total"],
                "unsupported_or_pending": unsupported_count,
                "input_tokens_est": sum(row["input_tokens_est"] for row in method_usage),
                "output_tokens_est": sum(row["output_tokens_est"] for row in method_usage),
                "total_tokens_est": sum(row["total_tokens_est"] for row in method_usage),
                "latency_ms": round(sum(row["latency_ms"] for row in method_usage), 4),
                "request_count": len(method_usage),
                "tool_call_count": sum(row["tool_call_count"] for row in method_usage),
            }
        )
    return rows


def _discover_rgb_image_assets() -> list[dict[str, Any]]:
    if VIEW_PROTOCOL_PATH.exists():
        payload = json.loads(VIEW_PROTOCOL_PATH.read_text(encoding="utf-8"))
        view_set = next(
            item for item in payload["view_sets"] if item["view_set_id"] == "common_multiview"
        )
        assets_by_camera = {asset["camera_id"]: asset for asset in payload["assets"]}
        image_assets = []
        for camera_id in view_set["camera_ids"]:
            asset = assets_by_camera[camera_id]
            image_assets.append(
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
        return image_assets

    if RGB_PNG_DIR.exists():
        paths = [str(path.relative_to(REPO_ROOT)) for path in sorted(RGB_PNG_DIR.glob("*.rgb.png"))]
        if paths:
            return [
                {
                    "image_id": path.stem.replace(".rgb", "_rgb"),
                    "path": str(path.relative_to(REPO_ROOT)),
                    "media_type": "image/png",
                    "metadata": {"source": "phase2_view_protocol_png"},
                }
                for path in sorted(RGB_PNG_DIR.glob("*.rgb.png"))
            ]
    if not RGB_ARRAY_DIR.exists():
        return []
    return [
        {
            "image_id": f"view_{index}",
            "path": str(path.relative_to(REPO_ROOT)),
            "media_type": "application/octet-stream",
            "metadata": {"source": "phase1_rgbd_array"},
        }
        for index, path in enumerate(sorted(RGB_ARRAY_DIR.glob("*.rgb.npy")))
    ]


def main() -> int:
    summary = run_phase2_llm_io_smoke()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
