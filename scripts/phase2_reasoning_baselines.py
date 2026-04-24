"""Phase 2 baseline runner skeleton for 3D reasoning."""

from __future__ import annotations

import json
import sys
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
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks  # noqa: E402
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


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase2_reasoning_baselines"


def run_phase2_reasoning_baselines() -> dict[str, Any]:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    tasks = build_phase1_reasoning_tasks(query_api)

    runners = [
        ImageOnlyBaselineStub(),
        SerializedGraphBaselineRunner(scene=scene, relation_table=relation_table),
        GraphOnlyQueryBaselineRunner(query_api=query_api),
        ExplicitWMQueryRunner(query_api=query_api),
    ]

    run_outputs = []
    metric_rows = []
    prediction_rows = []
    unsupported_rows = []
    for runner in runners:
        run_result = runner.run(tasks)
        metrics = evaluate_predictions(tasks, run_result.predictions)
        run_outputs.append(
            {
                "run": run_result.to_dict(),
                "metrics": metrics,
            }
        )
        unsupported_count = sum(
            1
            for prediction in run_result.predictions
            if prediction.metadata.get("status") in {"unsupported", "pending"}
        )
        metric_rows.append(
            {
                "method": run_result.method,
                "accuracy": metrics["accuracy"],
                "correct": metrics["correct"],
                "total": metrics["total"],
                "unsupported_or_pending": unsupported_count,
                "latency_ms": run_result.metadata.get("latency_ms"),
                "prediction_count": run_result.metadata.get("prediction_count"),
            }
        )
        for prediction in run_result.predictions:
            prediction_rows.append(
                {
                    "method": prediction.method,
                    "task_id": prediction.task_id,
                    "answer": prediction.answer,
                    "metadata": prediction.metadata,
                }
            )
            if prediction.metadata.get("status") in {"unsupported", "pending"}:
                unsupported_rows.append(
                    {
                        "method": prediction.method,
                        "task_id": prediction.task_id,
                        "status": prediction.metadata.get("status"),
                        "reason": prediction.metadata.get("reason"),
                    }
                )

    summary = {
        "status": "pass",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene.scene_id,
        "task_count": len(tasks),
        "methods": [row["method"] for row in metric_rows],
        "outputs": {
            "run_outputs": "outputs/phase2_reasoning_baselines/run_outputs.json",
            "predictions_jsonl": "outputs/phase2_reasoning_baselines/predictions.jsonl",
            "metrics_json": "outputs/phase2_reasoning_baselines/metrics.json",
            "main_table_csv": "outputs/phase2_reasoning_baselines/main_table.csv",
            "main_table_markdown": "outputs/phase2_reasoning_baselines/main_table.md",
            "main_table_latex": "outputs/phase2_reasoning_baselines/main_table.tex",
            "unsupported_tasks": "outputs/phase2_reasoning_baselines/unsupported_tasks.json",
        },
        "notes": [
            "These are deterministic skeleton runners, not LLM/LMM calls.",
            "Baseline A is a stub until rendered view selection and LMM adapter are fixed.",
            "Baseline C intentionally cannot answer dense QueryRegionOccupancy tasks.",
        ],
    }

    columns = [
        "method",
        "accuracy",
        "correct",
        "total",
        "unsupported_or_pending",
        "latency_ms",
        "prediction_count",
    ]
    write_json(OUTPUT_DIR / "run_outputs.json", run_outputs)
    write_jsonl(OUTPUT_DIR / "predictions.jsonl", prediction_rows)
    write_json(OUTPUT_DIR / "metrics.json", {"rows": metric_rows})
    write_json(OUTPUT_DIR / "unsupported_tasks.json", unsupported_rows)
    write_csv(OUTPUT_DIR / "main_table.csv", metric_rows, columns)
    write_markdown_table(OUTPUT_DIR / "main_table.md", metric_rows, columns, "Phase 2 Reasoning Baseline Skeleton")
    write_latex_table(OUTPUT_DIR / "main_table.tex", metric_rows, columns)
    write_json(OUTPUT_DIR / "summary.json", summary)
    return summary


def main() -> int:
    summary = run_phase2_reasoning_baselines()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
