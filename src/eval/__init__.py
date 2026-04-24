"""Benchmark runners, metrics, and result exporters."""

from src.eval.baseline_runners import (
    BaselineRunResult,
    BaselineRunner,
    ExplicitWMQueryRunner,
    GraphOnlyQueryBaselineRunner,
    ImageOnlyBaselineStub,
    SerializedGraphBaselineRunner,
)
from src.eval.baseline_payloads import build_baseline_manifests
from src.eval.metrics import evaluate_predictions, exact_match_score
from src.eval.reasoning_tasks import Prediction, ReasoningTask, build_phase1_reasoning_tasks
from src.eval.result_export import (
    write_csv,
    write_json,
    write_jsonl,
    write_latex_table,
    write_markdown_table,
)

__all__ = [
    "BaselineRunResult",
    "BaselineRunner",
    "ExplicitWMQueryRunner",
    "GraphOnlyQueryBaselineRunner",
    "ImageOnlyBaselineStub",
    "Prediction",
    "ReasoningTask",
    "SerializedGraphBaselineRunner",
    "build_baseline_manifests",
    "build_phase1_reasoning_tasks",
    "evaluate_predictions",
    "exact_match_score",
    "write_csv",
    "write_json",
    "write_jsonl",
    "write_latex_table",
    "write_markdown_table",
]
