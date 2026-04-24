"""Evaluation metrics for offline reasoning fixtures."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.eval.reasoning_tasks import Prediction, ReasoningTask


def exact_match_score(expected: Any, predicted: Any) -> bool:
    return _normalize(expected) == _normalize(predicted)


def evaluate_predictions(
    tasks: list[ReasoningTask],
    predictions: list[Prediction],
) -> dict[str, Any]:
    task_by_id = {task.task_id: task for task in tasks}
    prediction_by_id = {prediction.task_id: prediction for prediction in predictions}

    rows: list[dict[str, Any]] = []
    by_type: dict[str, list[bool]] = defaultdict(list)

    for task in tasks:
        prediction = prediction_by_id.get(task.task_id)
        predicted_answer = None if prediction is None else prediction.answer
        correct = prediction is not None and exact_match_score(task.answer, predicted_answer)
        rows.append(
            {
                "task_id": task.task_id,
                "task_type": task.task_type,
                "expected": task.answer,
                "predicted": predicted_answer,
                "correct": correct,
            }
        )
        by_type[task.task_type].append(correct)

    total = len(tasks)
    correct_count = sum(1 for row in rows if row["correct"])
    missing_predictions = sorted(set(task_by_id) - set(prediction_by_id))
    extra_predictions = sorted(set(prediction_by_id) - set(task_by_id))

    return {
        "accuracy": correct_count / total if total else 0.0,
        "correct": correct_count,
        "total": total,
        "by_task_type": {
            task_type: {
                "accuracy": sum(values) / len(values) if values else 0.0,
                "correct": sum(values),
                "total": len(values),
            }
            for task_type, values in sorted(by_type.items())
        },
        "missing_predictions": missing_predictions,
        "extra_predictions": extra_predictions,
        "rows": rows,
    }


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, list):
        return sorted(_normalize(item) for item in value)
    if isinstance(value, tuple):
        return sorted(_normalize(item) for item in value)
    if isinstance(value, dict):
        return {key: _normalize(value[key]) for key in sorted(value)}
    return value
