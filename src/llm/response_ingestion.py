"""Ingest external model-response JSONL files into benchmark predictions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.eval.reasoning_tasks import Prediction
from src.llm.contracts import ChatMessage, ImageInput, ModelRequest, ModelResponse, ToolSchema
from src.llm.response_parser import parse_model_response, response_to_prediction


@dataclass(frozen=True)
class IngestionError:
    request_id: str
    error_type: str
    message: str
    row: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "error_type": self.error_type,
            "message": self.message,
            "row": self.row,
        }


@dataclass(frozen=True)
class IngestionResult:
    responses: list[ModelResponse]
    predictions: list[Prediction]
    errors: list[IngestionError]
    missing_request_ids: list[str]
    extra_response_ids: list[str]

    @property
    def status(self) -> str:
        return "pass" if not self.errors and not self.missing_request_ids and not self.extra_response_ids else "fail"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "responses": [response.to_dict() for response in self.responses],
            "predictions": [prediction.to_dict() for prediction in self.predictions],
            "errors": [error.to_dict() for error in self.errors],
            "missing_request_ids": self.missing_request_ids,
            "extra_response_ids": self.extra_response_ids,
        }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object.")
        rows.append(payload)
    return rows


def model_request_from_dict(row: dict[str, Any]) -> ModelRequest:
    return ModelRequest(
        request_id=str(row["request_id"]),
        method=str(row["method"]),
        task_id=str(row["task_id"]),
        adapter_type=str(row["adapter_type"]),
        messages=[
            ChatMessage(role=str(message["role"]), content=str(message["content"]))
            for message in row.get("messages", [])
        ],
        tools=[
            ToolSchema(
                name=str(tool["name"]),
                description=str(tool.get("description", "")),
                parameters=dict(tool.get("parameters", {})),
            )
            for tool in row.get("tools", [])
        ],
        images=[
            ImageInput(
                image_id=str(image["image_id"]),
                path=str(image["path"]),
                media_type=str(image.get("media_type", "application/octet-stream")),
                metadata=dict(image.get("metadata", {})),
            )
            for image in row.get("images", [])
        ],
        response_schema=dict(row.get("response_schema", {})),
        metadata=dict(row.get("metadata", {})),
    )


def response_row_to_raw_text(row: dict[str, Any]) -> str:
    if "raw_text" in row:
        return str(row["raw_text"])
    payload = {
        "task_id": row.get("task_id"),
        "answer": row.get("answer"),
        "confidence": row.get("confidence"),
        "tool_calls": row.get("tool_calls", []),
        "notes": row.get("notes", ""),
    }
    return json.dumps(payload, sort_keys=True)


def response_template_rows(request_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "request_id": row["request_id"],
            "task_id": row["task_id"],
            "method": row["method"],
            "condition_id": row.get("condition_id"),
            "robustness_split": row.get("robustness_split"),
            "answer": None,
            "confidence": None,
            "tool_calls": [],
            "notes": "Fill this row with a real model response or replace with raw_text.",
        }
        for row in request_rows
    ]


def ingest_response_rows(
    request_rows: list[dict[str, Any]],
    response_rows: list[dict[str, Any]],
    model: str = "external_jsonl",
) -> IngestionResult:
    request_by_id = {str(row["request_id"]): row for row in request_rows}
    response_by_id = {str(row.get("request_id", "")): row for row in response_rows}

    missing_request_ids = sorted(set(request_by_id) - set(response_by_id))
    extra_response_ids = sorted(set(response_by_id) - set(request_by_id))
    errors = [
        IngestionError(
            request_id=request_id,
            error_type="missing_response",
            message="No response row was found for this request_id.",
            row=request_by_id[request_id],
        )
        for request_id in missing_request_ids
    ]
    errors.extend(
        IngestionError(
            request_id=request_id,
            error_type="extra_response",
            message="Response row does not match any known request_id.",
            row=response_by_id[request_id],
        )
        for request_id in extra_response_ids
    )

    responses: list[ModelResponse] = []
    predictions: list[Prediction] = []
    for request_id in sorted(set(request_by_id) & set(response_by_id)):
        request_row = request_by_id[request_id]
        response_row = response_by_id[request_id]
        try:
            request = model_request_from_dict(request_row)
            response = parse_model_response(
                request=request,
                raw_text=response_row_to_raw_text(response_row),
                model=model,
            )
        except Exception as exc:  # pragma: no cover - exact parser errors are covered by tests.
            errors.append(
                IngestionError(
                    request_id=request_id,
                    error_type="parse_error",
                    message=str(exc),
                    row=response_row,
                )
            )
            continue

        prediction = response_to_prediction(response)
        prediction_metadata = dict(prediction.metadata)
        for key in ["condition_id", "robustness_split", "view_set_id", "condition_source"]:
            if key in request_row:
                prediction_metadata[key] = request_row[key]
        prediction_metadata["ingestion_model"] = model
        predictions.append(
            Prediction(
                task_id=prediction.task_id,
                answer=prediction.answer,
                method=prediction.method,
                metadata=prediction_metadata,
            )
        )
        responses.append(response)

    return IngestionResult(
        responses=responses,
        predictions=predictions,
        errors=errors,
        missing_request_ids=missing_request_ids,
        extra_response_ids=extra_response_ids,
    )
