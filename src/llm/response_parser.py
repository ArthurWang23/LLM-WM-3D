"""Parse offline model responses into benchmark predictions and usage records."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any

from src.eval.reasoning_tasks import Prediction
from src.llm.contracts import ModelRequest, ModelResponse, UsageRecord, estimate_tokens


def parse_model_response(request: ModelRequest, raw_text: str, model: str = "offline_mock") -> ModelResponse:
    start = perf_counter()
    payload = _parse_json_object(raw_text)
    task_id = str(payload.get("task_id", ""))
    if task_id != request.task_id:
        raise ValueError(f"Response task_id={task_id!r} does not match request task_id={request.task_id!r}.")
    latency_ms = (perf_counter() - start) * 1000.0
    usage = UsageRecord(
        input_tokens_est=estimate_request_tokens(request),
        output_tokens_est=estimate_tokens(raw_text),
        latency_ms=round(latency_ms, 4),
        model=model,
    )
    return ModelResponse(
        request_id=request.request_id,
        method=request.method,
        task_id=request.task_id,
        raw_text=raw_text,
        parsed_answer=payload.get("answer"),
        usage=usage,
        metadata={
            "confidence": payload.get("confidence"),
            "tool_calls": payload.get("tool_calls", []),
            "notes": payload.get("notes"),
        },
    )


def response_to_prediction(response: ModelResponse) -> Prediction:
    metadata = {
        "request_id": response.request_id,
        "usage": response.usage.to_dict(),
        "tool_calls": response.metadata.get("tool_calls", []),
    }
    if response.metadata.get("notes"):
        metadata["notes"] = response.metadata["notes"]
    return Prediction(
        task_id=response.task_id,
        answer=response.parsed_answer,
        method=response.method,
        metadata=metadata,
    )


def estimate_request_tokens(request: ModelRequest) -> int:
    message_tokens = sum(estimate_tokens(message.content) for message in request.messages)
    tool_tokens = estimate_tokens(json.dumps([tool.to_dict() for tool in request.tools], sort_keys=True))
    image_tokens = sum(estimate_tokens(image.path) for image in request.images)
    schema_tokens = estimate_tokens(json.dumps(request.response_schema, sort_keys=True))
    return message_tokens + tool_tokens + image_tokens + schema_tokens


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = _strip_code_fence(text)
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Model response must parse to a JSON object.")
    if "task_id" not in payload or "answer" not in payload:
        raise ValueError("Model response JSON must contain task_id and answer.")
    return payload


def _strip_code_fence(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()
