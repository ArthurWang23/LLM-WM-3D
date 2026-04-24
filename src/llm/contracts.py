"""Offline LLM/LMM request and response contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImageInput:
    image_id: str
    path: str
    media_type: str = "application/octet-stream"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolSchema:
    name: str
    description: str
    parameters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UsageRecord:
    input_tokens_est: int
    output_tokens_est: int
    latency_ms: float
    model: str = "offline_mock"

    @property
    def total_tokens_est(self) -> int:
        return self.input_tokens_est + self.output_tokens_est

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["total_tokens_est"] = self.total_tokens_est
        return payload


@dataclass(frozen=True)
class ModelRequest:
    request_id: str
    method: str
    task_id: str
    adapter_type: str
    messages: list[ChatMessage]
    tools: list[ToolSchema] = field(default_factory=list)
    images: list[ImageInput] = field(default_factory=list)
    response_schema: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "method": self.method,
            "task_id": self.task_id,
            "adapter_type": self.adapter_type,
            "messages": [message.to_dict() for message in self.messages],
            "tools": [tool.to_dict() for tool in self.tools],
            "images": [image.to_dict() for image in self.images],
            "response_schema": self.response_schema,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ModelResponse:
    request_id: str
    method: str
    task_id: str
    raw_text: str
    parsed_answer: Any
    usage: UsageRecord
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "method": self.method,
            "task_id": self.task_id,
            "raw_text": self.raw_text,
            "parsed_answer": self.parsed_answer,
            "usage": self.usage.to_dict(),
            "metadata": self.metadata,
        }


def answer_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["task_id", "answer"],
        "properties": {
            "task_id": {"type": "string"},
            "answer": {
                "description": "Answer using the task's requested answer_type.",
                "type": ["string", "array", "null"],
            },
            "confidence": {"type": "number"},
            "tool_calls": {
                "type": "array",
                "items": {"type": "object"},
            },
            "notes": {"type": "string"},
        },
    }


def estimate_tokens(text: str) -> int:
    """Small deterministic token estimate for offline accounting."""

    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
