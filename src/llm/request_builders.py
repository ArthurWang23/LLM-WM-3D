"""Build offline model request packages for each Phase 2 baseline."""

from __future__ import annotations

import json
from typing import Any

from src.eval.reasoning_tasks import ReasoningTask
from src.llm.contracts import ChatMessage, ImageInput, ModelRequest, answer_response_schema
from src.llm.tool_schemas import query_tool_schemas
from src.wm.scene import Scene


def build_request_packages(
    tasks: list[ReasoningTask],
    scene: Scene,
    relation_table: list[dict[str, Any]],
    image_paths: list[str] | None = None,
    image_assets: list[dict[str, Any]] | None = None,
    view_set_id: str | None = None,
) -> list[ModelRequest]:
    if image_assets is None:
        image_assets = [
            {
                "image_id": f"view_{index}",
                "path": path,
                "media_type": "application/octet-stream",
                "metadata": {"source": "rendered_view"},
            }
            for index, path in enumerate(image_paths or [])
        ]
    requests: list[ModelRequest] = []
    for task in tasks:
        requests.append(_image_only_request(task, image_assets, view_set_id=view_set_id))
        requests.append(_serialized_graph_request(task, scene, relation_table))
        requests.append(_query_request(task, method="baseline_c_graph_only_query", include_dense_wm=False))
        requests.append(_query_request(task, method="ours_explicit_3d_wm_query", include_dense_wm=True))
    return requests


def _image_only_request(
    task: ReasoningTask,
    image_assets: list[dict[str, Any]],
    view_set_id: str | None,
) -> ModelRequest:
    images = [
        ImageInput(
            image_id=str(asset.get("image_id", f"view_{index}")),
            path=str(asset["path"]),
            media_type=str(asset.get("media_type", "application/octet-stream")),
            metadata=dict(asset.get("metadata", {})),
        )
        for index, asset in enumerate(image_assets)
    ]
    request_task_key = f"{view_set_id}::{task.task_id}" if view_set_id else task.task_id
    return ModelRequest(
        request_id=f"baseline_a_image_only_stub::{request_task_key}",
        method="baseline_a_image_only_stub",
        task_id=task.task_id,
        adapter_type="lmm_image_only",
        messages=[
            ChatMessage(
                role="system",
                content="Answer the 3D spatial question using only the provided images.",
            ),
            ChatMessage(role="user", content=_task_prompt(task)),
        ],
        images=images,
        response_schema=answer_response_schema(),
        metadata={
            "status": "ready_with_view_protocol" if images else "pending_view_selection",
            "view_set_id": view_set_id,
        },
    )


def _serialized_graph_request(
    task: ReasoningTask,
    scene: Scene,
    relation_table: list[dict[str, Any]],
) -> ModelRequest:
    context = {
        "scene_id": scene.scene_id,
        "object_table": scene.object_table(),
        "region_table": scene.region_table(),
        "relation_table": relation_table,
    }
    return ModelRequest(
        request_id=f"baseline_b_serialized_graph_json::{task.task_id}",
        method="baseline_b_serialized_graph_json",
        task_id=task.task_id,
        adapter_type="llm_serialized_context",
        messages=[
            ChatMessage(
                role="system",
                content="Answer using only the serialized scene tables. Return JSON matching the response schema.",
            ),
            ChatMessage(
                role="user",
                content=_task_prompt(task) + "\n\nScene JSON:\n" + json.dumps(context, sort_keys=True),
            ),
        ],
        response_schema=answer_response_schema(),
        metadata={"input_form": "serialized_graph_json"},
    )


def _query_request(task: ReasoningTask, method: str, include_dense_wm: bool) -> ModelRequest:
    allowed_tools = query_tool_schemas(include_dense_wm=include_dense_wm)
    return ModelRequest(
        request_id=f"{method}::{task.task_id}",
        method=method,
        task_id=task.task_id,
        adapter_type="llm_tool_calling",
        messages=[
            ChatMessage(
                role="system",
                content="Use available structured tools as needed, then return JSON matching the response schema.",
            ),
            ChatMessage(role="user", content=_task_prompt(task)),
        ],
        tools=allowed_tools,
        response_schema=answer_response_schema(),
        metadata={
            "allowed_tools": [tool.name for tool in allowed_tools],
            "include_dense_wm": include_dense_wm,
        },
    )


def _task_prompt(task: ReasoningTask) -> str:
    return (
        f"Task ID: {task.task_id}\n"
        f"Question: {task.question}\n"
        f"Answer type: {task.answer_type}\n"
        f"Return only JSON with task_id and answer."
    )
