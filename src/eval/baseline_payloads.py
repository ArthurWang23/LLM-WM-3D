"""Baseline input manifests for the reasoning fixture."""

from __future__ import annotations

from typing import Any

from src.eval.reasoning_tasks import ReasoningTask
from src.graph.relations import Relation
from src.wm.scene import Scene


def build_baseline_manifests(
    scene: Scene,
    tasks: list[ReasoningTask],
    relation_table: list[Relation],
) -> dict[str, Any]:
    task_brief = [
        {
            "task_id": task.task_id,
            "question": task.question,
            "answer_type": task.answer_type,
        }
        for task in tasks
    ]

    return {
        "baseline_a_image_only": {
            "description": "Image-only LLM/LMM baseline. Rendering is not attached in Phase 1.2.",
            "status": "pending_rendered_views",
            "expected_inputs": ["multi_view_rgb_or_rgbd_images", "view_metadata"],
            "tasks": task_brief,
        },
        "baseline_b_serialized_graph_json": {
            "description": "Serialized object, region, and relation tables passed as text/JSON.",
            "status": "ready_for_prompt_adapter",
            "payload": {
                "scene_id": scene.scene_id,
                "object_table": scene.object_table(),
                "region_table": scene.region_table(),
                "relation_table": [relation.to_dict() for relation in relation_table],
                "tasks": task_brief,
            },
        },
        "baseline_c_graph_only_query": {
            "description": "Query access to object/relation abstraction without dense occupancy.",
            "status": "ready_for_tool_adapter",
            "allowed_queries": [
                "QueryPose",
                "QueryDistance",
                "QueryRelation",
                "QueryObjectsInRegion",
                "QuerySupport",
            ],
            "blocked_queries": ["QueryRegionOccupancy"],
            "tasks": task_brief,
        },
        "ours_explicit_3d_wm_query": {
            "description": "Structured query access to explicit 3D WM and graph abstraction.",
            "status": "ready_for_tool_adapter",
            "allowed_queries": [
                "QueryPose",
                "QueryDistance",
                "QueryRelation",
                "QueryRegionOccupancy",
                "QueryObjectsInRegion",
                "QuerySupport",
            ],
            "tasks": task_brief,
        },
    }
