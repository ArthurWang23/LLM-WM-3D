"""Small 3D reasoning task fixtures and oracle predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.query_api.client import WorldModelQueryAPI


@dataclass(frozen=True)
class ReasoningTask:
    task_id: str
    scene_id: str
    task_type: str
    question: str
    inputs: dict[str, Any]
    answer: Any
    answer_type: str
    required_queries: list[str]
    evaluation: str = "exact_match"
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Prediction:
    task_id: str
    answer: Any
    method: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_phase1_reasoning_tasks(api: WorldModelQueryAPI) -> list[ReasoningTask]:
    """Build deterministic tasks from the current static scene.

    These tasks are intentionally small. They freeze benchmark shape and answer
    semantics before we plug in LLM/LMM baselines.
    """

    scene_id = api.scene.scene_id
    mug_plate = api.query_relation("mug_1", "plate_1").relations
    mug_table = api.query_relation("mug_1", "table_1").relations
    mug_support = api.query_support("mug_1")
    left_occupancy = api.query_region_occupancy("left_free_region")
    center_occupancy = api.query_region_occupancy("center_occupied_region")
    center_objects = api.query_objects_in_region("center_occupied_region")
    mug_plate_distance = api.query_distance("mug_1", "plate_1")
    mug_bowl_distance = api.query_distance("mug_1", "bowl_1")
    bowl_box = api.query_relation("bowl_1", "box_1").relations

    closer_to_mug = (
        "plate_1"
        if mug_plate_distance.distance_m < mug_bowl_distance.distance_m
        else "bowl_1"
    )
    more_occupied_region = (
        "left_free_region"
        if (left_occupancy.occupancy_ratio or 0.0)
        > (center_occupancy.occupancy_ratio or 0.0)
        else "center_occupied_region"
    )

    return [
        ReasoningTask(
            task_id="phase1_relation_mug_left_of_plate",
            scene_id=scene_id,
            task_type="relation_bool",
            question="Is mug_1 left of plate_1?",
            inputs={"a": "mug_1", "b": "plate_1", "relation": "left_of"},
            answer="yes" if "left_of" in mug_plate else "no",
            answer_type="yes_no",
            required_queries=["QueryRelation"],
            tags=["spatial_relation", "object_pair"],
        ),
        ReasoningTask(
            task_id="phase1_relation_mug_on_table",
            scene_id=scene_id,
            task_type="relation_bool",
            question="Is mug_1 on table_1?",
            inputs={"a": "mug_1", "b": "table_1", "relation": "on"},
            answer="yes" if "on" in mug_table else "no",
            answer_type="yes_no",
            required_queries=["QueryRelation", "QuerySupport"],
            tags=["support", "object_pair"],
        ),
        ReasoningTask(
            task_id="phase1_support_mug",
            scene_id=scene_id,
            task_type="support",
            question="What supports mug_1?",
            inputs={"object_id": "mug_1"},
            answer=mug_support.supported_by,
            answer_type="object_id",
            required_queries=["QuerySupport"],
            tags=["support"],
        ),
        ReasoningTask(
            task_id="phase1_distance_closer_to_mug",
            scene_id=scene_id,
            task_type="distance_compare",
            question="Which object is closer to mug_1, plate_1 or bowl_1?",
            inputs={"anchor": "mug_1", "candidates": ["plate_1", "bowl_1"]},
            answer=closer_to_mug,
            answer_type="object_id",
            required_queries=["QueryDistance"],
            tags=["distance", "comparison"],
        ),
        ReasoningTask(
            task_id="phase1_region_left_free",
            scene_id=scene_id,
            task_type="region_occupancy",
            question="Is left_free_region free?",
            inputs={"region": "left_free_region"},
            answer="yes" if left_occupancy.status == "free" else "no",
            answer_type="yes_no",
            required_queries=["QueryRegionOccupancy"],
            tags=["dense_3d_wm", "region"],
        ),
        ReasoningTask(
            task_id="phase1_region_center_objects",
            scene_id=scene_id,
            task_type="objects_in_region",
            question="Which objects are in center_occupied_region?",
            inputs={"region": "center_occupied_region"},
            answer=center_objects.objects,
            answer_type="object_id_list",
            required_queries=["QueryObjectsInRegion"],
            tags=["region", "object_grounding"],
        ),
        ReasoningTask(
            task_id="phase1_region_more_occupied",
            scene_id=scene_id,
            task_type="region_occupancy_compare",
            question="Which region is more occupied, left_free_region or center_occupied_region?",
            inputs={"regions": ["left_free_region", "center_occupied_region"]},
            answer=more_occupied_region,
            answer_type="region_id",
            required_queries=["QueryRegionOccupancy"],
            tags=["dense_3d_wm", "region", "comparison"],
        ),
        ReasoningTask(
            task_id="phase1_relation_bowl_left_of_box",
            scene_id=scene_id,
            task_type="relation_bool",
            question="Is bowl_1 left of box_1?",
            inputs={"a": "bowl_1", "b": "box_1", "relation": "left_of"},
            answer="yes" if "left_of" in bowl_box else "no",
            answer_type="yes_no",
            required_queries=["QueryRelation"],
            tags=["spatial_relation", "object_pair"],
        ),
    ]


def oracle_predictions(tasks: list[ReasoningTask]) -> list[Prediction]:
    return [
        Prediction(
            task_id=task.task_id,
            answer=task.answer,
            method="oracle_query_api",
            metadata={"source": "ground_truth_from_static_world_model"},
        )
        for task in tasks
    ]
