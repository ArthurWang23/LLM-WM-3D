"""Baseline runner skeletons for Phase 2 reasoning experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any, Optional

from src.eval.reasoning_tasks import Prediction, ReasoningTask
from src.query_api.client import WorldModelQueryAPI
from src.wm.scene import Scene


@dataclass(frozen=True)
class BaselineRunResult:
    method: str
    status: str
    predictions: list[Prediction]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "status": self.status,
            "predictions": [prediction.to_dict() for prediction in self.predictions],
            "metadata": self.metadata,
        }


class BaselineRunner:
    method = "base"

    def run(self, tasks: list[ReasoningTask]) -> BaselineRunResult:
        start = perf_counter()
        predictions = [self.predict(task) for task in tasks]
        latency_ms = (perf_counter() - start) * 1000.0
        return BaselineRunResult(
            method=self.method,
            status="pass",
            predictions=predictions,
            metadata={
                "latency_ms": round(latency_ms, 4),
                "prediction_count": len(predictions),
                "runner_type": self.__class__.__name__,
            },
        )

    def predict(self, task: ReasoningTask) -> Prediction:
        raise NotImplementedError


class SerializedGraphBaselineRunner(BaselineRunner):
    """Baseline B skeleton over serialized object/region/relation tables."""

    method = "baseline_b_serialized_graph_json"

    def __init__(self, scene: Scene, relation_table: list[dict[str, Any]]) -> None:
        self.scene = scene
        self.relation_table = relation_table

    def run(self, tasks: list[ReasoningTask]) -> BaselineRunResult:
        result = super().run(tasks)
        metadata = dict(result.metadata)
        metadata.update(
            {
                "object_count": len(self.scene.objects),
                "region_count": len(self.scene.regions),
                "relation_count": len(self.relation_table),
                "input_form": "serialized_graph_json",
                "llm_call": False,
            }
        )
        return BaselineRunResult(result.method, result.status, result.predictions, metadata)

    def predict(self, task: ReasoningTask) -> Prediction:
        answer = _answer_from_scene_graph(task, self.scene, self.relation_table)
        return Prediction(
            task_id=task.task_id,
            answer=answer,
            method=self.method,
            metadata={"source": "deterministic_serialized_graph_runner"},
        )


class GraphOnlyQueryBaselineRunner(BaselineRunner):
    """Baseline C skeleton with graph/object queries and no dense occupancy."""

    method = "baseline_c_graph_only_query"
    blocked_queries = {"QueryRegionOccupancy"}

    def __init__(self, query_api: WorldModelQueryAPI) -> None:
        self.query_api = query_api

    def predict(self, task: ReasoningTask) -> Prediction:
        blocked = sorted(set(task.required_queries) & self.blocked_queries)
        if blocked:
            return Prediction(
                task_id=task.task_id,
                answer=None,
                method=self.method,
                metadata={
                    "status": "unsupported",
                    "blocked_queries": blocked,
                    "reason": "graph-only baseline has no dense region occupancy access",
                },
            )

        answer, query_count = _answer_with_query_api(task, self.query_api)
        return Prediction(
            task_id=task.task_id,
            answer=answer,
            method=self.method,
            metadata={"status": "answered", "query_count": query_count},
        )


class ExplicitWMQueryRunner(BaselineRunner):
    """Ours skeleton with full structured query API over explicit 3D WM."""

    method = "ours_explicit_3d_wm_query"

    def __init__(self, query_api: WorldModelQueryAPI) -> None:
        self.query_api = query_api

    def predict(self, task: ReasoningTask) -> Prediction:
        answer, query_count = _answer_with_query_api(task, self.query_api)
        return Prediction(
            task_id=task.task_id,
            answer=answer,
            method=self.method,
            metadata={"status": "answered", "query_count": query_count},
        )


class ImageOnlyBaselineStub(BaselineRunner):
    """Baseline A placeholder until rendered frame selection is fixed."""

    method = "baseline_a_image_only_stub"

    def predict(self, task: ReasoningTask) -> Prediction:
        return Prediction(
            task_id=task.task_id,
            answer=None,
            method=self.method,
            metadata={
                "status": "pending",
                "reason": "image-only LMM baseline requires rendered view selection and LMM adapter",
            },
        )


def _answer_from_scene_graph(
    task: ReasoningTask,
    scene: Scene,
    relation_table: list[dict[str, Any]],
) -> Any:
    if task.task_type == "relation_bool":
        relation = _relation_lookup(relation_table, task.inputs["a"], task.inputs["b"])
        return "yes" if task.inputs["relation"] in relation else "no"
    if task.task_type == "support":
        relation = _find_relation_target(relation_table, task.inputs["object_id"], "supported_by")
        return relation
    if task.task_type == "distance_compare":
        anchor = scene.get_object(task.inputs["anchor"])
        best_object: Optional[str] = None
        best_distance: Optional[float] = None
        for candidate_id in task.inputs["candidates"]:
            candidate = scene.get_object(candidate_id)
            distance = _centroid_distance(anchor.centroid, candidate.centroid)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_object = candidate_id
        return best_object
    if task.task_type == "objects_in_region":
        region = scene.get_region(task.inputs["region"])
        return sorted(
            obj.object_id
            for obj in scene.objects.values()
            if obj.aabb.intersects(region.aabb) and not obj.attributes.get("support_surface", False)
        )
    if task.task_type in {"region_occupancy", "region_occupancy_compare"}:
        return None
    return None


def _answer_with_query_api(task: ReasoningTask, query_api: WorldModelQueryAPI) -> tuple[Any, int]:
    if task.task_type == "relation_bool":
        result = query_api.query_relation(task.inputs["a"], task.inputs["b"])
        return ("yes" if task.inputs["relation"] in result.relations else "no", 1)
    if task.task_type == "support":
        result = query_api.query_support(task.inputs["object_id"])
        return result.supported_by, 1
    if task.task_type == "distance_compare":
        anchor = task.inputs["anchor"]
        best_object: Optional[str] = None
        best_distance: Optional[float] = None
        query_count = 0
        for candidate_id in task.inputs["candidates"]:
            result = query_api.query_distance(anchor, candidate_id)
            query_count += 1
            if best_distance is None or result.distance_m < best_distance:
                best_distance = result.distance_m
                best_object = candidate_id
        return best_object, query_count
    if task.task_type == "region_occupancy":
        result = query_api.query_region_occupancy(task.inputs["region"])
        return ("yes" if result.status == "free" else "no", 1)
    if task.task_type == "objects_in_region":
        result = query_api.query_objects_in_region(task.inputs["region"])
        return result.objects, 1
    if task.task_type == "region_occupancy_compare":
        best_region: Optional[str] = None
        best_ratio: Optional[float] = None
        query_count = 0
        for region in task.inputs["regions"]:
            result = query_api.query_region_occupancy(region)
            query_count += 1
            ratio = result.occupancy_ratio or 0.0
            if best_ratio is None or ratio > best_ratio:
                best_ratio = ratio
                best_region = region
        return best_region, query_count
    return None, 0


def _relation_lookup(
    relation_table: list[dict[str, Any]],
    source: str,
    target: str,
) -> list[str]:
    return [
        str(row["predicate"])
        for row in relation_table
        if row["source"] == source and row["target"] == target
    ]


def _find_relation_target(
    relation_table: list[dict[str, Any]],
    source: str,
    predicate: str,
) -> Optional[str]:
    for row in relation_table:
        if row["source"] == source and row["predicate"] == predicate:
            return str(row["target"])
    return None


def _centroid_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sum((av - bv) * (av - bv) for av, bv in zip(a, b)) ** 0.5
