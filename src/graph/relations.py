"""Object-relation abstraction for the static scene graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.geometry.primitives import euclidean_distance
from src.wm.scene import Scene, SceneObject


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    predicate: str
    confidence: float = 1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "target": self.target,
            "predicate": self.predicate,
            "confidence": self.confidence,
        }


def relations_between(
    source: SceneObject,
    target: SceneObject,
    direction_threshold_m: float = 0.05,
    support_tolerance_m: float = 0.03,
    near_threshold_m: float = 0.45,
) -> list[Relation]:
    relations: list[Relation] = []
    sx, sy, sz = source.centroid
    tx, ty, tz = target.centroid

    if sx < tx - direction_threshold_m:
        relations.append(Relation(source.object_id, target.object_id, "left_of"))
    elif sx > tx + direction_threshold_m:
        relations.append(Relation(source.object_id, target.object_id, "right_of"))

    if sy > ty + direction_threshold_m:
        relations.append(Relation(source.object_id, target.object_id, "in_front_of"))
    elif sy < ty - direction_threshold_m:
        relations.append(Relation(source.object_id, target.object_id, "behind"))

    if sz > tz + direction_threshold_m:
        relations.append(Relation(source.object_id, target.object_id, "above"))
    elif sz < tz - direction_threshold_m:
        relations.append(Relation(source.object_id, target.object_id, "below"))

    if _is_supported_by(source, target, support_tolerance_m):
        relations.append(Relation(source.object_id, target.object_id, "on"))
        relations.append(Relation(source.object_id, target.object_id, "supported_by"))

    if target.aabb.contains_box(source.aabb, tolerance=support_tolerance_m):
        relations.append(Relation(source.object_id, target.object_id, "inside"))

    if euclidean_distance(source.centroid, target.centroid) <= near_threshold_m:
        relations.append(Relation(source.object_id, target.object_id, "near"))

    return relations


def derive_relation_table(scene: Scene) -> list[Relation]:
    relations: list[Relation] = []
    objects = list(scene.objects.values())
    for source in objects:
        for target in objects:
            if source.object_id == target.object_id:
                continue
            relations.extend(relations_between(source, target))
    return relations


def infer_support(scene: Scene, object_id: str) -> tuple[Optional[str], float]:
    source = scene.get_object(object_id)
    best_target: Optional[str] = None
    best_overlap = 0.0

    for target in scene.objects.values():
        if target.object_id == object_id:
            continue
        if not _is_supported_by(source, target):
            continue
        overlap = source.aabb.xy_overlap_area(target.aabb)
        if overlap > best_overlap:
            best_overlap = overlap
            best_target = target.object_id

    if best_target is None:
        return None, 0.0

    source_xy_area = max(
        1e-9,
        (source.aabb.max_xyz[0] - source.aabb.min_xyz[0])
        * (source.aabb.max_xyz[1] - source.aabb.min_xyz[1]),
    )
    confidence = min(1.0, best_overlap / source_xy_area)
    return best_target, confidence


def _is_supported_by(
    source: SceneObject,
    target: SceneObject,
    support_tolerance_m: float = 0.03,
) -> bool:
    z_gap = abs(source.aabb.bottom_z - target.aabb.top_z)
    return z_gap <= support_tolerance_m and source.aabb.xy_overlap_area(target.aabb) > 0.0
