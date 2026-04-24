"""Structured query API over a static explicit 3D world model."""

from __future__ import annotations

from dataclasses import dataclass

from src.geometry.primitives import euclidean_distance
from src.graph.relations import infer_support, relations_between
from src.query_api.schemas import (
    DistanceResult,
    ObjectsInRegionResult,
    PoseResult,
    RegionOccupancyResult,
    RelationResult,
    SupportResult,
)
from src.wm.occupancy import OccupancyWorldModel
from src.wm.scene import Scene


@dataclass
class WorldModelQueryAPI:
    scene: Scene
    world_model: OccupancyWorldModel

    def query_pose(self, object_id: str) -> PoseResult:
        obj = self.scene.get_object(object_id)
        return PoseResult(
            object_id=obj.object_id,
            category=obj.category,
            centroid=list(obj.aabb.centroid),
            aabb_min=list(obj.aabb.min_xyz),
            aabb_max=list(obj.aabb.max_xyz),
        )

    def query_distance(self, a: str, b: str) -> DistanceResult:
        obj_a = self.scene.get_object(a)
        obj_b = self.scene.get_object(b)
        return DistanceResult(
            a=a,
            b=b,
            distance_m=round(euclidean_distance(obj_a.centroid, obj_b.centroid), 4),
            surface_distance_m=round(obj_a.aabb.surface_distance(obj_b.aabb), 4),
        )

    def query_relation(self, a: str, b: str) -> RelationResult:
        obj_a = self.scene.get_object(a)
        obj_b = self.scene.get_object(b)
        relations = [relation.predicate for relation in relations_between(obj_a, obj_b)]
        return RelationResult(a=a, b=b, relations=relations)

    def query_region_occupancy(self, region: str) -> RegionOccupancyResult:
        scene_region = self.scene.get_region(region)
        total = self.world_model.count_region_voxels(scene_region.aabb)
        occupied = self.world_model.count_occupied_in_region(scene_region.aabb)
        ratio = self.world_model.occupancy_ratio(scene_region.aabb)
        return RegionOccupancyResult(
            region=region,
            status=self.world_model.occupancy_status(scene_region.aabb),
            occupancy_ratio=None if ratio is None else round(ratio, 4),
            occupied_voxels=occupied,
            total_voxels=total,
        )

    def query_objects_in_region(self, region: str) -> ObjectsInRegionResult:
        scene_region = self.scene.get_region(region)
        objects = [
            obj.object_id
            for obj in self.scene.objects.values()
            if obj.aabb.intersects(scene_region.aabb) and not obj.attributes.get("support_surface", False)
        ]
        return ObjectsInRegionResult(region=region, objects=sorted(objects))

    def query_support(self, object_id: str) -> SupportResult:
        supported_by, confidence = infer_support(self.scene, object_id)
        return SupportResult(
            object_id=object_id,
            supported_by=supported_by,
            confidence=round(confidence, 4),
        )
