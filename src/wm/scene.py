"""Scene data structures used by the static world-model pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.geometry.primitives import AABB


@dataclass(frozen=True)
class SceneObject:
    object_id: str
    category: str
    aabb: AABB
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def centroid(self) -> tuple[float, float, float]:
        return self.aabb.centroid

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "category": self.category,
            "aabb": self.aabb.to_dict(),
            "attributes": self.attributes,
        }


@dataclass(frozen=True)
class SceneRegion:
    region_id: str
    label: str
    aabb: AABB

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "label": self.label,
            "aabb": self.aabb.to_dict(),
        }


@dataclass(frozen=True)
class Scene:
    scene_id: str
    objects: dict[str, SceneObject]
    regions: dict[str, SceneRegion]
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_object(self, object_id: str) -> SceneObject:
        try:
            return self.objects[object_id]
        except KeyError as exc:
            raise KeyError(f"Unknown object_id: {object_id}") from exc

    def get_region(self, region_id: str) -> SceneRegion:
        try:
            return self.regions[region_id]
        except KeyError as exc:
            raise KeyError(f"Unknown region_id: {region_id}") from exc

    def object_table(self) -> list[dict[str, Any]]:
        return [obj.to_dict() for obj in self.objects.values()]

    def region_table(self) -> list[dict[str, Any]]:
        return [region.to_dict() for region in self.regions.values()]
