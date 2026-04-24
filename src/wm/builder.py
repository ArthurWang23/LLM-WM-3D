"""Unified world-model builder entry points.

The builder keeps downstream query and evaluation code independent from how the
occupancy memory was produced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.graph.relations import Relation, derive_relation_table
from src.wm.fusion import fuse_rgbd_observations
from src.wm.occupancy import OccupancyWorldModel
from src.wm.scene import Scene


@dataclass(frozen=True)
class WorldModelBuildConfig:
    representation: str = "occupancy"
    voxel_size_m: float = 0.05
    padding_m: float = 0.05
    coordinate_frame: str = "right_handed_z_up"

    def to_dict(self) -> dict[str, Any]:
        return {
            "representation": self.representation,
            "voxel_size_m": self.voxel_size_m,
            "padding_m": self.padding_m,
            "coordinate_frame": self.coordinate_frame,
        }


@dataclass
class WorldModelBuildArtifact:
    source: str
    scene: Scene
    world_model: OccupancyWorldModel
    relation_table: list[Relation]
    config: WorldModelBuildConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    def query_api(self) -> Any:
        from src.query_api.client import WorldModelQueryAPI

        return WorldModelQueryAPI(scene=self.scene, world_model=self.world_model)

    def object_table(self) -> list[dict[str, Any]]:
        return self.scene.object_table()

    def region_table(self) -> list[dict[str, Any]]:
        return self.scene.region_table()

    def relation_table_dicts(self) -> list[dict[str, Any]]:
        return [relation.to_dict() for relation in self.relation_table]

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "scene_id": self.scene.scene_id,
            "config": self.config.to_dict(),
            "object_count": len(self.scene.objects),
            "region_count": len(self.scene.regions),
            "relation_count": len(self.relation_table),
            "occupancy_summary": self.world_model.summary().to_dict(),
            "metadata": self.metadata,
        }

    def tables(self) -> dict[str, Any]:
        return {
            "object_table": self.object_table(),
            "region_table": self.region_table(),
            "relation_table": self.relation_table_dicts(),
        }


@dataclass
class WorldModelBuilder:
    config: WorldModelBuildConfig = field(default_factory=WorldModelBuildConfig)

    def from_objects(self, scene: Scene) -> WorldModelBuildArtifact:
        world_model = OccupancyWorldModel.from_objects(
            scene.objects.values(),
            voxel_size_m=self.config.voxel_size_m,
            padding_m=self.config.padding_m,
        )
        return WorldModelBuildArtifact(
            source="objects",
            scene=scene,
            world_model=world_model,
            relation_table=derive_relation_table(scene),
            config=self.config,
            metadata={
                "generation_path": "scene_objects_to_occupancy",
                "dense_wm_source": "object_aabb_voxelization",
                "scope": "scaffold_oracle_path",
            },
        )

    def from_rendered_rgbd(self, scene: Scene, observations: list[Any]) -> WorldModelBuildArtifact:
        fusion = fuse_rgbd_observations(
            observations,
            voxel_size_m=self.config.voxel_size_m,
            padding_m=self.config.padding_m,
        )
        observation_summaries = [
            observation.summary() for observation in observations if hasattr(observation, "summary")
        ]
        return WorldModelBuildArtifact(
            source="rendered_rgbd",
            scene=scene,
            world_model=fusion.world_model,
            relation_table=derive_relation_table(scene),
            config=self.config,
            metadata={
                "generation_path": "multi_view_rgbd_to_occupancy",
                "dense_wm_source": "depth_backprojection_and_voxel_fusion",
                "fusion_summary": fusion.summary.to_dict(),
                "observation_summaries": observation_summaries,
                "scope": "scaffold_rendered_observation_path",
                "limitation": "object abstractions still come from fixture metadata",
            },
        )

    def from_public_dataset_manifest(self, manifest_path: str | Path) -> WorldModelBuildArtifact:
        raise NotImplementedError(
            "Public dataset manifests can be validated in Phase 1.5 but are not "
            "converted into world models yet. "
            "The expected future path is RGB-D/depth + camera poses + semantic or "
            "instance labels -> explicit occupancy/TSDF WM -> object/relation abstraction. "
            f"Received manifest path: {manifest_path}"
        )
