"""Explicit 3D world-model builders and stores."""

from src.wm.builder import WorldModelBuildArtifact, WorldModelBuildConfig, WorldModelBuilder
from src.wm.fusion import FusionSummary, RGBDFusionResult, fuse_rgbd_observations
from src.wm.occupancy import OccupancySummary, OccupancyWorldModel
from src.wm.scene import Scene, SceneObject, SceneRegion
from src.wm.standard_backends import (
    Open3DVoxelBackend,
    OptionalBackendUnavailableError,
    PackageStatus,
    StandardBackendReport,
    TrimeshGeometryBackend,
    check_standard_package_availability,
    standard_backend_report,
)

__all__ = [
    "FusionSummary",
    "OccupancySummary",
    "OccupancyWorldModel",
    "Open3DVoxelBackend",
    "OptionalBackendUnavailableError",
    "PackageStatus",
    "RGBDFusionResult",
    "Scene",
    "SceneObject",
    "SceneRegion",
    "StandardBackendReport",
    "TrimeshGeometryBackend",
    "WorldModelBuildArtifact",
    "WorldModelBuildConfig",
    "WorldModelBuilder",
    "check_standard_package_availability",
    "fuse_rgbd_observations",
    "standard_backend_report",
]
