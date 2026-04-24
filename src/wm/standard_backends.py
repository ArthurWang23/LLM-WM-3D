"""Optional adapters for standard 3D geometry packages.

These adapters keep the research interface stable while allowing formal
experiments to replace the scaffold voxel implementation with mature geometry
libraries when those dependencies are installed.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.geometry.primitives import AABB
from src.wm.occupancy import OccupancyWorldModel
from src.wm.scene import Scene


@dataclass(frozen=True)
class PackageStatus:
    package: str
    available: bool
    role: str
    import_name: str
    install_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "available": self.available,
            "role": self.role,
            "import_name": self.import_name,
            "install_hint": self.install_hint,
        }


@dataclass(frozen=True)
class StandardBackendReport:
    statuses: list[PackageStatus]
    recommended_phase2_backend: str
    boundary: str
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "statuses": [status.to_dict() for status in self.statuses],
            "recommended_phase2_backend": self.recommended_phase2_backend,
            "boundary": self.boundary,
            "notes": self.notes,
        }


def standard_backend_report() -> StandardBackendReport:
    statuses = check_standard_package_availability()
    return StandardBackendReport(
        statuses=statuses,
        recommended_phase2_backend="open3d_voxel_or_tsdf_plus_trimesh_geometry_queries",
        boundary=(
            "Use standard geometry packages as WM construction/query backends; "
            "keep object/relation abstraction, structured Query API, and LLM "
            "orchestration as the research surface."
        ),
        notes=[
            "Current scaffold occupancy remains the default smoke-test backend.",
            "Open3D is the preferred first formal backend for RGB-D fusion or TSDF.",
            "Trimesh is the preferred first formal backend for mesh/AABB geometry checks.",
            "nvblox remains optional later because it adds CUDA/ROS-style engineering cost.",
        ],
    )


def check_standard_package_availability() -> list[PackageStatus]:
    return [
        PackageStatus(
            package="Open3D",
            import_name="open3d",
            available=_module_available("open3d"),
            role="RGB-D fusion, voxel grids, TSDF reconstruction, point clouds",
            install_hint="make setup-3d",
        ),
        PackageStatus(
            package="Trimesh",
            import_name="trimesh",
            available=_module_available("trimesh"),
            role="mesh loading, bounds, proximity, collision-style geometry queries",
            install_hint="make setup-3d",
        ),
    ]


def _module_available(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


class OptionalBackendUnavailableError(RuntimeError):
    """Raised when an optional standard geometry package is not installed."""


class Open3DVoxelBackend:
    """Open3D-backed labeled point to voxel occupancy adapter.

    This is deliberately not a new research contribution. It is a compatibility
    path for replacing the scaffold point-to-voxel conversion in formal runs.
    """

    package = "open3d"

    @classmethod
    def available(cls) -> bool:
        return _module_available(cls.package)

    @classmethod
    def build_occupancy_from_labeled_points(
        cls,
        points_by_object: dict[str, list[tuple[float, float, float]]],
        voxel_size_m: float = 0.05,
        padding_m: float = 0.05,
    ) -> OccupancyWorldModel:
        if not cls.available():
            raise OptionalBackendUnavailableError("Open3D is not installed. Run `make setup-3d`.")

        import open3d as o3d  # type: ignore[import-not-found]

        all_points = [point for points in points_by_object.values() for point in points]
        if not all_points:
            raise ValueError("Cannot build Open3D voxel occupancy from zero points.")

        min_xyz = tuple(min(point[axis] for point in all_points) - padding_m for axis in range(3))
        max_xyz = tuple(max(point[axis] for point in all_points) + padding_m for axis in range(3))
        world_model = OccupancyWorldModel(
            voxel_size_m=voxel_size_m,
            bounds=AABB(min_xyz=min_xyz, max_xyz=max_xyz),
        )

        for object_id, points in points_by_object.items():
            if not points:
                world_model.object_voxels[object_id] = set()
                continue
            point_cloud = o3d.geometry.PointCloud()
            point_cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
            voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
                point_cloud,
                voxel_size=voxel_size_m,
            )
            object_voxels = {
                world_model.index_for_point(
                    tuple(float(value) for value in voxel_grid.get_voxel_center_coordinate(voxel.grid_index))
                )
                for voxel in voxel_grid.get_voxels()
            }
            world_model.object_voxels[object_id] = object_voxels
            world_model.occupied_voxels.update(object_voxels)

        return world_model


class TrimeshGeometryBackend:
    """Trimesh-backed scene geometry summary for formal mesh pipelines."""

    package = "trimesh"

    @classmethod
    def available(cls) -> bool:
        return _module_available(cls.package)

    @classmethod
    def scene_mesh_summary(cls, scene: Scene) -> dict[str, Any]:
        if not cls.available():
            raise OptionalBackendUnavailableError("Trimesh is not installed. Run `make setup-3d`.")

        import trimesh  # type: ignore[import-not-found]

        object_rows = []
        total_volume = 0.0
        for obj in scene.objects.values():
            transform = np.eye(4)
            transform[:3, 3] = np.asarray(obj.aabb.centroid, dtype=float)
            mesh = trimesh.creation.box(extents=np.asarray(obj.aabb.dimensions, dtype=float), transform=transform)
            total_volume += float(mesh.volume)
            object_rows.append(
                {
                    "object_id": obj.object_id,
                    "category": obj.category,
                    "vertices": int(len(mesh.vertices)),
                    "faces": int(len(mesh.faces)),
                    "volume_m3": round(float(mesh.volume), 6),
                    "bounds": mesh.bounds.tolist(),
                }
            )

        return {
            "scene_id": scene.scene_id,
            "object_count": len(object_rows),
            "total_box_volume_m3": round(total_volume, 6),
            "objects": object_rows,
            "note": "AABB boxes stand in for object meshes until public-scene mesh assets are connected.",
        }
