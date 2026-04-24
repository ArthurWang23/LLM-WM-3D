"""Synthetic tabletop fixture for the first static-WM smoke test."""

from __future__ import annotations

from src.geometry.primitives import AABB
from src.wm.scene import Scene, SceneObject, SceneRegion


def build_tabletop_scene() -> Scene:
    """Return a small deterministic scene with known spatial relations.

    World frame convention:
    - x increases to the right.
    - y increases toward the front.
    - z increases upward.
    """

    objects = {
        "table_1": SceneObject(
            object_id="table_1",
            category="table",
            aabb=AABB(min_xyz=(-1.00, -0.60, 0.68), max_xyz=(1.00, 0.60, 0.76)),
            attributes={"support_surface": True},
        ),
        "mug_1": SceneObject(
            object_id="mug_1",
            category="mug",
            aabb=AABB(min_xyz=(-0.45, -0.18, 0.76), max_xyz=(-0.25, 0.02, 0.96)),
            attributes={"movable": True},
        ),
        "plate_1": SceneObject(
            object_id="plate_1",
            category="plate",
            aabb=AABB(min_xyz=(0.20, -0.22, 0.76), max_xyz=(0.55, 0.13, 0.80)),
            attributes={"movable": True},
        ),
        "bowl_1": SceneObject(
            object_id="bowl_1",
            category="bowl",
            aabb=AABB(min_xyz=(0.02, 0.18, 0.76), max_xyz=(0.30, 0.46, 0.92)),
            attributes={"movable": True},
        ),
        "box_1": SceneObject(
            object_id="box_1",
            category="open_box",
            aabb=AABB(min_xyz=(0.58, 0.18, 0.76), max_xyz=(0.90, 0.50, 1.04)),
            attributes={"container": True, "open": True},
        ),
    }

    regions = {
        "left_free_region": SceneRegion(
            region_id="left_free_region",
            label="free tabletop region on the left-front side",
            aabb=AABB(min_xyz=(-0.90, 0.22, 0.82), max_xyz=(-0.52, 0.50, 1.02)),
        ),
        "center_occupied_region": SceneRegion(
            region_id="center_occupied_region",
            label="tabletop region overlapping the bowl",
            aabb=AABB(min_xyz=(-0.03, 0.15, 0.77), max_xyz=(0.35, 0.50, 1.02)),
        ),
        "box_interior_region": SceneRegion(
            region_id="box_interior_region",
            label="interior volume of the open box",
            aabb=AABB(min_xyz=(0.64, 0.24, 0.80), max_xyz=(0.84, 0.44, 1.00)),
        ),
    }

    return Scene(
        scene_id="synthetic_tabletop_v0",
        objects=objects,
        regions=regions,
        metadata={
            "source": "deterministic synthetic fixture",
            "coordinate_frame": "right_handed_z_up",
            "purpose": "Phase 1 static world-model smoke test",
        },
    )
