from src.datasets.synthetic_rgbd import render_default_observations
from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.wm.fusion import fuse_rgbd_observations


def test_rgbd_renderer_observes_core_objects() -> None:
    scene = build_tabletop_scene()
    observations = render_default_observations(scene)
    fusion = fuse_rgbd_observations(observations, voxel_size_m=0.05)
    assert len(observations) == 3
    assert {"table_1", "mug_1", "plate_1", "bowl_1", "box_1"}.issubset(
        fusion.summary.fused_object_ids
    )


def test_rgbd_fusion_produces_nonempty_occupancy() -> None:
    scene = build_tabletop_scene()
    observations = render_default_observations(scene)
    fusion = fuse_rgbd_observations(observations, voxel_size_m=0.05)
    assert fusion.world_model.summary().total_occupied_voxels > 0
