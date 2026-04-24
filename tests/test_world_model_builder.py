from src.datasets.synthetic_rgbd import render_default_observations
from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.wm.builder import WorldModelBuilder


def test_builder_from_objects_returns_queryable_artifact() -> None:
    scene = build_tabletop_scene()
    artifact = WorldModelBuilder().from_objects(scene)
    api = artifact.query_api()
    assert artifact.source == "objects"
    assert api.query_support("mug_1").supported_by == "table_1"


def test_builder_from_rendered_rgbd_returns_queryable_artifact() -> None:
    scene = build_tabletop_scene()
    observations = render_default_observations(scene)
    artifact = WorldModelBuilder().from_rendered_rgbd(scene, observations)
    api = artifact.query_api()
    assert artifact.source == "rendered_rgbd"
    assert artifact.metadata["generation_path"] == "multi_view_rgbd_to_occupancy"
    assert api.query_region_occupancy("center_occupied_region").occupancy_ratio > 0.0


def test_public_dataset_builder_is_reserved() -> None:
    builder = WorldModelBuilder()
    try:
        builder.from_public_dataset_manifest("data/raw/example_manifest.json")
    except NotImplementedError as exc:
        assert "can be validated in Phase 1.5" in str(exc)
        assert "not converted into world models yet" in str(exc)
    else:
        raise AssertionError("from_public_dataset_manifest should be reserved in Phase 1.5")
