from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.query_api.client import WorldModelQueryAPI
from src.wm.occupancy import OccupancyWorldModel


def _build_api() -> WorldModelQueryAPI:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    return WorldModelQueryAPI(scene=scene, world_model=world_model)


def test_query_relation_left_of() -> None:
    api = _build_api()
    result = api.query_relation("mug_1", "plate_1")
    assert "left_of" in result.relations


def test_query_support() -> None:
    api = _build_api()
    result = api.query_support("mug_1")
    assert result.supported_by == "table_1"


def test_region_occupancy() -> None:
    api = _build_api()
    free = api.query_region_occupancy("left_free_region")
    occupied = api.query_region_occupancy("center_occupied_region")
    assert free.status == "free"
    assert occupied.status in {"partially_occupied", "occupied"}
