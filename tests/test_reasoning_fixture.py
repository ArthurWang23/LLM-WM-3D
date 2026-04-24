from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.eval.metrics import evaluate_predictions
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks, oracle_predictions
from src.query_api.client import WorldModelQueryAPI
from src.wm.occupancy import OccupancyWorldModel


def _build_api() -> WorldModelQueryAPI:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    return WorldModelQueryAPI(scene=scene, world_model=world_model)


def test_phase1_reasoning_tasks_have_oracle_accuracy() -> None:
    tasks = build_phase1_reasoning_tasks(_build_api())
    predictions = oracle_predictions(tasks)
    metrics = evaluate_predictions(tasks, predictions)
    assert len(tasks) == 8
    assert metrics["accuracy"] == 1.0


def test_phase1_reasoning_tasks_include_dense_wm_tasks() -> None:
    tasks = build_phase1_reasoning_tasks(_build_api())
    dense_tasks = [task for task in tasks if "QueryRegionOccupancy" in task.required_queries]
    assert len(dense_tasks) == 2
