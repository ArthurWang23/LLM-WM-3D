from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.eval.baseline_runners import (
    ExplicitWMQueryRunner,
    GraphOnlyQueryBaselineRunner,
    SerializedGraphBaselineRunner,
)
from src.eval.metrics import evaluate_predictions
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks
from src.graph.relations import derive_relation_table
from src.query_api.client import WorldModelQueryAPI
from src.wm.occupancy import OccupancyWorldModel


def _fixture() -> tuple[list, WorldModelQueryAPI, list[dict]]:
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    return build_phase1_reasoning_tasks(api), api, relation_table


def test_ours_runner_answers_all_tasks() -> None:
    tasks, api, _ = _fixture()
    result = ExplicitWMQueryRunner(api).run(tasks)
    metrics = evaluate_predictions(tasks, result.predictions)
    assert metrics["accuracy"] == 1.0
    assert metrics["total"] == 8


def test_graph_only_runner_blocks_dense_occupancy_tasks() -> None:
    tasks, api, _ = _fixture()
    result = GraphOnlyQueryBaselineRunner(api).run(tasks)
    unsupported = [
        prediction
        for prediction in result.predictions
        if prediction.metadata.get("status") == "unsupported"
    ]
    assert len(unsupported) == 2


def test_serialized_graph_runner_has_expected_limitations() -> None:
    tasks, api, relation_table = _fixture()
    result = SerializedGraphBaselineRunner(api.scene, relation_table).run(tasks)
    metrics = evaluate_predictions(tasks, result.predictions)
    assert metrics["total"] == 8
    assert metrics["correct"] == 6
