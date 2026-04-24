import json

import pytest

from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks
from src.graph.relations import derive_relation_table
from src.llm import (
    build_request_packages,
    estimate_request_tokens,
    parse_model_response,
    query_tool_schemas,
    response_to_prediction,
)
from src.query_api.client import WorldModelQueryAPI
from src.wm.occupancy import OccupancyWorldModel


def _fixture():
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    tasks = build_phase1_reasoning_tasks(api)
    return tasks, scene, relation_table


def test_query_tool_schemas_gate_dense_occupancy() -> None:
    graph_only = {tool.name for tool in query_tool_schemas(include_dense_wm=False)}
    explicit_wm = {tool.name for tool in query_tool_schemas(include_dense_wm=True)}
    assert "QueryRegionOccupancy" not in graph_only
    assert "QueryRegionOccupancy" in explicit_wm


def test_build_request_packages_covers_all_methods_and_tasks() -> None:
    tasks, scene, relation_table = _fixture()
    requests = build_request_packages(tasks, scene, relation_table, image_paths=["view_a.rgb.npy"])
    methods = {request.method for request in requests}
    assert len(requests) == len(tasks) * 4
    assert methods == {
        "baseline_a_image_only_stub",
        "baseline_b_serialized_graph_json",
        "baseline_c_graph_only_query",
        "ours_explicit_3d_wm_query",
    }
    assert all(request.response_schema for request in requests)
    assert any(request.images for request in requests if request.method == "baseline_a_image_only_stub")


def test_parse_model_response_accepts_json_and_fenced_json() -> None:
    tasks, scene, relation_table = _fixture()
    request = build_request_packages(tasks[:1], scene, relation_table)[0]
    raw = json.dumps({"task_id": request.task_id, "answer": "yes", "confidence": 0.8})
    response = parse_model_response(request, raw)
    prediction = response_to_prediction(response)
    assert prediction.task_id == request.task_id
    assert prediction.answer == "yes"
    assert estimate_request_tokens(request) > 0

    fenced = "```json\n" + raw + "\n```"
    fenced_response = parse_model_response(request, fenced)
    assert fenced_response.parsed_answer == "yes"


def test_parse_model_response_rejects_task_id_mismatch() -> None:
    tasks, scene, relation_table = _fixture()
    request = build_request_packages(tasks[:1], scene, relation_table)[0]
    raw = json.dumps({"task_id": "wrong_task", "answer": "yes"})
    with pytest.raises(ValueError):
        parse_model_response(request, raw)
