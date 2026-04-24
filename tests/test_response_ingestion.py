import json

from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks
from src.graph.relations import derive_relation_table
from src.llm import build_request_packages
from src.llm.response_ingestion import ingest_response_rows, response_template_rows
from src.query_api.client import WorldModelQueryAPI
from src.wm.occupancy import OccupancyWorldModel


def _request_rows():
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    tasks = build_phase1_reasoning_tasks(api)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    requests = build_request_packages(tasks[:1], scene, relation_table, image_paths=["view.rgb.png"])
    return [request.to_dict() for request in requests]


def test_ingest_response_rows_accepts_structured_rows() -> None:
    request_rows = _request_rows()[:1]
    response_rows = [
        {
            "request_id": request_rows[0]["request_id"],
            "task_id": request_rows[0]["task_id"],
            "answer": "yes",
            "confidence": 0.9,
        }
    ]
    result = ingest_response_rows(request_rows, response_rows)
    assert result.status == "pass"
    assert len(result.predictions) == 1
    assert result.predictions[0].answer == "yes"


def test_ingest_response_rows_accepts_raw_text_rows() -> None:
    request_rows = _request_rows()[:1]
    raw_text = json.dumps({"task_id": request_rows[0]["task_id"], "answer": "yes"})
    result = ingest_response_rows(
        request_rows,
        [{"request_id": request_rows[0]["request_id"], "raw_text": raw_text}],
    )
    assert result.status == "pass"
    assert result.responses[0].parsed_answer == "yes"


def test_ingest_response_rows_reports_task_mismatch_and_missing() -> None:
    request_rows = _request_rows()[:2]
    result = ingest_response_rows(
        request_rows,
        [
            {
                "request_id": request_rows[0]["request_id"],
                "task_id": "wrong_task",
                "answer": "yes",
            }
        ],
    )
    assert result.status == "fail"
    assert result.missing_request_ids == [request_rows[1]["request_id"]]
    assert {error.error_type for error in result.errors} == {"missing_response", "parse_error"}


def test_response_template_rows_preserve_request_identity() -> None:
    request_rows = _request_rows()[:2]
    template_rows = response_template_rows(request_rows)
    assert [row["request_id"] for row in template_rows] == [row["request_id"] for row in request_rows]
    assert all("answer" in row for row in template_rows)
