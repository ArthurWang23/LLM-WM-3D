from pathlib import Path

from src.datasets.synthetic_rgbd import render_default_observations
from src.datasets.synthetic_static_scene import build_tabletop_scene
from src.eval.view_protocol import build_view_protocol, image_assets_for_view_set, view_task_rows
from src.graph.relations import derive_relation_table
from src.llm import build_request_packages
from src.query_api.client import WorldModelQueryAPI
from src.wm.occupancy import OccupancyWorldModel
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks


def _tasks_scene_relation_table():
    scene = build_tabletop_scene()
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    tasks = build_phase1_reasoning_tasks(api)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]
    return tasks, scene, relation_table


def test_view_protocol_exports_png_assets(tmp_path: Path) -> None:
    scene = build_tabletop_scene()
    protocol = build_view_protocol(
        scene_id=scene.scene_id,
        observations=render_default_observations(scene),
        output_dir=tmp_path,
        repo_root=tmp_path,
    )
    assert len(protocol.assets) == 3
    assert {asset.view_split for asset in protocol.assets} == {"common", "uncommon"}
    for asset in protocol.assets:
        assert (tmp_path / asset.rgb_png).exists()
        assert (tmp_path / asset.depth_png).exists()
        assert (tmp_path / asset.instance_png).exists()


def test_view_protocol_builds_common_and_uncommon_image_requests(tmp_path: Path) -> None:
    tasks, scene, relation_table = _tasks_scene_relation_table()
    protocol = build_view_protocol(
        scene_id=scene.scene_id,
        observations=render_default_observations(scene),
        output_dir=tmp_path,
        repo_root=tmp_path,
    )
    common_assets = image_assets_for_view_set(protocol, "common_multiview")
    uncommon_assets = image_assets_for_view_set(protocol, "uncommon_oblique_single")
    assert len(common_assets) == 2
    assert len(uncommon_assets) == 1

    requests = build_request_packages(
        tasks[:1],
        scene,
        relation_table,
        image_assets=uncommon_assets,
        view_set_id="uncommon_oblique_single",
    )
    image_request = next(request for request in requests if request.method == "baseline_a_image_only_stub")
    assert image_request.request_id.startswith("baseline_a_image_only_stub::uncommon_oblique_single::")
    assert image_request.metadata["status"] == "ready_with_view_protocol"
    assert image_request.images[0].media_type == "image/png"
    assert image_request.images[0].metadata["robustness_split"] == "uncommon"


def test_view_task_rows_cover_two_robustness_splits(tmp_path: Path) -> None:
    tasks, scene, _ = _tasks_scene_relation_table()
    protocol = build_view_protocol(
        scene_id=scene.scene_id,
        observations=render_default_observations(scene),
        output_dir=tmp_path,
        repo_root=tmp_path,
    )
    rows = view_task_rows(protocol, [task.task_id for task in tasks])
    assert len(rows) == len(tasks) * 2
    assert {row["robustness_split"] for row in rows} == {"common", "uncommon"}
