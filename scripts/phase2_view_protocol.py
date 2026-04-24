"""Phase 2.2 rendered view protocol for image-only baselines."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.synthetic_rgbd import render_default_observations  # noqa: E402
from src.datasets.synthetic_static_scene import build_tabletop_scene  # noqa: E402
from src.eval.reasoning_tasks import build_phase1_reasoning_tasks  # noqa: E402
from src.eval.result_export import write_csv, write_json, write_jsonl, write_markdown_table  # noqa: E402
from src.eval.view_protocol import (  # noqa: E402
    build_view_protocol,
    image_assets_for_view_set,
    view_task_rows,
)
from src.graph.relations import derive_relation_table  # noqa: E402
from src.llm import build_request_packages  # noqa: E402
from src.query_api.client import WorldModelQueryAPI  # noqa: E402
from src.wm.occupancy import OccupancyWorldModel  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "outputs" / "phase2_view_protocol"


def run_phase2_view_protocol() -> dict[str, Any]:
    scene = build_tabletop_scene()
    observations = render_default_observations(scene)
    world_model = OccupancyWorldModel.from_objects(scene.objects.values(), voxel_size_m=0.05)
    query_api = WorldModelQueryAPI(scene=scene, world_model=world_model)
    tasks = build_phase1_reasoning_tasks(query_api)
    relation_table = [relation.to_dict() for relation in derive_relation_table(scene)]

    protocol = build_view_protocol(
        scene_id=scene.scene_id,
        observations=observations,
        output_dir=OUTPUT_DIR,
        repo_root=REPO_ROOT,
    )
    request_rows = _image_only_request_rows(
        protocol=protocol,
        tasks=tasks,
        scene=scene,
        relation_table=relation_table,
    )
    matrix_rows = view_task_rows(protocol, [task.task_id for task in tasks])
    asset_rows = [asset.to_dict() for asset in protocol.assets]
    view_set_rows = [view_set.to_dict() for view_set in protocol.view_sets]

    summary = {
        "status": "pass",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "2.2",
        "scene_id": scene.scene_id,
        "task_count": len(tasks),
        "asset_count": len(asset_rows),
        "view_set_count": len(view_set_rows),
        "image_only_request_count": len(request_rows),
        "robustness_splits": sorted(
            {row["robustness_split"] for row in matrix_rows}
        ),
        "outputs": {
            "view_protocol": "outputs/phase2_view_protocol/view_protocol.json",
            "view_assets": "outputs/phase2_view_protocol/view_assets.csv",
            "view_sets": "outputs/phase2_view_protocol/view_sets.csv",
            "view_task_matrix": "outputs/phase2_view_protocol/view_task_matrix.csv",
            "image_only_requests": "outputs/phase2_view_protocol/image_only_requests.jsonl",
            "summary": "outputs/phase2_view_protocol/summary.json",
        },
        "notes": [
            "This step exports image assets and request packages only; it does not call an LMM.",
            "Common/uncommon splits apply to Baseline A image-only inputs.",
            "Structured WM/query baselines keep the same task and metric contracts.",
        ],
    }

    write_json(OUTPUT_DIR / "view_protocol.json", protocol.to_dict())
    write_json(OUTPUT_DIR / "summary.json", summary)
    write_jsonl(OUTPUT_DIR / "image_only_requests.jsonl", request_rows)
    write_csv(
        OUTPUT_DIR / "view_assets.csv",
        asset_rows,
        ["image_id", "camera_id", "view_split", "rgb_png", "depth_png", "instance_png", "visible_instance_counts", "camera"],
    )
    write_csv(
        OUTPUT_DIR / "view_sets.csv",
        view_set_rows,
        ["view_set_id", "label", "robustness_split", "camera_ids", "intended_use"],
    )
    matrix_columns = ["task_id", "view_set_id", "robustness_split", "camera_ids", "image_count"]
    write_csv(OUTPUT_DIR / "view_task_matrix.csv", matrix_rows, matrix_columns)
    write_markdown_table(
        OUTPUT_DIR / "view_task_matrix.md",
        matrix_rows,
        matrix_columns,
        "Phase 2.2 View Task Matrix",
    )
    _write_markdown_summary(OUTPUT_DIR / "summary.md", summary, protocol.to_dict())
    return summary


def _image_only_request_rows(
    protocol: Any,
    tasks: list[Any],
    scene: Any,
    relation_table: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for view_set in protocol.view_sets:
        if view_set.robustness_split == "diagnostic":
            continue
        requests = build_request_packages(
            tasks=tasks,
            scene=scene,
            relation_table=relation_table,
            image_assets=image_assets_for_view_set(protocol, view_set.view_set_id),
            view_set_id=view_set.view_set_id,
        )
        for request in requests:
            if request.method != "baseline_a_image_only_stub":
                continue
            row = request.to_dict()
            row["view_set_id"] = view_set.view_set_id
            row["robustness_split"] = view_set.robustness_split
            rows.append(row)
    return rows


def _write_markdown_summary(path: Path, summary: dict[str, Any], protocol: dict[str, Any]) -> None:
    lines = [
        "# Phase 2.2 View Protocol",
        "",
        f"Status: `{summary['status']}`",
        f"Scene: `{summary['scene_id']}`",
        f"Assets: `{summary['asset_count']}`",
        f"Image-only requests: `{summary['image_only_request_count']}`",
        "",
        "## View Sets",
        "",
        "| View Set | Split | Cameras |",
        "| --- | --- | --- |",
    ]
    for view_set in protocol["view_sets"]:
        lines.append(
            f"| `{view_set['view_set_id']}` | `{view_set['robustness_split']}` | `{', '.join(view_set['camera_ids'])}` |"
        )
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in summary["notes"])
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    summary = run_phase2_view_protocol()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
