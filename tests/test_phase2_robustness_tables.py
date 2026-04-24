import csv
from pathlib import Path

from scripts.phase2_robustness_tables import run_phase2_robustness_tables
from scripts.phase2_view_protocol import run_phase2_view_protocol


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase2_robustness_tables_build_common_uncommon_rows() -> None:
    run_phase2_view_protocol()
    summary = run_phase2_robustness_tables()

    assert summary["status"] == "pass"
    assert summary["condition_count"] == 8
    assert summary["prediction_count"] == 64
    assert summary["robustness_splits"] == ["common", "uncommon"]

    table_path = REPO_ROOT / "outputs" / "phase2_robustness_tables" / "main_table.csv"
    rows = list(csv.DictReader(table_path.open(encoding="utf-8")))
    assert len(rows) == 8

    ours_rows = [row for row in rows if row["method"] == "ours_explicit_3d_wm_query"]
    assert {row["robustness_split"] for row in ours_rows} == {"common", "uncommon"}
    assert all(float(row["accuracy"]) == 1.0 for row in ours_rows)

    image_rows = [row for row in rows if row["method"] == "baseline_a_image_only_stub"]
    assert {row["view_set_id"] for row in image_rows} == {
        "common_multiview",
        "uncommon_oblique_single",
    }
    assert all(int(row["unsupported_or_pending"]) == 8 for row in image_rows)


def test_phase2_robustness_delta_table_has_all_methods() -> None:
    run_phase2_view_protocol()
    run_phase2_robustness_tables()

    delta_path = REPO_ROOT / "outputs" / "phase2_robustness_tables" / "robustness_delta_table.csv"
    rows = list(csv.DictReader(delta_path.open(encoding="utf-8")))
    methods = {row["method"] for row in rows}
    assert methods == {
        "baseline_a_image_only_stub",
        "baseline_b_serialized_graph_json",
        "baseline_c_graph_only_query",
        "ours_explicit_3d_wm_query",
    }
    assert all(float(row["uncommon_minus_common"]) == 0.0 for row in rows)
