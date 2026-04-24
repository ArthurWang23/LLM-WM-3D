import csv
from pathlib import Path

from scripts.phase2_response_ingestion import run_phase2_response_ingestion
from scripts.phase2_view_protocol import run_phase2_view_protocol
from src.llm.response_ingestion import load_jsonl


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase2_response_ingestion_builds_full_manifest_and_tables() -> None:
    run_phase2_view_protocol()
    summary = run_phase2_response_ingestion()

    assert summary["status"] == "pass"
    assert summary["request_count"] == 64
    assert summary["mock_response_count"] == 64
    assert summary["parsed_prediction_count"] == 64
    assert summary["error_count"] == 0

    output_dir = REPO_ROOT / "outputs" / "phase2_response_ingestion"
    assert len(load_jsonl(output_dir / "request_manifest.jsonl")) == 64
    assert len(load_jsonl(output_dir / "mock_responses.jsonl")) == 64
    assert load_jsonl(output_dir / "ingestion_errors.jsonl") == []

    rows = list(csv.DictReader((output_dir / "main_table.csv").open(encoding="utf-8")))
    assert len(rows) == 8
    assert {row["robustness_split"] for row in rows} == {"common", "uncommon"}

    ours_rows = [row for row in rows if row["method"] == "ours_explicit_3d_wm_query"]
    assert all(float(row["accuracy"]) == 1.0 for row in ours_rows)

    image_rows = [row for row in rows if row["method"] == "baseline_a_image_only_stub"]
    assert {row["view_set_id"] for row in image_rows} == {
        "common_multiview",
        "uncommon_oblique_single",
    }
    assert all(int(row["unsupported_or_pending"]) == 8 for row in image_rows)
