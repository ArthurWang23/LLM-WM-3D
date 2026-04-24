from pathlib import Path

from scripts.build_phase1_report import build_phase1_report


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase1_report_builds_from_outputs() -> None:
    report = build_phase1_report()
    assert report["status"] == "pass"
    assert len(report["checks"]) == 9
    assert report["acceptance"]["rgbd_observations_generate_occupancy"] is True
    assert report["acceptance"]["standard_backend_contract_available"] is True
    assert (REPO_ROOT / "outputs" / "phase1_report.md").exists()
    assert (REPO_ROOT / "outputs" / "phase1_report.json").exists()
