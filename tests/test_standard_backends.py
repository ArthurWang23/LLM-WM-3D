from scripts.phase1_standard_backends_smoke import run_phase1_standard_backends_smoke
from src.wm.standard_backends import (
    Open3DVoxelBackend,
    OptionalBackendUnavailableError,
    TrimeshGeometryBackend,
    check_standard_package_availability,
    standard_backend_report,
)


def test_standard_backend_report_has_expected_packages() -> None:
    report = standard_backend_report()
    statuses = {status.package: status for status in report.statuses}
    assert set(statuses) == {"Open3D", "Trimesh"}
    assert report.recommended_phase2_backend
    assert "Query API" in report.boundary


def test_standard_package_status_schema() -> None:
    rows = [status.to_dict() for status in check_standard_package_availability()]
    assert all("package" in row for row in rows)
    assert all("available" in row for row in rows)
    assert all("install_hint" in row for row in rows)


def test_optional_backends_raise_cleanly_when_missing() -> None:
    if not Open3DVoxelBackend.available():
        try:
            Open3DVoxelBackend.build_occupancy_from_labeled_points({"obj": [(0.0, 0.0, 0.0)]})
        except OptionalBackendUnavailableError as exc:
            assert "Open3D" in str(exc)

    if not TrimeshGeometryBackend.available():
        try:
            TrimeshGeometryBackend.scene_mesh_summary(None)  # type: ignore[arg-type]
        except OptionalBackendUnavailableError as exc:
            assert "Trimesh" in str(exc)


def test_phase1_standard_backend_smoke_runs_without_optional_packages() -> None:
    summary = run_phase1_standard_backends_smoke()
    assert summary["status"] == "pass"
    assert summary["standard_backend_report"]["recommended_phase2_backend"]
    assert "scaffold_backend" in summary
    assert "open3d_voxel" in summary["optional_results"]
    assert "trimesh_geometry" in summary["optional_results"]
