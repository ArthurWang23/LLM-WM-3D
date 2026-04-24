from pathlib import Path

from src.datasets.manifest import (
    DatasetManifest,
    FrameRecord,
    IntrinsicsRecord,
    validate_manifest,
)


def test_manifest_validation_accepts_minimal_frame() -> None:
    manifest = DatasetManifest(
        manifest_id="test_manifest",
        dataset_name="unit_test",
        scene_id="scene_1",
        source_type="rendered_rgbd",
        data_root=".",
        frames=[
            FrameRecord(
                frame_id="frame_0",
                camera_id="camera_0",
                rgb_path=None,
                depth_path="depth.npy",
                instance_path="instance.npy",
                semantic_path=None,
                intrinsics=IntrinsicsRecord(width=10, height=8, fx=8.0, fy=8.0, cx=4.5, cy=3.5),
                camera_to_world=[
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            )
        ],
    )
    result = validate_manifest(manifest, check_paths=False)
    assert result.valid
    assert result.summary["frame_count"] == 1
    assert result.summary["has_instance_labels"] is True


def test_manifest_validation_rejects_bad_matrix() -> None:
    manifest = DatasetManifest(
        manifest_id="bad_manifest",
        dataset_name="unit_test",
        scene_id="scene_1",
        source_type="rendered_rgbd",
        data_root=".",
        frames=[
            FrameRecord(
                frame_id="frame_0",
                camera_id="camera_0",
                rgb_path="rgb.npy",
                depth_path="depth.npy",
                instance_path=None,
                semantic_path=None,
                intrinsics=IntrinsicsRecord(width=10, height=8, fx=8.0, fy=8.0, cx=4.5, cy=3.5),
                camera_to_world=[[1.0, 0.0], [0.0, 1.0]],
            )
        ],
    )
    result = validate_manifest(manifest, check_paths=False)
    assert not result.valid
    assert any("4x4" in error for error in result.errors)


def test_manifest_path_validation_reports_missing_paths(tmp_path: Path) -> None:
    manifest = DatasetManifest(
        manifest_id="missing_paths",
        dataset_name="unit_test",
        scene_id="scene_1",
        source_type="rendered_rgbd",
        data_root=".",
        frames=[
            FrameRecord(
                frame_id="frame_0",
                camera_id="camera_0",
                rgb_path="rgb.npy",
                depth_path="depth.npy",
                instance_path=None,
                semantic_path=None,
                intrinsics=IntrinsicsRecord(width=10, height=8, fx=8.0, fy=8.0, cx=4.5, cy=3.5),
                camera_to_world=[
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            )
        ],
    )
    result = validate_manifest(manifest, base_dir=tmp_path, check_paths=True)
    assert not result.valid
    assert "rgb.npy" in result.missing_paths
    assert "depth.npy" in result.missing_paths
