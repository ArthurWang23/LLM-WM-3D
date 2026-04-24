from pathlib import Path

from src.datasets.adapter import DatasetAdapterConfig
from src.datasets.manifest_loader import ManifestRGBDLoader
from src.datasets.synthetic_adapter import SyntheticRenderedRGBDAdapter
from src.wm.builder import WorldModelBuilder


def _build_manifest_in_tmp(tmp_path: Path) -> Path:
    result = SyntheticRenderedRGBDAdapter().run(
        config=DatasetAdapterConfig(output_dir="synthetic_manifest_loader_test"),
        base_dir=tmp_path,
    )
    return tmp_path / result.manifest_path


def test_manifest_loader_reconstructs_observations(tmp_path: Path) -> None:
    manifest_path = _build_manifest_in_tmp(tmp_path)
    load_result = ManifestRGBDLoader(manifest_path=manifest_path, base_dir=tmp_path).load()
    assert load_result.validation.valid
    assert len(load_result.observations) == 3
    assert len(load_result.scene.objects) == 5


def test_manifest_loaded_observations_build_world_model(tmp_path: Path) -> None:
    manifest_path = _build_manifest_in_tmp(tmp_path)
    load_result = ManifestRGBDLoader(manifest_path=manifest_path, base_dir=tmp_path).load()
    artifact = WorldModelBuilder().from_rendered_rgbd(load_result.scene, load_result.observations)
    api = artifact.query_api()
    assert artifact.source == "rendered_rgbd"
    assert artifact.metadata["fusion_summary"]["fused_point_count"] > 0
    assert api.query_region_occupancy("left_free_region").status == "free"
    assert api.query_support("mug_1").supported_by == "table_1"
