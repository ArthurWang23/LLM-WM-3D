from pathlib import Path

from src.datasets.adapter import DatasetAdapterConfig, ExternalRGBDAdapterTemplate
from src.datasets.manifest_loader import ManifestRGBDLoader
from src.datasets.synthetic_adapter import SyntheticRenderedRGBDAdapter
from src.wm.builder import WorldModelBuilder


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_adapter_emits_valid_manifest() -> None:
    config = DatasetAdapterConfig(
        output_dir="outputs/test_adapter/synthetic_rendered_rgbd",
        split="unit_test",
        metadata={"test": True},
    )
    result = SyntheticRenderedRGBDAdapter().run(config=config, base_dir=REPO_ROOT)
    assert result.status == "pass"
    assert result.manifest.summary()["frame_count"] == 3
    assert result.manifest.summary()["has_instance_labels"] is True


def test_adapter_output_loads_and_builds_world_model() -> None:
    config = DatasetAdapterConfig(
        output_dir="outputs/test_adapter/synthetic_rendered_rgbd",
        split="unit_test",
        metadata={"test": True},
    )
    result = SyntheticRenderedRGBDAdapter().run(config=config, base_dir=REPO_ROOT)
    load_result = ManifestRGBDLoader(
        manifest_path=REPO_ROOT / result.manifest_path,
        base_dir=REPO_ROOT,
    ).load()
    artifact = WorldModelBuilder().from_rendered_rgbd(load_result.scene, load_result.observations)
    api = artifact.query_api()
    assert artifact.metadata["generation_path"] == "multi_view_rgbd_to_occupancy"
    assert api.query_region_occupancy("left_free_region").status == "free"


def test_external_adapter_template_is_contract_only() -> None:
    config = DatasetAdapterConfig(output_dir="outputs/test_adapter/template")
    try:
        ExternalRGBDAdapterTemplate().run(config=config, base_dir=REPO_ROOT)
    except NotImplementedError as exc:
        assert "contract-only template" in str(exc)
    else:
        raise AssertionError("ExternalRGBDAdapterTemplate should not build a manifest directly")
