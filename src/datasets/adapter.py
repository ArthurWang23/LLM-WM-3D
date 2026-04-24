"""Dataset adapter contract for converting external scene data into manifests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.datasets.manifest import DatasetManifest, ManifestValidationResult, save_manifest, validate_manifest


@dataclass(frozen=True)
class DatasetAdapterConfig:
    output_dir: str
    data_root: str = "."
    split: str = "adapter_smoke"
    check_paths: bool = True
    overwrite: bool = True
    scene_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetAdapterResult:
    adapter_name: str
    manifest: DatasetManifest
    manifest_path: str
    validation: ManifestValidationResult
    output_files: dict[str, str]
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "pass" if self.validation.valid else "fail"

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "status": self.status,
            "manifest_path": self.manifest_path,
            "manifest_summary": self.manifest.summary(),
            "validation": self.validation.to_dict(),
            "output_files": self.output_files,
            "notes": self.notes,
        }


class DatasetAdapter(ABC):
    """Base class for converting a dataset-specific layout into a manifest."""

    adapter_name = "base_dataset_adapter"
    source_type = "unspecified"

    def describe(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "source_type": self.source_type,
            "contract": [
                "inspect native dataset layout",
                "export or reference RGB/depth/instance/semantic frame files",
                "write annotation files when available",
                "emit DatasetManifest",
                "validate manifest paths and schema",
            ],
        }

    def run(self, config: DatasetAdapterConfig, base_dir: str | Path) -> DatasetAdapterResult:
        base_path = Path(base_dir)
        output_dir = base_path / config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        manifest, output_files, notes = self.build_manifest(config=config, base_dir=base_path)
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists() and not config.overwrite:
            raise FileExistsError(f"{manifest_path} exists and overwrite=False.")

        save_manifest(manifest, manifest_path)
        validation = validate_manifest(
            manifest,
            base_dir=base_path,
            check_paths=config.check_paths,
        )
        output_files = dict(output_files)
        output_files["manifest"] = _repo_relative(manifest_path, base_path)

        return DatasetAdapterResult(
            adapter_name=self.adapter_name,
            manifest=manifest,
            manifest_path=_repo_relative(manifest_path, base_path),
            validation=validation,
            output_files=output_files,
            notes=notes,
        )

    @abstractmethod
    def build_manifest(
        self,
        config: DatasetAdapterConfig,
        base_dir: Path,
    ) -> tuple[DatasetManifest, dict[str, str], list[str]]:
        """Convert source data into a manifest and return output file metadata."""


class ExternalRGBDAdapterTemplate(DatasetAdapter):
    """Template for future public RGB-D dataset adapters.

    Subclasses should implement dataset-specific discovery and conversion while
    preserving the DatasetManifest output contract.
    """

    adapter_name = "external_rgbd_adapter_template"
    source_type = "external_rgbd"

    def build_manifest(
        self,
        config: DatasetAdapterConfig,
        base_dir: Path,
    ) -> tuple[DatasetManifest, dict[str, str], list[str]]:
        raise NotImplementedError(
            "ExternalRGBDAdapterTemplate is a contract-only template. Implement a "
            "dataset-specific subclass that maps native RGB/depth/camera/label files "
            "to DatasetManifest frame and annotation records."
        )


def _repo_relative(path: Path, base_dir: Path) -> str:
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return str(path)
