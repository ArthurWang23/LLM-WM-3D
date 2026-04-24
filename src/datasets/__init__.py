"""Dataset adapters and manifest loaders."""

from src.datasets.adapter import (
    DatasetAdapter,
    DatasetAdapterConfig,
    DatasetAdapterResult,
    ExternalRGBDAdapterTemplate,
)
from src.datasets.manifest import (
    AnnotationFiles,
    DatasetManifest,
    FrameRecord,
    IntrinsicsRecord,
    ManifestValidationResult,
    camera_to_world_matrix,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from src.datasets.manifest_loader import (
    ManifestRGBDLoader,
    ManifestRGBDLoadResult,
    ResolvedFramePaths,
    camera_pose_from_matrix,
)
from src.datasets.synthetic_adapter import SyntheticRenderedRGBDAdapter

__all__ = [
    "AnnotationFiles",
    "DatasetAdapter",
    "DatasetAdapterConfig",
    "DatasetAdapterResult",
    "DatasetManifest",
    "ExternalRGBDAdapterTemplate",
    "FrameRecord",
    "IntrinsicsRecord",
    "ManifestValidationResult",
    "ManifestRGBDLoader",
    "ManifestRGBDLoadResult",
    "ResolvedFramePaths",
    "camera_to_world_matrix",
    "camera_pose_from_matrix",
    "load_manifest",
    "save_manifest",
    "SyntheticRenderedRGBDAdapter",
    "validate_manifest",
]
