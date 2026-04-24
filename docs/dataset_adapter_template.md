# Phase 1.7 Dataset Adapter Template

Phase 1.7 defines how external datasets enter the project without changing the
world-model, query, or evaluation layers.

The contract is:

```text
native dataset layout
-> DatasetAdapter
-> DatasetManifest
-> ManifestRGBDLoader
-> WorldModelBuilder
-> WorldModelBuildArtifact
-> query/eval/LLM layers
```

## Adapter Responsibilities

Each dataset adapter should:

- inspect the native dataset layout,
- export or reference RGB, depth, instance, and semantic files,
- convert camera intrinsics and poses into the manifest convention,
- write object/region/relation annotation files when available,
- emit a `DatasetManifest`,
- validate the manifest paths and schema.

The adapter should not implement query logic, evaluation logic, LLM prompting,
or planner logic.

## Implemented Classes

`DatasetAdapter`

- Abstract base class.
- Provides `run(config, base_dir)` and validation flow.

`DatasetAdapterConfig`

- Defines output directory, split, scene ids, path checking, overwrite behavior,
  and adapter metadata.

`DatasetAdapterResult`

- Captures manifest path, validation result, output files, and notes.

`ExternalRGBDAdapterTemplate`

- Contract-only template for future public datasets.
- It intentionally raises `NotImplementedError`.

`SyntheticRenderedRGBDAdapter`

- Runnable example adapter.
- Generates the synthetic tabletop RGB-D fixture.
- Emits the same manifest fields expected from a future public dataset adapter.

## Run

```bash
make phase1-adapter
```

Outputs are written to:

```text
outputs/phase1_adapter/
```

Generated files:

- `adapter_result.json`
- `load_summary.json`
- `artifact_summary.json`
- `query_results.json`
- `adapter_report.md`
- `smoke_result.json`
- `synthetic_rendered_rgbd/manifest.json`
- `synthetic_rendered_rgbd/arrays/*.npy`
- `synthetic_rendered_rgbd/annotations/*.json`

## Future Dataset Adapters

Suggested files for future concrete adapters:

- `src/datasets/scannet_adapter.py`
- `src/datasets/habitat_adapter.py`
- `src/datasets/replica_adapter.py`

Each should subclass `DatasetAdapter`, implement `build_manifest`, and return a
valid `DatasetManifest`. They should not modify `ManifestRGBDLoader`,
`WorldModelBuilder`, or `WorldModelQueryAPI` unless the manifest contract proves
insufficient.
