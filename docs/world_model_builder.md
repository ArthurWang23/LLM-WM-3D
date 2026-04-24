# Phase 1.4 WorldModelBuilder

Phase 1.4 introduces a single builder contract for world-model construction.
The purpose is to keep query, evaluation, and future LLM adapters independent
from the source of the explicit 3D memory.

## Contract

`WorldModelBuilder` returns a `WorldModelBuildArtifact` with:

- `source`
- `scene`
- `world_model`
- `relation_table`
- `config`
- `metadata`

The artifact exposes:

- `query_api()`
- `object_table()`
- `region_table()`
- `relation_table_dicts()`
- `summary()`
- `tables()`

## Supported Sources

`from_objects(scene)`

- Uses scene object AABBs to fill occupancy.
- This is a scaffold/oracle path, useful for debugging interfaces.
- It is not the research-facing WM generation path.

`from_rendered_rgbd(scene, observations)`

- Uses rendered RGB-D/instance observations and camera poses.
- Backprojects depth points to world coordinates.
- Fuses labeled points into occupancy voxels.
- This is the current lightweight research-facing scaffold path.

`from_public_dataset_manifest(manifest_path)`

- Reserved for future public scene adapters.
- Intentionally not implemented in Phase 1.4.

## Run

```bash
make phase1-builder
```

Outputs are written to:

```text
outputs/phase1_builder/
```

Generated files:

- `artifact_summaries.json`
- `artifact_tables.json`
- `query_comparison.json`
- `query_comparison.md`
- `smoke_result.json`

## Why This Matters

The project should not become a collection of special-case scripts. This builder
layer fixes the boundary:

```text
dataset/rendering source -> WorldModelBuildArtifact -> query/eval/LLM layers
```

Future Habitat, Replica, ScanNet, or custom rendering adapters should only need
to produce the inputs expected by a builder method or a dataset manifest adapter.
