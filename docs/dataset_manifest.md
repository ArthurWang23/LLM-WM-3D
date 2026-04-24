# Phase 1.5 Dataset Manifest

Phase 1.5 fixes the file contract for future rendered or public RGB-D scene
adapters. It does not download data and does not build a public-dataset WM yet.

## Why

The query and evaluation layers should not depend on a specific dataset layout.
Each future adapter should produce a manifest with the same fields:

```text
dataset/render source
-> dataset manifest
-> future manifest adapter
-> WorldModelBuildArtifact
-> query/eval/LLM layers
```

## Required Scene Fields

- `manifest_id`
- `schema_version`
- `dataset_name`
- `scene_id`
- `source_type`
- `data_root`
- `coordinate_frame`
- `unit_scale_to_meters`
- `frames`

## Required Frame Fields

- `frame_id`
- `camera_id`
- `depth_path`
- `intrinsics`
- `camera_to_world`
- `depth_scale_to_meters`

Optional frame fields:

- `rgb_path`
- `instance_path`
- `semantic_path`
- `timestamp`
- `split`
- `tags`

## Camera Convention

`camera_to_world` is a 4x4 matrix. Camera axes are:

- x: camera right
- y: camera up
- z: camera forward

The matrix stores those basis vectors in the first three columns and translation
in the final column.

## Annotation Files

Optional scene-level annotation files:

- `mesh_path`
- `object_table_path`
- `region_table_path`
- `relation_table_path`
- `semantic_label_map_path`

For the current project, either `instance_path`, `semantic_path`, or an external
object table is needed to build object abstractions.

## Run

```bash
make phase1-manifest
```

Outputs are written to:

```text
outputs/phase1_manifest/
```

Generated files:

- `example_manifest.json`
- `validation.json`
- `manifest_summary.md`
- `arrays/*.npy`
- `annotations/*.json`
- `summary.json`

## Current Boundary

The manifest can be validated in Phase 1.5. Converting public dataset manifests
into a full `WorldModelBuildArtifact` is reserved for the next data-adapter
step.
