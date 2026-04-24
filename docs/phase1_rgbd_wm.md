# Phase 1.3 RGB-D Generated World Model

This step adds the first lightweight world-model generation path:

```text
synthetic scene fixture
-> controllable multi-view RGB-D + instance observations
-> depth backprojection using camera poses
-> voxel occupancy fusion
-> structured query API
```

The goal is still scaffolding, not a final research claim. The current renderer
uses axis-aligned boxes and simulator-provided instance ids so the pipeline can
run without heavy rendering dependencies. The important design decision is that
the dense occupancy memory is now generated from observations rather than
directly filled from object boxes.

## Run

```bash
make phase1-rgbd
```

Outputs are written to:

```text
outputs/phase1_rgbd_wm/
```

Generated files:

- `camera_manifest.json`
- `observation_summary.json`
- `array_manifest.json`
- `arrays/*.depth.npy`
- `arrays/*.instance.npy`
- `arrays/*.rgb.npy`
- `fusion_summary.json`
- `occupancy_summary.json`
- `query_results.json`
- `query_results.md`
- `smoke_result.json`

## Current Limitations

- The renderer is a simple AABB raycaster, not Habitat/Blender/Open3D.
- Instance ids are provided by the synthetic renderer.
- Object abstractions still use the scene fixture metadata, while dense
  occupancy comes from fused RGB-D observations.

These limitations are acceptable for the scaffold. The next research-facing
step is to preserve the same output contracts while replacing the renderer with
a small public scene or controllable rendering source.
