# Phase 1.9 Standard 3D Backend Compatibility

Phase 1.9 adds optional compatibility with mature 3D packages before formal
Phase 2 experiments. This is appropriate because the paper's contribution is
not a new low-level RGB-D fusion or TSDF algorithm. The contribution should
remain the explicit WM substrate, object/relation abstraction, structured query
interface, and LLM orchestration comparison.

## Decision

Use the current scaffold occupancy backend for deterministic smoke tests and
unit tests. Add standard package adapters as optional formal-experiment
backends:

- Open3D: preferred first backend for RGB-D/point-cloud voxelization and later
  TSDF integration.
- Trimesh: preferred first backend for mesh-based geometry summaries and later
  more precise proximity/collision-style checks.

This keeps the research system credible without expanding into large-scale
model training, true robot execution, low-level control, tactile sensing, or
deformable object modeling.

## Current Implementation

- `Open3DVoxelBackend`: converts labeled 3D points into an occupancy WM through
  Open3D voxel grids when Open3D is installed.
- `TrimeshGeometryBackend`: converts scene AABBs into Trimesh box meshes and
  exports geometry summaries when Trimesh is installed.
- `standard_backend_report`: records package availability and the intended
  Phase 2 backend boundary.

If optional packages are missing, Phase 1.9 still passes and reports skipped
optional backends.

## Run

```bash
make phase1-standard-backends
```

Outputs:

```text
outputs/phase1_standard_backends/
```

Generated files:

- `summary.json`
- `summary.md`

Install optional 3D dependencies:

```bash
make setup-3d
```

## Phase 2 Implication

Phase 2 should continue using the same task, metric, request, and query API
contracts. The only intended change is the WM construction/query backend behind
that interface.
