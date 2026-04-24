# Phase 1 Static 3D World Model

This phase starts with a deterministic synthetic tabletop fixture before adding
public datasets or controllable rendering. The goal is to validate the data
model, explicit occupancy representation, relation abstraction, and query API
with no heavyweight dependencies.

## Implemented Minimal Loop

```text
synthetic scene fixture
-> object and region tables
-> voxel occupancy world model
-> relation table
-> structured query API
-> smoke-test outputs
```

## Current Scene Fixture

Scene: `synthetic_tabletop_v0`

Objects:

- `table_1`
- `mug_1`
- `plate_1`
- `bowl_1`
- `box_1`

Regions:

- `left_free_region`
- `center_occupied_region`
- `box_interior_region`

The coordinate frame is right-handed and z-up:

- x increases to the right.
- y increases toward the front.
- z increases upward.

## Supported Queries

- `QueryPose(obj)`
- `QueryDistance(a, b)`
- `QueryRelation(a, b)`
- `QueryRegionOccupancy(region)`
- `QueryObjectsInRegion(region)`
- `QuerySupport(obj)`

## Run

```bash
make phase1-smoke
```

Outputs are written to:

```text
outputs/phase1_static_wm/
```

Important files:

- `object_table.json`
- `region_table.json`
- `relation_table.json`
- `occupancy_summary.json`
- `query_results.json`
- `query_results.md`
- `smoke_result.json`

## Next Extension

The next Phase 1 step should replace or augment the synthetic fixture with a
small rendered/RGB-D fixture while keeping the same query API contract.
