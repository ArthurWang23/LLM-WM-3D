# Query and Prediction API Contract

The public interfaces should remain narrow and structured. Implementations may
change internally, but benchmark runners should depend only on these contracts.

## Required Queries

### QueryPose(obj)

Returns object pose or a stable approximation:

```json
{
  "object_id": "mug_1",
  "centroid": [0.35, 0.12, 0.82],
  "aabb_min": [0.30, 0.08, 0.75],
  "aabb_max": [0.41, 0.16, 0.90],
  "frame": "world"
}
```

### QueryDistance(a, b)

Returns a metric distance estimate between two objects or regions:

```json
{
  "a": "mug_1",
  "b": "plate_1",
  "distance_m": 0.28
}
```

### QueryRelation(a, b)

Returns symbolic spatial relations:

```json
{
  "a": "mug_1",
  "b": "plate_1",
  "relations": ["left_of", "on"]
}
```

### QueryRegionOccupancy(region)

Returns whether a 3D region is free, occupied, or partially occupied:

```json
{
  "region": "counter_left_free_area",
  "status": "partially_occupied",
  "occupancy_ratio": 0.18
}
```

### QueryObjectsInRegion(region)

Returns objects whose geometry overlaps a region:

```json
{
  "region": "drawer_1_interior",
  "objects": ["spoon_1", "cloth_1"]
}
```

### QuerySupport(obj)

Returns likely support object or surface:

```json
{
  "object_id": "mug_1",
  "supported_by": "table_1",
  "confidence": 0.91
}
```

## Optional Prediction

### PredictPostState(skill, args)

Returns lightweight symbolic postconditions only:

```json
{
  "skill": "place",
  "args": {
    "object_id": "mug_1",
    "region": "drawer_1_interior"
  },
  "predicates": {
    "holding(mug_1)": false,
    "inside(mug_1,drawer_1)": true,
    "support(mug_1,drawer_1)": true
  }
}
```
