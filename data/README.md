# Data Directory

This directory stores local data only. Large datasets should not be committed.

Suggested layout:

```text
data/raw/        Original downloaded public datasets.
data/rendered/   Controllable rendered RGB-D views and camera poses.
data/processed/  Converted world-model inputs, object tables, and relation tables.
```

Phase 0 does not require any dataset download. Phase 1 should start with a tiny
synthetic or rendered fixture before adding public datasets.
