# Phase 1.2 Reasoning Fixture

This fixture freezes the shape of the 3D reasoning benchmark before connecting
LLM or LMM baselines.

It is not a final benchmark. It is a small deterministic fixture used to verify:

- task schema,
- answer schema,
- oracle evaluation,
- baseline input manifests,
- table export.

## Run

```bash
make phase1-benchmark
```

Outputs are written to:

```text
outputs/phase1_reasoning_fixture/
```

## Task Types

- `relation_bool`
- `support`
- `distance_compare`
- `region_occupancy`
- `objects_in_region`
- `region_occupancy_compare`

## Baseline Payloads

The fixture exports baseline manifests for:

- Baseline A: image-only LLM/LMM. This is marked `pending_rendered_views` until
  rendered images are added.
- Baseline B: serialized graph/JSON. This is ready for a prompt adapter.
- Baseline C: graph-only query. This excludes dense occupancy queries.
- Ours: explicit 3D WM plus structured query. This includes dense occupancy.

## Generated Files

- `tasks.json`
- `tasks.jsonl`
- `oracle_predictions.json`
- `oracle_predictions.jsonl`
- `oracle_metrics.json`
- `oracle_metrics.md`
- `oracle_metrics.csv`
- `baseline_manifests.json`
- `task_table.md`
- `summary.json`

## Next Step

The next implementation step should add prompt/tool adapters that consume these
same task files. Baseline A should wait until a rendered multi-view image
fixture exists.
