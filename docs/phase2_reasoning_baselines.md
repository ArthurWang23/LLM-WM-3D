# Phase 2 Reasoning Baseline Skeleton

Phase 2 starts with deterministic baseline runners over the existing reasoning
fixture. This step does not call an LLM or LMM. It fixes prediction files,
metrics, unsupported-task handling, and table exports before model adapters are
added.

## Methods

`baseline_a_image_only_stub`

- Placeholder for image-only LMM input.
- Returns pending predictions until rendered view selection and LMM adapter are
  implemented.

`baseline_b_serialized_graph_json`

- Uses serialized object, region, and relation tables.
- Deterministic runner that mirrors what a prompt adapter will receive later.

`baseline_c_graph_only_query`

- Uses graph/object query access.
- Blocks dense `QueryRegionOccupancy` tasks by design.

`ours_explicit_3d_wm_query`

- Uses the full structured query API, including dense region occupancy.

## Run

```bash
make phase2-reasoning
```

Outputs:

```text
outputs/phase2_reasoning_baselines/
```

Generated files:

- `run_outputs.json`
- `predictions.jsonl`
- `metrics.json`
- `main_table.csv`
- `main_table.md`
- `main_table.tex`
- `unsupported_tasks.json`
- `summary.json`

## Boundary

These scores are not paper claims. They are scaffold checks for method parity
and result-export consistency. Real Phase 2 experiments should replace the
deterministic runners with LLM/LMM adapters while preserving the same
prediction and metric contracts.
