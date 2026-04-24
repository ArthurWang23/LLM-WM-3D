# Phase 2.3 Robustness-Aware Tables

Phase 2.3 fixes the table structure for common/uncommon viewpoint robustness.
It still does not call a real LMM or LLM.

## Table Logic

The main table has one row per method and robustness split:

- `baseline_a_image_only_stub`: view-conditioned. It has separate common and
  uncommon image inputs from Phase 2.2.
- `baseline_b_serialized_graph_json`: view-invariant scene context. Its
  deterministic scaffold predictions are duplicated across common/uncommon
  splits.
- `baseline_c_graph_only_query`: view-invariant graph-query context. Its
  deterministic scaffold predictions are duplicated across common/uncommon
  splits.
- `ours_explicit_3d_wm_query`: view-invariant explicit WM query context. Its
  deterministic scaffold predictions are duplicated across common/uncommon
  splits.

This duplication is only a scaffold convention. When real image-only LMM
predictions are available, only the Baseline A prediction source should change.

## Run

```bash
make phase2-robustness
```

Outputs:

```text
outputs/phase2_robustness_tables/
```

Generated files:

- `condition_matrix.csv`
- `condition_matrix.md`
- `predictions_by_condition.jsonl`
- `metrics.json`
- `main_table.csv`
- `main_table.md`
- `main_table.tex`
- `robustness_delta_table.csv`
- `robustness_delta_table.md`
- `robustness_delta_table.tex`
- `by_task_type.csv`
- `by_task_type.md`
- `summary.json`
- `summary.md`

## Boundary

These are scaffold scores. The paper should not claim image-only performance
from this step because Baseline A remains a pending LMM adapter. The value of
Phase 2.3 is that the robustness table contract is now fixed.
