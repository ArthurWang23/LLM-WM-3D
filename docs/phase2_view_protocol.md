# Phase 2.2 Image-Only View Protocol

Phase 2.2 prepares Baseline A for fair LMM evaluation. It exports rendered RGB
assets as PNG files and freezes common/uncommon viewpoint splits. It does not
call any real model.

## Why This Step Exists

Baseline A cannot be fairly compared until its visual inputs are explicit and
reproducible. Phase 2.1 only referenced rendered arrays. Phase 2.2 creates
LMM-ready image files and a task-by-view-set matrix.

## View Sets

`common_multiview`

- Cameras: `front_high`, `right_high`
- Robustness split: `common`
- Intended use: image-only baseline under normal multi-view observation.

`uncommon_oblique_single`

- Cameras: `left_oblique_high`
- Robustness split: `uncommon`
- Intended use: image-only robustness condition.

`all_multiview`

- Cameras: all rendered views
- Robustness split: `diagnostic`
- Intended use: debugging and ablation only.

## Run

```bash
make phase2-view-protocol
```

Outputs:

```text
outputs/phase2_view_protocol/
```

Generated files:

- `images/*.rgb.png`
- `images/*.depth.png`
- `images/*.instance.png`
- `view_protocol.json`
- `view_assets.csv`
- `view_sets.csv`
- `view_task_matrix.csv`
- `view_task_matrix.md`
- `image_only_requests.jsonl`
- `summary.json`
- `summary.md`

## Boundary

Only Baseline A changes across common/uncommon view sets. Serialized graph,
graph-only query, and explicit WM query baselines keep the same task and metric
contracts. Real LMM calls should later consume `image_only_requests.jsonl`.
