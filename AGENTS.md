# Agent Instructions

This repository studies explicit 3D world models as structured substrates for
LLM-based spatial reasoning and high-level orchestration.

## Hard Scope Boundaries

Do not expand the project into the following areas unless the user explicitly
requests it:

- Real robot execution.
- Low-level control or action generation.
- New skill policy learning.
- Tactile sensing or deformable object modeling.
- Long-horizon physical closed-loop execution.
- Large-scale world-model training.
- LLM fine-tuning.

If a proposed change would materially expand scope, stop and explain the scope
risk before implementing it.

## Current Research Focus

Prioritize:

- Public 3D scenes or controllable rendered RGB-D observations.
- Explicit 3D representations such as occupancy, voxel, TSDF, or 3D feature
  memory.
- Object and relation abstractions.
- Structured query APIs.
- LLM tool-calling/function-calling as the high-level orchestrator.
- Offline benchmarks for 3D reasoning and grounded high-level planning.

Treat optional one-step post-state prediction as secondary. It should not become
the main method unless experiments justify it.

## Engineering Principles

- Build the smallest runnable version first.
- Keep every experiment reproducible from a script entry point.
- Write all generated results under `outputs/`.
- Export result tables as CSV and Markdown; add LaTeX export when tables become
  paper-facing.
- Prefer Python dataclasses or explicit JSON schemas for query and prediction
  interfaces.
- Keep modules independently runnable or testable.
- Avoid heavy dependencies until a concrete phase needs them.
- Do not overwrite user data, downloaded datasets, or generated results without
  explicit instruction.

## Expected Baselines

Implement all baselines on the same task sets and metrics:

- Baseline A: image-only LLM/LMM.
- Baseline B: serialized graph/JSON.
- Baseline C: graph-only query.
- Ours: explicit 3D world model plus structured query interface.

## Phase Order

1. Phase 0: scaffold and problem freeze.
2. Phase 1: static explicit 3D world model and query API.
3. Phase 2: 3D reasoning experiments.
4. Phase 3: high-level orchestration experiments.
5. Phase 4: optional one-step post-state prediction.
6. Phase 5: paper and patent package.

Do not skip to later phases unless the earlier phase has a minimal runnable
artifact.
