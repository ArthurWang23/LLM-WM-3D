# Explicit 3D World Model as an LLM Substrate

This repository is a lightweight research scaffold for studying whether an
explicit 3D world model can serve as an external 3D substrate for LLM-based
spatial reasoning and high-level task orchestration.

The first paper target is intentionally narrow: use public 3D scenes or
controllable rendering, build an explicit static 3D world model, expose a
structured query interface, and compare LLM orchestration variants on the same
offline tasks and metrics.

## Core Question

Can an explicit 3D World Model, accessed through structured query and prediction
interfaces, improve LLM performance on 3D spatial understanding and grounded
high-level orchestration, especially under uncommon viewpoints?

## Scope

In scope:

- Multi-view RGB-D or controllable rendered observations.
- Explicit 3D representation such as occupancy, voxel, TSDF, or 3D feature
  memory.
- Object table and relation table abstraction.
- Structured query API for spatial reasoning.
- LLM tool-calling or function-calling as a high-level orchestrator.
- Offline 3D reasoning and symbolic orchestration benchmarks.
- Optional lightweight one-step post-state prediction.

Out of scope for the current paper:

- Real robot execution.
- Low-level action generation or skill policy learning.
- Tactile sensing, deformable objects, or contact-rich dynamics.
- Long-horizon closed-loop physical execution.
- Large-scale world-model training.
- LLM fine-tuning.

## Claims

Claim 1: An explicit 3D world model should improve LLM 3D spatial reasoning
compared with image-only inputs, especially under uncommon viewpoints.

Claim 2: A structured query interface should be more stable and token-efficient
than direct image input or serialized scene graph/JSON prompting.

Claim 3: A lightweight one-step post-state predictor may improve multi-step
high-level orchestration, but it is optional and secondary.

## Planned Phases

Phase 0: Project scaffold and problem freeze.

- Create repository structure, README, AGENTS.md, environment files, problem
  statement, system diagram, and smoke test.
- Completion criterion: a reader can quickly understand the project goal,
  boundaries, evaluation plan, and how to run the scaffold.

Phase 1: Static 3D World Model.

- Build a static explicit world model from public scenes or rendered multi-view
  RGB-D observations.
- Extract object and relation abstractions.
- Expose query APIs such as QueryPose, QueryDistance, QueryRelation,
  QueryRegionOccupancy, QueryObjectsInRegion, and QuerySupport.
- Completion criterion: query API answers a small batch of sample questions
  reliably.

Phase 2: 3D reasoning experiments.

- Compare image-only LLM/LMM, serialized graph/JSON, graph-only query, and
  explicit 3D WM plus structured query.
- Report accuracy, uncommon-view robustness, token usage, and latency.
- Completion criterion: one paper-ready main result table.

Phase 3: High-level orchestration experiments.

- Build a small grounded task orchestration benchmark with symbolic skills:
  pick, place, move, open, close, and remove_obstacle.
- Compare baselines and ours with plan correctness, grounding accuracy, plan
  validity, token usage, and query count.
- Completion criterion: one paper-ready orchestration result table.

Phase 4: Optional post-state prediction.

- Add a lightweight PredictPostState interface for holding, inside, support,
  and open predicates.
- Completion criterion: include in the main paper only if it improves multi-step
  orchestration; otherwise keep it for appendix or future work.

Phase 5: Paper and patent package.

- Produce method figures, result tables, paper section drafts, and a patent
  technical disclosure draft.

## Baselines

Baseline A: image-only LLM/LMM.

- Input: one or more images from the scene.
- No explicit 3D world model.

Baseline B: serialized graph/JSON.

- Input: object and relation tables serialized into text or JSON.
- No structured query tools.

Baseline C: graph-only query.

- Input: object-relation graph accessed through query tools.
- No dense 3D world model queries such as occupancy or region availability.

Ours: explicit 3D WM plus structured query interface.

- Input: multi-view RGB-D or controllable renderings.
- Representation: occupancy, voxel, TSDF, or related explicit 3D memory.
- Interface: structured query API, optionally with one-step post-state
  prediction.

## Data and Benchmark Priorities

Initial scaffold uses synthetic examples and controllable rendered fixtures so
that the full pipeline is reproducible before any large data download.

Recommended next integrations:

- ScanNet: RGB-D sequences, camera poses, 3D reconstructions, and semantic or
  instance annotations.
- Habitat or Replica-style rendered scenes: controllable camera views and
  geometry-friendly simulation for synthetic RGB-D.
- Space3D-Bench: spatial QA benchmark based on 3D scenes, useful as a reference
  for spatial question design.
- 3DSRBench: especially relevant because it explicitly evaluates common and
  uncommon viewpoints.

## Local and Cloud Compute Split

Local RTX 5090:

- Repository development.
- Small controllable rendering jobs.
- Static world-model construction prototypes.
- Query API, baselines, plan checker, and plotting.
- Smoke tests and small benchmark subsets.

Cloud A800:

- Batch rendering.
- Larger dataset preprocessing.
- Repeated LMM or LLM evaluation runs.
- Long benchmark sweeps and ablations.

## Quickstart

Create or activate a Python environment, then install the minimal dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the scaffold smoke test:

```bash
make smoke
```

The smoke test writes a machine-readable result to:

```text
outputs/smoke/smoke_result.json
```

Run the Phase 1 static world-model smoke test:

```bash
make phase1-smoke
```

This writes object, region, relation, occupancy, and query artifacts under:

```text
outputs/phase1_static_wm/
```

Run the Phase 1.3 RGB-D generated world-model smoke test:

```bash
make phase1-rgbd
```

This renders synthetic multi-view RGB-D/instance observations, backprojects
depth through camera poses, fuses occupancy, and writes artifacts under:

```text
outputs/phase1_rgbd_wm/
```

Run the Phase 1.4 unified builder smoke test:

```bash
make phase1-builder
```

This compares `from_objects` and `from_rendered_rgbd` build artifacts through
the same query API and writes outputs under:

```text
outputs/phase1_builder/
```

Run the Phase 1.5 dataset manifest smoke test:

```bash
make phase1-manifest
```

This writes and validates a rendered RGB-D manifest under:

```text
outputs/phase1_manifest/
```

Run the Phase 1.6 manifest loader smoke test:

```bash
make phase1-loader
```

This loads the manifest RGB-D arrays and annotations back into observations and
builds a `WorldModelBuildArtifact` under:

```text
outputs/phase1_manifest_loader/
```

Run the Phase 1.7 dataset adapter template smoke test:

```bash
make phase1-adapter
```

This converts a source fixture through the adapter contract into a manifest,
loads it, builds a WM artifact, and writes outputs under:

```text
outputs/phase1_adapter/
```

Build the Phase 1.2 reasoning fixture and oracle metrics:

```bash
make phase1-benchmark
```

This writes task files, oracle predictions, baseline manifests, and metric
tables under:

```text
outputs/phase1_reasoning_fixture/
```

Run the Phase 1.9 standard backend compatibility smoke test:

```bash
make phase1-standard-backends
```

This checks optional Open3D/Trimesh adapter availability and writes backend
compatibility artifacts under:

```text
outputs/phase1_standard_backends/
```

Run the full Phase 1 acceptance suite:

```bash
make phase1-all
```

This runs all Phase 1 scaffold checks and writes:

```text
outputs/phase1_report.md
outputs/phase1_report.json
```

Run the Phase 2 reasoning baseline skeleton:

```bash
make phase2-reasoning
```

This writes deterministic baseline predictions and result tables under:

```text
outputs/phase2_reasoning_baselines/
```

Run the Phase 2.2 image-only view protocol:

```bash
make phase2-view-protocol
```

This exports LMM-ready PNG view assets, common/uncommon view splits, and
image-only request packages under:

```text
outputs/phase2_view_protocol/
```

Run the Phase 2.1 offline LLM/LMM I/O contract smoke test:

```bash
make phase2-io
```

This writes request packages, mock responses, parsed predictions, usage
records, tool schemas, and result tables under:

```text
outputs/phase2_llm_io/
```

Run the Phase 2.3 robustness-aware result tables:

```bash
make phase2-robustness
```

This aggregates predictions by common/uncommon robustness split and writes
paper-table scaffolds under:

```text
outputs/phase2_robustness_tables/
```

Run the Phase 2.4 response ingestion scaffold:

```bash
make phase2-ingest
```

This writes the external model request manifest, response template, mock
responses, parsed predictions, ingestion errors, and robustness tables under:

```text
outputs/phase2_response_ingestion/
```

## Repository Layout

```text
configs/          Experiment and pipeline configs.
data/             Local datasets, rendered views, and processed artifacts.
docs/             Problem statement, diagrams, API contracts, paper notes.
outputs/          Generated benchmark results, tables, figures, and logs.
scripts/          CLI entry points for setup, smoke tests, and experiments.
src/datasets/     Dataset adapters and render manifest loaders.
src/geometry/     Camera, depth, voxel, TSDF, and occupancy utilities.
src/wm/           Explicit world model builders and storage.
src/graph/        Object and relation abstraction.
src/query_api/    Structured query schemas and dispatch.
src/planner/      Symbolic skills, orchestration, and plan checker.
src/predictor/    Optional lightweight post-state predictor.
src/llm/          LLM/LMM clients and prompting or tool-calling adapters.
src/eval/         Metrics, benchmark runners, and result exporters.
src/utils/        Shared utilities.
tests/            Unit and smoke tests.
```

## Current Status

Phase 0 scaffold is initialized. Phase 1 now has a minimal static synthetic
scene fixture, voxel occupancy world model, relation abstraction, structured
query API smoke test, a small Phase 1.2 reasoning fixture with oracle metrics
and baseline manifests, a Phase 1.3 RGB-D generated occupancy path, and a Phase
1.4 unified `WorldModelBuilder` artifact contract. Phase 1.5 adds a rendered or
public RGB-D dataset manifest schema and validator. Phase 1.6 loads manifest
RGB-D arrays and annotations back into the WM builder. Phase 1.7 defines the
dataset adapter template for future ScanNet/Habitat/Replica-style ingestion.
Phase 1.8 adds an acceptance report and `make phase1-all`. Phase 1.9 adds
optional Open3D/Trimesh backend compatibility so formal experiments can use
standard geometry packages without changing the Query API. Phase 2 has started
with deterministic baseline runner skeletons over the existing reasoning
fixture. Phase 2.1 adds an offline LLM/LMM I/O contract for request packaging,
tool schemas, response parsing, token accounting, and table exports. Phase 2.2
adds image-only PNG view assets and common/uncommon view-set protocol. Phase
2.3 adds robustness-aware common/uncommon aggregation tables. Phase 2.4 adds
external response JSONL ingestion so real model outputs can enter the same
tables; real LLM/LMM adapters are still pending.
