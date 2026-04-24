# Phase 1 Acceptance

Phase 1.8 collects the Phase 1 scaffold into a single acceptance command and
report.

## Run

```bash
make phase1-all
```

This runs:

- Phase 0 scaffold smoke test.
- Static WM query API smoke test.
- RGB-D generated WM smoke test.
- Unified `WorldModelBuilder` smoke test.
- Dataset manifest smoke test.
- Manifest loader smoke test.
- Dataset adapter smoke test.
- Reasoning fixture and oracle metrics build.
- Phase 1 acceptance report generation.

## Outputs

```text
outputs/phase1_report.md
outputs/phase1_report.json
```

The report summarizes scope boundaries, module pass/fail status, key metrics,
and acceptance criteria for moving toward Phase 2.

## Acceptance Criteria

Phase 1 is scaffold-complete when:

- query API answers sample questions,
- RGB-D observations generate explicit occupancy,
- manifest loader connects to builder,
- adapter contract connects to the pipeline,
- reasoning fixture is available with oracle metrics.

This does not mean the research claim is proven. It means the engineering
substrate is ready for Phase 2 baseline experiments.
