# Phase 2.1 Offline LLM/LMM IO Contract

Phase 2.1 freezes the I/O layer that future real LLM/LMM adapters must use.
It does not call any external model. The goal is to make prompt packaging,
tool schema exposure, response parsing, token accounting, and table exports
stable before running costly experiments.

## What This Adds

- `ModelRequest`: method, task id, adapter type, messages, optional tools,
  optional image assets, response schema, and metadata.
- `ToolSchema`: JSON-schema-style query tools for the structured interface.
- `ModelResponse`: parsed answer, raw response text, usage estimate, and
  response metadata.
- Response parser: accepts strict JSON or fenced JSON, validates task id, and
  converts responses back into benchmark predictions.
- Usage records: deterministic token estimates and parser latency.

## Method Contracts

`baseline_a_image_only_stub`

- Adapter type: `lmm_image_only`.
- Inputs: rendered RGB array paths when available.
- No explicit WM or query tools.

`baseline_b_serialized_graph_json`

- Adapter type: `llm_serialized_context`.
- Inputs: object, region, and relation tables serialized into the user
  message.
- No structured tools.

`baseline_c_graph_only_query`

- Adapter type: `llm_tool_calling`.
- Tools: object and relation queries only.
- Dense region occupancy is intentionally unavailable.

`ours_explicit_3d_wm_query`

- Adapter type: `llm_tool_calling`.
- Tools: full structured query interface, including `QueryRegionOccupancy`.

## Run

```bash
make phase2-io
```

Outputs:

```text
outputs/phase2_llm_io/
```

Generated files:

- `requests.jsonl`
- `mock_responses.jsonl`
- `parsed_responses.jsonl`
- `parsed_predictions.jsonl`
- `usage_records.json`
- `usage_records.csv`
- `usage_records.md`
- `metrics.json`
- `main_table.csv`
- `main_table.md`
- `main_table.tex`
- `tool_schemas.json`
- `summary.json`

## Boundary

These outputs are not final paper scores. They are contract checks. Later
Phase 2 steps should replace mock responses with real model responses while
keeping the same tasks, parser, metrics, and export layout.
