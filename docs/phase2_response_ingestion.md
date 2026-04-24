# Phase 2.4 Response Ingestion

Phase 2.4 adds the file boundary between external model execution and the
benchmark. It does not call any model API. Instead, it creates a request
manifest and a response template, then verifies ingestion with deterministic
mock responses.

## Response Formats

Raw model text:

```json
{"request_id": "...", "raw_text": "{\"task_id\":\"...\",\"answer\":\"yes\"}"}
```

Structured row:

```json
{"request_id": "...", "task_id": "...", "answer": "yes", "confidence": 0.8}
```

In both cases the parsed model payload must contain `task_id` and `answer`.
The parser validates that the response task id matches the request task id.

## Run

```bash
make phase2-ingest
```

Outputs:

```text
outputs/phase2_response_ingestion/
```

Generated files:

- `request_manifest.jsonl`
- `response_template.jsonl`
- `mock_responses.jsonl`
- `parsed_responses.jsonl`
- `parsed_predictions.jsonl`
- `ingestion_errors.jsonl`
- `ingestion_summary.json`
- `condition_matrix.csv`
- `condition_matrix.md`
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

## Intended Workflow

1. Run `make phase2-ingest`.
2. Send `request_manifest.jsonl` or `response_template.jsonl` to an external
   LMM/LLM runner.
3. Replace or add a response JSONL file in the accepted format.
4. Reuse the ingestion utility to parse responses and regenerate tables.

## Boundary

Mock-response scores are scaffold checks, not paper results. This phase fixes
the data contract so real model calls can be run later without changing the
task, metric, or robustness table code.
