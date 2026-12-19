# Unified Diagnostic Report Schema (`1.0.0`)

Both the browser workbench (`src/lib/diagnosticSchema.ts`) and Python scripts (`scripts/diagnostic_schema.py`) enforce the exact JSON Schema at `schemas/diagnostic_report.schema.json`.

## Required Top-Level Fields
- `schema_version`: Must equal `"1.0.0"`.
- `base_model_id`: Exact Hugging Face model ID (default: `"Qwen/Qwen2.5-Coder-0.5B-Instruct"`).
- `dataset_fingerprint`: 64-character SHA-256 hex digest of `train.jsonl` (or `"MISSING_DATASET"`, which fails the gate).
- `dataset_version`: Semantic version string matching `configs/lora_config.yaml`.
- `protected_adapter_id`: Must match `"sardhan-lora-v0"`.
- `benchmark_version`: Version string of `eval/tasks.jsonl` (default: `"eval-tasks-v1.0.0"`).
- `generated_at`: ISO-8601 UTC timestamp.
- `overall_status`: `"PASS"` or `"FAIL"`.
- `canonical_harness`: Object with `total`, `passed`, `failed`, `all_canonical_passed`, `sandbox_mode`, and `results[]`.
- `checks`: Array of **exactly 6** required check objects: `dataset_format`, `prompt_construction`, `code_extraction`, `syntax_runtime`, `unit_test_harness`, `model_adapter_loading`.

## Strict Retraining Gate Rules
Training remains **locked** unless every condition holds simultaneously:
1. Report conforms to schema `1.0.0` with no extra or missing fields.
2. All 6 checks have `status == "pass"` (never `"issue"`, `"fail"`, or `"pending"`).
3. Every passed check includes non-empty written `evidence`.
4. `canonical_harness.all_canonical_passed == true` with `total > 0` and `failed == 0`.
5. `dataset_fingerprint` is a valid SHA-256 matching the current `train.jsonl` on disk.
6. `base_model_id`, `protected_adapter_id`, `dataset_version`, and `benchmark_version` match the active config exactly.
7. `overall_status == "PASS"`.
