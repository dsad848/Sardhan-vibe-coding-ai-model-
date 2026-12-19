#!/usr/bin/env python3
"""
Sardhan AI Factory — Unified Benchmark Diagnostic Tool.

Produces reports/diagnostic_report.json conforming strictly to
schemas/diagnostic_report.schema.json (schema_version: 1.0.0).

Checks all 6 required gates:
  1. dataset_format         — JSONL integrity, ChatML messages[], non-empty assistant turns
  2. prompt_construction    — Verifies Qwen2.5 ChatML template markers & generation prompt
  3. code_extraction        — Tests fenced, generic, unclosed, prose-wrapped, and empty cases
  4. syntax_runtime         — Tests AST syntax validation on valid & broken snippets
  5. unit_test_harness      — Runs canonical solutions in hardened sandbox (must score 100%)
  6. model_adapter_loading  — Verifies protected adapter config compatibility (if present)

Does NOT claim PASS unless ALL 6 checks genuinely pass with evidence.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from diagnostic_schema import (
    BENCHMARK_VERSION,
    DEFAULT_BASE_MODEL_ID,
    DIAGNOSTIC_SCHEMA_VERSION,
    PROTECTED_ADAPTER_ID,
    sha256_file,
    validate_diagnostic_report,
)
from sandbox_runner import check_syntax, run_task_tests

SYSTEM_PROMPT = (
    "You are Sardhan AI, an accurate Python coding assistant. "
    "Return clean, runnable Python code inside a single ```python code block "
    "with no extra explanation unless asked."
)


def build_chatml_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def extract_python_code(raw_output: str) -> tuple[str, str]:
    """Return (extracted_code, method)."""
    text = (raw_output or "").strip()
    if not text:
        return "", "empty"

    normalized = re.sub(r"\r\n?", "\n", text)

    py_match = re.search(
        r"```(?:python|py)\s*\n(.*?)```",
        normalized,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if py_match and py_match.group(1).strip():
        return py_match.group(1).strip(), "python_fence"

    generic_match = re.search(r"```\s*\n(.*?)```", normalized, flags=re.DOTALL)
    if generic_match and generic_match.group(1).strip():
        return generic_match.group(1).strip(), "generic_fence"

    unclosed_match = re.search(
        r"```(?:python|py)?\s*\n(.*)$",
        normalized,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if unclosed_match and unclosed_match.group(1).strip():
        return unclosed_match.group(1).strip(), "unclosed_fence"

    return normalized, "raw_fallback"


def check_dataset_format(dataset_path: Path) -> dict[str, Any]:
    if not dataset_path.exists():
        return {
            "id": "dataset_format",
            "title": "Dataset quality & formatting",
            "status": "pending",
            "evidence": f"Prepared dataset not found at {dataset_path}. Run scripts/prepare_dataset.py first.",
            "remediation": "Run scripts/prepare_dataset.py to generate ChatML train.jsonl and val.jsonl.",
        }

    lines = [l for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        return {
            "id": "dataset_format",
            "title": "Dataset quality & formatting",
            "status": "fail",
            "evidence": f"{dataset_path} exists but contains 0 rows.",
            "remediation": "Provide non-empty coding instruction records and re-run scripts/prepare_dataset.py.",
        }

    invalid_json = 0
    invalid_schema = 0
    empty_assistant = 0
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            invalid_json += 1
            continue
        msgs = obj.get("messages") if isinstance(obj, dict) else None
        if not isinstance(msgs, list) or len(msgs) < 2:
            invalid_schema += 1
            continue
        asst = next((m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"), "")
        if not str(asst).strip():
            empty_assistant += 1

    ok = invalid_json == 0 and invalid_schema == 0 and empty_assistant == 0
    return {
        "id": "dataset_format",
        "title": "Dataset quality & formatting",
        "status": "pass" if ok else "issue",
        "evidence": (
            f"Scanned {len(lines)} row(s) in {dataset_path.name}: "
            f"invalid_json={invalid_json}, invalid_schema={invalid_schema}, empty_assistant={empty_assistant}."
        ),
        "remediation": "Normalize every row to ChatML messages[] with non-empty user and assistant turns.",
    }


def check_prompt_construction() -> dict[str, Any]:
    sample = build_chatml_prompt(SYSTEM_PROMPT, "Write def add(a, b): return a + b")
    required_markers = (
        "<|im_start|>system\n",
        "<|im_end|>\n<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n",
    )
    missing = [m for m in required_markers if m not in sample]
    ok = len(missing) == 0 and sample.endswith("<|im_start|>assistant\n")
    return {
        "id": "prompt_construction",
        "title": "Prompt construction",
        "status": "pass" if ok else "fail",
        "evidence": (
            "ChatML markers and trailing assistant generation prompt verified."
            if ok
            else f"Missing expected ChatML marker(s): {missing}."
        ),
        "remediation": "Use tokenizer.apply_chat_template(..., add_generation_prompt=True) identically in training and eval.",
    }


def check_code_extraction() -> dict[str, Any]:
    cases = [
        ("Sure!\r\n```python\r\ndef ok():\r\n    return 1\r\n```\r\nDone!", "python_fence", "def ok():"),
        ("```\ndef generic():\n    return 2\n```", "generic_fence", "def generic():"),
        ("Here:\n```python\ndef trunc():\n    return 3", "unclosed_fence", "def trunc():"),
        ("def raw():\n    return 4", "raw_fallback", "def raw():"),
        ("   ", "empty", ""),
    ]
    failures: list[str] = []
    for raw, exp_method, exp_prefix in cases:
        code, method = extract_python_code(raw)
        if method != exp_method or not code.startswith(exp_prefix):
            failures.append(f"expected ({exp_method}, {exp_prefix!r}) got ({method}, {code[:24]!r})")
    ok = len(failures) == 0
    return {
        "id": "code_extraction",
        "title": "Generated-code extraction",
        "status": "pass" if ok else "fail",
        "evidence": (
            f"All {len(cases)} extraction regression cases passed (CRLF, generic, unclosed, raw, empty)."
            if ok
            else f"Extraction failures: {failures}."
        ),
        "remediation": "Extract fenced ```python blocks before AST validation; handle CRLF and unclosed fences.",
    }


def check_syntax_runtime() -> dict[str, Any]:
    good_ok, good_msg = check_syntax("def add(a: int, b: int) -> int:\n    return a + b\n")
    bad_ok, bad_msg = check_syntax("def broken(:\n    return 1\n")
    empty_ok, _ = check_syntax("   ")
    ok = good_ok and (not bad_ok) and (not empty_ok)
    return {
        "id": "syntax_runtime",
        "title": "Python syntax & runtime checks",
        "status": "pass" if ok else "fail",
        "evidence": (
            f"AST validator accepted valid function ({good_msg}) and rejected broken syntax ({bad_msg}) and empty code."
            if ok
            else f"Unexpected AST validator behavior: good={good_ok}, bad={bad_ok}, empty={empty_ok}."
        ),
        "remediation": "Always run ast.parse() and record exact exception classes instead of collapsing failures to 0%.",
    }


def verify_harness_with_canonical(tasks_path: Path, timeout_s: int = 5) -> tuple[dict[str, Any], dict[str, Any]]:
    if not tasks_path.exists():
        summary = {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "all_canonical_passed": False,
            "sandbox_mode": "unavailable",
            "results": [],
        }
        check = {
            "id": "unit_test_harness",
            "title": "Unit-test harness integrity",
            "status": "fail",
            "evidence": f"Benchmark tasks file not found: {tasks_path}.",
            "remediation": "Restore eval/tasks.jsonl before running benchmark diagnostics.",
        }
        return summary, check

    rows = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    sandbox_modes: set[str] = set()
    for row in rows:
        ok, err_type, msg, mode = run_task_tests(
            row["canonical_solution"],
            row["tests"],
            timeout_s=timeout_s,
            trusted_canonical=True,
        )
        sandbox_modes.add(mode)
        results.append(
            {
                "task_id": row["task_id"],
                "passed": ok,
                "error_type": err_type,
                "message": msg,
            }
        )

    passed = sum(1 for r in results if r["passed"])
    failed = len(results) - passed
    all_passed = len(results) > 0 and failed == 0
    mode_used = "docker" if sandbox_modes == {"docker"} else (
        "restricted_host_canonical_only" if "restricted_host_canonical_only" in sandbox_modes else "unavailable"
    )
    summary = {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "all_canonical_passed": all_passed,
        "sandbox_mode": mode_used,
        "results": results,
    }
    check = {
        "id": "unit_test_harness",
        "title": "Unit-test harness integrity",
        "status": "pass" if all_passed else "fail",
        "evidence": f"Canonical solutions scored {passed}/{len(results)} using sandbox_mode={mode_used}.",
        "remediation": "Verify function names, return values, and test assertions in eval/tasks.jsonl.",
    }
    return summary, check


def check_model_adapter_loading(base_model_id: str, adapter_path: Path) -> dict[str, Any]:
    cfg_path = adapter_path / "adapter_config.json"
    if not cfg_path.exists():
        return {
            "id": "model_adapter_loading",
            "title": "Model loading & adapter compatibility",
            "status": "pending",
            "evidence": (
                f"No adapter_config.json found at {adapter_path}. "
                "Provide your existing protected adapter directory (read-only) or verify compatibility before retraining."
            ),
            "remediation": "Confirm base_model_name_or_path matches Qwen/Qwen2.5-Coder-0.5B-Instruct and LoRA target_modules match.",
        }

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "id": "model_adapter_loading",
            "title": "Model loading & adapter compatibility",
            "status": "fail",
            "evidence": f"Malformed adapter_config.json at {cfg_path}: {exc}.",
            "remediation": "Inspect or restore a valid read-only copy of adapter_config.json.",
        }

    base = cfg.get("base_model_name_or_path")
    matches = base == base_model_id
    return {
        "id": "model_adapter_loading",
        "title": "Model loading & adapter compatibility",
        "status": "pass" if matches else "issue",
        "evidence": (
            f"adapter_config.json base_model_name_or_path={base!r}, "
            f"peft_type={cfg.get('peft_type')!r}, r={cfg.get('r')!r}, lora_alpha={cfg.get('lora_alpha')!r}."
        ),
        "remediation": f"Ensure adapter base model matches '{base_model_id}' and use float16 on T4/P100 GPUs.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified 6-point benchmark diagnostic (schema v1.0.0).")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL_ID)
    parser.add_argument("--tasks", default="eval/tasks.jsonl")
    parser.add_argument("--dataset", default="data/processed/train.jsonl")
    parser.add_argument("--dataset-version", default="dataset-v1.0.0")
    parser.add_argument("--existing-adapter-id", default=PROTECTED_ADAPTER_ID)
    parser.add_argument("--existing-adapter-path", default="artifacts/sardhan-lora-v0-protected")
    parser.add_argument("--benchmark-version", default=BENCHMARK_VERSION)
    parser.add_argument("--timeout", type=int, default=5)
    parser.add_argument("--out", default="reports/diagnostic_report.json")
    parser.add_argument(
        "--check-harness-only",
        action="store_true",
        help="Exit 0 if canonical harness passes 100% (used by CI without trained dataset/adapter).",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    ds_fp = sha256_file(dataset_path)

    canonical_summary, harness_check = verify_harness_with_canonical(Path(args.tasks), timeout_s=args.timeout)

    checks = [
        check_dataset_format(dataset_path),
        check_prompt_construction(),
        check_code_extraction(),
        check_syntax_runtime(),
        harness_check,
        check_model_adapter_loading(args.base_model, Path(args.existing_adapter_path)),
    ]

    all_six_pass = all(c["status"] == "pass" and bool(c["evidence"].strip()) for c in checks)
    valid_fp = ds_fp != "MISSING_DATASET"
    overall_pass = all_six_pass and canonical_summary["all_canonical_passed"] and valid_fp

    report = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "base_model_id": args.base_model,
        "dataset_fingerprint": ds_fp,
        "dataset_version": args.dataset_version,
        "protected_adapter_id": args.existing_adapter_id,
        "benchmark_version": args.benchmark_version,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "overall_status": "PASS" if overall_pass else "FAIL",
        "canonical_harness": canonical_summary,
        "checks": checks,
    }

    schema_ok, schema_errors = validate_diagnostic_report(report)
    if not schema_ok:
        raise SystemExit(f"INTERNAL ERROR: Generated report failed schema validation: {schema_errors}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not canonical_summary["all_canonical_passed"]:
        raise SystemExit("FAILED: Canonical unit-test harness did not score 100%.")
    if not args.check_harness_only and not overall_pass:
        raise SystemExit("DIAGNOSTIC INCOMPLETE/FAIL: Resolve pending/issue/fail checks before retraining.")


if __name__ == "__main__":
    main()
