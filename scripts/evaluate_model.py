#!/usr/bin/env python3
"""
Sardhan AI Factory — Reproducible benchmark evaluator for base model vs LoRA adapter.

Enforces identical prompts, timeout limits, sandbox mode, benchmark_version,
and dataset_version across runs. Never fabricates scores — a 0% result stays 0%.
Distinguishes clearly between:
  - HEALTHY harness + failed model (MODEL_FAILED)
  - BROKEN_HARNESS (canonical self-test failed)
  - SANDBOX_UNAVAILABLE (untrusted code execution refused safely)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from diagnose_benchmark import SYSTEM_PROMPT, extract_python_code, verify_harness_with_canonical
from diagnostic_schema import BENCHMARK_VERSION
from sandbox_runner import run_task_tests


def build_report_metrics(
    *,
    base_model: str,
    adapter_path: str | None,
    benchmark_version: str,
    dataset_version: str,
    timeout_s: int,
    sandbox_mode: str,
    harness_status: str,
    results: list[dict],
) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    syntax_errors = sum(1 for r in results if r["error_type"] == "syntax_error")
    runtime_errors = sum(1 for r in results if r["error_type"] in ("runtime_error", "assertion_error"))
    timeout_errors = sum(1 for r in results if r["error_type"] == "timeout")
    extraction_errors = sum(1 for r in results if r["error_type"] in ("extraction_error", "empty_output"))
    sandbox_blocked = sum(1 for r in results if r["error_type"] == "sandbox_unavailable")
    gen_times = [r["generation_time_s"] for r in results if isinstance(r.get("generation_time_s"), (int, float))]
    avg_gen_time = round(sum(gen_times) / len(gen_times), 3) if gen_times else None

    if harness_status == "BROKEN_HARNESS":
        outcome = "BROKEN_HARNESS"
    elif sandbox_blocked == total and total > 0:
        outcome = "SANDBOX_UNAVAILABLE"
    elif passed == 0:
        outcome = "MODEL_FAILED"
    else:
        outcome = "COMPLETED"

    return {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "base_model": base_model,
        "adapter_path": adapter_path,
        "benchmark_version": benchmark_version,
        "dataset_version": dataset_version,
        "timeout_s": timeout_s,
        "sandbox_mode": sandbox_mode,
        "harness_status": harness_status,
        "outcome": outcome,
        "total_tasks": total,
        "passed_tasks": passed,
        "failed_tasks": failed,
        "pass_at_1": round((passed / total) * 100, 2) if total > 0 else 0.0,
        "syntax_errors": syntax_errors,
        "runtime_errors": runtime_errors,
        "timeout_errors": timeout_errors,
        "extraction_errors": extraction_errors,
        "sandbox_blocked": sandbox_blocked,
        "avg_generation_time_s": avg_gen_time,
        "tasks": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base model or LoRA adapter safely.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--adapter", default="", help="Optional LoRA adapter path or HF repo ID.")
    parser.add_argument("--tasks", default="eval/tasks.jsonl")
    parser.add_argument("--benchmark-version", default=BENCHMARK_VERSION)
    parser.add_argument("--dataset-version", default="dataset-v1.0.0")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--timeout", type=int, default=5)
    parser.add_argument("--memory-mb", type=int, default=256)
    parser.add_argument(
        "--allow-restricted-host-exec",
        action="store_true",
        help="Explicit opt-in ONLY in a throwaway container when Docker is unavailable.",
    )
    parser.add_argument("--out", required=True, help="Output JSON report path")
    args = parser.parse_args()

    tasks_path = Path(args.tasks)
    canonical_summary, _ = verify_harness_with_canonical(tasks_path, timeout_s=args.timeout)
    harness_status = "HEALTHY" if canonical_summary["all_canonical_passed"] else "BROKEN_HARNESS"
    if harness_status == "BROKEN_HARNESS":
        print("WARNING: Canonical harness self-test failed! Results may reflect a broken harness.")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=False,
    )
    if args.adapter:
        print(f"Loading LoRA adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    results = []
    sandbox_modes_used: set[str] = set()

    for row in rows:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_time_s = round(time.perf_counter() - t0, 3)
        gen_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        extracted, method = extract_python_code(raw_text)

        if not extracted.strip():
            passed, err_type, msg, mode = False, "empty_output", "Model generated empty text.", "not_run"
        else:
            passed, err_type, msg, mode = run_task_tests(
                extracted,
                row["tests"],
                timeout_s=args.timeout,
                memory_mb=args.memory_mb,
                trusted_canonical=False,
                allow_restricted_host_exec=args.allow_restricted_host_exec,
            )
        sandbox_modes_used.add(mode)
        results.append(
            {
                "task_id": row["task_id"],
                "passed": passed,
                "error_type": err_type,
                "message": msg,
                "extraction_method": method,
                "generation_time_s": gen_time_s,
                "extracted_code": extracted,
            }
        )
        print(f"[{row['task_id']}] {'PASS' if passed else 'FAIL'} ({err_type}, {gen_time_s}s) — {msg}")

    sandbox_summary = (
        "docker"
        if "docker" in sandbox_modes_used
        else "restricted_host_opt_in"
        if "restricted_host_canonical_only" in sandbox_modes_used
        else "unavailable"
    )
    if sandbox_summary == "unavailable" and harness_status == "HEALTHY":
        harness_status = "SANDBOX_UNAVAILABLE"

    report = build_report_metrics(
        base_model=args.base_model,
        adapter_path=args.adapter or None,
        benchmark_version=args.benchmark_version,
        dataset_version=args.dataset_version,
        timeout_s=args.timeout,
        sandbox_mode=sandbox_summary,
        harness_status=harness_status,
        results=results,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSaved report to {out_path} — Pass@1: {report['pass_at_1']}% "
        f"({report['passed_tasks']}/{report['total_tasks']}) · harness={harness_status}"
    )


if __name__ == "__main__":
    main()
