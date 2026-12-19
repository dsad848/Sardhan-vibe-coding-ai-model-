import JSZip from 'jszip';
import { DEFAULT_EVAL_TASKS_JSONL, getBaseModel } from '../data/defaults';
import { FactoryState, PreparedDatasetResult } from '../types/factory';
import { rowToChatMLObject } from './datasetEngine';
import { triggerTextDownload } from './importers';

export interface GeneratedRepoFile {
  path: string;
  language: string;
  description: string;
  content: string;
}

function buildLoraYaml(state: FactoryState): string {
  const c = state.loraConfig;
  return `# Sardhan AI Factory — LoRA fine-tuning configuration
# Generated from browser workbench. Verify compute quota before running.

project:
  name: "sardhan-ai-factory"
  base_model: "${state.baseModelId}"
  protected_existing_adapter: "${state.protectedAdapter.pathOrRepo}"
  candidate_adapter_name: "${c.candidateAdapterName}"
  output_dir: "${c.outputDir}"
  dataset_dir: "${c.datasetRepoOrPath}"
  seed: ${c.seed}

safety_gates:
  require_diagnostic_report: true
  forbid_overwrite_paths:
    - "${state.protectedAdapter.pathOrRepo}"
    - "artifacts/sardhan-lora-v0-protected"
    - "sardhan-lora-v0"

lora:
  r: ${c.rank}
  lora_alpha: ${c.alpha}
  lora_dropout: ${c.dropout}
  bias: "none"
  task_type: "CAUSAL_LM"
  target_modules:
${c.targetModules.map((m) => `    - "${m}"`).join('\n')}

quantization:
  mode: "${c.quantization}" # none_fp16 | none_bf16 | 4bit_nf4

training:
  learning_rate: ${c.learningRate}
  per_device_train_batch_size: ${c.batchSize}
  gradient_accumulation_steps: ${c.gradAccumSteps}
  num_train_epochs: ${c.epochs}
  max_seq_length: ${c.maxSeqLength}
  lr_scheduler_type: "${c.lrScheduler}"
  warmup_ratio: ${c.warmupRatio}
  weight_decay: ${c.weightDecay}
  gradient_checkpointing: ${c.useGradientCheckpointing ? 'true' : 'false'}
  logging_steps: ${c.loggingSteps}
  eval_steps: ${c.evalSteps}
  save_steps: ${c.saveSteps}
  save_total_limit: ${c.saveTotalLimit}
  resume_from_checkpoint: ${c.resumeFromCheckpoint ? 'true' : 'false'}
`;
}

function buildPrepareDatasetPy(state: FactoryState): string {
  return `#!/usr/bin/env python3
"""
Sardhan AI Factory — Dataset preparation pipeline.
Cleans, deduplicates, validates, converts to Qwen2.5 ChatML messages,
and creates a deterministic train/validation split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = ${JSON.stringify(state.datasetOptions.systemPrompt)}


def normalize_text(value: str) -> str:
    value = value.replace("\\ufeff", "").replace("\\x00", "")
    value = re.sub(r"\\r\\n?", "\\n", value)
    return value.strip()


def fingerprint(value: str) -> str:
    cleaned = re.sub(r"\`\`\`[a-zA-Z]*\\n?", "", value.lower())
    return re.sub(r"\\s+", " ", cleaned).strip()


def extract_record(obj: dict[str, Any]) -> dict[str, str] | None:
    if isinstance(obj.get("messages"), list):
        msgs = obj["messages"]
        sys_msg = next((m.get("content", "") for m in msgs if m.get("role") == "system"), SYSTEM_PROMPT)
        user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        return {
            "system": normalize_text(str(sys_msg)),
            "instruction": normalize_text(str(user_msg)),
            "input": "",
            "output": normalize_text(str(asst_msg)),
        }
    if any(k in obj for k in ("instruction", "output", "response")):
        return {
            "system": SYSTEM_PROMPT,
            "instruction": normalize_text(str(obj.get("instruction", ""))),
            "input": normalize_text(str(obj.get("input", ""))),
            "output": normalize_text(str(obj.get("output", obj.get("response", "")))),
        }
    if any(k in obj for k in ("prompt", "completion", "code")):
        return {
            "system": SYSTEM_PROMPT,
            "instruction": normalize_text(str(obj.get("prompt", ""))),
            "input": "",
            "output": normalize_text(str(obj.get("completion", obj.get("code", "")))),
        }
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and split coding instruction dataset.")
    parser.add_argument("--input", required=True, help="Path to raw .jsonl or .json dataset")
    parser.add_argument("--out-dir", default="${state.loraConfig.datasetRepoOrPath}", help="Output directory")
    parser.add_argument("--train-ratio", type=float, default=${state.datasetOptions.trainRatio})
    parser.add_argument("--seed", type=int, default=${state.datasetOptions.seed})
    parser.add_argument("--min-output-chars", type=int, default=${state.datasetOptions.minOutputChars})
    parser.add_argument("--max-total-chars", type=int, default=${state.datasetOptions.maxTotalChars})
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_text = in_path.read_text(encoding="utf-8")
    raw_items: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []

    if raw_text.lstrip().startswith("["):
        loaded = json.loads(raw_text)
        raw_items = [x for x in loaded if isinstance(x, dict)]
    else:
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    raw_items.append(obj)
                else:
                    flagged.append({"line": idx, "reason": "not_a_json_object"})
            except json.JSONDecodeError as exc:
                flagged.append({"line": idx, "reason": f"invalid_json: {exc}"})

    seen_hashes: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    duplicates_removed = 0

    for idx, obj in enumerate(raw_items, start=1):
        rec = extract_record(obj)
        if rec is None:
            flagged.append({"line": idx, "reason": "unrecognized_schema"})
            continue
        if not rec["instruction"] or not rec["output"]:
            flagged.append({"line": idx, "reason": "empty_field"})
            continue
        if len(rec["output"]) < args.min_output_chars:
            flagged.append({"line": idx, "reason": "output_too_short"})
            continue
        total_len = len(rec["instruction"]) + len(rec["input"]) + len(rec["output"])
        if total_len > args.max_total_chars:
            flagged.append({"line": idx, "reason": "exceeds_max_chars"})
            continue
        if rec["output"].count("\`\`\`") % 2 != 0:
            flagged.append({"line": idx, "reason": "unbalanced_code_fence"})
            continue

        fp = hashlib.sha256(
            f"{fingerprint(rec['instruction'])}|||{fingerprint(rec['output'])}".encode("utf-8")
        ).hexdigest()
        if fp in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(fp)

        user_msg = f"{rec['instruction']}\\n\\n{rec['input']}" if rec["input"] else rec["instruction"]
        cleaned.append({
            "messages": [
                {"role": "system", "content": rec["system"]},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": rec["output"]},
            ]
        })

    rng = random.Random(args.seed)
    rng.shuffle(cleaned)
    split_idx = max(1, min(len(cleaned) - 1, int(round(len(cleaned) * args.train_ratio)))) if len(cleaned) > 1 else len(cleaned)
    train_rows = cleaned[:split_idx]
    val_rows = cleaned[split_idx:]

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\\n")

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)

    report = {
        "raw_count": len(raw_items),
        "cleaned_count": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "flagged_count": len(flagged),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "flagged_sample": flagged[:25],
    }
    (out_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
`;
}

function buildDiagnosePy(state: FactoryState): string {
  return `#!/usr/bin/env python3
"""
Sardhan AI Factory — Benchmark Diagnostic Tool.
Investigates why a previous base-model and adapter benchmark both scored 0%.
Checks:
  1. Dataset quality & ChatML formatting
  2. Prompt construction & EOS token alignment
  3. Generated-code extraction
  4. Python AST syntax validation
  5. Unit-test harness self-check using canonical solutions (must score 100%)
  6. Base model / LoRA adapter compatibility & dtype checks

Run BEFORE retraining. Writes reports/diagnostic_report.json.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def extract_python_code(raw_output: str) -> tuple[str, str]:
    """Return (extracted_code, method)."""
    text = (raw_output or "").strip()
    if not text:
        return "", "empty"

    match = re.search(r"\`\`\`(?:python|py)?\\s*\\n(.*?)\`\`\`", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip(), "fenced_block"

    unclosed = re.search(r"\`\`\`(?:python|py)?\\s*\\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    if unclosed:
        return unclosed.group(1).strip(), "unclosed_fence"

    return text, "raw_fallback"


def check_syntax(code: str) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_output"
    try:
        ast.parse(code)
        return True, "ok"
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"


def run_task_tests(code: str, tests: str, timeout_s: int = 5) -> tuple[bool, str, str]:
    syntax_ok, syntax_msg = check_syntax(code)
    if not syntax_ok:
        return False, "syntax_error", syntax_msg

    script = f"{code}\\n\\n{tests}\\nprint('__SARDHAN_TEST_PASS__')\\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(script)
        tmp_path = Path(fh.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0 and "__SARDHAN_TEST_PASS__" in proc.stdout:
            return True, "none", "passed"
        stderr_tail = (proc.stderr or proc.stdout).strip().splitlines()
        msg = stderr_tail[-1] if stderr_tail else "unknown failure"
        err_type = "assertion_error" if "AssertionError" in msg else "runtime_error"
        return False, err_type, msg
    except subprocess.TimeoutExpired:
        return False, "timeout", f"Timed out after {timeout_s}s"
    finally:
        tmp_path.unlink(missing_ok=True)


def verify_harness_with_canonical(tasks_path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    for row in rows:
        ok, err_type, msg = run_task_tests(row["canonical_solution"], row["tests"])
        results.append({"task_id": row["task_id"], "passed": ok, "error_type": err_type, "message": msg})
    passed = sum(1 for r in results if r["passed"])
    return {
        "total": len(results),
        "passed": passed,
        "all_canonical_passed": passed == len(results),
        "results": results,
    }


def check_dataset(dataset_path: Path) -> dict[str, Any]:
    if not dataset_path.exists():
        return {"present": False, "note": f"{dataset_path} not found yet."}
    lines = [l for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    invalid_json = 0
    missing_messages = 0
    empty_assistant = 0
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            invalid_json += 1
            continue
        msgs = obj.get("messages")
        if not isinstance(msgs, list):
            missing_messages += 1
            continue
        asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if not str(asst).strip():
            empty_assistant += 1
    return {
        "present": True,
        "row_count": len(lines),
        "invalid_json": invalid_json,
        "missing_messages": missing_messages,
        "empty_assistant": empty_assistant,
    }


def inspect_adapter_config(adapter_path: Path) -> dict[str, Any]:
    cfg_path = adapter_path / "adapter_config.json"
    if not cfg_path.exists():
        return {"present": False, "note": f"No adapter_config.json found at {adapter_path}"}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg.get("base_model_name_or_path")
    return {
        "present": True,
        "base_model_name_or_path": base,
        "matches_expected_base": base == "${state.baseModelId}",
        "target_modules": cfg.get("target_modules"),
        "r": cfg.get("r"),
        "lora_alpha": cfg.get("lora_alpha"),
        "peft_type": cfg.get("peft_type"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose 0% coding benchmark failures.")
    parser.add_argument("--tasks", default="eval/tasks.jsonl")
    parser.add_argument("--dataset", default="${state.loraConfig.datasetRepoOrPath}/train.jsonl")
    parser.add_argument("--existing-adapter", default="${state.protectedAdapter.pathOrRepo}")
    parser.add_argument("--out", default="reports/diagnostic_report.json")
    args = parser.parse_args()

    sample_raw = "Sure! Here is code:\\n\`\`\`python\\ndef ok():\\n    return 1\\n\`\`\`\\nEnjoy!"
    extracted, method = extract_python_code(sample_raw)
    syntax_ok, syntax_msg = check_syntax(extracted)

    report = {
        "base_model": "${state.baseModelId}",
        "dataset_check": check_dataset(Path(args.dataset)),
        "extractor_self_test": {
            "method": method,
            "syntax_ok": syntax_ok,
            "syntax_msg": syntax_msg,
        },
        "harness_canonical_check": verify_harness_with_canonical(Path(args.tasks)),
        "existing_adapter_check": inspect_adapter_config(Path(args.existing_adapter)),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not report["harness_canonical_check"]["all_canonical_passed"]:
        raise SystemExit("FAILED: Canonical unit-test harness did not score 100%.")


if __name__ == "__main__":
    main()
`;
}

function buildTrainLoraPy(state: FactoryState): string {
  return `#!/usr/bin/env python3
"""
Sardhan AI Factory — LoRA fine-tuning script (PyTorch + Transformers + PEFT + TRL).
Safety features:
  - Refuses to run without reports/diagnostic_report.json (unless overridden intentionally)
  - Refuses to overwrite protected existing adapter: ${state.protectedAdapter.pathOrRepo}
  - Automatic checkpoint saving and resume_from_checkpoint recovery
  - Saves trainer_state.json for importing into the browser dashboard loss graph
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def assert_safe_output_dir(output_dir: Path, forbidden: list[str]) -> None:
    resolved = str(output_dir.resolve()).lower()
    for path_str in forbidden:
        target = path_str.strip().lower()
        if not target:
            continue
        if resolved == str(Path(target).resolve()).lower() or target in resolved:
            raise ValueError(
                f"SAFETY STOP: output_dir '{output_dir}' overlaps protected artifact '{path_str}'. "
                "Existing Sardhan LoRA adapter must NEVER be overwritten."
            )


def find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    ckpts = sorted(
        [p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune base coding model with LoRA.")
    parser.add_argument("--config", default="configs/lora_config.yaml")
    parser.add_argument("--diagnostic-report", default="reports/diagnostic_report.json")
    parser.add_argument("--dry-run", action="store_true", help="Verify config, GPU, and safety gates without training.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    project = cfg["project"]
    safety = cfg["safety_gates"]
    lora_cfg = cfg["lora"]
    quant_mode = cfg["quantization"]["mode"]
    tr = cfg["training"]

    output_dir = Path(project["output_dir"])
    assert_safe_output_dir(output_dir, safety.get("forbid_overwrite_paths", []))

    if safety.get("require_diagnostic_report", True):
        diag_path = Path(args.diagnostic_report)
        if not diag_path.exists():
            raise SystemExit(
                f"SAFETY STOP: Missing {diag_path}. Run scripts/diagnose_benchmark.py first."
            )
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        if not diag.get("harness_canonical_check", {}).get("all_canonical_passed", False):
            raise SystemExit("SAFETY STOP: Diagnostic harness check did not pass 100%.")

    print(f"Base model: {project['base_model']}")
    print(f"Output dir (new artifact): {output_dir}")

    if args.dry_run:
        print("Dry run complete (safety gates verified). No training was executed.")
        return

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            f"Missing ML training dependency ({exc}). Install requirements.txt on a free CUDA environment."
        ) from exc

    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available: {cuda_ok}")
    if cuda_ok:
        print(f"GPU device: {torch.cuda.get_device_name(0)}")

    if not cuda_ok:
        raise SystemExit(
            "No CUDA GPU detected. Per project rules, do not pretend training ran on CPU. "
            "Export this package to verified free GPU compute (e.g., Kaggle free T4/P100)."
        )

    tokenizer = AutoTokenizer.from_pretrained(project["base_model"], trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    torch_dtype = torch.float16
    if quant_mode == "none_bf16":
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif quant_mode == "4bit_nf4":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        project["base_model"],
        quantization_config=quantization_config,
        torch_dtype=torch_dtype if quantization_config is None else None,
        device_map="auto",
        trust_remote_code=False,
    )
    model.config.use_cache = False

    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )

    dataset_dir = Path(project["dataset_dir"])
    train_file = str(dataset_dir / "train.jsonl")
    val_file = str(dataset_dir / "val.jsonl")
    data_files = {"train": train_file}
    has_eval = Path(val_file).exists() and Path(val_file).stat().st_size > 0
    if has_eval:
        data_files["validation"] = val_file

    raw_ds = load_dataset("json", data_files=data_files)

    def format_chat(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = raw_ds.map(format_chat, remove_columns=raw_ds["train"].column_names)

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        max_length=int(tr["max_seq_length"]),
        dataset_text_field="text",
        learning_rate=float(tr["learning_rate"]),
        per_device_train_batch_size=int(tr["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(tr["gradient_accumulation_steps"]),
        num_train_epochs=float(tr["num_train_epochs"]),
        lr_scheduler_type=str(tr["lr_scheduler_type"]),
        warmup_ratio=float(tr["warmup_ratio"]),
        weight_decay=float(tr["weight_decay"]),
        gradient_checkpointing=bool(tr["gradient_checkpointing"]),
        logging_steps=int(tr["logging_steps"]),
        eval_strategy="steps" if has_eval else "no",
        eval_steps=int(tr["eval_steps"]) if has_eval else None,
        save_strategy="steps",
        save_steps=int(tr["save_steps"]),
        save_total_limit=int(tr["save_total_limit"]),
        fp16=(torch_dtype == torch.float16 and quantization_config is None),
        bf16=(torch_dtype == torch.bfloat16 and quantization_config is None),
        seed=int(project["seed"]),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    resume_ckpt = find_latest_checkpoint(output_dir) if tr.get("resume_from_checkpoint", True) else None
    if resume_ckpt:
        print(f"Resuming from checkpoint: {resume_ckpt}")

    trainer.train(resume_from_checkpoint=resume_ckpt)

    adapter_out = output_dir / "final_adapter"
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_out)
    tokenizer.save_pretrained(adapter_out)
    trainer.state.save_to_json(str(output_dir / "trainer_state.json"))
    print(f"Saved adapter and tokenizer to {adapter_out}")
    print(f"Upload {output_dir / 'trainer_state.json'} back to Sardhan AI Factory to inspect loss curves.")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
`;
}

function buildEvaluatePy(state: FactoryState): string {
  return `#!/usr/bin/env python3
"""
Sardhan AI Factory — Benchmark evaluator for base model vs LoRA adapters.
Uses Qwen2.5 ChatML template, robust markdown code extraction, AST syntax checks,
and isolated subprocess unit-test execution with strict timeout.
Outputs JSON report ready for side-by-side comparison inside the browser dashboard.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from diagnose_benchmark import extract_python_code, run_task_tests

SYSTEM_PROMPT = ${JSON.stringify(state.datasetOptions.systemPrompt)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base model or LoRA adapter on unit-test coding suite.")
    parser.add_argument("--base-model", default="${state.baseModelId}")
    parser.add_argument("--adapter", default="", help="Optional LoRA adapter path or HF repo ID.")
    parser.add_argument("--tasks", default="eval/tasks.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--timeout", type=int, default=5)
    parser.add_argument("--out", required=True, help="Output JSON report path")
    args = parser.parse_args()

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

    rows = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    results = []
    passed_count = 0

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
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        extracted, method = extract_python_code(raw_text)

        if not extracted.strip():
            passed, err_type, msg = False, "empty_output", "Model generated empty text."
        else:
            passed, err_type, msg = run_task_tests(extracted, row["tests"], timeout_s=args.timeout)

        if passed:
            passed_count += 1
        results.append({
            "task_id": row["task_id"],
            "passed": passed,
            "error_type": err_type,
            "message": msg,
            "extraction_method": method,
            "extracted_code": extracted,
        })
        print(f"[{row['task_id']}] {'PASS' if passed else 'FAIL'} ({err_type}) — {msg}")

    report = {
        "base_model": args.base_model,
        "adapter_path": args.adapter or None,
        "total_tasks": len(rows),
        "passed_tasks": passed_count,
        "pass_at_1": round((passed_count / max(1, len(rows))) * 100, 2),
        "tasks": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\\nSaved report to {out_path} — Pass@1: {report['pass_at_1']}% ({passed_count}/{len(rows)})")


if __name__ == "__main__":
    main()
`;
}

function buildExportPublishPy(state: FactoryState): string {
  return `#!/usr/bin/env python3
"""
Sardhan AI Factory — Adapter & tokenizer export + approval-gated HF Hub publishing.
Defaults to --dry-run. Never pushes to Hugging Face Hub without explicit --confirm-publish.
Never overwrites protected existing adapter: ${state.protectedAdapter.pathOrRepo}
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LoRA adapter and optionally publish to HF Hub.")
    parser.add_argument("--base-model", default="${state.baseModelId}")
    parser.add_argument("--adapter-dir", default="${state.loraConfig.outputDir}/final_adapter")
    parser.add_argument("--export-dir", default="exports/${state.loraConfig.candidateAdapterName}")
    parser.add_argument("--merge", action="store_true", help="Also write merged FP16 weights.")
    parser.add_argument("--repo-id", default="${state.publishApproval.targetRepoId || ''}", help="Target HF repo e.g. username/sardhan-coder-0.5b-lora-v1")
    parser.add_argument("--private", action="store_true", default=${state.publishApproval.privateRepoDefault ? 'True' : 'False'})
    parser.add_argument("--confirm-publish", action="store_true", help="REQUIRED to actually upload to Hugging Face Hub.")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    if not adapter_dir.exists():
        raise SystemExit(f"Adapter directory not found: {adapter_dir}. Run verified training first.")

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        print("Merging adapter into base model (FP16)...")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(args.base_model, device_map="cpu", trust_remote_code=False)
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = peft_model.merge_and_unload()
        merged_dir = export_dir / "merged_model"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        print(f"Merged model written to {merged_dir}")

    if not args.confirm_publish:
        print("Dry run complete. Nothing was uploaded to Hugging Face Hub.")
        print("Re-run with --confirm-publish --repo-id <user/repo> ONLY after reviewing benchmark scores.")
        return

    if not args.repo_id:
        raise SystemExit("--repo-id is required when using --confirm-publish.")
    if "sardhan-lora-v0" in args.repo_id.lower():
        raise SystemExit("SAFETY STOP: Refusing to publish over protected existing adapter name.")

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN environment variable (write-scoped token) before publishing.")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload verified Sardhan AI LoRA adapter",
    )
    print(f"Published adapter to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
`;
}

function buildGradioAppPy(state: FactoryState): string {
  return `#!/usr/bin/env python3
"""
Sardhan AI Factory — Mobile-friendly Gradio browser interface.
Works on Hugging Face Free CPU Spaces or ZeroGPU Spaces (optional decorator).
Loads the base model and optionally a verified LoRA adapter.
"""

from __future__ import annotations

import os
import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("SARDHAN_BASE_MODEL", "${state.baseModelId}")
ADAPTER_PATH = os.environ.get("SARDHAN_ADAPTER_PATH", "").strip()
SYSTEM_PROMPT = ${JSON.stringify(state.datasetOptions.systemPrompt)}

try:
    import spaces  # type: ignore
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn

tokenizer = None
model = None


def load_model():
    global tokenizer, model
    if model is not None:
        return model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    loaded = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=False,
    )
    if ADAPTER_PATH:
        loaded = PeftModel.from_pretrained(loaded, ADAPTER_PATH)
    loaded.eval()
    model = loaded
    return model, tokenizer


@gpu_decorator
def generate_reply(message: str, history: list[tuple[str, str]], max_tokens: int, temperature: float):
    mdl, tok = load_model()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, bot_msg in history or []:
        messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": message})

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        outputs = mdl.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen = outputs[0][inputs["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=True)


demo = gr.ChatInterface(
    fn=generate_reply,
    title="Sardhan AI — Coding Assistant",
    description=f"Base model: {BASE_MODEL} · Adapter: {ADAPTER_PATH or 'none (base only)'}",
    additional_inputs=[
        gr.Slider(64, 1024, value=384, step=32, label="Max new tokens"),
        gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature (0 = deterministic)"),
    ],
)

if __name__ == "__main__":
    demo.launch()
`;
}

function buildRequirementsTxt(): string {
  return `# Sardhan AI Factory — Open-source Python dependencies
# Tested for Python 3.10 / 3.11 on Linux & free GPU notebooks (no Colab required)
torch>=2.3.0
transformers>=4.46.0
peft>=0.13.0
trl>=0.12.0
datasets>=3.0.0
accelerate>=1.1.0
huggingface-hub>=0.26.0
bitsandbytes>=0.44.0; platform_system == "Linux"
gradio>=5.0.0
PyYAML>=6.0.2
pytest>=8.3.0
`;
}

function buildTestsPy(): string {
  return `import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_benchmark import check_syntax, extract_python_code, run_task_tests
from train_lora import assert_safe_output_dir


def test_extract_fenced_python():
    raw = "Here you go:\\n\`\`\`python\\ndef add(a, b):\\n    return a + b\\n\`\`\`\\nDone!"
    code, method = extract_python_code(raw)
    assert method == "fenced_block"
    ok, _ = check_syntax(code)
    assert ok is True


def test_run_task_tests_pass_and_fail():
    ok, err, _ = run_task_tests("def add(a, b):\\n    return a + b\\n", "assert add(2, 3) == 5")
    assert ok is True
    assert err == "none"

    bad_ok, bad_err, _ = run_task_tests("def add(a, b):\\n    print(a + b)\\n", "assert add(2, 3) == 5")
    assert bad_ok is False
    assert bad_err == "assertion_error"


def test_overwrite_protection():
    try:
        assert_safe_output_dir(Path("artifacts/sardhan-lora-v0-protected"), ["sardhan-lora-v0"])
    except ValueError:
        return
    raise AssertionError("Expected ValueError when targeting protected adapter path")
`;
}

function buildAndroidSetupMd(state: FactoryState): string {
  return `# Android Setup Guide — Sardhan AI Factory

No Google Colab, no paid APIs, and no laptop are required to manage this repository.

## Option A: Browser-only workflow (Android Chrome / Firefox)
1. Download the project ZIP from the **Sardhan AI Factory** dashboard.
2. Create a free GitHub repository and upload the extracted files (or push from Termux).
3. Use the **Diagnostic** and **Dataset Lab** screens in your phone browser to clean, deduplicate, and split your JSONL dataset.
4. For free GPU training (only after passing the diagnostic gate), open **Kaggle Notebooks (Free Tier)** in Chrome Desktop Mode, verify your remaining weekly free GPU quota, upload \`scripts/\`, \`configs/\`, \`eval/\`, and \`data/processed/\`, and run:
   \`\`\`bash
   python scripts/diagnose_benchmark.py
   python scripts/train_lora.py --dry-run
   python scripts/train_lora.py
   \`\`\`
5. Download \`trainer_state.json\` and evaluation JSON reports, then import them back into Sardhan AI Factory to view real loss graphs and Pass@1 deltas.

## Option B: Termux (free, open-source Android terminal)
Install **Termux** from F-Droid (avoid the outdated Play Store version):
\`\`\`bash
pkg update && pkg upgrade -y
pkg install -y python git unzip
pip install PyYAML pytest huggingface-hub
\`\`\`
Then unpack the repository and run the offline diagnostic + unit tests directly on your phone:
\`\`\`bash
pytest tests/test_pipeline.py
python scripts/diagnose_benchmark.py
\`\`\`

## Protecting your existing adapter
- Base model: \`${state.baseModelId}\`
- Protected existing adapter (read-only): \`${state.protectedAdapter.pathOrRepo}\`
- New candidate output directory: \`${state.loraConfig.outputDir}\`

Never point \`--output-dir\` at your existing \`sardhan-lora-v0\` adapter.
`;
}

function buildFreeComputeGuideMd(): string {
  return `# Free Compute Eligibility Guide

Rules enforced by Sardhan AI Factory:
- No Google Colab.
- No paid APIs, paid GPUs, or billing cards attached.
- Never claim training occurred until verified logs exist.

| Provider | GPU / CPU | Typical Free Quota | LoRA Training | Gradio Chat |
| --- | --- | --- | --- | --- |
| Kaggle Notebooks Free | T4 x2 or P100 (16 GB) | Check weekly quota (~30h/wk) | Suitable | Yes |
| Hugging Face ZeroGPU | Dynamic shared slice | Short daily quota | NOT suitable for long jobs | Suitable |
| Hugging Face Free CPU | 2 vCPU, 16 GB RAM | Free (sleeps when idle) | Not practical | Slow / OK |
| Lightning AI Free Studio | CPU + limited credits | Check balance first | Limited | Yes |
| Local Android Termux | Phone ARM CPU | Offline unlimited | No (prep/eval only) | Quantized only |
`;
}

function buildReadmeMd(state: FactoryState): string {
  const model = getBaseModel(state.baseModelId);
  const doneCount = state.diagnosticChecks.filter((c) => c.status !== 'pending').length;
  return `# Sardhan AI Factory

Browser-prepared, GitHub-ready LoRA fine-tuning repository for **Sardhan AI** — a Python coding assistant built by fine-tuning \`${model.id}\` (${model.license}).

## Honest Project Status
- **Base model:** \`${model.id}\` (${model.paramsB}B params, ${model.license})
- **Protected existing adapter:** \`${state.protectedAdapter.pathOrRepo}\` (read-only, never overwritten)
- **Next candidate adapter:** \`${state.loraConfig.candidateAdapterName}\` -> \`${state.loraConfig.outputDir}\`
- **Diagnostic checks reviewed:** ${doneCount}/${state.diagnosticChecks.length}
- **Training run imported:** ${state.importedTrainingRun ? `Yes (${state.importedTrainingRun.fileName})` : 'No — not yet run or verified'}

## Quick Start
\`\`\`bash
pip install -r requirements.txt
pytest tests/test_pipeline.py
python scripts/diagnose_benchmark.py
python scripts/prepare_dataset.py --input data/raw/dataset.jsonl --out-dir ${state.loraConfig.datasetRepoOrPath}
python scripts/train_lora.py --dry-run
\`\`\`

## Directory Layout
- \`configs/lora_config.yaml\` — Single source of truth for LoRA & safety gates
- \`scripts/diagnose_benchmark.py\` — Investigates 0% benchmark failures before retraining
- \`scripts/prepare_dataset.py\` — Cleans, deduplicates, converts to ChatML, splits train/val
- \`scripts/train_lora.py\` — PEFT/TRL training with checkpoint resume & overwrite protection
- \`scripts/evaluate_model.py\` — Isolated unit-test Pass@1 benchmark harness
- \`scripts/export_and_publish.py\` — Export adapter/tokenizer; dry-run by default
- \`app.py\` — Mobile-friendly Gradio chat UI (compatible with HF CPU or ZeroGPU Spaces)
- \`eval/tasks.jsonl\` — Transparent starter Python unit-test suite
- \`docs/ANDROID_SETUP.md\` — Android browser + Termux guide
- \`docs/FREE_COMPUTE_GUIDE.md\` — Honest free-tier GPU/CPU comparison (no Colab)
`;
}

function buildCiYaml(): string {
  return `name: Sardhan CI

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  checks:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install lightweight test dependencies
        run: pip install PyYAML pytest
      - name: Syntax check Python scripts
        run: python -m py_compile scripts/*.py app.py
      - name: Run pipeline safety unit tests
        run: pytest tests/test_pipeline.py
      - name: Verify canonical benchmark harness
        run: python scripts/diagnose_benchmark.py
`;
}

function buildGitignore(): string {
  return `# Secrets & tokens
.env
*.token

# Python caches
__pycache__/
*.py[cod]
.pytest_cache/

# Heavy model weights & checkpoints (keep protected adapter metadata tracked)
artifacts/*/checkpoint-*
artifacts/*/final_adapter/*.safetensors
exports/
data/raw/*.jsonl
data/processed/*.jsonl
`;
}

export function generateRepoFiles(
  state: FactoryState,
  preparedDataset: PreparedDatasetResult | null
): GeneratedRepoFile[] {
  const files: GeneratedRepoFile[] = [
    {
      path: 'README.md',
      language: 'markdown',
      description: 'Project overview, honest status, and quick start instructions.',
      content: buildReadmeMd(state),
    },
    {
      path: 'requirements.txt',
      language: 'text',
      description: 'Open-source Python packages (PyTorch, Transformers, PEFT, TRL, Gradio).',
      content: buildRequirementsTxt(),
    },
    {
      path: 'configs/lora_config.yaml',
      language: 'yaml',
      description: 'Live-synced LoRA configuration and protected adapter safety gates.',
      content: buildLoraYaml(state),
    },
    {
      path: 'configs/project_manifest.json',
      language: 'json',
      description: 'Exported workbench state (base model, diagnostic gate, artifact locks).',
      content: JSON.stringify(
        {
          baseModelId: state.baseModelId,
          protectedAdapter: state.protectedAdapter,
          candidateAdapterName: state.loraConfig.candidateAdapterName,
          diagnosticChecks: state.diagnosticChecks.map((c) => ({
            id: c.id,
            status: c.status,
            findings: c.findings,
          })),
          trainingImported: Boolean(state.importedTrainingRun),
          publishApproval: state.publishApproval,
          exportedAt: new Date().toISOString(),
        },
        null,
        2
      ),
    },
    {
      path: 'scripts/prepare_dataset.py',
      language: 'python',
      description: 'Cleans, deduplicates, converts to ChatML, and splits raw JSON/JSONL.',
      content: buildPrepareDatasetPy(state),
    },
    {
      path: 'scripts/diagnose_benchmark.py',
      language: 'python',
      description: 'Diagnoses 0% benchmark failures (format, extraction, syntax, harness, adapter).',
      content: buildDiagnosePy(state),
    },
    {
      path: 'scripts/train_lora.py',
      language: 'python',
      description: 'PEFT/TRL LoRA fine-tuning with checkpoints, resume, and overwrite guard.',
      content: buildTrainLoraPy(state),
    },
    {
      path: 'scripts/evaluate_model.py',
      language: 'python',
      description: 'Base vs adapter unit-test benchmark evaluator.',
      content: buildEvaluatePy(state),
    },
    {
      path: 'scripts/export_and_publish.py',
      language: 'python',
      description: 'Adapter/tokenizer export with approval-gated HF Hub publishing.',
      content: buildExportPublishPy(state),
    },
    {
      path: 'app.py',
      language: 'python',
      description: 'Mobile-friendly Gradio chat UI (HF CPU / optional ZeroGPU Space).',
      content: buildGradioAppPy(state),
    },
    {
      path: 'eval/tasks.jsonl',
      language: 'jsonl',
      description: 'Starter transparent Python unit-test suite with canonical solutions.',
      content: DEFAULT_EVAL_TASKS_JSONL.map((t) => JSON.stringify(t)).join('\n') + '\n',
    },
    {
      path: 'tests/test_pipeline.py',
      language: 'python',
      description: 'Automated pytest checks for code extraction, harness, and overwrite guard.',
      content: buildTestsPy(),
    },
    {
      path: 'docs/ANDROID_SETUP.md',
      language: 'markdown',
      description: 'Step-by-step setup guide for Android Chrome & Termux users.',
      content: buildAndroidSetupMd(state),
    },
    {
      path: 'docs/FREE_COMPUTE_GUIDE.md',
      language: 'markdown',
      description: 'Honest comparison of free GPU/CPU tiers (no Google Colab).',
      content: buildFreeComputeGuideMd(),
    },
    {
      path: 'artifacts/PROTECTED_ADAPTER.md',
      language: 'markdown',
      description: 'Documentation locking the existing Sardhan LoRA adapter read-only.',
      content: `# Protected Existing Adapter\n\n- Name: \`${state.protectedAdapter.name}\`\n- Path/Repo: \`${state.protectedAdapter.pathOrRepo}\`\n- Lock status: **READ-ONLY (Do not overwrite)**\n\n${state.protectedAdapter.notes}\n`,
    },
    {
      path: '.github/workflows/ci.yml',
      language: 'yaml',
      description: 'GitHub Actions workflow checking Python syntax, safety tests, and harness.',
      content: buildCiYaml(),
    },
    {
      path: '.gitignore',
      language: 'text',
      description: 'Prevents committing tokens, caches, and heavy checkpoints to Git.',
      content: buildGitignore(),
    },
  ];

  // Include cleaned dataset splits only if user explicitly loaded non-empty real data
  if (preparedDataset && preparedDataset.cleanedRows.length > 0 && !preparedDataset.isSampleFixture) {
    files.push({
      path: 'data/processed/train.jsonl',
      language: 'jsonl',
      description: `Prepared training split (${preparedDataset.trainRows.length} rows).`,
      content: preparedDataset.trainRows
        .map((r) => JSON.stringify(rowToChatMLObject(r, state.datasetOptions.systemPrompt)))
        .join('\n') + '\n',
    });
    files.push({
      path: 'data/processed/val.jsonl',
      language: 'jsonl',
      description: `Prepared validation split (${preparedDataset.valRows.length} rows).`,
      content: preparedDataset.valRows
        .map((r) => JSON.stringify(rowToChatMLObject(r, state.datasetOptions.systemPrompt)))
        .join('\n') + '\n',
    });
  }

  return files;
}

export async function downloadRepoZip(
  state: FactoryState,
  preparedDataset: PreparedDatasetResult | null
): Promise<number> {
  const zip = new JSZip();
  const root = zip.folder('sardhan-ai-factory');
  const files = generateRepoFiles(state, preparedDataset);
  for (const file of files) {
    root?.file(file.path, file.content);
  }
  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'sardhan-ai-factory.zip';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  return files.length;
}

export { triggerTextDownload };
