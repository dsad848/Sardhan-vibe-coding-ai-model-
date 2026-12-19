#!/usr/bin/env python3
"""
Sardhan AI Factory — LoRA fine-tuning pipeline (PyTorch + Transformers + PEFT + TRL).

Hard safety guarantees (cannot be bypassed by frontend state):
  1. Enforces unified diagnostic_report.json schema v1.0.0 with require_pass=True:
       - All 6 diagnostic checks must be status == 'pass' with non-empty evidence
       - overall_status == 'PASS'
       - canonical_harness passed 100%
       - Exact match on base_model_id, protected_adapter_id, benchmark_version,
         dataset_version, and SHA-256 dataset_fingerprint
  2. Never overwrites, modifies, or resumes inside protected adapter 'sardhan-lora-v0'.
  3. Refuses to silently substitute a different model or missing dataset.
  4. Fails cleanly if CUDA is unavailable or environment is incompatible.
  5. Safe checkpoint recovery with trainer_state.json verification.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from diagnostic_schema import (
    BENCHMARK_VERSION,
    assert_not_protected_path,
    load_and_validate_report,
    sha256_file,
)


def assert_safe_output_dir(output_dir: Path, forbidden: list[str]) -> None:
    """Backward-compatible wrapper around symlink-safe protected-adapter guard."""
    assert_not_protected_path(output_dir, forbidden, label="output_dir")


def find_latest_checkpoint(output_dir: Path, forbidden: list[str]) -> str | None:
    if not output_dir.exists():
        return None
    ckpts = sorted(
        [
            p
            for p in output_dir.iterdir()
            if p.is_dir()
            and p.name.startswith("checkpoint-")
            and p.name.split("-")[-1].isdigit()
            and (p / "trainer_state.json").exists()
        ],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not ckpts:
        return None
    latest = ckpts[-1]
    assert_not_protected_path(latest, forbidden, label="resume_from_checkpoint")
    return str(latest)


def validate_training_gate(
    cfg: dict,
    diagnostic_report_path: Path,
) -> tuple[dict, str]:
    """Validate protected paths, dataset presence, and strict diagnostic report gate."""
    project = cfg["project"]
    safety = cfg.get("safety_gates", {})
    forbidden = list(safety.get("forbid_overwrite_paths", []))
    protected_id = str(project.get("protected_existing_adapter_id", "sardhan-lora-v0"))
    if project.get("protected_existing_adapter"):
        forbidden.append(str(project["protected_existing_adapter"]))
    forbidden.append(protected_id)

    base_model = str(project["base_model"])
    output_dir = Path(project["output_dir"])
    dataset_dir = Path(project["dataset_dir"])
    dataset_version = str(project.get("dataset_version", "dataset-v1.0.0"))
    benchmark_version = str(project.get("benchmark_version", BENCHMARK_VERSION))

    assert_not_protected_path(output_dir, forbidden, label="output_dir")
    assert_not_protected_path(output_dir / "final_adapter", forbidden, label="final_adapter")
    assert_not_protected_path(project.get("candidate_adapter_name", ""), forbidden, label="candidate_adapter_name")

    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists() or train_file.stat().st_size == 0:
        raise SystemExit(
            f"SAFETY STOP: Prepared training dataset missing or empty at {train_file}. "
            "Do not silently substitute another dataset."
        )

    train_fp = sha256_file(train_file)

    if not safety.get("require_diagnostic_report", True):
        raise SystemExit(
            "SAFETY STOP: safety_gates.require_diagnostic_report must remain true. "
            "Disabling the diagnostic gate is prohibited."
        )

    report, errors = load_and_validate_report(
        diagnostic_report_path,
        expected_base_model=base_model,
        expected_dataset_fingerprint=train_fp,
        expected_dataset_version=dataset_version,
        expected_protected_adapter_id=protected_id,
        expected_benchmark_version=benchmark_version,
        require_pass=True,
    )
    if errors or report is None:
        formatted = "\n  - ".join(errors)
        raise SystemExit(
            f"SAFETY STOP: Diagnostic gate rejected training:\n  - {formatted}\n"
            "Fix all issues and re-run scripts/diagnose_benchmark.py until overall_status == PASS."
        )

    return report, train_fp


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-Coder-0.5B-Instruct with PEFT LoRA.")
    parser.add_argument("--config", default="configs/lora_config.yaml")
    parser.add_argument("--diagnostic-report", default="reports/diagnostic_report.json")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate protected paths, dataset fingerprint, and strict diagnostic gate without training.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise SystemExit(f"Configuration file not found: {cfg_path}")
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("Missing PyYAML dependency. Run: pip install -r requirements-dev.txt") from exc
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    project = cfg["project"]
    safety = cfg.get("safety_gates", {})
    lora_cfg = cfg["lora"]
    quant_mode = cfg["quantization"]["mode"]
    tr = cfg["training"]
    forbidden = list(safety.get("forbid_overwrite_paths", []))
    if project.get("protected_existing_adapter"):
        forbidden.append(str(project["protected_existing_adapter"]))

    output_dir = Path(project["output_dir"])
    dataset_dir = Path(project["dataset_dir"])

    _, train_fp = validate_training_gate(cfg, Path(args.diagnostic_report))

    print(f"Base model: {project['base_model']}")
    print(f"Dataset SHA-256: {train_fp}")
    print(f"Protected adapter (read-only): {project.get('protected_existing_adapter_id', 'sardhan-lora-v0')}")
    print(f"Output dir (new artifact): {output_dir}")
    print("Diagnostic gate: PASS (all 6 checks + canonical harness + identity match)")

    if args.dry_run:
        print("Dry run complete. No training was executed.")
        return

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            f"Missing ML training dependency ({exc}). Install requirements.txt in a free CUDA environment."
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU detected. Training aborted safely — CPU training is not claimed as GPU execution."
        )

    gpu_name = torch.cuda.get_device_name(0)
    print(f"CUDA GPU verified: {gpu_name} (PyTorch {torch.__version__})")

    tokenizer = AutoTokenizer.from_pretrained(project["base_model"], trust_remote_code=False)
    # Qwen2.5-Coder-0.5B-Instruct ships with distinct pad (<|endoftext|>) and im_end EOS tokens.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = None
    torch_dtype = torch.float16
    if quant_mode == "none_bf16":
        if not torch.cuda.is_bf16_supported():
            raise SystemExit(
                "Requested none_bf16 precision, but this GPU does not support native bfloat16. "
                "Switch quantization.mode to none_fp16 (recommended for T4/P100)."
            )
        torch_dtype = torch.bfloat16
    elif quant_mode == "4bit_nf4":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
    elif quant_mode != "none_fp16":
        raise SystemExit(f"Unsupported quantization mode: {quant_mode}")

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
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )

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
        data_seed=int(project["seed"]),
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

    resume_ckpt = (
        find_latest_checkpoint(output_dir, forbidden)
        if tr.get("resume_from_checkpoint", True)
        else None
    )
    if resume_ckpt:
        print(f"Resuming from checkpoint: {resume_ckpt}")

    trainer.train(resume_from_checkpoint=resume_ckpt)

    adapter_out = output_dir / "final_adapter"
    assert_not_protected_path(adapter_out, forbidden, label="final_adapter")
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_out)
    tokenizer.save_pretrained(adapter_out)
    trainer.state.save_to_json(str(output_dir / "trainer_state.json"))

    manifest = {
        "schema_version": "1.0.0",
        "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "base_model_id": project["base_model"],
        "candidate_adapter_name": project.get("candidate_adapter_name"),
        "protected_adapter_id": project.get("protected_existing_adapter_id", "sardhan-lora-v0"),
        "dataset_version": project.get("dataset_version"),
        "dataset_sha256": train_fp,
        "gpu_name": gpu_name,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "global_step": trainer.state.global_step,
        "resumed_from": resume_ckpt,
        "output_dir": str(output_dir),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved adapter and tokenizer to {adapter_out}")
    print(f"Saved run manifest and trainer_state.json inside {output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
