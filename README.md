# Sardhan AI Factory

Browser-based workbench and reproducible Python/PyTorch/PEFT/TRL repository for fine-tuning **Sardhan AI** on top of `Qwen/Qwen2.5-Coder-0.5B-Instruct` (Apache-2.0) — usable from desktop or Android browsers with **no Google Colab**, **no paid APIs**, and **no paid GPUs**.

## Strict Engineering Guarantees
- **Initial base model:** `Qwen/Qwen2.5-Coder-0.5B-Instruct` (Apache-2.0).
- **Protected existing adapter:** `sardhan-lora-v0` (`artifacts/sardhan-lora-v0-protected`) — permanently read-only and guarded across frontend, project generator, training script, checkpoint recovery, and export script.
- **Strict 6-point diagnostic gate (schema `1.0.0`):** Retraining stays locked until all 6 checks have status `pass` with non-empty evidence, zero unresolved issues remain, canonical harness passes 100%, and model/dataset/adapter/benchmark identities match.
- **Hardened benchmark execution:** Docker isolation (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--user 65534:65534`, memory/CPU/PID limits) is preferred; untrusted model code execution is **disabled by default** when Docker is unavailable.
- **Honest reporting:** No fabricated GPU availability, loss curves, Pass@1 scores, or training claims. A `0%` result stays `0%`.

## Repository Layout
```
├── src/                               # React + TypeScript + Vite workbench
├── schemas/diagnostic_report.schema.json
├── configs/lora_config.yaml           # LoRA config & strict safety gates
├── scripts/
│   ├── diagnostic_schema.py           # Unified schema v1.0.0 validator & path guard
│   ├── sandbox_runner.py              # Hardened Docker / restricted-host runner
│   ├── prepare_dataset.py             # CSV/JSON/JSONL cleaner, dedup, ChatML, SHA-256
│   ├── diagnose_benchmark.py          # 6-point diagnostic producing v1.0.0 report
│   ├── check_compute.py               # Honest CUDA/VRAM/disk verifier
│   ├── train_lora.py                  # Strict-gated PEFT/TRL training pipeline
│   ├── evaluate_model.py              # Reproducible base vs adapter Pass@1 evaluator
│   └── export_and_publish.py          # Dry-run default, approval-gated Hub uploader
├── eval/tasks.jsonl                   # Canonical Python unit-test benchmark suite
├── tests/
│   ├── test_pipeline.py               # Escaping, JSONL, extraction, protected guards
│   ├── test_diagnostic_gate.py        # Strict gate & schema v1.0.0 tests
│   ├── test_security.py               # Sandbox refusal, env scrubbing, timeout kill
│   └── test_frontend_regression.ts    # Generator escaping & ZIP extraction validation
├── docs/
│   ├── ANDROID_SETUP.md
│   ├── FREE_COMPUTE_GUIDE.md
│   ├── DIAGNOSTIC_SCHEMA.md
│   └── SECURITY.md
├── app.py                             # Mobile-friendly Gradio chat UI
├── requirements.txt                   # Pinned ML dependencies
├── requirements-dev.txt               # Lightweight CI/Termux dependencies
└── .github/workflows/ci.yml           # Free CPU-only GitHub Actions CI
```

## Quick Validation (No GPU Needed)
```bash
npm ci
npm run lint
npm run build
npm test

pip install -r requirements-dev.txt
python3 -m py_compile app.py scripts/*.py tests/*.py
python3 tests/test_pipeline.py
python3 tests/test_diagnostic_gate.py
python3 tests/test_security.py
python3 scripts/diagnose_benchmark.py --check-harness-only
```

## Training Workflow (Verified Free CUDA Only)
```bash
pip install -r requirements.txt
python3 scripts/check_compute.py --provider-name "Kaggle Free Tier"
python3 scripts/prepare_dataset.py --input data/raw/dataset.jsonl --out-dir data/processed
python3 scripts/diagnose_benchmark.py
python3 scripts/train_lora.py --dry-run
python3 scripts/train_lora.py
```

## Licensing & Attribution
- Repository code: Apache-2.0 (`LICENSE`).
- Base model: `Qwen/Qwen2.5-Coder-0.5B-Instruct` (Apache-2.0). Verify dataset licenses before publishing any fine-tuned weights.
