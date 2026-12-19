# Android Browser & Termux Setup Guide

Manage Sardhan AI Factory directly from an Android phone with **no Google Colab**, **no paid APIs**, and **no paid GPU**.

## 1. Browser Workbench (Chrome / Firefox on Android)
1. Open the deployed Sardhan AI Factory web app.
2. All navigation tabs sit in the bottom thumb zone (`Home`, `Diagnose`, `Dataset`, `Train`, `More`).
3. Clean, deduplicate, and split your dataset locally inside your browser — files never leave your device.
4. Tap **Export** in the top bar to download the complete GitHub-ready `sardhan-ai-factory.zip`.

## 2. Offline Validation on Android (Termux)
Install **Termux** from F-Droid (do not use the outdated Play Store build):
```bash
pkg update && pkg upgrade -y
pkg install -y python git unzip
pip install -r requirements-dev.txt

python3 -m py_compile app.py scripts/*.py tests/*.py
python3 tests/test_pipeline.py
python3 tests/test_diagnostic_gate.py
python3 tests/test_security.py
python3 scripts/diagnose_benchmark.py --check-harness-only
```

## 3. Running Free GPU Training (When Eligible)
A phone browser probe checks browser capabilities only — it is **not** a CUDA GPU.
1. Open a legitimate free GPU notebook session (e.g., Kaggle Notebooks Free Tier in Chrome Desktop Mode) and confirm your remaining weekly quota with no billing card attached.
2. Run `python3 scripts/check_compute.py --provider-name "Kaggle Free Tier"` and import `reports/compute_report.json` into the dashboard.
3. Upload your prepared `data/processed/train.jsonl` and `val.jsonl`, then run `python3 scripts/diagnose_benchmark.py`.
4. Only after `overall_status` is `"PASS"` for all 6 checks, run:
   ```bash
   python3 scripts/train_lora.py --dry-run
   python3 scripts/train_lora.py
   ```
5. Download `trainer_state.json`, `run_manifest.json`, and evaluation JSON reports to inspect verified loss curves and Pass@1 deltas in the dashboard.
