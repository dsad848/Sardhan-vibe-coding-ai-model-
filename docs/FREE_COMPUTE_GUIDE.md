# Free Compute Limitations & Eligibility Policy

Sardhan AI Factory enforces **zero paid APIs, zero paid cloud GPUs, and no Google Colab**.

## Four Separate Status Levels
1. **Device capability detection:** Browser hints (`navigator.hardwareConcurrency`, `navigator.deviceMemory`, `navigator.gpu`). Does **not** prove CUDA training readiness.
2. **Provider information:** Static catalog of free tiers. A provider advertising a free tier is **not** marked available.
3. **Verified free GPU availability:** Shown as verified **only** after you run `python3 scripts/check_compute.py` inside a live session and import `reports/compute_report.json` showing `cuda_available: true` and `training_compatible: true`.
4. **Actual training execution:** Shown **only** after importing real `trainer_state.json` / `run_manifest.json` outputs.

## Provider Summary
| Provider | Hardware | Typical Free Limits | LoRA Training | Gradio Inference |
| --- | --- | --- | --- | --- |
| Kaggle Notebooks Free | T4 x2 / P100 (16 GB) | Check account quota (~30h/wk, phone verification) | Suitable if quota active | Yes |
| Hugging Face ZeroGPU | Shared dynamic slice | Short daily slice quota; not for long training | **Not suitable** | Suitable |
| Hugging Face Free CPU | 2 vCPU, 16 GB RAM | Free (sleeps when idle) | Not practical | Slow / OK |
| Lightning AI Free Studio | CPU + limited monthly allowance | Verify balance before starting | Limited | Yes |
| Local Android Termux | ARM CPU only | Offline unlimited | No (prep/tests only) | Quantized only |

When no compatible free GPU is available, prepare the dataset, configs, diagnostic report, and repository ZIP honestly without claiming training ran.
