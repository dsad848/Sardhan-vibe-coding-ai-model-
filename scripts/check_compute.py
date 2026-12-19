#!/usr/bin/env python3
"""
Sardhan AI Factory — Honest compute environment verifier.
Run this inside an actual free GPU session (e.g., Kaggle Free Tier notebook)
to produce reports/compute_report.json for import into the dashboard.
Never claims GPU availability unless torch.cuda.is_available() actually returns True.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify actual compute hardware and CUDA compatibility.")
    parser.add_argument("--provider-name", default="Unspecified environment")
    parser.add_argument("--min-vram-gb", type=float, default=6.0)
    parser.add_argument("--min-disk-gb", type=float, default=8.0)
    parser.add_argument("--out", default="reports/compute_report.json")
    args = parser.parse_args()

    cuda_available = False
    gpu_name = None
    vram_gb = None
    bf16_supported = False
    torch_version = None
    notes = []

    try:
        import torch  # type: ignore

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        else:
            notes.append("PyTorch installed, but torch.cuda.is_available() is False.")
    except ImportError:
        notes.append("PyTorch is not installed in this environment.")

    usage = shutil.disk_usage(Path.cwd())
    free_disk_gb = round(usage.free / (1024**3), 2)
    if free_disk_gb < args.min_disk_gb:
        notes.append(f"Low free disk space ({free_disk_gb} GB < {args.min_disk_gb} GB recommended).")

    training_compatible = bool(
        cuda_available
        and vram_gb is not None
        and vram_gb >= args.min_vram_gb
        and free_disk_gb >= args.min_disk_gb
    )
    if not training_compatible and not notes:
        notes.append("Hardware does not meet minimum free GPU/VRAM/disk requirements for LoRA training.")

    report = {
        "schema_version": "1.0.0",
        "checked_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "provider_name": args.provider_name,
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_supported,
        "free_disk_gb": free_disk_gb,
        "training_compatible": training_compatible,
        "notes": " ".join(notes) if notes else "Verified CUDA GPU session meets minimum LoRA requirements.",
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
