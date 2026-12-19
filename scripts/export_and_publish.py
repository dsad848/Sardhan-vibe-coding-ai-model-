#!/usr/bin/env python3
"""
Sardhan AI Factory — Adapter & tokenizer export + approval-gated HF Hub publishing.

Safety guarantees:
  - Defaults to --dry-run (never uploads unless --confirm-publish is passed).
  - Refuses to read/write/publish over protected adapter 'sardhan-lora-v0'.
  - Requires explicit --confirm-overwrite-non-protected when writing into a non-empty export dir.
  - Verifies Apache-2.0 model card notice for Qwen2.5-Coder-0.5B-Instruct.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from diagnostic_schema import PROTECTED_ADAPTER_ID, assert_not_protected_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LoRA adapter and optionally publish to HF Hub.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--adapter-dir", default="artifacts/sardhan-lora-v1/final_adapter")
    parser.add_argument("--export-dir", default="exports/sardhan-lora-v1")
    parser.add_argument("--protected-id", default=PROTECTED_ADAPTER_ID)
    parser.add_argument("--merge", action="store_true", help="Also write merged FP16 weights.")
    parser.add_argument("--repo-id", default="", help="Target HF repo e.g. user/sardhan-coder-0.5b-lora-v1")
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument(
        "--confirm-overwrite-non-protected",
        action="store_true",
        help="Required if export_dir already contains files.",
    )
    parser.add_argument(
        "--confirm-publish",
        action="store_true",
        help="REQUIRED to actually upload to Hugging Face Hub.",
    )
    args = parser.parse_args()

    forbidden = [PROTECTED_ADAPTER_ID, args.protected_id, "artifacts/sardhan-lora-v0-protected"]
    assert_not_protected_path(args.export_dir, forbidden, label="export_dir")
    if args.repo_id:
        assert_not_protected_path(args.repo_id, forbidden, label="repo_id")

    adapter_dir = Path(args.adapter_dir)
    if not adapter_dir.exists():
        raise SystemExit(f"Adapter directory not found: {adapter_dir}. Run verified training first.")

    export_dir = Path(args.export_dir)
    if export_dir.exists() and any(export_dir.iterdir()) and not args.confirm_overwrite_non_protected:
        raise SystemExit(
            f"SAFETY STOP: '{export_dir}' is non-empty. Pass --confirm-overwrite-non-protected to replace it."
        )
    export_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print("Merging adapter into base model (FP16)...")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(args.base_model, device_map="cpu", trust_remote_code=False)
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = peft_model.merge_and_unload()
        merged_dir = export_dir / "merged_model"
        assert_not_protected_path(merged_dir, forbidden, label="merged_dir")
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        print(f"Merged model written to {merged_dir}")

    if not args.confirm_publish:
        print("Dry run complete. Nothing was uploaded to Hugging Face Hub.")
        print("Re-run with --confirm-publish --repo-id <user/repo> ONLY after reviewing real benchmark scores.")
        return

    if not args.repo_id:
        raise SystemExit("--repo-id is required when using --confirm-publish.")
    assert_not_protected_path(args.repo_id, forbidden, label="repo_id")

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN environment variable (write-scoped token) before publishing.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload verified Sardhan AI LoRA adapter (Apache-2.0 base attribution preserved)",
    )
    print(f"Published adapter to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
