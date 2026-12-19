#!/usr/bin/env python3
"""
Sardhan AI Factory — Dataset preparation pipeline.
Supports JSONL, JSON arrays, and CSV.
Cleans, strips stubs, validates balanced code fences, deduplicates (exact + normalized),
converts to Qwen2.5 ChatML messages, creates a deterministic train/val split,
and records SHA-256 dataset fingerprint + dataset version.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
from pathlib import Path
from typing import Any

from diagnostic_schema import sha256_file

SYSTEM_PROMPT = (
    "You are Sardhan AI, an accurate Python coding assistant. "
    "Return clean, runnable Python code inside a single ```python code block "
    "with no extra explanation unless asked."
)

STUB_RE = re.compile(r"^(todo|fixme|placeholder|not implemented|pass\b)", re.IGNORECASE)
CODE_SIGNAL_RE = re.compile(r"```|\bdef\s+\w+|\bclass\s+\w+|\breturn\b|\bimport\b|\bfor\s+\w+\s+in\b")


def normalize_text(value: str) -> str:
    value = value.replace("\ufeff", "").replace("\x00", "")
    value = re.sub(r"\r\n?", "\n", value)
    return value.strip()


def fingerprint(value: str) -> str:
    cleaned = re.sub(r"```[a-zA-Z]*\n?", "", value.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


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
    parser = argparse.ArgumentParser(description="Clean, validate, fingerprint, and split coding dataset.")
    parser.add_argument("--input", required=True, help="Path to raw .jsonl, .json, or .csv dataset")
    parser.add_argument("--out-dir", default="data/processed", help="Output directory")
    parser.add_argument("--dataset-version", default="dataset-v1.0.0", help="Semantic dataset version label")
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-output-chars", type=int, default=16)
    parser.add_argument("--max-total-chars", type=int, default=12000)
    parser.add_argument("--keep-stubs", action="store_true", help="Do not drop TODO/pass stub outputs.")
    parser.add_argument("--allow-no-code", action="store_true", help="Allow rows without Python/code markers.")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"Input dataset not found: {in_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_text = in_path.read_text(encoding="utf-8")
    raw_items: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []

    stripped = raw_text.lstrip()
    if in_path.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(raw_text))
        raw_items = [dict(row) for row in reader]
    elif stripped.startswith("["):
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
        if not args.keep_stubs:
            unwrapped = re.sub(r"```[a-zA-Z]*\n?", "", rec["output"]).strip()
            if STUB_RE.match(unwrapped):
                flagged.append({"line": idx, "reason": "stub_output"})
                continue
        if not args.allow_no_code and not CODE_SIGNAL_RE.search(rec["output"]):
            flagged.append({"line": idx, "reason": "no_code_signal"})
            continue
        if rec["output"].count("```") % 2 != 0:
            flagged.append({"line": idx, "reason": "unbalanced_code_fence"})
            continue

        fp = hashlib.sha256(
            f"{fingerprint(rec['instruction'])}|||{fingerprint(rec['output'])}".encode("utf-8")
        ).hexdigest()
        if fp in seen_hashes:
            duplicates_removed += 1
            flagged.append({"line": idx, "reason": "duplicate"})
            continue
        seen_hashes.add(fp)

        user_msg = f"{rec['instruction']}\n\n{rec['input']}" if rec["input"] else rec["instruction"]
        cleaned.append(
            {
                "messages": [
                    {"role": "system", "content": rec["system"]},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": rec["output"]},
                ]
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(cleaned)
    split_idx = (
        max(1, min(len(cleaned) - 1, int(round(len(cleaned) * args.train_ratio))))
        if len(cleaned) > 1
        else len(cleaned)
    )
    train_rows = cleaned[:split_idx]
    val_rows = cleaned[split_idx:]

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    train_fp = sha256_file(train_path)
    val_fp = sha256_file(val_path)

    report = {
        "dataset_version": args.dataset_version,
        "train_sha256": train_fp,
        "val_sha256": val_fp,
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
