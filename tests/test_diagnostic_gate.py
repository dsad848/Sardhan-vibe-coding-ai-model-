"""Tests enforcing the unified diagnostic report schema v1.0.0 and strict 6-point retraining gate."""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from diagnostic_schema import (
    BENCHMARK_VERSION,
    DIAGNOSTIC_SCHEMA_VERSION,
    REQUIRED_CHECK_IDS,
    sha256_file,
    validate_diagnostic_report,
)
from train_lora import validate_training_gate


def _make_valid_report(ds_fp: str) -> dict:
    return {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "base_model_id": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "dataset_fingerprint": ds_fp,
        "dataset_version": "dataset-v1.0.0",
        "protected_adapter_id": "sardhan-lora-v0",
        "benchmark_version": BENCHMARK_VERSION,
        "generated_at": "2026-12-19T00:00:00Z",
        "overall_status": "PASS",
        "canonical_harness": {
            "total": 1,
            "passed": 1,
            "failed": 0,
            "all_canonical_passed": True,
            "sandbox_mode": "restricted_host_canonical_only",
            "results": [{"task_id": "t1", "passed": True, "error_type": "none", "message": "passed"}],
        },
        "checks": [
            {
                "id": cid,
                "title": f"Check {cid}",
                "status": "pass",
                "evidence": f"Verified {cid} with automated check.",
                "remediation": "None required.",
            }
            for cid in REQUIRED_CHECK_IDS
        ],
    }


def test_valid_report_passes_strict_gate():
    fp = "a" * 64
    rep = _make_valid_report(fp)
    ok, errs = validate_diagnostic_report(
        rep,
        expected_base_model="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        expected_dataset_fingerprint=fp,
        expected_dataset_version="dataset-v1.0.0",
        expected_protected_adapter_id="sardhan-lora-v0",
        expected_benchmark_version=BENCHMARK_VERSION,
        require_pass=True,
    )
    assert ok is True, errs


def test_reviewed_issue_status_never_unlocks_gate():
    fp = "b" * 64
    rep = _make_valid_report(fp)
    rep["checks"][0]["status"] = "issue"
    ok, errs = validate_diagnostic_report(rep, require_pass=True)
    assert ok is False
    assert any("pass" in e.lower() for e in errs)


def test_missing_evidence_blocks_gate():
    fp = "c" * 64
    rep = _make_valid_report(fp)
    rep["checks"][2]["evidence"] = "   "
    ok, errs = validate_diagnostic_report(rep, require_pass=True)
    assert ok is False
    assert any("evidence" in e.lower() for e in errs)


def test_wrong_schema_version_or_mismatched_identity_rejected():
    fp = "d" * 64
    rep = _make_valid_report(fp)
    rep["schema_version"] = "0.9.0"
    ok, _ = validate_diagnostic_report(rep, require_pass=True)
    assert ok is False

    rep2 = _make_valid_report(fp)
    ok2, errs2 = validate_diagnostic_report(
        rep2,
        expected_dataset_fingerprint="e" * 64,
        expected_base_model="other/model",
        require_pass=True,
    )
    assert ok2 is False
    assert any("base_model_id" in e for e in errs2)
    assert any("dataset_fingerprint" in e for e in errs2)


def test_backend_train_gate_blocks_bypass_attempts():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_dir = tmp_path / "data"
        ds_dir.mkdir()
        train_file = ds_dir / "train.jsonl"
        train_file.write_text('{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"def f(): return 1"}]}\n', encoding="utf-8")
        fp = sha256_file(train_file)

        cfg = {
            "project": {
                "base_model": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                "protected_existing_adapter_id": "sardhan-lora-v0",
                "protected_existing_adapter": "artifacts/sardhan-lora-v0-protected",
                "candidate_adapter_name": "sardhan-lora-v1",
                "output_dir": str(tmp_path / "out_v1"),
                "dataset_dir": str(ds_dir),
                "dataset_version": "dataset-v1.0.0",
                "benchmark_version": BENCHMARK_VERSION,
            },
            "safety_gates": {
                "require_diagnostic_report": True,
                "forbid_overwrite_paths": ["sardhan-lora-v0"],
            },
        }

        report_path = tmp_path / "diagnostic_report.json"

        # 1. Valid report must pass backend gate
        report_path.write_text(json.dumps(_make_valid_report(fp)), encoding="utf-8")
        _, returned_fp = validate_training_gate(cfg, report_path)
        assert returned_fp == fp

        # 2. Tampered report with issue must abort backend gate
        bad = _make_valid_report(fp)
        bad["checks"][1]["status"] = "issue"
        bad["overall_status"] = "FAIL"
        report_path.write_text(json.dumps(bad), encoding="utf-8")
        try:
            validate_training_gate(cfg, report_path)
        except SystemExit:
            pass
        else:
            raise AssertionError("Backend gate failed to block training with unresolved issue")

        # 3. Attempting to disable require_diagnostic_report must abort
        cfg_bypass = json.loads(json.dumps(cfg))
        cfg_bypass["safety_gates"]["require_diagnostic_report"] = False
        report_path.write_text(json.dumps(_make_valid_report(fp)), encoding="utf-8")
        try:
            validate_training_gate(cfg_bypass, report_path)
        except SystemExit:
            pass
        else:
            raise AssertionError("Backend gate allowed disabling require_diagnostic_report")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
