#!/usr/bin/env python3
"""
Sardhan AI Factory — Unified diagnostic report schema validator (v1.0.0)
and protected-adapter safety guards.

Standard-library only so it runs everywhere (CI, Linux, Android Termux, GPU nodes).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

DIAGNOSTIC_SCHEMA_VERSION = "1.0.0"
BENCHMARK_VERSION = "eval-tasks-v1.0.0"
PROTECTED_ADAPTER_ID = "sardhan-lora-v0"
DEFAULT_BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

REQUIRED_CHECK_IDS: tuple[str, ...] = (
    "dataset_format",
    "prompt_construction",
    "code_extraction",
    "syntax_runtime",
    "unit_test_harness",
    "model_adapter_loading",
)

VALID_CHECK_STATUSES = {"pending", "pass", "issue", "fail"}
VALID_SANDBOX_MODES = {"docker", "restricted_host_canonical_only", "unavailable"}
SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    """Return lowercase SHA-256 hex digest for a file, or 'MISSING_DATASET' if absent."""
    if not path.exists() or not path.is_file():
        return "MISSING_DATASET"
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_identifier(value: str) -> str:
    return value.strip().lower().replace("\\", "/").rstrip("/")


def assert_not_protected_path(candidate: Path | str, forbidden: list[str], label: str = "target path") -> None:
    """Raise ValueError if candidate path or repo ID overlaps any protected adapter identifier."""
    raw_str = str(candidate).strip()
    if not raw_str:
        raise ValueError(f"SAFETY STOP: {label} cannot be empty.")

    norm_raw = normalize_identifier(raw_str)
    resolved_str = ""
    try:
        resolved_str = normalize_identifier(str(Path(raw_str).resolve(strict=False)))
    except OSError:
        resolved_str = norm_raw

    protected_terms = {normalize_identifier(PROTECTED_ADAPTER_ID)}
    for item in forbidden:
        cleaned = normalize_identifier(item)
        if cleaned:
            protected_terms.add(cleaned)

    for term in protected_terms:
        term_resolved = normalize_identifier(str(Path(term).resolve(strict=False)))
        if (
            norm_raw == term
            or term in norm_raw
            or resolved_str == term_resolved
            or term in resolved_str
        ):
            raise ValueError(
                f"SAFETY STOP: {label} '{raw_str}' overlaps protected artifact '{term}'. "
                "The existing Sardhan LoRA adapter (sardhan-lora-v0) is strictly read-only."
            )


def _is_valid_iso8601(value: str) -> bool:
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_diagnostic_report(
    report: Any,
    *,
    expected_base_model: str | None = None,
    expected_dataset_fingerprint: str | None = None,
    expected_dataset_version: str | None = None,
    expected_protected_adapter_id: str | None = None,
    expected_benchmark_version: str | None = None,
    require_pass: bool = False,
) -> tuple[bool, list[str]]:
    """
    Validate a diagnostic report dict against unified schema v1.0.0.
    If require_pass=True, enforces the strict retraining gate:
      - overall_status == 'PASS'
      - all 6 required checks == 'pass' with non-empty evidence
      - canonical harness passed 100% with total > 0
      - valid 64-char SHA-256 dataset_fingerprint
      - all expected identities match exactly
    """
    errors: list[str] = []

    if not isinstance(report, dict):
        return False, ["Diagnostic report root must be a JSON object."]

    expected_top_keys = {
        "schema_version",
        "base_model_id",
        "dataset_fingerprint",
        "dataset_version",
        "protected_adapter_id",
        "benchmark_version",
        "generated_at",
        "overall_status",
        "canonical_harness",
        "checks",
    }
    extra_keys = set(report.keys()) - expected_top_keys
    if extra_keys:
        errors.append(f"Unexpected top-level field(s): {sorted(extra_keys)}.")

    if report.get("schema_version") != DIAGNOSTIC_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: expected '{DIAGNOSTIC_SCHEMA_VERSION}', "
            f"got {report.get('schema_version')!r}."
        )

    for field in (
        "base_model_id",
        "dataset_fingerprint",
        "dataset_version",
        "protected_adapter_id",
        "benchmark_version",
        "generated_at",
    ):
        val = report.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing or empty required string field: '{field}'.")

    gen_at = report.get("generated_at")
    if isinstance(gen_at, str) and gen_at.strip() and not _is_valid_iso8601(gen_at):
        errors.append("generated_at must be a valid ISO-8601 timestamp.")

    overall_status = report.get("overall_status")
    if overall_status not in ("PASS", "FAIL"):
        errors.append(f"overall_status must be 'PASS' or 'FAIL', got {overall_status!r}.")

    # Validate canonical_harness
    harness = report.get("canonical_harness")
    canonical_passed = False
    if not isinstance(harness, dict):
        errors.append("Missing or invalid 'canonical_harness' object.")
    else:
        total = harness.get("total")
        passed = harness.get("passed")
        failed = harness.get("failed")
        all_ok = harness.get("all_canonical_passed")
        sandbox_mode = harness.get("sandbox_mode")
        results = harness.get("results")

        for fname, fval in (("total", total), ("passed", passed), ("failed", failed)):
            if not isinstance(fval, int) or isinstance(fval, bool) or fval < 0:
                errors.append(f"canonical_harness.{fname} must be a non-negative integer.")
        if (
            isinstance(total, int)
            and isinstance(passed, int)
            and isinstance(failed, int)
            and passed + failed != total
        ):
            errors.append(
                f"canonical_harness count mismatch: passed ({passed}) + failed ({failed}) != total ({total})."
            )
        if not isinstance(all_ok, bool):
            errors.append("canonical_harness.all_canonical_passed must be a boolean.")
        if sandbox_mode not in VALID_SANDBOX_MODES:
            errors.append(f"canonical_harness.sandbox_mode invalid: {sandbox_mode!r}.")
        if not isinstance(results, list):
            errors.append("canonical_harness.results must be a list.")
        elif isinstance(total, int) and len(results) != total:
            errors.append(
                f"canonical_harness.results length ({len(results)}) != total ({total})."
            )

        canonical_passed = (
            all_ok is True
            and isinstance(total, int)
            and total > 0
            and passed == total
            and failed == 0
        )

    # Validate exactly 6 checks
    checks = report.get("checks")
    seen_ids: set[str] = set()
    all_checks_pass = True
    empty_evidence: list[str] = []

    if not isinstance(checks, list):
        errors.append("'checks' must be a list of the 6 required diagnostic checks.")
        all_checks_pass = False
    else:
        for entry in checks:
            if not isinstance(entry, dict):
                errors.append("Each check entry must be a JSON object.")
                all_checks_pass = False
                continue
            cid = entry.get("id")
            if cid not in REQUIRED_CHECK_IDS:
                errors.append(f"Unexpected check id: {cid!r}.")
                all_checks_pass = False
                continue
            if cid in seen_ids:
                errors.append(f"Duplicate check id: '{cid}'.")
                all_checks_pass = False
                continue
            seen_ids.add(cid)

            status = entry.get("status")
            if status not in VALID_CHECK_STATUSES:
                errors.append(f"Check '{cid}' has invalid status: {status!r}.")
                all_checks_pass = False
            elif status != "pass":
                all_checks_pass = False

            evidence = entry.get("evidence")
            if not isinstance(evidence, str):
                errors.append(f"Check '{cid}' must have a string 'evidence' field.")
            elif not evidence.strip() and status == "pass":
                empty_evidence.append(cid)

            if not isinstance(entry.get("title"), str) or not str(entry.get("title")).strip():
                errors.append(f"Check '{cid}' must have a non-empty 'title'.")
            if not isinstance(entry.get("remediation"), str):
                errors.append(f"Check '{cid}' must have a string 'remediation'.")

        for req_id in REQUIRED_CHECK_IDS:
            if req_id not in seen_ids:
                errors.append(f"Missing required diagnostic check: '{req_id}'.")
                all_checks_pass = False

    ds_fp = report.get("dataset_fingerprint")
    valid_fp = isinstance(ds_fp, str) and bool(SHA256_RE.match(ds_fp))

    if overall_status == "PASS":
        if not all_checks_pass:
            errors.append("overall_status is 'PASS' but not all 6 checks have status 'pass'.")
        if not canonical_passed:
            errors.append("overall_status is 'PASS' but canonical_harness did not pass 100%.")
        if not valid_fp:
            errors.append("overall_status is 'PASS' but dataset_fingerprint is not a valid SHA-256 hex digest.")

    if require_pass:
        if overall_status != "PASS":
            errors.append("Retraining gate blocked: overall_status is not 'PASS'.")
        if not all_checks_pass:
            errors.append("Retraining gate blocked: all 6 checks must have status 'pass'.")
        if empty_evidence:
            errors.append(f"Retraining gate blocked: missing evidence for passed check(s): {empty_evidence}.")
        if not canonical_passed:
            errors.append("Retraining gate blocked: canonical benchmark harness did not pass 100%.")
        if not valid_fp:
            errors.append("Retraining gate blocked: valid SHA-256 dataset_fingerprint is required.")

    # Exact identity matching
    if expected_base_model is not None and report.get("base_model_id") != expected_base_model:
        errors.append(
            f"base_model_id mismatch: report='{report.get('base_model_id')}', expected='{expected_base_model}'."
        )
    if (
        expected_protected_adapter_id is not None
        and report.get("protected_adapter_id") != expected_protected_adapter_id
    ):
        errors.append(
            f"protected_adapter_id mismatch: report='{report.get('protected_adapter_id')}', "
            f"expected='{expected_protected_adapter_id}'."
        )
    if (
        expected_benchmark_version is not None
        and report.get("benchmark_version") != expected_benchmark_version
    ):
        errors.append(
            f"benchmark_version mismatch: report='{report.get('benchmark_version')}', "
            f"expected='{expected_benchmark_version}'."
        )
    if (
        expected_dataset_version is not None
        and report.get("dataset_version") != expected_dataset_version
    ):
        errors.append(
            f"dataset_version mismatch: report='{report.get('dataset_version')}', "
            f"expected='{expected_dataset_version}'."
        )
    if (
        expected_dataset_fingerprint is not None
        and report.get("dataset_fingerprint") != expected_dataset_fingerprint
    ):
        errors.append(
            "dataset_fingerprint mismatch: report does not match the current prepared dataset."
        )

    return len(errors) == 0, errors


def load_and_validate_report(path: Path, **kwargs: Any) -> tuple[dict[str, Any] | None, list[str]]:
    if not path.exists():
        return None, [f"Diagnostic report not found at {path}."]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, [f"Malformed diagnostic report JSON: {exc}."]
    ok, errors = validate_diagnostic_report(data, **kwargs)
    return data, errors
