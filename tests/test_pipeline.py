"""Regression tests for dataset preparation, escaping, code extraction, and protected adapters."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_benchmark import check_syntax, extract_python_code
from diagnostic_schema import assert_not_protected_path
from prepare_dataset import normalize_text, fingerprint
from sandbox_runner import run_task_tests


def test_normalize_text_real_newlines():
    raw = "\ufeffline1\r\nline2\rline3\x00\n"
    cleaned = normalize_text(raw)
    assert cleaned == "line1\nline2\nline3"
    assert "\\n" not in cleaned


def test_fingerprint_strips_fences_and_whitespace():
    a = "```python\ndef  add(a, b):\n    return a + b\n```"
    b = "DEF add(a, b): return a + b"
    assert fingerprint(a) == fingerprint(b)


def test_extract_fenced_python_with_crlf_and_prose():
    raw = "Here you go:\r\n```python\r\ndef add(a, b):\r\n    return a + b\r\n```\r\nEnjoy!"
    code, method = extract_python_code(raw)
    assert method == "python_fence"
    assert code == "def add(a, b):\n    return a + b"
    ok, _ = check_syntax(code)
    assert ok is True


def test_extract_unclosed_and_empty():
    code, method = extract_python_code("Intro\n```python\ndef f():\n    return 1")
    assert method == "unclosed_fence"
    assert "def f():" in code
    empty_code, empty_method = extract_python_code("   ")
    assert empty_code == ""
    assert empty_method == "empty"


def test_prepare_dataset_cli_outputs_valid_jsonl_and_sha256():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_file = tmp_path / "raw.jsonl"
        out_dir = tmp_path / "processed"
        rows = [
            {"instruction": "Write add", "input": "", "output": "```python\ndef add(a, b):\n    return a + b\n```"},
            {"instruction": "Write add", "input": "", "output": "```python\ndef add(a, b):\n    return a + b\n```"},
            {"instruction": "Bad stub", "input": "", "output": "TODO: implement later"},
            {"prompt": "Write sub", "completion": "```python\ndef sub(a, b):\n    return a - b\n```"},
            {"messages": [
                {"role": "user", "content": "Write mul"},
                {"role": "assistant", "content": "```python\ndef mul(a, b):\n    return a * b\n```"},
            ]},
        ]
        raw_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "prepare_dataset.py"), "--input", str(raw_file), "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        report = json.loads(proc.stdout)
        assert report["raw_count"] == 5
        assert report["cleaned_count"] == 3
        assert report["duplicates_removed"] == 1
        assert len(report["train_sha256"]) == 64

        for split_name in ("train.jsonl", "val.jsonl"):
            for line in (out_dir / split_name).read_text(encoding="utf-8").splitlines():
                obj = json.loads(line)
                assert isinstance(obj.get("messages"), list)
                assert len(obj["messages"]) == 3


def test_eval_tasks_jsonl_valid_and_canonical_pass():
    tasks_path = ROOT / "eval" / "tasks.jsonl"
    lines = [l for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 6
    for line in lines:
        row = json.loads(line)
        assert "task_id" in row and "canonical_solution" in row and "tests" in row
        ok, err, msg, _ = run_task_tests(row["canonical_solution"], row["tests"], trusted_canonical=True)
        assert ok is True, f"{row['task_id']} failed: {err} {msg}"


def test_protected_adapter_safeguards():
    for bad in (
        "artifacts/sardhan-lora-v0-protected",
        "sardhan-lora-v0",
        "myuser/sardhan-lora-v0-copy",
        "artifacts/SARDHAN-LORA-V0/checkpoint-50",
    ):
        try:
            assert_not_protected_path(bad, ["artifacts/sardhan-lora-v0-protected"], label="test")
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for protected path: {bad}")

    # Valid distinct candidate must pass
    assert_not_protected_path("artifacts/sardhan-lora-v1", ["artifacts/sardhan-lora-v0-protected"], label="test")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
