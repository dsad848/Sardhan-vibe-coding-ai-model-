"""Security regression tests for hardened benchmark execution sandbox."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from sandbox_runner import detect_docker_sandbox, run_task_tests


def test_untrusted_code_disabled_without_docker():
    if detect_docker_sandbox():
        # When Docker is available, untrusted execution uses Docker instead of host
        ok, err, _, mode = run_task_tests(
            "def f():\n    return 1\n",
            "assert f() == 1",
            trusted_canonical=False,
            allow_restricted_host_exec=False,
        )
        assert mode == "docker"
        assert ok is True
        return

    ok, err, msg, mode = run_task_tests(
        "def f():\n    return 1\n",
        "assert f() == 1",
        trusted_canonical=False,
        allow_restricted_host_exec=False,
    )
    assert ok is False
    assert err == "sandbox_unavailable"
    assert mode == "unavailable"
    assert "disabled" in msg.lower()


def test_secrets_not_inherited_in_restricted_runner():
    os.environ["HF_TOKEN"] = "hf_test_secret_should_not_leak"
    os.environ["GEMINI_API_KEY"] = "test_secret_key_should_not_leak"
    try:
        code = (
            "import os\n"
            "def leaked():\n"
            "    return bool(os.environ.get('HF_TOKEN') or os.environ.get('GEMINI_API_KEY'))\n"
        )
        tests = "assert leaked() is False"
        ok, err, msg, _ = run_task_tests(
            code,
            tests,
            timeout_s=3,
            trusted_canonical=True,
        )
        assert ok is True, f"Secret leaked or runner failed: {err} {msg}"
    finally:
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("GEMINI_API_KEY", None)


def test_timeout_kills_infinite_loop():
    ok, err, _, _ = run_task_tests(
        "def spin():\n    while True:\n        pass\n",
        "spin()",
        timeout_s=1,
        trusted_canonical=True,
    )
    assert ok is False
    assert err == "timeout"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
