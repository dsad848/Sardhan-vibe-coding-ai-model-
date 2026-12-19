#!/usr/bin/env python3
"""
Sardhan AI Factory — Hardened benchmark execution runner.

Security model (honest, layered):
  1. Preferred: Docker container sandbox
       - --network=none
       - --read-only root filesystem with small noexec/nosuid /tmp tmpfs
       - --cap-drop=ALL and --security-opt=no-new-privileges
       - --user 65534:65534 (unprivileged nobody)
       - --memory=256m --cpus=0.5 --pids-limit=32
       - Empty environment (zero inherited tokens/secrets)
       - Strict timeout with forced container kill and cleanup
  2. Restricted OS fallback (ONLY for trusted canonical harness self-tests, OR when
     a user explicitly opts in with allow_restricted_host_exec=True):
       - Isolated TemporaryDirectory cleaned up in finally
       - Scrubbed minimal environment (no HF_TOKEN, API keys, AWS secrets, etc.)
       - POSIX resource limits (CPU, virtual memory, file size, open files, processes)
       - Strict wall-clock timeout with process-group termination
     NOTE: Ordinary host subprocess execution is NOT a full container sandbox and is
     never labeled as one.
  3. Default for untrusted model-generated code when Docker is unavailable:
       - REFUSE execution honestly and return error_type='sandbox_unavailable'.
"""

from __future__ import annotations

import ast
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

DOCKER_IMAGE = os.environ.get("SARDHAN_SANDBOX_IMAGE", "python:3.11-slim")


def check_syntax(code: str) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "empty_output"
    try:
        ast.parse(code)
        return True, "ok"
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"


def detect_docker_sandbox() -> bool:
    """Return True only when Docker CLI is present AND daemon responds cleanly."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _posix_preexec_limits(cpu_seconds: int, mem_bytes: int, max_procs: int) -> None:
    """Apply strict POSIX rlimits and create a new session for process-group kill."""
    os.setsid()
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))  # 1 MB max write
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        # Avoid blocking Python fork inside containers that count global UID threads
        if max_procs > 0:
            try:
                resource.setrlimit(resource.RLIMIT_NPROC, (max_procs, max_procs))
            except (ValueError, OSError):
                pass
    except Exception:
        # Non-POSIX OS or restricted container policy
        pass


def _run_in_docker(
    script_content: str,
    timeout_s: int,
    memory_mb: int = 256,
) -> tuple[bool, str, str]:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False, "sandbox_unavailable", "Docker binary not found."

    container_name = f"sardhan-eval-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory(prefix="sardhan_docker_") as tmpdir:
        tmp_path = Path(tmpdir)
        script_file = tmp_path / "run_eval.py"
        script_file.write_text(script_content, encoding="utf-8")
        os.chmod(script_file, 0o444)

        cmd = [
            docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=32m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
            "65534:65534",
            f"--memory={memory_mb}m",
            "--cpus=0.5",
            "--pids-limit=32",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "PYTHONNOUSERSITE=1",
            "--volume",
            f"{tmp_path}:/work:ro",
            "--workdir",
            "/work",
            DOCKER_IMAGE,
            "python3",
            "-I",
            "/work/run_eval.py",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 5)
            if proc.returncode == 0 and "__SARDHAN_TEST_PASS__" in proc.stdout:
                return True, "none", "passed"
            tail = (proc.stderr or proc.stdout).strip().splitlines()
            msg = tail[-1] if tail else f"exit code {proc.returncode}"
            err_type = "assertion_error" if "AssertionError" in msg else "runtime_error"
            return False, err_type, msg
        except subprocess.TimeoutExpired:
            subprocess.run(
                [docker_bin, "kill", container_name],
                capture_output=True,
                timeout=5,
            )
            return False, "timeout", f"Container killed after {timeout_s}s timeout."


def _run_in_restricted_host(
    script_content: str,
    timeout_s: int,
    memory_mb: int = 256,
) -> tuple[bool, str, str]:
    """
    Isolated temporary directory + scrubbed environment + POSIX rlimits + process-group kill.
    Intended for trusted canonical harness tests or explicit user opt-in ONLY.
    """
    with tempfile.TemporaryDirectory(prefix="sardhan_isolated_") as tmpdir:
        tmp_path = Path(tmpdir)
        script_file = tmp_path / "run_eval.py"
        script_file.write_text(script_content, encoding="utf-8")

        # Minimal empty environment: zero secrets, zero tokens, zero proxy vars
        minimal_env = {
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONHASHSEED": "0",
        }

        cpu_limit = max(1, int(timeout_s))
        mem_bytes = max(64, int(memory_mb)) * 1024 * 1024

        preexec = None
        if os.name == "posix":
            def _apply_limits() -> None:
                _posix_preexec_limits(cpu_seconds=cpu_limit, mem_bytes=mem_bytes, max_procs=0)

            preexec = _apply_limits

        proc = subprocess.Popen(
            [sys.executable, "-I", str(script_file)],
            cwd=tmpdir,
            env=minimal_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=preexec,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.communicate()
            return False, "timeout", f"Execution killed after {timeout_s}s timeout."

        if proc.returncode == 0 and "__SARDHAN_TEST_PASS__" in stdout:
            return True, "none", "passed"
        tail = (stderr or stdout).strip().splitlines()
        msg = tail[-1] if tail else f"exit code {proc.returncode}"
        err_type = "assertion_error" if "AssertionError" in msg else "runtime_error"
        return False, err_type, msg


def resolve_sandbox_mode(*, trusted_canonical: bool, allow_restricted_host_exec: bool) -> str:
    if detect_docker_sandbox():
        return "docker"
    if trusted_canonical or allow_restricted_host_exec:
        return "restricted_host_canonical_only"
    return "unavailable"


def run_task_tests(
    code: str,
    tests: str,
    *,
    timeout_s: int = 5,
    memory_mb: int = 256,
    trusted_canonical: bool = False,
    allow_restricted_host_exec: bool = False,
) -> tuple[bool, str, str, str]:
    """
    Validate Python syntax and execute test assertions safely.
    Returns (passed, error_type, message, sandbox_mode_used).
    """
    syntax_ok, syntax_msg = check_syntax(code)
    if not syntax_ok:
        mode = resolve_sandbox_mode(
            trusted_canonical=trusted_canonical,
            allow_restricted_host_exec=allow_restricted_host_exec,
        )
        return False, "syntax_error", syntax_msg, mode

    mode = resolve_sandbox_mode(
        trusted_canonical=trusted_canonical,
        allow_restricted_host_exec=allow_restricted_host_exec,
    )

    if mode == "unavailable":
        return (
            False,
            "sandbox_unavailable",
            "Docker sandbox is unavailable. Untrusted model-generated code execution is disabled "
            "by default to protect the host machine. Install Docker or pass "
            "--allow-restricted-host-exec only in an isolated throwaway container.",
            mode,
        )

    script_content = f"{code}\n\n{tests}\nprint('__SARDHAN_TEST_PASS__')\n"
    if mode == "docker":
        ok, err, msg = _run_in_docker(script_content, timeout_s=timeout_s, memory_mb=memory_mb)
    else:
        ok, err, msg = _run_in_restricted_host(script_content, timeout_s=timeout_s, memory_mb=memory_mb)
    return ok, err, msg, mode
