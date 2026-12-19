# Security Model — Benchmark Execution & Protected Artifacts

## Untrusted Model-Generated Code Execution
Running LLM-generated Python code directly on a host machine is unsafe. `scripts/sandbox_runner.py` enforces:

1. **Docker Sandbox (Preferred):**
   - `--network=none` (no outbound/inbound network)
   - `--read-only` root filesystem with small `--tmpfs /tmp:rw,noexec,nosuid,size=32m`
   - `--cap-drop=ALL` and `--security-opt=no-new-privileges`
   - `--user 65534:65534` (unprivileged)
   - `--memory=256m`, `--cpus=0.5`, `--pids-limit=32`
   - Empty environment (no inherited API keys or tokens)
   - Read-only temp directory bind mount, forced `docker kill` on timeout, automatic cleanup
2. **Restricted Host Fallback (Canonical Self-Tests Only):**
   - Used for trusted `eval/tasks.jsonl` canonical solutions (or explicit `--allow-restricted-host-exec` inside a throwaway container).
   - Isolated `TemporaryDirectory`, minimal scrubbed environment (`HOME`, `TMPDIR`, `PYTHONDONTWRITEBYTECODE`, `PYTHONNOUSERSITE`), `python3 -I`, POSIX `resource.setrlimit` (CPU, virtual memory, file size, open files), and process-group kill on timeout.
   - **Never** advertised as equivalent to a container sandbox.
3. **Default When Docker Is Unavailable:**
   - Untrusted model-generated code execution is **disabled** (`error_type: "sandbox_unavailable"`).

## Protected Adapter Safeguards
The existing `sardhan-lora-v0` adapter is protected in all layers:
- Frontend UI blocks colliding adapter/repo names.
- `configs/lora_config.yaml` lists forbidden overwrite paths.
- `scripts/diagnostic_schema.py` resolves canonical symlinks/paths case-insensitively and raises `ValueError` on overlap.
- `scripts/train_lora.py` verifies `output_dir`, `final_adapter`, `candidate_adapter_name`, and `resume_from_checkpoint`.
- `scripts/export_and_publish.py` verifies `export_dir`, `merged_dir`, and `repo_id`, defaults to `--dry-run`, and requires `--confirm-overwrite-non-protected` for non-empty export dirs plus `--confirm-publish` for Hub uploads.
