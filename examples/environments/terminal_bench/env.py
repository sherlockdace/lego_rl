"""Terminal-Bench / Harbor Post-Rollout Test Injection Environment example.

Assembled from ``lego_rl.sandbox.SandboxEnvironment`` + ``upload_files``:
- ``HarborTaskAdapter.load_task_dir(...)`` reads ``instruction.md``, ``task.toml``,
  and ``tests/`` into a ``TaskSpec`` (keeping hidden tests strictly in ``ground_truth``).
- ``create_env(sandbox_provider=...)`` wires ``SandboxEnvironment`` with a post-rollout
  verifier that injects hidden tests ONLY after ``step()`` finishes and scores the
  test command's exit code.
"""

from __future__ import annotations

import base64
from pathlib import Path, PurePosixPath
import shlex
import tomllib
from typing import Any

from lego_rl.env import Environment, RewardResult, TaskSpec, VerifyContext, VerifyStatus
from lego_rl.sandbox import (
    LocalSubprocessSandboxProvider,
    SandboxEnvironment,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    upload_files,
)

DOMAIN = "terminal_bench"


class HarborTaskAdapter:
    """Loads Harbor / Terminal-Bench task directories into standard ``TaskSpec`` items."""

    @staticmethod
    def load_task_dir(
        task_dir: str | Path,
        *,
        domain: str = DOMAIN,
        test_command: str = "bash tests/test.sh",
    ) -> TaskSpec:
        root = Path(task_dir)
        instruction_path = root / "instruction.md"
        if not instruction_path.exists():
            raise FileNotFoundError(f"Harbor task missing instruction.md: {instruction_path}")
        instruction = instruction_path.read_text(encoding="utf-8").strip()

        task_meta: dict[str, Any] = {}
        toml_path = root / "task.toml"
        if toml_path.exists():
            task_meta = tomllib.loads(toml_path.read_text(encoding="utf-8"))

        task_id = str(task_meta.get("task_id") or root.name)
        env_cfg = task_meta.get("environment", {}) if isinstance(task_meta.get("environment"), dict) else {}
        sandbox_spec = SandboxSpec(
            image=str(env_cfg.get("docker_image") or f"harbor/{task_id}:latest"),
            cpu_cores=float(env_cfg.get("cpus", 1.0)),
            memory_mb=int(env_cfg.get("memory_mb", 2048)),
            network_mode="none",
        )

        hidden_tests: dict[str, str] = {}
        tests_dir = root / "tests"
        root_resolved = root.resolve()
        if tests_dir.is_dir():
            for file_path in sorted(tests_dir.rglob("*")):
                if file_path.is_symlink():
                    target = file_path.resolve()
                    if not target.is_relative_to(root_resolved):
                        raise ValueError(f"Symlink in Harbor tests escapes task root: {file_path}")
                if file_path.is_file():
                    rel = file_path.relative_to(root).as_posix()
                    hidden_tests[rel] = base64.b64encode(file_path.read_bytes()).decode("ascii")

        verifier_cfg = task_meta.get("verifier", {}) if isinstance(task_meta.get("verifier"), dict) else {}
        effective_test_cmd = str(verifier_cfg.get("test_command") or test_command)

        return TaskSpec(
            task_id=task_id,
            domain=domain,
            prompt=[{"role": "user", "content": instruction}],
            ground_truth={
                "hidden_tests": hidden_tests,
                "test_command": effective_test_cmd,
            },
            sandbox_spec=sandbox_spec.model_dump(),
            metadata={"source": "harbor", "task_dir": str(root)},
        )


def make_post_rollout_test_verifier(*, verify_timeout_s: float = 120.0):
    """Post-Rollout Test Injection verifier for Terminal-Bench / Harbor tasks."""

    async def _verify(ctx: VerifyContext) -> RewardResult:
        provider: SandboxProvider | None = ctx.sandbox_provider
        handle: SandboxHandle | None = ctx.sandbox_handle
        if provider is None or handle is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "No active sandbox for post-rollout verification."},
            )

        hidden_tests: dict[str, str | None] = ctx.task.ground_truth.get("hidden_tests", {})
        test_command = str(ctx.task.ground_truth.get("test_command") or "bash tests/test.sh")

        try:
            # Clear target hidden-test paths first so symlinks/directories created during
            # rollout cannot cause upload_files to fail with an infrastructure error.
            cleanup_targets: list[str] = []
            for rel_path, b64_val in hidden_tests.items():
                if b64_val is None:
                    continue
                p = PurePosixPath(rel_path)
                if not p.is_absolute() and ".." not in p.parts and p.parts:
                    cleanup_targets.append(shlex.quote(p.parts[0] if len(p.parts) > 1 else p.as_posix()))
            if cleanup_targets:
                unique_targets = " ".join(dict.fromkeys(cleanup_targets))
                await provider.exec(
                    handle,
                    f"rm -rf -- {unique_targets}",
                    timeout_s=min(15.0, verify_timeout_s),
                )

            try:
                await upload_files(provider, handle, hidden_tests, base64_encoded=True)
            except (ValueError, OSError) as exc:
                return RewardResult(
                    reward=0.0,
                    success=False,
                    components={"tests": 0.0},
                    status=VerifyStatus.OK,
                    diagnostics={"stage": "upload_hidden_tests", "error": str(exc)},
                )

            exec_res = await provider.exec(handle, test_command, timeout_s=verify_timeout_s)
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Verifier sandbox error: {exc}"},
            )

        if exec_res.timed_out:
            return RewardResult(
                reward=0.0,
                success=False,
                components={"tests": 0.0},
                status=VerifyStatus.OK,
                diagnostics={
                    "timed_out": True,
                    "stdout": exec_res.stdout,
                    "stderr": exec_res.stderr,
                },
            )

        passed = exec_res.exit_code == 0
        return RewardResult(
            reward=1.0 if passed else 0.0,
            success=passed,
            components={"tests": 1.0 if passed else 0.0},
            status=VerifyStatus.OK,
            diagnostics={
                "exit_code": exec_res.exit_code,
                "stdout": exec_res.stdout,
                "stderr": exec_res.stderr,
            },
        )

    return _verify


class HarborTaskEnvironment(SandboxEnvironment):
    """Terminal-Bench / Harbor ``SandboxEnvironment`` with Post-Rollout Test Injection."""

    def __init__(
        self,
        sandbox_provider: SandboxProvider | None = None,
        *,
        exec_timeout_s: float = 30.0,
        verify_timeout_s: float = 120.0,
    ) -> None:
        super().__init__(
            sandbox_provider or LocalSubprocessSandboxProvider(),
            verifier=make_post_rollout_test_verifier(verify_timeout_s=verify_timeout_s),
            exec_timeout_s=exec_timeout_s,
        )


def create_env(
    sandbox_provider: SandboxProvider | None = None,
    *,
    exec_timeout_s: float = 30.0,
    verify_timeout_s: float = 120.0,
) -> Environment:
    """Factory entry point for ``lego_rl.environment.factory``."""
    return HarborTaskEnvironment(
        sandbox_provider,
        exec_timeout_s=exec_timeout_s,
        verify_timeout_s=verify_timeout_s,
    )
