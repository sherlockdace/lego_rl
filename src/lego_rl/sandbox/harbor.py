"""Thin Harbor sandbox adapter and anti-hacking Harbor task environment.

Isolates all Harbor-specific conventions behind ``SandboxProvider`` SPI and
``lego_rl.env.Environment`` so switching from Harbor (Stage 1) to a K8s
WarmPool Broker (Stage 3) requires zero changes to task or rollout logic.
"""

from __future__ import annotations

import base64
import time
import tomllib
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from lego_rl.env.protocol import (
    Action,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)
from lego_rl.sandbox.spi import (
    ExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    truncate_output,
)


class HarborEnvironmentBackend(Protocol):
    """Minimal async interface satisfied by Harbor environment/container instances."""

    async def start(self, force_build: bool = False) -> None: ...

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> Any: ...

    async def upload_file(self, source_path: str | Path, target_path: str) -> None: ...

    async def download_file(self, source_path: str, target_path: str | Path) -> None: ...

    async def stop(self, delete: bool = True) -> None: ...


HarborBackendFactory = Callable[[SandboxSpec], HarborEnvironmentBackend | Awaitable[HarborEnvironmentBackend]]


class HarborSandboxProvider(SandboxProvider):
    """``SandboxProvider`` adapter wrapping Harbor container backends (Docker/Modal/Daytona)."""

    def __init__(
        self,
        backend_factory: HarborBackendFactory | None = None,
        *,
        backend_name: str = "docker",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._backend_factory = backend_factory
        self._backend_name = backend_name
        self._clock = clock
        self._instances: dict[str, tuple[HarborEnvironmentBackend, SandboxSpec]] = {}

    @property
    def active_count(self) -> int:
        return len(self._instances)

    async def _create_backend(self, spec: SandboxSpec) -> HarborEnvironmentBackend:
        if self._backend_factory is not None:
            created = self._backend_factory(spec)
            if isinstance(created, Awaitable):
                return await created
            return created

        try:
            from harbor.environments.factory import EnvironmentFactory  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "HarborSandboxProvider requires the optional 'harbor' package "
                "or an explicit backend_factory."
            ) from exc

        return EnvironmentFactory.create_environment_from_spec(  # type: ignore[return-value]
            backend=self._backend_name,
            image=spec.image,
            cpu_cores=spec.cpu_cores,
            memory_mb=spec.memory_mb,
            network_mode=spec.network_mode,
        )

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        del timeout_s
        backend = await self._create_backend(spec)
        await backend.start(force_build=False)
        sandbox_id = f"harbor-{self._backend_name}-{uuid.uuid4().hex[:12]}"
        self._instances[sandbox_id] = (backend, spec)
        return SandboxHandle(
            sandbox_id=sandbox_id,
            provider=f"harbor:{self._backend_name}",
            lease_expires_at=self._clock() + spec.lease_ttl_s,
        )

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        backend, spec = self._instances[handle.sandbox_id]
        start = time.monotonic()
        raw = await backend.exec(
            command,
            cwd=cwd,
            env=env,
            timeout_sec=max(1, int(timeout_s)),
        )
        duration_ms = (time.monotonic() - start) * 1000.0

        stdout_bytes = (getattr(raw, "stdout", "") or "").encode("utf-8", errors="replace")
        stderr_bytes = (getattr(raw, "stderr", "") or "").encode("utf-8", errors="replace")
        stdout, out_trunc = truncate_output(stdout_bytes, spec.max_output_bytes)
        stderr, err_trunc = truncate_output(stderr_bytes, spec.max_output_bytes)
        exit_code = int(getattr(raw, "return_code", getattr(raw, "exit_code", 0)))
        timed_out = bool(getattr(raw, "timed_out", False))
        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            duration_ms=duration_ms,
        )

    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        import tempfile

        backend, _ = self._instances[handle.sandbox_id]
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            await backend.upload_file(tmp_path, remote_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        import tempfile

        backend, _ = self._instances[handle.sandbox_id]
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            await backend.download_file(remote_path, tmp_path)
            return tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        item = self._instances.pop(handle.sandbox_id, None)
        if item is not None:
            backend, _ = item
            await backend.stop(delete=dirty)


class HarborTaskAdapter:
    """Loads Harbor / Terminal-Bench task directories into standard ``TaskSpec`` items.

    Hidden test files under ``tests/`` are stored strictly in ``ground_truth``
    and NEVER exposed in ``prompt`` or uploaded during rollout ``reset()/step()``.
    """

    @staticmethod
    def load_task_dir(
        task_dir: str | Path,
        *,
        domain: str = "terminal_bench",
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

        # Read hidden tests into base64 payload for Post-Rollout Test Injection.
        hidden_tests: dict[str, str] = {}
        tests_dir = root / "tests"
        if tests_dir.is_dir():
            for file_path in sorted(tests_dir.rglob("*")):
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


BASH_TOOL_SCHEMA = ToolSchema(
    name="bash",
    description="Execute a shell command in the isolated task sandbox.",
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
)


async def upload_hidden_tests(
    provider: SandboxProvider,
    handle: SandboxHandle,
    hidden_tests: dict[str, str],
) -> None:
    """Upload base64-encoded hidden test files into ``handle`` strictly during verify()."""
    for rel_path, b64_content in hidden_tests.items():
        await provider.upload_bytes(
            handle,
            rel_path,
            base64.b64decode(b64_content.encode("ascii")),
        )


async def execute_bash_tool_calls(
    provider: SandboxProvider,
    handle: SandboxHandle,
    action: Action,
    *,
    exec_timeout_s: float,
) -> StepResult:
    """Shared ``bash`` tool-call executor reused by sandbox-backed environments."""
    if not action.tool_calls:
        return StepResult(observation=Observation(messages=[]), done=True, status=StepStatus.OK)

    messages: list[dict[str, Any]] = []
    status = StepStatus.OK
    error_detail: str | None = None

    for call in action.tool_calls:
        if call.name != "bash":
            if status == StepStatus.OK:
                status = StepStatus.TASK_ERROR
            error_detail = f"Unknown tool: {call.name}"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": f"Error: {error_detail}",
                }
            )
            continue

        command = str(call.arguments.get("command", ""))
        try:
            exec_res = await provider.exec(
                handle,
                command,
                timeout_s=exec_timeout_s,
            )
        except Exception as exc:
            return StepResult(
                status=StepStatus.INFRA_ERROR,
                done=True,
                error_detail=f"Sandbox exec infrastructure failure: {exc}",
            )

        if exec_res.timed_out:
            status = StepStatus.TIMEOUT
            error_detail = f"Command timed out after {exec_timeout_s}s"
            content = f"{exec_res.stdout}\n{exec_res.stderr}\n[Error: {error_detail}]".strip()
        else:
            parts = []
            if exec_res.stdout:
                parts.append(exec_res.stdout)
            if exec_res.stderr:
                parts.append(f"[stderr]\n{exec_res.stderr}")
            parts.append(f"[exit_code={exec_res.exit_code}]")
            content = "\n".join(parts)

        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": content,
            }
        )

    return StepResult(
        observation=Observation(messages=messages),
        done=False,
        status=status,
        error_detail=error_detail,
    )


class HarborTaskEnvironment(Environment):
    """Sandbox-backed terminal environment enforcing Post-Rollout Test Injection.

    - ``reset()``: acquires a clean sandbox with NO hidden tests present.
    - ``step()``: runs model ``bash`` tool commands inside the sandbox.
    - ``verify()``: injects hidden tests ONLY after rollout ends and executes them.
    - ``close()``: idempotently releases the sandbox.
    """

    def __init__(
        self,
        sandbox_provider: SandboxProvider,
        *,
        exec_timeout_s: float = 30.0,
        verify_timeout_s: float = 120.0,
    ) -> None:
        self._provider = sandbox_provider
        self._exec_timeout_s = exec_timeout_s
        self._verify_timeout_s = verify_timeout_s
        self._task: TaskSpec | None = None
        self._handle: SandboxHandle | None = None

    @property
    def sandbox_handle(self) -> SandboxHandle | None:
        return self._handle

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        if self._handle is not None:
            await self.close()

        self._task = task
        spec = SandboxSpec.model_validate(task.sandbox_spec) if task.sandbox_spec else SandboxSpec()
        self._handle = await self._provider.acquire(spec)

        obs = Observation(
            messages=list(task.prompt),
            info={"seed": seed, "sandbox_id": self._handle.sandbox_id},
        )
        return obs, [BASH_TOOL_SCHEMA]

    async def step(self, action: Action) -> StepResult:
        if self._handle is None:
            raise RuntimeError("HarborTaskEnvironment.reset() must be called before step().")
        return await execute_bash_tool_calls(
            self._provider,
            self._handle,
            action,
            exec_timeout_s=self._exec_timeout_s,
        )

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        del trajectory_summary
        if self._handle is None or self._task is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "No active sandbox for verification."},
            )

        hidden_tests: dict[str, str] = self._task.ground_truth.get("hidden_tests", {})
        test_command = str(self._task.ground_truth.get("test_command") or "bash tests/test.sh")

        try:
            # Post-Rollout Test Injection: upload hidden tests strictly AFTER step() finishes!
            await upload_hidden_tests(self._provider, self._handle, hidden_tests)

            exec_res = await self._provider.exec(
                self._handle,
                test_command,
                timeout_s=self._verify_timeout_s,
            )
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Verifier sandbox error: {exc}"},
            )

        if exec_res.timed_out:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.TIMEOUT,
                diagnostics={"stdout": exec_res.stdout, "stderr": exec_res.stderr},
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

    async def close(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None:
            await self._provider.release(handle, dirty=True)
