"""Composable sandbox tool, file-staging, and ``SandboxEnvironment`` building blocks.

Provides policy-free sandbox lifecycle and tool execution bricks:
- ``BASH_TOOL_SCHEMA`` & ``execute_bash_tool_calls``: structured bash tool execution
  separating command timeouts (``StepStatus.TIMEOUT``) and argument errors
  (``StepStatus.TASK_ERROR``) from sandbox RPC faults (``StepStatus.INFRA_ERROR``).
- ``upload_files``: bulk file uploader skipping ``None``-padded Parquet fields.
- ``SandboxEnvironment``: composable ``Environment`` brick managing sandbox acquire /
  setup / tool dispatch / ``VerifyContext`` wiring / idempotent release, while
  delegating all task grading to a pluggable ``Verifier``.
"""

from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable, Mapping, Sequence
import inspect
from typing import Any

from lego_rl.env.protocol import (
    Action,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    TaskSpec,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)
from lego_rl.env.tools import (
    ToolContext,
    ToolDefinition,
    ToolEnvironment,
    ToolError,
    ToolInfraError,
    build_tool_definition,
)
from lego_rl.env.verifier import VerifierLike, VerifyContext
from lego_rl.sandbox.spi import SandboxHandle, SandboxProvider, SandboxSpec

SandboxSetupHook = Callable[[SandboxProvider, SandboxHandle, TaskSpec], Awaitable[None]]

BASH_TOOL_SCHEMA = ToolSchema(
    name="bash",
    description="Execute a shell command in the isolated task sandbox.",
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
)


async def upload_files(
    provider: SandboxProvider,
    handle: SandboxHandle,
    files: Mapping[str, str | bytes | None],
    *,
    base64_encoded: bool = False,
) -> None:
    """Upload a mapping of ``{relative_path: content}`` into ``handle``.

    Skips ``None`` values (e.g. ``None``-padded struct columns produced by PyArrow/Parquet
    across heterogeneous rows).
    """
    for rel_path, content in files.items():
        if content is None:
            continue
        if isinstance(content, bytes):
            raw = base64.b64decode(content) if base64_encoded else content
        else:
            raw = base64.b64decode(content.encode("ascii")) if base64_encoded else content.encode("utf-8")
        await provider.upload_bytes(handle, str(rel_path), raw)


def format_exec_observation(stdout: str, stderr: str, exit_code: int) -> str:
    """Format ``ExecResult`` fields into a concise model-facing tool output string."""
    parts: list[str] = []
    if stdout:
        parts.append(stdout)
    if stderr:
        parts.append(f"[stderr]\n{stderr}")
    parts.append(f"[exit_code={exit_code}]")
    return "\n".join(parts)


async def _exec_bash_command(
    provider: SandboxProvider,
    handle: SandboxHandle,
    raw_command: Any,
    *,
    timeout_s: float,
) -> str:
    if not isinstance(raw_command, str):
        raise ToolError("Tool 'bash' requires a string 'command' argument.")
    try:
        exec_res = await provider.exec(handle, raw_command, timeout_s=timeout_s)
    except TimeoutError as exc:
        # Only an explicit timed_out result confirms the command exhausted its budget.
        raise ToolInfraError(f"Sandbox exec RPC timed out: {exc}") from exc
    if exec_res.timed_out:
        raise TimeoutError(
            f"{exec_res.stdout}\n{exec_res.stderr}\n[Command timed out after {timeout_s}s]".strip()
        )
    return format_exec_observation(exec_res.stdout, exec_res.stderr, exec_res.exit_code)


async def execute_bash_tool_calls(
    provider: SandboxProvider,
    handle: SandboxHandle,
    action: Action,
    *,
    exec_timeout_s: float,
) -> StepResult:
    """Execute ``bash`` tool calls inside ``handle`` using ``ToolEnvironment``'s unified dispatcher."""

    async def _bash(command: Any = None) -> str:
        return await _exec_bash_command(provider, handle, command, timeout_s=exec_timeout_s)

    dispatcher = ToolEnvironment(
        tools=[ToolDefinition(schema=BASH_TOOL_SCHEMA, handler=_bash, inject_context=False)]
    )
    await dispatcher.reset(TaskSpec(task_id="bash-step", prompt=[]))
    return await dispatcher.step(action)


class SandboxEnvironment(Environment):
    """Composable sandbox-backed ``Environment`` brick with zero hardcoded scoring policy.

    - Acquires an isolated ``SandboxHandle`` on ``reset()`` and runs optional ``prepare_sandbox``.
    - Exposes ``bash`` (when ``include_bash_tool=True``) plus any custom ``extra_tools``.
    - Populates ``VerifyContext`` with ``sandbox_provider`` and ``sandbox_handle`` so any
      plugged-in ``Verifier`` (post-rollout command verifier, ``CleanRoomVerifier``, custom
      database/file checker, or external judge) can inspect or stage the sandbox.
    - Guarantees idempotent ``release()`` on ``close()`` or initialization failure.
    """

    def __init__(
        self,
        sandbox_provider: SandboxProvider,
        *,
        verifier: VerifierLike,
        prepare_sandbox: SandboxSetupHook | None = None,
        exec_timeout_s: float = 30.0,
        include_bash_tool: bool = True,
        extra_tools: Sequence[ToolDefinition | Callable[..., Any]] = (),
    ) -> None:
        if include_bash_tool:
            sandbox_provider.require_persistent_workspace("SandboxEnvironment bash")
        self._provider = sandbox_provider
        self._prepare_sandbox = prepare_sandbox
        self._exec_timeout_s = exec_timeout_s
        self._handle: SandboxHandle | None = None

        all_tools: list[ToolDefinition] = []
        if include_bash_tool:
            all_tools.append(
                ToolDefinition(
                    schema=BASH_TOOL_SCHEMA,
                    handler=self._run_bash_tool,
                    inject_context=True,
                )
            )
        for item in extra_tools:
            all_tools.append(item if isinstance(item, ToolDefinition) else build_tool_definition(item))

        self._inner = ToolEnvironment(tools=all_tools, verifier=verifier)

    @property
    def sandbox_handle(self) -> SandboxHandle | None:
        return self._handle

    @property
    def state(self) -> dict[str, Any]:
        return self._inner.state

    async def _run_bash_tool(self, ctx: ToolContext, **kwargs: Any) -> str:
        del ctx
        if self._handle is None:
            raise RuntimeError("No active sandbox handle.")
        return await _exec_bash_command(
            self._provider,
            self._handle,
            kwargs.get("command"),
            timeout_s=self._exec_timeout_s,
        )

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        if self._handle is not None:
            await self.close()

        spec = SandboxSpec.model_validate(task.sandbox_spec) if task.sandbox_spec else SandboxSpec()
        handle = await self._provider.acquire(spec)
        try:
            if self._prepare_sandbox is not None:
                maybe = self._prepare_sandbox(self._provider, handle, task)
                if inspect.isawaitable(maybe):
                    await maybe
            obs, tools = await self._inner.reset(task, seed=seed)
        except BaseException:
            await self._provider.release(handle, dirty=True)
            raise

        self._handle = handle
        self._inner.state["sandbox_id"] = handle.sandbox_id
        obs.info["sandbox_id"] = handle.sandbox_id
        return obs, tools

    async def step(self, action: Action) -> StepResult:
        if self._handle is None:
            raise RuntimeError("SandboxEnvironment.reset() must be called before step().")
        return await self._inner.step(action)

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        active_task = self._inner.task
        if active_task is None or self._handle is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "No active sandbox for verification."},
            )
        ctx = VerifyContext(
            task=active_task,
            summary=trajectory_summary,
            state=self._inner.state,
            sandbox_provider=self._provider,
            sandbox_handle=self._handle,
        )
        try:
            return await self._inner.verify_episode(ctx)
        finally:
            if ctx.rollout_sandbox_released:
                self._handle = None

    async def close(self) -> None:
        handle = self._handle
        self._handle = None
        await self._inner.close()
        if handle is not None:
            await self._provider.release(handle, dirty=True)
