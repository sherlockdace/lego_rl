"""External black-box Agent Harness abstractions & Clean-Room sandbox orchestration.

Bridges arbitrary external Agent Harnesses (SWE-agent, OpenHands, Codex CLI,
Claude Code, OpenAI SDK loops) into ``lego-rl``'s unified ``EpisodeRunner`` ->
``GroupRolloutCoordinator`` -> ``LegoRolloutWorker`` -> ``verl`` TransferQueue
pipeline with zero duplicated scheduling, retry, or provenance code.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from lego_rl.bridge.harness_proxy import LocalHarnessProxy
from lego_rl.bridge.policy_client import AbstractPolicyClient, ToolParser
from lego_rl.bridge.token_builder import ConversationTokenBuilder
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
from lego_rl.provenance.records import (
    Trajectory,
    TrajectoryMeta,
    TrajectoryRole,
    TrajectoryStatus,
)
from lego_rl.provenance.store import ProvenanceStore
from lego_rl.sandbox.clean_room import (
    CleanRoomArtifactVerifier,
    SandboxSetupHook,
    _default_prepare_sandbox,
)
from lego_rl.sandbox.spi import SandboxHandle, SandboxProvider, SandboxSpec

HarnessVerifyHook = Callable[["HarnessContext"], Awaitable[RewardResult]]
HarnessRunHook = Callable[["HarnessContext"], Awaitable[None]]


@dataclass
class HarnessContext:
    """Runtime connection & sandbox context injected into an ``AgentHarness``."""

    task: TaskSpec
    base_url: str
    session_id: str
    api_key: str = "lego-rl-local"
    model: str = "lego-rl-policy"
    seed: int | None = None
    max_turns: int = 16
    sandbox_provider: SandboxProvider | None = None
    sandbox_handle: SandboxHandle | None = None
    asgi_app: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentHarness(ABC):
    """Minimal contract for wrapping an external black-box Agent Harness for RL training.

    Implementations receive a ``HarnessContext`` containing an OpenAI-compatible
    ``base_url`` (pointing at ``LocalHarnessProxy``'s ``/sessions/{sid}/v1`` route)
    that transparently captures exact TITO ``token_ids``, ``rollout_logprobs``,
    ``rollout_topk_*`` (for ``verl`` Score Centering), and ``routed_experts``.
    """

    @abstractmethod
    async def run(self, ctx: HarnessContext) -> RewardResult:
        """Run the external agent to completion and return the verified ``RewardResult``."""

    async def close(self) -> None:
        """Optional idempotent cleanup hook called after every attempt."""


class SandboxedAgentHarness(AgentHarness):
    """Pairs any external agent runner with an isolated rollout sandbox & Clean-Room verifier.

    Workflow:
    1. Acquires a rollout sandbox from ``rollout_provider`` and runs ``prepare_rollout``.
    2. Invokes ``run_agent(ctx)`` with ``ctx.sandbox_provider`` & ``ctx.sandbox_handle`` attached.
    3. Scores the result using either a custom ``verifier(ctx)`` or
       ``CleanRoomArtifactVerifier`` (which extracts ``git diff``, immediately releases
       the dirty rollout sandbox, and runs hidden tests in a fresh clean-room sandbox).
    4. Always releases the rollout sandbox in ``finally`` on error, timeout, or cancel.
    """

    def __init__(
        self,
        rollout_provider: SandboxProvider,
        run_agent: HarnessRunHook,
        *,
        verify_provider: SandboxProvider | None = None,
        clean_room_verifier: CleanRoomArtifactVerifier | None = None,
        verifier: HarnessVerifyHook | None = None,
        prepare_rollout: SandboxSetupHook | None = None,
    ) -> None:
        self._rollout_provider = rollout_provider
        self._run_agent = run_agent
        self._custom_verifier = verifier
        self._clean_room_verifier = (
            clean_room_verifier
            if clean_room_verifier is not None
            else (None if verifier is not None else CleanRoomArtifactVerifier(verify_provider or rollout_provider))
        )
        self._prepare_rollout = prepare_rollout or _default_prepare_sandbox

    async def run(self, ctx: HarnessContext) -> RewardResult:
        spec = SandboxSpec.model_validate(ctx.task.sandbox_spec) if ctx.task.sandbox_spec else SandboxSpec()
        handle: SandboxHandle | None = None
        released_by_clean_room = False
        try:
            handle = await self._rollout_provider.acquire(spec)
            await self._prepare_rollout(self._rollout_provider, handle, ctx.task)
            ctx.sandbox_provider = self._rollout_provider
            ctx.sandbox_handle = handle

            await self._run_agent(ctx)

            if self._custom_verifier is not None:
                return await self._custom_verifier(ctx)

            assert self._clean_room_verifier is not None
            released_by_clean_room = True
            return await self._clean_room_verifier.verify_from_rollout_sandbox(
                task=ctx.task,
                rollout_provider=self._rollout_provider,
                rollout_handle=handle,
            )
        except (asyncio.CancelledError, TimeoutError):
            raise
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "sandboxed_harness", "error": str(exc)},
            )
        finally:
            if handle is not None and not released_by_clean_room:
                await self._rollout_provider.release(handle, dirty=True)


class SubprocessAgentHarness(AgentHarness):
    """Launches a black-box CLI agent subprocess wired to ``LocalHarnessProxy``.

    Passes standard OpenAI environment variables so unmodified CLI agents work
    out of the box:
    - ``OPENAI_BASE_URL`` = ``ctx.base_url`` (``http://127.0.0.1:<port>/sessions/{sid}/v1``)
    - ``OPENAI_API_KEY``  = ``ctx.api_key``
    - ``OPENAI_MODEL``    = ``ctx.model``
    - ``LEGO_SESSION_ID`` = ``ctx.session_id``
    - ``LEGO_TASK_ID``    = ``ctx.task.task_id``
    - ``LEGO_SANDBOX_ID`` = ``ctx.sandbox_handle.sandbox_id`` (when sandbox attached)
    """

    def __init__(
        self,
        command: Sequence[str] | Callable[[HarnessContext], Sequence[str]],
        *,
        verifier: HarnessVerifyHook,
        cwd: str | None = None,
        extra_env: dict[str, str] | None = None,
        timeout_s: float = 300.0,
        fail_on_nonzero_exit: bool = False,
    ) -> None:
        self._command = command
        self._verifier = verifier
        self._cwd = cwd
        self._extra_env = dict(extra_env or {})
        self._timeout_s = timeout_s
        self._fail_on_nonzero_exit = fail_on_nonzero_exit

    async def run(self, ctx: HarnessContext) -> RewardResult:
        argv = list(self._command(ctx) if callable(self._command) else self._command)
        if not argv:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "SubprocessAgentHarness received an empty command."},
            )

        env = dict(os.environ)
        env.update(self._extra_env)
        env.update(
            {
                "OPENAI_BASE_URL": ctx.base_url,
                "OPENAI_API_KEY": ctx.api_key,
                "OPENAI_MODEL": ctx.model,
                "LEGO_SESSION_ID": ctx.session_id,
                "LEGO_TASK_ID": ctx.task.task_id,
            }
        )
        if ctx.sandbox_handle is not None:
            env["LEGO_SANDBOX_ID"] = ctx.sandbox_handle.sandbox_id
            if ctx.sandbox_handle.endpoint:
                env["LEGO_SANDBOX_ENDPOINT"] = ctx.sandbox_handle.endpoint

        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self._cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=self._timeout_s)
        except (TimeoutError, asyncio.CancelledError):
            if os.name == "posix" and proc.pid is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
            else:
                proc.kill()
            await proc.wait()
            raise

        ctx.metadata["subprocess_exit_code"] = proc.returncode
        ctx.metadata["subprocess_stdout"] = stdout_b.decode("utf-8", errors="replace")[:4096]
        ctx.metadata["subprocess_stderr"] = stderr_b.decode("utf-8", errors="replace")[:4096]

        if self._fail_on_nonzero_exit and proc.returncode != 0:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={
                    "stage": "harness_subprocess",
                    "exit_code": proc.returncode,
                    "stderr": ctx.metadata["subprocess_stderr"][:1000],
                },
            )

        return await self._verifier(ctx)


class HarnessEnvironment(Environment):
    """Adapter presenting any ``AgentHarness`` to ``EpisodeRunner`` / ``GroupRolloutCoordinator``.

    Rather than driving ``reset -> step -> verify`` directly, ``EpisodeRunner``
    detects ``HarnessEnvironment``, opens a tracked session on its shared
    ``LocalHarnessProxy``, runs ``harness.run(ctx)``, and materializes the
    captured TITO ``Trajectory`` so GRPO group scheduling, retries, straggler
    cancellation, and ``verl`` ``TransferQueue`` publishing work identically.
    """

    def __init__(
        self,
        harness: AgentHarness,
        *,
        enforce_sampling_params: bool = True,
        use_tcp_server: bool = True,
        proxy_host: str = "127.0.0.1",
        proxy_port: int = 0,
        model_name: str = "lego-rl-policy",
    ) -> None:
        self.harness = harness
        self.enforce_sampling_params = enforce_sampling_params
        self.use_tcp_server = use_tcp_server
        self.proxy_host = proxy_host
        self.proxy_port = proxy_port
        self.model_name = model_name

    async def run_harness(self, ctx: HarnessContext) -> RewardResult:
        return await self.harness.run(ctx)

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        raise RuntimeError(
            "HarnessEnvironment is executed via EpisodeRunner/GroupRolloutCoordinator "
            "(backed by LocalHarnessProxy), not direct reset()/step() calls."
        )

    async def step(self, action: Action) -> StepResult:
        raise RuntimeError("HarnessEnvironment does not support direct step() calls.")

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        raise RuntimeError("HarnessEnvironment runs verification inside harness.run(ctx).")

    async def close(self) -> None:
        await self.harness.close()


def _extract_last_assistant_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            return str(msg["content"])
    return ""


def _make_harness_infra_result(
    *,
    episode_id: str,
    group_id: str,
    task_id: str,
    role: TrajectoryRole,
    trainable: bool,
    detail: str,
) -> tuple[Trajectory, TrajectorySummary, RewardResult | None]:
    traj = Trajectory(
        meta=TrajectoryMeta(
            episode_id=episode_id,
            group_id=group_id,
            task_id=task_id,
            role=role,
            trainable=trainable,
            status=TrajectoryStatus.INFRA_ERROR,
            error_detail=detail,
        ),
    )
    summary = TrajectorySummary(
        episode_id=episode_id,
        task_id=task_id,
        status=TrajectoryStatus.INFRA_ERROR.value,
    )
    return traj, summary, None


class HarnessEpisodeExecutor:
    """Executes ``HarnessEnvironment`` episodes against a shared ``LocalHarnessProxy``."""

    def __init__(
        self,
        policy_client: AbstractPolicyClient,
        token_builder: ConversationTokenBuilder,
        *,
        provenance_store: ProvenanceStore | None = None,
        tool_parser: ToolParser | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy_client = policy_client
        self._token_builder = token_builder
        self._provenance_store = provenance_store
        self._tool_parser = tool_parser
        self._clock = clock
        self._proxy: LocalHarnessProxy | None = None
        self._proxy_lock = asyncio.Lock()

    async def _ensure_proxy(self, env: HarnessEnvironment, config: Any) -> LocalHarnessProxy:
        async with self._proxy_lock:
            if self._proxy is None:
                self._proxy = LocalHarnessProxy(
                    self._policy_client,
                    self._token_builder,
                    tool_parser=self._tool_parser,
                    provenance_store=self._provenance_store,
                    session_ttl_s=max(config.episode_timeout_s + config.verify_timeout_s + 60.0, 300.0),
                    clock=self._clock,
                    record_rollout_logprobs=config.record_rollout_logprobs,
                    record_sampling_logprobs=config.record_sampling_logprobs,
                    record_stability_info=config.record_stability_info,
                )
            if env.use_tcp_server and self._proxy.base_url is None:
                await self._proxy.start_server(host=env.proxy_host, port=env.proxy_port)
            return self._proxy

    async def aclose(self) -> None:
        if self._proxy is not None:
            await self._proxy.stop_server()

    async def run_once(
        self,
        *,
        env: HarnessEnvironment,
        task: TaskSpec,
        config: Any,
        group_id: str,
        seed: int,
        role: TrajectoryRole,
        trainable: bool,
    ) -> tuple[Trajectory, TrajectorySummary, RewardResult | None]:
        episode_id = f"ep-{uuid.uuid4().hex[:10]}"
        proxy = await self._ensure_proxy(env, config)
        lease_ttl_s = max(config.episode_timeout_s + config.verify_timeout_s + 60.0, 300.0)
        sid = proxy.open_session(
            task_id=task.task_id,
            group_id=group_id,
            session_id=episode_id,
            lease_ttl_s=lease_ttl_s,
            sampling_params=config.sampling_params,
            enforce_sampling_params=env.enforce_sampling_params,
            record_rollout_logprobs=config.record_rollout_logprobs,
            record_sampling_logprobs=config.record_sampling_logprobs,
            record_stability_info=config.record_stability_info,
            max_turns=config.max_turns,
            role=role,
            trainable=trainable,
        )
        ctx = HarnessContext(
            task=task,
            base_url=proxy.session_base_url(sid),
            session_id=sid,
            model=env.model_name,
            seed=seed,
            max_turns=config.max_turns,
            asgi_app=proxy.app,
        )

        def _infra(detail: str) -> tuple[Trajectory, TrajectorySummary, RewardResult | None]:
            return _make_harness_infra_result(
                episode_id=episode_id,
                group_id=group_id,
                task_id=task.task_id,
                role=role,
                trainable=trainable,
                detail=detail,
            )

        finished = False
        try:
            reward_res = await asyncio.wait_for(
                env.run_harness(ctx),
                timeout=config.episode_timeout_s + config.verify_timeout_s,
            )
            if reward_res.status == VerifyStatus.INFRA_ERROR:
                await proxy.abort_session(sid)
                finished = True
                return _infra(f"Harness verify infrastructure error: {reward_res.diagnostics}")

            try:
                traj, messages = await proxy.afinish_session_with_messages(
                    sid,
                    reward=reward_res.reward,
                    success=reward_res.success,
                    status=TrajectoryStatus.COMPLETED,
                    reward_components=reward_res.components,
                    diagnostics=reward_res.diagnostics,
                )
            except KeyError:
                finished = True
                return _infra(f"Harness session '{sid}' expired before completion.")
            finished = True
            if not traj.turns:
                return _infra("Harness completed without issuing any tracked LLM turns.")
            summary = TrajectorySummary(
                episode_id=episode_id,
                task_id=task.task_id,
                messages=messages,
                final_text=_extract_last_assistant_text(messages),
                num_turns=len(traj.turns),
                status=traj.meta.status.value,
            )
            return traj, summary, reward_res
        except TimeoutError:
            try:
                traj, messages = await proxy.afinish_session_with_messages(
                    sid,
                    reward=0.0,
                    success=False,
                    status=TrajectoryStatus.TRUNCATED_TIMEOUT,
                    diagnostics={"timed_out": True},
                )
            except KeyError:
                finished = True
                return _infra(f"Harness session '{sid}' expired during timeout handling.")
            finished = True
            if not traj.turns:
                return _infra("Harness timed out before issuing any tracked LLM turns.")
            timeout_reward = RewardResult(
                reward=0.0,
                success=False,
                status=VerifyStatus.OK,
                diagnostics={"timed_out": True},
            )
            summary = TrajectorySummary(
                episode_id=episode_id,
                task_id=task.task_id,
                messages=messages,
                final_text=_extract_last_assistant_text(messages),
                num_turns=len(traj.turns),
                status=traj.meta.status.value,
            )
            return traj, summary, timeout_reward
        except asyncio.CancelledError:
            await proxy.abort_session(sid)
            finished = True
            raise
        except Exception as exc:
            await proxy.abort_session(sid)
            finished = True
            return _infra(f"Harness execution infrastructure error: {exc}")
        finally:
            if not finished:
                await proxy.abort_session(sid)
