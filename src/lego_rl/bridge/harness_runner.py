"""Run external agents with optional policy tracing and sandbox isolation."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Awaitable, Callable, Sequence
import contextlib
from dataclasses import dataclass, field
import inspect
import os
import time
from typing import Any
import uuid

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
from lego_rl.env.verifier import Verifier, VerifyContext
from lego_rl.provenance.records import (
    Trajectory,
    TrajectoryMeta,
    TrajectoryRole,
    TrajectoryStatus,
)
from lego_rl.provenance.store import ProvenanceStore
from lego_rl.sandbox.shell import SandboxSetupHook
from lego_rl.sandbox.spi import (
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    kill_process_tree,
    read_stream_bounded,
    scrub_sensitive_env,
)

HarnessVerifyHook = (
    Verifier
    | Callable[["HarnessContext"], RewardResult | Awaitable[RewardResult]]
    | Callable[[VerifyContext], RewardResult | Awaitable[RewardResult]]
)
HarnessRunHook = Callable[["HarnessContext"], Awaitable[None]]


@dataclass
class HarnessContext:
    """Runtime connection & sandbox context injected into an ``AgentHarness``."""

    task: TaskSpec
    base_url: str | None
    session_id: str
    api_key: str = "lego-rl-local"
    model: str = "lego-rl-policy"
    seed: int | None = None
    max_turns: int = 16
    episode_timeout_s: float | None = None
    sandbox_provider: SandboxProvider | None = None
    sandbox_handle: SandboxHandle | None = None
    asgi_app: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def state(self) -> dict[str, Any]:
        """Alias of ``metadata`` matching ``VerifyContext.state``."""
        return self.metadata

    def to_verify_context(self) -> VerifyContext:
        """Project this ``HarnessContext`` into a unified ``VerifyContext``."""
        return VerifyContext(
            task=self.task,
            summary=TrajectorySummary(task_id=self.task.task_id, metadata=dict(self.metadata)),
            state=self.metadata,
            sandbox_provider=self.sandbox_provider,
            sandbox_handle=self.sandbox_handle,
        )


async def _invoke_harness_verifier(verifier: HarnessVerifyHook, ctx: HarnessContext) -> RewardResult:
    if isinstance(verifier, Verifier):
        return await verifier.verify(ctx.to_verify_context())
    fn: Any = verifier
    res = fn(ctx)
    if inspect.isawaitable(res):
        return await res
    return res


class AgentHarness(ABC):
    """External agent contract shared by standalone evaluation and training.

    The agent owns its model calls, tools and retry logic. A supplied policy
    exposes a tracked Chat Completions endpoint through ``ctx.base_url``.
    An external agent can return a verified score without using that endpoint.
    """

    @abstractmethod
    async def run(self, ctx: HarnessContext) -> RewardResult:
        """Run the external agent to completion and return the verified ``RewardResult``."""

    async def close(self) -> None:
        """Optional idempotent cleanup hook called after every attempt."""


class SandboxedAgentHarness(AgentHarness):
    """Pairs any external agent runner (callable or ``AgentHarness``) with an isolated sandbox & ``Verifier``.

    Workflow:
    1. Acquires a rollout sandbox from ``rollout_provider`` and runs optional ``prepare_rollout``.
    2. Invokes ``run_agent(ctx)`` with ``ctx.sandbox_provider`` & ``ctx.sandbox_handle`` attached.
    3. Evaluates the episode via the unified ``verifier`` (e.g. ``CleanRoomVerifier`` or any
       custom ``Verifier`` / async callable).
    4. Always releases the rollout sandbox in ``finally`` if not already released by ``verifier``.
    """

    def __init__(
        self,
        rollout_provider: SandboxProvider,
        run_agent: HarnessRunHook,
        *,
        verifier: HarnessVerifyHook,
        prepare_rollout: SandboxSetupHook | None = None,
    ) -> None:
        self._rollout_provider = rollout_provider
        self._run_agent = run_agent
        self._verifier = verifier
        self._prepare_rollout = prepare_rollout

    async def run(self, ctx: HarnessContext) -> RewardResult:
        """Run the agent in ctx's sandbox and return its score or an infrastructure failure.

        Only expiration of the agent's own budget permits verification of partial work.
        """
        spec = SandboxSpec.model_validate(ctx.task.sandbox_spec) if ctx.task.sandbox_spec else SandboxSpec()
        handle: SandboxHandle | None = None
        try:
            handle = await self._rollout_provider.acquire(spec)
            if self._prepare_rollout is not None:
                maybe = self._prepare_rollout(self._rollout_provider, handle, ctx.task)
                if inspect.isawaitable(maybe):
                    await maybe
            ctx.sandbox_provider = self._rollout_provider
            ctx.sandbox_handle = handle

            seconds = ctx.episode_timeout_s
            budget = asyncio.timeout(seconds if seconds and seconds > 0 else None)
            try:
                async with budget:
                    await self._run_agent(ctx)
            except TimeoutError:
                if not budget.expired():
                    raise
            if budget.expired():
                ctx.metadata["agent_timed_out"] = True

            return await _invoke_harness_verifier(self._verifier, ctx)
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "sandboxed_harness", "error": str(exc)},
            )
        finally:
            if handle is not None and not ctx.to_verify_context().rollout_sandbox_released:
                await self._rollout_provider.release(handle, dirty=True)


class SubprocessAgentHarness(AgentHarness):
    """Launch a CLI agent with task and session IDs and optional sandbox details.

    When a policy proxy is available, point the CLI at its OpenAI-compatible
    endpoint via OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL.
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
        max_output_bytes: int = 65536,
        scrub_host_env: bool = True,
    ) -> None:
        self._command = command
        self._verifier = verifier
        self._cwd = cwd
        self._extra_env = dict(extra_env or {})
        self._timeout_s = timeout_s
        self._fail_on_nonzero_exit = fail_on_nonzero_exit
        self._max_output_bytes = max_output_bytes
        self._scrub_host_env = scrub_host_env

    async def run(self, ctx: HarnessContext) -> RewardResult:
        """Run the CLI with ctx and pass its bounded output to the verifier."""
        argv = list(self._command(ctx) if callable(self._command) else self._command)
        if not argv:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "SubprocessAgentHarness received an empty command."},
            )

        env = scrub_sensitive_env(dict(os.environ)) if self._scrub_host_env else dict(os.environ)
        env.update(self._extra_env)
        env.update(LEGO_SESSION_ID=ctx.session_id, LEGO_TASK_ID=ctx.task.task_id)
        if ctx.base_url is not None:
            env.update(OPENAI_BASE_URL=ctx.base_url, OPENAI_API_KEY=ctx.api_key, OPENAI_MODEL=ctx.model)
        if ctx.sandbox_handle is not None:
            env["LEGO_SANDBOX_ID"] = ctx.sandbox_handle.sandbox_id
            if ctx.sandbox_handle.endpoint:
                env["LEGO_SANDBOX_ENDPOINT"] = ctx.sandbox_handle.endpoint

        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self._cwd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )

        async def _communicate_bounded() -> tuple[bytes, bytes]:
            out_b, err_b, _ = await asyncio.gather(
                read_stream_bounded(proc.stdout, self._max_output_bytes),
                read_stream_bounded(proc.stderr, self._max_output_bytes),
                proc.wait(),
            )
            return out_b, err_b

        try:
            stdout_b, stderr_b = await asyncio.wait_for(_communicate_bounded(), timeout=self._timeout_s)
        except (TimeoutError, asyncio.CancelledError):
            kill_process_tree(proc)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            raise

        ctx.metadata["subprocess_exit_code"] = proc.returncode
        ctx.metadata["subprocess_stdout"] = stdout_b[: self._max_output_bytes].decode("utf-8", errors="replace")
        ctx.metadata["subprocess_stderr"] = stderr_b[: self._max_output_bytes].decode("utf-8", errors="replace")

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

        return await _invoke_harness_verifier(self._verifier, ctx)


class HarnessEnvironment(Environment):
    """Adapter presenting any ``AgentHarness`` to ``EpisodeRunner`` / ``GroupRolloutCoordinator``.

    The harness owns the loop and verification. A policy client optionally
    supplies tracked sampling for callers that need token trajectories.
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
        """Reject direct resets. The Harness receives task and seed in its context."""
        raise RuntimeError("Use run_harness(ctx) to execute a HarnessEnvironment.")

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


class HarnessEpisodeExecutor:
    """Executes ``HarnessEnvironment`` episodes with optional model tracing."""

    def __init__(
        self,
        policy_client: AbstractPolicyClient | None,
        token_builder: ConversationTokenBuilder,
        *,
        provenance_store: ProvenanceStore | None = None,
        tool_parser: ToolParser | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Use policy_client and token_builder for tracing, or None for independent execution.

        provenance_store and tool_parser serve tracked turns. clock supplies lease times.
        """
        self._policy_client = policy_client
        self._token_builder = token_builder
        self._provenance_store = provenance_store
        self._tool_parser = tool_parser
        self._clock = clock
        self._proxy: LocalHarnessProxy | None = None
        self._proxy_lock = asyncio.Lock()

    async def _ensure_proxy(self, env: HarnessEnvironment, config: Any) -> LocalHarnessProxy | None:
        """Provide a shared proxy for env with config defaults only when a policy was supplied."""
        if self._policy_client is None:
            return None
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
        """Run env on task with config and seed, returning trajectory, summary and verified score.

        group_id and role identify the run. Only tracked turns can be trainable.
        """
        episode_id = f"ep-{uuid.uuid4().hex[:10]}"
        proxy = await self._ensure_proxy(env, config)
        if proxy is not None:
            lease_ttl_s = max(config.reset_timeout_s + config.episode_timeout_s + config.verify_timeout_s + 60.0, 300.0)
            proxy.open_session(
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
                max_prompt_tokens=config.max_prompt_tokens,
                max_response_tokens=config.max_response_tokens,
                prompt_truncation=config.prompt_truncation,
                role=role,
                trainable=trainable,
            )
        ctx = HarnessContext(
            task=task,
            base_url=proxy.session_base_url(episode_id) if proxy else None,
            session_id=episode_id,
            model=env.model_name,
            seed=seed,
            max_turns=config.max_turns,
            episode_timeout_s=config.episode_timeout_s,
            asgi_app=proxy.app if proxy else None,
        )

        meta = TrajectoryMeta(
            episode_id=episode_id, group_id=group_id, task_id=task.task_id, role=role, trainable=False
        )

        def _infra(detail: str) -> tuple[Trajectory, TrajectorySummary, None]:
            """Report detail without a score and preserve the number of tracked turns for retry policy."""
            count = proxy.get_session_turn_count(episode_id) if proxy else 0
            meta.status = TrajectoryStatus.INFRA_ERROR
            meta.error_detail = detail
            return Trajectory(meta=meta), TrajectorySummary(task_id=task.task_id, num_turns=count), None

        hard_limit = config.reset_timeout_s + config.episode_timeout_s + config.verify_timeout_s
        try:
            reward_res = await asyncio.wait_for(env.run_harness(ctx), timeout=hard_limit)
            truncated, error = proxy.get_session_diagnostics(episode_id) if proxy else (False, None)
            if error is not None:
                return _infra(error)
            if reward_res.status != VerifyStatus.OK:
                return _infra(f"Harness verify returned {reward_res.status.value}: {reward_res.diagnostics}")

            if ctx.metadata.get("agent_timed_out"):
                meta.status = TrajectoryStatus.TRUNCATED_TIMEOUT
            elif truncated:
                meta.status = TrajectoryStatus.TRUNCATED_LENGTH

            if proxy is None:
                traj = Trajectory(
                    meta=meta,
                    reward=reward_res.reward,
                    success=reward_res.success,
                    reward_components=reward_res.components,
                    diagnostics=reward_res.diagnostics,
                )
                return traj, TrajectorySummary(task_id=task.task_id), reward_res

            traj, messages = await proxy.afinish_session_with_messages(
                episode_id,
                reward=reward_res.reward,
                success=reward_res.success,
                status=meta.status,
                reward_components=reward_res.components,
                diagnostics=reward_res.diagnostics,
            )
            if not traj.turns:
                traj.meta.trainable = False
            summary = TrajectorySummary(
                task_id=task.task_id,
                messages=messages,
                final_text=_extract_last_assistant_text(messages),
                num_turns=len(traj.turns),
            )
            return traj, summary, reward_res
        except TimeoutError:
            return _infra(f"Harness timed out without verification (watchdog limit {hard_limit:.1f}s)")
        except Exception as exc:
            return _infra(f"Harness execution infrastructure error: {exc}")
        finally:
            if proxy is not None:
                # Idempotent after finish, also releases records on failure or cancellation.
                await proxy.abort_session(episode_id)
