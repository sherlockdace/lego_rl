"""Single-episode asynchronous rollout runner (pure ``asyncio`` coroutines).

Decouples single-episode multi-turn execution (timeouts, ``INFRA_ERROR`` retries,
resource cleanup, and provenance leak prevention) from group-level scheduling
in :mod:`lego_rl.bridge.coordinator`.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from lego_rl.bridge.harness_runner import HarnessEnvironment, HarnessEpisodeExecutor
from lego_rl.bridge.policy_client import (
    AbstractPolicyClient,
    SamplingRequest,
    ToolParser,
)
from lego_rl.bridge.token_builder import (
    ConversationTokenBuilder,
    TokenizerProtocol,
    ensure_token_builder,
    invoke_append_turn,
    truncate_prompt_tokens,
)
from lego_rl.env.protocol import (
    Environment,
    RewardResult,
    StepStatus,
    TaskSpec,
    TrajectorySummary,
    VerifyStatus,
    tools_to_openai,
)
from lego_rl.provenance.records import (
    Trajectory,
    TrajectoryMeta,
    TrajectoryRole,
    TrajectoryStatus,
    TurnEvent,
)
from lego_rl.provenance.store import ProvenanceStore

ContextCompactor = Callable[
    [list[int], list[dict[str, Any]]],
    tuple[list[int], list[dict[str, Any]]],
]

EnvSupplier = Callable[[], Awaitable[Environment]]


@dataclass(frozen=True)
class EpisodeRunConfig:
    """Execution parameters for a single multi-turn episode."""

    max_turns: int = 16
    reset_timeout_s: float = 60.0
    step_timeout_s: float = 30.0
    verify_timeout_s: float = 120.0
    episode_timeout_s: float = 300.0
    infra_error_retries: int = 2
    infra_retry_backoff_s: float = 0.0
    retry_after_first_turn: bool = True
    record_rollout_logprobs: bool = True
    record_sampling_logprobs: bool = True
    record_stability_info: bool = False
    sampling_params: dict[str, Any] | None = None
    max_prompt_tokens: int | None = None
    max_response_tokens: int | None = None
    prompt_truncation: str = "left"


class EpisodeRunner:
    """Drives one asynchronous multi-turn episode with fault isolation and cleanup."""

    def __init__(
        self,
        policy_client: AbstractPolicyClient | None,
        tokenizer: ConversationTokenBuilder | TokenizerProtocol,
        *,
        provenance_store: ProvenanceStore | None = None,
        context_compactor: ContextCompactor | None = None,
        tool_parser: ToolParser | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Drive steps with policy_client or run independent harnesses when it is None.

        tokenizer, context_compactor, tool_parser and provenance_store serve tracked
        model turns. clock gives monotonic seconds for the episode deadline.
        """
        self._policy_client = policy_client
        self._token_builder = ensure_token_builder(tokenizer)
        self._provenance_store = provenance_store
        self._context_compactor = context_compactor
        self._tool_parser = tool_parser
        self._clock = clock
        self._harness_executor = HarnessEpisodeExecutor(
            policy_client=self._policy_client,
            token_builder=self._token_builder,
            provenance_store=self._provenance_store,
            tool_parser=self._tool_parser,
            clock=self._clock,
        )

    async def aclose(self) -> None:
        """Stop the shared ``LocalHarnessProxy`` server (if started)."""
        await self._harness_executor.aclose()

    async def cleanup_provenance(self, trajectory: Trajectory) -> None:
        """Delete all sidecar provenance records referenced by ``trajectory``."""
        if self._provenance_store is None:
            return
        seq_ids = [ref.sequence_id for ref in trajectory.provenance_refs]
        if seq_ids:
            await self._provenance_store.delete(seq_ids)

    async def run_with_retries(
        self,
        *,
        initial_env: Environment,
        retry_env_supplier: EnvSupplier,
        task: TaskSpec,
        config: EpisodeRunConfig,
        group_id: str,
        seed: int,
        role: TrajectoryRole = TrajectoryRole.PRIMARY,
        trainable: bool = True,
    ) -> tuple[Trajectory, TrajectorySummary, RewardResult | None]:
        """Run task in initial_env under config and return its trajectory, summary and optional score.

        Use retry_env_supplier for infrastructure retries and offset seed on each attempt.
        Preserve group_id, role and trainable across attempts. Close each acquired environment.
        """
        last_result: tuple[Trajectory, TrajectorySummary, RewardResult | None] | None = None
        max_attempts = 1 + config.infra_error_retries

        hard_watchdog_s = (
            config.reset_timeout_s
            + config.episode_timeout_s
            + config.verify_timeout_s
            + config.step_timeout_s
        )

        for attempt in range(max_attempts):
            if attempt > 0 and config.infra_retry_backoff_s > 0:
                await asyncio.sleep(config.infra_retry_backoff_s * (2 ** (attempt - 1)))
            env: Environment | None = None
            try:
                env = initial_env if attempt == 0 else await retry_env_supplier()
                traj, summary, reward_res = await asyncio.wait_for(
                    self.run_once(
                        env=env,
                        task=task,
                        config=config,
                        group_id=group_id,
                        seed=seed + attempt * 100_000,
                        role=role,
                        trainable=trainable,
                    ),
                    timeout=hard_watchdog_s,
                )
                # Without tracking the external agent may already have acted.
                before_sampling = self._policy_client is not None and not traj.turns and summary.num_turns == 0
            except Exception as exc:
                if self._policy_client is None and env is not None and not isinstance(env, HarnessEnvironment):
                    raise  # Missing policy is a configuration error. Retrying cannot fix it.
                # A watchdog or unexpected exception loses the partial trajectory.
                # Only a failed allocation is known to have preceded all actions.
                before_sampling = env is None
                if before_sampling:
                    detail = f"Replacement environment allocation failed: {exc!r}"
                elif isinstance(exc, TimeoutError):
                    detail = f"Episode watchdog timed out after {hard_watchdog_s:.1f}s"
                else:
                    detail = f"Unhandled episode infrastructure error: {exc}"
                traj, summary, reward_res = self._make_infra_result(
                    episode_id=f"ep-{uuid.uuid4().hex[:10]}",
                    group_id=group_id,
                    task_id=task.task_id,
                    role=role,
                    trainable=trainable,
                    detail=detail,
                )
            finally:
                if env is not None:
                    try:
                        await env.close()
                    except Exception:
                        pass

            if traj.meta.status != TrajectoryStatus.INFRA_ERROR:
                return traj, summary, reward_res

            await self.cleanup_provenance(traj)
            last_result = (traj, summary, reward_res)
            if not before_sampling and not config.retry_after_first_turn:
                return last_result

        assert last_result is not None
        return last_result

    async def run_once(
        self,
        *,
        env: Environment,
        task: TaskSpec,
        config: EpisodeRunConfig,
        group_id: str,
        seed: int,
        role: TrajectoryRole = TrajectoryRole.PRIMARY,
        trainable: bool = True,
    ) -> tuple[Trajectory, TrajectorySummary, RewardResult | None]:
        """Run task once in env with config and seed, returning trajectory, summary and optional score.

        Use group_id, role and trainable to label the trajectory. Verify completed
        work when the interaction budget expires. The caller closes the environment.
        """
        if isinstance(env, HarnessEnvironment):
            return await self._harness_executor.run_once(
                env=env,
                task=task,
                config=config,
                group_id=group_id,
                seed=seed,
                role=role,
                trainable=trainable,
            )

        if self._policy_client is None:
            raise ValueError("Step-based environments require a policy_client.")

        episode_id = f"ep-{uuid.uuid4().hex[:10]}"
        turns: list[TurnEvent] = []
        allocated_sequence_ids: list[str] = []
        step_rewards: list[float] = []
        messages: list[dict[str, Any]] = []
        final_text = ""

        def _infra(detail: str) -> tuple[Trajectory, TrajectorySummary, RewardResult | None]:
            return self._make_infra_result(
                episode_id=episode_id,
                group_id=group_id,
                task_id=task.task_id,
                role=role,
                trainable=trainable,
                detail=detail,
                turns=turns,
                messages=messages,
                final_text=final_text,
                step_rewards=step_rewards,
            )

        try:
            init_obs, tools = await asyncio.wait_for(
                env.reset(task, seed=seed),
                timeout=config.reset_timeout_s,
            )
        except Exception as exc:
            return _infra(f"Environment reset failed: {exc}")

        messages.extend(init_obs.messages)
        prompt_token_ids = self._token_builder.encode_messages(messages, tools=tools)
        openai_tools = tools_to_openai(tools)

        deadline = self._clock() + config.episode_timeout_s
        status = TrajectoryStatus.TRUNCATED_TURNS
        saw_task_error = False
        saw_step_timeout = False
        accumulated_response_tokens = 0
        succeeded = False

        try:
            for turn_index in range(config.max_turns):
                if self._context_compactor is not None:
                    prompt_token_ids, messages = self._context_compactor(prompt_token_ids, messages)

                request_messages = messages
                if config.max_prompt_tokens is not None and len(prompt_token_ids) > config.max_prompt_tokens:
                    if turn_index == 0:
                        try:
                            prompt_token_ids = truncate_prompt_tokens(
                                prompt_token_ids,
                                config.max_prompt_tokens,
                                config.prompt_truncation,
                            )
                            request_messages = None
                        except ValueError as exc:
                            return _infra(str(exc))
                    else:
                        status = TrajectoryStatus.TRUNCATED_LENGTH
                        break

                req = SamplingRequest(
                    request_id=episode_id,
                    prompt_token_ids=prompt_token_ids,
                    sampling_params=dict(config.sampling_params or {}),
                    record_rollout_logprobs=config.record_rollout_logprobs,
                    record_sampling_logprobs=config.record_sampling_logprobs,
                    record_stability_info=config.record_stability_info,
                    enable_tool_parser=bool(tools),
                    messages=request_messages,
                    remaining_response_tokens=(
                        config.max_response_tokens - accumulated_response_tokens
                        if config.max_response_tokens is not None else None
                    ),
                    tools=openai_tools,
                )
                remaining = deadline - self._clock()
                if remaining <= 0:
                    status = TrajectoryStatus.TRUNCATED_TIMEOUT
                    break
                budget = asyncio.timeout(remaining)
                try:
                    async with budget:
                        sample_out = await self._policy_client.sample_turn(req, turn_index=turn_index)
                except Exception as exc:
                    if isinstance(exc, TimeoutError) and budget.expired():
                        status = TrajectoryStatus.TRUNCATED_TIMEOUT
                        break
                    return _infra(f"Policy sampling failed on turn {turn_index}: {exc!r}")
                ref = sample_out.record.provenance_ref
                if budget.expired() or self._clock() >= deadline:
                    # A client can return a late sample even after cancellation.
                    if ref is not None and self._provenance_store is not None:
                        await self._provenance_store.delete([ref.sequence_id])
                    status = TrajectoryStatus.TRUNCATED_TIMEOUT
                    break
                if ref is not None:
                    allocated_sequence_ids.append(ref.sequence_id)
                final_text = sample_out.text
                accumulated_response_tokens += len(sample_out.record.gen_token_ids)

                action = self._policy_client.to_action(
                    sample_out,
                    tool_parser=self._tool_parser if tools else None,
                )
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": sample_out.text}
                if action.tool_calls:
                    assistant_msg["tool_calls"] = [tc.to_openai_dict() for tc in action.tool_calls]
                messages.append(assistant_msg)

                if self._clock() >= deadline:
                    turns.append(TurnEvent(sampling=sample_out.record, done=True))
                    status = TrajectoryStatus.TRUNCATED_TIMEOUT
                    break
                if sample_out.stop_reason == "length":
                    turns.append(TurnEvent(sampling=sample_out.record, done=True))
                    status = TrajectoryStatus.TRUNCATED_LENGTH
                    break

                # Once dispatched, let the action settle under its RPC timeout before verification.
                try:
                    step_res = await asyncio.wait_for(
                        env.step(action),
                        timeout=config.step_timeout_s,
                    )
                except TimeoutError:
                    turns.append(TurnEvent(sampling=sample_out.record, done=True))
                    return _infra(f"Step {turn_index} RPC timed out after {config.step_timeout_s}s")
                except Exception as exc:
                    turns.append(TurnEvent(sampling=sample_out.record, done=True))
                    return _infra(f"Step {turn_index} raised error: {exc}")

                if step_res.status == StepStatus.INFRA_ERROR:
                    turns.append(TurnEvent(sampling=sample_out.record, done=True))
                    return _infra(
                        step_res.error_detail or f"Environment reported INFRA_ERROR on step {turn_index}"
                    )

                if step_res.status == StepStatus.TASK_ERROR:
                    saw_task_error = True
                elif step_res.status == StepStatus.TIMEOUT:
                    saw_step_timeout = True

                obs_messages = step_res.observation.messages
                messages.extend(obs_messages)
                token_update = invoke_append_turn(
                    self._token_builder,
                    sample_out.record.prompt_token_ids,
                    sample_out.record.gen_token_ids,
                    obs_messages,
                    stop_reason=sample_out.stop_reason,
                    history_messages=messages,
                    tools=tools,
                )
                turn_record = sample_out.record
                if token_update.trimmed_gen_tokens > 0:
                    turn_record = turn_record.trim_trailing_gen_tokens(token_update.trimmed_gen_tokens)
                    accumulated_response_tokens -= token_update.trimmed_gen_tokens
                step_rewards.append(step_res.step_reward)

                turns.append(
                    TurnEvent(
                        sampling=turn_record,
                        obs_token_ids=token_update.obs_token_ids,
                        step_reward=step_res.step_reward,
                        done=step_res.done,
                        step_metrics=dict(step_res.metrics),
                    )
                )

                prompt_token_ids = token_update.next_prompt_ids
                accumulated_response_tokens += len(token_update.obs_token_ids)

                if self._clock() >= deadline:
                    status = TrajectoryStatus.TRUNCATED_TIMEOUT
                    break

                if step_res.done:
                    if saw_step_timeout:
                        status = TrajectoryStatus.TRUNCATED_TIMEOUT
                    elif saw_task_error:
                        status = TrajectoryStatus.ENV_TASK_ERROR
                    else:
                        status = TrajectoryStatus.COMPLETED
                    break

                if (
                    config.max_response_tokens is not None
                    and accumulated_response_tokens >= config.max_response_tokens
                ):
                    status = TrajectoryStatus.TRUNCATED_LENGTH
                    break

            summary = TrajectorySummary(
                task_id=task.task_id,
                messages=messages,
                final_text=final_text,
                num_turns=len(turns),
                step_rewards=step_rewards,
            )

            try:
                reward_res = await asyncio.wait_for(
                    env.verify(summary),
                    timeout=config.verify_timeout_s,
                )
            except TimeoutError:
                return _infra(f"Verifier timed out after {config.verify_timeout_s}s")
            except Exception as exc:
                return _infra(f"Verifier raised error: {exc}")

            if reward_res.status != VerifyStatus.OK:
                return _infra(f"Verifier returned {reward_res.status.value}: {reward_res.diagnostics}")

            traj = Trajectory(
                meta=TrajectoryMeta(
                    episode_id=episode_id,
                    group_id=group_id,
                    task_id=task.task_id,
                    role=role,
                    trainable=trainable and bool(turns),
                    status=status,
                ),
                turns=turns,
                reward=reward_res.reward + sum(step_rewards),
                reward_components=dict(reward_res.components),
                success=reward_res.success,
                diagnostics=dict(reward_res.diagnostics),
            )
            succeeded = True
            return traj, summary, reward_res
        finally:
            if not succeeded and self._provenance_store is not None and allocated_sequence_ids:
                await self._provenance_store.delete(list(allocated_sequence_ids))
                allocated_sequence_ids.clear()

    @staticmethod
    def _make_infra_result(
        *,
        episode_id: str,
        group_id: str,
        task_id: str,
        role: TrajectoryRole,
        trainable: bool,
        detail: str,
        turns: list[TurnEvent] | None = None,
        messages: list[dict[str, Any]] | None = None,
        final_text: str = "",
        step_rewards: list[float] | None = None,
    ) -> tuple[Trajectory, TrajectorySummary, RewardResult | None]:
        turn_list = list(turns) if turns is not None else []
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
            turns=turn_list,
            reward=None,
        )
        summary = TrajectorySummary(
            task_id=task_id,
            messages=list(messages) if messages is not None else [],
            final_text=final_text,
            num_turns=len(turn_list),
            step_rewards=list(step_rewards) if step_rewards is not None else [],
        )
        return traj, summary, None
