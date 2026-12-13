"""Group-level coroutine rollout scheduler (pure ``asyncio``).

Focuses strictly on group orchestration: batch ``EnvGroupBuilder`` allocation,
oversampling early cutoff, Partial-Group Fallback, ``BASELINE_PROBE`` extra
sampling, staleness filtering, and group-level reward hooks. Single-episode
execution lives in :mod:`lego_rl.bridge.episode`.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lego_rl.bridge.episode import ContextCompactor, EpisodeRunConfig, EpisodeRunner
from lego_rl.bridge.policy_client import AbstractPolicyClient, ToolParser
from lego_rl.bridge.rollout_logger import RolloutJsonlLogger
from lego_rl.bridge.token_builder import ConversationTokenBuilder, TokenizerProtocol
from lego_rl.env.protocol import (
    EnvGroupBuilder,
    Environment,
    RewardResult,
    TaskSpec,
    TrajectorySummary,
    VerifyStatus,
)
from lego_rl.env.verifier import aggregate_metrics
from lego_rl.provenance.records import (
    Trajectory,
    TrajectoryGroup,
    TrajectoryRole,
    TrajectoryStatus,
)
from lego_rl.provenance.store import ProvenanceStore

_EpisodeOutcome = tuple[Trajectory, TrajectorySummary, RewardResult | None]
_ALLOCATION_ERRORS = (TimeoutError, ConnectionError, httpx.HTTPError)


class RolloutConfig(BaseModel):
    """Configuration governing group rollout concurrency, timeouts, and retries."""

    model_config = ConfigDict(allow_inf_nan=False)

    group_size: int = Field(default=8, gt=0)
    oversample_size: int | None = None
    min_group_size: int | None = None
    baseline_probe_count: int = Field(default=0, ge=0)
    max_turns: int = Field(default=16, gt=0)
    reset_timeout_s: float = Field(default=60.0, gt=0)
    step_timeout_s: float = Field(default=30.0, gt=0)
    verify_timeout_s: float = Field(default=120.0, gt=0)
    episode_timeout_s: float = Field(default=300.0, gt=0)
    infra_error_retries: int = Field(default=2, ge=0)
    infra_retry_backoff_s: float = Field(default=0.0, ge=0)
    retry_after_first_turn: bool = True
    max_staleness: int | None = Field(default=None, ge=0)
    record_rollout_logprobs: bool = True
    record_sampling_logprobs: bool = True
    record_stability_info: bool = False
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    max_prompt_tokens: int | None = Field(default=None, gt=0)
    max_response_tokens: int | None = Field(default=None, gt=0)
    prompt_truncation: Literal["left", "right", "error"] = "left"

    @model_validator(mode="after")
    def _validate_group_bounds(self) -> RolloutConfig:
        if self.oversample_size is not None and self.oversample_size < self.group_size:
            raise ValueError(
                f"oversample_size ({self.oversample_size}) must be >= group_size ({self.group_size})."
            )
        if self.min_group_size is not None:
            if self.min_group_size <= 0 or self.min_group_size > self.group_size:
                raise ValueError(
                    f"min_group_size ({self.min_group_size}) must be in [1, {self.group_size}]."
                )
        return self

    @property
    def effective_launch_size(self) -> int:
        return self.oversample_size if self.oversample_size is not None else self.group_size

    @property
    def effective_min_group_size(self) -> int:
        return self.min_group_size if self.min_group_size is not None else self.group_size

    def to_episode_config(self) -> EpisodeRunConfig:
        return EpisodeRunConfig(
            max_turns=self.max_turns,
            reset_timeout_s=self.reset_timeout_s,
            step_timeout_s=self.step_timeout_s,
            verify_timeout_s=self.verify_timeout_s,
            episode_timeout_s=self.episode_timeout_s,
            infra_error_retries=self.infra_error_retries,
            infra_retry_backoff_s=self.infra_retry_backoff_s,
            retry_after_first_turn=self.retry_after_first_turn,
            record_rollout_logprobs=self.record_rollout_logprobs,
            record_sampling_logprobs=self.record_sampling_logprobs,
            record_stability_info=self.record_stability_info,
            sampling_params=dict(self.sampling_params),
            max_prompt_tokens=self.max_prompt_tokens,
            max_response_tokens=self.max_response_tokens,
            prompt_truncation=self.prompt_truncation,
        )


class GroupRolloutResult(BaseModel):
    """Result returned by ``GroupRolloutCoordinator.run_group()``."""

    group: TrajectoryGroup
    is_valid_group: bool
    # Keep only scalar outcomes across the group filter. None denotes a failed primary.
    primary_scores: list[RewardResult | None] = Field(default_factory=list)
    scored_turns: int = 0
    dropped_infra_errors: int = 0
    dropped_stale: int = 0
    cancelled_stragglers: int = 0
    baseline_reward_mean: float | None = None
    infra_error_details: list[str] = Field(default_factory=list)


async def _score_group(
    task: TaskSpec,
    builder: EnvGroupBuilder,
    outcomes: list[_EpisodeOutcome],
    config: RolloutConfig,
) -> list[_EpisodeOutcome]:
    """Apply builder's group judge to task and return outcomes with updated scores.

    Retry the same group under config's verification timeout and retry policy.
    Update trajectories in place and mark unavailable scores as infrastructure errors.
    """
    if not outcomes:
        return []
    results = [r for _, _, r in outcomes if r is not None]
    summaries = [summary for _, summary, _ in outcomes]
    retries = config.infra_error_retries if config.retry_after_first_turn else 0
    detail = ""
    scores: list[RewardResult | None] = [None] * len(outcomes)
    best_count = -1
    for attempt in range(retries + 1):
        if attempt and config.infra_retry_backoff_s:
            await asyncio.sleep(config.infra_retry_backoff_s * 2 ** (attempt - 1))
        try:
            async with asyncio.timeout(config.verify_timeout_s):
                adjusted = await builder.compute_group_rewards(task, results, summaries)
            if len(adjusted) != len(outcomes) or not all(isinstance(r, RewardResult) for r in adjusted):
                raise ValueError("compute_group_rewards must return one RewardResult per trajectory")
            # Relative scores must come from a single judge call.
            valid_count = sum(r.status == VerifyStatus.OK for r in adjusted)
            if valid_count >= best_count:
                scores = list(adjusted)
                best_count = valid_count
            if valid_count == len(outcomes):
                break
        except Exception as exc:  # noqa: BLE001 - isolate third-party group judges
            detail = f"Group judge failed: {type(exc).__name__}: {exc}"

    scored: list[_EpisodeOutcome] = []
    for (traj, summary, _), score in zip(outcomes, scores, strict=True):
        if score is None or score.status != VerifyStatus.OK:
            traj.meta.status = TrajectoryStatus.INFRA_ERROR
            traj.meta.error_detail = (
                detail if score is None else f"Group judge returned {score.status.value}: {score.diagnostics}"
            )
            traj.reward = traj.success = None
            traj.reward_components = {}
            traj.diagnostics = dict(score.diagnostics) if score is not None else {}
            scored.append((traj, summary, None))
        else:
            traj.reward = score.reward + traj.total_step_reward
            traj.reward_components = dict(score.components)
            traj.success = score.success
            traj.diagnostics = dict(score.diagnostics)
            scored.append((traj, summary, score))
    return scored


class GroupRolloutCoordinator:
    """Schedules concurrent episode coroutines for a ``TaskSpec`` group."""

    def __init__(
        self,
        policy_client: AbstractPolicyClient | None,
        tokenizer: ConversationTokenBuilder | TokenizerProtocol,
        *,
        provenance_store: ProvenanceStore | None = None,
        context_compactor: ContextCompactor | None = None,
        tool_parser: ToolParser | None = None,
        episode_runner: EpisodeRunner | None = None,
        rollout_logger: RolloutJsonlLogger | None = None,
    ) -> None:
        """Use episode_runner or build one with policy_client and tokenizer.

        Omit the policy for self-contained harnesses. provenance_store, context_compactor
        and tool_parser configure tracked turns. rollout_logger receives group diagnostics.
        """
        self._runner = episode_runner or EpisodeRunner(
            policy_client=policy_client,
            tokenizer=tokenizer,
            provenance_store=provenance_store,
            context_compactor=context_compactor,
            tool_parser=tool_parser,
        )
        self._rollout_logger = rollout_logger

    async def aclose(self) -> None:
        """Release any background resources owned by the underlying ``EpisodeRunner``."""
        await self._runner.aclose()

    async def run_group(
        self,
        task: TaskSpec,
        group_builder: EnvGroupBuilder,
        config: RolloutConfig,
        *,
        group_id: str | None = None,
        current_step: int | None = None,
        partition: str = "train",
    ) -> GroupRolloutResult:
        """Run task with group_builder under config and return a filtered GroupRolloutResult.

        group_id identifies the group (generated if absent), current_step enables
        staleness checks, and partition labels debug logs. Releases discarded records.
        """
        gid = group_id or f"grp-{task.task_id}-{uuid.uuid4().hex[:8]}"
        ep_cfg = config.to_episode_config()

        async def _make_envs(size: int, retries: int = 0) -> list[Environment]:
            """Allocate size environments as a batch, allowing retries on infrastructure failures."""
            for attempt in range(retries + 1):
                try:
                    async with asyncio.timeout(config.reset_timeout_s):
                        envs = await group_builder.make_envs(task, group_size=size)
                    break
                except _ALLOCATION_ERRORS:
                    if attempt == retries:
                        raise
                    if config.infra_retry_backoff_s:
                        await asyncio.sleep(config.infra_retry_backoff_s * 2**attempt)
            if len(envs) != size:
                await asyncio.gather(*(env.close() for env in envs), return_exceptions=True)
                raise ValueError(f"make_envs returned {len(envs)} environments, expected {size}")
            return envs

        async def _retry_env() -> Environment:
            """Return one replacement within the episode runner's own retry budget."""
            return (await _make_envs(1))[0]

        primary_envs: list[Environment] = []
        probe_envs: list[Environment] = []
        allocation_drops = 0
        infra_details: list[str] = []
        try:
            primary_envs = await _make_envs(config.effective_launch_size, config.infra_error_retries)
            if config.baseline_probe_count:
                probe_envs = await _make_envs(config.baseline_probe_count, config.infra_error_retries)
        except _ALLOCATION_ERRORS as exc:
            # An unavailable optional probe must not discard a healthy primary batch.
            role = "probe" if primary_envs else "primary"
            allocation_drops = config.baseline_probe_count if primary_envs else config.group_size
            infra_details.append(f"make_envs ({role}) failed: {exc!r}")
        except BaseException:
            await asyncio.gather(*(env.close() for env in primary_envs), return_exceptions=True)
            raise

        def _launch(
            envs: list[Environment], role: TrajectoryRole, seed_offset: int
        ) -> list[asyncio.Task[_EpisodeOutcome]]:
            """Start one episode per item in envs with the given role and seed_offset."""
            return [
                asyncio.create_task(
                    self._runner.run_with_retries(
                        initial_env=env,
                        retry_env_supplier=_retry_env,
                        task=task,
                        config=ep_cfg,
                        group_id=gid,
                        seed=seed_offset + i,
                        role=role,
                        trainable=role == TrajectoryRole.PRIMARY,
                    )
                )
                for i, env in enumerate(envs)
            ]

        primary_tasks = _launch(primary_envs, TrajectoryRole.PRIMARY, 0)
        probe_tasks = _launch(probe_envs, TrajectoryRole.BASELINE_PROBE, 10_000)

        try:
            (
                completed_primary,
                failed_outcomes,
                dropped_stale,
                cancelled,
            ) = await self._collect_primary(
                primary_tasks,
                config=config,
                current_step=current_step,
            )

            scored = await _score_group(task, group_builder, completed_primary, config)
            completed_primary = []
            for outcome in scored:
                traj = outcome[0]
                if traj.meta.status == TrajectoryStatus.INFRA_ERROR:
                    await self._runner.cleanup_provenance(traj)
                    failed_outcomes.append(outcome)
                else:
                    completed_primary.append(outcome)

            is_valid_group = len(completed_primary) >= config.effective_min_group_size
            completed_probes: list[_EpisodeOutcome] = []
            if probe_tasks:
                if not is_valid_group:
                    # Avoid wasting compute waiting on baseline probes for an already invalid group.
                    await self._cancel_tasks(probe_tasks)
                else:
                    for outcome in await asyncio.gather(*probe_tasks):
                        verdict = await self._classify_outcome(
                            outcome, config=config, current_step=current_step
                        )
                        if verdict == "infra":
                            failed_outcomes.append(outcome)
                        elif verdict == "stale":
                            dropped_stale += 1
                        else:
                            completed_probes.append(outcome)
        except BaseException:
            # A cancelled judge may already own completed primary and probe records.
            await self._cancel_tasks([*primary_tasks, *probe_tasks])
            raise

        dropped_infra = allocation_drops + len(failed_outcomes)
        infra_details.extend(
            traj.meta.error_detail for traj, _, _ in failed_outcomes if traj.meta.error_detail
        )

        primary_scores: list[RewardResult | None] = [
            RewardResult(reward=traj.reward, success=traj.success, components=traj.reward_components)
            for traj, _, _ in completed_primary
        ]
        primary_scores.extend(None for traj, _, _ in failed_outcomes if traj.meta.role == TrajectoryRole.PRIMARY)
        if not primary_envs:
            primary_scores = [None] * config.group_size
        group_metrics = aggregate_metrics(primary_scores)
        if cancelled > 0:
            group_metrics["straggler_cancelled_count"] = float(cancelled)
        probe_rewards = [t.reward for t, _, _ in completed_probes if t.reward is not None]
        baseline_reward_mean = sum(probe_rewards) / len(probe_rewards) if probe_rewards else None
        if baseline_reward_mean is not None:
            group_metrics["baseline_probe/reward_mean"] = baseline_reward_mean

        if self._rollout_logger is not None and self._rollout_logger.enabled:
            await self._rollout_logger.log_group(
                task=task,
                outcomes=[*completed_primary, *completed_probes, *failed_outcomes],
                group_id=gid,
                is_valid_group=is_valid_group,
                partition=partition,
                step=current_step,
                max_response_tokens=config.max_response_tokens,
            )

        all_trajectories = [t for t, _, _ in completed_primary] + [t for t, _, _ in completed_probes]

        if not is_valid_group:
            for traj in all_trajectories:
                await self._runner.cleanup_provenance(traj)
            all_trajectories = []

        group = TrajectoryGroup(
            group_id=gid,
            task_id=task.task_id,
            trajectories=all_trajectories,
            dropped_infra_errors=dropped_infra,
            group_metrics=group_metrics,
        )
        return GroupRolloutResult(
            group=group,
            is_valid_group=is_valid_group,
            primary_scores=primary_scores,
            scored_turns=sum(len(traj.turns) for traj, _, _ in completed_primary),
            dropped_infra_errors=dropped_infra,
            dropped_stale=dropped_stale,
            cancelled_stragglers=cancelled,
            baseline_reward_mean=baseline_reward_mean,
            infra_error_details=list(dict.fromkeys(infra_details))[:5],
        )

    async def _collect_primary(
        self,
        primary_tasks: list[asyncio.Task[_EpisodeOutcome]],
        *,
        config: RolloutConfig,
        current_step: int | None,
    ) -> tuple[list[_EpisodeOutcome], list[_EpisodeOutcome], int, int]:
        """Collect primary_tasks until config.group_size pass at current_step.

        Return retained and failed outcomes plus stale and cancellation
        counts. Cancel stragglers and release sidecar records for discarded runs.
        """
        completed: list[_EpisodeOutcome] = []
        failed: list[_EpisodeOutcome] = []
        dropped_stale = 0
        cancelled = 0

        pending: set[asyncio.Task[_EpisodeOutcome]] = set(primary_tasks)
        while pending:
            done_set, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for finished in done_set:
                outcome = finished.result()
                verdict = await self._classify_outcome(
                    outcome, config=config, current_step=current_step
                )
                if verdict == "infra":
                    failed.append(outcome)
                elif verdict == "stale":
                    dropped_stale += 1
                elif len(completed) < config.group_size:
                    completed.append(outcome)
                else:
                    # Several successes can arrive in the same asyncio.wait batch.
                    await self._runner.cleanup_provenance(outcome[0])

            if len(completed) >= config.group_size and pending:
                cancelled += await self._cancel_tasks(pending)
                pending.clear()
                break

        return completed, failed, dropped_stale, cancelled

    async def _classify_outcome(
        self,
        outcome: _EpisodeOutcome,
        *,
        config: RolloutConfig,
        current_step: int | None,
    ) -> Literal["ok", "infra", "stale"]:
        """Classify an episode outcome and immediately release provenance if dropped."""
        traj = outcome[0]
        if traj.meta.status == TrajectoryStatus.INFRA_ERROR:
            await self._runner.cleanup_provenance(traj)
            return "infra"
        if self._is_stale(traj, config=config, current_step=current_step):
            await self._runner.cleanup_provenance(traj)
            return "stale"
        return "ok"

    async def _cancel_tasks(
        self,
        tasks: Iterable[asyncio.Task[_EpisodeOutcome]],
    ) -> int:
        """Cancel pending episode tasks and clean up any provenance they allocated."""
        task_list = list(tasks)
        for task in task_list:
            task.cancel()
        for res in await asyncio.gather(*task_list, return_exceptions=True):
            if isinstance(res, tuple):
                await self._runner.cleanup_provenance(res[0])
        return len(task_list)

    @staticmethod
    def _is_stale(
        trajectory: Trajectory,
        *,
        config: RolloutConfig,
        current_step: int | None,
    ) -> bool:
        if config.max_staleness is None or current_step is None:
            return False
        min_ver = trajectory.min_policy_version
        if min_ver is None:
            return False
        return (current_step - min_ver) > config.max_staleness
