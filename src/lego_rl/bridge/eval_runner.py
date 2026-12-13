"""Evaluate tasks with a caller-provided policy and no training runtime."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from typing import Any

from pydantic import BaseModel, Field

from lego_rl._config import cfg_get, config_dict
from lego_rl.bridge.coordinator import (
    GroupRolloutCoordinator,
    GroupRolloutResult,
    RolloutConfig,
)
from lego_rl.bridge.environment_config import (
    build_env_registry_from_lego_config,
    configured_task_converter,
    native_task_from_row,
)
from lego_rl.bridge.policy_client import AbstractPolicyClient
from lego_rl.bridge.rollout_config import build_eval_rollout_configs
from lego_rl.bridge.rollout_logger import RolloutDebugConfig, RolloutJsonlLogger
from lego_rl.bridge.token_builder import (
    ConversationTokenBuilder,
    SimpleUTF8TokenBuilder,
    TokenizerProtocol,
)
from lego_rl.env.protocol import EnvGroupBuilder, RewardResult, TaskSpec, VerifyStatus
from lego_rl.env.registry import EnvRegistry, resolve_task_environment
from lego_rl.env.verifier import aggregate_metrics_by_domain


class EvalReport(BaseModel):
    """Aggregated global and per-domain evaluation report."""

    total_tasks: int
    valid_groups: int
    total_trajectories: int
    dropped_infra_errors: int
    avg_turns: float
    duration_s: float
    metrics: dict[str, float] = Field(default_factory=dict)
    group_results: list[GroupRolloutResult] = Field(default_factory=list)


class EvalRunner:
    """Runs bounded-concurrency offline rollouts across single or multi-domain tasks."""

    def __init__(
        self,
        coordinator: GroupRolloutCoordinator,
        *,
        env_registry: EnvRegistry | None = None,
        default_group_builder: EnvGroupBuilder | None = None,
        default_env_name: str | None = None,
    ) -> None:
        if env_registry is None and default_group_builder is None:
            raise ValueError("Provide either env_registry or default_group_builder.")
        self._coordinator = coordinator
        self._registry = env_registry
        self._default_builder = default_group_builder
        self._default_env_name = default_env_name

    async def evaluate(
        self,
        tasks: Sequence[TaskSpec],
        config: RolloutConfig,
        *,
        domain_configs: Mapping[str, RolloutConfig] | None = None,
        max_concurrency: int = 16,
    ) -> EvalReport:
        """Return an EvalReport for tasks with up to max_concurrency simultaneous groups.

        Use config unless domain_configs overrides it for the resolved environment.
        Metrics retain the input task domain. Nonpositive concurrency raises ValueError.
        """
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be positive, got {max_concurrency}")

        start = time.monotonic()
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _run_one(task: TaskSpec) -> tuple[TaskSpec, GroupRolloutResult]:
            """Run task with its resolved builder and return it alongside the group result."""
            domain, builder = resolve_task_environment(
                task, self._registry, self._default_env_name, self._default_builder
            )
            task_cfg = domain_configs.get(domain, config) if domain_configs else config
            async with semaphore:
                result = await self._coordinator.run_group(task, builder, task_cfg, partition="eval")
            return task, result

        pending = [asyncio.create_task(_run_one(task)) for task in tasks]
        try:
            pairs = await asyncio.gather(*pending)
        except BaseException:
            # Drain siblings before the caller releases the registry and its providers.
            for job in pending:
                job.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise
        duration_s = time.monotonic() - start

        domain_rewards: list[tuple[str, RewardResult]] = []
        valid_groups = 0
        total_trajectories = 0
        total_turns = 0
        dropped_infra = 0
        group_results: list[GroupRolloutResult] = []

        for task, res in pairs:
            group_results.append(res)
            dropped_infra += res.dropped_infra_errors
            if res.is_valid_group:
                valid_groups += 1

            for traj in res.group.primary_trajectories():
                total_trajectories += 1
                total_turns += len(traj.turns)
                if traj.reward is not None:
                    domain_rewards.append(
                        (
                            task.domain,
                            RewardResult(
                                reward=traj.reward,
                                success=traj.success,
                                components=dict(traj.reward_components),
                                status=VerifyStatus.OK,
                            ),
                        )
                    )

            for _ in range(res.dropped_infra_errors):
                domain_rewards.append(
                    (task.domain, RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR))
                )

        metrics = aggregate_metrics_by_domain(domain_rewards)
        avg_turns = (total_turns / total_trajectories) if total_trajectories else 0.0
        metrics["avg_turns"] = avg_turns

        return EvalReport(
            total_tasks=len(tasks),
            valid_groups=valid_groups,
            total_trajectories=total_trajectories,
            dropped_infra_errors=dropped_infra,
            avg_turns=avg_turns,
            duration_s=duration_s,
            metrics=metrics,
            group_results=group_results,
        )


async def evaluate_from_config(
    lego_cfg: Any,
    rows: Sequence[TaskSpec | Mapping[str, Any]],
    policy_client: AbstractPolicyClient,
    *,
    tokenizer: ConversationTokenBuilder | TokenizerProtocol | None = None,
    max_concurrency: int = 16,
) -> EvalReport:
    """Run standalone evaluation from the lego_rl node and return per-task results.

    Convert raw rows with the configured converter or native schema. TaskSpec inputs
    bypass conversion. The caller owns policy_client. For exact token budgets supply
    its tokenizer, otherwise text evaluation uses UTF-8 bytes. Limit concurrent
    groups with max_concurrency.
    """
    convert = configured_task_converter(lego_cfg)
    tasks = []
    for index, row in enumerate(rows):
        if isinstance(row, TaskSpec):
            tasks.append(row)
        elif convert:
            tasks.append(convert(dict(row)))
        else:
            tasks.append(native_task_from_row(row, index))
    base, domains = build_eval_rollout_configs(lego_cfg)
    debug = RolloutDebugConfig(**config_dict(cfg_get(lego_cfg, "debug", {}), "lego_rl.debug"))
    async with AsyncExitStack() as cleanup:
        registry, default = build_env_registry_from_lego_config(lego_cfg)
        cleanup.push_async_callback(registry.aclose)
        coordinator = GroupRolloutCoordinator(
            policy_client,
            tokenizer if tokenizer is not None else SimpleUTF8TokenBuilder(),
            rollout_logger=RolloutJsonlLogger(debug) if debug.enabled else None,
        )
        cleanup.push_async_callback(coordinator.aclose)
        runner = EvalRunner(coordinator, env_registry=registry, default_env_name=default)
        return await runner.evaluate(tasks, base, domain_configs=domains, max_concurrency=max_concurrency)
