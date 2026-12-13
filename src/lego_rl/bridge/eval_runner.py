"""Standalone offline evaluation runner reusing ``GroupRolloutCoordinator``.

Enables pre-cluster dry runs and multi-domain benchmark evaluation on pure CPU
(or against any remote policy client) before scaling to GPU training clusters.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field

from lego_rl.bridge.coordinator import GroupRolloutCoordinator, GroupRolloutResult, RolloutConfig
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

        pairs = await asyncio.gather(*[_run_one(task) for task in tasks])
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
