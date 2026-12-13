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
    convert_task_row,
)
from lego_rl.bridge.policy_client import AbstractPolicyClient, HermesToolParser, ToolParser
from lego_rl.bridge.rollout_config import build_eval_rollout_configs
from lego_rl.bridge.rollout_logger import RolloutDebugConfig, RolloutJsonlLogger
from lego_rl.bridge.token_builder import (
    ConversationTokenBuilder,
    SimpleUTF8TokenBuilder,
    TokenizerProtocol,
)
from lego_rl.env.protocol import EnvGroupBuilder, TaskSpec
from lego_rl.env.registry import EnvRegistry, resolve_task_environment
from lego_rl.env.verifier import aggregate_metrics_by_domain


class EvalReport(BaseModel):
    """Count terminal primary outcomes before the group filter, excluding probes and cancellations."""

    total_tasks: int
    valid_groups: int
    total_trajectories: int
    retained_trajectories: int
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
        remaining = iter(enumerate(tasks))
        results: dict[int, GroupRolloutResult] = {}

        async def _worker() -> None:
            """Pull one group at a time, recording results in their original input slots."""
            for index, task in remaining:
                domain, builder = resolve_task_environment(
                    task, self._registry, self._default_env_name, self._default_builder
                )
                task_cfg = domain_configs.get(domain, config) if domain_configs else config
                results[index] = await self._coordinator.run_group(task, builder, task_cfg, partition="eval")

        pending = [asyncio.create_task(_worker()) for _ in range(min(max_concurrency, len(tasks)))]
        try:
            await asyncio.gather(*pending)
        except BaseException:
            # Drain siblings before the caller releases the registry and its providers.
            for job in pending:
                job.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise
        duration_s = time.monotonic() - start

        group_results = [results[i] for i in range(len(tasks))]
        domain_rewards = [
            (task.domain, score)
            for task, result in zip(tasks, group_results, strict=True)
            for score in result.primary_scores
        ]
        metrics = aggregate_metrics_by_domain(domain_rewards)
        scored = sum(score is not None for _, score in domain_rewards)
        avg_turns = sum(res.scored_turns for res in group_results) / scored if scored else 0.0
        metrics["avg_turns"] = avg_turns

        return EvalReport(
            total_tasks=len(tasks),
            valid_groups=sum(res.is_valid_group for res in group_results),
            total_trajectories=len(domain_rewards),
            retained_trajectories=sum(len(res.group.primary_trajectories()) for res in group_results),
            dropped_infra_errors=len(domain_rewards) - scored,
            avg_turns=avg_turns,
            duration_s=duration_s,
            metrics=metrics,
            group_results=group_results,
        )


def eval_tool_parser(lego_cfg: Any) -> ToolParser | None:
    """Resolve the optional standalone text parser in lego_cfg, rejecting unsupported names."""
    name = cfg_get(lego_cfg, "tool_parser")
    if name is None:
        return None
    if name == "hermes":
        return HermesToolParser()
    raise ValueError(f"Unknown standalone tool_parser {name!r}. Use 'hermes' or supply a parser object.")


async def evaluate_from_config(
    lego_cfg: Any,
    rows: Sequence[TaskSpec | Mapping[str, Any]],
    policy_client: AbstractPolicyClient | None = None,
    *,
    tokenizer: ConversationTokenBuilder | TokenizerProtocol | None = None,
    tool_parser: ToolParser | None = None,
    max_concurrency: int = 16,
) -> EvalReport:
    """Run standalone evaluation from the lego_rl node and return per-task results.

    Convert raw rows with the configured converter or native schema. TaskSpec inputs
    bypass conversion. Omit policy_client for harnesses that run their own model.
    The caller owns any supplied policy_client. For exact token budgets supply
    its tokenizer, otherwise text evaluation uses UTF-8 bytes. Limit concurrent
    groups with max_concurrency. An explicit tool_parser overrides the configured text parser.
    """
    if tool_parser is None:
        tool_parser = eval_tool_parser(lego_cfg)
    convert = configured_task_converter(lego_cfg)
    tasks = [
        row if isinstance(row, TaskSpec) else convert_task_row(row, convert, row_idx=index)
        for index, row in enumerate(rows)
    ]
    base, domains = build_eval_rollout_configs(lego_cfg)
    debug = RolloutDebugConfig(**config_dict(cfg_get(lego_cfg, "debug", {}), "lego_rl.debug"))
    async with AsyncExitStack() as cleanup:
        registry = EnvRegistry()
        cleanup.push_async_callback(registry.aclose)
        _, default = build_env_registry_from_lego_config(lego_cfg, registry=registry)
        coordinator = GroupRolloutCoordinator(
            policy_client,
            tokenizer if tokenizer is not None else SimpleUTF8TokenBuilder(),
            tool_parser=tool_parser,
            rollout_logger=RolloutJsonlLogger(debug) if debug.enabled else None,
        )
        cleanup.push_async_callback(coordinator.aclose)
        runner = EvalRunner(coordinator, env_registry=registry, default_env_name=default)
        return await runner.evaluate(tasks, base, domain_configs=domains, max_concurrency=max_concurrency)
