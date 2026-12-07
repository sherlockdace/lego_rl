"""Composable verifier abstractions and rollout reward metric aggregation."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from lego_rl.env.protocol import RewardResult, TaskSpec, TrajectorySummary, VerifyStatus


class Verifier(ABC):
    """Abstract verifier computing a structured ``RewardResult``."""

    @abstractmethod
    async def verify(
        self,
        task: TaskSpec,
        summary: TrajectorySummary,
    ) -> RewardResult:
        """Evaluate ``summary`` against ``task`` and return a ``RewardResult``."""


class CallableVerifier(Verifier):
    """Adapter turning a sync or async callable into a ``Verifier``."""

    def __init__(
        self,
        fn: Callable[[TaskSpec, TrajectorySummary], RewardResult | Awaitable[RewardResult]],
    ) -> None:
        self._fn = fn

    async def verify(
        self,
        task: TaskSpec,
        summary: TrajectorySummary,
    ) -> RewardResult:
        result = self._fn(task, summary)
        if inspect.isawaitable(result):
            return await result
        return result


@dataclass(frozen=True)
class VerifierComponent:
    """Single named rubric entry inside a ``CompositeVerifier``."""

    name: str
    verifier: Verifier
    weight: float = 1.0
    gate: bool = False
    gate_threshold: float = 0.0


class CompositeVerifier(Verifier):
    """Weighted and gated rubric verifier.

    * Gated components (``gate=True``) are evaluated in order; if a gate fails
      (``result.reward <= gate_threshold``), remaining components are skipped
      and total reward becomes ``0.0`` while preserving component diagnostics.
    * Any ``INFRA_ERROR`` or ``TIMEOUT`` status from a sub-verifier propagates
      immediately so infrastructure faults are never disguised as ``reward=0.0``.
    """

    def __init__(self, components: Sequence[VerifierComponent]) -> None:
        if not components:
            raise ValueError("CompositeVerifier requires at least one component.")
        self._components = tuple(components)

    async def verify(
        self,
        task: TaskSpec,
        summary: TrajectorySummary,
    ) -> RewardResult:
        scores: dict[str, float] = {}
        diagnostics: dict[str, object] = {}
        total = 0.0
        all_success: list[bool] = []

        for comp in self._components:
            res = await comp.verifier.verify(task, summary)
            scores[comp.name] = res.reward
            if res.diagnostics:
                diagnostics[comp.name] = res.diagnostics

            if res.status != VerifyStatus.OK:
                return RewardResult(
                    reward=0.0,
                    success=None,
                    components=scores,
                    status=res.status,
                    diagnostics=diagnostics,
                )

            if res.success is not None:
                all_success.append(res.success)

            if comp.gate and res.reward <= comp.gate_threshold:
                diagnostics["gated_by"] = comp.name
                return RewardResult(
                    reward=0.0,
                    success=False,
                    components=scores,
                    status=VerifyStatus.OK,
                    diagnostics=diagnostics,
                )

            total += comp.weight * res.reward

        success = all(all_success) if all_success else None
        return RewardResult(
            reward=total,
            success=success,
            components=scores,
            status=VerifyStatus.OK,
            diagnostics=diagnostics,
        )


def aggregate_metrics(results: Sequence[RewardResult]) -> dict[str, float]:
    """Aggregate scalar reward, success rate, infra error rate, and component means."""
    if not results:
        return {}

    total = len(results)
    ok_results = [r for r in results if r.status == VerifyStatus.OK]
    infra_errors = total - len(ok_results)

    metrics: dict[str, float] = {
        "count": float(total),
        "valid_count": float(len(ok_results)),
        "infra_error_rate": infra_errors / total,
    }

    if not ok_results:
        return metrics

    rewards = [r.reward for r in ok_results]
    metrics["reward/mean"] = sum(rewards) / len(rewards)
    metrics["reward/min"] = min(rewards)
    metrics["reward/max"] = max(rewards)

    success_flags = [r.success for r in ok_results if r.success is not None]
    if success_flags:
        metrics["success_rate"] = sum(1 for s in success_flags if s) / len(success_flags)

    comp_totals: dict[str, list[float]] = {}
    for res in ok_results:
        for key, value in res.components.items():
            comp_totals.setdefault(key, []).append(value)
    for key, values in comp_totals.items():
        metrics[f"component/{key}/mean"] = sum(values) / len(values)

    return metrics


def aggregate_metrics_by_domain(
    domain_results: Sequence[tuple[str, RewardResult]],
) -> dict[str, float]:
    """Aggregate global and per-domain rollout reward metrics for multi-task mixtures."""
    if not domain_results:
        return {}

    metrics = aggregate_metrics([res for _, res in domain_results])
    grouped: dict[str, list[RewardResult]] = {}
    for domain, res in domain_results:
        grouped.setdefault(domain, []).append(res)

    for domain, items in grouped.items():
        for key, value in aggregate_metrics(items).items():
            metrics[f"domain/{domain}/{key}"] = value
    return metrics
