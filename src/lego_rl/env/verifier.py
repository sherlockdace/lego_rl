"""Unified, task-agnostic verifier contract and rollout metric aggregation.

Inspired by NeMo-Gym's ``verify()`` lifecycle: core ``lego_rl.env`` defines only
the universal ``VerifyContext`` -> ``RewardResult`` contract and metric
aggregation helpers. Concrete grading logic (deterministic rules, SymPy, sandbox
test suites, LLM-as-a-Judge, fallback/weighted combinations) belongs to each
task or example in plain Python without rigid framework DSLs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
import inspect
from typing import Any

from lego_rl.env.protocol import RewardResult, TaskSpec, TrajectorySummary, VerifyStatus


_ROLLOUT_SANDBOX_RELEASED_KEY = "_rollout_sandbox_released"


@dataclass
class VerifyContext:
    """Unified verification context shared across ``Environment`` and ``AgentHarness``.

    Attributes:
        task: The ``TaskSpec`` being evaluated (carrying ``ground_truth`` & ``metadata``).
        summary: Semantic episode summary (messages, final_text, num_turns, step_rewards).
        state: Mutable per-episode state / artifacts dictionary populated during rollout.
        sandbox_provider: Optional ``SandboxProvider`` bound to this episode.
        sandbox_handle: Optional active rollout ``SandboxHandle`` (prior to release).
    """

    task: TaskSpec
    summary: TrajectorySummary
    state: dict[str, Any] = field(default_factory=dict)
    sandbox_provider: Any | None = None
    sandbox_handle: Any | None = None

    def mark_rollout_sandbox_released(self) -> None:
        """Record that the verifier already released the rollout ``sandbox_handle`` early."""
        self.state[_ROLLOUT_SANDBOX_RELEASED_KEY] = True

    @property
    def rollout_sandbox_released(self) -> bool:
        """Return ``True`` if a verifier (e.g. ``CleanRoomVerifier``) released ``sandbox_handle``."""
        return bool(self.state.get(_ROLLOUT_SANDBOX_RELEASED_KEY))


class Verifier(ABC):
    """Minimal abstract verifier computing a ``RewardResult`` from a ``VerifyContext``."""

    @abstractmethod
    async def verify(self, ctx: VerifyContext) -> RewardResult:
        """Evaluate ``ctx`` and return a structured ``RewardResult``."""


VerifierLike = (
    Verifier
    | Callable[[VerifyContext], RewardResult | Awaitable[RewardResult]]
    | Callable[[TaskSpec, TrajectorySummary], RewardResult | Awaitable[RewardResult]]
)


class CallableVerifier(Verifier):
    """Adapter turning a sync or async verification function into a ``Verifier``.

    Accepts either:
    - ``fn(ctx: VerifyContext) -> RewardResult | Awaitable[RewardResult]`` (1 positional arg), or
    - ``fn(task: TaskSpec, summary: TrajectorySummary) -> RewardResult | Awaitable[RewardResult]`` (2 positional args).
    """

    def __init__(
        self,
        fn: (
            Callable[[VerifyContext], RewardResult | Awaitable[RewardResult]]
            | Callable[[TaskSpec, TrajectorySummary], RewardResult | Awaitable[RewardResult]]
        ),
    ) -> None:
        self._fn = fn
        self._accepts_two_args = _callable_prefers_two_args(fn)

    async def verify(self, ctx: VerifyContext) -> RewardResult:
        if self._accepts_two_args:
            two_arg_fn: Any = self._fn
            result = two_arg_fn(ctx.task, ctx.summary)
        else:
            one_arg_fn: Any = self._fn
            result = one_arg_fn(ctx)
        if inspect.isawaitable(result):
            return await result
        return result


def _callable_prefers_two_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if len(positional) >= 2 and not has_varargs:
        return True
    return False


def ensure_verifier(verifier: VerifierLike) -> Verifier:
    """Normalize a ``Verifier`` instance or callable into a ``Verifier``."""
    if isinstance(verifier, Verifier):
        return verifier
    if callable(verifier):
        return CallableVerifier(verifier)
    raise TypeError(f"Expected a Verifier or callable, got {type(verifier).__name__}")


def aggregate_metrics(results: Sequence[RewardResult | None]) -> dict[str, float]:
    """Return metrics over results, counting missing scores (None) only in the failure rate."""
    if not results:
        return {}

    total = len(results)
    ok_results = [r for r in results if r is not None and r.status == VerifyStatus.OK]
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
    domain_results: Sequence[tuple[str, RewardResult | None]],
) -> dict[str, float]:
    """Return global and per-domain metrics for domain_results, including missing scores."""
    if not domain_results:
        return {}

    metrics = aggregate_metrics([res for _, res in domain_results])
    grouped: dict[str, list[RewardResult | None]] = {}
    for domain, res in domain_results:
        grouped.setdefault(domain, []).append(res)

    for domain, items in grouped.items():
        for key, value in aggregate_metrics(items).items():
            metrics[f"domain/{domain}/{key}"] = value
    return metrics
