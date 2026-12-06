"""Unit tests for lego_rl.env protocol, verifiers, registry, and example env."""

from __future__ import annotations

import pytest

from lego_rl.env import (
    Action,
    CalculatorMathEnv,
    CallableVerifier,
    CompositeVerifier,
    EnvRegistry,
    RewardResult,
    StepStatus,
    TaskSpec,
    ToolCall,
    TrajectorySummary,
    VerifierComponent,
    VerifyStatus,
    aggregate_metrics,
)


async def test_calculator_math_env_multiturn_and_verify() -> None:
    env = CalculatorMathEnv()
    task = TaskSpec(
        task_id="math-1",
        domain="math",
        prompt=[{"role": "user", "content": "Compute (12 + 8) * 3."}],
        ground_truth={"answer": 60},
    )

    obs, tools = await env.reset(task, seed=7)
    assert obs.messages == task.prompt
    assert [t.name for t in tools] == ["calculate"]

    # Turn 1: valid tool call
    step1 = await env.step(
        Action(
            raw_text="Let me compute (12 + 8) * 3.",
            tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "(12 + 8) * 3"})],
            stop_reason="tool_calls",
        )
    )
    assert step1.status == StepStatus.OK
    assert step1.done is False
    assert step1.observation.messages[0]["content"] == "60"

    # Turn 2: bad syntax triggers TASK_ERROR (model error, NOT INFRA_ERROR)
    step2 = await env.step(
        Action(
            raw_text="Oops",
            tool_calls=[ToolCall(id="c2", name="calculate", arguments={"expression": "__import__('os')"})],
            stop_reason="tool_calls",
        )
    )
    assert step2.status == StepStatus.TASK_ERROR
    assert step2.done is False

    # Turn 3: final answer
    step3 = await env.step(Action(raw_text="ANSWER: 60", stop_reason="stop"))
    assert step3.status == StepStatus.OK
    assert step3.done is True

    reward = await env.verify(TrajectorySummary(task_id="math-1", final_text="ANSWER: 60", num_turns=3))
    assert reward.status == VerifyStatus.OK
    assert reward.reward == 1.0
    assert reward.success is True
    assert reward.components == {"format": 1.0, "accuracy": 1.0}

    await env.close()


async def test_composite_verifier_gating_and_infra_propagation() -> None:
    task = TaskSpec(task_id="t1", prompt=[{"role": "user", "content": "hi"}])
    summary = TrajectorySummary(task_id="t1", final_text="out")

    called: list[str] = []

    def format_fail(_t: TaskSpec, _s: TrajectorySummary) -> RewardResult:
        called.append("format")
        return RewardResult(reward=0.0, success=False)

    def expensive_tests(_t: TaskSpec, _s: TrajectorySummary) -> RewardResult:
        called.append("tests")
        return RewardResult(reward=1.0, success=True)

    gated_verifier = CompositeVerifier(
        [
            VerifierComponent("format", CallableVerifier(format_fail), weight=0.2, gate=True),
            VerifierComponent("tests", CallableVerifier(expensive_tests), weight=0.8),
        ]
    )
    res = await gated_verifier.verify(task, summary)
    assert res.status == VerifyStatus.OK
    assert res.reward == 0.0
    assert res.success is False
    assert called == ["format"]  # short-circuited by gate!

    # INFRA_ERROR in any component MUST propagate, never turn into a valid reward=0.0
    def infra_boom(_t: TaskSpec, _s: TrajectorySummary) -> RewardResult:
        return RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR, diagnostics={"code": 503})

    infra_verifier = CompositeVerifier(
        [
            VerifierComponent("tests", CallableVerifier(expensive_tests), weight=0.5),
            VerifierComponent("judge", CallableVerifier(infra_boom), weight=0.5),
        ]
    )
    infra_res = await infra_verifier.verify(task, summary)
    assert infra_res.status == VerifyStatus.INFRA_ERROR


def test_aggregate_metrics_excludes_infra_errors_from_reward_mean() -> None:
    results = [
        RewardResult(reward=1.0, success=True, components={"acc": 1.0}),
        RewardResult(reward=0.0, success=False, components={"acc": 0.0}),
        RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR),
    ]
    metrics = aggregate_metrics(results)
    assert metrics["count"] == 3.0
    assert metrics["valid_count"] == 2.0
    assert pytest.approx(metrics["infra_error_rate"]) == 1.0 / 3.0
    assert pytest.approx(metrics["reward/mean"]) == 0.5
    assert pytest.approx(metrics["success_rate"]) == 0.5
    assert pytest.approx(metrics["component/acc/mean"]) == 0.5


async def test_env_registry_and_default_group_builder() -> None:
    reg = EnvRegistry()
    reg.register_env("calc", CalculatorMathEnv)
    assert reg.list_envs() == ["calc"]

    builder = reg.create_group_builder("calc")
    task = TaskSpec(task_id="t", prompt=[{"role": "user", "content": "1+1"}])
    envs = await builder.make_envs(task, group_size=4)
    assert len(envs) == 4
    assert len({id(e) for e in envs}) == 4  # distinct isolated instances
