"""Pure-CPU tests for ``calculator_math`` and ``examples/verifiers/llm_judge.py``."""

from __future__ import annotations

import httpx
import pytest

from examples.environments.calculator_math.env import CalculatorMathEnv, create_env
from examples.verifiers.llm_judge import LLMJudgeVerifier
from lego_rl.env import Action, TaskSpec, ToolCall, TrajectorySummary, VerifyContext, VerifyStatus


@pytest.mark.asyncio
async def test_calculator_math_env_multiturn_and_verify() -> None:
    env = create_env()
    task = TaskSpec(
        task_id="calc-1",
        domain="calculator_math",
        prompt=[{"role": "user", "content": "Compute (13 * 7) + 9 and write ANSWER: <num>."}],
        ground_truth={"answer": 100},
    )
    obs, tools = await env.reset(task, seed=7)
    assert len(obs.messages) == 1
    assert [t.name for t in tools] == ["calculate"]

    step1 = await env.step(
        Action(
            raw_text="",
            tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "(13 * 7) + 9"})],
            stop_reason="tool_calls",
        )
    )
    assert step1.done is False
    assert step1.observation.messages[0]["content"] == "100"

    # Invalid expression becomes TASK_ERROR (not INFRA_ERROR) so model can recover
    bad_step = await env.step(
        Action(
            raw_text="",
            tool_calls=[ToolCall(id="c2", name="calculate", arguments={"expression": "10 ** 99999"})],
            stop_reason="tool_calls",
        )
    )
    assert bad_step.status.value == "task_error"

    step2 = await env.step(Action(raw_text="First draft ANSWER: 99, corrected ANSWER: 100", stop_reason="stop"))
    assert step2.done is True

    res = await env.verify(
        TrajectorySummary(
            task_id="calc-1",
            final_text="First draft ANSWER: 99, corrected ANSWER: 100",
            num_turns=3,
        )
    )
    assert res.status == VerifyStatus.OK
    assert res.reward == 1.0
    assert res.success is True
    await env.close()
    assert isinstance(env, CalculatorMathEnv)


@pytest.mark.asyncio
async def test_llm_judge_example_verifier_cot_extraction_and_fault_isolation() -> None:
    responses: list[str] = []

    def _handler(_req: httpx.Request) -> httpx.Response:
        content = responses.pop(0)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    task = TaskSpec(task_id="j-1", prompt=[{"role": "user", "content": "2+2?"}], ground_truth={"answer": 4})
    summary = TrajectorySummary(task_id="j-1", final_text="4", num_turns=1)
    ctx = VerifyContext(task=task, summary=summary)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler), base_url="http://judge.local/v1") as http:
        judge = LLMJudgeVerifier(model="judge-m", base_url="http://judge.local/v1", http_client=http)

        # CoT containing earlier brace + final JSON verdict
        responses.append('Thinking: set {1, 2} has size 2.\n{"score": 0.9, "passed": true, "reason": "exact"}')
        ok = await judge.verify(ctx)
        assert ok.status == VerifyStatus.OK
        assert ok.reward == pytest.approx(0.9)
        assert ok.success is True

        # Boolean or NaN scores rejected as INFRA_ERROR
        responses.append('{"score": true, "passed": true}')
        bad_bool = await judge.verify(ctx)
        assert bad_bool.status == VerifyStatus.INFRA_ERROR

        responses.append('{"score": "NaN", "passed": false}')
        bad_nan = await judge.verify(ctx)
        assert bad_nan.status == VerifyStatus.INFRA_ERROR
