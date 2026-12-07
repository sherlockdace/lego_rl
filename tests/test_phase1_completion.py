"""CPU contract tests for Phase 1 completion items:
- OpenAIPolicyClient (DeepSeek / OpenAI Chat Completions multi-turn eval)
- HermesToolParser & VerlPolicyClient verl_tool_parser integration
- Hydra-driven verl V1 default worker factory (local CPU mode)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from lego_rl.adapters.verl import (
    InMemoryTransferQueueBackend,
    LegoAgentLoopManager,
    PROMPT_FINISHED,
    VerlPolicyClient,
    build_env_registry_from_lego_config,
    build_rollout_configs_from_verl_config,
    create_verl_workers,
    trajectory_key,
)
from lego_rl.bridge import (
    EvalRunner,
    GroupRolloutCoordinator,
    HermesToolParser,
    OpenAIPolicyClient,
    RolloutConfig,
    SamplingRequest,
    SimpleUTF8TokenBuilder,
)
from lego_rl.env import CalculatorMathEnv, DefaultEnvGroupBuilder, TaskSpec


async def test_openai_policy_client_multiturn_tool_calling_with_eval_runner() -> None:
    app = FastAPI()
    received_payloads: list[dict[str, Any]] = []

    @app.post("/v1/chat/completions")
    async def chat_completions(body: dict[str, Any]) -> dict[str, Any]:
        received_payloads.append(body)
        has_tool_result = any(m.get("role") == "tool" for m in body["messages"])
        if not has_tool_result:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Let me multiply 8 by 9.",
                            "tool_calls": [
                                {
                                    "id": "call_ds_1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": json.dumps({"expression": "8 * 9"}),
                                    },
                                }
                            ],
                        },
                    }
                ]
            }
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "The result is ANSWER: 72",
                    },
                }
            ]
        }

    transport = httpx.ASGITransport(app=app)
    tokenizer = SimpleUTF8TokenBuilder()
    async with httpx.AsyncClient(transport=transport, base_url="http://deepseek.local/v1") as http_client:
        policy = OpenAIPolicyClient(
            model="deepseek-chat",
            api_key="test-key",
            base_url="http://deepseek.local/v1",
            http_client=http_client,
            tokenizer=tokenizer,
        )
        coord = GroupRolloutCoordinator(policy, tokenizer)
        runner = EvalRunner(coord, default_group_builder=DefaultEnvGroupBuilder(CalculatorMathEnv))
        task = TaskSpec(
            task_id="ds-math-1",
            domain="math",
            prompt=[{"role": "user", "content": "What is 8 * 9?"}],
            ground_truth={"answer": 72},
        )
        report = await runner.evaluate([task], RolloutConfig(group_size=1, max_turns=4))

    assert report.valid_groups == 1
    assert pytest.approx(report.metrics["reward/mean"]) == 1.0
    assert pytest.approx(report.avg_turns) == 2.0
    # Verify turn 2 sent OpenAI wire-format tool_calls (with JSON string arguments) + tool output
    assert len(received_payloads) == 2
    assert received_payloads[0]["tools"][0]["function"]["name"] == "calculate"
    turn2_asst = [m for m in received_payloads[1]["messages"] if m.get("role") == "assistant"][0]
    assert isinstance(turn2_asst["tool_calls"][0]["function"]["arguments"], str)
    turn2_tool = [m for m in received_payloads[1]["messages"] if m.get("role") == "tool"][0]
    assert turn2_tool["content"] == "72"


def test_hermes_tool_parser_extracts_valid_calls_and_ignores_malformed() -> None:
    parser = HermesToolParser()
    raw = (
        "Thinking...\n"
        '<tool_call>{"name": "calculate", "arguments": {"expression": "2 + 2"}}</tool_call>\n'
        "<tool_call>{bad json</tool_call>\n"
        '<tool_call>{"id": "tc-9", "name": "bash", "arguments": "{\\"command\\": \\"ls\\"}"}</tool_call>'
    )
    calls = parser.parse(raw)
    assert len(calls) == 2
    assert calls[0].name == "calculate"
    assert calls[0].arguments == {"expression": "2 + 2"}
    assert calls[1].id == "tc-9"
    assert calls[1].name == "bash"
    assert calls[1].arguments == {"command": "ls"}


async def test_verl_policy_client_delegates_to_verl_async_tool_parser() -> None:
    @dataclass
    class _FakeFunctionCall:
        name: str
        arguments: str
        tool_call_id: str | None = None

    @dataclass
    class _FakeTokenOutput:
        token_ids: list[int]
        log_probs: list[float]
        stop_reason: str = "completed"
        extra_fields: dict[str, Any] = field(default_factory=lambda: {"global_steps": 12})

    class _FakeVerlToolParser:
        async def extract_tool_calls(self, responses_ids: list[int], tools=None):
            return "cleaned content", [_FakeFunctionCall("calculate", '{"expression": "3+4"}', "vtc-1")]

    class _FakeLLM:
        async def generate(self, request_id: str, *, prompt_ids, sampling_params, **kwargs):
            return _FakeTokenOutput(token_ids=[65, 66, 67], log_probs=[-0.1, -0.2, -0.3])

    tokenizer = SimpleUTF8TokenBuilder()
    client = VerlPolicyClient(_FakeLLM(), tokenizer, verl_tool_parser=_FakeVerlToolParser())
    out = await client.sample_turn(
        SamplingRequest(request_id="r1", prompt_token_ids=[1, 2]),
        turn_index=0,
    )
    assert out.text == "cleaned content"
    assert out.stop_reason == "tool_calls"
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].id == "vtc-1"
    assert out.tool_calls[0].name == "calculate"
    assert out.tool_calls[0].arguments == {"expression": "3+4"}


async def test_verl_worker_factory_config_parsing_and_cpu_manager_execution() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    tq_backend = InMemoryTransferQueueBackend()

    @dataclass
    class _FakeTokenOutput:
        token_ids: list[int]
        log_probs: list[float]
        stop_reason: str = "completed"
        extra_fields: dict[str, Any] = field(default_factory=lambda: {"global_steps": 7})

    class _FakeLLM:
        async def generate(self, request_id: str, *, prompt_ids, sampling_params, **kwargs):
            ids = tokenizer.encode_text("ANSWER: 10")
            return _FakeTokenOutput(token_ids=ids, log_probs=[-0.1] * len(ids))

    config = {
        "actor_rollout_ref": {
            "model": {"path": "Qwen/Qwen2.5-0.5B-Instruct"},
            "rollout": {
                "n": 2,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "calculate_log_probs": True,
                "response_length": 512,
                "val_kwargs": {"n": 1, "temperature": 0.0, "top_p": 1.0, "top_k": -1},
                "agent": {"num_workers": 2},
            },
        },
        "lego_rl": {
            "environments": {
                "math": {"type": "calculator_math"},
                "terminal_bench": {"type": "harbor_task"},
            },
            "sandbox": {"provider": "local"},
            "rollout": {"group_size": 2, "min_group_size": 2, "max_turns": 4},
        },
    }

    train_cfg, val_cfg = build_rollout_configs_from_verl_config(config)
    assert train_cfg.group_size == 2
    assert val_cfg.group_size == 1
    assert val_cfg.sampling_params["temperature"] == 0.0

    registry, default_domain = build_env_registry_from_lego_config(config["lego_rl"])
    assert default_domain == "math"
    assert set(registry.list_group_builders()) == {"math", "terminal_bench"}

    workers = create_verl_workers(
        config,
        _FakeLLM(),
        use_ray=False,
        tq_backend=tq_backend,
        tokenizer=tokenizer,
    )
    assert len(workers) == 2

    manager = LegoAgentLoopManager.create(config=config, llm_client=_FakeLLM(), workers=workers)
    manager.generate_sequences(
        [
            {
                "uid": "uid-fac-1",
                "data_source": "math",
                "global_steps": 7,
                "raw_prompt": [{"role": "user", "content": "5+5"}],
                "reward_model": {"ground_truth": {"answer": 10}},
            }
        ]
    )
    await manager.wait_all()

    assert tq_backend.tags["train"]["uid-fac-1"]["status"] == PROMPT_FINISHED
    entry = tq_backend.fields["train"][trajectory_key("uid-fac-1", 0, 0)]
    assert pytest.approx(float(entry["rm_scores"][-1])) == 1.0
