"""Contract tests for EvalRunner (multi-domain) and LocalHarnessProxy (TITO capture)."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from lego_rl.bridge import (
    EvalRunner,
    GroupRolloutCoordinator,
    LocalHarnessProxy,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
    TrajectoryPacker,
)
from lego_rl.env import (
    Action,
    CalculatorMathEnv,
    EnvRegistry,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    TaskSpec,
    ToolCall,
    ToolSchema,
    TrajectorySummary,
)
from lego_rl.provenance import MemoryProvenanceStore


async def test_eval_runner_multi_domain_routing_and_bucketed_metrics() -> None:
    tokenizer = SimpleUTF8TokenBuilder()

    class _EchoCodeEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            return StepResult(observation=Observation(messages=[]), done=True)

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            ok = "PASS" in trajectory_summary.final_text
            return RewardResult(reward=1.0 if ok else 0.0, success=ok)

        async def close(self) -> None:
            pass

    registry = EnvRegistry()
    registry.register_env("math", CalculatorMathEnv)
    registry.register_env("code", _EchoCodeEnv)

    def responder(req, turn_index: int) -> MockTurnScript:
        text = tokenizer.decode(req.prompt_token_ids)
        if "2 + 3" in text:
            return MockTurnScript(text="ANSWER: 5", policy_version=1)
        return MockTurnScript(text="PASS", policy_version=1)

    client = MockPolicyClient(responder, tokenizer=tokenizer)
    coord = GroupRolloutCoordinator(client, tokenizer)
    runner = EvalRunner(coord, env_registry=registry)

    tasks = [
        TaskSpec(
            task_id="m1",
            domain="math",
            prompt=[{"role": "user", "content": "2 + 3"}],
            ground_truth={"answer": 5},
        ),
        TaskSpec(
            task_id="c1",
            domain="code",
            prompt=[{"role": "user", "content": "emit pass"}],
        ),
    ]
    report = await runner.evaluate(tasks, RolloutConfig(group_size=2, max_turns=2), max_concurrency=2)
    assert report.total_tasks == 2
    assert report.valid_groups == 2
    assert report.total_trajectories == 4
    assert pytest.approx(report.metrics["reward/mean"]) == 1.0
    assert pytest.approx(report.metrics["domain/math/reward/mean"]) == 1.0
    assert pytest.approx(report.metrics["domain/code/reward/mean"]) == 1.0
    assert pytest.approx(report.avg_turns) == 1.0


async def test_local_harness_proxy_captures_tito_and_splits_on_history_rewrite() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()

    def responder(req, turn_index: int) -> MockTurnScript:
        if turn_index == 0:
            return MockTurnScript(
                text="calling tool",
                tool_calls=[ToolCall(id="tc1", name="bash", arguments={"command": "ls"})],
                stop_reason="tool_calls",
                policy_version=7,
            )
        return MockTurnScript(text="final answer", stop_reason="stop", policy_version=7)

    client = MockPolicyClient(responder, tokenizer=tokenizer, provenance_store=store)
    proxy = LocalHarnessProxy(
        client,
        tokenizer,
        record_rollout_logprobs=True,
        record_sampling_logprobs=True,
        record_stability_info=True,
    )
    transport = httpx.ASGITransport(app=proxy.app)
    packer = TrajectoryPacker()

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
        # Case 1: Append-only external harness -> 1 contiguous TITO PackedSubTrajectory
        sid1 = proxy.open_session(task_id="t1", group_id="g1")
        msgs = [{"role": "user", "content": "list files"}]
        r1 = await http.post(
            "/v1/chat/completions",
            headers={"X-Lego-Session-Id": sid1},
            json={"messages": msgs},
        )
        assert r1.status_code == 200
        asst1 = r1.json()["choices"][0]["message"]
        # OpenAI spec requires function.arguments to be a JSON-encoded string!
        assert isinstance(asst1["tool_calls"][0]["function"]["arguments"], str)
        assert '"command": "ls"' in asst1["tool_calls"][0]["function"]["arguments"]

        msgs_turn2 = msgs + [asst1, {"role": "tool", "tool_call_id": "tc1", "content": "README.md"}]
        r2 = await http.post(
            "/v1/chat/completions",
            headers={"X-Lego-Session-Id": sid1},
            json={"messages": msgs_turn2},
        )
        assert r2.status_code == 200

        traj1 = proxy.finish_session(sid1, reward=1.0, success=True)
        packed1 = packer.pack_trajectory(traj1)
        assert len(packed1) == 1
        assert packed1[0].num_turns == 2
        assert np.any(packed1[0].response_mask == 0)  # tool obs masked out
        assert len(packed1[0].provenance_spans) == 2

        # Case 2: External harness compacts/rewrites history -> automatically splits SubTrajectory!
        sid2 = proxy.open_session(task_id="t2", group_id="g1")
        r3 = await http.post(
            "/v1/chat/completions",
            headers={"X-Lego-Session-Id": sid2},
            json={"messages": [{"role": "user", "content": "long task"}]},
        )
        assert r3.status_code == 200

        # Harness sends a completely summarized history instead of appending
        r4 = await http.post(
            "/v1/chat/completions",
            headers={"X-Lego-Session-Id": sid2},
            json={"messages": [{"role": "system", "content": "COMPACTED SUMMARY"}]},
        )
        assert r4.status_code == 200

        traj2 = proxy.finish_session(sid2, reward=1.0, success=True)
        packed2 = packer.pack_trajectory(traj2)
        assert len(packed2) == 2
