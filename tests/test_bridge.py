"""Pure-CPU contract tests for ``lego_rl.bridge``.

Covers:
- ``EpisodeRunner`` (TITO turns, ``enable_tool_parser=bool(tools)``, length truncation, soft timeouts)
- ``GroupRolloutCoordinator`` (``INFRA_ERROR`` retry/exclusion, straggler cancellation, baseline probes, compaction)
- ``EvalRunner`` (multi-domain routing & per-domain ``RolloutConfig`` overrides)
- ``LocalHarnessProxy``, ``SandboxedAgentHarness``, and ``SubprocessAgentHarness``
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest

from lego_rl.bridge import (
    EpisodeRunner,
    EvalRunner,
    GroupRolloutCoordinator,
    HarnessContext,
    HarnessEnvironment,
    HermesToolParser,
    LocalHarnessProxy,
    MockPolicyClient,
    MockTurnScript,
    OpenAIPolicyClient,
    RolloutConfig,
    RolloutJsonlLogger,
    SandboxedAgentHarness,
    SimpleUTF8TokenBuilder,
    SubprocessAgentHarness,
    TrajectoryPacker,
    TurnTokenUpdate,
)
from lego_rl.env import (
    Action,
    DefaultEnvGroupBuilder,
    EnvRegistry,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolCall,
    ToolEnvironment,
    ToolSchema,
    TrajectorySummary,
    VerifyContext,
    VerifyStatus,
    tool,
)
from lego_rl.provenance import (
    MemoryProvenanceStore,
    TrajectoryRole,
    TrajectoryStatus,
)
from lego_rl.sandbox import (
    CleanRoomOutcome,
    CleanRoomVerifier,
    LocalSubprocessSandboxProvider,
    SandboxHandle,
    SandboxProvider,
    upload_files,
)


class _SimpleCalcEnv(ToolEnvironment):
    """Minimal multi-turn calculator using ``ToolEnvironment`` for bridge tests."""

    def __init__(self) -> None:
        super().__init__(
            verifier=lambda ctx: RewardResult(
                reward=1.0 if f"ANSWER: {ctx.task.ground_truth.get('answer')}" in ctx.summary.final_text else 0.0,
                success=f"ANSWER: {ctx.task.ground_truth.get('answer')}" in ctx.summary.final_text,
            )
        )

    @tool
    def calculate(self, expression: str) -> str:
        """Evaluate an integer arithmetic expression."""
        allowed = set("0123456789+-*/() ")
        if not set(expression) <= allowed:
            raise ValueError("unsupported character")
        return str(eval(expression, {"__builtins__": {}}, {}))


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _sample_coding_task() -> TaskSpec:
    return TaskSpec(
        task_id="harness-bugfix-1",
        domain="harness_coding",
        prompt=[{"role": "user", "content": "Fix `add(a, b)` in `calc.py` so it returns `a + b`."}],
        ground_truth={
            "hidden_tests": {
                "tests/test_hidden.py": _b64(
                    "import unittest\n"
                    "from calc import add\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(2, 3), 5)\n"
                )
            },
            "test_command": 'python3 -m unittest discover -s tests -p "test_hidden.py"',
        },
        metadata={
            "initial_files": {"calc.py": "def add(a, b):\n    return a - b\n"},
            "setup_command": (
                "git init -q && git config user.email dev@lego-rl.local && "
                "git config user.name dev && git add -A && git commit -q -m init"
            ),
        },
    )


async def _prepare_bugfix_sandbox(
    provider: SandboxProvider,
    handle: SandboxHandle,
    task: TaskSpec,
) -> None:
    initial_files = task.metadata.get("initial_files") or {}
    if isinstance(initial_files, dict) and initial_files:
        await upload_files(provider, handle, initial_files)
    setup_cmd = task.metadata.get("setup_command")
    if isinstance(setup_cmd, str) and setup_cmd.strip():
        res = await provider.exec(handle, setup_cmd, timeout_s=10.0)
        if res.exit_code != 0:
            raise RuntimeError(f"setup failed: {res.stderr}")


def _make_clean_room_verifier(provider: SandboxProvider) -> CleanRoomVerifier:
    async def _prepare_clean(
        verify_provider: SandboxProvider,
        clean_handle: SandboxHandle,
        task: TaskSpec,
    ) -> None:
        await _prepare_bugfix_sandbox(verify_provider, clean_handle, task)
        hidden = task.ground_truth.get("hidden_tests") or {}
        if isinstance(hidden, dict) and hidden:
            await upload_files(verify_provider, clean_handle, hidden, base64_encoded=True)

    def _score(outcome: CleanRoomOutcome, _ctx: VerifyContext) -> RewardResult:
        if outcome.stage != "verify" or outcome.exec_result is None:
            return RewardResult(reward=0.0, success=False)
        passed = outcome.exec_result.exit_code == 0 and not outcome.exec_result.timed_out
        return RewardResult(reward=1.0 if passed else 0.0, success=passed)

    return CleanRoomVerifier(
        verify_provider=provider,
        prepare_clean_room=_prepare_clean,
        verify_command=lambda ctx: str(ctx.task.ground_truth["test_command"]),
        scorer=_score,
    )


async def test_episode_runner_gates_enable_tool_parser_on_declared_tools() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    seen_flags: list[bool] = []
    parser_calls = {"n": 0}

    class _CountingParser:
        def parse(self, raw_text: str) -> list[ToolCall]:
            parser_calls["n"] += 1
            if "CALL_CALC" in raw_text:
                return [ToolCall(id="p1", name="calculate", arguments={"expression": "6 * 7"})]
            return []

    class _ToolLessEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            assert not action.tool_calls
            return StepResult(done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

    def responder(req, turn_index: int) -> MockTurnScript:
        seen_flags.append(req.enable_tool_parser)
        if req.enable_tool_parser and turn_index == 0:
            return MockTurnScript(
                text="calc",
                tool_calls=[ToolCall(id="t1", name="calculate", arguments={"expression": "6 * 7"})],
                stop_reason="tool_calls",
            )
        return MockTurnScript(text="ANSWER: 42", stop_reason="stop")

    client = MockPolicyClient(responder, tokenizer=tokenizer)
    coord = GroupRolloutCoordinator(client, tokenizer, tool_parser=_CountingParser())

    # 1. Tool-less environment -> enable_tool_parser=False and fallback tool_parser is NOT called.
    r_no_tools = await coord.run_group(
        TaskSpec(task_id="no-tools", prompt=[{"role": "user", "content": "write code"}]),
        DefaultEnvGroupBuilder(_ToolLessEnv),
        RolloutConfig(group_size=1, max_turns=2),
    )
    assert r_no_tools.is_valid_group is True
    assert seen_flags == [False]
    assert parser_calls["n"] == 0

    # 2. Tool-using environment -> enable_tool_parser=True across turns.
    seen_flags.clear()
    r_with_tools = await coord.run_group(
        TaskSpec(task_id="with-tools", prompt=[{"role": "user", "content": "6 * 7"}], ground_truth={"answer": 42}),
        DefaultEnvGroupBuilder(_SimpleCalcEnv),
        RolloutConfig(group_size=1, max_turns=4),
    )
    assert r_with_tools.is_valid_group is True
    assert seen_flags == [True, True]
    assert r_with_tools.group.trajectories[0].reward == 1.0


async def test_infra_error_retry_exclusion_partial_fallback_and_provenance_cleanup() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    call_counter = {"created": 0}

    class _FlakyEnv(Environment):
        def __init__(self, idx: int) -> None:
            self._idx = idx

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._idx in (1, 5):  # slot 1 initial + retry fail persistently
                return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="sandbox OOM")
            if self._idx == 0:  # slot 0 initial fails once, succeeds on retry
                return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="transient 503")
            return StepResult(observation=Observation(messages=[]), done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

    def make_flaky() -> Environment:
        idx = call_counter["created"]
        call_counter["created"] += 1
        return _FlakyEnv(idx)

    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text="done", policy_version=1),
        tokenizer=tokenizer,
        provenance_store=store,
    )
    coord = GroupRolloutCoordinator(client, tokenizer, provenance_store=store)
    res = await coord.run_group(
        TaskSpec(task_id="flaky", prompt=[{"role": "user", "content": "run"}]),
        DefaultEnvGroupBuilder(make_flaky),
        RolloutConfig(group_size=4, min_group_size=3, infra_error_retries=1, record_stability_info=True),
    )
    assert res.is_valid_group is True
    assert res.dropped_infra_errors == 1
    assert len(res.group.trajectories) == 3
    assert all(t.meta.status == TrajectoryStatus.COMPLETED and t.reward == 1.0 for t in res.group.trajectories)
    assert store.size == 3

    # Selection-bias-free retry mode (`retry_after_first_turn=False`):
    # - Pre-first-turn reset failure (0 turns sampled) IS retried;
    # - Mid-episode step failure (>=1 turn sampled) is NOT retried and dropped cleanly.
    unbiased_counts = {"reset_attempts": 0, "mid_attempts": 0}

    class _UnbiasedRetryEnv(Environment):
        def __init__(self, slot: int) -> None:
            self._slot = slot

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            if self._slot == 0:
                unbiased_counts["reset_attempts"] += 1
                if unbiased_counts["reset_attempts"] == 1:
                    raise RuntimeError("transient docker pull timeout before turn 0")
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._slot == 1:
                unbiased_counts["mid_attempts"] += 1
                return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="agent OOMKilled container")
            return StepResult(done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

    slot_seq = iter([0, 1, 2, 0, 1])
    unbiased_res = await coord.run_group(
        TaskSpec(task_id="unbiased", prompt=[{"role": "user", "content": "run"}]),
        DefaultEnvGroupBuilder(lambda: _UnbiasedRetryEnv(next(slot_seq))),
        RolloutConfig(
            group_size=3,
            min_group_size=2,
            infra_error_retries=2,
            retry_after_first_turn=False,
        ),
    )
    assert unbiased_counts["reset_attempts"] == 2  # pre-turn failure retried once and succeeded
    assert unbiased_counts["mid_attempts"] == 1    # post-turn failure NOT retried
    assert unbiased_res.is_valid_group is True
    assert unbiased_res.dropped_infra_errors == 1
    assert len(unbiased_res.group.trajectories) == 2


async def test_oversampling_straggler_cancellation_probes_and_staleness() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    closed_count = {"n": 0}
    env_index = {"n": 0}

    class _VariableLatencyEnv(Environment):
        def __init__(self, slow: bool) -> None:
            self._slow = slow

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            self._seed = seed or 0
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._slow:
                await asyncio.sleep(5.0)
            return StepResult(observation=Observation(messages=[]), done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            r = 0.5 if self._seed >= 10_000 else 1.0
            return RewardResult(reward=r, success=(r >= 1.0))

        async def close(self) -> None:
            closed_count["n"] += 1

    def factory() -> Environment:
        i = env_index["n"]
        env_index["n"] += 1
        return _VariableLatencyEnv(slow=(i in (2, 3)))

    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text="fast", policy_version=8),
        tokenizer=tokenizer,
        provenance_store=store,
    )
    coord = GroupRolloutCoordinator(client, tokenizer, provenance_store=store)
    task = TaskSpec(task_id="straggler", prompt=[{"role": "user", "content": "hi"}])

    res = await coord.run_group(
        task,
        DefaultEnvGroupBuilder(factory),
        RolloutConfig(
            group_size=2,
            oversample_size=4,
            baseline_probe_count=1,
            max_staleness=4,
            record_stability_info=True,
        ),
        current_step=10,
    )
    assert res.is_valid_group is True
    assert len(res.group.primary_trajectories()) == 2
    assert len(res.group.probe_trajectories()) == 1
    assert res.group.probe_trajectories()[0].meta.role == TrajectoryRole.BASELINE_PROBE
    assert res.cancelled_stragglers == 2
    assert closed_count["n"] == 5  # 4 oversampled primaries + 1 probe all closed
    assert store.size == 3

    packed_trainable = TrajectoryPacker().pack_group(res.group)
    assert len(packed_trainable) == 2


async def test_chat_budget_limits_wire_request_and_recorded_text() -> None:
    """Reject an oversized message before HTTP and bound a noncompliant service's reply."""
    limits = []

    def answer(request: httpx.Request) -> httpx.Response:
        """Record the limit on request and return more UTF-8 bytes than allowed."""
        limits.append(json.loads(request.content).get("max_tokens"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "好好好"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as http:
        policy = OpenAIPolicyClient(model="test", api_key="mock", http_client=http)
        coord = GroupRolloutCoordinator(policy, SimpleUTF8TokenBuilder())
        builder = DefaultEnvGroupBuilder(_SimpleCalcEnv)
        failed = await coord.run_group(
            _sample_coding_task(), builder, RolloutConfig(group_size=1, max_prompt_tokens=16, infra_error_retries=0)
        )
        assert not limits and "max_prompt_tokens" in failed.infra_error_details[0]
        result = await coord.run_group(
            _sample_coding_task(), builder, RolloutConfig(group_size=1, max_response_tokens=8)
        )
        assert limits == [8]
        (traj,) = result.group.trajectories
        assert traj.meta.status == TrajectoryStatus.TRUNCATED_LENGTH
        assert bytes(traj.turns[0].sampling.gen_token_ids).decode() == "好好"


async def test_harness_budget_counts_observations_before_sampling() -> None:
    """Charge appended observations before the next model request and stop at the limit."""
    tokenizer = SimpleUTF8TokenBuilder()
    limits = []

    def reply(request, turn):
        """Record the effective limit for request and return one byte for each turn."""
        limits.append(request.sampling_params.get("max_tokens"))
        return MockTurnScript(text="a")

    proxy = LocalHarnessProxy(MockPolicyClient(reply), tokenizer)
    obs = [{"role": "user", "content": "again"}]
    budget = 2 + len(tokenizer.encode_observation(obs))
    sid = proxy.open_session(task_id="t", group_id="g", max_response_tokens=budget)
    path = f"/sessions/{sid}/v1/chat/completions"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://h") as http:
        messages = list(obs)
        for _ in range(2):
            response = await http.post(path, json={"messages": messages, "max_tokens": 3})
            assert response.status_code == 200
            messages.extend([response.json()["choices"][0]["message"], *obs])
        assert (await http.post(path, json={"messages": messages})).status_code == 400
        assert limits == [3, 1]
    await proxy.abort_session(sid)


async def test_sampling_deadline_preserves_completed_actions_without_replay() -> None:
    """Stop a blocked second sample at the episode deadline and verify only the completed turn."""
    calls: list[int] = []

    def respond(request, turn):
        """Record turn for each request and stall after the first tool call."""
        calls.append(turn)
        if turn:
            return MockTurnScript(text="late", delay_s=2)
        return MockTurnScript(
            text="work",
            tool_calls=[ToolCall(id="c", name="calculate", arguments={"expression": "2+2"})],
        )

    coord = GroupRolloutCoordinator(MockPolicyClient(respond), SimpleUTF8TokenBuilder())
    result = await coord.run_group(
        _sample_coding_task(),
        DefaultEnvGroupBuilder(_SimpleCalcEnv),
        RolloutConfig(
            group_size=1,
            episode_timeout_s=0.1,
            reset_timeout_s=0.1,
            verify_timeout_s=0.1,
            step_timeout_s=0.1,
            infra_error_retries=1,
            retry_after_first_turn=False,
        ),
    )
    assert calls == [0, 1]
    assert result.is_valid_group
    (traj,) = result.group.trajectories
    assert len(traj.turns) == 1 and traj.meta.status == TrajectoryStatus.TRUNCATED_TIMEOUT


async def test_timeouts_length_truncation_step_rewards_and_compaction_split() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    now = [0.0]

    class _StepAndDeadlineEnv(Environment):
        def __init__(self) -> None:
            self.verify_calls = 0

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            now[0] += 10.0  # exceed soft episode_timeout_s=5.0
            return StepResult(
                observation=Observation(messages=[{"role": "tool", "content": "slow"}]),
                step_reward=0.25,
                done=False,
            )

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            self.verify_calls += 1
            return RewardResult(reward=0.5, success=False)

    env = _StepAndDeadlineEnv()
    client = MockPolicyClient(lambda req, t: MockTurnScript(text="turn"), tokenizer=tokenizer)
    runner = EpisodeRunner(client, tokenizer, clock=lambda: now[0])
    coord = GroupRolloutCoordinator(client, tokenizer, episode_runner=runner)
    res = await coord.run_group(
        TaskSpec(task_id="soft-timeout", prompt=[{"role": "user", "content": "go"}]),
        DefaultEnvGroupBuilder(lambda: env),
        RolloutConfig(group_size=1, max_turns=4, episode_timeout_s=5.0),
    )
    assert res.is_valid_group is True
    assert env.verify_calls == 1
    assert res.group.trajectories[0].meta.status == TrajectoryStatus.TRUNCATED_TIMEOUT
    assert pytest.approx(res.group.trajectories[0].reward) == 0.75  # 0.5 terminal + 0.25 step_reward

    # Prefix rewrite / context compaction splits into multiple SubTrajectories
    class _RewritingBuilder(SimpleUTF8TokenBuilder):
        def append_turn(
            self,
            prev_prompt_ids,
            gen_token_ids,
            obs_messages,
            *,
            stop_reason="stop",
            history_messages=None,
        ) -> TurnTokenUpdate:
            obs_ids = self.encode_observation(obs_messages)
            return TurnTokenUpdate(
                obs_token_ids=obs_ids,
                next_prompt_ids=self.encode_text("COMPACTED") + obs_ids,
            )

    def calc_responder(req, turn_idx: int) -> MockTurnScript:
        if turn_idx == 0:
            return MockTurnScript(
                text="calc",
                tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "3 * 9"})],
                stop_reason="tool_calls",
            )
        return MockTurnScript(text="ANSWER: 27", stop_reason="stop")

    rw_client = MockPolicyClient(calc_responder, tokenizer=tokenizer)
    rw_coord = GroupRolloutCoordinator(rw_client, _RewritingBuilder())
    rw_res = await rw_coord.run_group(
        TaskSpec(task_id="rewrite", prompt=[{"role": "user", "content": "3 * 9"}], ground_truth={"answer": 27}),
        DefaultEnvGroupBuilder(_SimpleCalcEnv),
        RolloutConfig(group_size=1, max_turns=4),
    )
    packed = TrajectoryPacker().pack_group(rw_res.group)
    assert len(packed) == 2
    assert packed[0].reward == 1.0 and packed[1].reward == 1.0


async def test_eval_runner_multi_domain_and_per_domain_rollout_configs() -> None:
    tokenizer = SimpleUTF8TokenBuilder()

    class _TurnCountEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            return StepResult(observation=Observation(messages=[{"role": "user", "content": "more"}]), done=False)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=float(summary.num_turns), success=True)

    registry = EnvRegistry()
    registry.register_env("single_turn", _TurnCountEnv)
    registry.register_env("multi_turn", _TurnCountEnv)

    client = MockPolicyClient(lambda req, t: MockTurnScript(text=f"t{t}"), tokenizer=tokenizer)
    runner = EvalRunner(GroupRolloutCoordinator(client, tokenizer), env_registry=registry)
    tasks = [
        TaskSpec(task_id="s1", domain="single_turn", prompt=[{"role": "user", "content": "a"}]),
        TaskSpec(task_id="m1", domain="multi_turn", prompt=[{"role": "user", "content": "b"}]),
    ]
    report = await runner.evaluate(
        tasks,
        RolloutConfig(group_size=1, max_turns=1),
        domain_configs={"multi_turn": RolloutConfig(group_size=1, max_turns=3)},
        max_concurrency=2,
    )
    assert report.valid_groups == 2
    assert pytest.approx(report.metrics["domain/single_turn/reward/mean"]) == 1.0
    assert pytest.approx(report.metrics["domain/multi_turn/reward/mean"]) == 3.0


async def test_local_harness_proxy_sse_tool_choice_none_and_history_rewrite() -> None:
    recorded: list[tuple[dict[str, Any], bool]] = []

    def responder(req, turn_idx: int) -> MockTurnScript:
        assert req.messages is not None  # required for OpenAIPolicyClient compatibility
        recorded.append((dict(req.sampling_params), req.enable_tool_parser))
        if turn_idx == 0:
            return MockTurnScript(
                text='<tool_call>{"name": "bash", "arguments": {"command": "echo hi"}}</tool_call>',
                stop_reason="stop",
            )
        return MockTurnScript(
            text='<tool_call>{"name": "bash", "arguments": {"command": "ignored"}}</tool_call>',
            stop_reason="stop",
        )

    tokenizer = SimpleUTF8TokenBuilder()
    proxy = LocalHarnessProxy(
        MockPolicyClient(responder, tokenizer=tokenizer),
        tokenizer,
        tool_parser=HermesToolParser(),
    )
    sid = proxy.open_session(
        task_id="t1",
        group_id="g1",
        sampling_params={"temperature": 1.0, "logprobs": True},
        enforce_sampling_params=True,
        max_turns=2,
    )

    transport = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as client:
        # Turn 0: SSE streaming + XML tool call parsed -> finish_reason == "tool_calls" + usage chunk
        r0 = await client.post(
            f"/sessions/{sid}/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [{"role": "user", "content": "Run command"}],
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert r0.status_code == 200
        data_lines = [ln[6:] for ln in r0.text.splitlines() if ln.startswith("data: ")]
        assert data_lines[-1] == "[DONE]"
        chunks = [json.loads(ln) for ln in data_lines[:-1]]
        assert chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "bash"
        assert chunks[1]["choices"][0]["finish_reason"] == "tool_calls"
        assert chunks[2]["choices"] == [] and "usage" in chunks[2]

        # Turn 1: tool_choice="none" -> disables tool parser & rewrites history -> splits SubTrajectory
        r1 = await client.post(
            f"/sessions/{sid}/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [{"role": "system", "content": "COMPACTED SUMMARY"}],
                "tool_choice": "none",
            },
        )
        assert r1.status_code == 200
        msg1 = r1.json()["choices"][0]["message"]
        assert "tool_calls" not in msg1

        # Turn 2 exceeds max_turns=2 -> HTTP 400
        r2 = await client.post(
            f"/sessions/{sid}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "extra"}]},
        )
        assert r2.status_code == 400

    assert recorded[0][0]["temperature"] == 1.0 and recorded[0][1] is True
    assert recorded[1][1] is False  # tool_choice="none" disabled tool parsing
    traj = await proxy.afinish_session(sid, reward=1.0, success=True)
    packed = TrajectoryPacker().pack_trajectory(traj)
    assert len(packed) == 2


async def test_local_harness_proxy_loopback_server_lifecycle() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    proxy = LocalHarnessProxy(
        MockPolicyClient(lambda _r, _t: MockTurnScript(text="pong"), tokenizer=tokenizer),
        tokenizer,
    )
    base_url = await proxy.start_server(host="127.0.0.1", port=0)
    try:
        sid = proxy.open_session(task_id="tcp-1", group_id="g1")
        assert proxy.session_base_url(sid) == f"{base_url}/sessions/{sid}/v1"
        port = int(base_url.rsplit(":", 1)[1])
        can_connect = True
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                pass
        except PermissionError:
            can_connect = False
        if can_connect:
            async with httpx.AsyncClient(base_url=proxy.session_base_url(sid), timeout=5.0) as http:
                resp = await http.post("/chat/completions", json={"messages": [{"role": "user", "content": "ping"}]})
                assert resp.status_code == 200
                assert resp.json()["choices"][0]["message"]["content"] == "pong"
        await proxy.abort_session(sid)
    finally:
        await proxy.stop_server()
        assert proxy.base_url is None


async def test_sandboxed_and_subprocess_agent_harnesses(tmp_path: Path) -> None:
    """Check sandbox retry and subprocess cleanup with work files under tmp_path."""
    attempts = {"count": 0}

    async def fake_agent(ctx: HarnessContext) -> None:
        attempts["count"] += 1
        assert ctx.sandbox_provider is not None and ctx.sandbox_handle is not None and ctx.asgi_app is not None
        if attempts["count"] == 1:
            raise RuntimeError("transient harness crash")
        transport = httpx.ASGITransport(app=ctx.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as http:
            r1 = await http.post(
                f"/sessions/{ctx.session_id}/v1/chat/completions",
                json={"messages": list(ctx.task.prompt)},
            )
            cmd = json.loads(r1.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["command"]
            await ctx.sandbox_provider.exec(ctx.sandbox_handle, cmd, timeout_s=10.0)
            await http.post(
                f"/sessions/{ctx.session_id}/v1/chat/completions",
                json={
                    "messages": [
                        *ctx.task.prompt,
                        r1.json()["choices"][0]["message"],
                        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    ]
                },
            )

    def responder(_req, turn_idx: int) -> MockTurnScript:
        if turn_idx == 0:
            return MockTurnScript(
                text="Fixing",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "printf 'def add(a, b):\\n    return a + b\\n' > calc.py"},
                    )
                ],
                stop_reason="tool_calls",
            )
        return MockTurnScript(text="Fixed!", stop_reason="stop")

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx")
    verifier = _make_clean_room_verifier(provider)
    builder = DefaultEnvGroupBuilder(
        lambda: HarnessEnvironment(
            SandboxedAgentHarness(
                provider,
                fake_agent,
                verifier=verifier,
                prepare_rollout=_prepare_bugfix_sandbox,
            ),
            use_tcp_server=False,
        )
    )
    tokenizer = SimpleUTF8TokenBuilder()
    coord = GroupRolloutCoordinator(MockPolicyClient(responder, tokenizer=tokenizer), tokenizer)
    res = await coord.run_group(
        _sample_coding_task(),
        builder,
        RolloutConfig(group_size=1, min_group_size=1, max_turns=4, infra_error_retries=1),
    )
    assert attempts["count"] == 2
    assert res.is_valid_group is True
    assert res.group.trajectories[0].reward == 1.0
    assert provider.active_count == 0

    # Only the harness deadline can turn a timeout into a scored partial solution.
    dependency_failed = False

    async def slow_agent(ctx: HarnessContext) -> None:
        """Sample via ctx and then stall or signal an independent dependency failure."""
        assert ctx.asgi_app is not None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ctx.asgi_app), base_url="http://h") as http:
            await http.post(f"/sessions/{ctx.session_id}/v1/chat/completions", json={"messages": list(ctx.task.prompt)})
        if dependency_failed:
            raise TimeoutError("dependency offline")
        await asyncio.Event().wait()

    timed_builder = DefaultEnvGroupBuilder(
        lambda: HarnessEnvironment(
            SandboxedAgentHarness(provider, slow_agent, verifier=lambda ctx: RewardResult(reward=0.5)),
            use_tcp_server=False,
        )
    )
    timeout_res = await coord.run_group(
        _sample_coding_task(), timed_builder, RolloutConfig(group_size=1, episode_timeout_s=0.1)
    )
    assert timeout_res.group.trajectories[0].meta.status == TrajectoryStatus.TRUNCATED_TIMEOUT
    assert timeout_res.primary_scores[0].reward == 0.5
    dependency_failed = True
    failed = await coord.run_group(
        _sample_coding_task(), timed_builder, RolloutConfig(group_size=1, infra_error_retries=0)
    )
    assert failed.primary_scores == [None] and failed.dropped_infra_errors == 1
    assert "dependency offline" in failed.infra_error_details[0]
    assert provider.active_count == 0

    # SubprocessAgentHarness injects OPENAI_BASE_URL / LEGO_SESSION_ID, scrubs host secrets, and kills process group on timeout
    captured: dict[str, Any] = {}
    os.environ["ANTHROPIC_API_KEY"] = "sk-ant-host-secret"
    try:
        def _subproc_verifier(vctx: VerifyContext) -> RewardResult:
            captured.update(json.loads(vctx.state["subprocess_stdout"]))
            return RewardResult(reward=1.0, success=True, status=VerifyStatus.OK)

        sub_harness = SubprocessAgentHarness(
            [
                sys.executable,
                "-c",
                (
                    "import json, os; "
                    "print(json.dumps({"
                    "'base_url': os.environ['OPENAI_BASE_URL'], "
                    "'sid': os.environ['LEGO_SESSION_ID'], "
                    "'anthropic': os.environ.get('ANTHROPIC_API_KEY')"
                    "}))"
                ),
            ],
            verifier=_subproc_verifier,
        )
        sub_res = await sub_harness.run(
            HarnessContext(task=_sample_coding_task(), base_url="http://127.0.0.1:9999/sessions/s1/v1", session_id="s1")
        )
    finally:
        os.environ.pop("ANTHROPIC_API_KEY", None)
    assert sub_res.reward == 1.0
    assert captured == {"base_url": "http://127.0.0.1:9999/sessions/s1/v1", "sid": "s1", "anthropic": None}

    # Outer hard watchdog timeout (where verification never ran) MUST be classified as INFRA_ERROR (never reward=0.0)
    class _UnverifiedHangHarness(SubprocessAgentHarness):
        async def run(self, ctx: HarnessContext) -> RewardResult:
            assert ctx.asgi_app is not None
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ctx.asgi_app), base_url="http://h") as http:
                await http.post(f"/sessions/{ctx.session_id}/v1/chat/completions", json={"messages": list(ctx.task.prompt)})
            await asyncio.sleep(5.0)
            return RewardResult(reward=1.0, success=True)

    watchdog_res = await coord.run_group(
        _sample_coding_task(),
        DefaultEnvGroupBuilder(lambda: HarnessEnvironment(_UnverifiedHangHarness(["true"], verifier=verifier), use_tcp_server=False)),
        RolloutConfig(
            group_size=1,
            min_group_size=1,
            reset_timeout_s=0.05,
            episode_timeout_s=0.05,
            verify_timeout_s=0.05,
            infra_error_retries=0,
        ),
    )
    assert watchdog_res.is_valid_group is False
    assert watchdog_res.dropped_infra_errors == 1

    if os.name == "posix":
        pid_file = tmp_path / "grandchild.pid"
        hang_script = (
            "import subprocess, sys, time; "
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
            "time.sleep(60)"
        )
        hang_harness = SubprocessAgentHarness(
            [sys.executable, "-c", hang_script],
            verifier=lambda _ctx: RewardResult(reward=0.0),
            timeout_s=0.3,
        )
        with pytest.raises(TimeoutError):
            await hang_harness.run(
                HarnessContext(task=_sample_coding_task(), base_url="http://h/sessions/s2/v1", session_id="s2")
            )
        grandchild_pid = int((await anyio.Path(pid_file).read_text()).strip())
        alive = True
        proc_stat = anyio.Path(f"/proc/{grandchild_pid}/stat")
        for _ in range(20):
            try:
                os.kill(grandchild_pid, 0)
                if await proc_stat.exists():
                    txt = await proc_stat.read_text(encoding="utf-8", errors="ignore")
                    idx = txt.rfind(")")
                    if idx != -1 and txt[idx + 2 : idx + 3] == "Z":
                        alive = False
                        break
                await asyncio.sleep(0.05)
            except ProcessLookupError:
                alive = False
                break
        assert not alive


async def test_rollout_jsonl_logger_sampling_error_capture_and_token_stats(tmp_path: Path) -> None:
    tokenizer = SimpleUTF8TokenBuilder()

    # 1. sample_rate=0.0 + always_log_errors=True -> logs ONLY error trajectories (including dropped INFRA_ERROR)
    created = {"n": 0}

    class _HalfInfraEnv(Environment):
        def __init__(self, idx: int) -> None:
            self._idx = idx

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._idx == 0:
                return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="pod OOMKilled")
            return StepResult(done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True, components={"acc": 1.0})

    def _make_half_infra() -> Environment:
        i = created["n"]
        created["n"] += 1
        return _HalfInfraEnv(i)

    err_log_file = tmp_path / "errors_only.jsonl"
    err_logger = RolloutJsonlLogger(
        file_path=err_log_file,
        sample_rate=0.0,
        always_log_errors=True,
    )
    client1 = MockPolicyClient(lambda _r, _t: MockTurnScript(text="ok", policy_version=3), tokenizer=tokenizer)
    coord1 = GroupRolloutCoordinator(client1, tokenizer, rollout_logger=err_logger)
    res1 = await coord1.run_group(
        TaskSpec(task_id="infra-check", domain="swe", prompt=[{"role": "user", "content": "fix"}]),
        DefaultEnvGroupBuilder(_make_half_infra),
        RolloutConfig(group_size=2, min_group_size=1, infra_error_retries=0),
        current_step=3,
    )
    assert res1.is_valid_group is True
    assert err_logger.records_written == 1
    err_rec = json.loads(err_log_file.read_text(encoding="utf-8").strip())
    assert err_rec["log_reason"] == "error"
    assert err_rec["status"] == "infra_error"
    assert "pod OOMKilled" in err_rec["error_detail"]
    assert err_rec["step"] == 3

    # 2. sample_rate=1.0 on multi-turn tool trajectory -> records response_mask token_stats, partition file & max_records
    def _calc_responder(_req, turn_idx: int) -> MockTurnScript:
        if turn_idx == 0:
            return MockTurnScript(
                text="computing",
                tool_calls=[ToolCall(id="t1", name="calculate", arguments={"expression": "8 * 9"})],
                stop_reason="tool_calls",
                policy_version=7,
            )
        return MockTurnScript(text="ANSWER: 72 " + ("X" * 200), stop_reason="stop", policy_version=7)

    dump_dir = tmp_path / "rollout_dumps"
    full_logger = RolloutJsonlLogger(
        output_dir=dump_dir,
        sample_rate=1.0,
        max_message_chars=64,
        max_records=1,
    )
    client2 = MockPolicyClient(_calc_responder, tokenizer=tokenizer)
    runner = EvalRunner(
        GroupRolloutCoordinator(client2, tokenizer, rollout_logger=full_logger),
        default_group_builder=DefaultEnvGroupBuilder(_SimpleCalcEnv),
    )
    await runner.evaluate(
        [
            TaskSpec(task_id="c1", domain="math", prompt=[{"role": "user", "content": "8*9"}], ground_truth={"answer": 72}),
            TaskSpec(task_id="c2", domain="math", prompt=[{"role": "user", "content": "8*9"}], ground_truth={"answer": 72}),
        ],
        RolloutConfig(group_size=1, max_turns=4),
    )
    assert full_logger.records_written == 1  # capped at max_records=1
    eval_file = full_logger.resolve_target_path("eval")
    assert eval_file.exists()
    sampled_rec = json.loads(eval_file.read_text(encoding="utf-8").strip())
    assert sampled_rec["partition"] == "eval"
    assert sampled_rec["log_reason"] == "sampled"
    assert sampled_rec["reward"] == 1.0
    assert sampled_rec["num_turns"] == 2
    assert "[truncated " in sampled_rec["final_text"]
    ts = sampled_rec["token_stats"]
    assert ts["packed_sub_trajectories"] == 1
    assert ts["supervised_tokens"] > 0
    assert ts["masked_obs_tokens"] > 0
    assert ts["response_tokens"] == ts["supervised_tokens"] + ts["masked_obs_tokens"]


@pytest.mark.parametrize("minimum", [1, 2])
async def test_group_judge_excludes_failed_scores_and_rechecks_minimum(minimum: int) -> None:
    """Check partial and invalid groups for each required valid count in minimum."""
    from unittest.mock import AsyncMock

    store = MemoryProvenanceStore()
    client = MockPolicyClient(lambda req, t: MockTurnScript(text="done"), provenance_store=store)
    coord = GroupRolloutCoordinator(client, SimpleUTF8TokenBuilder(), provenance_store=store)
    builder = DefaultEnvGroupBuilder(_SimpleCalcEnv)
    partial = [
        RewardResult(reward=0.75, success=True, components={"quality": 0.75}),
        RewardResult(reward=0, status=VerifyStatus.INFRA_ERROR, diagnostics={"error": "503"}),
    ]
    judge = AsyncMock(side_effect=[partial, TimeoutError()])
    builder.compute_group_rewards = judge
    result = await coord.run_group(
        TaskSpec(task_id="pair", prompt=[{"role": "user", "content": "solve"}]),
        builder,
        RolloutConfig(group_size=2, min_group_size=minimum, record_stability_info=True, infra_error_retries=1),
    )
    assert result.dropped_infra_errors == 1
    assert judge.await_count == 2
    assert "503" in result.infra_error_details[0]
    assert result.is_valid_group == (minimum == 1)
    assert store.size == len(result.group.trajectories) == (1 if minimum == 1 else 0)
    assert result.group.group_metrics["component/quality/mean"] == 0.75
    if result.is_valid_group:
        assert result.group.trainable_trajectories()[0].reward == 0.75


async def test_eval_isolates_batch_allocation_failures() -> None:
    """Retry a partial allocation, close its orphan and retain the healthy domain's scores."""
    from unittest.mock import AsyncMock, Mock

    orphan = _SimpleCalcEnv()
    orphan.close = AsyncMock()
    broken = Mock(side_effect=[orphan, TimeoutError(), TimeoutError()])
    recovering = Mock(side_effect=[ConnectionError(), _SimpleCalcEnv(), _SimpleCalcEnv()])
    registry = EnvRegistry()
    registry.register_env("down", broken)
    registry.register_env("up", recovering)
    tasks = [
        TaskSpec(task_id=d, domain=d, prompt=[{"role": "user", "content": "2+2?"}], ground_truth={"answer": 4})
        for d in ("down", "up")
    ]
    client = MockPolicyClient(lambda req, turn: MockTurnScript(text="ANSWER: 4"))
    coord = GroupRolloutCoordinator(client, SimpleUTF8TokenBuilder())
    try:
        report = await EvalRunner(coord, env_registry=registry).evaluate(
            tasks, RolloutConfig(group_size=2, infra_error_retries=1)
        )
    finally:
        await coord.aclose()
    orphan.close.assert_awaited_once()
    assert broken.call_count == recovering.call_count == 3
    assert report.valid_groups == 1 and report.total_trajectories == 4
    assert report.dropped_infra_errors == report.retained_trajectories == 2
    assert report.metrics["reward/mean"] == 1.0
    assert "TimeoutError" in report.group_results[0].infra_error_details[0]


async def test_group_judge_exception_respects_retry_policy() -> None:
    """Verify a temporary judge failure can recover without resampling or leaking scores."""
    from unittest.mock import AsyncMock

    client = MockPolicyClient(lambda req, t: MockTurnScript(text="done"))
    coord = GroupRolloutCoordinator(client, SimpleUTF8TokenBuilder())
    builder = DefaultEnvGroupBuilder(_SimpleCalcEnv)
    task = TaskSpec(task_id="retry", prompt=[{"role": "user", "content": "solve"}])
    judge = AsyncMock(side_effect=[TimeoutError(), [RewardResult(reward=0.8)], TimeoutError()])
    builder.compute_group_rewards = judge
    recovered = await coord.run_group(task, builder, RolloutConfig(group_size=1, infra_error_retries=1))
    assert recovered.group.trajectories[0].reward == 0.8
    failed = await coord.run_group(task, builder, RolloutConfig(group_size=1, retry_after_first_turn=False))
    assert not failed.is_valid_group and failed.dropped_infra_errors == 1
    assert judge.await_count == 3


async def test_simultaneous_oversamples_release_extra_provenance() -> None:
    """Ensure only retained trajectories own sidecar entries after fast oversampling."""
    store = MemoryProvenanceStore()
    client = MockPolicyClient(lambda req, t: MockTurnScript(text="done"), provenance_store=store)
    coord = GroupRolloutCoordinator(client, SimpleUTF8TokenBuilder(), provenance_store=store)
    result = await coord.run_group(
        TaskSpec(task_id="extra", prompt=[{"role": "user", "content": "solve"}]),
        DefaultEnvGroupBuilder(_SimpleCalcEnv),
        RolloutConfig(group_size=1, oversample_size=4, record_stability_info=True),
    )
    assert store.size == len(result.group.all_provenance_refs()) == 1


@pytest.mark.parametrize("minimum", [1, 2])
async def test_eval_counts_scores_before_group_filter(minimum: int) -> None:
    """Verify minimum controls delivery without changing primary score or failure statistics."""
    from unittest.mock import AsyncMock

    client = MockPolicyClient(lambda req, turn: MockTurnScript(text="ANSWER: 4"))
    coord = GroupRolloutCoordinator(client, SimpleUTF8TokenBuilder())
    builder = DefaultEnvGroupBuilder(_SimpleCalcEnv)
    builder.compute_group_rewards = AsyncMock(
        return_value=[
            RewardResult(reward=0.75, success=True, components={"quality": 0.75}),
            RewardResult(reward=0, status=VerifyStatus.INFRA_ERROR),
        ]
    )
    task = TaskSpec(task_id="pair", domain="quiz", prompt=[{"role": "user", "content": "solve"}])
    runner = EvalRunner(coord, default_group_builder=builder)
    try:
        report = await runner.evaluate(
            [task], RolloutConfig(group_size=2, min_group_size=minimum, infra_error_retries=0)
        )
    finally:
        await coord.aclose()
    assert report.total_trajectories == 2
    assert report.dropped_infra_errors == 1
    assert report.retained_trajectories == len(report.group_results[0].group.trajectories) == (2 - minimum)
    assert report.valid_groups == (2 - minimum)
    assert report.avg_turns == 1
    for prefix in ("", "domain/quiz/"):
        assert report.metrics[prefix + "infra_error_rate"] == 0.5
        assert report.metrics[prefix + "valid_count"] == 1
        assert report.metrics[prefix + "reward/mean"] == 0.75
        assert report.metrics[prefix + "component/quality/mean"] == 0.75
