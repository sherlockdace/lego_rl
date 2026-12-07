"""End-to-end contract tests for GroupRolloutCoordinator."""

from __future__ import annotations

import asyncio

import pytest

from lego_rl.bridge import (
    EpisodeRunner,
    GroupRolloutCoordinator,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
    SimpleUTF8Tokenizer,
    TrajectoryPacker,
    TurnTokenUpdate,
)
from lego_rl.env import (
    Action,
    CalculatorMathEnv,
    DefaultEnvGroupBuilder,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolCall,
    ToolSchema,
    TrajectorySummary,
)
from lego_rl.provenance import (
    MemoryProvenanceStore,
    TrajectoryRole,
    TrajectoryStatus,
)


async def test_e2e_multiturn_group_rollout_and_packing() -> None:
    tokenizer = SimpleUTF8Tokenizer()
    store = MemoryProvenanceStore()

    def responder(req, turn_index: int) -> MockTurnScript:
        if turn_index == 0:
            return MockTurnScript(
                text="Calling calculator...",
                tool_calls=[ToolCall(id="t1", name="calculate", arguments={"expression": "7 * 8"})],
                stop_reason="tool_calls",
                policy_version=10,
            )
        return MockTurnScript(
            text="ANSWER: 56",
            stop_reason="stop",
            policy_version=10,
        )

    client = MockPolicyClient(responder, tokenizer=tokenizer, provenance_store=store)
    coord = GroupRolloutCoordinator(client, tokenizer, provenance_store=store)

    task = TaskSpec(
        task_id="calc-56",
        domain="math",
        prompt=[{"role": "user", "content": "What is 7 * 8?"}],
        ground_truth={"answer": 56},
    )
    builder = DefaultEnvGroupBuilder(CalculatorMathEnv)
    cfg = RolloutConfig(
        group_size=4,
        max_turns=4,
        record_rollout_logprobs=True,
        record_sampling_logprobs=True,
        record_stability_info=True,
    )

    result = await coord.run_group(task, builder, cfg)
    assert result.is_valid_group is True
    assert result.dropped_infra_errors == 0
    assert len(result.group.trajectories) == 4
    assert store.size == 8  # 4 trajectories * 2 turns each

    packer = TrajectoryPacker()
    packed = packer.pack_group(result.group)
    assert len(packed) == 4
    for sub in packed:
        assert sub.reward == 1.0
        assert sub.num_turns == 2
        assert len(sub.provenance_spans) == 2
        # Verify sidecar hydration works for every span
        for span in sub.provenance_spans:
            hydrated = await store.get(span.ref)
            assert hydrated is not None
            assert hydrated["sequence_id"] == span.ref.sequence_id


async def test_infra_error_retry_exclusion_partial_fallback_and_provenance_cleanup() -> None:
    tokenizer = SimpleUTF8Tokenizer()
    store = MemoryProvenanceStore()

    # Track calls per env instance so we simulate:
    # - slot 0: fails once transiently -> succeeds on retry
    # - slot 1: permanently fails with INFRA_ERROR -> excluded (NEVER reward=0.0!)
    # - slots 2, 3: succeed immediately
    call_counter = {"created": 0}

    class _FlakyEnv(Environment):
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self.closed = False

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            # First created instance fails once; retry gets a new instance index
            if self._idx in (1, 5):  # slot 1 initial + 1 retry both fail persistently
                return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="sandbox OOM")
            if self._idx == 0:  # slot 0 initial fails once, retry gets idx 4 and succeeds
                return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="transient 503")
            return StepResult(observation=Observation(messages=[]), done=True)

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

        async def close(self) -> None:
            self.closed = True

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
    task = TaskSpec(task_id="flaky", prompt=[{"role": "user", "content": "run"}])

    # Partial-Group Fallback: group_size=4, min_group_size=3 -> 3 valid trajectories still succeed!
    res = await coord.run_group(
        task,
        DefaultEnvGroupBuilder(make_flaky),
        RolloutConfig(
            group_size=4,
            min_group_size=3,
            infra_error_retries=1,
            record_stability_info=True,
        ),
    )
    assert res.is_valid_group is True
    assert res.dropped_infra_errors == 1
    assert len(res.group.trajectories) == 3
    assert all(t.meta.status == TrajectoryStatus.COMPLETED and t.reward == 1.0 for t in res.group.trajectories)
    # Provenance from all failed attempts was immediately deleted -> only 3 surviving entries remain!
    assert store.size == 3


async def test_oversampling_early_cutoff_cancels_stragglers_and_cleans_provenance() -> None:
    tokenizer = SimpleUTF8Tokenizer()
    store = MemoryProvenanceStore()
    closed_count = {"n": 0}
    env_index = {"n": 0}

    class _VariableLatencyEnv(Environment):
        def __init__(self, slow: bool) -> None:
            self._slow = slow

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._slow:
                await asyncio.sleep(5.0)
            return StepResult(observation=Observation(messages=[]), done=True)

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

        async def close(self) -> None:
            closed_count["n"] += 1

    def factory() -> Environment:
        i = env_index["n"]
        env_index["n"] += 1
        return _VariableLatencyEnv(slow=(i >= 2))

    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text="fast", policy_version=2),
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
            episode_timeout_s=10.0,
            record_stability_info=True,
        ),
    )
    assert res.is_valid_group is True
    assert len(res.group.trajectories) == 2
    assert res.cancelled_stragglers == 2
    assert closed_count["n"] == 4  # even cancelled stragglers closed their environments!
    assert store.size == 2  # only the 2 kept trajectories retain provenance!


async def test_baseline_probe_extra_sampling_and_staleness_drop() -> None:
    tokenizer = SimpleUTF8Tokenizer()
    store = MemoryProvenanceStore()

    class _FixedRewardEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            self._seed = seed or 0
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            return StepResult(observation=Observation(messages=[]), done=True)

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            # Probes have seed >= 10_000 -> reward 0.5; primary -> reward 1.0
            r = 0.5 if self._seed >= 10_000 else 1.0
            return RewardResult(reward=r, success=(r >= 1.0))

        async def close(self) -> None:
            pass

    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text="ok", policy_version=8),
        tokenizer=tokenizer,
        provenance_store=store,
    )
    coord = GroupRolloutCoordinator(client, tokenizer, provenance_store=store)
    task = TaskSpec(task_id="probes", prompt=[{"role": "user", "content": "test"}])

    res = await coord.run_group(
        task,
        DefaultEnvGroupBuilder(_FixedRewardEnv),
        RolloutConfig(
            group_size=2,
            baseline_probe_count=2,
            max_staleness=4,
            record_stability_info=True,
        ),
        current_step=10,  # staleness = 10 - 8 = 2 <= 4 (kept)
    )
    assert res.is_valid_group is True
    assert len(res.group.primary_trajectories()) == 2
    assert len(res.group.probe_trajectories()) == 2
    assert all(p.meta.role == TrajectoryRole.BASELINE_PROBE and not p.meta.trainable for p in res.group.probe_trajectories())
    assert pytest.approx(res.baseline_reward_mean) == 0.5

    # Packing excludes non-trainable probes by default!
    packed = TrajectoryPacker().pack_group(res.group)
    assert len(packed) == 2
    assert all(p.trainable for p in packed)

    # Now test staleness rejection (current_step=20 -> staleness=12 > 4)
    store2 = MemoryProvenanceStore()
    client2 = MockPolicyClient(
        lambda req, t: MockTurnScript(text="stale", policy_version=8),
        tokenizer=tokenizer,
        provenance_store=store2,
    )
    coord2 = GroupRolloutCoordinator(client2, tokenizer, provenance_store=store2)
    stale_res = await coord2.run_group(
        task,
        DefaultEnvGroupBuilder(_FixedRewardEnv),
        RolloutConfig(group_size=2, max_staleness=4, record_stability_info=True),
        current_step=20,
    )
    assert stale_res.is_valid_group is False
    assert stale_res.dropped_stale == 2
    assert store2.size == 0  # all stale provenance cleaned up!


async def test_coordinator_with_context_compactor_splits_subtrajectories() -> None:
    tokenizer = SimpleUTF8Tokenizer()

    def compactor(prompt_ids: list[int], messages: list[dict[str, object]]):
        # Trigger compaction on turn 1 when context grows past initial prompt
        if len(messages) > 1:
            summary_msgs = [{"role": "system", "content": "COMPACTED_SUMMARY"}]
            return tokenizer.encode_messages(summary_msgs), summary_msgs
        return prompt_ids, messages

    def responder(req, turn_index: int) -> MockTurnScript:
        if turn_index == 0:
            return MockTurnScript(
                text="step1",
                tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "2 + 2"})],
                stop_reason="tool_calls",
                policy_version=1,
            )
        return MockTurnScript(text="ANSWER: 4", stop_reason="stop", policy_version=1)

    client = MockPolicyClient(responder, tokenizer=tokenizer)
    coord = GroupRolloutCoordinator(client, tokenizer, context_compactor=compactor)
    task = TaskSpec(
        task_id="compact-math",
        prompt=[{"role": "user", "content": "2 + 2"}],
        ground_truth={"answer": 4},
    )

    res = await coord.run_group(
        task,
        DefaultEnvGroupBuilder(CalculatorMathEnv),
        RolloutConfig(group_size=1, max_turns=4),
    )
    assert res.is_valid_group is True
    packed = TrajectoryPacker().pack_group(res.group)
    # Context compaction between turn 0 and turn 1 automatically split into 2 SubTrajectories!
    assert len(packed) == 2
    assert packed[0].reward == 1.0
    assert packed[1].reward == 1.0


async def test_group_builder_receives_full_batch_size_upfront() -> None:
    tokenizer = SimpleUTF8Tokenizer()
    observed_sizes: list[int] = []

    class _TrackingBuilder(DefaultEnvGroupBuilder):
        async def make_envs(self, task: TaskSpec, group_size: int) -> list[Environment]:
            observed_sizes.append(group_size)
            return await super().make_envs(task, group_size)

    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text="ANSWER: 2", policy_version=1),
        tokenizer=tokenizer,
    )
    coord = GroupRolloutCoordinator(client, tokenizer)
    task = TaskSpec(
        task_id="batch-size",
        prompt=[{"role": "user", "content": "1+1"}],
        ground_truth={"answer": 2},
    )

    res = await coord.run_group(
        task,
        _TrackingBuilder(CalculatorMathEnv),
        RolloutConfig(group_size=4, baseline_probe_count=2),
    )
    assert res.is_valid_group is True
    assert observed_sizes == [4, 2]


async def test_step_rewards_preserved_through_group_reward_hook() -> None:
    tokenizer = SimpleUTF8TokenBuilder()

    class _StepRewardEnv(Environment):
        def __init__(self) -> None:
            self._turn = 0

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            self._turn += 1
            return StepResult(
                observation=Observation(messages=[{"role": "tool", "content": f"ok-{self._turn}"}]),
                step_reward=0.25,
                done=(self._turn >= 2),
            )

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

        async def close(self) -> None:
            pass

    client = MockPolicyClient(lambda req, t: MockTurnScript(text=f"turn-{t}"), tokenizer=tokenizer)
    coord = GroupRolloutCoordinator(client, tokenizer)
    task = TaskSpec(task_id="step-r", prompt=[{"role": "user", "content": "go"}])

    res = await coord.run_group(
        task,
        DefaultEnvGroupBuilder(_StepRewardEnv),
        RolloutConfig(group_size=2, max_turns=4),
    )
    assert res.is_valid_group is True
    for traj in res.group.trajectories:
        # 1.0 terminal verify reward + 2 * 0.25 step_rewards = 1.5
        assert pytest.approx(traj.reward) == 1.5

    packed = TrajectoryPacker().pack_group(res.group)
    assert len(packed) == 2
    assert [sp.step_reward for sp in packed[0].turn_spans] == [0.25, 0.25]


async def test_command_timeout_and_soft_episode_deadline_verify_instead_of_infra_error() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    now = [0.0]

    class _TimeoutEnv(Environment):
        def __init__(self, *, return_step_timeout: bool) -> None:
            self._return_step_timeout = return_step_timeout
            self.verify_calls = 0

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._return_step_timeout:
                return StepResult(
                    observation=Observation(messages=[{"role": "tool", "content": "Command timed out"}]),
                    status=StepStatus.TIMEOUT,
                    done=True,
                )
            now[0] += 10.0  # advance virtual clock past soft episode_timeout_s=5.0
            return StepResult(
                observation=Observation(messages=[{"role": "tool", "content": "slow step"}]),
                done=False,
            )

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            self.verify_calls += 1
            return RewardResult(reward=0.0, success=False)

        async def close(self) -> None:
            pass

    client = MockPolicyClient(lambda req, t: MockTurnScript(text="while True: pass"), tokenizer=tokenizer)
    task = TaskSpec(task_id="timeout-task", prompt=[{"role": "user", "content": "run"}])

    # Case 1: in-sandbox command timeout (StepStatus.TIMEOUT) -> TRUNCATED_TIMEOUT, NOT INFRA_ERROR
    env1 = _TimeoutEnv(return_step_timeout=True)
    runner1 = EpisodeRunner(client, tokenizer)
    coord1 = GroupRolloutCoordinator(client, tokenizer, episode_runner=runner1)
    res1 = await coord1.run_group(
        task,
        DefaultEnvGroupBuilder(lambda: env1),
        RolloutConfig(group_size=1, max_turns=4, infra_error_retries=2),
    )
    assert res1.is_valid_group is True
    assert res1.dropped_infra_errors == 0
    assert env1.verify_calls == 1
    assert res1.group.trajectories[0].meta.status == TrajectoryStatus.TRUNCATED_TIMEOUT

    # Case 2: soft episode deadline elapsed between turns -> TRUNCATED_TIMEOUT + verify() still runs
    env2 = _TimeoutEnv(return_step_timeout=False)
    runner2 = EpisodeRunner(client, tokenizer, clock=lambda: now[0])
    coord2 = GroupRolloutCoordinator(client, tokenizer, episode_runner=runner2)
    res2 = await coord2.run_group(
        task,
        DefaultEnvGroupBuilder(lambda: env2),
        RolloutConfig(group_size=1, max_turns=4, episode_timeout_s=5.0, infra_error_retries=2),
    )
    assert res2.is_valid_group is True
    assert res2.dropped_infra_errors == 0
    assert env2.verify_calls == 1
    assert res2.group.trajectories[0].meta.status == TrajectoryStatus.TRUNCATED_TIMEOUT


async def test_invalid_group_cancels_slow_baseline_probes_immediately() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    probe_closed = {"n": 0}

    class _InfraFailOrSlowProbeEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            self._is_probe = (seed or 0) >= 10_000
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._is_probe:
                await asyncio.sleep(5.0)
                return StepResult(done=True)
            return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="boom")

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

        async def close(self) -> None:
            if getattr(self, "_is_probe", False):
                probe_closed["n"] += 1

    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text="ok"),
        tokenizer=tokenizer,
        provenance_store=store,
    )
    coord = GroupRolloutCoordinator(client, tokenizer, provenance_store=store)
    task = TaskSpec(task_id="invalid-probe", prompt=[{"role": "user", "content": "x"}])

    res = await asyncio.wait_for(
        coord.run_group(
            task,
            DefaultEnvGroupBuilder(_InfraFailOrSlowProbeEnv),
            RolloutConfig(
                group_size=1,
                baseline_probe_count=2,
                infra_error_retries=0,
                record_stability_info=True,
            ),
        ),
        timeout=1.0,  # would time out at 5s if probes weren't cancelled!
    )
    assert res.is_valid_group is False
    assert probe_closed["n"] == 2
    assert store.size == 0


async def test_token_builder_history_rewrite_and_decoupled_tool_parser() -> None:
    base = SimpleUTF8TokenBuilder()

    class _ThinkStrippingBuilder(SimpleUTF8TokenBuilder):
        """Simulates chat templates (e.g. Qwen3/DeepSeek) rewriting history across turns."""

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
            # Rewrite prompt to a freshly rendered history (breaking prefix continuity)
            rewritten = self.encode_text("REWRITTEN_HISTORY") + obs_ids
            return TurnTokenUpdate(obs_token_ids=obs_ids, next_prompt_ids=rewritten)

    class _InlineCalcParser:
        def parse(self, raw_text: str) -> list[ToolCall]:
            if raw_text.startswith("CALC:"):
                return [ToolCall(id="p1", name="calculate", arguments={"expression": raw_text[5:]})]
            return []

    def responder(req, turn_index: int) -> MockTurnScript:
        if turn_index == 0:
            # Notice tool_calls is empty — decoupled ToolParser extracts it from text!
            return MockTurnScript(text="CALC:3 * 9", stop_reason="tool_calls", policy_version=1)
        return MockTurnScript(text="ANSWER: 27", stop_reason="stop", policy_version=1)

    client = MockPolicyClient(responder, tokenizer=base)
    coord = GroupRolloutCoordinator(
        client,
        _ThinkStrippingBuilder(),
        tool_parser=_InlineCalcParser(),
    )
    task = TaskSpec(
        task_id="parse-and-rewrite",
        prompt=[{"role": "user", "content": "3 * 9"}],
        ground_truth={"answer": 27},
    )

    res = await coord.run_group(
        task,
        DefaultEnvGroupBuilder(CalculatorMathEnv),
        RolloutConfig(group_size=1, max_turns=4),
    )
    assert res.is_valid_group is True
    assert res.group.trajectories[0].reward == 1.0
    packed = TrajectoryPacker().pack_group(res.group)
    # Prefix discontinuity caused by template history rewrite cleanly splits into 2 SubTrajectories!
    assert len(packed) == 2


async def test_episode_records_tool_calls_stops_on_length_and_respects_reset_timeout() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    seen_summary: list[TrajectorySummary] = []
    step_calls = {"n": 0}

    class _InspectEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            # Longer than step_timeout_s=0.05, shorter than reset_timeout_s=0.5
            await asyncio.sleep(0.08)
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            step_calls["n"] += 1
            return StepResult(
                observation=Observation(messages=[{"role": "tool", "content": "ok"}]),
                done=False,
            )

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            seen_summary.append(trajectory_summary)
            return RewardResult(reward=0.5, success=False)

        async def close(self) -> None:
            pass

    def responder(req, turn_index: int) -> MockTurnScript:
        if turn_index == 0:
            return MockTurnScript(
                text="calling tool",
                tool_calls=[ToolCall(id="tc-1", name="search", arguments={"q": "verl"})],
                stop_reason="tool_calls",
                policy_version=1,
            )
        # Turn 1 hits generation length limit -> must NOT call env.step() again!
        return MockTurnScript(text="truncated output...", stop_reason="length", policy_version=1)

    client = MockPolicyClient(responder, tokenizer=tokenizer)
    coord = GroupRolloutCoordinator(client, tokenizer)
    task = TaskSpec(task_id="bugfix-ep", prompt=[{"role": "user", "content": "go"}])

    res = await coord.run_group(
        task,
        DefaultEnvGroupBuilder(_InspectEnv),
        RolloutConfig(
            group_size=1,
            max_turns=4,
            reset_timeout_s=0.5,
            step_timeout_s=0.05,
        ),
    )
    assert res.is_valid_group is True
    assert res.group.trajectories[0].meta.status == TrajectoryStatus.TRUNCATED_LENGTH
    assert step_calls["n"] == 1  # turn 1 (stop_reason='length') skipped env.step()!
    assert len(seen_summary) == 1
    assistant_msgs = [m for m in seen_summary[0].messages if m.get("role") == "assistant"]
    assert assistant_msgs[0]["tool_calls"][0]["name"] == "search"
