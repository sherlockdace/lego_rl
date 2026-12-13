"""Pure-CPU contract tests for the thin ``verl`` V1 adapter layer (``lego_rl.adapters.verl``).

Verifies exact ``verl 0.11.0.dev`` integration contracts without requiring
``verl``, ``torch``, ``ray``, or GPUs installed:
- ``VerlPolicyClient`` (``global_steps``, ``enable_tool_parser`` gating, aborted generation, provenance)
- ``VerlContinuousTokenBuilder`` (boundary token trimming & concurrent ``tools`` isolation)
- ``VerlTrajectoryConverter`` (``tq_schema`` fields, ``loss_mask``, ``rm_scores``, top-k tensors)
- ``LegoRolloutWorker`` & ``LegoAgentLoopManager`` (multi-domain ``RolloutConfig``, Partial-Group Fallback,
  ``PROMPT_FAILURE``, ``NonTensorData`` unwrapping, validation overrides)
- ``factory.py`` (4 universal modes ``custom`` / ``custom_group`` / ``remote_http`` / ``harness`` +
  ``sandbox_provider`` / ``verify_provider`` signature injection)
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from lego_rl.adapters.verl import (
    PROMPT_FAILURE,
    PROMPT_FINISHED,
    SESSION_FINISHED,
    InMemoryTransferQueueBackend,
    LegoAgentLoopManager,
    LegoRolloutWorker,
    VerlContinuousTokenBuilder,
    VerlPolicyClient,
    VerlTrajectoryConverter,
    build_domain_rollout_configs_from_verl_config,
    build_env_registry_from_lego_config,
    build_rollout_configs_from_verl_config,
    create_verl_workers,
    session_key,
    trajectory_key,
)
from lego_rl.bridge import (
    AgentHarness,
    HarnessContext,
    RolloutConfig,
    SamplingRequest,
    SandboxedAgentHarness,
    SimpleUTF8TokenBuilder,
)
from lego_rl.bridge.packer import PackedSubTrajectory, TurnSpan
from lego_rl.env import (
    Action,
    DefaultEnvGroupBuilder,
    EnvGroupBuilder,
    Environment,
    EnvRegistry,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolEnvironment,
    ToolSchema,
    TrajectorySummary,
    tool,
)
from lego_rl.provenance import MemoryProvenanceStore
from lego_rl.sandbox import SandboxProvider


class _SimpleMathEnv(ToolEnvironment):
    def __init__(self) -> None:
        super().__init__(
            verifier=lambda ctx: RewardResult(
                reward=1.0 if str(ctx.task.ground_truth.get("answer")) in ctx.summary.final_text else 0.0,
                success=str(ctx.task.ground_truth.get("answer")) in ctx.summary.final_text,
            )
        )

    @tool
    def calculate(self, expression: str) -> str:
        """Evaluate arithmetic."""
        return str(eval(expression, {"__builtins__": {}}, {}))


class _InjectedCustomEnv(Environment):
    def __init__(
        self,
        *,
        sandbox_provider: SandboxProvider | None = None,
        verify_provider: SandboxProvider | None = None,
        bonus: float = 0.0,
    ) -> None:
        self.sandbox_provider = sandbox_provider
        self.verify_provider = verify_provider
        self.bonus = bonus

    async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
        return Observation(messages=list(task.prompt)), []

    async def step(self, action: Action) -> StepResult:
        return StepResult(done=True)

    async def verify(self, summary: TrajectorySummary) -> RewardResult:
        ok = self.sandbox_provider is not None and self.verify_provider is not None
        return RewardResult(reward=(1.0 if ok else 0.0) + self.bonus, success=ok)


def make_injected_env(
    *,
    sandbox_provider: SandboxProvider | None = None,
    verify_provider: SandboxProvider | None = None,
    bonus: float = 0.0,
) -> Environment:
    return _InjectedCustomEnv(
        sandbox_provider=sandbox_provider,
        verify_provider=verify_provider,
        bonus=bonus,
    )


def make_custom_group_builder(*, tag: str = "default") -> EnvGroupBuilder:
    class _TaggedEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            return StepResult(done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0 if tag == "ok" else 0.0, success=(tag == "ok"))

    return DefaultEnvGroupBuilder(_TaggedEnv)


def make_test_harness(sandbox_provider: SandboxProvider | None = None) -> AgentHarness:
    """Build a task-ID-driven agent using the injected sandbox_provider."""
    assert sandbox_provider is not None

    async def _agent(ctx: HarnessContext) -> None:
        """Prompt the tracked policy using the task ID from ctx."""
        assert ctx.asgi_app is not None
        transport = httpx.ASGITransport(app=ctx.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as http:
            r = await http.post(
                f"/sessions/{ctx.session_id}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": ctx.task.task_id}], "temperature": 0.0},
            )
            assert r.status_code == 200

    return SandboxedAgentHarness(
        sandbox_provider,
        _agent,
        verifier=lambda _ctx: RewardResult(reward=1.0, success=True),
    )


@dataclass
class _FakeTokenOutput:
    token_ids: list[int]
    log_probs: list[float] | None = None
    routed_experts: Any = None
    stop_reason: str | None = "completed"
    extra_fields: dict[str, Any] = field(default_factory=dict)


class _FakeLLMServerClient:
    def __init__(self, tokenizer: SimpleUTF8TokenBuilder, *, global_steps: int = 42, reply: str = "ANSWER: 12") -> None:
        self._tokenizer = tokenizer
        self._global_steps = global_steps
        self._reply = reply
        self.calls: list[dict[str, Any]] = []
        self.abort_next = False

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        **kwargs: Any,
    ) -> _FakeTokenOutput:
        """Record request_id, prompt_ids and sampling_params, ignoring kwargs and emulating the engine limit."""
        self.calls.append(
            {"request_id": request_id, "prompt_ids": list(prompt_ids), "sampling_params": dict(sampling_params)}
        )
        if self.abort_next:
            self.abort_next = False
            return _FakeTokenOutput(token_ids=[], stop_reason="aborted")
        token_ids = self._tokenizer.encode_text(self._reply)[:sampling_params.get("max_tokens")]
        n = len(token_ids)
        return _FakeTokenOutput(
            token_ids=token_ids,
            log_probs=[-0.2] * n,
            routed_experts=np.zeros((n, 2, 2), dtype=np.int16),
            stop_reason="completed",
            extra_fields={
                "global_steps": self._global_steps,
                "min_global_steps": self._global_steps,
                "max_global_steps": self._global_steps,
                "response_topk_ids": np.ones((n, 4), dtype=np.int32),
                "response_topk_log_probs": np.full((n, 4), -0.5, dtype=np.float32),
                "response_support_complete": np.ones(n, dtype=np.bool_),
            },
        )


async def test_verl_policy_client_provenance_abort_and_tool_parser_gating() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=42)

    @dataclass
    class _FakeFunctionCall:
        name: str
        arguments: str

    class _FakeVerlToolParser:
        stop_token_ids = [999]
        extract_calls = 0

        async def extract_tool_calls(self, token_ids: list[int]) -> tuple[str, list[_FakeFunctionCall]]:
            self.extract_calls += 1
            return "cleaned", [_FakeFunctionCall(name="calculate", arguments='{"expression": "6+6"}')]

    verl_tp = _FakeVerlToolParser()
    client = VerlPolicyClient(fake_llm, tokenizer, provenance_store=store, verl_tool_parser=verl_tp)

    # 1. enable_tool_parser=True -> injects stop_token_ids & extracts tool calls
    out_tools = await client.sample_turn(
        SamplingRequest(
            request_id="req-tools",
            prompt_token_ids=[1, 2, 3],
            sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
            enable_tool_parser=True,
            record_rollout_logprobs=True,
            record_sampling_logprobs=True,
            record_stability_info=True,
        ),
        turn_index=0,
    )
    assert fake_llm.calls[-1]["sampling_params"].get("stop_token_ids") == [999]
    assert verl_tp.extract_calls == 1
    assert out_tools.tool_calls[0].name == "calculate"
    assert out_tools.record.policy_version == 42
    assert out_tools.record.sampling_logprobs == out_tools.record.rollout_logprobs
    assert out_tools.record.provenance_ref is not None
    hydrated = await store.get(out_tools.record.provenance_ref)
    assert hydrated is not None and "routed_experts" in hydrated and "response_topk_log_probs" in hydrated

    # 2. enable_tool_parser=False (tool-less domain on shared worker) -> NO stop_token_ids & NO extract_tool_calls!
    out_plain = await client.sample_turn(
        SamplingRequest(
            request_id="req-plain",
            prompt_token_ids=[1, 2, 3],
            sampling_params={"temperature": 1.0, "top_p": 0.9, "top_k": 50},
            enable_tool_parser=False,
            record_rollout_logprobs=True,
            record_sampling_logprobs=True,
        ),
        turn_index=0,
    )
    assert "stop_token_ids" not in fake_llm.calls[-1]["sampling_params"]
    assert verl_tp.extract_calls == 1  # unchanged!
    assert out_plain.tool_calls == []
    assert out_plain.text == "ANSWER: 12"
    assert out_plain.record.sampling_logprobs is None  # top_p=0.9 without engine sampling_log_probs

    # 3. Aborted engine output raises RuntimeError (classified as INFRA_ERROR by EpisodeRunner)
    fake_llm.abort_next = True
    with pytest.raises(RuntimeError, match="aborted"):
        await client.sample_turn(
            SamplingRequest(request_id="req-abort", prompt_token_ids=[1], sampling_params={}),
            turn_index=0,
        )


def test_verl_continuous_token_builder_boundary_trim_and_tools_isolation() -> None:
    @dataclass(frozen=True)
    class _MergeRes:
        token_ids: list[int]
        removed_prefix_token_count: int = 0

    class _FakeVerlCTBuilder:
        def __init__(self) -> None:
            self.tokenizer = SimpleUTF8TokenBuilder()
            self.seen_tools: list[Any] = []

        def build_initial_tokens(self, messages, *, tools=None):
            self.seen_tools.append(tools)
            return [1, 2, 3]

        def merge_assistant_tokens(self, runtime_token_ids, assistant_token_ids):
            # Simulate boundary trailing newline trim of 1 token from assistant_token_ids
            return _MergeRes(
                token_ids=list(runtime_token_ids) + list(assistant_token_ids[:-1]),
                removed_prefix_token_count=1,
            )

        def merge_context_tokens(self, previous_messages, updated_messages, runtime_token_ids, *, tools=None):
            self.seen_tools.append(tools)
            return _MergeRes(
                token_ids=list(runtime_token_ids) + [90, 91],
                removed_prefix_token_count=1,
            )

    fake_ct = _FakeVerlCTBuilder()
    ct = VerlContinuousTokenBuilder(fake_ct)

    tools_schema = [ToolSchema(name="calc", description="math", parameters={})]
    init_with_tools = ct.encode_messages([{"role": "user", "content": "hi"}], tools=tools_schema)
    init_without_tools = ct.encode_messages([{"role": "user", "content": "hi"}], tools=None)
    assert init_with_tools == [1, 2, 3] and init_without_tools == [1, 2, 3]
    assert fake_ct.seen_tools[0] is not None
    assert fake_ct.seen_tools[1] is None

    upd = ct.append_turn(
        [1, 2, 3],
        [10, 11, 12],
        [{"role": "tool", "content": "ok"}],
        history_messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "call"},
            {"role": "tool", "content": "ok"},
        ],
        tools=tools_schema,
    )
    assert upd.trimmed_gen_tokens == 1
    assert upd.obs_token_ids == [90, 91]
    assert upd.is_prefix_continuous([1, 2, 3], [10, 11, 12]) is True


@pytest.mark.parametrize(
    "place_step_rewards, expected",
    [(False, [0, 0, 1, 0, 0]), (True, [0.25, 0, 0.75, 0, 0])],
)
def test_reward_after_final_tool_observation(place_step_rewards: bool, expected: list[float]) -> None:
    """Check the expected token rewards for each place_step_rewards mode after a tool hits the turn limit."""
    sub = PackedSubTrajectory(
        episode_id="ep",
        group_id="group",
        task_id="tool",
        prompt_ids=np.array([10]),
        response_ids=np.array([11, 12, 13, 14, 15]),
        response_mask=np.array([1, 0, 1, 0, 0]),
        turn_spans=[
            TurnSpan(turn_index=0, start_idx=0, end_idx=1, step_reward=0.25),
            TurnSpan(turn_index=1, start_idx=2, end_idx=3, step_reward=0.25),
        ],
        total_episode_step_reward=0.5,
        reward=1.0,
    )
    converter = VerlTrajectoryConverter(use_torch=False, place_step_rewards=place_step_rewards)
    fields, _ = converter.to_tq_entry(sub, global_steps=0)
    np.testing.assert_array_equal(fields["rm_scores"], expected)


async def test_lego_agent_loop_manager_multi_domain_partial_fallback_and_prompt_failure() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    tq_backend = InMemoryTransferQueueBackend()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=15)
    policy = VerlPolicyClient(fake_llm, tokenizer, provenance_store=store)

    created = {"n": 0}

    class _PartiallyFlakyEnv(Environment):
        def __init__(self, idx: int) -> None:
            self._idx = idx

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            if self._idx == 0:
                return StepResult(status=StepStatus.INFRA_ERROR, done=True, error_detail="pod evicted")
            return StepResult(observation=Observation(messages=[]), done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

    class _TurnTrackingEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            return StepResult(observation=Observation(messages=[{"role": "user", "content": "next"}]), done=False)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=float(summary.num_turns), success=True)

    class _AlwaysInfraErrorEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            raise RuntimeError("cluster down")

        async def step(self, action: Action) -> StepResult:
            return StepResult(status=StepStatus.INFRA_ERROR, done=True)

        async def verify(self, summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=0.0)

    def make_flaky() -> Environment:
        i = created["n"]
        created["n"] += 1
        return _PartiallyFlakyEnv(i)

    registry = EnvRegistry()
    registry.register_env("math", _SimpleMathEnv)
    registry.register_env("flaky", make_flaky)
    registry.register_env("single_turn", _TurnTrackingEnv)
    registry.register_env("dead", _AlwaysInfraErrorEnv)

    base_cfg = RolloutConfig(
        group_size=3,
        min_group_size=2,
        max_turns=3,
        baseline_probe_count=1,
        infra_error_retries=0,
        record_rollout_logprobs=True,
        record_sampling_logprobs=True,
        record_stability_info=True,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )
    single_turn_cfg = RolloutConfig(
        group_size=2,
        min_group_size=2,
        max_turns=1,
        max_response_tokens=8,
        infra_error_retries=0,
        record_rollout_logprobs=True,
    )

    worker = LegoRolloutWorker(
        policy_client=policy,
        tokenizer=tokenizer,
        tq_backend=tq_backend,
        rollout_config=base_cfg,
        domain_rollout_configs={"single_turn": single_turn_cfg},
        env_registry=registry,
        provenance_store=store,
        converter=VerlTrajectoryConverter(use_torch=False),
        include_non_trainable=True,
    )
    manager = LegoAgentLoopManager.create(llm_client=fake_llm, workers=[worker])

    manager.generate_sequences(
        [
            {
                "uid": "uid-math",
                "data_source": "math",
                "global_steps": 15,
                "raw_prompt": [{"role": "user", "content": "What is 6 + 6?"}],
                "reward_model": {"ground_truth": {"answer": 12}},
            },
            {
                "uid": "uid-flaky",
                "data_source": "flaky",
                "global_steps": 15,
                "raw_prompt": [{"role": "user", "content": "Run sandbox"}],
            },
            {
                "uid": "uid-single",
                "data_source": "single_turn",
                "global_steps": 15,
                "raw_prompt": [{"role": "user", "content": "One shot"}],
            },
            {
                "uid": "uid-dead",
                "data_source": "dead",
                "global_steps": 15,
                "raw_prompt": [{"role": "user", "content": "Crash"}],
            },
        ]
    )
    await manager.wait_all()

    train_tags = tq_backend.tags["train"]
    train_fields = tq_backend.fields["train"]

    assert train_tags["uid-math"]["status"] == PROMPT_FINISHED
    assert train_tags["uid-flaky"]["status"] == PROMPT_FINISHED
    assert train_tags["uid-single"]["status"] == PROMPT_FINISHED
    assert train_tags["uid-dead"]["status"] == PROMPT_FAILURE

    # Math group: 3 primaries + 1 non-trainable probe (loss_mask == 0)
    for s in range(4):
        assert train_tags[session_key("uid-math", s)]["status"] == SESSION_FINISHED
        f = train_fields[trajectory_key("uid-math", s, 0)]
        assert len(f["input_ids"]) == len(f["prompts"]) + len(f["responses"])
        assert len(f["rollout_log_probs"]) == len(f["responses"])
        assert "routed_experts" in f and "rollout_topk_log_probs" in f
    assert np.all(train_fields[trajectory_key("uid-math", 3, 0)]["loss_mask"] == 0)

    # Flaky group: slot 0 INFRA_ERROR excluded -> 2 primaries + 1 probe = 3 sessions
    assert session_key("uid-flaky", 2) in train_tags
    assert session_key("uid-flaky", 3) not in train_tags

    # Domain rollout override: single_turn ran max_turns=1 (reward == 1.0) & max_response_tokens=8
    assert any(call["sampling_params"].get("max_tokens") == 8 for call in fake_llm.calls)
    single_f = train_fields[trajectory_key("uid-single", 0, 0)]
    assert pytest.approx(float(single_f["rm_scores"][-1])) == 1.0
    assert len(single_f["responses"]) <= 8

    await manager.aclose()


async def test_nontensor_val_unwrap_uid_guard_and_universal_factory_wiring(tmp_path: Path) -> None:
    """Exercise a mixed validation batch using sandbox workspaces under tmp_path."""
    tokenizer = SimpleUTF8TokenBuilder()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=9)
    tq_backend = InMemoryTransferQueueBackend()

    # 1. No environment configured -> explicit ValueError
    with pytest.raises(ValueError, match="at least one environment"):
        build_env_registry_from_lego_config({})

    # 2. Universal factory wiring: custom (with sandbox_provider & verify_provider injection),
    #    custom_group, remote_http, harness, plus per-domain rollout overrides!
    verl_cfg = {
        "actor_rollout_ref": {
            "model": {"path": "fake-model"},
            "rollout": {
                "n": 4,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "calculate_log_probs": True,
                "topk_log_probs": 4,
                "response_length": 256,
                "val_kwargs": {"n": 1, "temperature": 0.0},
                "agent": {"num_workers": 1},
            },
        },
        "lego_rl": {
            "tool_parser": None,
            "sandbox": {"provider": "local", "base_dir": str(tmp_path / "sbx")},
            "verify_sandbox": {"provider": "local", "base_dir": str(tmp_path / "verify_sbx")},
            "rollout": {"group_size": 2, "min_group_size": 2, "max_turns": 4},
            "environments": {
                "injected": {
                    "factory": f"{__name__}:make_injected_env",
                    "kwargs": {"bonus": 0.5},
                    "rollout": {
                        "max_turns": 1,
                        "max_response_tokens": 64,
                        "retry_after_first_turn": False,
                    },
                },
                "grouped": {
                    "type": "custom_group",
                    "factory": f"{__name__}:make_custom_group_builder",
                    "kwargs": {"tag": "ok"},
                },
                "remote_svc": {
                    "endpoint": "http://127.0.0.1:59999",
                },
                "harness_dom": {
                    "harness": f"{__name__}:make_test_harness",
                    "enforce_sampling_params": True,
                    "use_tcp_server": False,
                },
            },
        },
    }

    base_train_cfg, base_val_cfg = build_rollout_configs_from_verl_config(verl_cfg)
    dom_train, _dom_val = build_domain_rollout_configs_from_verl_config(verl_cfg, base_train_cfg, base_val_cfg)
    assert dom_train["injected"].max_turns == 1
    assert dom_train["injected"].max_response_tokens == 64
    assert base_train_cfg.retry_after_first_turn is True
    assert dom_train["injected"].retry_after_first_turn is False

    workers = create_verl_workers(
        verl_cfg,
        fake_llm,
        use_ray=False,
        tq_backend=tq_backend,
        tokenizer=tokenizer,
    )
    manager = LegoAgentLoopManager.create(config=verl_cfg, workers=workers)

    class NonTensorData:
        def __init__(self, data: Any) -> None:
            self.data = data
            self.shape = ()

    class NonTensorStack:
        def __init__(self, items: list[Any]) -> None:
            self._items = [NonTensorData(x) for x in items]

        def __getitem__(self, idx: int) -> NonTensorData:
            return self._items[idx]

    class _FakeTensorDict(dict):
        def __len__(self) -> int:
            return 3

        def chunk(self, n: int) -> list[_FakeTensorDict]:
            return [self]

    val_batch = _FakeTensorDict(
        {
            "validate": NonTensorData(True),
            "uid": NonTensorStack(["val-inj", "val-grp", "val-har"]),
            "data_source": NonTensorStack(["injected", "grouped", "harness_dom"]),
            "global_steps": NonTensorStack([9, 9, 9]),
            "raw_prompt": NonTensorStack(
                [
                    [{"role": "user", "content": "check providers"}],
                    [{"role": "user", "content": "check group"}],
                    [],  # The harness builds the initial message from the task ID.
                ]
            ),
        }
    )
    manager.generate_sequences(val_batch)
    await manager.wait_all()

    assert tq_backend.tags["val"]["val-inj"]["status"] == PROMPT_FINISHED
    assert tq_backend.tags["val"]["val-grp"]["status"] == PROMPT_FINISHED
    assert tq_backend.tags["val"]["val-har"]["status"] == PROMPT_FINISHED
    assert pytest.approx(float(tq_backend.fields["val"]["val-inj_0_0"]["rm_scores"][-1])) == 1.5
    assert pytest.approx(float(tq_backend.fields["val"]["val-grp_0_0"]["rm_scores"][-1])) == 1.0
    assert pytest.approx(float(tq_backend.fields["val"]["val-har_0_0"]["rm_scores"][-1])) == 1.0

    # Underscore in uid violates verl tq_schema.uid_of()
    with pytest.raises(ValueError, match="forbids '_'"):
        await manager.workers[0]._run_prompt_group(
            {"uid": "bad_uid", "data_source": "injected", "raw_prompt": [{"role": "user", "content": "x"}]},
            partition_id="train",
        )

    await manager.aclose()


async def test_verl_debug_jsonl_logger(tmp_path: Path) -> None:
    """Check that the configured worker writes a rollout log in tmp_path."""

    tokenizer = SimpleUTF8TokenBuilder()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=11, reply="ANSWER: 12")
    tq_backend = InMemoryTransferQueueBackend()
    dump_dir = tmp_path / "verl_debug_dumps"

    verl_cfg = {
        "actor_rollout_ref": {
            "model": {"path": "fake-model"},
            "rollout": {"n": 1, "agent": {"num_workers": 1}},
        },
        "lego_rl": {
            "tool_parser": None,
            "environment": {"domain": "math", "factory": f"{__name__}:_SimpleMathEnv"},
            "debug": {"dump_jsonl_dir": str(dump_dir), "sample_rate": 1.0},
        },
    }
    workers = create_verl_workers(verl_cfg, fake_llm, use_ray=False, tq_backend=tq_backend, tokenizer=tokenizer)
    manager = LegoAgentLoopManager.create(config=verl_cfg, workers=workers)
    manager.generate_sequences(
        [
            {
                "uid": "dbg-1",
                "data_source": "math",
                "global_steps": 11,
                "raw_prompt": [{"role": "user", "content": "6+6"}],
                "reward_model": {"ground_truth": {"answer": 12}},
            }
        ]
    )
    await manager.wait_all()
    await manager.aclose()

    dumped_files = list(dump_dir.glob("train-pid*.jsonl"))
    assert len(dumped_files) == 1
    rec = json.loads(dumped_files[0].read_text(encoding="utf-8").strip())
    assert rec["group_id"] == "dbg-1" and rec["step"] == 11 and rec["reward"] == 1.0


def _dummy_worker_factory(_cfg: Any, _llm: Any) -> list[str]:
    return ["colon-ok"]


def test_worker_factory_colon_path() -> None:
    """Accept a module:symbol path for the optional worker factory."""
    assert LegoAgentLoopManager._build_workers_from_config(
        {"lego_rl": {"worker_factory": f"{__name__}:_dummy_worker_factory"}},
        llm_client=None,
    ) == ["colon-ok"]


async def test_single_environment_rollout_applies_to_fallback_and_preflight(tmp_path: Path) -> None:
    """Use tmp_path for an aliased dataset and verify preflight, train and validation routing."""
    from lego_rl.cli import check_datasets

    config = {
        "lego_rl": {
            "environment": {
                "domain": "math",
                "factory": f"{__name__}:_SimpleMathEnv",
                "rollout": {"group_size": 2, "temperature": 0.3, "max_turns": 1},
            }
        }
    }
    row = {"uid": "q1", "data_source": "quiz", "prompt": "6+6", "ground_truth": {"answer": 12}}
    path = tmp_path / "quiz.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    report = await check_datasets([path], config=config, adapter="verl")
    assert report.ok and report.dry_run_domains["quiz"] == ["calculate"]
    tokenizer = SimpleUTF8TokenBuilder()
    client = _FakeLLMServerClient(tokenizer)
    backend = InMemoryTransferQueueBackend()
    (worker,) = create_verl_workers(config, client, use_ray=False, tokenizer=tokenizer, tq_backend=backend)
    await worker.generate_sequences([row])
    await worker.wait_all()
    await worker.generate_sequences([{**row, "validate": True}])
    await worker.aclose()
    assert [call["sampling_params"]["temperature"] for call in client.calls] == [0.3, 0.3, 0.0]
    assert backend.tags["train"]["q1"]["status"] == PROMPT_FINISHED


@pytest.mark.parametrize(
    ("settings", "key"),
    [
        ({"rollout": {"group_size": 2, "min_group_size": 3}}, "min_group_size"),
        ({"rollout": {"step_timeout_s": -1}}, "step_timeout_s"),
        ({"rollout": {"verify_timeout_s": float("inf")}}, "verify_timeout_s"),
        ({"rollout": {"max_turns": 0}}, "max_turns"),
        ({"rollout": {"max_truns": 2}}, "max_truns"),
        ({"kwargs": {"bonnus": 1}}, "bonnus"),
        ({"endpoint": "http://local", "factory": None, "use_task_id": True}, "use_task_id"),
        ({"sandbox": {"provider": "code_pool"}}, "endpoint"),
        ({"sandbox": {"provider": "custom", "factory": "builtins:dict"}}, "SandboxProvider"),
        ({"type": "remote_http", "factory": None}, "endpoint"),
        ({"endpoint": "http://example.test"}, "factory"),
    ],
)
async def test_preflight_detects_unused_domain_errors(tmp_path: Path, settings: dict, key: str) -> None:
    """Check that settings on an unsampled domain report key even with resets disabled in tmp_path."""
    from lego_rl.cli import check_datasets

    path = tmp_path / "data.jsonl"
    path.write_text('{"prompt":"test","data_source":"ok"}', encoding="utf-8")
    env = {"factory": f"{__name__}:make_injected_env"}
    config = {"lego_rl": {"environments": {"ok": env, "broken": {**env, **settings}}}}
    report = await check_datasets([path], config=config, dry_run_reset=0, adapter="verl")
    assert any("broken" in issue.message and key in issue.message for issue in report.errors), report.errors


async def test_configured_provider_sharing_and_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use monkeypatch to track provider injection, sharing and cleanup across worker and CLI."""
    from unittest.mock import AsyncMock, Mock

    from lego_rl.cli import check_datasets
    from lego_rl.sandbox import LocalSubprocessSandboxProvider

    provider = LocalSubprocessSandboxProvider()
    provider.aclose = AsyncMock()
    factory = Mock(return_value=provider)
    monkeypatch.setattr(f"{__name__}.make_provider", factory, raising=False)
    lego = {
        "environment": {"factory": f"{__name__}:make_injected_env"},
        "environments": {"other": {"factory": f"{__name__}:make_injected_env"}},
        "sandbox": {"provider": "custom", "factory": f"{__name__}:make_provider", "kwargs": {"pool": "dev"}},
    }
    registry, domain = build_env_registry_from_lego_config(lego)
    envs = await registry.create_group_builder(domain).make_envs(TaskSpec(task_id="x", prompt=[]), 2)
    envs.extend(await registry.create_group_builder("other").make_envs(TaskSpec(task_id="y", prompt=[]), 1))
    assert envs[0] is not envs[1]
    assert all(env.sandbox_provider is env.verify_provider is provider for env in envs)
    factory.assert_called_once_with(pool="dev")
    await registry.aclose()
    await registry.aclose()
    provider.aclose.assert_awaited_once()

    tokenizer = SimpleUTF8TokenBuilder()
    (worker,) = create_verl_workers(
        {"lego_rl": lego},
        _FakeLLMServerClient(tokenizer),
        use_ray=False,
        tokenizer=tokenizer,
        tq_backend=InMemoryTransferQueueBackend(),
    )
    await worker.aclose()
    assert provider.aclose.await_count == 2

    report = await check_datasets(config={"lego_rl": lego})
    assert [issue.code for issue in report.errors] == ["no_dataset_files"]
    assert provider.aclose.await_count == 3


def test_rollout_precedence_and_domain_isolation() -> None:
    """Validate merged overrides, inherited bounds and untouched validation sampling."""
    config = {
        "actor_rollout_ref": {"rollout": {"n": 4, "val_kwargs": {"n": 2, "temperature": 0.1}}},
        "lego_rl": {
            "rollout": {"min_group_size": 3, "temperature": 0.2, "sampling_params": {"seed": 42}},
            "environments": {
                "a": {
                    "rollout": {
                        "group_size": 1,
                        "min_group_size": None,
                        "max_turns": 3,
                        "retry_after_first_turn": "false",
                        "temperature": 0.5,
                        "sampling_params": {"temperature": 0.7},
                    }
                },
                "b": {"rollout": {"max_turns": 2}},
            },
        },
    }
    base = build_rollout_configs_from_verl_config(config)
    train, val = build_domain_rollout_configs_from_verl_config(config, *base)
    assert train["a"].effective_min_group_size == 1
    assert train["a"].sampling_params["temperature"] == 0.7
    assert train["a"].sampling_params["seed"] == 42
    assert not train["a"].retry_after_first_turn and not val["a"].retry_after_first_turn
    assert train["b"].sampling_params["temperature"] == base[0].sampling_params["temperature"] == 0.2
    assert val["a"].group_size == 2 and val["a"].max_turns == 3
    assert val["a"].sampling_params["temperature"] == 0.1 and "seed" not in val["a"].sampling_params
    del config["lego_rl"]["environments"]["a"]["rollout"]["min_group_size"]
    with pytest.raises(ValueError, match="min_group_size"):
        build_domain_rollout_configs_from_verl_config(config, *base)


async def test_custom_task_conversion_in_preflight_and_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pytestconfig: pytest.Config,
) -> None:
    """Use monkeypatch and pytestconfig to load the example and check rows in tmp_path across both paths."""
    monkeypatch.syspath_prepend(pytestconfig.rootpath)
    from lego_rl.cli import check_datasets

    config = {
        "lego_rl": {
            "task_spec_converter": "examples.environments.python_bugfix.env:row_to_task_spec",
            "environment": {"domain": "python_bugfix", "factory": f"{__name__}:make_injected_env"},
        }
    }
    row = {
        "task_id": "bug-1",
        "uid": "uid-1",
        "prompt": [{"role": "user", "content": "fix"}],
        "initial_files": {"a.py": ""},
        "hidden_tests": {"a.py": "private"},
    }
    path = tmp_path / "raw.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    invalid = await check_datasets([path], config=config)
    assert any(i.code == "task_spec_conversion_error" and i.row == 0 for i in invalid.errors), invalid.errors
    backend = InMemoryTransferQueueBackend()
    tokenizer = SimpleUTF8TokenBuilder()
    client = _FakeLLMServerClient(tokenizer)
    (worker,) = create_verl_workers(config, client, use_ray=False, tokenizer=tokenizer, tq_backend=backend)
    await worker.generate_sequences([row])
    await worker.wait_all()
    assert backend.tags["train"]["uid-1"]["status"] == PROMPT_FAILURE and not client.calls

    row["hidden_tests"] = {"test.py": "private"}
    row["uid"] = "uid-2"
    path.write_text(json.dumps(row), encoding="utf-8")
    valid = await check_datasets([path], config=config)
    assert valid.ok and not valid.warnings and valid.domain_counts == {"python_bugfix": 1}
    await worker.generate_sequences([row])
    await worker.aclose()
    assert backend.tags["train"]["uid-2"]["status"] == PROMPT_FINISHED
    assert len(client.calls) == 1


async def test_unknown_domain_fails_before_sampling() -> None:
    """A plural map has no implicit fallback, even when it contains only one domain."""
    tokenizer = SimpleUTF8TokenBuilder()
    client = _FakeLLMServerClient(tokenizer)
    backend = InMemoryTransferQueueBackend()
    config = {"lego_rl": {"environments": {"math": {"factory": f"{__name__}:_SimpleMathEnv"}}}}
    (worker,) = create_verl_workers(config, client, use_ray=False, tokenizer=tokenizer, tq_backend=backend)
    try:
        await worker.generate_sequences([{"uid": "q1", "data_source": "typo", "prompt": "6+6"}])
        await worker.wait_all()
        assert backend.tags["train"]["q1"]["status"] == PROMPT_FAILURE
        assert not client.calls
    finally:
        await worker.aclose()


async def test_completed_worker_failure_reaches_manager() -> None:
    """Report an early queue failure even after the task has left the in-flight set."""
    failed = asyncio.Event()

    class BrokenQueue(InMemoryTransferQueueBackend):
        async def async_kv_put(self, **kwargs):
            """Signal failure before publishing the status fields in kwargs."""
            failed.set()
            raise ConnectionError("queue offline")

    tokenizer = SimpleUTF8TokenBuilder()
    worker = LegoRolloutWorker(
        policy_client=VerlPolicyClient(_FakeLLMServerClient(tokenizer), tokenizer),
        tokenizer=tokenizer,
        tq_backend=BrokenQueue(),
        rollout_config=RolloutConfig(group_size=1),
        default_group_builder=DefaultEnvGroupBuilder(_SimpleMathEnv),
    )
    manager = LegoAgentLoopManager(workers=[worker])
    manager.generate_sequences([{"uid": "q1", "prompt": "6+6"}])
    await asyncio.wait_for(failed.wait(), timeout=2)
    await asyncio.sleep(0)
    with pytest.raises(ConnectionError, match="queue offline"):
        await manager.wait_all()
    await manager.aclose()


@pytest.mark.parametrize("minimum, expected", [(2, PROMPT_FAILURE), (1, PROMPT_FINISHED)])
async def test_publish_only_if_enough_primary_sessions_have_tokens(minimum, expected) -> None:
    """Check minimum after packing and verify expected status before any partial publication."""
    from lego_rl.bridge import MockPolicyClient, MockTurnScript

    replies = iter(["ok", "", "probe"])
    queue = InMemoryTransferQueueBackend()
    worker = LegoRolloutWorker(
        policy_client=MockPolicyClient(lambda request, turn: MockTurnScript(text=next(replies))),
        tokenizer=SimpleUTF8TokenBuilder(),
        tq_backend=queue,
        rollout_config=RolloutConfig(group_size=2, min_group_size=minimum, baseline_probe_count=1),
        default_group_builder=DefaultEnvGroupBuilder(_SimpleMathEnv),
        include_non_trainable=True,
        converter=VerlTrajectoryConverter(use_torch=False),
    )
    await worker.generate_sequences([{"uid": "demo", "prompt": "hello"}])
    await worker.aclose()
    tags = queue.tags["train"]
    assert tags["demo"]["status"] == expected
    if expected == PROMPT_FAILURE:
        assert set(tags) == {"demo"} and not queue.fields
    else:
        assert sum(tag.get("is_session", False) for tag in tags.values()) == 2
