"""Pure-CPU contract tests for the thin verl V1 adapter layer.

Verifies exact ``verl 0.11.0.dev`` integration contracts without requiring
``verl``, ``torch``, ``ray``, or GPUs installed:
- ``VerlPolicyClient`` (``LLMServerClient.generate`` -> ``TokenOutput`` + ``global_steps``)
- ``VerlContinuousTokenBuilder`` (wrapping ``ContinuousTokenBuilder``)
- ``VerlTrajectoryConverter`` (``tq_schema`` fields, ``loss_mask``, ``rm_scores``, staleness tags)
- ``LegoAgentLoopManager`` & ``LegoRolloutWorker`` (Partial-Group Fallback, ``INFRA_ERROR``
  exclusion, multi-domain routing, and ``PROMPT_FINISHED`` / ``PROMPT_FAILURE`` lifecycle)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from lego_rl.adapters.verl import (
    InMemoryTransferQueueBackend,
    LegoAgentLoopManager,
    LegoRolloutWorker,
    PROMPT_FAILURE,
    PROMPT_FINISHED,
    SESSION_FINISHED,
    VerlContinuousTokenBuilder,
    VerlPolicyClient,
    VerlTrajectoryConverter,
    session_key,
    trajectory_key,
)
from lego_rl.bridge import RolloutConfig, SamplingRequest, SimpleUTF8TokenBuilder
from lego_rl.env import (
    Action,
    CalculatorMathEnv,
    DefaultEnvGroupBuilder,
    EnvRegistry,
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
from lego_rl.provenance import MemoryProvenanceStore


@dataclass
class _FakeTokenOutput:
    token_ids: list[int]
    log_probs: list[float] | None = None
    routed_experts: Any = None
    stop_reason: str | None = "completed"
    extra_fields: dict[str, Any] = field(default_factory=dict)


class _FakeLLMServerClient:
    def __init__(self, tokenizer: SimpleUTF8TokenBuilder, *, global_steps: int = 42) -> None:
        self._tokenizer = tokenizer
        self._global_steps = global_steps
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        **kwargs: Any,
    ) -> _FakeTokenOutput:
        self.calls.append(
            {"request_id": request_id, "prompt_ids": list(prompt_ids), "sampling_params": dict(sampling_params)}
        )
        token_ids = self._tokenizer.encode_text("ANSWER: 12")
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
            },
        )


async def test_verl_policy_client_extracts_global_steps_and_stores_heavy_provenance() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=42)
    client = VerlPolicyClient(fake_llm, tokenizer, provenance_store=store)

    # Untruncated sampling (top_p=1.0, top_k=-1) -> sampling_logprobs == rollout_logprobs
    out1 = await client.sample_turn(
        SamplingRequest(
            request_id="req-1",
            prompt_token_ids=[1, 2, 3],
            sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
            record_rollout_logprobs=True,
            record_sampling_logprobs=True,
            record_stability_info=True,
        ),
        turn_index=0,
    )
    assert out1.text == "ANSWER: 12"
    assert out1.stop_reason == "stop"
    assert out1.record.policy_version == 42
    assert out1.record.rollout_logprobs is not None
    assert out1.record.sampling_logprobs == out1.record.rollout_logprobs
    assert out1.record.provenance_ref is not None
    hydrated = await store.get(out1.record.provenance_ref)
    assert hydrated is not None
    assert "routed_experts" in hydrated
    assert "response_topk_log_probs" in hydrated

    # Truncated sampling (top_p=0.9) without engine sampling_log_probs -> honestly None
    out2 = await client.sample_turn(
        SamplingRequest(
            request_id="req-2",
            prompt_token_ids=[1, 2, 3],
            sampling_params={"temperature": 1.0, "top_p": 0.9, "top_k": 50},
            record_rollout_logprobs=True,
            record_sampling_logprobs=True,
        ),
        turn_index=0,
    )
    assert out2.record.sampling_logprobs is None


def test_verl_continuous_token_builder_adapter() -> None:
    @dataclass(frozen=True)
    class _MergeRes:
        token_ids: list[int]

    class _FakeVerlCTBuilder:
        def __init__(self) -> None:
            self.tokenizer = SimpleUTF8TokenBuilder()

        def build_initial_tokens(self, messages, *, tools=None):
            return [1, 2, 3]

        def merge_assistant_tokens(self, runtime_token_ids, assistant_token_ids):
            return _MergeRes(token_ids=list(runtime_token_ids) + list(assistant_token_ids))

        def merge_context_tokens(self, previous_messages, updated_messages, runtime_token_ids, *, tools=None):
            return _MergeRes(token_ids=list(runtime_token_ids) + [90, 91])

    ct = VerlContinuousTokenBuilder(_FakeVerlCTBuilder())
    init_ids = ct.encode_messages([{"role": "user", "content": "hi"}])
    assert init_ids == [1, 2, 3]

    upd = ct.append_turn(
        [1, 2, 3],
        [10, 11],
        [{"role": "tool", "content": "ok"}],
        history_messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "call"},
            {"role": "tool", "content": "ok"},
        ],
    )
    assert upd.obs_token_ids == [90, 91]
    assert upd.next_prompt_ids == [1, 2, 3, 10, 11, 90, 91]
    assert upd.is_prefix_continuous([1, 2, 3], [10, 11]) is True


async def test_lego_agent_loop_manager_e2e_tq_schema_and_partial_group_fallback() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    tq_backend = InMemoryTransferQueueBackend()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=15)
    policy = VerlPolicyClient(fake_llm, tokenizer, provenance_store=store)

    # Flaky env where 1 out of 3 rollouts suffers persistent INFRA_ERROR -> Partial-Group Fallback keeps 2!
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

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True, components={"acc": 1.0})

        async def close(self) -> None:
            pass

    def make_flaky() -> Environment:
        i = created["n"]
        created["n"] += 1
        return _PartiallyFlakyEnv(i)

    registry = EnvRegistry()
    registry.register_env("math", CalculatorMathEnv)
    registry.register_env("flaky", make_flaky)

    worker = LegoRolloutWorker(
        policy_client=policy,
        tokenizer=tokenizer,
        tq_backend=tq_backend,
        rollout_config=RolloutConfig(
            group_size=3,
            min_group_size=2,
            baseline_probe_count=1,
            infra_error_retries=0,
            record_rollout_logprobs=True,
            record_sampling_logprobs=True,
            record_stability_info=True,
            sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
        ),
        env_registry=registry,
        provenance_store=store,
        converter=VerlTrajectoryConverter(use_torch=False),
        include_non_trainable=True,
    )
    manager = LegoAgentLoopManager.create(llm_client=fake_llm, workers=[worker])

    # Synchronous non-blocking dispatch matching verl V1 StreamingDataloader!
    prompts = [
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
    ]
    manager.generate_sequences(prompts)
    await manager.wait_all()

    train_tags = tq_backend.tags["train"]
    train_fields = tq_backend.fields["train"]

    # Both groups succeed (flaky group via Partial-Group Fallback: 2 valid primaries + 1 probe)
    assert train_tags["uid-math"]["status"] == PROMPT_FINISHED
    assert train_tags["uid-flaky"]["status"] == PROMPT_FINISHED

    # Math group: 3 trainable primaries + 1 non-trainable probe -> 4 sessions
    for s in range(4):
        assert train_tags[session_key("uid-math", s)]["status"] == SESSION_FINISHED
        tkey = trajectory_key("uid-math", s, 0)
        assert train_tags[tkey]["min_global_steps"] == 15
        assert train_tags[tkey]["max_global_steps"] == 15
        f = train_fields[tkey]
        assert len(f["input_ids"]) == len(f["prompts"]) + len(f["responses"])
        assert len(f["rollout_log_probs"]) == len(f["responses"])
        assert len(f["sampling_logprobs"]) == len(f["responses"])
        assert f["extra_fields"]["sub_trajectory_index"] == 0
        assert pytest.approx(float(f["rm_scores"][-1])) == 1.0

    # Verify probe trajectory carries loss_mask == 0 while primary carries loss_mask == response_mask!
    probe_entry = train_fields[trajectory_key("uid-math", 3, 0)]
    assert probe_entry["extra_fields"]["role"] == "baseline_probe"
    assert np.all(probe_entry["loss_mask"] == 0)

    # Flaky group: slot 0 INFRA_ERROR was excluded (only 2 primaries + 1 probe = 3 sessions written)
    assert session_key("uid-flaky", 2) in train_tags
    assert session_key("uid-flaky", 3) not in train_tags


async def test_lego_agent_loop_manager_publishes_prompt_failure_below_min_group_size() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    tq_backend = InMemoryTransferQueueBackend()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=5)
    policy = VerlPolicyClient(fake_llm, tokenizer)

    class _AlwaysInfraErrorEnv(Environment):
        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            raise RuntimeError("cluster unavailable")

        async def step(self, action: Action) -> StepResult:
            return StepResult(status=StepStatus.INFRA_ERROR, done=True)

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=0.0)

        async def close(self) -> None:
            pass

    worker = LegoRolloutWorker(
        policy_client=policy,
        tokenizer=tokenizer,
        tq_backend=tq_backend,
        rollout_config=RolloutConfig(group_size=2, min_group_size=2, infra_error_retries=0),
        default_group_builder=DefaultEnvGroupBuilder(_AlwaysInfraErrorEnv),
        converter=VerlTrajectoryConverter(use_torch=False),
    )
    manager = LegoAgentLoopManager.create(llm_client=fake_llm, workers=[worker])
    manager.generate_sequences(
        [{"uid": "uid-dead", "global_steps": 5, "raw_prompt": [{"role": "user", "content": "hi"}]}]
    )
    await manager.wait_all()

    assert tq_backend.tags["train"]["uid-dead"]["status"] == PROMPT_FAILURE
    assert trajectory_key("uid-dead", 0, 0) not in tq_backend.fields.get("train", {})


async def test_verl_adapter_nontensor_unwrap_val_override_uid_guard_and_factory() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    tq_backend = InMemoryTransferQueueBackend()
    fake_llm = _FakeLLMServerClient(tokenizer, global_steps=9)
    policy = VerlPolicyClient(fake_llm, tokenizer)

    class NonTensorData:
        """Mimics tensordict.NonTensorData (which has both .data AND .shape!)."""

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
            return 1

        def chunk(self, n: int) -> list[_FakeTensorDict]:
            return [self]

    def build_workers(_cfg: Any, _llm: Any) -> list[LegoRolloutWorker]:
        return [
            LegoRolloutWorker(
                policy_client=policy,
                tokenizer=tokenizer,
                tq_backend=tq_backend,
                rollout_config=RolloutConfig(group_size=4, min_group_size=4),
                val_rollout_config=RolloutConfig(group_size=1, min_group_size=1),
                default_group_builder=DefaultEnvGroupBuilder(CalculatorMathEnv),
                converter=VerlTrajectoryConverter(use_torch=False),
            )
        ]

    # Manager created with worker_factory (mirrors StreamingDataloader.init_agent_loop_manager)
    manager = LegoAgentLoopManager.create(
        config={"lego_rl": {}},
        llm_client=fake_llm,
        worker_factory=build_workers,
    )

    val_batch = _FakeTensorDict(
        {
            "validate": NonTensorData(True),
            "uid": NonTensorStack(["val-uid-1"]),
            "global_steps": NonTensorStack([9]),
            "raw_prompt": NonTensorStack([[{"role": "user", "content": "6+6"}]]),
            "reward_model": NonTensorStack([{"ground_truth": {"answer": 12}}]),
        }
    )
    manager.generate_sequences(val_batch)
    await manager.wait_all()

    # Validation batch wrote to 'val' partition with val_rollout_config group_size=1!
    assert tq_backend.tags["val"]["val-uid-1"]["status"] == PROMPT_FINISHED
    assert session_key("val-uid-1", 0) in tq_backend.tags["val"]
    assert session_key("val-uid-1", 1) not in tq_backend.tags["val"]

    # Underscore in uid violates verl tq_schema.uid_of() and MUST be rejected cleanly.
    with pytest.raises(ValueError, match="forbids '_'"):
        await manager.workers[0]._run_prompt_group(
            {"uid": "bad_uid", "raw_prompt": [{"role": "user", "content": "x"}]},
            partition_id="train",
        )
