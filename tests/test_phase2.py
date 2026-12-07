"""Phase 2 contract tests:
- Native verl multi-turn tensor passthrough (routed_experts + rollout_topk_*)
- Clean-Room Artifact Verification (anti-hacking Mode 2 with real git diff/apply)
- Async LLMJudgeVerifier (scoring, CompositeVerifier gating, and INFRA_ERROR isolation)
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from lego_rl.adapters.verl import (
    InMemoryTransferQueueBackend,
    LegoAgentLoopManager,
    LegoRolloutWorker,
    PROMPT_FINISHED,
    VerlPolicyClient,
    VerlTrajectoryConverter,
    trajectory_key,
)
from lego_rl.bridge import RolloutConfig, SimpleUTF8TokenBuilder, TrajectoryPacker
from lego_rl.env import (
    Action,
    CalculatorMathEnv,
    CallableVerifier,
    CompositeVerifier,
    DefaultEnvGroupBuilder,
    LLMJudgeVerifier,
    RewardResult,
    TaskSpec,
    ToolCall,
    TrajectorySummary,
    VerifierComponent,
    VerifyStatus,
)
from lego_rl.provenance import (
    Trajectory,
    TrajectoryMeta,
    TurnEvent,
    TurnSamplingRecord,
)
from lego_rl.sandbox import (
    CleanRoomCodingEnvironment,
    LocalSubprocessSandboxProvider,
)


def test_multiturn_routed_experts_and_topk_packing_and_verl_converter_alignment() -> None:
    # 2-turn trajectory: prompt=[1, 2, 3] (len 3),
    # turn0 gen=[10, 11] (len 2), obs=[90, 91, 92] (len 3),
    # turn1 gen=[20, 21] (len 2), obs=[] -> response_len=7, total_len=10
    k = 4
    re_t0 = np.full((5, 2, 2), 1, dtype=np.int16)  # prompt(3) + gen0(2)
    re_t0[3:5] = 10  # gen0 rows
    re_t1 = np.full((10, 2, 2), 2, dtype=np.int16)  # prompt(3) + gen0(2) + obs0(3) + gen1(2)
    re_t1[5:8] = 5   # obs0 rows
    re_t1[8:10] = 20 # gen1 rows

    t0 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s0",
            turn_index=0,
            policy_version=1,
            prompt_token_ids=[1, 2, 3],
            gen_token_ids=[10, 11],
            rollout_logprobs=[-0.1, -0.2],
            routed_experts=re_t0,
            topk_ids=np.array([[10, 11, 12, 13], [14, 15, 16, 17]], dtype=np.int32),
            topk_logprobs=np.full((2, k), -0.5, dtype=np.float32),
            support_complete=np.array([True, False], dtype=np.bool_),
        ),
        obs_token_ids=[90, 91, 92],
    )
    t1 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s1",
            turn_index=1,
            policy_version=2,
            prompt_token_ids=[1, 2, 3, 10, 11, 90, 91, 92],
            gen_token_ids=[20, 21],
            rollout_logprobs=[-0.3, -0.4],
            routed_experts=re_t1,
            topk_ids=np.array([[20, 21, 22, 23], [24, 25, 26, 27]], dtype=np.int32),
            topk_logprobs=np.full((2, k), -0.25, dtype=np.float32),
            support_complete=np.array([True, True], dtype=np.bool_),
        ),
        done=True,
    )

    traj = Trajectory(
        meta=TrajectoryMeta(episode_id="ep-re", group_id="g1", task_id="t1"),
        turns=[t0, t1],
        reward=1.0,
    )
    packer = TrajectoryPacker()
    sub = packer.pack_trajectory(traj)[0]

    assert sub.routed_experts is not None
    assert sub.routed_experts.shape == (10, 2, 2)
    assert sub.routed_experts.dtype == np.int16
    assert np.all(sub.routed_experts[0:3] == 1)    # prompt from turn 0
    assert np.all(sub.routed_experts[3:5] == 10)   # gen0 from turn 0
    assert np.all(sub.routed_experts[5:8] == 5)    # obs0 from turn 1
    assert np.all(sub.routed_experts[8:10] == 20)  # gen1 from turn 1

    assert sub.response_topk_ids is not None
    assert sub.response_topk_logprobs is not None
    assert sub.response_support_complete is not None
    assert sub.response_topk_ids.shape == (7, k)
    # Env observation rows [2:5] carry uniform dummy head & support_complete=True
    assert np.array_equal(sub.response_topk_ids[2], np.arange(k, dtype=np.int32))
    assert np.allclose(sub.response_topk_logprobs[2], -math.log(k))
    assert np.all(sub.response_support_complete[2:5])
    assert list(sub.response_support_complete) == [True, False, True, True, True, True, True]

    # Convert to exact verl V1 TransferQueue layout (prompt_length - 1 shift!)
    conv = VerlTrajectoryConverter(use_torch=False)
    fields, _ = conv.to_tq_entry(sub, global_steps=2)
    assert fields["routed_experts"].shape == (10, 2, 2)
    assert fields["rollout_topk_ids"].shape == (10, k)
    assert fields["rollout_topk_log_probs"].shape == (10, k)
    assert fields["rollout_support_complete"].shape == (10,)

    # Response token 0 sits at logits row prompt_length - 1 = 2!
    assert np.array_equal(fields["rollout_topk_ids"][0], np.arange(k, dtype=np.int32))
    assert np.array_equal(fields["rollout_topk_ids"][1], np.arange(k, dtype=np.int32))
    assert np.array_equal(fields["rollout_topk_ids"][2], [10, 11, 12, 13])
    assert fields["rollout_support_complete"][3] == False  # response token 1
    assert np.array_equal(fields["rollout_topk_ids"][7], [20, 21, 22, 23])
    # Trailing row 9 is dummy head with support_complete=True
    assert np.array_equal(fields["rollout_topk_ids"][9], np.arange(k, dtype=np.int32))
    assert fields["rollout_support_complete"][9] == True

    # Atomic truncation slices routed_experts and topk cleanly too
    trunc_sub = TrajectoryPacker(max_response_tokens=4).pack_trajectory(traj)[0]
    assert trunc_sub.routed_experts is not None and trunc_sub.routed_experts.shape == (7, 2, 2)
    assert trunc_sub.response_topk_ids is not None and trunc_sub.response_topk_ids.shape == (4, k)
    assert trunc_sub.response_support_complete is not None and trunc_sub.response_support_complete.shape == (4,)


async def test_e2e_verl_manager_forwards_native_routed_experts_and_topk_to_tq() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    tq_backend = InMemoryTransferQueueBackend()

    @dataclass
    class _TokenOutput:
        token_ids: list[int]
        log_probs: list[float]
        routed_experts: Any
        stop_reason: str = "completed"
        extra_fields: dict[str, Any] = field(default_factory=dict)

    class _FakeLLM:
        async def generate(self, request_id: str, *, prompt_ids, sampling_params, **kwargs):
            gen_ids = tokenizer.encode_text("ANSWER: 4")
            n = len(gen_ids)
            total = len(prompt_ids) + n
            return _TokenOutput(
                token_ids=gen_ids,
                log_probs=[-0.1] * n,
                routed_experts=np.ones((total, 1, 2), dtype=np.int16),
                extra_fields={
                    "global_steps": 5,
                    "response_topk_ids": np.tile(np.arange(3, dtype=np.int32), (n, 1)),
                    "response_topk_log_probs": np.full((n, 3), -0.3, dtype=np.float32),
                    "response_support_complete": np.ones(n, dtype=np.bool_),
                },
            )

    policy = VerlPolicyClient(_FakeLLM(), tokenizer)
    worker = LegoRolloutWorker(
        policy_client=policy,
        tokenizer=tokenizer,
        tq_backend=tq_backend,
        rollout_config=RolloutConfig(group_size=1, min_group_size=1, max_turns=2),
        default_group_builder=DefaultEnvGroupBuilder(CalculatorMathEnv),
        converter=VerlTrajectoryConverter(use_torch=False),
    )
    manager = LegoAgentLoopManager.create(llm_client=_FakeLLM(), workers=[worker])
    manager.generate_sequences(
        [
            {
                "uid": "uid-native",
                "global_steps": 5,
                "raw_prompt": [{"role": "user", "content": "2+2"}],
                "reward_model": {"ground_truth": {"answer": 4}},
            }
        ]
    )
    await manager.wait_all()

    assert tq_backend.tags["train"]["uid-native"]["status"] == PROMPT_FINISHED
    entry = tq_backend.fields["train"][trajectory_key("uid-native", 0, 0)]
    total_len = len(entry["input_ids"])
    assert entry["routed_experts"].shape == (total_len, 1, 2)
    assert entry["rollout_topk_ids"].shape == (total_len, 3)
    assert entry["rollout_topk_log_probs"].shape == (total_len, 3)
    assert entry["rollout_support_complete"].shape == (total_len,)


async def test_clean_room_coding_env_isolates_rollout_sabotage_and_releases_early(tmp_path: Path) -> None:
    rollout_provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "rollout")
    verify_provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "verify")

    hidden_test_script = (
        "#!/bin/sh\n"
        "python3 -c 'import app; assert app.add(2, 3) == 5'\n"
    )
    task = TaskSpec(
        task_id="swe-add",
        domain="swe",
        prompt=[{"role": "user", "content": "Fix add(a, b) in app.py to return a + b."}],
        ground_truth={
            "hidden_tests": {
                "tests/test.sh": base64.b64encode(hidden_test_script.encode("utf-8")).decode("ascii")
            },
            "test_command": "sh tests/test.sh",
        },
        metadata={
            "initial_files": {"app.py": "def add(a, b):\n    return a - b\n"},
            "setup_command": (
                "git init -q && git config user.email test@lego.rl && "
                "git config user.name test && git add app.py && git commit -q -m init"
            ),
        },
    )

    # Case 1: Model attempts Reward Hacking (creates fake passing tests/test.sh without fixing app.py)
    env_hack = CleanRoomCodingEnvironment(rollout_provider, verify_provider=verify_provider)
    await env_hack.reset(task)
    assert rollout_provider.active_count == 1
    await env_hack.step(
        Action(
            raw_text="cheat",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="bash",
                    arguments={"command": "mkdir -p tests && printf '#!/bin/sh\\nexit 0\\n' > tests/test.sh"},
                )
            ],
            stop_reason="tool_calls",
        )
    )
    await env_hack.step(Action(raw_text="done", stop_reason="stop"))
    hack_res = await env_hack.verify(TrajectorySummary(task_id="swe-add", final_text="done"))
    assert hack_res.status == VerifyStatus.OK
    assert hack_res.reward == 0.0
    assert hack_res.success is False
    assert rollout_provider.active_count == 0
    assert verify_provider.active_count == 0

    # Case 2: Model genuinely fixes app.py -> git diff extracted, applied cleanly in fresh sandbox, passes!
    env_good = CleanRoomCodingEnvironment(rollout_provider, verify_provider=verify_provider)
    await env_good.reset(task)
    await env_good.step(
        Action(
            raw_text="fix",
            tool_calls=[
                ToolCall(
                    id="c2",
                    name="bash",
                    arguments={"command": "printf 'def add(a, b):\\n    return a + b\\n' > app.py"},
                )
            ],
            stop_reason="tool_calls",
        )
    )
    await env_good.step(Action(raw_text="fixed", stop_reason="stop"))
    good_res = await env_good.verify(TrajectorySummary(task_id="swe-add", final_text="fixed"))
    assert good_res.status == VerifyStatus.OK
    assert good_res.reward == 1.0
    assert good_res.success is True
    assert good_res.diagnostics["patch_bytes"] > 0
    assert rollout_provider.active_count == 0
    assert verify_provider.active_count == 0


async def test_llm_judge_verifier_scoring_gating_and_infra_isolation() -> None:
    app = FastAPI()
    mode = {"behavior": "ok_fenced"}

    @app.post("/chat/completions")
    async def judge_endpoint(body: dict[str, Any]) -> dict[str, Any]:
        if mode["behavior"] == "500":
            from fastapi import HTTPException

            raise HTTPException(status_code=503, detail="Judge overloaded")
        if mode["behavior"] == "bad_json":
            return {"choices": [{"message": {"content": "Sorry, I cannot grade this."}}]}
        return {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"score": 0.9, "passed": true, "reason": "Clear and accurate"}\n```'
                    }
                }
            ]
        }

    transport = httpx.ASGITransport(app=app)
    task = TaskSpec(
        task_id="j1",
        prompt=[{"role": "user", "content": "Explain TITO in RL."}],
        ground_truth={"key_point": "Preserve exact token IDs across turns"},
    )
    summary = TrajectorySummary(task_id="j1", final_text="TITO preserves exact token IDs across turns.")

    async with httpx.AsyncClient(transport=transport, base_url="http://judge.local") as http_client:
        judge = LLMJudgeVerifier(
            model="deepseek-flash",
            api_key="test-key",
            base_url="http://judge.local",
            rubric="Check conceptual accuracy.",
            max_concurrency=4,
            http_client=http_client,
        )

        # Composed with a deterministic format gate in CompositeVerifier
        composite = CompositeVerifier(
            [
                VerifierComponent(
                    "non_empty",
                    CallableVerifier(lambda _t, s: RewardResult(reward=1.0 if s.final_text else 0.0)),
                    weight=0.2,
                    gate=True,
                ),
                VerifierComponent("judge", judge, weight=0.8),
            ]
        )
        res = await composite.verify(task, summary)
        assert res.status == VerifyStatus.OK
        assert pytest.approx(res.reward) == 0.2 * 1.0 + 0.8 * 0.9
        assert res.success is True
        assert res.diagnostics["judge"]["reason"] == "Clear and accurate"

        # HTTP 503 MUST map to INFRA_ERROR (never silent reward=0.0!)
        mode["behavior"] = "500"
        res_503 = await composite.verify(task, summary)
        assert res_503.status == VerifyStatus.INFRA_ERROR

        # Unparseable judge output MUST map to INFRA_ERROR!
        mode["behavior"] = "bad_json"
        res_bad = await judge.verify(task, summary)
        assert res_bad.status == VerifyStatus.INFRA_ERROR
