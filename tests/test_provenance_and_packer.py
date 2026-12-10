"""Pure-CPU contract tests for ``lego_rl.provenance`` and ``TrajectoryPacker``."""

from __future__ import annotations

import numpy as np
import pytest

from lego_rl.bridge import TrajectoryPacker
from lego_rl.provenance import (
    FieldSpec,
    MemoryProvenanceStore,
    PluginTensorRegistry,
    Trajectory,
    TrajectoryGroup,
    TrajectoryMeta,
    TrajectoryRole,
    TrajectoryStatus,
    TurnEvent,
    TurnSamplingRecord,
)


@pytest.mark.asyncio
async def test_provenance_records_schema_and_ttl_store() -> None:
    # BASELINE_PROBE defaults trainable=False
    probe_meta = TrajectoryMeta(
        episode_id="ep-p",
        group_id="g-1",
        task_id="t-1",
        role=TrajectoryRole.BASELINE_PROBE,
    )
    assert probe_meta.trainable is False

    # TurnSamplingRecord length alignment & boundary trimming
    with pytest.raises(ValueError):
        TurnSamplingRecord(
            sequence_id="s1",
            turn_index=0,
            prompt_token_ids=[1, 2],
            gen_token_ids=[3, 4],
            rollout_logprobs=[-0.1],
            policy_version=1,
        )

    rec = TurnSamplingRecord(
        sequence_id="s2",
        turn_index=0,
        prompt_token_ids=[10, 11],
        gen_token_ids=[20, 21, 22],
        rollout_logprobs=[-0.1, -0.2, -0.3],
        sampling_logprobs=[-0.1, -0.2, -0.3],
        policy_version=1,
        topk_ids=np.ones((3, 2), dtype=np.int32),
        topk_logprobs=np.full((3, 2), -0.5, dtype=np.float32),
        support_complete=np.array([True, True, False]),
    )
    trimmed = rec.trim_trailing_gen_tokens(1)
    assert trimmed.gen_token_ids == [20, 21]
    assert trimmed.rollout_logprobs == [-0.1, -0.2]
    assert trimmed.topk_ids is not None and trimmed.topk_ids.shape == (2, 2)

    # PluginTensorRegistry & MemoryProvenanceStore TTL + step GC
    reg = PluginTensorRegistry()
    reg.register(FieldSpec(name="entropy", dtype="float32", align="response", mask_zero_fill=0.0))
    assert "entropy" in [s.name for s in reg.response_aligned_specs()]

    clock = [500.0]
    store = MemoryProvenanceStore(default_ttl_s=10.0, clock=lambda: clock[0])
    ref1 = await store.put("seq-1", {"blob": [1, 2]}, schema_name="test_v1", policy_version=1)
    ref2 = await store.put("seq-2", {"blob": [3, 4]}, schema_name="test_v1", policy_version=5)
    assert (await store.get(ref1)) == {"blob": [1, 2]}

    assert await store.gc_older_than(3) == 1
    assert await store.get(ref1) is None
    assert await store.get(ref2) == {"blob": [3, 4]}

    clock[0] += 15.0
    assert await store.gc_expired() == 1
    assert store.size == 0


def test_trajectory_packer_tito_alignment_compaction_routed_experts_and_truncation() -> None:
    # 1. Multi-turn continuous prefix + routed_experts (`turn_prompt_len + n_gen - 1` engine shape)
    t0 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="t0",
            turn_index=0,
            prompt_token_ids=[1, 2],
            gen_token_ids=[3, 4],
            rollout_logprobs=[-0.3, -0.4],
            sampling_logprobs=[-0.3, -0.4],
            policy_version=10,
            # len = 2 + 2 - 1 = 3 rows
            routed_experts=np.array([[1], [2], [3]], dtype=np.int16),
        ),
        obs_token_ids=[5, 6],
        step_reward=0.25,
        done=False,
    )
    t1 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="t1",
            turn_index=1,
            prompt_token_ids=[1, 2, 3, 4, 5, 6],
            gen_token_ids=[7, 8],
            rollout_logprobs=[-0.7, -0.8],
            sampling_logprobs=[-0.7, -0.8],
            policy_version=11,
            # Re-prefill drift on pos 0..2 (99s) must NOT overwrite turn 0's recorded routes!
            routed_experts=np.array([[99], [99], [99], [4], [5], [6], [7]], dtype=np.int16),
        ),
        obs_token_ids=[],
        step_reward=0.0,
        done=True,
    )
    traj = Trajectory(
        meta=TrajectoryMeta(episode_id="ep-1", group_id="g-1", task_id="task-1"),
        turns=[t0, t1],
        reward=1.0,
    )
    packer = TrajectoryPacker()
    subs = packer.pack_trajectory(traj)
    assert len(subs) == 1
    sub = subs[0]
    assert sub.prompt_ids.tolist() == [1, 2]
    assert sub.response_ids.tolist() == [3, 4, 5, 6, 7, 8]
    assert sub.response_mask.tolist() == [1, 1, 0, 0, 1, 1]
    assert sub.rollout_logprobs is not None
    assert np.all(sub.rollout_logprobs[sub.response_mask == 0] == 0.0)
    assert sub.routed_experts is not None
    assert sub.routed_experts[:3, 0].tolist() == [1, 2, 3]
    assert sub.min_policy_version == 10 and sub.max_policy_version == 11

    # Per-call max_response_tokens override slices all aligned tensors atomically
    sliced = packer.pack_trajectory(traj, max_response_tokens=5)[0]
    assert len(sliced.response_ids) == 5
    assert len(sliced.response_mask) == 5
    assert sliced.rollout_logprobs is not None and len(sliced.rollout_logprobs) == 5
    assert sliced.routed_experts is not None and sliced.routed_experts.shape[0] == 2 + 5

    # 2. Context compaction (prefix discontinuity) splits into 2 SubTrajectories
    c1 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="c1",
            turn_index=1,
            prompt_token_ids=[90, 91],  # compacted summary prompt
            gen_token_ids=[92, 93],
            rollout_logprobs=[-0.1, -0.2],
            policy_version=11,
        ),
        done=True,
    )
    compacted_traj = Trajectory(
        meta=TrajectoryMeta(episode_id="ep-c", group_id="g-1", task_id="task-1"),
        turns=[t0, c1],
        reward=1.0,
    )
    c_subs = packer.pack_trajectory(compacted_traj)
    assert len(c_subs) == 2
    assert c_subs[0].is_final_sub_trajectory is False
    assert c_subs[1].is_final_sub_trajectory is True

    # 3. INFRA_ERROR trajectories are strictly rejected
    infra_traj = Trajectory(
        meta=TrajectoryMeta(
            episode_id="ep-err",
            group_id="g-1",
            task_id="task-1",
            status=TrajectoryStatus.INFRA_ERROR,
        ),
        turns=[t0],
    )
    with pytest.raises(ValueError, match="INFRA_ERROR"):
        packer.pack_trajectory(infra_traj)
    group = TrajectoryGroup(group_id="g-1", task_id="task-1", trajectories=[traj, infra_traj])
    assert len(packer.pack_group(group)) == 1
