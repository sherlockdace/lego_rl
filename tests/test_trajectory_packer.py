"""Contract tests for TITO TrajectoryPacker alignment, compaction split, and truncation."""

from __future__ import annotations

import numpy as np
import pytest

from lego_rl.bridge import TrajectoryPacker
from lego_rl.provenance import (
    FieldSpec,
    ProvenanceRef,
    Trajectory,
    TrajectoryGroup,
    TrajectoryMeta,
    TrajectoryStatus,
    TurnEvent,
    TurnSamplingRecord,
    create_default_registry,
)


def _make_ref(seq_id: str, version: int) -> ProvenanceRef:
    return ProvenanceRef(
        sequence_id=seq_id,
        backend="memory",
        object_key=seq_id,
        schema_name="rollout_provenance_v1",
        policy_version=version,
        expires_at_ts=999999.0,
    )


def test_multiturn_tito_alignment_and_extra_tensors() -> None:
    registry = create_default_registry()
    registry.register(FieldSpec(name="token_entropy", align="response", dtype="float32", mask_zero_fill=0.0))
    packer = TrajectoryPacker(registry=registry)

    t0 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s0",
            turn_index=0,
            policy_version=3,
            prompt_token_ids=[1, 2],
            gen_token_ids=[10, 11],
            rollout_logprobs=[-0.5, -0.4],
            sampling_logprobs=[-0.3, -0.2],
            scalar_extras={"token_entropy": [0.9, 0.8]},
            provenance_ref=_make_ref("s0", version=3),
        ),
        obs_token_ids=[90, 91, 92],
    )
    # Contiguous prefix: [1, 2] + [10, 11] + [90, 91, 92]
    t1 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s1",
            turn_index=1,
            policy_version=4,
            prompt_token_ids=[1, 2, 10, 11, 90, 91, 92],
            gen_token_ids=[20, 21, 22],
            rollout_logprobs=[-0.1, -0.2, -0.3],
            sampling_logprobs=[-0.05, -0.15, -0.25],
            scalar_extras={"token_entropy": [0.4, 0.3, 0.2]},
            provenance_ref=_make_ref("s1", version=4),
        ),
        obs_token_ids=[],
        done=True,
    )

    traj = Trajectory(
        meta=TrajectoryMeta(episode_id="ep1", group_id="g1", task_id="task1"),
        turns=[t0, t1],
        reward=1.0,
    )
    packed = packer.pack_trajectory(traj)
    assert len(packed) == 1
    sub = packed[0]

    assert np.array_equal(sub.prompt_ids, np.array([1, 2], dtype=np.int64))
    assert np.array_equal(sub.response_ids, np.array([10, 11, 90, 91, 92, 20, 21, 22], dtype=np.int64))
    assert np.array_equal(sub.response_mask, np.array([1, 1, 0, 0, 0, 1, 1, 1], dtype=np.int64))
    assert np.allclose(sub.rollout_logprobs, [-0.5, -0.4, 0.0, 0.0, 0.0, -0.1, -0.2, -0.3])
    assert np.allclose(
        sub.extra_tensors["sampling_logprobs"],
        [-0.3, -0.2, 0.0, 0.0, 0.0, -0.05, -0.15, -0.25],
    )
    assert np.array_equal(
        sub.extra_tensors["token_policy_versions"],
        np.array([3, 3, -1, -1, -1, 4, 4, 4], dtype=np.int32),
    )
    assert np.allclose(sub.extra_tensors["token_entropy"], [0.9, 0.8, 0.0, 0.0, 0.0, 0.4, 0.3, 0.2])
    assert [(sp.ref.sequence_id, sp.start_idx, sp.end_idx) for sp in sub.provenance_spans] == [
        ("s0", 0, 2),
        ("s1", 5, 8),
    ]
    assert sub.min_policy_version == 3
    assert sub.max_policy_version == 4


def test_context_compaction_splits_into_multiple_sub_trajectories() -> None:
    packer = TrajectoryPacker()

    t0 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s0",
            turn_index=0,
            policy_version=1,
            prompt_token_ids=[1, 2, 3],
            gen_token_ids=[10, 11],
            rollout_logprobs=[-0.2, -0.3],
            sampling_logprobs=[-0.1, -0.2],
        ),
        obs_token_ids=[99, 98],
    )
    # Prefix discontinuity simulates Context Compaction (summarized prompt [7, 8])!
    t1 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s1",
            turn_index=1,
            policy_version=2,
            prompt_token_ids=[7, 8],
            gen_token_ids=[20, 21],
            rollout_logprobs=[-0.4, -0.5],
            sampling_logprobs=[-0.3, -0.4],
        ),
        obs_token_ids=[],
        done=True,
    )

    traj = Trajectory(
        meta=TrajectoryMeta(episode_id="ep-compact", group_id="g1", task_id="task1"),
        turns=[t0, t1],
        reward=1.0,
    )
    subs = packer.pack_trajectory(traj)
    assert len(subs) == 2

    assert subs[0].sub_trajectory_index == 0
    assert np.array_equal(subs[0].prompt_ids, np.array([1, 2, 3]))
    assert np.array_equal(subs[0].response_ids, np.array([10, 11, 99, 98]))
    assert np.array_equal(subs[0].response_mask, np.array([1, 1, 0, 0]))
    assert subs[0].reward == 1.0

    assert subs[1].sub_trajectory_index == 1
    assert np.array_equal(subs[1].prompt_ids, np.array([7, 8]))
    assert np.array_equal(subs[1].response_ids, np.array([20, 21]))
    assert np.array_equal(subs[1].response_mask, np.array([1, 1]))
    assert subs[1].reward == 1.0


def test_atomic_truncation_slices_all_tensors_and_clips_provenance_spans() -> None:
    packer = TrajectoryPacker(max_response_tokens=6)

    t0 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s0",
            turn_index=0,
            policy_version=1,
            prompt_token_ids=[1],
            gen_token_ids=[10, 11],
            rollout_logprobs=[-0.1, -0.2],
            sampling_logprobs=[-0.1, -0.2],
            provenance_ref=_make_ref("s0", 1),
        ),
        obs_token_ids=[90, 91],
    )
    t1 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="s1",
            turn_index=1,
            policy_version=1,
            prompt_token_ids=[1, 10, 11, 90, 91],
            gen_token_ids=[20, 21, 22, 23],
            rollout_logprobs=[-0.3, -0.4, -0.5, -0.6],
            sampling_logprobs=[-0.3, -0.4, -0.5, -0.6],
            provenance_ref=_make_ref("s1", 1),
        ),
        obs_token_ids=[],
        done=True,
    )

    traj = Trajectory(
        meta=TrajectoryMeta(episode_id="ep-trunc", group_id="g1", task_id="task1"),
        turns=[t0, t1],
        reward=0.5,
    )
    sub = packer.pack_trajectory(traj)[0]

    assert len(sub.response_ids) == 6
    assert len(sub.response_mask) == 6
    assert sub.rollout_logprobs is not None and len(sub.rollout_logprobs) == 6
    assert len(sub.extra_tensors["sampling_logprobs"]) == 6
    assert len(sub.extra_tensors["token_policy_versions"]) == 6
    assert sub.status == TrajectoryStatus.TRUNCATED_LENGTH
    assert [(sp.ref.sequence_id, sp.start_idx, sp.end_idx) for sp in sub.provenance_spans] == [
        ("s0", 0, 2),
        ("s1", 4, 6),  # clipped from 8 -> 6!
    ]
    assert [(ts.turn_index, ts.start_idx, ts.end_idx) for ts in sub.turn_spans] == [
        (0, 0, 2),
        (1, 4, 6),
    ]


def test_packer_preserves_tree_branch_lineage_and_turn_rewards() -> None:
    packer = TrajectoryPacker()
    t0 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="sb0",
            turn_index=0,
            policy_version=2,
            prompt_token_ids=[1, 2],
            gen_token_ids=[10, 11],
            rollout_logprobs=[-0.1, -0.2],
            sampling_logprobs=[-0.1, -0.2],
        ),
        obs_token_ids=[99],
        step_reward=0.4,
    )
    t1 = TurnEvent(
        sampling=TurnSamplingRecord(
            sequence_id="sb1",
            turn_index=1,
            policy_version=2,
            prompt_token_ids=[1, 2, 10, 11, 99],
            gen_token_ids=[20],
            rollout_logprobs=[-0.3],
            sampling_logprobs=[-0.3],
        ),
        step_reward=0.6,
        done=True,
    )
    traj = Trajectory(
        meta=TrajectoryMeta(
            episode_id="child-1",
            group_id="g1",
            task_id="tree-task",
            parent_episode_id="parent-0",
            branch_turn_index=1,
        ),
        turns=[t0, t1],
        reward=1.0,
    )
    sub = packer.pack_trajectory(traj)[0]
    assert sub.parent_episode_id == "parent-0"
    assert sub.branch_turn_index == 1
    assert [(ts.turn_index, ts.start_idx, ts.end_idx, ts.step_reward) for ts in sub.turn_spans] == [
        (0, 0, 2, 0.4),
        (1, 3, 4, 0.6),
    ]


def test_packer_rejects_and_excludes_infra_error_trajectories() -> None:
    packer = TrajectoryPacker()
    bad = Trajectory(
        meta=TrajectoryMeta(
            episode_id="ep-bad",
            group_id="g1",
            task_id="t1",
            status=TrajectoryStatus.INFRA_ERROR,
        ),
        reward=None,
    )
    with pytest.raises(ValueError, match="INFRA_ERROR"):
        packer.pack_trajectory(bad)

    good = Trajectory(
        meta=TrajectoryMeta(episode_id="ep-good", group_id="g1", task_id="t1"),
        turns=[
            TurnEvent(
                sampling=TurnSamplingRecord(
                    sequence_id="s-ok",
                    turn_index=0,
                    policy_version=1,
                    prompt_token_ids=[1],
                    gen_token_ids=[2],
                    rollout_logprobs=[-0.1],
                    sampling_logprobs=[-0.1],
                ),
                done=True,
            )
        ],
        reward=1.0,
    )
    group = TrajectoryGroup(group_id="g1", task_id="t1", trajectories=[bad, good], dropped_infra_errors=1)
    packed = packer.pack_group(group)
    assert [p.episode_id for p in packed] == ["ep-good"]
