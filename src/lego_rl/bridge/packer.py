"""TITO trajectory packer with prefix continuity checking, sub-trajectory
splitting on context compaction, and atomic truncation slicing.

Architectural invariants upheld here:
1. Every ``align="response"`` tensor matches ``len(response_ids)`` exactly.
2. Environment observation tokens carry ``response_mask == 0`` and sentinel
   fill values in all logprob / extra tensors.
3. Any token prefix discontinuity (e.g. context compaction) splits into a new
   ``PackedSubTrajectory`` rather than concatenating mismatched prefixes.
4. ``INFRA_ERROR`` trajectories are never packed into training batches.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from lego_rl.provenance.records import (
    ProvenanceRef,
    Trajectory,
    TrajectoryGroup,
    TrajectoryRole,
    TrajectoryStatus,
    TurnEvent,
)
from lego_rl.provenance.schema import (
    FieldSpec,
    PluginTensorRegistry,
    create_default_registry,
)


class ProvenanceSpan(BaseModel):
    """Maps a sidecar ``ProvenanceRef`` to its ``[start_idx, end_idx)`` response span."""

    ref: ProvenanceRef
    start_idx: int
    end_idx: int


class TurnSpan(BaseModel):
    """Maps a single model turn to its ``[start_idx, end_idx)`` response span and step reward.

    Enables per-turn PRM reward placement and tree-structured credit assignment.
    """

    turn_index: int
    start_idx: int
    end_idx: int
    step_reward: float = 0.0


def _clip_span_bounds(start_idx: int, end_idx: int, limit: int) -> tuple[int, int] | None:
    if start_idx >= limit:
        return None
    return start_idx, min(end_idx, limit)


class PackedSubTrajectory(BaseModel):
    """Strictly aligned, variable-length packed trajectory ready for ``verl`` V1."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    episode_id: str
    group_id: str
    task_id: str
    sub_trajectory_index: int = 0
    is_final_sub_trajectory: bool = True
    total_episode_step_reward: float = 0.0
    role: TrajectoryRole = TrajectoryRole.PRIMARY
    parent_episode_id: str | None = None
    branch_turn_index: int | None = None
    trainable: bool = True
    status: TrajectoryStatus = TrajectoryStatus.COMPLETED

    prompt_ids: np.ndarray
    response_ids: np.ndarray
    response_mask: np.ndarray
    rollout_logprobs: np.ndarray | None = None
    routed_experts: np.ndarray | None = None
    response_topk_ids: np.ndarray | None = None
    response_topk_logprobs: np.ndarray | None = None
    response_support_complete: np.ndarray | None = None
    extra_tensors: dict[str, np.ndarray] = Field(default_factory=dict)
    provenance_spans: list[ProvenanceSpan] = Field(default_factory=list)
    turn_spans: list[TurnSpan] = Field(default_factory=list)

    reward: float | None = None
    reward_components: dict[str, float] = Field(default_factory=dict)
    min_policy_version: int | None = None
    max_policy_version: int | None = None
    num_turns: int = 0


def _np_dtype(dtype_name: str) -> np.dtype[Any]:
    return np.dtype(dtype_name)


def _pack_routed_experts(
    segment: list[TurnEvent],
    turn_spans: list[TurnSpan],
    prompt_len: int,
    response_len: int,
) -> np.ndarray | None:
    """Align per-turn MoE ``routed_experts`` onto ``(prompt_len + response_len, *tail)``.

    Handles both:
    - Real vLLM/SGLang Router Replay outputs spanning ``turn_prompt_len + n_gen - 1``
      (or ``turn_prompt_len + n_gen``) rows from sequence position 0, preserving
      earlier turns' prefix routing on multi-turn re-prefill (matching upstream
      ``verl`` ``ToolAgentLoop`` + ``AgentLoopOutput.as_dict()``).
    - Generation-only outputs spanning ``n_gen`` rows placed at ``[abs_start:abs_end]``.
    """
    present = [
        (turn, span)
        for turn, span in zip(segment, turn_spans, strict=True)
        if turn.sampling.routed_experts is not None
    ]
    if not present:
        return None

    first_arr = np.asarray(present[0][0].sampling.routed_experts, dtype=np.int16)
    tail_shape = first_arr.shape[1:]
    total_len = prompt_len + response_len
    aligned = np.zeros((total_len, *tail_shape), dtype=np.int16)
    filled_len = 0

    for turn, span in present:
        arr = np.asarray(turn.sampling.routed_experts, dtype=np.int16)
        n_gen = len(turn.sampling.gen_token_ids)
        turn_prompt_len = len(turn.sampling.prompt_token_ids)
        # Generation-only rows (distinguished from full-prefix `turn_prompt_len + n_gen - 1`,
        # which can only equal `n_gen` when `turn_prompt_len == 1`).
        is_gen_only = arr.shape[0] == n_gen and turn_prompt_len != 1
        if is_gen_only:
            abs_start = prompt_len + span.start_idx
            abs_end = min(prompt_len + span.end_idx, total_len)
            if abs_end > abs_start:
                aligned[abs_start:abs_end] = arr[: abs_end - abs_start]
                filled_len = max(filled_len, abs_end)
        else:
            # Incremental prefix-preserving concatenation: keep routes already recorded on
            # earlier turns and fill only newly observed/generated positions `[filled_len:copy_end]`.
            copy_end = min(arr.shape[0], total_len)
            if copy_end > filled_len:
                aligned[filled_len:copy_end] = arr[filled_len:copy_end]
                filled_len = copy_end

    return aligned


def _pack_response_topk(
    segment: list[TurnEvent],
    turn_spans: list[TurnSpan],
    response_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None]:
    """Align multi-turn sampler top-k heads onto ``(response_len, k)`` with uniform dummy obs rows."""
    if not all(t.sampling.topk_ids is not None and t.sampling.topk_logprobs is not None for t in segment):
        return None, None, None

    first_ids = np.asarray(segment[0].sampling.topk_ids, dtype=np.int32)
    k = int(first_ids.shape[1])
    dummy_ids = np.arange(k, dtype=np.int32)
    dummy_lp = np.full(k, -math.log(k), dtype=np.float32)

    topk_ids = np.broadcast_to(dummy_ids, (response_len, k)).copy()
    topk_lps = np.broadcast_to(dummy_lp, (response_len, k)).copy()
    # Dummy observation positions are complete by construction (matching verl score_centering).
    support_complete = np.ones(response_len, dtype=np.bool_)

    for turn, span in zip(segment, turn_spans, strict=True):
        t_ids = np.asarray(turn.sampling.topk_ids, dtype=np.int32)
        t_lps = np.asarray(turn.sampling.topk_logprobs, dtype=np.float32)
        if t_ids.shape[1] != k:
            raise ValueError(f"Inconsistent top-k width across turns: expected {k}, got {t_ids.shape[1]}.")
        topk_ids[span.start_idx : span.end_idx] = t_ids
        topk_lps[span.start_idx : span.end_idx] = t_lps
        if turn.sampling.support_complete is not None:
            support_complete[span.start_idx : span.end_idx] = np.asarray(
                turn.sampling.support_complete, dtype=np.bool_
            )
        else:
            support_complete[span.start_idx : span.end_idx] = False

    return topk_ids, topk_lps, support_complete


class TrajectoryPacker:
    """Packs multi-turn ``Trajectory`` objects into strictly aligned sub-trajectories."""

    def __init__(
        self,
        *,
        registry: PluginTensorRegistry | None = None,
        max_response_tokens: int | None = None,
    ) -> None:
        if max_response_tokens is not None and max_response_tokens <= 0:
            raise ValueError(f"max_response_tokens must be positive, got {max_response_tokens}")
        self._registry = registry or create_default_registry()
        self._max_response_tokens = max_response_tokens

    @staticmethod
    def split_by_prefix_continuity(turns: list[TurnEvent]) -> list[list[TurnEvent]]:
        """Split ``turns`` into contiguous TITO prefix segments.

        If ``turn[k].sampling.prompt_token_ids`` does not equal
        ``turn[k-1].sampling.prompt_token_ids + gen_token_ids + obs_token_ids``,
        a context compaction or history rewrite occurred and a new segment begins.
        """
        if not turns:
            return []

        segments: list[list[TurnEvent]] = [[turns[0]]]
        for prev, curr in zip(turns, turns[1:], strict=False):
            expected_prompt = (
                prev.sampling.prompt_token_ids
                + prev.sampling.gen_token_ids
                + prev.obs_token_ids
            )
            if curr.sampling.prompt_token_ids == expected_prompt:
                segments[-1].append(curr)
            else:
                segments.append([curr])
        return segments

    def pack_trajectory(
        self,
        trajectory: Trajectory,
        *,
        max_response_tokens: int | None = None,
    ) -> list[PackedSubTrajectory]:
        """Pack a single valid ``Trajectory`` into one or more ``PackedSubTrajectory`` items."""
        if trajectory.meta.status == TrajectoryStatus.INFRA_ERROR:
            raise ValueError(
                f"Refusing to pack INFRA_ERROR trajectory '{trajectory.meta.episode_id}'. "
                "Infrastructure failures MUST be excluded from training batches."
            )
        if not trajectory.turns:
            return []

        effective_limit = (
            max_response_tokens if max_response_tokens is not None else self._max_response_tokens
        )
        segments = self.split_by_prefix_continuity(trajectory.turns)
        total_segments = len(segments)
        packed: list[PackedSubTrajectory] = []
        for idx, segment in enumerate(segments):
            packed.append(
                self._pack_segment(
                    trajectory,
                    segment,
                    sub_index=idx,
                    is_final=(idx == total_segments - 1),
                    max_response_tokens=effective_limit,
                )
            )
        return packed

    def pack_group(
        self,
        group: TrajectoryGroup,
        *,
        include_non_trainable: bool = False,
    ) -> list[PackedSubTrajectory]:
        """Pack all valid trajectories in a ``TrajectoryGroup``, excluding ``INFRA_ERROR``."""
        packed_all: list[PackedSubTrajectory] = []
        for traj in group.trajectories:
            if traj.meta.status == TrajectoryStatus.INFRA_ERROR:
                continue
            if not include_non_trainable and not traj.meta.trainable:
                continue
            packed_all.extend(self.pack_trajectory(traj))
        return packed_all

    def _extract_response_field_for_turn(
        self,
        spec: FieldSpec,
        turn: TurnEvent,
    ) -> list[float | int] | None:
        sampling = turn.sampling
        n_gen = len(sampling.gen_token_ids)
        if spec.name == "sampling_logprobs":
            return list(sampling.sampling_logprobs) if sampling.sampling_logprobs is not None else None
        if spec.name == "token_policy_versions":
            return [sampling.policy_version] * n_gen
        if spec.name in sampling.scalar_extras:
            return list(sampling.scalar_extras[spec.name])
        return None

    def _pack_segment(
        self,
        trajectory: Trajectory,
        segment: list[TurnEvent],
        *,
        sub_index: int,
        is_final: bool = True,
        max_response_tokens: int | None = None,
    ) -> PackedSubTrajectory:
        prompt_ids = np.asarray(segment[0].sampling.prompt_token_ids, dtype=np.int64)

        response_ids_list: list[int] = []
        response_mask_list: list[int] = []

        has_rollout_lp = all(t.sampling.rollout_logprobs is not None for t in segment)
        rollout_lp_list: list[float] | None = [] if has_rollout_lp else None

        response_specs = self._registry.response_aligned_specs()
        active_specs: list[FieldSpec] = []
        extra_buffers: dict[str, list[float | int]] = {}
        for spec in response_specs:
            if all(self._extract_response_field_for_turn(spec, t) is not None for t in segment):
                active_specs.append(spec)
                extra_buffers[spec.name] = []

        provenance_spans: list[ProvenanceSpan] = []
        turn_spans: list[TurnSpan] = []

        for turn in segment:
            gen_ids = turn.sampling.gen_token_ids
            obs_ids = turn.obs_token_ids
            start_idx = len(response_ids_list)
            end_idx = start_idx + len(gen_ids)
            turn_spans.append(
                TurnSpan(
                    turn_index=turn.sampling.turn_index,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    step_reward=turn.step_reward,
                )
            )

            response_ids_list.extend(gen_ids)
            response_mask_list.extend([1] * len(gen_ids))

            if rollout_lp_list is not None:
                assert turn.sampling.rollout_logprobs is not None
                rollout_lp_list.extend(turn.sampling.rollout_logprobs)

            for spec in active_specs:
                values = self._extract_response_field_for_turn(spec, turn)
                assert values is not None
                extra_buffers[spec.name].extend(values)

            if turn.sampling.provenance_ref is not None:
                provenance_spans.append(
                    ProvenanceSpan(
                        ref=turn.sampling.provenance_ref,
                        start_idx=start_idx,
                        end_idx=end_idx,
                    )
                )

            if obs_ids:
                n_obs = len(obs_ids)
                response_ids_list.extend(obs_ids)
                response_mask_list.extend([0] * n_obs)
                if rollout_lp_list is not None:
                    rollout_lp_list.extend([0.0] * n_obs)
                for spec in active_specs:
                    extra_buffers[spec.name].extend([spec.mask_zero_fill] * n_obs)

        response_ids = np.asarray(response_ids_list, dtype=np.int64)
        response_mask = np.asarray(response_mask_list, dtype=np.int64)
        rollout_logprobs = (
            np.asarray(rollout_lp_list, dtype=np.float32) if rollout_lp_list is not None else None
        )
        extra_tensors: dict[str, np.ndarray] = {
            spec.name: np.asarray(extra_buffers[spec.name], dtype=_np_dtype(spec.dtype))
            for spec in active_specs
        }

        routed_experts = _pack_routed_experts(segment, turn_spans, len(prompt_ids), len(response_ids))
        resp_topk_ids, resp_topk_lps, resp_support_complete = _pack_response_topk(
            segment, turn_spans, len(response_ids)
        )

        status = trajectory.meta.status
        effective_max = max_response_tokens if max_response_tokens is not None else self._max_response_tokens
        if effective_max is not None and len(response_ids) > effective_max:
            limit = effective_max
            response_ids = response_ids[:limit]
            response_mask = response_mask[:limit]
            if rollout_logprobs is not None:
                rollout_logprobs = rollout_logprobs[:limit]
            if routed_experts is not None:
                routed_experts = routed_experts[: len(prompt_ids) + limit]
            if resp_topk_ids is not None and resp_topk_lps is not None and resp_support_complete is not None:
                resp_topk_ids = resp_topk_ids[:limit]
                resp_topk_lps = resp_topk_lps[:limit]
                resp_support_complete = resp_support_complete[:limit]
            extra_tensors = {name: arr[:limit] for name, arr in extra_tensors.items()}
            clipped_prov: list[ProvenanceSpan] = []
            for span in provenance_spans:
                bounds = _clip_span_bounds(span.start_idx, span.end_idx, limit)
                if bounds is not None:
                    clipped_prov.append(
                        ProvenanceSpan(ref=span.ref, start_idx=bounds[0], end_idx=bounds[1])
                    )
            provenance_spans = clipped_prov

            clipped_turns: list[TurnSpan] = []
            for tspan in turn_spans:
                bounds = _clip_span_bounds(tspan.start_idx, tspan.end_idx, limit)
                if bounds is not None:
                    clipped_turns.append(
                        TurnSpan(
                            turn_index=tspan.turn_index,
                            start_idx=bounds[0],
                            end_idx=bounds[1],
                            step_reward=tspan.step_reward,
                        )
                    )
            turn_spans = clipped_turns

            if status == TrajectoryStatus.COMPLETED:
                status = TrajectoryStatus.TRUNCATED_LENGTH

        # Mandatory exit assertions guaranteeing strict token alignment.
        resp_len = len(response_ids)
        assert len(response_mask) == resp_len, (
            f"response_mask length {len(response_mask)} != response_ids length {resp_len}"
        )
        if rollout_logprobs is not None:
            assert len(rollout_logprobs) == resp_len, (
                f"rollout_logprobs length {len(rollout_logprobs)} != response_ids length {resp_len}"
            )
            env_positions = response_mask == 0
            if np.any(env_positions):
                assert np.all(rollout_logprobs[env_positions] == 0.0), (
                    "Non-zero rollout_logprobs found on response_mask == 0 positions."
                )

        env_positions = response_mask == 0
        for spec in active_specs:
            arr = extra_tensors[spec.name]
            assert len(arr) == resp_len, (
                f"Extra tensor '{spec.name}' length {len(arr)} != response_ids length {resp_len}"
            )
            if np.any(env_positions):
                expected_fill = np.asarray(spec.mask_zero_fill, dtype=arr.dtype)
                assert np.all(arr[env_positions] == expected_fill), (
                    f"Extra tensor '{spec.name}' violated mask_zero_fill on response_mask == 0 positions."
                )

        if routed_experts is not None:
            assert routed_experts.shape[0] == len(prompt_ids) + resp_len, (
                f"routed_experts rows {routed_experts.shape[0]} != total length {len(prompt_ids) + resp_len}"
            )
        if resp_topk_ids is not None:
            assert resp_topk_lps is not None and resp_support_complete is not None
            assert resp_topk_ids.shape[0] == resp_len
            assert resp_topk_lps.shape == resp_topk_ids.shape
            assert resp_support_complete.shape == (resp_len,)

        min_ver = min(t.sampling.effective_min_policy_version for t in segment)
        max_ver = max(t.sampling.effective_max_policy_version for t in segment)

        return PackedSubTrajectory(
            episode_id=trajectory.meta.episode_id,
            group_id=trajectory.meta.group_id,
            task_id=trajectory.meta.task_id,
            sub_trajectory_index=sub_index,
            is_final_sub_trajectory=is_final,
            total_episode_step_reward=trajectory.total_step_reward,
            role=trajectory.meta.role,
            parent_episode_id=trajectory.meta.parent_episode_id,
            branch_turn_index=trajectory.meta.branch_turn_index,
            trainable=trajectory.meta.trainable,
            status=status,
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            rollout_logprobs=rollout_logprobs,
            routed_experts=routed_experts,
            response_topk_ids=resp_topk_ids,
            response_topk_logprobs=resp_topk_lps,
            response_support_complete=resp_support_complete,
            extra_tensors=extra_tensors,
            provenance_spans=provenance_spans,
            turn_spans=turn_spans,
            reward=trajectory.reward,
            reward_components=dict(trajectory.reward_components),
            min_policy_version=min_ver,
            max_policy_version=max_ver,
            num_turns=len(segment),
        )
