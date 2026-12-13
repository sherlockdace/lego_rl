"""Converter from ``PackedSubTrajectory`` to ``verl`` V1 ``TransferQueue`` (``tq_schema``) payloads."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from lego_rl.bridge.packer import PackedSubTrajectory

# Mirror upstream ``verl.trainer.ppo.v1.tq_schema`` when verl is not installed
# so contract tests run cleanly on pure CPU.
try:
    from verl.trainer.ppo.v1 import tq_schema as _verl_tq_schema  # type: ignore[import-not-found]

    PROMPT_PENDING: str = _verl_tq_schema.PROMPT_PENDING
    PROMPT_RUNNING: str = _verl_tq_schema.PROMPT_RUNNING
    PROMPT_FINISHED: str = _verl_tq_schema.PROMPT_FINISHED
    PROMPT_FAILURE: str = _verl_tq_schema.PROMPT_FAILURE
    SESSION_RUNNING: str = _verl_tq_schema.SESSION_RUNNING
    SESSION_FINISHED: str = _verl_tq_schema.SESSION_FINISHED
    SESSION_FAILURE: str = _verl_tq_schema.SESSION_FAILURE
    session_key = _verl_tq_schema.session_key
    trajectory_key = _verl_tq_schema.trajectory_key
    prompt_status_tag = _verl_tq_schema.prompt_status_tag
    session_tag = _verl_tq_schema.session_tag
except ImportError:
    PROMPT_PENDING = "pending"
    PROMPT_RUNNING = "running"
    PROMPT_FINISHED = "finished"
    PROMPT_FAILURE = "failure"
    SESSION_RUNNING = "running"
    SESSION_FINISHED = "finished"
    SESSION_FAILURE = "failure"

    def session_key(uid: str, session_id: int | str) -> str:
        return f"{uid}_{session_id}"

    def trajectory_key(uid: str, session_id: int | str, index: int | str) -> str:
        return f"{uid}_{session_id}_{index}"

    def prompt_status_tag(status: str) -> dict[str, Any]:
        return {"status": status}

    def session_tag(status: str, session_id: int) -> dict[str, Any]:
        return {"is_session": True, "status": status, "session_id": session_id}


def _maybe_import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


def _to_backend_array(arr: np.ndarray, *, torch_mod: Any | None) -> Any:
    if torch_mod is not None:
        return torch_mod.from_numpy(np.ascontiguousarray(arr))
    return arr


def _pad_rollout_topk_for_verl(
    response_topk_ids: np.ndarray,
    response_topk_logprobs: np.ndarray,
    response_support_complete: np.ndarray | None,
    *,
    prompt_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad response top-k sampler heads to exact ``verl.trainer.ppo.score_centering`` layout.

    Response token ``r`` is predicted by logits row ``prompt_length - 1 + r``;
    all other rows (prompt prefix, trailing row, and env-obs rows) carry the
    uniform dummy head with ``support_complete=True``.
    """
    ids = np.asarray(response_topk_ids, dtype=np.int32)
    lps = np.asarray(response_topk_logprobs, dtype=np.float32)
    response_length, k = ids.shape
    total_length = prompt_length + response_length

    full_ids = np.broadcast_to(np.arange(k, dtype=np.int32), (total_length, k)).copy()
    full_lps = np.full((total_length, k), -math.log(k), dtype=np.float32)
    full_complete = np.ones(total_length, dtype=np.bool_)

    if prompt_length > 0 and response_length > 0:
        start = prompt_length - 1
        full_ids[start : start + response_length] = ids
        full_lps[start : start + response_length] = lps
        if response_support_complete is not None:
            full_complete[start : start + response_length] = np.asarray(
                response_support_complete, dtype=np.bool_
            )
        else:
            full_complete[start : start + response_length] = False

    return full_ids, full_lps, full_complete


class VerlTrajectoryConverter:
    """Converts aligned ``PackedSubTrajectory`` objects into ``verl`` V1 TQ records."""

    def __init__(
        self,
        *,
        use_torch: bool = True,
        place_step_rewards: bool = False,
    ) -> None:
        self._torch = _maybe_import_torch() if use_torch else None
        self._place_step_rewards = place_step_rewards

    def _build_rm_scores(self, sub: PackedSubTrajectory) -> np.ndarray | None:
        """Return token rewards for sub, or None if it has no score or generated tokens."""
        resp_len = len(sub.response_ids)
        if resp_len == 0 or sub.reward is None:
            return None

        # A tool observation may end the episode. GAE skips those masked positions.
        last_action = resp_len - 1
        if not sub.response_mask[last_action]:
            generated = np.flatnonzero(sub.response_mask)
            if not generated.size:
                return None
            last_action = int(generated[-1])

        rm_scores = np.zeros(resp_len, dtype=np.float32)
        if self._place_step_rewards and sub.turn_spans:
            for span in sub.turn_spans:
                if span.end_idx > span.start_idx and span.step_reward != 0.0:
                    rm_scores[span.end_idx - 1] += np.float32(span.step_reward)
            if sub.is_final_sub_trajectory:
                terminal_residual = float(sub.reward) - float(sub.total_episode_step_reward)
                rm_scores[last_action] += np.float32(terminal_residual)
        else:
            rm_scores[last_action] = np.float32(sub.reward)
        return rm_scores

    def to_tq_entry(
        self,
        sub: PackedSubTrajectory,
        *,
        global_steps: int,
        prompt_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build ``(field_dict, tag_dict)`` matching ``AgentLoopWorkerTQ`` & ``tq_schema``."""
        prompts = np.asarray(sub.prompt_ids, dtype=np.int64)
        responses = np.asarray(sub.response_ids, dtype=np.int64)
        raw_response_mask = np.asarray(sub.response_mask, dtype=np.int64)
        # Upstream verl V1 computes policy gradients from `response_mask`, so zero both
        # `response_mask` and `loss_mask` whenever `sub.trainable` is False.
        response_mask = raw_response_mask if sub.trainable else np.zeros_like(raw_response_mask)
        loss_mask = response_mask.copy()

        input_ids = np.concatenate([prompts, responses], axis=0)
        position_ids = np.arange(len(input_ids), dtype=np.int64)

        extra_fields: dict[str, Any] = {
            "episode_id": sub.episode_id,
            "sub_trajectory_index": sub.sub_trajectory_index,
            "group_id": sub.group_id,
            "task_id": sub.task_id,
            "role": sub.role.value,
            "status": sub.status.value,
            "min_global_steps": sub.min_policy_version,
            "max_global_steps": sub.max_policy_version,
            "reward_extra_info": dict(sub.reward_components),
        }
        if sub.parent_episode_id is not None:
            extra_fields["parent_episode_id"] = sub.parent_episode_id
            extra_fields["branch_turn_index"] = sub.branch_turn_index
        if sub.provenance_spans:
            extra_fields["turn_provenance_refs"] = [
                {
                    "ref": sp.ref.model_dump(),
                    "start_idx": sp.start_idx,
                    "end_idx": sp.end_idx,
                }
                for sp in sub.provenance_spans
            ]

        fields: dict[str, Any] = {}
        if prompt_kwargs:
            fields.update(prompt_kwargs)

        fields["prompts"] = _to_backend_array(prompts, torch_mod=self._torch)
        fields["responses"] = _to_backend_array(responses, torch_mod=self._torch)
        fields["response_mask"] = _to_backend_array(response_mask, torch_mod=self._torch)
        fields["loss_mask"] = _to_backend_array(loss_mask, torch_mod=self._torch)
        fields["input_ids"] = _to_backend_array(input_ids, torch_mod=self._torch)
        fields["position_ids"] = _to_backend_array(position_ids, torch_mod=self._torch)
        fields.setdefault("multi_modal_inputs", {})
        fields["num_turns"] = sub.num_turns

        if sub.rollout_logprobs is not None:
            fields["rollout_log_probs"] = _to_backend_array(
                np.asarray(sub.rollout_logprobs, dtype=np.float32),
                torch_mod=self._torch,
            )

        if sub.routed_experts is not None:
            fields["routed_experts"] = _to_backend_array(
                np.asarray(sub.routed_experts, dtype=np.int16),
                torch_mod=self._torch,
            )

        if sub.response_topk_ids is not None and sub.response_topk_logprobs is not None:
            full_ids, full_lps, full_complete = _pad_rollout_topk_for_verl(
                sub.response_topk_ids,
                sub.response_topk_logprobs,
                sub.response_support_complete,
                prompt_length=len(prompts),
            )
            fields["rollout_topk_ids"] = _to_backend_array(full_ids, torch_mod=self._torch)
            fields["rollout_topk_log_probs"] = _to_backend_array(full_lps, torch_mod=self._torch)
            fields["rollout_support_complete"] = _to_backend_array(full_complete, torch_mod=self._torch)

        rm_scores = self._build_rm_scores(sub)
        if rm_scores is not None:
            fields["rm_scores"] = _to_backend_array(rm_scores, torch_mod=self._torch)

        # Attach registered response-aligned algorithm tensors (e.g. sampling_logprobs,
        # token_policy_versions) so micro-batching preserves exact token alignment.
        for name, arr in sub.extra_tensors.items():
            fields[name] = _to_backend_array(arr, torch_mod=self._torch)

        fields["extra_fields"] = extra_fields

        prompt_len = int(len(prompts))
        response_len = int(len(responses))
        tags: dict[str, Any] = {
            "status": "success",
            "prompt_len": prompt_len,
            "response_len": response_len,
            "seq_len": prompt_len + response_len,
            "global_steps": int(global_steps),
            "min_global_steps": sub.min_policy_version,
            "max_global_steps": sub.max_policy_version,
        }
        return fields, tags
