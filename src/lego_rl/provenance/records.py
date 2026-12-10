"""Sampling provenance data structures and trajectory records.

Architectural invariant: ``lego_rl.provenance`` MUST NOT import ``verl``,
``torch``, or ``lego_rl.adapters``.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProvenanceRef(BaseModel):
    """Lightweight handle referencing heavy sampling tensors in a ``ProvenanceStore``."""

    sequence_id: str
    backend: str = "memory"
    object_key: str
    schema_name: str
    policy_version: int
    expires_at_ts: float


class TurnSamplingRecord(BaseModel):
    """Sampling-side metadata captured on a single LLM generation turn."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    sequence_id: str
    turn_index: int
    policy_version: int
    min_policy_version: int | None = None
    max_policy_version: int | None = None
    prompt_token_ids: list[int]
    gen_token_ids: list[int]
    rollout_logprobs: list[float] | None = None
    sampling_logprobs: list[float] | None = None
    scalar_extras: dict[str, list[float]] = Field(default_factory=dict)
    routed_experts: Any | None = None
    topk_ids: Any | None = None
    topk_logprobs: Any | None = None
    support_complete: Any | None = None
    provenance_ref: ProvenanceRef | None = None
    finish_reason: str = "stop"

    @model_validator(mode="after")
    def _validate_token_lengths(self) -> TurnSamplingRecord:
        if self.turn_index < 0:
            raise ValueError(f"turn_index must be >= 0, got {self.turn_index}.")
        if self.effective_min_policy_version > self.effective_max_policy_version:
            raise ValueError(
                f"min_policy_version ({self.effective_min_policy_version}) > "
                f"max_policy_version ({self.effective_max_policy_version})."
            )
        n = len(self.gen_token_ids)
        if self.rollout_logprobs is not None and len(self.rollout_logprobs) != n:
            raise ValueError(
                f"rollout_logprobs length ({len(self.rollout_logprobs)}) != gen_token_ids length ({n})."
            )
        if self.sampling_logprobs is not None and len(self.sampling_logprobs) != n:
            raise ValueError(
                f"sampling_logprobs length ({len(self.sampling_logprobs)}) != gen_token_ids length ({n})."
            )
        for name, values in self.scalar_extras.items():
            if len(values) != n:
                raise ValueError(
                    f"scalar_extras['{name}'] length ({len(values)}) != gen_token_ids length ({n})."
                )
        if (self.topk_ids is None) != (self.topk_logprobs is None):
            raise ValueError("topk_ids and topk_logprobs must either both be provided or both be None.")
        if self.topk_ids is not None and self.topk_logprobs is not None:
            ids_arr = np.asarray(self.topk_ids)
            lp_arr = np.asarray(self.topk_logprobs)
            if ids_arr.ndim != 2 or ids_arr.shape != lp_arr.shape:
                raise ValueError(
                    f"topk_ids shape {ids_arr.shape} and topk_logprobs shape {lp_arr.shape} must be equal 2D arrays."
                )
            if ids_arr.shape[0] != n:
                raise ValueError(
                    f"topk_ids rows ({ids_arr.shape[0]}) != gen_token_ids length ({n})."
                )
            if ids_arr.shape[1] <= 0:
                raise ValueError(f"topk_ids width k must be > 0, got {ids_arr.shape[1]}.")
        if self.support_complete is not None:
            sc_arr = np.asarray(self.support_complete)
            if sc_arr.shape != (n,):
                raise ValueError(
                    f"support_complete shape {sc_arr.shape} != ({n},)."
                )
        if self.routed_experts is not None:
            re_arr = np.asarray(self.routed_experts)
            if re_arr.ndim < 2:
                raise ValueError(f"routed_experts must have ndim >= 2, got shape {re_arr.shape}.")
        return self

    def trim_trailing_gen_tokens(self, count: int) -> TurnSamplingRecord:
        """Return a copy with ``count`` trailing generated boundary tokens trimmed."""
        if count <= 0:
            return self
        n = len(self.gen_token_ids)
        if count > n:
            raise ValueError(f"Cannot trim {count} tokens from gen_token_ids of length {n}.")
        keep = n - count
        updates: dict[str, Any] = {
            "gen_token_ids": self.gen_token_ids[:keep],
        }
        if self.rollout_logprobs is not None:
            updates["rollout_logprobs"] = self.rollout_logprobs[:keep]
        if self.sampling_logprobs is not None:
            updates["sampling_logprobs"] = self.sampling_logprobs[:keep]
        if self.scalar_extras:
            updates["scalar_extras"] = {k: v[:keep] for k, v in self.scalar_extras.items()}
        if self.topk_ids is not None and self.topk_logprobs is not None:
            updates["topk_ids"] = np.asarray(self.topk_ids)[:keep]
            updates["topk_logprobs"] = np.asarray(self.topk_logprobs)[:keep]
        if self.support_complete is not None:
            updates["support_complete"] = np.asarray(self.support_complete)[:keep]
        if self.routed_experts is not None:
            re_arr = np.asarray(self.routed_experts)
            p_len = len(self.prompt_token_ids)
            if re_arr.shape[0] == n:
                updates["routed_experts"] = re_arr[:keep]
            elif re_arr.shape[0] > p_len + keep:
                updates["routed_experts"] = re_arr[: p_len + keep]
        return type(self).model_validate({**self.__dict__, **updates})

    @property
    def effective_min_policy_version(self) -> int:
        return self.min_policy_version if self.min_policy_version is not None else self.policy_version

    @property
    def effective_max_policy_version(self) -> int:
        return self.max_policy_version if self.max_policy_version is not None else self.policy_version


class TrajectoryStatus(str, Enum):
    """Terminal status distinguishing model outcomes from infrastructure failures."""

    COMPLETED = "completed"
    TRUNCATED_LENGTH = "truncated_length"
    TRUNCATED_TURNS = "truncated_turns"
    TRUNCATED_TIMEOUT = "truncated_timeout"
    ENV_TASK_ERROR = "env_task_error"
    INFRA_ERROR = "infra_error"


class TrajectoryRole(str, Enum):
    """Role of a trajectory within a ``TrajectoryGroup`` (supports extra sampling)."""

    PRIMARY = "primary"
    BASELINE_PROBE = "baseline_probe"
    BRANCH_CHILD = "branch_child"


class TrajectoryMeta(BaseModel):
    """Identity, lineage, role, and validity metadata for a trajectory."""

    episode_id: str
    group_id: str
    task_id: str
    role: TrajectoryRole = TrajectoryRole.PRIMARY
    parent_episode_id: str | None = None
    branch_turn_index: int | None = None
    trainable: bool = True
    status: TrajectoryStatus = TrajectoryStatus.COMPLETED
    error_detail: str | None = None

    @model_validator(mode="after")
    def _enforce_probe_default_non_trainable(self) -> TrajectoryMeta:
        if self.role == TrajectoryRole.BASELINE_PROBE and "trainable" not in self.model_fields_set:
            self.trainable = False
        return self

    @property
    def is_valid_for_training(self) -> bool:
        """True iff the trajectory is free of infra errors and marked trainable."""
        return self.status != TrajectoryStatus.INFRA_ERROR and self.trainable


class TurnEvent(BaseModel):
    """Single interaction turn combining model sampling output and env feedback tokens."""

    sampling: TurnSamplingRecord
    obs_token_ids: list[int] = Field(default_factory=list)
    step_reward: float = 0.0
    done: bool = False
    step_metrics: dict[str, float] = Field(default_factory=dict)


class Trajectory(BaseModel):
    """Complete multi-turn rollout trajectory collected on the bridge side."""

    meta: TrajectoryMeta
    turns: list[TurnEvent] = Field(default_factory=list)
    reward: float | None = None
    reward_components: dict[str, float] = Field(default_factory=dict)
    success: bool | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    @property
    def min_policy_version(self) -> int | None:
        if not self.turns:
            return None
        return min(turn.sampling.effective_min_policy_version for turn in self.turns)

    @property
    def max_policy_version(self) -> int | None:
        if not self.turns:
            return None
        return max(turn.sampling.effective_max_policy_version for turn in self.turns)

    @property
    def total_step_reward(self) -> float:
        return sum(turn.step_reward for turn in self.turns)

    @property
    def provenance_refs(self) -> list[ProvenanceRef]:
        return [
            turn.sampling.provenance_ref
            for turn in self.turns
            if turn.sampling.provenance_ref is not None
        ]


class TrajectoryGroup(BaseModel):
    """Group of trajectories sampled for the same ``TaskSpec`` (e.g. GRPO / probes)."""

    group_id: str
    task_id: str
    trajectories: list[Trajectory] = Field(default_factory=list)
    dropped_infra_errors: int = 0
    group_metrics: dict[str, float] = Field(default_factory=dict)

    def primary_trajectories(self) -> list[Trajectory]:
        return [
            t
            for t in self.trajectories
            if t.meta.role == TrajectoryRole.PRIMARY and t.meta.status != TrajectoryStatus.INFRA_ERROR
        ]

    def probe_trajectories(self) -> list[Trajectory]:
        return [
            t
            for t in self.trajectories
            if t.meta.role == TrajectoryRole.BASELINE_PROBE
            and t.meta.status != TrajectoryStatus.INFRA_ERROR
        ]

    def trainable_trajectories(self) -> list[Trajectory]:
        return [t for t in self.trajectories if t.meta.is_valid_for_training]

    def all_provenance_refs(self) -> list[ProvenanceRef]:
        refs: list[ProvenanceRef] = []
        for traj in self.trajectories:
            refs.extend(traj.provenance_refs)
        return refs
