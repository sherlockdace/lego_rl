"""Sampled JSONL rollout trajectory logger for RL debugging & observability.

Writes human- and ``jq``-friendly JSONL records capturing multi-turn messages,
tool outputs, ``RewardResult.components`` & ``diagnostics``, ``TrajectoryStatus``
(including dropped ``INFRA_ERROR`` details), and TITO ``response_mask`` token
statistics. File operations use the asynchronous AnyIO file interface.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import json
import logging
import os
from pathlib import Path
import random
import time
from typing import Any

import anyio
from pydantic import BaseModel, ConfigDict, Field

from lego_rl.bridge.packer import TrajectoryPacker
from lego_rl.env.protocol import RewardResult, TaskSpec, TrajectorySummary
from lego_rl.provenance.records import Trajectory, TrajectoryStatus

logger = logging.getLogger(__name__)

_ERROR_STATUSES = frozenset(
    {
        TrajectoryStatus.INFRA_ERROR,
        TrajectoryStatus.ENV_TASK_ERROR,
        TrajectoryStatus.TRUNCATED_TIMEOUT,
    }
)


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}...[truncated {omitted} chars]"


def _sanitize_messages(
    messages: Sequence[dict[str, Any]],
    *,
    max_chars: int,
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        item = dict(msg)
        content = item.get("content")
        if isinstance(content, str):
            item["content"] = _truncate_text(content, max_chars)
        reasoning = item.get("reasoning_content")
        if isinstance(reasoning, str):
            item["reasoning_content"] = _truncate_text(reasoning, max_chars)
        sanitized.append(item)
    return sanitized


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:
            pass
    return str(obj)


class RolloutDebugConfig(BaseModel):
    """Configuration for opt-in sampled rollout JSONL dumping (``lego_rl.debug``)."""

    model_config = ConfigDict(extra="forbid")

    dump_jsonl_dir: str | None = None
    file_path: str | None = None
    sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    always_log_errors: bool = True
    always_log_unsuccessful: bool = False
    include_messages: bool = True
    max_message_chars: int = Field(default=16384, gt=0)
    max_records: int | None = Field(default=None, gt=0)

    @property
    def enabled(self) -> bool:
        return bool(self.dump_jsonl_dir or self.file_path)


class RolloutJsonlLogger:
    """Coroutine-safe sampled JSONL dumper for ``GroupRolloutCoordinator``.

    In multi-worker Ray deployments, configuring ``output_dir`` writes per-worker
    files ``<output_dir>/<partition>-pid<pid>.jsonl`` in append mode.
    """

    def __init__(
        self,
        config: RolloutDebugConfig | None = None,
        *,
        output_dir: str | Path | None = None,
        file_path: str | Path | None = None,
        sample_rate: float = 0.05,
        always_log_errors: bool = True,
        always_log_unsuccessful: bool = False,
        include_messages: bool = True,
        max_message_chars: int = 16384,
        max_records: int | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if config is None:
            config = RolloutDebugConfig(
                dump_jsonl_dir=str(output_dir) if output_dir is not None else None,
                file_path=str(file_path) if file_path is not None else None,
                sample_rate=sample_rate,
                always_log_errors=always_log_errors,
                always_log_unsuccessful=always_log_unsuccessful,
                include_messages=include_messages,
                max_message_chars=max_message_chars,
                max_records=max_records,
            )
        self._config = config
        self._packer = TrajectoryPacker()
        self._rng = rng or random.Random()
        self._lock = asyncio.Lock()
        self._records_written = 0

    @property
    def config(self) -> RolloutDebugConfig:
        return self._config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def records_written(self) -> int:
        return self._records_written

    def resolve_target_path(self, partition: str = "train") -> Path:
        if self._config.file_path:
            return Path(self._config.file_path)
        if not self._config.dump_jsonl_dir:
            raise ValueError("RolloutJsonlLogger has neither dump_jsonl_dir nor file_path configured.")
        safe_part = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in partition) or "train"
        return Path(self._config.dump_jsonl_dir) / f"{safe_part}-pid{os.getpid()}.jsonl"

    def should_log(self, traj: Trajectory) -> tuple[bool, str]:
        """Decide whether ``traj`` should be dumped and return ``(keep, reason)``."""
        if not self._config.enabled:
            return False, "disabled"
        if self._config.max_records is not None and self._records_written >= self._config.max_records:
            return False, "max_records_reached"
        if self._config.always_log_errors and traj.meta.status in _ERROR_STATUSES:
            return True, "error"
        if self._config.always_log_unsuccessful:
            unsuccessful = (traj.success is False) or (
                traj.success is None and traj.reward is not None and traj.reward <= 0.0
            )
            if unsuccessful:
                return True, "unsuccessful"
        if self._config.sample_rate >= 1.0:
            return True, "sampled"
        if self._config.sample_rate <= 0.0:
            return False, "skipped"
        if self._rng.random() < self._config.sample_rate:
            return True, "sampled"
        return False, "skipped"

    def build_record(
        self,
        *,
        task: TaskSpec,
        traj: Trajectory,
        summary: TrajectorySummary,
        group_id: str,
        is_valid_group: bool,
        partition: str = "train",
        step: int | None = None,
        max_response_tokens: int | None = None,
        log_reason: str = "sampled",
    ) -> dict[str, Any]:
        """Construct a JSON-serializable debug record for one episode trajectory."""
        total_gen = sum(len(t.sampling.gen_token_ids) for t in traj.turns)
        total_obs = sum(len(t.obs_token_ids) for t in traj.turns)
        initial_prompt = len(traj.turns[0].sampling.prompt_token_ids) if traj.turns else 0

        token_stats: dict[str, Any] = {
            "initial_prompt_tokens": initial_prompt,
            "total_gen_tokens": total_gen,
            "total_obs_tokens": total_obs,
            "packed_sub_trajectories": 0,
            "response_tokens": 0,
            "supervised_tokens": 0,
            "masked_obs_tokens": 0,
            "min_policy_version": traj.min_policy_version,
            "max_policy_version": traj.max_policy_version,
        }
        if traj.meta.status != TrajectoryStatus.INFRA_ERROR and traj.turns:
            try:
                subs = self._packer.pack_trajectory(traj, max_response_tokens=max_response_tokens)
                resp_toks = sum(int(len(s.response_ids)) for s in subs)
                sup_toks = sum(int(s.response_mask.sum()) for s in subs)
                token_stats.update(
                    {
                        "packed_sub_trajectories": len(subs),
                        "response_tokens": resp_toks,
                        "supervised_tokens": sup_toks,
                        "masked_obs_tokens": resp_toks - sup_toks,
                    }
                )
            except Exception as exc:
                token_stats["pack_error"] = str(exc)

        record: dict[str, Any] = {
            "timestamp": time.time(),
            "log_reason": log_reason,
            "partition": partition,
            "step": step,
            "group_id": group_id,
            "is_valid_group": is_valid_group,
            "episode_id": traj.meta.episode_id,
            "task_id": task.task_id,
            "domain": task.domain,
            "role": traj.meta.role.value,
            "trainable": traj.meta.trainable,
            "status": traj.meta.status.value,
            "error_detail": traj.meta.error_detail,
            "reward": traj.reward,
            "success": traj.success,
            "reward_components": dict(traj.reward_components),
            "step_rewards": list(summary.step_rewards),
            "diagnostics": dict(traj.diagnostics),
            "num_turns": len(traj.turns),
            "token_stats": token_stats,
            "final_text": _truncate_text(summary.final_text, self._config.max_message_chars),
        }
        if self._config.include_messages:
            record["messages"] = _sanitize_messages(
                summary.messages,
                max_chars=self._config.max_message_chars,
            )
        return record

    async def log_group(
        self,
        *,
        task: TaskSpec,
        outcomes: Sequence[tuple[Trajectory, TrajectorySummary, RewardResult | None]],
        group_id: str,
        is_valid_group: bool,
        partition: str = "train",
        step: int | None = None,
        max_response_tokens: int | None = None,
    ) -> int:
        """Append sampled outcomes for task and group_id to partition's file and return the count.

        Include is_valid_group, optional step and max_response_tokens in diagnostics.
        A failed write leaves the record budget available for the next group.
        """
        if not self._config.enabled or not outcomes:
            return 0

        lines: list[str] = []
        async with self._lock:
            for traj, summary, _ in outcomes:
                limit = self._config.max_records
                if limit is not None and self._records_written + len(lines) >= limit:
                    break
                keep, reason = self.should_log(traj)
                if not keep:
                    continue
                rec = self.build_record(
                    task=task,
                    traj=traj,
                    summary=summary,
                    group_id=group_id,
                    is_valid_group=is_valid_group,
                    partition=partition,
                    step=step,
                    max_response_tokens=max_response_tokens,
                    log_reason=reason,
                )
                lines.append(json.dumps(rec, ensure_ascii=False, default=_json_default))

            if not lines:
                return 0

            try:
                target = anyio.Path(self.resolve_target_path(partition))
                await target.parent.mkdir(parents=True, exist_ok=True)
                async with await anyio.open_file(target, "ab") as stream:
                    await stream.write(("\n".join(lines) + "\n").encode("utf-8"))
                self._records_written += len(lines)
            except Exception:
                logger.warning("Failed to append rollout debug JSONL records", exc_info=True)
                return 0

        return len(lines)
