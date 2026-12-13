"""Translate the optional verl prompt schema at the adapter boundary."""

from collections.abc import Mapping
from typing import Any

from lego_rl.env.protocol import TaskSpec


def validate_row_uid(row: Mapping[str, Any], seen: set[str]) -> list[tuple[str, str]]:
    """Record the row UID in seen and return any queue-key or uniqueness violations."""
    if row.get("uid") is None:
        return []
    uid = str(row["uid"])
    issues = []
    if "_" in uid:
        issues.append(
            (
                "uid_contains_underscore",
                f"Row uid={uid!r} contains '_', which violates verl V1 tq_schema.uid_of().",
            )
        )
    if uid in seen:
        issues.append(("duplicate_uid", f"Duplicate uid={uid!r} within dataset file."))
    seen.add(uid)
    return issues


def prompt_dict_to_task_spec(prompt: dict[str, Any]) -> TaskSpec:
    """Convert a ``verl`` dataset prompt dict into a ``lego_rl.env.TaskSpec``."""
    uid = str(prompt["uid"])
    raw_extra = prompt.get("extra_info")
    extra_info: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}

    raw_prompt = prompt.get("raw_prompt") or prompt.get("prompt") or []
    if isinstance(raw_prompt, str):
        messages = [{"role": "user", "content": raw_prompt}]
    else:
        messages = [dict(m) for m in raw_prompt]

    reward_model = prompt.get("reward_model")
    ground_truth: dict[str, Any] = {}
    if isinstance(reward_model, Mapping) and "ground_truth" in reward_model:
        gt = reward_model["ground_truth"]
        ground_truth = dict(gt) if isinstance(gt, Mapping) else {"answer": gt}
    elif isinstance(prompt.get("ground_truth"), Mapping):
        ground_truth = dict(prompt["ground_truth"])

    domain = str(prompt.get("domain") or extra_info.get("domain") or prompt.get("data_source") or "default")
    sandbox_spec = prompt.get("sandbox_spec") or extra_info.get("sandbox_spec")
    return TaskSpec(
        task_id=str(extra_info.get("task_id") or uid),
        domain=domain,
        prompt=messages,
        ground_truth=ground_truth,
        sandbox_spec=dict(sandbox_spec) if isinstance(sandbox_spec, Mapping) else None,
        metadata={k: v for k, v in extra_info.items() if k not in {"task_id", "domain", "sandbox_spec"}},
    )
