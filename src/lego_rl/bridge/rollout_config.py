"""Trainer-independent rollout settings for offline evaluation and task routing."""

from __future__ import annotations

from typing import Any

from lego_rl._config import cfg_get, config_dict
from lego_rl.bridge.coordinator import RolloutConfig
from lego_rl.bridge.environment_config import environment_entries

_GROUP = {"group_size", "min_group_size", "oversample_size", "baseline_probe_count"}
_SAMPLING = {"temperature": float, "top_p": float, "top_k": int}
_PROVENANCE = {"record_rollout_logprobs", "record_sampling_logprobs", "record_stability_info"}
_SHARED = RolloutConfig.model_fields.keys() - _GROUP - _PROVENANCE - {"sampling_params"}


def rollout_options(node: Any, path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return common options and group/sampling options from node, naming path in errors."""
    raw = config_dict(node, path)
    unknown = raw.keys() - _SHARED - _GROUP - _SAMPLING.keys() - {"sampling_params"}
    if unknown:
        raise ValueError(f"{path}: unknown rollout settings {sorted(unknown)}")
    shared = {k: v for k, v in raw.items() if k in _SHARED}
    group = {k: v for k, v in raw.items() if k in _GROUP}
    sampling = {k: cast(raw[k]) for k, cast in _SAMPLING.items() if raw.get(k) is not None}
    if raw.get("sampling_params") is not None:
        sampling.update(config_dict(raw["sampling_params"], f"{path}.sampling_params"))
    group["sampling_params"] = sampling
    return shared, group


def domain_rollout_configs(
    lego_cfg: Any, base: RolloutConfig, *, preserve_sampling: bool = False
) -> dict[str, RolloutConfig]:
    """Return validated overrides of base for each domain configured in lego_cfg.

    Set preserve_sampling to keep the caller's sampling parameters and group sizes.
    Invalid overrides raise ValueError with their domain name.
    """
    configs = {}
    for domain, env in environment_entries(lego_cfg).items():
        node = cfg_get(env, "rollout")
        if node is None:
            continue
        try:
            shared, group = rollout_options(node, f"{domain}.rollout")
            if not preserve_sampling:
                group["sampling_params"] = {**base.sampling_params, **group["sampling_params"]}
                shared.update(group)
            configs[domain] = RolloutConfig(**{**dict(base), **shared})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid rollout config for domain {domain!r}: {exc}") from exc
    return configs


def build_eval_rollout_configs(lego_cfg: Any) -> tuple[RolloutConfig, dict[str, RolloutConfig]]:
    """Return EvalRunner defaults and domain overrides for a standalone lego_cfg node.

    Evaluate one trajectory per task unless group_size is configured. Keep the
    policy client's sampling defaults when no sampling parameters are supplied.
    """
    shared, group = rollout_options(cfg_get(lego_cfg, "rollout", {}), "lego_rl.rollout")
    group.setdefault("group_size", 1)
    base = RolloutConfig(**shared, **group)
    return base, domain_rollout_configs(lego_cfg, base)
