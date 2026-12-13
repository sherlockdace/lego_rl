"""Convert verl training and validation settings into validated bridge configurations."""

from __future__ import annotations

from typing import Any

from lego_rl._config import cfg_get, config_dict
from lego_rl.bridge.coordinator import RolloutConfig
from lego_rl.bridge.environment_config import environment_entries
from lego_rl.bridge.rollout_logger import RolloutDebugConfig

_TRAIN_ONLY = {"group_size", "min_group_size", "oversample_size", "baseline_probe_count"}
_SAMPLING = {"temperature": float, "top_p": float, "top_k": int}
_PROVENANCE = {"record_rollout_logprobs", "record_sampling_logprobs", "record_stability_info"}
_SHARED = RolloutConfig.model_fields.keys() - _TRAIN_ONLY - _PROVENANCE - {"sampling_params"}


def _overrides(node: Any, path: str, *, global_config: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split node into shared and training-only overrides, naming path in errors.

    global_config allows the converter's global place_step_rewards setting.
    """
    raw = config_dict(node, path)
    if global_config:
        raw.pop("place_step_rewards", None)  # Consumed by VerlTrajectoryConverter.
    unknown = raw.keys() - _SHARED - _TRAIN_ONLY - _SAMPLING.keys() - {"sampling_params"}
    if unknown:
        raise ValueError(f"{path}: unknown rollout settings {sorted(unknown)}")
    shared = {k: v for k, v in raw.items() if k in _SHARED}
    train = {k: v for k, v in raw.items() if k in _TRAIN_ONLY}
    sampling = {k: cast(raw[k]) for k, cast in _SAMPLING.items() if k in raw}
    if raw.get("sampling_params") is not None:
        sampling.update(config_dict(raw["sampling_params"], f"{path}.sampling_params"))
    train["sampling_params"] = sampling
    return shared, train


def _sampling_params(node: Any, *, validate: bool) -> dict[str, Any]:
    """Return sampling defaults from rollout node or val_kwargs when validate is true."""
    params = {
        "temperature": float(cfg_get(node, "temperature", 0.0 if validate else 1.0)),
        "top_p": float(cfg_get(node, "top_p", 1.0)),
        "top_k": int(cfg_get(node, "top_k", -1)),
        "logprobs": False if validate else cfg_get(node, "calculate_log_probs", True),
    }
    topk = cfg_get(node, "topk_log_probs")
    if topk and not validate:
        params["topk_log_probs"] = int(topk)
    return params


def build_rollout_configs_from_verl_config(config: Any) -> tuple[RolloutConfig, RolloutConfig]:
    """Return validated train and validation defaults for the full verl config.

    Training-only group and sampling overrides leave val_kwargs unchanged.
    """
    rollout = cfg_get(cfg_get(config, "actor_rollout_ref"), "rollout")
    data = cfg_get(config, "data")
    val = cfg_get(rollout, "val_kwargs")
    lego = cfg_get(config, "lego_rl")
    prov = cfg_get(lego, "provenance")
    shared, train = _overrides(cfg_get(lego, "rollout", {}), "lego_rl.rollout", global_config=True)
    truncation = cfg_get(data, "truncation", "left")
    common = {
        "infra_retry_backoff_s": 0.5,
        "max_prompt_tokens": cfg_get(rollout, "prompt_length", cfg_get(data, "max_prompt_length")),
        "max_response_tokens": cfg_get(rollout, "response_length", cfg_get(data, "max_response_length")),
        "prompt_truncation": truncation if truncation in ("left", "right", "error") else "left",
        **shared,
    }
    train.setdefault("group_size", cfg_get(rollout, "n", 1))
    train["sampling_params"] = {**_sampling_params(rollout, validate=False), **train["sampling_params"]}
    for key in _PROVENANCE:
        if (value := cfg_get(prov, key)) is not None:
            train[key] = value
    val_n = cfg_get(val, "n", 1)
    return (
        RolloutConfig(**common, **train),
        RolloutConfig(
            **common,
            group_size=val_n,
            min_group_size=val_n,
            sampling_params=_sampling_params(val, validate=True),
            record_rollout_logprobs=False,
            record_sampling_logprobs=False,
            record_stability_info=False,
        ),
    )


def build_domain_rollout_configs_from_verl_config(
    config: Any,
    base_train_cfg: RolloutConfig,
    base_val_cfg: RolloutConfig,
) -> tuple[dict[str, RolloutConfig], dict[str, RolloutConfig]]:
    """Return per-domain training and validation maps for config's environment overrides.

    Merge onto base_train_cfg and base_val_cfg without mutating them. Raise
    ValueError with the domain name when the combined settings are inconsistent.
    """
    trains, vals = {}, {}
    for domain, env in environment_entries(cfg_get(config, "lego_rl")).items():
        node = cfg_get(env, "rollout")
        if node is None:
            continue
        try:
            shared, train = _overrides(node, f"{domain}.rollout")
            train["sampling_params"] = {**base_train_cfg.sampling_params, **train["sampling_params"]}
            trains[domain] = RolloutConfig(**{**dict(base_train_cfg), **shared, **train})
            vals[domain] = RolloutConfig(**{**dict(base_val_cfg), **shared})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid rollout config for domain {domain!r}: {exc}") from exc
    return trains, vals


def build_rollout_debug_config_from_verl_config(config: Any) -> RolloutDebugConfig:
    """Return validated logging settings from config.lego_rl.debug or disabled defaults."""
    debug = cfg_get(cfg_get(config, "lego_rl"), "debug", {})
    return RolloutDebugConfig(**config_dict(debug, "lego_rl.debug"))
