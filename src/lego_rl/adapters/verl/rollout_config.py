"""Convert verl training and validation settings into validated bridge configurations."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from lego_rl._config import cfg_get, config_dict, import_symbol, positive_seconds
from lego_rl.bridge.coordinator import RolloutConfig
from lego_rl.bridge.rollout_config import domain_rollout_configs, rollout_options
from lego_rl.bridge.rollout_logger import RolloutDebugConfig

_PROVENANCE = {"record_rollout_logprobs", "record_sampling_logprobs", "record_stability_info"}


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
    raw = config_dict(cfg_get(lego, "rollout", {}), "lego_rl.rollout")
    raw.pop("place_step_rewards", None)  # Consumed by VerlTrajectoryConverter.
    shared, train = rollout_options(raw, "lego_rl.rollout")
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
    lego = cfg_get(config, "lego_rl")
    return (
        domain_rollout_configs(lego, base_train_cfg),
        domain_rollout_configs(lego, base_val_cfg, preserve_sampling=True),
    )


def build_rollout_debug_config_from_verl_config(config: Any) -> RolloutDebugConfig:
    """Return validated logging settings from config.lego_rl.debug or disabled defaults."""
    debug = cfg_get(cfg_get(config, "lego_rl"), "debug", {})
    return RolloutDebugConfig(**config_dict(debug, "lego_rl.debug"))


def configured_worker_factory(config: Any) -> Callable[[Any, Any], Any] | None:
    """Resolve the optional synchronous worker factory in config without instantiating workers."""
    path = cfg_get(cfg_get(config, "lego_rl"), "worker_factory")
    if path is None:
        return None
    try:
        factory = import_symbol(path)
        if inspect.iscoroutinefunction(factory) or inspect.isasyncgenfunction(factory):
            raise TypeError("Expected a synchronous factory.")
        inspect.signature(factory).bind(None, None)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid lego_rl.worker_factory {path!r}: {exc}") from exc
    return factory


def worker_count(config: Any) -> int:
    """Read the positive worker count from config, defaulting to one when omitted."""
    rollout = cfg_get(cfg_get(config, "actor_rollout_ref"), "rollout")
    value = cfg_get(cfg_get(rollout, "agent"), "num_workers", 1, preserve_none=True)
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError("actor_rollout_ref.rollout.agent.num_workers must be a positive integer.")
    return value


def provenance_ttl(config: Any) -> float:
    """Read the finite, positive provenance lifetime in seconds from config."""
    prov = cfg_get(cfg_get(config, "lego_rl"), "provenance")
    if isinstance(cfg_get(prov, "ttl_s"), bool):
        raise ValueError("lego_rl.provenance.ttl_s must be a duration in seconds.")
    try:
        return positive_seconds(prov, "ttl_s", 1800.0)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("lego_rl.provenance.ttl_s must be finite and positive.") from exc


def validate_adapter_config(config: Any) -> list[tuple[str, str]]:
    """Return data-plane issues as code/message pairs for a full verl config.

    Invalid rollout or logging options raise ValueError. Algorithm configuration
    remains opaque to the adapter.
    """
    issues = []
    if cfg_get(cfg_get(config, "data"), "return_raw_chat") is False:
        issues.append(("verl_return_raw_chat_false", "LegoAgentLoopManager requires data.return_raw_chat=True."))
    if cfg_get(cfg_get(config, "transfer_queue"), "enable") is False:
        issues.append(("verl_transfer_queue_disabled", "LegoAgentLoopManager requires transfer_queue.enable=True."))
    for read in (configured_worker_factory, worker_count, provenance_ttl):
        try:
            read(config)
        except ValueError as exc:
            issues.append(("invalid_verl_config", str(exc)))
    train, val = build_rollout_configs_from_verl_config(config)
    build_domain_rollout_configs_from_verl_config(config, train, val)
    build_rollout_debug_config_from_verl_config(config)
    return issues
