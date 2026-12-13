"""Build environments and convert native tasks for evaluation, preflight and optional adapters."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from pydantic import TypeAdapter

from lego_rl._config import (
    cfg_get,
    config_dict,
    http_endpoint,
    import_symbol,
    positive_seconds,
)
from lego_rl.bridge.harness_runner import HarnessEnvironment
from lego_rl.env.protocol import DefaultEnvGroupBuilder, EnvGroupBuilder, TaskSpec
from lego_rl.env.registry import EnvRegistry
from lego_rl.env.server import RemoteEnvGroupBuilder
from lego_rl.sandbox.config import build_sandbox_provider, validate_sandbox_config
from lego_rl.sandbox.spi import SandboxSpec

_BOOL = TypeAdapter(bool)
_TASK_SPEC_CORE_KEYS = frozenset(TaskSpec.model_fields)


def native_task_from_row(row: Mapping[str, Any], row_idx: int) -> TaskSpec:
    """Convert a native row using row_idx for anonymous tasks and retain extra fields in metadata."""
    base = {k: row[k] for k in _TASK_SPEC_CORE_KEYS if k in row}
    base.setdefault("task_id", f"row-{row_idx}")
    if not base.get("prompt"):
        raise TaskRowError("missing_prompt", "Row requires a non-empty prompt.")
    if isinstance(base.get("prompt"), str):
        base["prompt"] = [{"role": "user", "content": base["prompt"]}]
    extra_meta = {k: v for k, v in row.items() if k not in _TASK_SPEC_CORE_KEYS}
    if extra_meta:
        merged_meta = dict(base.get("metadata") or {})
        merged_meta.update(extra_meta)
        base["metadata"] = merged_meta
    return TaskSpec.model_validate(base)


TaskConverter = Callable[[dict[str, Any]], TaskSpec]


class TaskRowError(ValueError):
    """Invalid task data carrying a stable preflight issue code."""

    def __init__(self, code: str, message: str) -> None:
        """Attach the machine-readable code to the human-readable message."""
        super().__init__(message)
        self.code = code


def convert_task_row(
    row: Mapping[str, Any], converter: TaskConverter | None, *, row_idx: int = 0
) -> TaskSpec:
    """Return a validated task from row, calling converter or using the native schema.

    Use row_idx for anonymous native rows. Raise TaskRowError for unusable
    prompts and sandbox settings, propagating converter exceptions.
    """
    task = converter(dict(row)) if converter is not None else native_task_from_row(row, row_idx)
    if not task.prompt:
        raise TaskRowError("missing_prompt", "Converted task requires a non-empty prompt.")
    if not all(message.get("role") for message in task.prompt):
        raise TaskRowError("malformed_prompt_messages", "Each prompt message requires a role.")
    if task.sandbox_spec is not None:
        try:
            SandboxSpec.model_validate(task.sandbox_spec)
        except ValueError as exc:
            raise TaskRowError("invalid_sandbox_spec", f"Invalid sandbox_spec: {exc}") from exc
    return task


def configured_task_converter(lego_cfg: Any) -> TaskConverter | None:
    """Return the optional synchronous row converter named by lego_cfg.task_spec_converter.

    Invalid imports and incompatible signatures fail at startup. The returned
    callable validates its result before routing a task to an environment.
    """
    path = cfg_get(lego_cfg, "task_spec_converter")
    if path is None:
        return None
    convert = import_symbol(path)
    if inspect.iscoroutinefunction(convert):
        raise TypeError("task_spec_converter must be synchronous.")
    inspect.signature(convert).bind({})

    def checked(row: dict[str, Any]) -> TaskSpec:
        """Convert row to a TaskSpec or raise TypeError for a broken converter contract."""
        task = convert(row)
        if not isinstance(task, TaskSpec):
            raise TypeError(f"task_spec_converter {path!r} must return TaskSpec.")
        return task

    return checked


def environment_entries(lego_cfg: Any) -> dict[str, Any]:
    """Return ordered domain definitions from lego_cfg, with the default first.

    Reject ambiguous names so registry and rollout configuration always agree.
    """
    entries = {}
    single = cfg_get(lego_cfg, "environment")
    if single is not None:
        entries[str(cfg_get(single, "domain", "default"))] = single
    multi = cfg_get(lego_cfg, "environments")
    if multi is not None:
        for name, env in config_dict(multi, "lego_rl.environments").items():
            if str(name) in entries:
                raise ValueError(f"Duplicate environment domain {name!r}.")
            entries[str(name)] = env
    if any(not name.strip() for name in entries):
        raise ValueError("Environment domain names cannot be empty.")
    return entries


def _environment_mode(env: Any) -> str:
    """Return an explicit or uniquely inferred mode for env, validating its selector."""
    modes = {"factory": "custom", "endpoint": "remote_http", "harness": "harness"}
    selectors = [key for key in modes if cfg_get(env, key) is not None]
    mode = cfg_get(env, "type")
    if mode is None:
        if len(selectors) != 1:
            raise ValueError("Specify exactly one of factory, endpoint or harness.")
        mode = modes[selectors[0]]
    required = {mode_name: key for key, mode_name in modes.items()}
    required["custom_group"] = "factory"
    if mode not in required:
        raise ValueError(f"Unsupported environment type {mode!r}. Choose one of {list(required)}.")
    if selectors != [required[mode]]:
        raise ValueError(f"{mode} requires only {required[mode]} as selector, got {selectors}.")
    return mode


def _factory_call(env: Any, lego_cfg: Any, registry: EnvRegistry, key: str) -> partial:
    """Bind env's factory at key with kwargs and providers inherited from lego_cfg.

    Return a zero-argument callable. Register owned providers with registry and
    raise on missing or unexpected arguments before starting any episodes.
    """
    target = import_symbol(cfg_get(env, key))
    if inspect.iscoroutinefunction(target):
        raise ValueError(f"{key} must be a synchronous factory.")
    signature = inspect.signature(target)
    kwargs = config_dict(cfg_get(env, "kwargs", {}), "kwargs")
    sandbox = cfg_get(env, "sandbox", cfg_get(lego_cfg, "sandbox"))
    verify = cfg_get(env, "verify_sandbox", cfg_get(lego_cfg, "verify_sandbox"))
    for name, settings in (("sandbox_provider", sandbox), ("verify_provider", verify)):
        if name not in signature.parameters or name in kwargs:
            continue
        if name == "verify_provider" and settings is None:
            if "sandbox_provider" in kwargs:
                kwargs[name] = kwargs["sandbox_provider"]
                continue
            settings = sandbox
        if settings is not None:
            provider = build_sandbox_provider(settings)
            if hasattr(provider, "aclose"):
                registry.register_cleanup(provider.aclose)
            kwargs[name] = provider
    signature.bind(**kwargs)
    return partial(target, **kwargs)


def _build_group_builder(env: Any, lego_cfg: Any, registry: EnvRegistry) -> EnvGroupBuilder:
    """Resolve env with defaults from lego_cfg and register shared resources on registry.

    Return a reusable builder that creates fresh environments for each episode.
    """
    mode = _environment_mode(env)
    if mode == "remote_http":
        return RemoteEnvGroupBuilder(
            base_url=http_endpoint(env),
            lease_ttl_s=positive_seconds(env, "lease_ttl_s", 600.0),
            timeout_s=positive_seconds(env, "timeout_s", 60.0),
            use_task_id_only=_BOOL.validate_python(cfg_get(env, "use_task_id_only", False)),
        )
    if mode == "harness":
        make_harness = _factory_call(env, lego_cfg, registry, "harness")
        options = {
            "enforce_sampling_params": _BOOL.validate_python(cfg_get(env, "enforce_sampling_params", True)),
            "use_tcp_server": _BOOL.validate_python(cfg_get(env, "use_tcp_server", True)),
            "proxy_host": str(cfg_get(env, "proxy_host", "127.0.0.1")),
            "proxy_port": int(cfg_get(env, "proxy_port", 0)),
            "model_name": str(cfg_get(env, "model_name", "lego-rl-policy")),
        }
        return DefaultEnvGroupBuilder(lambda: HarnessEnvironment(make_harness(), **options))

    factory = _factory_call(env, lego_cfg, registry, "factory")
    if mode == "custom":
        return DefaultEnvGroupBuilder(factory)
    builder = factory()
    if not all(callable(getattr(builder, name, None)) for name in ("make_envs", "compute_group_rewards")):
        raise TypeError("custom_group factory must return an EnvGroupBuilder.")
    return builder


def build_env_registry_from_lego_config(lego_cfg: Any) -> tuple[EnvRegistry, str | None]:
    """Return the registry and explicit fallback domain for a lego_cfg mapping or Hydra node.

    A plural-only environment map requires an exact domain match.

    Raises ValueError for invalid environment definitions. Call registry.aclose()
    after the last rollout to close configured builders and injected providers.
    """
    entries = environment_entries(lego_cfg)
    if not entries:
        raise ValueError(
            "config.lego_rl must configure at least one environment under "
            "`lego_rl.environment` or `lego_rl.environments`."
        )
    for location, node in [("lego_rl", lego_cfg), *entries.items()]:
        for section in ("sandbox", "verify_sandbox"):
            settings = cfg_get(node, section)
            if settings is not None:
                try:
                    validate_sandbox_config(settings)
                except ValueError as exc:
                    raise ValueError(f"Invalid {location}.{section}: {exc}") from exc
    registry = EnvRegistry()
    for domain, env in entries.items():
        try:
            builder = _build_group_builder(env, lego_cfg, registry)
        except Exception as exc:
            raise ValueError(f"Invalid environment {domain!r}: {exc}") from exc
        if hasattr(builder, "aclose"):
            registry.register_cleanup(builder.aclose)
        registry.register_group_builder(domain, lambda b=builder: b)
    return registry, next(iter(entries)) if cfg_get(lego_cfg, "environment") is not None else None
