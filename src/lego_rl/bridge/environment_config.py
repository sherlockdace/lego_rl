"""Build environments and convert native tasks for evaluation, preflight and optional adapters."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable, Coroutine, Iterable, Mapping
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
from lego_rl.sandbox.config import build_sandbox_provider
from lego_rl.sandbox.spi import SandboxProvider, SandboxSpec

_BOOL = TypeAdapter(bool)
_TOP_KEYS = {
    "environment", "environments", "sandbox", "verify_sandbox", "task_spec_converter",
    "tool_parser", "worker_factory", "rollout", "provenance", "debug",
}
_PROVENANCE_KEYS = {"record_rollout_logprobs", "record_sampling_logprobs", "record_stability_info", "ttl_s"}
_FACTORY_KEYS = {"factory", "kwargs", "sandbox", "verify_sandbox"}
_HARNESS_KEYS = {
    "harness", "kwargs", "sandbox", "verify_sandbox", "proxy_host", "proxy_port",
    "use_tcp_server", "enforce_sampling_params", "model_name",
}
_MODE_OPTIONS = {
    "custom": _FACTORY_KEYS,
    "custom_group": _FACTORY_KEYS,
    "harness": _HARNESS_KEYS,
    "remote_http": {"endpoint", "timeout_s", "lease_ttl_s", "use_task_id_only"},
}
_PENDING_CLEANUP: set[asyncio.Task[None]] = set()
_ProviderResolver = Callable[[Any, str], SandboxProvider | None]
_TASK_SPEC_CORE_KEYS = frozenset(TaskSpec.model_fields)


def native_task_from_row(row: Mapping[str, Any], row_idx: int) -> TaskSpec:
    """Convert a native row using row_idx for anonymous tasks and retain extra fields in metadata."""
    base = {k: row[k] for k in _TASK_SPEC_CORE_KEYS if k in row}
    base.setdefault("task_id", f"row-{row_idx}")
    if "prompt" in base:
        base["prompt"] = prompt_messages(base["prompt"])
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


def prompt_messages(raw: Any) -> list[dict[str, Any]]:
    """Normalize raw text or chat messages, raising TaskRowError for malformed entries."""
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}] if raw else []
    if isinstance(raw, Iterable) and not isinstance(raw, Mapping):
        messages = list(raw)
        if all(isinstance(message, Mapping) for message in messages):
            return messages
    raise TaskRowError(
        "malformed_prompt_messages",
        'Use a string for a single prompt or a list of messages like [{"role":"user","content":"2+2?"}].',
    )


def convert_task_row(
    row: Mapping[str, Any], converter: TaskConverter | None, *, row_idx: int = 0
) -> TaskSpec:
    """Return a validated task from row, calling converter or using the native schema.

    Use row_idx for anonymous native rows. Raise TaskRowError for unusable
    prompts and sandbox settings, propagating converter exceptions.
    """
    task = converter(dict(row)) if converter is not None else native_task_from_row(row, row_idx)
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
    unknown = config_dict(env, "environment").keys() - _MODE_OPTIONS[mode] - {"type", "domain", "rollout"}
    if unknown:
        raise ValueError(f"Unknown {mode} environment settings: {sorted(unknown)}")
    return mode


def _factory_call(env: Any, provider_for: _ProviderResolver, key: str) -> partial:
    """Bind env's factory at key using provider_for to resolve its declared sandbox arguments.

    Return a zero-argument callable and raise on missing or unexpected arguments before starting any episodes.
    """
    target = import_symbol(cfg_get(env, key))
    if inspect.iscoroutinefunction(target):
        raise ValueError(f"{key} must be a synchronous factory.")
    signature = inspect.signature(target)
    kwargs = config_dict(cfg_get(env, "kwargs", {}), "kwargs")
    for name, section in (("sandbox_provider", "sandbox"), ("verify_provider", "verify_sandbox")):
        if name not in signature.parameters or name in kwargs:
            continue
        provider = provider_for(env, section)
        if name == "verify_provider" and provider is None:
            if "sandbox_provider" in kwargs:
                kwargs[name] = kwargs["sandbox_provider"]
                continue
            provider = provider_for(env, "sandbox")
        if provider is not None:
            kwargs[name] = provider
    signature.bind(**kwargs)
    return partial(target, **kwargs)


def _build_group_builder(env: Any, provider_for: _ProviderResolver) -> EnvGroupBuilder:
    """Resolve env with sandbox injection supplied by provider_for.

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
        make_harness = _factory_call(env, provider_for, "harness")
        options = {
            "enforce_sampling_params": _BOOL.validate_python(cfg_get(env, "enforce_sampling_params", True)),
            "use_tcp_server": _BOOL.validate_python(cfg_get(env, "use_tcp_server", True)),
            "proxy_host": str(cfg_get(env, "proxy_host", "127.0.0.1")),
            "proxy_port": int(cfg_get(env, "proxy_port", 0)),
            "model_name": str(cfg_get(env, "model_name", "lego-rl-policy")),
        }
        return DefaultEnvGroupBuilder(lambda: HarnessEnvironment(make_harness(), **options))

    factory = _factory_call(env, provider_for, "factory")
    if mode == "custom":
        return DefaultEnvGroupBuilder(factory)
    builder = factory()
    if not all(callable(getattr(builder, name, None)) for name in ("make_envs", "compute_group_rewards")):
        raise TypeError("custom_group factory must return an EnvGroupBuilder.")
    return builder


def close_after_init_failure(cleanup: Coroutine[Any, Any, None]) -> None:
    """Run cleanup after a synchronous constructor fails, scheduling it on the active loop if present."""
    async def rollback() -> None:
        """Preserve the original initialization error if cleanup also fails."""
        try:
            await cleanup
        except Exception:
            logging.getLogger(__name__).exception("Error rolling back environment initialization")

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(rollback())
    else:
        job = loop.create_task(rollback())
        _PENDING_CLEANUP.add(job)
        job.add_done_callback(_PENDING_CLEANUP.discard)


def build_env_registry_from_lego_config(
    lego_cfg: Any, *, registry: EnvRegistry | None = None
) -> tuple[EnvRegistry, str | None]:
    """Return the registry and explicit fallback domain for a lego_cfg mapping or Hydra node.

    A plural-only environment map requires an exact domain match.

    Pass an empty registry to own resources even if a later domain raises
    ValueError during construction. Otherwise create one. Call registry.aclose()
    to close configured builders and injected providers.
    """
    if lego_cfg is not None:
        unknown = config_dict(lego_cfg, "lego_rl").keys() - _TOP_KEYS
        if unknown:
            raise ValueError(f"Unknown lego_rl settings: {sorted(unknown)}")
        provenance = config_dict(cfg_get(lego_cfg, "provenance", {}), "lego_rl.provenance")
        unknown = provenance.keys() - _PROVENANCE_KEYS
        if unknown:
            raise ValueError(f"Unknown lego_rl.provenance settings: {sorted(unknown)}")
    entries = environment_entries(lego_cfg)
    if not entries:
        raise ValueError(
            "config.lego_rl must configure at least one environment under "
            "`lego_rl.environment` or `lego_rl.environments`."
        )
    owned = registry is None
    if registry is None:
        registry = EnvRegistry()
    shared: dict[str, SandboxProvider] = {}

    def provider_for(env: Any, key: str) -> SandboxProvider | None:
        """Use env's explicit key privately or lazily share the corresponding top-level provider."""
        settings = cfg_get(env, key)
        inherited = settings is None
        if inherited:
            if key in shared:
                return shared[key]
            settings = cfg_get(lego_cfg, key)
        if settings is None:
            return None
        provider = build_sandbox_provider(settings)
        if hasattr(provider, "aclose"):
            registry.register_cleanup(provider.aclose)
        if inherited:
            shared[key] = provider
        return provider

    for domain, env in entries.items():
        try:
            builder = _build_group_builder(env, provider_for)
            if hasattr(builder, "aclose"):
                registry.register_cleanup(builder.aclose)
            registry.register_group_builder(domain, lambda b=builder: b)
        except Exception as exc:
            if owned:
                close_after_init_failure(registry.aclose())
            raise ValueError(f"Invalid environment {domain!r}: {exc}") from exc
    return registry, next(iter(entries)) if cfg_get(lego_cfg, "environment") is not None else None
