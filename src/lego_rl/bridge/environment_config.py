"""Assemble configured environments for training, offline evaluation and preflight."""

from __future__ import annotations

import inspect
import math
from functools import partial
from typing import Any
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from lego_rl._config import cfg_get, config_dict, import_symbol
from lego_rl.bridge.harness_runner import HarnessEnvironment
from lego_rl.env.protocol import DefaultEnvGroupBuilder, EnvGroupBuilder
from lego_rl.env.registry import EnvRegistry
from lego_rl.env.server import RemoteEnvGroupBuilder
from lego_rl.sandbox.code_pool import StatelessCodePoolProvider
from lego_rl.sandbox.harbor import HarborSandboxProvider
from lego_rl.sandbox.k8s import K8sSandboxProvider
from lego_rl.sandbox.spi import LocalSubprocessSandboxProvider, SandboxProvider
from lego_rl.sandbox.warm_pool import WarmPoolSandboxProvider

_BOOL = TypeAdapter(bool)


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


def _endpoint(cfg: Any) -> str:
    """Return the HTTP(S) endpoint from cfg, rejecting absent or relative URLs."""
    value = cfg_get(cfg, "endpoint")
    url = urlsplit(value) if isinstance(value, str) else None
    if not url or url.scheme not in {"http", "https"} or not url.hostname:
        raise ValueError("endpoint must be an absolute HTTP(S) URL.")
    return value


def _seconds(cfg: Any, key: str, default: float) -> float:
    """Read key from cfg in seconds, using default and rejecting nonpositive or infinite values."""
    seconds = float(cfg_get(cfg, key, default))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{key} must be finite and positive.")
    return seconds


def _build_sandbox_provider(sandbox_cfg: Any) -> SandboxProvider:
    """Construct the provider declared by sandbox_cfg or raise on invalid settings."""
    sandbox_cfg = config_dict(sandbox_cfg, "sandbox")
    provider_type = cfg_get(sandbox_cfg, "provider", "local")
    if provider_type == "custom":
        target = import_symbol(cfg_get(sandbox_cfg, "factory"))
        if inspect.iscoroutinefunction(target):
            raise ValueError("sandbox.factory must be synchronous.")
        provider = target(**config_dict(cfg_get(sandbox_cfg, "kwargs", {}), "sandbox.kwargs"))
        if not isinstance(provider, SandboxProvider):
            raise TypeError("sandbox.factory must return a SandboxProvider.")
        return provider
    if "factory" in sandbox_cfg:
        raise ValueError("sandbox.factory requires provider: custom.")
    if provider_type == "local":
        return LocalSubprocessSandboxProvider(
            base_dir=cfg_get(sandbox_cfg, "base_dir", None),
            scrub_host_env=_BOOL.validate_python(cfg_get(sandbox_cfg, "scrub_host_env", True)),
        )
    if provider_type == "harbor":
        raw_max_acq = cfg_get(sandbox_cfg, "max_concurrent_acquires", None)
        raw_bkw = cfg_get(sandbox_cfg, "backend_kwargs", None)
        backend_kwargs = config_dict(raw_bkw, "backend_kwargs") if raw_bkw is not None else None
        return HarborSandboxProvider(
            backend_name=str(cfg_get(sandbox_cfg, "backend", "docker")),
            max_concurrent_acquires=int(raw_max_acq) if raw_max_acq is not None else None,
            trials_dir=cfg_get(sandbox_cfg, "trials_dir", None),
            backend_kwargs=backend_kwargs,
        )
    if provider_type == "code_pool":
        return StatelessCodePoolProvider(
            base_url=_endpoint(sandbox_cfg),
            run_endpoint=str(cfg_get(sandbox_cfg, "run_endpoint", "/run_code")),
            default_language=str(cfg_get(sandbox_cfg, "default_language", "bash")),
            timeout_s=_seconds(sandbox_cfg, "timeout_s", 30.0),
        )
    if provider_type == "warm_pool":
        return WarmPoolSandboxProvider(
            base_url=_endpoint(sandbox_cfg),
            timeout_s=_seconds(sandbox_cfg, "timeout_s", 60.0),
        )
    if provider_type == "k8s":
        raw_selector = cfg_get(sandbox_cfg, "node_selector", None)
        node_selector = (
            {str(k): str(v) for k, v in config_dict(raw_selector, "node_selector").items()}
            if raw_selector is not None
            else None
        )
        return K8sSandboxProvider(
            namespace=str(cfg_get(sandbox_cfg, "namespace", "lego-rl-sandboxes")),
            runtime_class_name=str(cfg_get(sandbox_cfg, "runtime_class_name", "gvisor")),
            node_selector=node_selector,
            in_cluster=_BOOL.validate_python(cfg_get(sandbox_cfg, "in_cluster", False)),
        )
    raise ValueError(f"Unsupported sandbox provider type: {provider_type!r}")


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
            provider = _build_sandbox_provider(settings)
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
            base_url=_endpoint(env),
            lease_ttl_s=_seconds(env, "lease_ttl_s", 600.0),
            timeout_s=_seconds(env, "timeout_s", 60.0),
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


def build_env_registry_from_lego_config(lego_cfg: Any) -> tuple[EnvRegistry, str]:
    """Return the registry and default domain for a lego_cfg mapping or Hydra node.

    Raises ValueError for invalid environment definitions. Call registry.aclose()
    after the last rollout to close configured builders and injected providers.
    """
    entries = environment_entries(lego_cfg)
    if not entries:
        raise ValueError(
            "config.lego_rl must configure at least one environment under "
            "`lego_rl.environment` or `lego_rl.environments`."
        )
    registry = EnvRegistry()
    for domain, env in entries.items():
        try:
            builder = _build_group_builder(env, lego_cfg, registry)
        except Exception as exc:
            raise ValueError(f"Invalid environment {domain!r}: {exc}") from exc
        if hasattr(builder, "aclose"):
            registry.register_cleanup(builder.aclose)
        registry.register_group_builder(domain, lambda b=builder: b)
    return registry, next(iter(entries))
