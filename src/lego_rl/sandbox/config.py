"""Build a sandbox from the same settings in a local environment or a broker."""

from __future__ import annotations

import inspect
from typing import Any

from pydantic import TypeAdapter

from lego_rl._config import (
    cfg_get,
    config_dict,
    http_endpoint,
    import_symbol,
    positive_seconds,
)
from lego_rl.sandbox.code_pool import StatelessCodePoolProvider
from lego_rl.sandbox.harbor import HarborSandboxProvider
from lego_rl.sandbox.k8s import K8sSandboxProvider
from lego_rl.sandbox.spi import LocalSubprocessSandboxProvider, SandboxProvider
from lego_rl.sandbox.warm_pool import WarmPoolSandboxProvider

_BOOL = TypeAdapter(bool)
_OPTIONS = {
    "local": {"base_dir", "scrub_host_env"},
    "custom": {"factory", "kwargs"},
    "harbor": {"backend", "max_concurrent_acquires", "backend_kwargs", "trials_dir"},
    "code_pool": {"endpoint", "run_endpoint", "default_language", "timeout_s"},
    "warm_pool": {"endpoint", "timeout_s"},
    "k8s": {"namespace", "runtime_class_name", "node_selector", "in_cluster"},
}


def validate_sandbox_config(settings: Any) -> dict[str, Any]:
    """Return a copy of settings, rejecting mixed provider options without opening any clients."""
    cfg = config_dict(settings, "sandbox")
    kind = cfg.get("provider", "local")
    if kind not in _OPTIONS:
        hint = (
            " Use provider=k8s with runtime_class_name for gVisor or Kata." if kind in ("gvisor", "kata") else ""
        )
        raise ValueError(f"Unsupported sandbox provider {kind!r}. Choose from {sorted(_OPTIONS)}.{hint}")
    unknown = cfg.keys() - _OPTIONS[kind] - {"provider"}
    if unknown:
        raise ValueError(f"Unsupported sandbox settings for {kind!r}: {sorted(unknown)}")
    if kind in ("code_pool", "warm_pool"):
        http_endpoint(cfg)
    if kind == "k8s":
        name = cfg.get("runtime_class_name", "gvisor")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("runtime_class_name must name a Kubernetes RuntimeClass.")
    return cfg


def build_sandbox_provider(sandbox_cfg: Any) -> SandboxProvider:
    """Construct the provider declared by sandbox_cfg or raise on invalid settings."""
    sandbox_cfg = validate_sandbox_config(sandbox_cfg)
    provider_type = cfg_get(sandbox_cfg, "provider", "local")
    if provider_type == "custom":
        target = import_symbol(cfg_get(sandbox_cfg, "factory"))
        if inspect.iscoroutinefunction(target):
            raise ValueError("sandbox.factory must be synchronous.")
        provider = target(**config_dict(cfg_get(sandbox_cfg, "kwargs", {}), "sandbox.kwargs"))
        if not isinstance(provider, SandboxProvider):
            raise TypeError("sandbox.factory must return a SandboxProvider.")
        return provider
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
            base_url=http_endpoint(sandbox_cfg),
            run_endpoint=str(cfg_get(sandbox_cfg, "run_endpoint", "/run_code")),
            default_language=str(cfg_get(sandbox_cfg, "default_language", "bash")),
            timeout_s=positive_seconds(sandbox_cfg, "timeout_s", 30.0),
        )
    if provider_type == "warm_pool":
        return WarmPoolSandboxProvider(
            base_url=http_endpoint(sandbox_cfg),
            timeout_s=positive_seconds(sandbox_cfg, "timeout_s", 60.0),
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
