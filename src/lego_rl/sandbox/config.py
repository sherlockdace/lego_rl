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


def build_sandbox_provider(sandbox_cfg: Any) -> SandboxProvider:
    """Construct the provider selected by sandbox_cfg, rejecting unsupported or mixed settings."""
    sandbox_cfg = config_dict(sandbox_cfg, "sandbox")
    provider_type = sandbox_cfg.get("provider", "local")
    if provider_type not in _OPTIONS:
        hint = (
            " Use provider=k8s with runtime_class_name for gVisor or Kata."
            if provider_type in ("gvisor", "kata")
            else ""
        )
        raise ValueError(f"Unsupported sandbox provider {provider_type!r}. Choose from {sorted(_OPTIONS)}.{hint}")
    unknown = sandbox_cfg.keys() - _OPTIONS[provider_type] - {"provider"}
    if unknown:
        raise ValueError(f"Unsupported sandbox settings for {provider_type!r}: {sorted(unknown)}")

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
        name = sandbox_cfg.get("runtime_class_name", "gvisor")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("runtime_class_name must name a Kubernetes RuntimeClass.")
        raw_selector = cfg_get(sandbox_cfg, "node_selector", None)
        node_selector = (
            {str(k): str(v) for k, v in config_dict(raw_selector, "node_selector").items()}
            if raw_selector is not None
            else None
        )
        return K8sSandboxProvider(
            namespace=str(cfg_get(sandbox_cfg, "namespace", "lego-rl-sandboxes")),
            runtime_class_name=name,
            node_selector=node_selector,
            in_cluster=_BOOL.validate_python(cfg_get(sandbox_cfg, "in_cluster", False)),
        )
    raise ValueError(f"Unsupported sandbox provider type: {provider_type!r}")
