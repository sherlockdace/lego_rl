"""Hydra-driven default worker factory for ``LegoAgentLoopManager``.

Reads standard ``verl`` V1 config sections (``actor_rollout_ref.rollout``,
``actor_rollout_ref.model``) together with the optional ``lego_rl`` section to
construct either production Ray ``LegoRolloutWorker`` actors or pure-CPU local
workers for unit/integration tests.
"""

from __future__ import annotations

import importlib
import inspect
import uuid
from collections.abc import Mapping
from typing import Any

from lego_rl.adapters.verl.converter import VerlTrajectoryConverter
from lego_rl.adapters.verl.llm_client import VerlContinuousTokenBuilder, VerlPolicyClient
from lego_rl.adapters.verl.manager import (
    LegoRolloutWorker,
    TransferQueueBackend,
    VerlTransferQueueBackend,
)
from lego_rl.bridge.coordinator import RolloutConfig
from lego_rl.bridge.harness_runner import HarnessEnvironment
from lego_rl.bridge.packer import TrajectoryPacker
from lego_rl.bridge.policy_client import HermesToolParser
from lego_rl.env.examples import CalculatorMathEnv
from lego_rl.env.protocol import DefaultEnvGroupBuilder, EnvGroupBuilder
from lego_rl.env.registry import EnvRegistry
from lego_rl.env.server import RemoteEnvGroupBuilder
from lego_rl.provenance.store import MemoryProvenanceStore
from lego_rl.sandbox.clean_room import CleanRoomCodingEnvironment
from lego_rl.sandbox.code_pool import StatelessCodePoolProvider
from lego_rl.sandbox.harbor import HarborSandboxProvider, HarborTaskEnvironment
from lego_rl.sandbox.k8s import K8sSandboxProvider
from lego_rl.sandbox.spi import LocalSubprocessSandboxProvider, SandboxProvider
from lego_rl.sandbox.warm_pool import WarmPoolSandboxProvider


_MISSING = object()


def _cfg_has(obj: Any, key: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, Mapping):
        return key in obj
    if hasattr(obj, "__contains__"):
        try:
            return key in obj
        except TypeError:
            pass
    return hasattr(obj, key)


def _cfg_get(obj: Any, key: str, default: Any = None, *, preserve_none: bool = False) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        val = obj.get(key, _MISSING)
    elif hasattr(obj, "get"):
        try:
            val = obj.get(key, _MISSING)
        except TypeError:
            val = getattr(obj, key, _MISSING)
    else:
        val = getattr(obj, key, _MISSING)
    if val is _MISSING:
        return default
    if val is None and not preserve_none:
        return default
    return val


def _import_symbol(fqn: str) -> Any:
    module_path, attr_name = fqn.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), attr_name)


def build_rollout_configs_from_verl_config(config: Any) -> tuple[RolloutConfig, RolloutConfig]:
    """Derive ``(train_rollout_config, val_rollout_config)`` from a ``verl`` config."""
    rollout = _cfg_get(_cfg_get(config, "actor_rollout_ref"), "rollout")
    data_cfg = _cfg_get(config, "data")
    val_kwargs = _cfg_get(rollout, "val_kwargs")
    lego_rollout = _cfg_get(_cfg_get(config, "lego_rl"), "rollout")
    lego_prov = _cfg_get(_cfg_get(config, "lego_rl"), "provenance")

    train_n = int(_cfg_get(lego_rollout, "group_size", _cfg_get(rollout, "n", 1)))
    min_group_size = _cfg_get(lego_rollout, "min_group_size", None)
    oversample_size = _cfg_get(lego_rollout, "oversample_size", None)

    train_sampling = {
        "temperature": float(_cfg_get(rollout, "temperature", 1.0)),
        "top_p": float(_cfg_get(rollout, "top_p", 1.0)),
        "top_k": int(_cfg_get(rollout, "top_k", -1)),
        "logprobs": bool(_cfg_get(rollout, "calculate_log_probs", True)),
    }
    topk_lp = _cfg_get(rollout, "topk_log_probs", None)
    if topk_lp:
        train_sampling["topk_log_probs"] = int(topk_lp)

    raw_prompt_len = _cfg_get(rollout, "prompt_length", _cfg_get(data_cfg, "max_prompt_length", None))
    raw_resp_len = _cfg_get(rollout, "response_length", _cfg_get(data_cfg, "max_response_length", None))
    raw_trunc = str(_cfg_get(data_cfg, "truncation", "left"))
    prompt_truncation = raw_trunc if raw_trunc in ("left", "right", "error") else "left"

    common_kwargs: dict[str, Any] = {
        "max_turns": int(_cfg_get(lego_rollout, "max_turns", 16)),
        "reset_timeout_s": float(_cfg_get(lego_rollout, "reset_timeout_s", 60.0)),
        "step_timeout_s": float(_cfg_get(lego_rollout, "step_timeout_s", 30.0)),
        "verify_timeout_s": float(_cfg_get(lego_rollout, "verify_timeout_s", 120.0)),
        "episode_timeout_s": float(_cfg_get(lego_rollout, "episode_timeout_s", 300.0)),
        "infra_error_retries": int(_cfg_get(lego_rollout, "infra_error_retries", 2)),
        "infra_retry_backoff_s": float(_cfg_get(lego_rollout, "infra_retry_backoff_s", 0.5)),
        "max_staleness": _cfg_get(lego_rollout, "max_staleness", None),
        "record_rollout_logprobs": bool(_cfg_get(lego_prov, "record_rollout_logprobs", True)),
        "record_sampling_logprobs": bool(_cfg_get(lego_prov, "record_sampling_logprobs", True)),
        "record_stability_info": bool(_cfg_get(lego_prov, "record_stability_info", False)),
        "max_prompt_tokens": int(raw_prompt_len) if raw_prompt_len else None,
        "max_response_tokens": int(raw_resp_len) if raw_resp_len else None,
        "prompt_truncation": prompt_truncation,
    }

    train_cfg = RolloutConfig(
        group_size=train_n,
        min_group_size=int(min_group_size) if min_group_size is not None else None,
        oversample_size=int(oversample_size) if oversample_size is not None else None,
        baseline_probe_count=int(_cfg_get(lego_rollout, "baseline_probe_count", 0)),
        sampling_params=train_sampling,
        **common_kwargs,
    )

    val_n = int(_cfg_get(val_kwargs, "n", 1))
    val_sampling = {
        "temperature": float(_cfg_get(val_kwargs, "temperature", 0.0)),
        "top_p": float(_cfg_get(val_kwargs, "top_p", 1.0)),
        "top_k": int(_cfg_get(val_kwargs, "top_k", -1)),
        "logprobs": False,
    }
    val_cfg = RolloutConfig(
        group_size=val_n,
        min_group_size=val_n,
        sampling_params=val_sampling,
        **{
            **common_kwargs,
            "record_rollout_logprobs": False,
            "record_sampling_logprobs": False,
            "record_stability_info": False,
        },
    )
    return train_cfg, val_cfg


def _build_sandbox_provider(sandbox_cfg: Any) -> SandboxProvider:
    provider_type = str(_cfg_get(sandbox_cfg, "provider", "local"))
    if provider_type == "local":
        return LocalSubprocessSandboxProvider(base_dir=_cfg_get(sandbox_cfg, "base_dir", None))
    if provider_type == "harbor":
        return HarborSandboxProvider(backend_name=str(_cfg_get(sandbox_cfg, "backend", "docker")))
    if provider_type == "code_pool":
        return StatelessCodePoolProvider(
            base_url=str(_cfg_get(sandbox_cfg, "endpoint")),
            run_endpoint=str(_cfg_get(sandbox_cfg, "run_endpoint", "/run_code")),
            default_language=str(_cfg_get(sandbox_cfg, "default_language", "bash")),
            timeout_s=float(_cfg_get(sandbox_cfg, "timeout_s", 30.0)),
        )
    if provider_type == "warm_pool":
        return WarmPoolSandboxProvider(
            base_url=str(_cfg_get(sandbox_cfg, "endpoint")),
            timeout_s=float(_cfg_get(sandbox_cfg, "timeout_s", 60.0)),
        )
    if provider_type == "k8s":
        return K8sSandboxProvider(
            namespace=str(_cfg_get(sandbox_cfg, "namespace", "lego-rl-sandboxes")),
            runtime_class_name=str(_cfg_get(sandbox_cfg, "runtime_class_name", "gvisor")),
            in_cluster=bool(_cfg_get(sandbox_cfg, "in_cluster", False)),
        )
    raise ValueError(f"Unsupported sandbox provider type: {provider_type!r}")


def _build_single_group_builder(env_cfg: Any, sandbox_cfg: Any) -> EnvGroupBuilder:
    env_type = str(_cfg_get(env_cfg, "type", "calculator_math"))
    if env_type == "calculator_math":
        return DefaultEnvGroupBuilder(CalculatorMathEnv)
    if env_type == "remote_http":
        return RemoteEnvGroupBuilder(
            base_url=str(_cfg_get(env_cfg, "endpoint")),
            lease_ttl_s=float(_cfg_get(env_cfg, "lease_ttl_s", 600.0)),
            timeout_s=float(_cfg_get(env_cfg, "timeout_s", 60.0)),
            use_task_id_only=bool(_cfg_get(env_cfg, "use_task_id_only", False)),
        )
    if env_type == "harbor_task":
        provider = _build_sandbox_provider(sandbox_cfg)
        exec_timeout_s = float(_cfg_get(env_cfg, "exec_timeout_s", 30.0))
        verify_timeout_s = float(_cfg_get(env_cfg, "verify_timeout_s", 120.0))
        return DefaultEnvGroupBuilder(
            lambda: HarborTaskEnvironment(
                provider,
                exec_timeout_s=exec_timeout_s,
                verify_timeout_s=verify_timeout_s,
            )
        )
    if env_type == "clean_room_coding":
        provider = _build_sandbox_provider(sandbox_cfg)
        verify_sandbox_cfg = _cfg_get(env_cfg, "verify_sandbox", None)
        verify_provider = (
            _build_sandbox_provider(verify_sandbox_cfg) if verify_sandbox_cfg is not None else provider
        )
        exec_timeout_s = float(_cfg_get(env_cfg, "exec_timeout_s", 30.0))
        return DefaultEnvGroupBuilder(
            lambda: CleanRoomCodingEnvironment(
                provider,
                verify_provider=verify_provider,
                exec_timeout_s=exec_timeout_s,
            )
        )
    if env_type == "harness":
        harness_factory = _import_symbol(str(_cfg_get(env_cfg, "harness")))
        params = inspect.signature(harness_factory).parameters
        kwargs: dict[str, Any] = {}
        if sandbox_cfg is not None and "sandbox_provider" in params:
            kwargs["sandbox_provider"] = _build_sandbox_provider(sandbox_cfg)
        verify_sandbox_cfg = _cfg_get(env_cfg, "verify_sandbox", None)
        if "verify_provider" in params:
            if verify_sandbox_cfg is not None:
                kwargs["verify_provider"] = _build_sandbox_provider(verify_sandbox_cfg)
            elif "sandbox_provider" in kwargs:
                kwargs["verify_provider"] = kwargs["sandbox_provider"]
        enforce_sp = bool(_cfg_get(env_cfg, "enforce_sampling_params", True))
        use_tcp = bool(_cfg_get(env_cfg, "use_tcp_server", True))
        proxy_host = str(_cfg_get(env_cfg, "proxy_host", "127.0.0.1"))
        proxy_port = int(_cfg_get(env_cfg, "proxy_port", 0))
        model_name = str(_cfg_get(env_cfg, "model_name", "lego-rl-policy"))
        return DefaultEnvGroupBuilder(
            lambda f=harness_factory, kw=kwargs: HarnessEnvironment(
                f(**kw),
                enforce_sampling_params=enforce_sp,
                use_tcp_server=use_tcp,
                proxy_host=proxy_host,
                proxy_port=proxy_port,
                model_name=model_name,
            )
        )
    if env_type == "custom":
        factory = _import_symbol(str(_cfg_get(env_cfg, "factory")))
        if sandbox_cfg is not None and "sandbox_provider" in inspect.signature(factory).parameters:
            provider = _build_sandbox_provider(sandbox_cfg)
            return DefaultEnvGroupBuilder(lambda f=factory, p=provider: f(sandbox_provider=p))
        return DefaultEnvGroupBuilder(factory)
    if env_type == "custom_group":
        builder_factory = _import_symbol(str(_cfg_get(env_cfg, "factory")))
        if sandbox_cfg is not None and "sandbox_provider" in inspect.signature(builder_factory).parameters:
            provider = _build_sandbox_provider(sandbox_cfg)
            return builder_factory(sandbox_provider=provider)
        return builder_factory()
    raise ValueError(f"Unsupported lego_rl.environment.type: {env_type!r}")


def build_env_registry_from_lego_config(lego_cfg: Any) -> tuple[EnvRegistry, str | None]:
    """Construct an ``EnvRegistry`` and default domain name from ``config.lego_rl``."""
    registry = EnvRegistry()
    sandbox_cfg = _cfg_get(lego_cfg, "sandbox")
    default_env_name: str | None = None

    single_env = _cfg_get(lego_cfg, "environment")
    if single_env is not None:
        domain = str(_cfg_get(single_env, "domain", "default"))
        builder = _build_single_group_builder(single_env, sandbox_cfg)
        registry.register_group_builder(domain, lambda b=builder: b)
        default_env_name = domain

    multi_envs = _cfg_get(lego_cfg, "environments")
    if multi_envs is not None:
        items = multi_envs.items() if hasattr(multi_envs, "items") else ()
        for domain, sub_cfg in items:
            builder = _build_single_group_builder(sub_cfg, _cfg_get(sub_cfg, "sandbox", sandbox_cfg))
            registry.register_group_builder(str(domain), lambda b=builder: b, overwrite=True)
            if default_env_name is None:
                default_env_name = str(domain)

    if default_env_name is None:
        registry.register_env("default", CalculatorMathEnv)
        default_env_name = "default"

    return registry, default_env_name


def _create_single_worker(
    config: Any,
    llm_client: Any,
    *,
    tq_backend: TransferQueueBackend | None = None,
    tokenizer: Any | None = None,
) -> LegoRolloutWorker:
    lego_cfg = _cfg_get(config, "lego_rl")
    train_cfg, val_cfg = build_rollout_configs_from_verl_config(config)
    registry, default_env_name = build_env_registry_from_lego_config(lego_cfg)

    model_cfg = _cfg_get(_cfg_get(config, "actor_rollout_ref"), "model")
    rollout_cfg = _cfg_get(_cfg_get(config, "actor_rollout_ref"), "rollout")

    resolved_tokenizer = tokenizer
    verl_tool_parser = None
    fallback_tool_parser = None

    if resolved_tokenizer is None:
        from transformers import AutoConfig, AutoTokenizer  # type: ignore[import-not-found]

        model_path = str(_cfg_get(model_cfg, "path"))
        hf_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        hf_model_type = _cfg_get(model_cfg, "model_type", None)
        if hf_model_type is None:
            try:
                hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
                hf_model_type = getattr(hf_cfg, "model_type", None)
            except Exception:
                hf_model_type = None
        data_cfg = _cfg_get(config, "data")
        chat_template_kwargs = _cfg_get(data_cfg, "apply_chat_template_kwargs", None)
        resolved_chat_kwargs = (
            dict(chat_template_kwargs.items())
            if isinstance(chat_template_kwargs, Mapping) or hasattr(chat_template_kwargs, "items")
            else None
        )
        resolved_tokenizer = VerlContinuousTokenBuilder.from_tokenizer(
            hf_tok,
            hf_model_type=str(hf_model_type) if hf_model_type is not None else None,
            chat_template_kwargs=resolved_chat_kwargs,
        )
        if _cfg_has(lego_cfg, "tool_parser"):
            parser_name = _cfg_get(lego_cfg, "tool_parser", None, preserve_none=True)
        else:
            parser_name = _cfg_get(_cfg_get(rollout_cfg, "multi_turn"), "format")
        if parser_name:
            try:
                from verl.experimental.agent_loop.tool_parser import (  # type: ignore[import-not-found]
                    ToolParser as VerlToolParser,
                )

                verl_tool_parser = VerlToolParser.get_tool_parser(str(parser_name), hf_tok)
            except (ImportError, ValueError):
                if str(parser_name) == "hermes":
                    fallback_tool_parser = HermesToolParser()

    prov_cfg = _cfg_get(lego_cfg, "provenance")
    prov_store = (
        MemoryProvenanceStore(default_ttl_s=float(_cfg_get(prov_cfg, "ttl_s", 1800.0)))
        if train_cfg.record_stability_info
        else None
    )
    policy_client = VerlPolicyClient(
        llm_client,
        resolved_tokenizer,
        verl_tool_parser=verl_tool_parser,
        provenance_store=prov_store,
        # Preserve special tokens only when a text-based fallback tool parser (e.g. Hermes)
        # needs tags like <tool_call>; otherwise strip trailing EOS/im_end tokens cleanly.
        skip_special_tokens=fallback_tool_parser is None,
    )
    max_resp = _cfg_get(rollout_cfg, "response_length", None)
    packer = TrajectoryPacker(max_response_tokens=int(max_resp) if max_resp else None)
    backend = tq_backend if tq_backend is not None else VerlTransferQueueBackend()

    return LegoRolloutWorker(
        policy_client=policy_client,
        tokenizer=resolved_tokenizer,
        tq_backend=backend,
        rollout_config=train_cfg,
        val_rollout_config=val_cfg,
        env_registry=registry,
        default_env_name=default_env_name,
        provenance_store=prov_store,
        tool_parser=fallback_tool_parser,
        packer=packer,
        converter=VerlTrajectoryConverter(),
    )


class _RayLegoRolloutWorkerImpl:
    """Module-level Ray actor target (avoids closure cloudpickle issues across nodes)."""

    def __init__(self, cfg: Any, client: Any) -> None:
        self._worker = _create_single_worker(cfg, client)

    async def generate_sequences(self, batch: Any) -> None:
        await self._worker.generate_sequences(batch)


_RAY_WORKER_ACTOR_CLS: Any | None = None


def _get_ray_worker_actor_cls() -> Any:
    global _RAY_WORKER_ACTOR_CLS
    if _RAY_WORKER_ACTOR_CLS is None:
        import ray  # type: ignore[import-not-found]

        _RAY_WORKER_ACTOR_CLS = ray.remote(_RayLegoRolloutWorkerImpl)
    return _RAY_WORKER_ACTOR_CLS


def create_verl_workers(
    config: Any,
    llm_client: Any,
    *,
    use_ray: bool | None = None,
    tq_backend: TransferQueueBackend | None = None,
    tokenizer: Any | None = None,
) -> list[Any]:
    """Default ``worker_factory`` creating Ray or local ``LegoRolloutWorker`` instances."""
    rollout_cfg = _cfg_get(_cfg_get(config, "actor_rollout_ref"), "rollout")
    agent_cfg = _cfg_get(rollout_cfg, "agent")
    num_workers = int(_cfg_get(agent_cfg, "num_workers", 1))

    if use_ray is None:
        try:
            import ray  # type: ignore[import-not-found]

            use_ray = bool(ray.is_initialized())
        except ImportError:
            use_ray = False

    if not use_ray:
        return [
            _create_single_worker(config, llm_client, tq_backend=tq_backend, tokenizer=tokenizer)
            for _ in range(num_workers)
        ]

    import ray  # type: ignore[import-not-found]

    ray_worker_cls = _get_ray_worker_actor_cls()
    node_ids = [
        node["NodeID"]
        for node in ray.nodes()
        if node.get("Alive") and node.get("Resources", {}).get("CPU", 0) > 0
    ]
    workers = []
    for i in range(num_workers):
        opts: dict[str, Any] = {"name": f"lego_rollout_worker_{i}_{uuid.uuid4().hex[:8]}"}
        if node_ids:
            opts["scheduling_strategy"] = ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node_ids[i % len(node_ids)],
                soft=True,
            )
        workers.append(ray_worker_cls.options(**opts).remote(config, llm_client))
    return workers
