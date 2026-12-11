"""Hydra-driven default worker factory for ``LegoAgentLoopManager``.

Reads standard ``verl`` V1 config sections (``actor_rollout_ref.rollout``,
``actor_rollout_ref.model``, ``data``) together with the domain-agnostic
``lego_rl`` section to construct Ray or local ``LegoRolloutWorker`` instances.

Supports 4 universal environment wiring modes (zero hardcoded task types):
- ``custom``       : ``factory: <module.create_env>`` -> ``DefaultEnvGroupBuilder``
- ``custom_group`` : ``factory: <module.create_group_builder>`` -> ``EnvGroupBuilder``
- ``remote_http``  : ``endpoint: http://...`` -> ``RemoteEnvGroupBuilder``
- ``harness``      : ``harness: <module.create_harness>`` -> ``HarnessEnvironment``
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib
import inspect
from typing import Any
import uuid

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
from lego_rl.bridge.rollout_logger import RolloutDebugConfig, RolloutJsonlLogger
from lego_rl.env.protocol import DefaultEnvGroupBuilder, EnvGroupBuilder
from lego_rl.env.registry import EnvRegistry
from lego_rl.env.server import RemoteEnvGroupBuilder
from lego_rl.provenance.store import MemoryProvenanceStore
from lego_rl.sandbox.code_pool import StatelessCodePoolProvider
from lego_rl.sandbox.harbor import HarborSandboxProvider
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
    if ":" in fqn:
        module_path, attr_name = fqn.split(":", 1)
    else:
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
        "retry_after_first_turn": bool(_cfg_get(lego_rollout, "retry_after_first_turn", True)),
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


def _apply_rollout_overrides(
    base_cfg: RolloutConfig,
    override_cfg: Any,
    *,
    is_val: bool = False,
) -> RolloutConfig:
    """Overlay per-domain ``rollout`` overrides onto ``base_cfg``."""
    if override_cfg is None:
        return base_cfg

    updates: dict[str, Any] = {}
    int_fields = ("max_turns", "infra_error_retries", "max_prompt_tokens", "max_response_tokens", "max_staleness")
    float_fields = (
        "reset_timeout_s",
        "step_timeout_s",
        "verify_timeout_s",
        "episode_timeout_s",
        "infra_retry_backoff_s",
    )
    for key in int_fields:
        if _cfg_has(override_cfg, key):
            raw = _cfg_get(override_cfg, key, None, preserve_none=True)
            updates[key] = int(raw) if raw is not None else None
    for key in float_fields:
        if _cfg_has(override_cfg, key):
            raw = _cfg_get(override_cfg, key, None)
            if raw is not None:
                updates[key] = float(raw)
    if _cfg_has(override_cfg, "retry_after_first_turn"):
        raw_retry = _cfg_get(override_cfg, "retry_after_first_turn", None)
        if raw_retry is not None:
            updates["retry_after_first_turn"] = bool(raw_retry)

    if not is_val:
        if _cfg_has(override_cfg, "group_size"):
            updates["group_size"] = int(_cfg_get(override_cfg, "group_size"))
        if _cfg_has(override_cfg, "min_group_size"):
            raw_min = _cfg_get(override_cfg, "min_group_size", None, preserve_none=True)
            updates["min_group_size"] = int(raw_min) if raw_min is not None else None
        if _cfg_has(override_cfg, "oversample_size"):
            raw_over = _cfg_get(override_cfg, "oversample_size", None, preserve_none=True)
            updates["oversample_size"] = int(raw_over) if raw_over is not None else None
        if _cfg_has(override_cfg, "baseline_probe_count"):
            updates["baseline_probe_count"] = int(_cfg_get(override_cfg, "baseline_probe_count", 0))

        sp = dict(base_cfg.sampling_params)
        sp_changed = False
        for sp_key, cast_fn in (("temperature", float), ("top_p", float), ("top_k", int)):
            if _cfg_has(override_cfg, sp_key):
                sp[sp_key] = cast_fn(_cfg_get(override_cfg, sp_key))
                sp_changed = True
        extra_sp = _cfg_get(override_cfg, "sampling_params", None)
        if isinstance(extra_sp, Mapping) or hasattr(extra_sp, "items"):
            sp.update(dict(extra_sp.items()))
            sp_changed = True
        if sp_changed:
            updates["sampling_params"] = sp

    return base_cfg.model_copy(update=updates) if updates else base_cfg


def build_rollout_debug_config_from_verl_config(config: Any) -> RolloutDebugConfig:
    """Build ``RolloutDebugConfig`` from ``lego_rl.debug``."""
    debug_cfg = _cfg_get(_cfg_get(config, "lego_rl"), "debug")
    if debug_cfg is None:
        return RolloutDebugConfig()
    raw_dir = _cfg_get(debug_cfg, "dump_jsonl_dir", None)
    raw_file = _cfg_get(debug_cfg, "file_path", None)
    raw_max_rec = _cfg_get(debug_cfg, "max_records", None)
    return RolloutDebugConfig(
        dump_jsonl_dir=str(raw_dir) if raw_dir else None,
        file_path=str(raw_file) if raw_file else None,
        sample_rate=float(_cfg_get(debug_cfg, "sample_rate", 0.05)),
        always_log_errors=bool(_cfg_get(debug_cfg, "always_log_errors", True)),
        always_log_unsuccessful=bool(_cfg_get(debug_cfg, "always_log_unsuccessful", False)),
        include_messages=bool(_cfg_get(debug_cfg, "include_messages", True)),
        max_message_chars=int(_cfg_get(debug_cfg, "max_message_chars", 16384)),
        max_records=int(raw_max_rec) if raw_max_rec is not None else None,
    )


def build_domain_rollout_configs_from_verl_config(
    config: Any,
    base_train_cfg: RolloutConfig,
    base_val_cfg: RolloutConfig,
) -> tuple[dict[str, RolloutConfig], dict[str, RolloutConfig]]:
    """Build per-domain ``(train_configs, val_configs)`` from ``lego_rl.environments.<domain>.rollout``."""
    lego_cfg = _cfg_get(config, "lego_rl")
    multi_envs = _cfg_get(lego_cfg, "environments")
    domain_train: dict[str, RolloutConfig] = {}
    domain_val: dict[str, RolloutConfig] = {}
    if multi_envs is None or not hasattr(multi_envs, "items"):
        return domain_train, domain_val

    for domain, sub_cfg in multi_envs.items():
        dom_rollout = _cfg_get(sub_cfg, "rollout", None)
        if dom_rollout is not None:
            domain_train[str(domain)] = _apply_rollout_overrides(base_train_cfg, dom_rollout, is_val=False)
            domain_val[str(domain)] = _apply_rollout_overrides(base_val_cfg, dom_rollout, is_val=True)
    return domain_train, domain_val


def _build_sandbox_provider(sandbox_cfg: Any) -> SandboxProvider:
    provider_type = str(_cfg_get(sandbox_cfg, "provider", "local"))
    if provider_type == "local":
        return LocalSubprocessSandboxProvider(
            base_dir=_cfg_get(sandbox_cfg, "base_dir", None),
            scrub_host_env=bool(_cfg_get(sandbox_cfg, "scrub_host_env", True)),
        )
    if provider_type == "harbor":
        raw_max_acq = _cfg_get(sandbox_cfg, "max_concurrent_acquires", None)
        raw_bkw = _cfg_get(sandbox_cfg, "backend_kwargs", None)
        backend_kwargs = (
            dict(raw_bkw.items())
            if isinstance(raw_bkw, Mapping) or hasattr(raw_bkw, "items")
            else None
        )
        return HarborSandboxProvider(
            backend_name=str(_cfg_get(sandbox_cfg, "backend", "docker")),
            max_concurrent_acquires=int(raw_max_acq) if raw_max_acq is not None else None,
            trials_dir=_cfg_get(sandbox_cfg, "trials_dir", None),
            backend_kwargs=backend_kwargs,
        )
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
        raw_selector = _cfg_get(sandbox_cfg, "node_selector", None)
        node_selector = (
            {str(k): str(v) for k, v in raw_selector.items()}
            if isinstance(raw_selector, Mapping) or hasattr(raw_selector, "items")
            else None
        )
        return K8sSandboxProvider(
            namespace=str(_cfg_get(sandbox_cfg, "namespace", "lego-rl-sandboxes")),
            runtime_class_name=str(_cfg_get(sandbox_cfg, "runtime_class_name", "gvisor")),
            node_selector=node_selector,
            in_cluster=bool(_cfg_get(sandbox_cfg, "in_cluster", False)),
        )
    raise ValueError(f"Unsupported sandbox provider type: {provider_type!r}")


def _resolve_factory_sandbox_kwargs(
    target_callable: Any,
    env_cfg: Any,
    sandbox_cfg: Any,
    default_verify_sandbox_cfg: Any = None,
) -> dict[str, Any]:
    """Build kwargs for ``target_callable`` (merging ``env_cfg.kwargs`` + sandbox injection)."""
    params = inspect.signature(target_callable).parameters
    kwargs: dict[str, Any] = {}

    raw_user_kwargs = _cfg_get(env_cfg, "kwargs", None)
    if isinstance(raw_user_kwargs, Mapping) or hasattr(raw_user_kwargs, "items"):
        for k, v in raw_user_kwargs.items():
            kwargs[str(k)] = v

    if "sandbox_provider" in params and sandbox_cfg is not None:
        kwargs.setdefault("sandbox_provider", _build_sandbox_provider(sandbox_cfg))

    verify_sandbox_cfg = _cfg_get(env_cfg, "verify_sandbox", default_verify_sandbox_cfg)
    if "verify_provider" in params and "verify_provider" not in kwargs:
        if verify_sandbox_cfg is not None:
            kwargs["verify_provider"] = _build_sandbox_provider(verify_sandbox_cfg)
        elif "sandbox_provider" in kwargs:
            kwargs["verify_provider"] = kwargs["sandbox_provider"]
        elif sandbox_cfg is not None:
            kwargs["verify_provider"] = _build_sandbox_provider(sandbox_cfg)
    return kwargs


def _infer_env_type(env_cfg: Any) -> str:
    explicit = _cfg_get(env_cfg, "type", None)
    if explicit is not None:
        return str(explicit)
    if _cfg_get(env_cfg, "harness", None) is not None:
        return "harness"
    if _cfg_get(env_cfg, "endpoint", None) is not None:
        return "remote_http"
    if _cfg_get(env_cfg, "factory", None) is not None:
        return "custom"
    raise ValueError(
        "lego_rl environment config must specify 'type' ('custom' | 'custom_group' | "
        "'remote_http' | 'harness') or provide 'factory' / 'endpoint' / 'harness'."
    )


def _build_single_group_builder(
    env_cfg: Any,
    sandbox_cfg: Any,
    default_verify_sandbox_cfg: Any = None,
) -> EnvGroupBuilder:
    env_type = _infer_env_type(env_cfg)
    if env_type == "remote_http":
        return RemoteEnvGroupBuilder(
            base_url=str(_cfg_get(env_cfg, "endpoint")),
            lease_ttl_s=float(_cfg_get(env_cfg, "lease_ttl_s", 600.0)),
            timeout_s=float(_cfg_get(env_cfg, "timeout_s", 60.0)),
            use_task_id_only=bool(_cfg_get(env_cfg, "use_task_id_only", False)),
        )
    if env_type == "harness":
        harness_factory = _import_symbol(str(_cfg_get(env_cfg, "harness")))
        kwargs = _resolve_factory_sandbox_kwargs(
            harness_factory, env_cfg, sandbox_cfg, default_verify_sandbox_cfg
        )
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
        kwargs = _resolve_factory_sandbox_kwargs(factory, env_cfg, sandbox_cfg, default_verify_sandbox_cfg)
        return DefaultEnvGroupBuilder(lambda f=factory, kw=kwargs: f(**kw))
    if env_type == "custom_group":
        builder_factory = _import_symbol(str(_cfg_get(env_cfg, "factory")))
        kwargs = _resolve_factory_sandbox_kwargs(
            builder_factory, env_cfg, sandbox_cfg, default_verify_sandbox_cfg
        )
        return builder_factory(**kwargs)
    raise ValueError(
        f"Unsupported lego_rl.environment.type: {env_type!r}. "
        "Supported universal types: 'custom', 'custom_group', 'remote_http', 'harness'."
    )


def build_env_registry_from_lego_config(lego_cfg: Any) -> tuple[EnvRegistry, str | None]:
    """Construct an ``EnvRegistry`` and default domain name from ``config.lego_rl``."""
    registry = EnvRegistry()
    sandbox_cfg = _cfg_get(lego_cfg, "sandbox")
    verify_sandbox_cfg = _cfg_get(lego_cfg, "verify_sandbox")
    default_env_name: str | None = None

    single_env = _cfg_get(lego_cfg, "environment")
    if single_env is not None:
        domain = str(_cfg_get(single_env, "domain", "default"))
        builder = _build_single_group_builder(
            single_env,
            _cfg_get(single_env, "sandbox", sandbox_cfg),
            verify_sandbox_cfg,
        )
        registry.register_group_builder(domain, lambda b=builder: b)
        default_env_name = domain

    multi_envs = _cfg_get(lego_cfg, "environments")
    if multi_envs is not None:
        items = multi_envs.items() if hasattr(multi_envs, "items") else ()
        for domain, sub_cfg in items:
            builder = _build_single_group_builder(
                sub_cfg,
                _cfg_get(sub_cfg, "sandbox", sandbox_cfg),
                verify_sandbox_cfg,
            )
            registry.register_group_builder(str(domain), lambda b=builder: b, overwrite=True)
            if default_env_name is None:
                default_env_name = str(domain)

    if default_env_name is None:
        raise ValueError(
            "config.lego_rl must configure at least one environment under "
            "`lego_rl.environment` or `lego_rl.environments`."
        )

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
    domain_train_cfgs, domain_val_cfgs = build_domain_rollout_configs_from_verl_config(
        config, train_cfg, val_cfg
    )
    registry, default_env_name = build_env_registry_from_lego_config(lego_cfg)

    model_cfg = _cfg_get(_cfg_get(config, "actor_rollout_ref"), "model")
    rollout_cfg = _cfg_get(_cfg_get(config, "actor_rollout_ref"), "rollout")

    resolved_tokenizer = tokenizer
    hf_tok: Any | None = None
    verl_tool_parser = None
    fallback_tool_parser = None

    if resolved_tokenizer is None:
        from transformers import AutoConfig, AutoTokenizer  # type: ignore[import-not-found]

        model_path = str(_cfg_get(model_cfg, "path"))
        hf_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        custom_chat_template = _cfg_get(model_cfg, "custom_chat_template", None)
        if custom_chat_template is not None:
            hf_tok.chat_template = str(custom_chat_template)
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
        tok_for_parser = hf_tok
        if tok_for_parser is None and hasattr(resolved_tokenizer, "_builder"):
            tok_for_parser = getattr(resolved_tokenizer._builder, "tokenizer", None)
        if tok_for_parser is not None:
            try:
                from verl.experimental.agent_loop.tool_parser import (  # type: ignore[import-not-found]
                    ToolParser as VerlToolParser,
                )

                verl_tool_parser = VerlToolParser.get_tool_parser(str(parser_name), tok_for_parser)
            except (ImportError, ValueError):
                if str(parser_name) == "hermes":
                    fallback_tool_parser = HermesToolParser()
        elif str(parser_name) == "hermes":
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
        skip_special_tokens=fallback_tool_parser is None,
    )
    packer = TrajectoryPacker(max_response_tokens=train_cfg.max_response_tokens)
    lego_rollout = _cfg_get(lego_cfg, "rollout")
    place_step_rewards = bool(_cfg_get(lego_rollout, "place_step_rewards", False))
    debug_cfg = build_rollout_debug_config_from_verl_config(config)
    rollout_logger = RolloutJsonlLogger(debug_cfg) if debug_cfg.enabled else None
    backend = tq_backend if tq_backend is not None else VerlTransferQueueBackend()

    return LegoRolloutWorker(
        policy_client=policy_client,
        tokenizer=resolved_tokenizer,
        tq_backend=backend,
        rollout_config=train_cfg,
        val_rollout_config=val_cfg,
        domain_rollout_configs=domain_train_cfgs,
        domain_val_rollout_configs=domain_val_cfgs,
        env_registry=registry,
        default_env_name=default_env_name,
        provenance_store=prov_store,
        tool_parser=fallback_tool_parser,
        packer=packer,
        converter=VerlTrajectoryConverter(place_step_rewards=place_step_rewards),
        rollout_logger=rollout_logger,
    )


class _RayLegoRolloutWorkerImpl:
    """Module-level Ray actor target (avoids closure cloudpickle issues across nodes)."""

    def __init__(self, cfg: Any, client: Any) -> None:
        self._worker = _create_single_worker(cfg, client)

    async def generate_sequences(self, batch: Any) -> None:
        await self._worker.generate_sequences(batch)

    async def aclose(self) -> None:
        await self._worker.aclose()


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
