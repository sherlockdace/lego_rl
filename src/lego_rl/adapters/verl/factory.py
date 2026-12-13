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

import asyncio
import uuid
from collections.abc import Mapping
from typing import Any

from lego_rl._config import cfg_get
from lego_rl.adapters.verl.converter import VerlTrajectoryConverter
from lego_rl.adapters.verl.llm_client import (
    VerlContinuousTokenBuilder,
    VerlPolicyClient,
)
from lego_rl.adapters.verl.manager import (
    LegoRolloutWorker,
    prompt_dict_to_task_spec,
)
from lego_rl.adapters.verl.rollout_config import (
    build_domain_rollout_configs_from_verl_config,
    build_rollout_configs_from_verl_config,
    build_rollout_debug_config_from_verl_config,
    provenance_ttl,
    worker_count,
)
from lego_rl.adapters.verl.tq_backend import (
    TransferQueueBackend,
    VerlTransferQueueBackend,
)
from lego_rl.bridge.environment_config import (
    build_env_registry_from_lego_config,
    close_after_init_failure,
    configured_task_converter,
)
from lego_rl.bridge.packer import TrajectoryPacker
from lego_rl.bridge.policy_client import HermesToolParser
from lego_rl.bridge.rollout_logger import RolloutJsonlLogger
from lego_rl.provenance.store import MemoryProvenanceStore


def _create_single_worker(
    config: Any,
    llm_client: Any,
    *,
    tq_backend: TransferQueueBackend | None = None,
    tokenizer: Any | None = None,
) -> LegoRolloutWorker:
    """Build one worker from config and llm_client, optionally using injected tq_backend and tokenizer.

    Returns a worker owning its configured environment registry. Call aclose after use.
    """
    lego_cfg = cfg_get(config, "lego_rl")
    train_cfg, val_cfg = build_rollout_configs_from_verl_config(config)
    domain_train_cfgs, domain_val_cfgs = build_domain_rollout_configs_from_verl_config(
        config, train_cfg, val_cfg
    )
    ttl_s = provenance_ttl(config)
    task_converter = configured_task_converter(lego_cfg) or prompt_dict_to_task_spec

    model_cfg = cfg_get(cfg_get(config, "actor_rollout_ref"), "model")
    rollout_cfg = cfg_get(cfg_get(config, "actor_rollout_ref"), "rollout")

    resolved_tokenizer = tokenizer
    hf_tok: Any | None = None
    verl_tool_parser = None
    fallback_tool_parser = None

    if resolved_tokenizer is None:
        from transformers import AutoConfig, AutoTokenizer  # type: ignore[import-not-found]

        model_path = str(cfg_get(model_cfg, "path"))
        hf_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        custom_chat_template = cfg_get(model_cfg, "custom_chat_template", None)
        if custom_chat_template is not None:
            hf_tok.chat_template = str(custom_chat_template)
        hf_model_type = cfg_get(model_cfg, "model_type", None)
        if hf_model_type is None:
            try:
                hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
                hf_model_type = getattr(hf_cfg, "model_type", None)
            except Exception:
                hf_model_type = None
        data_cfg = cfg_get(config, "data")
        chat_template_kwargs = cfg_get(data_cfg, "apply_chat_template_kwargs", None)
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

    parser_name = cfg_get(
        lego_cfg, "tool_parser", cfg_get(cfg_get(rollout_cfg, "multi_turn"), "format"), preserve_none=True
    )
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

    prov_store = MemoryProvenanceStore(default_ttl_s=ttl_s) if train_cfg.record_stability_info else None
    policy_client = VerlPolicyClient(
        llm_client,
        resolved_tokenizer,
        verl_tool_parser=verl_tool_parser,
        provenance_store=prov_store,
        skip_special_tokens=fallback_tool_parser is None,
    )
    packer = TrajectoryPacker(max_response_tokens=train_cfg.max_response_tokens)
    lego_rollout = cfg_get(lego_cfg, "rollout")
    place_step_rewards = bool(cfg_get(lego_rollout, "place_step_rewards", False))
    debug_cfg = build_rollout_debug_config_from_verl_config(config)
    rollout_logger = RolloutJsonlLogger(debug_cfg) if debug_cfg.enabled else None
    backend = tq_backend if tq_backend is not None else VerlTransferQueueBackend()

    registry, default_env_name = build_env_registry_from_lego_config(lego_cfg)
    try:
        return LegoRolloutWorker(
            policy_client=policy_client,
            task_spec_converter=task_converter,
            tokenizer=resolved_tokenizer,
            tq_backend=backend,
            rollout_config=train_cfg,
            val_rollout_config=val_cfg,
            domain_rollout_configs=domain_train_cfgs,
            domain_val_rollout_configs=domain_val_cfgs,
            env_registry=registry,
            owns_env_registry=True,
            default_env_name=default_env_name,
            provenance_store=prov_store,
            tool_parser=fallback_tool_parser,
            packer=packer,
            converter=VerlTrajectoryConverter(place_step_rewards=place_step_rewards),
            rollout_logger=rollout_logger,
        )
    except BaseException:
        close_after_init_failure(registry.aclose())
        raise


class _RayLegoRolloutWorkerImpl:
    """Module-level Ray actor target (avoids closure cloudpickle issues across nodes)."""

    async def __init__(self, cfg: Any, client: Any) -> None:
        """Connect to the queue and build the actor's worker from cfg and the model client."""
        # TransferQueue's synchronous startup waits on ray.get for controller configuration.
        backend = await asyncio.to_thread(VerlTransferQueueBackend)
        self._worker = _create_single_worker(cfg, client, tq_backend=backend)

    async def generate_sequences(self, batch: Any) -> None:
        await self._worker.generate_sequences(batch)

    async def wait_all(self) -> None:
        """Drain rollout groups that have already been dispatched to this actor."""
        await self._worker.wait_all()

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
    """Return workers for config and llm_client, using Ray when initialized unless use_ray is set.

    Local workers may share an injected tq_backend and tokenizer for CPU evaluation.
    """
    num_workers = worker_count(config)

    if use_ray is None:
        try:
            import ray  # type: ignore[import-not-found]

            use_ray = bool(ray.is_initialized())
        except ImportError:
            use_ray = False

    if not use_ray:
        local_workers = []
        try:
            for _ in range(num_workers):
                local_workers.append(_create_single_worker(config, llm_client, tq_backend=tq_backend, tokenizer=tokenizer))
        except BaseException:
            for worker in local_workers:
                close_after_init_failure(worker.aclose())
            raise
        return local_workers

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
