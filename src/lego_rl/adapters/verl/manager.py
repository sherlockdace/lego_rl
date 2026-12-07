"""Zero-fork ``verl`` V1 ``LegoAgentLoopManager`` and ``LegoRolloutWorker``.

Plugs into ``verl`` V1 via ``actor_rollout_ref.rollout.agent.agent_loop_manager_class``,
driving ``GroupRolloutCoordinator`` with full prompt-group visibility (Partial-Group
Fallback, ``INFRA_ERROR`` exclusion, multi-domain routing, and ``tq_schema`` output).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from lego_rl.adapters.verl.converter import (
    PROMPT_FAILURE,
    PROMPT_FINISHED,
    PROMPT_RUNNING,
    SESSION_FINISHED,
    VerlTrajectoryConverter,
    prompt_status_tag,
    session_key,
    session_tag,
    trajectory_key,
)
from lego_rl.bridge.coordinator import GroupRolloutCoordinator, RolloutConfig
from lego_rl.bridge.packer import TrajectoryPacker
from lego_rl.bridge.policy_client import AbstractPolicyClient, ToolParser
from lego_rl.bridge.token_builder import ConversationTokenBuilder, TokenizerProtocol
from lego_rl.env.protocol import EnvGroupBuilder, TaskSpec
from lego_rl.env.registry import EnvRegistry
from lego_rl.provenance.store import ProvenanceStore

logger = logging.getLogger(__name__)


class TransferQueueBackend(Protocol):
    """Minimal async TransferQueue client interface matching ``transfer_queue``."""

    async def async_kv_put(
        self,
        *,
        key: str,
        partition_id: str,
        tag: dict[str, Any],
        fields: Any | None = None,
    ) -> None: ...

    async def async_kv_batch_put(
        self,
        *,
        keys: list[str],
        fields: list[dict[str, Any]],
        tags: list[dict[str, Any]],
        partition_id: str,
    ) -> None: ...


class VerlTransferQueueBackend:
    """Production backend delegating directly to upstream ``transfer_queue``."""

    def __init__(self) -> None:
        import transfer_queue as tq  # type: ignore[import-not-found]
        from verl.utils.tensor.tensordict_utils import (  # type: ignore[import-not-found]
            list_of_dict_to_tensordict,
        )

        tq.init()
        self._tq = tq
        self._to_td = list_of_dict_to_tensordict

    async def async_kv_put(
        self,
        *,
        key: str,
        partition_id: str,
        tag: dict[str, Any],
        fields: Any | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {"key": key, "partition_id": partition_id, "tag": tag}
        if fields is not None:
            kwargs["fields"] = fields
        await self._tq.async_kv_put(**kwargs)

    async def async_kv_batch_put(
        self,
        *,
        keys: list[str],
        fields: list[dict[str, Any]],
        tags: list[dict[str, Any]],
        partition_id: str,
    ) -> None:
        await self._tq.async_kv_batch_put(
            keys=keys,
            fields=self._to_td(fields),
            tags=tags,
            partition_id=partition_id,
        )


class InMemoryTransferQueueBackend:
    """Pure-CPU in-memory ``TransferQueueBackend`` for contract and integration tests."""

    def __init__(self) -> None:
        self.tags: dict[str, dict[str, dict[str, Any]]] = {}
        self.fields: dict[str, dict[str, dict[str, Any]]] = {}

    async def async_kv_put(
        self,
        *,
        key: str,
        partition_id: str,
        tag: dict[str, Any],
        fields: Any | None = None,
    ) -> None:
        part_tags = self.tags.setdefault(partition_id, {})
        merged = dict(part_tags.get(key, {}))
        merged.update(tag)
        part_tags[key] = merged
        if fields is not None:
            self.fields.setdefault(partition_id, {})[key] = fields

    async def async_kv_batch_put(
        self,
        *,
        keys: list[str],
        fields: list[dict[str, Any]],
        tags: list[dict[str, Any]],
        partition_id: str,
    ) -> None:
        for key, field_dict, tag_dict in zip(keys, fields, tags, strict=True):
            await self.async_kv_put(key=key, partition_id=partition_id, tag=tag_dict, fields=field_dict)


def _unwrap_value(value: Any) -> Any:
    """Unwrap ``tensordict`` ``NonTensorData`` wrappers without importing ``tensordict``."""
    if type(value).__name__ == "NonTensorData" and hasattr(value, "data"):
        return value.data
    return value


def _extract_prompt_items(batch: Any) -> tuple[list[dict[str, Any]], bool]:
    """Unpack a ``verl`` ``TensorDict`` or plain list of prompt dicts."""
    if isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        items = [dict(item) for item in batch]
        validate = bool(items[0].pop("validate", False)) if items else False
        return items, validate

    validate = bool(_unwrap_value(batch["validate"])) if "validate" in batch else False
    if "validate" in batch:
        batch.pop("validate", None)

    n = len(batch)
    items = []
    for i in range(n):
        row: dict[str, Any] = {}
        for k, v in batch.items():
            v_type = type(v).__name__
            if v_type == "NonTensorData":
                row[k] = v.data
            elif v_type == "NonTensorStack":
                row[k] = _unwrap_value(v[i])
            else:
                row[k] = _unwrap_value(v[i])
        items.append(row)
    return items, validate


def prompt_dict_to_task_spec(prompt: dict[str, Any]) -> TaskSpec:
    """Convert a ``verl`` dataset prompt dict into a ``lego_rl.env.TaskSpec``."""
    uid = str(prompt["uid"])
    extra_info = prompt.get("extra_info") or {}
    if not isinstance(extra_info, dict):
        extra_info = {}

    raw_prompt = prompt.get("raw_prompt") or prompt.get("prompt") or []
    if isinstance(raw_prompt, str):
        messages = [{"role": "user", "content": raw_prompt}]
    else:
        messages = [dict(m) for m in raw_prompt]

    reward_model = prompt.get("reward_model") or {}
    ground_truth: dict[str, Any] = {}
    if isinstance(reward_model, dict) and "ground_truth" in reward_model:
        gt = reward_model["ground_truth"]
        ground_truth = dict(gt) if isinstance(gt, dict) else {"answer": gt}
    elif isinstance(prompt.get("ground_truth"), dict):
        ground_truth = dict(prompt["ground_truth"])

    domain = str(
        prompt.get("domain")
        or extra_info.get("domain")
        or prompt.get("data_source")
        or "default"
    )
    sandbox_spec = prompt.get("sandbox_spec") or extra_info.get("sandbox_spec")
    return TaskSpec(
        task_id=str(extra_info.get("task_id") or uid),
        domain=domain,
        prompt=messages,
        ground_truth=ground_truth,
        sandbox_spec=dict(sandbox_spec) if isinstance(sandbox_spec, dict) else None,
        metadata={k: v for k, v in extra_info.items() if k not in {"task_id", "domain", "sandbox_spec"}},
    )


class LegoRolloutWorker:
    """Async rollout worker driving ``GroupRolloutCoordinator`` and writing to TransferQueue."""

    def __init__(
        self,
        *,
        policy_client: AbstractPolicyClient,
        tokenizer: ConversationTokenBuilder | TokenizerProtocol,
        tq_backend: TransferQueueBackend,
        rollout_config: RolloutConfig,
        val_rollout_config: RolloutConfig | None = None,
        env_registry: EnvRegistry | None = None,
        default_group_builder: EnvGroupBuilder | None = None,
        default_env_name: str | None = None,
        provenance_store: ProvenanceStore | None = None,
        tool_parser: ToolParser | None = None,
        packer: TrajectoryPacker | None = None,
        converter: VerlTrajectoryConverter | None = None,
        include_non_trainable: bool = False,
        task_spec_converter: Callable[[dict[str, Any]], TaskSpec] = prompt_dict_to_task_spec,
    ) -> None:
        if env_registry is None and default_group_builder is None:
            raise ValueError("Provide either env_registry or default_group_builder.")
        self._tq = tq_backend
        self._rollout_config = rollout_config
        self._val_rollout_config = val_rollout_config
        self._registry = env_registry
        self._default_builder = default_group_builder
        self._default_env_name = default_env_name
        self._coordinator = GroupRolloutCoordinator(
            policy_client=policy_client,
            tokenizer=tokenizer,
            provenance_store=provenance_store,
            tool_parser=tool_parser,
        )
        self._packer = packer or TrajectoryPacker()
        self._converter = converter or VerlTrajectoryConverter()
        self._include_non_trainable = include_non_trainable
        self._task_spec_converter = task_spec_converter
        self.background_tasks: set[asyncio.Task[Any]] = set()

    def _resolve_builder(self, task: TaskSpec) -> EnvGroupBuilder:
        if self._registry is not None:
            return self._registry.resolve_group_builder(task, default_name=self._default_env_name)
        assert self._default_builder is not None
        return self._default_builder

    async def generate_sequences(self, batch: Any) -> None:
        """Spawn non-blocking background group rollouts for every prompt in ``batch``."""
        items, validate = _extract_prompt_items(batch)
        partition_id = "val" if validate else "train"
        for prompt in items:
            task = asyncio.create_task(self._run_prompt_group(prompt, partition_id=partition_id))
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    async def wait_all(self) -> None:
        """Await all in-flight background prompt-group tasks."""
        if self.background_tasks:
            await asyncio.gather(*list(self.background_tasks))

    async def _run_prompt_group(self, prompt: dict[str, Any], *, partition_id: str) -> None:
        uid = str(prompt["uid"])
        if "_" in uid:
            raise ValueError(
                f"verl tq_schema forbids '_' in prompt uid (got {uid!r}); "
                "tq_schema.uid_of() splits on the first '_'."
            )
        global_steps = int(prompt.get("global_steps", 0))
        await self._tq.async_kv_put(
            key=uid,
            partition_id=partition_id,
            tag=prompt_status_tag(PROMPT_RUNNING),
        )

        try:
            task = self._task_spec_converter(prompt)
            builder = self._resolve_builder(task)
            cfg = (
                self._val_rollout_config
                if partition_id == "val" and self._val_rollout_config is not None
                else self._rollout_config
            )
            if "__rollout_n__" in prompt:
                n = int(prompt["__rollout_n__"])
                cfg = cfg.model_copy(
                    update={
                        "group_size": n,
                        "min_group_size": min(cfg.effective_min_group_size, n),
                        "oversample_size": (
                            max(cfg.oversample_size, n) if cfg.oversample_size is not None else None
                        ),
                    }
                )

            result = await self._coordinator.run_group(
                task,
                builder,
                cfg,
                group_id=uid,
                current_step=global_steps,
            )

            if not result.is_valid_group:
                await self._tq.async_kv_put(
                    key=uid,
                    partition_id=partition_id,
                    tag=prompt_status_tag(PROMPT_FAILURE),
                )
                return

            trajectories = (
                list(result.group.trajectories)
                if self._include_non_trainable
                else result.group.trainable_trajectories()
            )
            prompt_meta = {
                k: v
                for k, v in prompt.items()
                if k not in {"raw_prompt", "prompt", "reward_model", "ground_truth", "sandbox_spec"}
            }

            session_id = 0
            for traj in trajectories:
                packed_subs = self._packer.pack_trajectory(traj)
                if not packed_subs:
                    continue

                keys: list[str] = []
                fields_list: list[dict[str, Any]] = []
                tags_list: list[dict[str, Any]] = []
                for sub_idx, sub in enumerate(packed_subs):
                    field_dict, tag_dict = self._converter.to_tq_entry(
                        sub,
                        global_steps=global_steps,
                        prompt_kwargs={**prompt_meta, "uid": uid, "session_id": session_id},
                    )
                    keys.append(trajectory_key(uid, session_id, sub_idx))
                    fields_list.append(field_dict)
                    tags_list.append(tag_dict)

                await self._tq.async_kv_batch_put(
                    keys=keys,
                    fields=fields_list,
                    tags=tags_list,
                    partition_id=partition_id,
                )
                await self._tq.async_kv_put(
                    key=session_key(uid, session_id),
                    partition_id=partition_id,
                    tag=session_tag(SESSION_FINISHED, session_id),
                )
                session_id += 1

            status = PROMPT_FINISHED if session_id > 0 else PROMPT_FAILURE
            await self._tq.async_kv_put(
                key=uid,
                partition_id=partition_id,
                tag=prompt_status_tag(status),
            )
        except Exception:
            logger.exception("Error executing lego-rl prompt group uid=%s", uid)
            await self._tq.async_kv_put(
                key=uid,
                partition_id=partition_id,
                tag=prompt_status_tag(PROMPT_FAILURE),
            )


class LegoAgentLoopManager:
    """Drop-in ``verl`` V1 ``agent_loop_manager_class`` managing ``LegoRolloutWorker``s.

    Matches the exact synchronous ``verl`` V1 ``StreamingDataloader`` contract:
    - ``LegoAgentLoopManager.create(config=..., llm_client=..., ...)``
    - ``manager.generate_sequences(prompts) -> None`` (non-blocking dispatch)
    """

    def __init__(
        self,
        *,
        config: Any = None,
        llm_client: Any = None,
        teacher_client: Any = None,
        reward_loop_worker_handles: Any = None,
        workers: list[Any] | None = None,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.teacher_client = teacher_client
        self.reward_loop_worker_handles = reward_loop_worker_handles
        self.workers: list[Any] = list(workers or [])
        self._next_worker = 0
        self._dispatch_tasks: set[asyncio.Task[Any]] = set()

    @classmethod
    def create(
        cls,
        *,
        config: Any = None,
        llm_client: Any = None,
        teacher_client: Any = None,
        reward_loop_worker_handles: Any = None,
        workers: list[Any] | None = None,
        worker_factory: Callable[[Any, Any], list[Any]] | None = None,
    ) -> LegoAgentLoopManager:
        """Factory matching ``verl`` V1 ``StreamingDataloader.init_agent_loop_manager``.

        When invoked by ``verl`` V1 (without explicit ``workers``), resolves
        workers via ``worker_factory`` or ``config.lego_rl.worker_factory`` (FQN),
        keeping Ray / environment wiring cleanly decoupled from the manager shell.
        """
        resolved_workers = list(workers) if workers is not None else []
        if not resolved_workers and worker_factory is not None:
            resolved_workers = list(worker_factory(config, llm_client))
        elif not resolved_workers and config is not None:
            resolved_workers = cls._build_workers_from_config(config, llm_client)
        return cls(
            config=config,
            llm_client=llm_client,
            teacher_client=teacher_client,
            reward_loop_worker_handles=reward_loop_worker_handles,
            workers=resolved_workers,
        )

    @staticmethod
    def _build_workers_from_config(config: Any, llm_client: Any) -> list[Any]:
        """Optional Hydra-config bootstrap hook for ``verl`` V1 ``agent_loop_manager_class``."""
        import importlib

        lego_cfg = config.get("lego_rl", None) if hasattr(config, "get") else getattr(config, "lego_rl", None)
        if lego_cfg is None:
            return []
        factory_fqn = (
            lego_cfg.get("worker_factory", None)
            if hasattr(lego_cfg, "get")
            else getattr(lego_cfg, "worker_factory", None)
        )
        if factory_fqn:
            module_path, attr_name = str(factory_fqn).rsplit(".", 1)
            factory = getattr(importlib.import_module(module_path), attr_name)
            return list(factory(config, llm_client))

        from lego_rl.adapters.verl.factory import create_verl_workers

        return create_verl_workers(config, llm_client)

    def _split_chunks(self, prompts: Any) -> list[Any]:
        num_workers = len(self.workers)
        if hasattr(prompts, "chunk"):
            return list(prompts.chunk(num_workers))
        items = list(prompts)
        return [items[i::num_workers] for i in range(num_workers) if items[i::num_workers]]

    def generate_sequences(self, prompts: Any) -> None:
        """Non-blocking round-robin dispatch matching ``AgentLoopManagerTQ.generate_sequences``."""
        if not self.workers:
            raise RuntimeError("LegoAgentLoopManager has no configured workers.")

        chunks = self._split_chunks(prompts)
        if not chunks:
            return

        num_workers = len(self.workers)
        start = self._next_worker
        self._next_worker = (start + len(chunks)) % num_workers
        pairs = [
            (self.workers[(start + i) % num_workers], chunk)
            for i, chunk in enumerate(chunks)
        ]

        # Production Ray mode: workers are Ray actor handles exposing `.remote(...)`.
        if hasattr(pairs[0][0].generate_sequences, "remote"):
            import ray  # type: ignore[import-not-found]

            ray.get([worker.generate_sequences.remote(chunk) for worker, chunk in pairs])
            return

        # Local in-process mode: schedule onto the active asyncio loop without blocking.
        loop = asyncio.get_running_loop()
        for worker, chunk in pairs:
            task = loop.create_task(worker.generate_sequences(chunk))
            self._dispatch_tasks.add(task)
            task.add_done_callback(self._dispatch_tasks.discard)

    async def wait_all(self) -> None:
        """Await all in-flight dispatch and rollout tasks across local workers."""
        if self._dispatch_tasks:
            await asyncio.gather(*list(self._dispatch_tasks))
        await asyncio.gather(
            *[worker.wait_all() for worker in self.workers if hasattr(worker, "wait_all")]
        )
