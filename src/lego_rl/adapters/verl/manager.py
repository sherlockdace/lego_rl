"""Zero-fork ``verl`` V1 ``LegoAgentLoopManager`` and ``LegoRolloutWorker``.

Plugs into ``verl`` V1 via ``actor_rollout_ref.rollout.agent.agent_loop_manager_class``,
driving ``GroupRolloutCoordinator`` with full prompt-group visibility (Partial-Group
Fallback, ``INFRA_ERROR`` exclusion, multi-domain routing, and ``tq_schema`` output).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from typing import Any

from lego_rl._config import cfg_get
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
from lego_rl.adapters.verl.dataset import prompt_dict_to_task_spec
from lego_rl.adapters.verl.rollout_config import configured_worker_factory
from lego_rl.adapters.verl.tq_backend import (
    InMemoryTransferQueueBackend,
    TransferQueueBackend,
    VerlTransferQueueBackend,
)
from lego_rl.bridge.coordinator import GroupRolloutCoordinator, RolloutConfig
from lego_rl.bridge.environment_config import (
    TaskConverter,
    configured_task_converter,
    convert_task_row,
)
from lego_rl.bridge.packer import PackedSubTrajectory, TrajectoryPacker
from lego_rl.bridge.policy_client import AbstractPolicyClient, ToolParser
from lego_rl.bridge.rollout_logger import RolloutJsonlLogger
from lego_rl.bridge.token_builder import ConversationTokenBuilder, TokenizerProtocol
from lego_rl.env.protocol import EnvGroupBuilder
from lego_rl.env.registry import EnvRegistry, resolve_task_environment
from lego_rl.provenance.records import TrajectoryGroup, TrajectoryRole
from lego_rl.provenance.store import ProvenanceStore

__all__ = [
    "InMemoryTransferQueueBackend",
    "LegoAgentLoopManager",
    "LegoRolloutWorker",
    "TransferQueueBackend",
    "VerlTransferQueueBackend",
    "configured_task_converter",
    "prompt_dict_to_task_spec",
]

logger = logging.getLogger(__name__)


def _unwrap_value(value: Any) -> Any:
    """Unwrap ``tensordict`` ``NonTensorData`` wrappers without importing ``tensordict``."""
    if type(value).__name__ == "NonTensorData" and hasattr(value, "data"):
        return value.data
    return value


def _extract_prompt_items(batch: Any) -> tuple[list[dict[str, Any]], bool]:
    """Return prompt copies and a validation flag without mutating the incoming batch."""
    if isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        items = [dict(item) for item in batch]
        validate = False
        for idx, item in enumerate(items):
            item_val = item.pop("validate", False)
            if idx == 0:
                validate = bool(item_val)
        return items, validate

    if "validate" in batch:
        raw_val = _unwrap_value(batch["validate"])
        if isinstance(raw_val, (Sequence, set)) and not isinstance(raw_val, (str, bytes)):
            validate = bool(next(iter(raw_val), False))
        elif hasattr(raw_val, "ndim") and getattr(raw_val, "ndim", 0) > 0:
            validate = bool(raw_val[0]) if len(raw_val) > 0 else False
        else:
            validate = bool(raw_val)
    else:
        validate = False

    n = len(batch)
    items = []
    for i in range(n):
        row: dict[str, Any] = {}
        for k, v in batch.items():
            if k != "validate":
                row[k] = v.data if type(v).__name__ == "NonTensorData" else _unwrap_value(v[i])
        items.append(row)
    return items, validate


class _BackgroundTasks:
    """Release finished tasks promptly and retain only the first unreported failure."""

    def __init__(self) -> None:
        """Start with no pending tasks or failures."""
        self.pending: set[asyncio.Task[Any]] = set()
        self._error: BaseException | None = None

    def track(self, task: asyncio.Task[Any]) -> None:
        """Take ownership of task until its result has been observed."""
        self.pending.add(task)
        task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task[Any]) -> None:
        """Remove task and remember its exception even when no caller is waiting."""
        self.pending.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error("Background rollout task failed", exc_info=error)
            if self._error is None:
                self._error = error

    def raise_if_failed(self) -> None:
        """Surface the first outstanding failure once to the caller."""
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    async def wait_all(self) -> None:
        """Drain outstanding work before reporting an earlier or in-flight failure."""
        if self.pending:
            await asyncio.gather(*self.pending, return_exceptions=True)
        self.raise_if_failed()


async def _drain(calls: Sequence[Awaitable[Any]]) -> None:
    """Wait for all worker calls to settle before propagating a failure."""
    for result in await asyncio.gather(*calls, return_exceptions=True):
        if isinstance(result, BaseException):
            raise result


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
        domain_rollout_configs: Mapping[str, RolloutConfig] | None = None,
        domain_val_rollout_configs: Mapping[str, RolloutConfig] | None = None,
        env_registry: EnvRegistry | None = None,
        owns_env_registry: bool = False,
        default_group_builder: EnvGroupBuilder | None = None,
        default_env_name: str | None = None,
        provenance_store: ProvenanceStore | None = None,
        tool_parser: ToolParser | None = None,
        packer: TrajectoryPacker | None = None,
        converter: VerlTrajectoryConverter | None = None,
        rollout_logger: RolloutJsonlLogger | None = None,
        include_non_trainable: bool = False,
        task_spec_converter: TaskConverter = prompt_dict_to_task_spec,
    ) -> None:
        """Create a worker using policy_client and tokenizer to publish groups to tq_backend.

        rollout_config and val_rollout_config set defaults, overridden by
        domain_rollout_configs and domain_val_rollout_configs. Resolve tasks from
        task_spec_converter through env_registry with optional default_env_name,
        or supply default_group_builder. Set owns_env_registry to close it on shutdown.
        provenance_store, tool_parser and rollout_logger configure the coordinator.
        packer and converter customize output, and include_non_trainable includes probes.
        """
        if env_registry is None and default_group_builder is None:
            raise ValueError("Provide either env_registry or default_group_builder.")
        self._tq = tq_backend
        self._rollout_config = rollout_config
        self._val_rollout_config = val_rollout_config
        self._domain_rollout_configs = dict(domain_rollout_configs or {})
        self._domain_val_rollout_configs = dict(domain_val_rollout_configs or {})
        self._registry = env_registry
        self._owns_env_registry = owns_env_registry
        self._default_builder = default_group_builder
        self._default_env_name = default_env_name
        self._coordinator = GroupRolloutCoordinator(
            policy_client=policy_client,
            tokenizer=tokenizer,
            provenance_store=provenance_store,
            tool_parser=tool_parser,
            rollout_logger=rollout_logger,
        )
        self._packer = packer or TrajectoryPacker()
        self._converter = converter or VerlTrajectoryConverter()
        self._include_non_trainable = include_non_trainable
        self._task_spec_converter = task_spec_converter
        self._rollouts = _BackgroundTasks()
        self.background_tasks = self._rollouts.pending

    async def generate_sequences(self, batch: Any) -> None:
        """Report earlier failures, then schedule one background rollout per prompt in batch."""
        self._rollouts.raise_if_failed()
        items, validate = _extract_prompt_items(batch)
        partition_id = "val" if validate else "train"
        for prompt in items:
            task = asyncio.create_task(self._run_prompt_group(prompt, partition_id=partition_id))
            self._rollouts.track(task)

    async def wait_all(self) -> None:
        """Wait for all submitted prompt groups and report unhandled failures."""
        await self._rollouts.wait_all()

    async def aclose(self) -> None:
        """Drain rollouts, close the coordinator and release owned environment resources."""
        try:
            await self.wait_all()
        finally:
            try:
                await self._coordinator.aclose()
            finally:
                if self._owns_env_registry and self._registry is not None:
                    await self._registry.aclose()

    def _pack_sessions(self, group: TrajectoryGroup, cfg: RolloutConfig) -> list[list[PackedSubTrajectory]]:
        """Pack group under cfg before publishing. Count each usable primary once, never probes or splits."""
        sessions = []
        primaries = 0
        for traj in group.trajectories:
            probe = traj.meta.role == TrajectoryRole.BASELINE_PROBE
            if not traj.meta.is_valid_for_training and not (probe and self._include_non_trainable):
                continue
            segments = [
                sub for sub in self._packer.pack_trajectory(traj, max_response_tokens=cfg.max_response_tokens)
                if len(sub.response_ids) and (probe or sub.response_mask.any())
            ]
            if segments:
                sessions.append(segments)
                if traj.meta.role == TrajectoryRole.PRIMARY:
                    primaries += 1
        if primaries < cfg.effective_min_group_size:
            logger.warning(
                "Group %s has %d usable primary sessions after packing, requires %d",
                group.group_id, primaries, cfg.effective_min_group_size,
            )
            return []
        return sessions

    async def _run_prompt_group(self, prompt: dict[str, Any], *, partition_id: str) -> None:
        """Roll out prompt and publish its group or failure status to partition_id."""
        uid = str(prompt["uid"])
        if "_" in uid:
            await self._tq.async_kv_put(
                key=uid,
                partition_id=partition_id,
                tag=prompt_status_tag(PROMPT_FAILURE),
            )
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
            task = convert_task_row(prompt, self._task_spec_converter)
            domain, builder = resolve_task_environment(
                task, self._registry, self._default_env_name, self._default_builder
            )
            if partition_id == "val":
                cfg = self._domain_val_rollout_configs.get(
                    domain,
                    self._val_rollout_config if self._val_rollout_config is not None else self._rollout_config,
                )
            else:
                cfg = self._domain_rollout_configs.get(domain, self._rollout_config)
            if "__rollout_n__" in prompt:
                n = int(prompt["__rollout_n__"])
                if n <= 0:
                    raise ValueError("__rollout_n__ must be positive.")
                cfg = cfg.model_copy(
                    update={
                        "group_size": n,
                        "min_group_size": min(cfg.effective_min_group_size, n),
                        "oversample_size": (
                            max(cfg.oversample_size, n) if cfg.oversample_size is not None else None
                        ),
                    }
                )
            if "__do_sample__" in prompt and not bool(prompt["__do_sample__"]):
                greedy_sp = {
                    **cfg.sampling_params,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": -1,
                }
                cfg = cfg.model_copy(update={"sampling_params": greedy_sp})

            result = await self._coordinator.run_group(
                task,
                builder,
                cfg,
                group_id=uid,
                current_step=global_steps,
                partition=partition_id,
            )

            if not result.is_valid_group:
                logger.warning(
                    "Prompt group uid=%s partition=%s marked PROMPT_FAILURE "
                    "(dropped_infra_errors=%d, dropped_stale=%d, details=%s)",
                    uid,
                    partition_id,
                    result.dropped_infra_errors,
                    result.dropped_stale,
                    result.infra_error_details,
                )
                await self._tq.async_kv_put(
                    key=uid,
                    partition_id=partition_id,
                    tag=prompt_status_tag(PROMPT_FAILURE),
                )
                return

            sessions = self._pack_sessions(result.group, cfg)
            if not sessions:
                await self._tq.async_kv_put(
                    key=uid, partition_id=partition_id, tag=prompt_status_tag(PROMPT_FAILURE)
                )
                return

            # Preserve verl V1 trainer/validation required columns (`reward_model`,
            # `data_source`, `raw_prompt`) while stripping internal-only lego-rl keys
            # and prompt-only dataset tensors whose lengths would mismatch packed outputs.
            prompt_meta = {
                k: v
                for k, v in prompt.items()
                if k
                not in {
                    "prompt",
                    "ground_truth",
                    "sandbox_spec",
                    "attention_mask",
                    "input_ids",
                    "position_ids",
                    "raw_prompt_ids",
                    "__rollout_n__",
                    "__do_sample__",
                }
            }
            prompt_meta.setdefault("data_source", task.domain)
            prompt_meta.setdefault("reward_model", {})

            for session_id, packed_subs in enumerate(sessions):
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

            await self._tq.async_kv_put(
                key=uid,
                partition_id=partition_id,
                tag=prompt_status_tag(PROMPT_FINISHED),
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
        """Dispatch config batches to workers, retaining llm_client, teacher_client and reward_loop_worker_handles."""
        self.config = config
        self.llm_client = llm_client
        self.teacher_client = teacher_client
        self.reward_loop_worker_handles = reward_loop_worker_handles
        self.workers: list[Any] = list(workers or [])
        self._next_worker = 0
        self._dispatch_tasks = _BackgroundTasks()
        self._remote_dispatches: set[Future[Any]] = set()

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
        """Build and return workers for config and llm_client, or an empty list without lego_rl."""
        from lego_rl.adapters.verl.factory import create_verl_workers

        if cfg_get(config, "lego_rl") is None:
            return []
        factory = configured_worker_factory(config) or create_verl_workers
        return list(factory(config, llm_client))

    def _split_chunks(self, prompts: Any) -> list[Any]:
        """Split prompts into nonempty batches for available workers."""
        num_workers = len(self.workers)
        if hasattr(prompts, "chunk"):
            if len(prompts) == 0:
                return []
            return [chunk for chunk in prompts.chunk(num_workers) if len(chunk)]
        items = list(prompts)
        return [items[i::num_workers] for i in range(min(num_workers, len(items)))]

    def generate_sequences(self, prompts: Any) -> None:
        """Submit prompts round-robin and surface dispatch errors on the next submission or wait_all."""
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

        # The upstream caller can be synchronous, without a running asyncio loop.
        if hasattr(pairs[0][0].generate_sequences, "remote"):
            for dispatch in tuple(self._remote_dispatches):
                if dispatch.done():
                    self._remote_dispatches.remove(dispatch)
                    dispatch.result()
            for worker, chunk in pairs:
                self._remote_dispatches.add(worker.generate_sequences.remote(chunk).future())
            return

        # Local in-process mode: schedule onto the active asyncio loop without blocking.
        self._dispatch_tasks.raise_if_failed()
        loop = asyncio.get_running_loop()
        for worker, chunk in pairs:
            self._dispatch_tasks.track(loop.create_task(worker.generate_sequences(chunk)))

    async def _call_workers(self, method: str) -> None:
        """Await a no-argument lifecycle method on each supporting local or Ray worker."""
        calls = []
        for worker in self.workers:
            callback = getattr(worker, method, None)
            if callback is not None:
                calls.append(callback.remote() if hasattr(callback, "remote") else callback())
        await _drain(calls)

    async def wait_all(self) -> None:
        """Await submitted dispatches before draining local or Ray workers."""
        try:
            if self._remote_dispatches:
                pending, self._remote_dispatches = self._remote_dispatches, set()
                await _drain([asyncio.wrap_future(future) for future in pending])
            await self._dispatch_tasks.wait_all()
        finally:
            await self._call_workers("wait_all")

    async def aclose(self) -> None:
        """Close workers even when a previous dispatch reports an error."""
        try:
            await self.wait_all()
        finally:
            await self._call_workers("aclose")
