"""TransferQueue backend protocol and production / pure-CPU implementations."""

from __future__ import annotations

from typing import Any, Protocol


class TransferQueueBackend(Protocol):
    """Minimal async TransferQueue client interface matching upstream ``transfer_queue``."""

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
