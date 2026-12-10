"""Sidecar ``ProvenanceStore`` interface and in-memory TTL implementation."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from lego_rl.provenance.records import ProvenanceRef


class ProvenanceStore(ABC):
    """Sidecar store holding heavy sampling tensors keyed by ``sequence_id``."""

    @abstractmethod
    async def put(
        self,
        sequence_id: str,
        payload: dict[str, Any],
        *,
        schema_name: str,
        policy_version: int,
        ttl_s: float | None = None,
    ) -> ProvenanceRef:
        """Persist heavy sampling payload and return a lightweight ``ProvenanceRef``."""

    @abstractmethod
    async def get(self, ref: ProvenanceRef) -> dict[str, Any] | None:
        """Hydrate payload for ``ref``, returning ``None`` if expired or deleted."""

    @abstractmethod
    async def delete(self, sequence_ids: Sequence[str]) -> int:
        """Immediately delete entries by ``sequence_id`` and return count removed."""

    @abstractmethod
    async def gc_expired(self) -> int:
        """Garbage-collect all entries whose TTL has elapsed."""

    @abstractmethod
    async def gc_older_than(self, min_policy_version: int) -> int:
        """Garbage-collect all entries with ``policy_version < min_policy_version``."""


@dataclass
class _StoredEntry:
    ref: ProvenanceRef
    payload: dict[str, Any]


class MemoryProvenanceStore(ProvenanceStore):
    """Pure-CPU in-memory ``ProvenanceStore`` with TTL and step-based GC."""

    def __init__(
        self,
        *,
        default_ttl_s: float = 1800.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not (math.isfinite(default_ttl_s) and default_ttl_s > 0):
            raise ValueError(f"default_ttl_s must be finite and positive, got {default_ttl_s}")
        self._default_ttl_s = default_ttl_s
        self._clock = clock
        self._entries: dict[str, _StoredEntry] = {}
        self._gc_interval_s = min(default_ttl_s, 30.0)
        self._next_gc_ts: float | None = None

    @property
    def size(self) -> int:
        return len(self._entries)

    async def put(
        self,
        sequence_id: str,
        payload: dict[str, Any],
        *,
        schema_name: str,
        policy_version: int,
        ttl_s: float | None = None,
    ) -> ProvenanceRef:
        ttl = self._default_ttl_s if ttl_s is None else ttl_s
        if not (math.isfinite(ttl) and ttl > 0):
            raise ValueError(f"ttl_s must be finite and positive, got {ttl}")
        now = self._clock()
        if self._next_gc_ts is None:
            self._next_gc_ts = now + self._gc_interval_s
        elif now >= self._next_gc_ts:
            await self.gc_expired()
            self._next_gc_ts = now + self._gc_interval_s
        expires_at = now + ttl
        ref = ProvenanceRef(
            sequence_id=sequence_id,
            backend="memory",
            object_key=sequence_id,
            schema_name=schema_name,
            policy_version=policy_version,
            expires_at_ts=expires_at,
        )
        self._entries[sequence_id] = _StoredEntry(ref=ref, payload=payload)
        return ref

    async def get(self, ref: ProvenanceRef) -> dict[str, Any] | None:
        if ref.backend != "memory":
            return None
        now = self._clock()
        if ref.expires_at_ts <= now:
            self._entries.pop(ref.sequence_id, None)
            return None
        entry = self._entries.get(ref.sequence_id)
        if entry is None:
            return None
        if entry.ref.expires_at_ts <= now:
            self._entries.pop(ref.sequence_id, None)
            return None
        if (
            entry.ref.object_key != ref.object_key
            or entry.ref.policy_version != ref.policy_version
            or entry.ref.schema_name != ref.schema_name
        ):
            return None
        return entry.payload

    async def delete(self, sequence_ids: Sequence[str]) -> int:
        removed = 0
        for seq_id in sequence_ids:
            if self._entries.pop(seq_id, None) is not None:
                removed += 1
        return removed

    async def gc_expired(self) -> int:
        now = self._clock()
        expired = [sid for sid, entry in self._entries.items() if entry.ref.expires_at_ts <= now]
        for sid in expired:
            self._entries.pop(sid, None)
        return len(expired)

    async def gc_older_than(self, min_policy_version: int) -> int:
        stale = [
            sid
            for sid, entry in self._entries.items()
            if entry.ref.policy_version < min_policy_version
        ]
        for sid in stale:
            self._entries.pop(sid, None)
        return len(stale)
