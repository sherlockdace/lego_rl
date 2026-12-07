"""Contract tests for ProvenanceStore TTL/step cleanup and TurnSamplingRecord validation."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from lego_rl.provenance import (
    FieldSpec,
    MemoryProvenanceStore,
    TurnSamplingRecord,
    create_default_registry,
)


async def test_memory_provenance_store_ttl_and_step_gc() -> None:
    now = [1000.0]
    store = MemoryProvenanceStore(default_ttl_s=60.0, clock=lambda: now[0])

    ref1 = await store.put(
        "seq-1",
        {"topk_ids": np.array([[1, 2], [3, 4]], dtype=np.int32)},
        schema_name="rollout_provenance_v1",
        policy_version=1,
        ttl_s=30.0,
    )
    ref2 = await store.put(
        "seq-2",
        {"topk_ids": np.array([[5, 6]], dtype=np.int32)},
        schema_name="rollout_provenance_v1",
        policy_version=5,
        ttl_s=120.0,
    )
    ref3 = await store.put(
        "seq-3",
        {"topk_ids": np.array([[7, 8]], dtype=np.int32)},
        schema_name="rollout_provenance_v1",
        policy_version=10,
        ttl_s=120.0,
    )
    assert store.size == 3

    # Hydrate before expiry
    data1 = await store.get(ref1)
    assert data1 is not None
    assert np.array_equal(data1["topk_ids"], np.array([[1, 2], [3, 4]], dtype=np.int32))

    # Advance clock past ref1 TTL (30s) -> lazy expiry + gc_expired
    now[0] += 35.0
    assert await store.get(ref1) is None
    assert store.size == 2

    # Step-based GC removes policy_version < 8 (ref2 has version 5, ref3 has version 10)
    evicted = await store.gc_older_than(min_policy_version=8)
    assert evicted == 1
    assert await store.get(ref2) is None
    assert await store.get(ref3) is not None

    # Explicit delete
    removed = await store.delete(["seq-3", "nonexistent"])
    assert removed == 1
    assert store.size == 0


def test_turn_sampling_record_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValidationError):
        TurnSamplingRecord(
            sequence_id="s1",
            turn_index=0,
            policy_version=1,
            prompt_token_ids=[1, 2],
            gen_token_ids=[10, 11, 12],
            rollout_logprobs=[-0.1, -0.2],  # mismatch!
        )

    with pytest.raises(ValidationError):
        TurnSamplingRecord(
            sequence_id="s2",
            turn_index=0,
            policy_version=1,
            prompt_token_ids=[1, 2],
            gen_token_ids=[10, 11],
            sampling_logprobs=[-0.1],  # mismatch!
        )

    with pytest.raises(ValidationError):
        TurnSamplingRecord(
            sequence_id="s3",
            turn_index=0,
            policy_version=1,
            prompt_token_ids=[1, 2],
            gen_token_ids=[10, 11],
            scalar_extras={"token_entropy": [0.5]},  # mismatch!
        )


def test_plugin_tensor_registry_defaults_and_extension() -> None:
    reg = create_default_registry()
    names = [s.name for s in reg.all_specs()]
    assert "sampling_logprobs" in names
    assert "token_policy_versions" in names
    assert "turn_provenance_refs" in names

    reg.register(FieldSpec(name="token_entropy", align="response", dtype="float32", mask_zero_fill=0.0))
    assert reg.get("token_entropy") is not None
    with pytest.raises(ValueError):
        reg.register(FieldSpec(name="token_entropy"))


async def test_memory_provenance_store_default_clock_uses_utc_wall_clock() -> None:
    import time

    before = time.time()
    store = MemoryProvenanceStore(default_ttl_s=120.0)
    ref = await store.put("seq-wall", {"k": 1}, schema_name="v1", policy_version=1)
    assert ref.expires_at_ts >= before + 115.0
