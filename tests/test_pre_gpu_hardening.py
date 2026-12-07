"""Regression tests for pre-GPU hardening fixes (P0 + P1 audit findings)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from lego_rl.adapters.verl import (
    InMemoryTransferQueueBackend,
    LegoAgentLoopManager,
    LegoRolloutWorker,
    VerlContinuousTokenBuilder,
    VerlPolicyClient,
    VerlTrajectoryConverter,
)
from lego_rl.bridge import (
    LocalHarnessProxy,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
    TrajectoryPacker,
)
from lego_rl.env import (
    CalculatorMathEnv,
    DefaultEnvGroupBuilder,
    ToolSchema,
)
from lego_rl.provenance import (
    MemoryProvenanceStore,
    Trajectory,
    TrajectoryMeta,
    TurnEvent,
)
from lego_rl.sandbox import (
    HarborSandboxProvider,
    K8sSandboxProvider,
    LocalSubprocessSandboxProvider,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    WarmPoolBroker,
    WarmPoolSandboxProvider,
)


async def test_verl_manager_preserves_validation_columns() -> None:
    """verl V1 _validate() queries uid, rm_scores, num_turns, reward_model, data_source, extra_fields."""
    tokenizer = SimpleUTF8TokenBuilder()
    tq_backend = InMemoryTransferQueueBackend()
    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text="ANSWER: 4", policy_version=5),
        tokenizer=tokenizer,
    )
    worker = LegoRolloutWorker(
        policy_client=client,
        tokenizer=tokenizer,
        tq_backend=tq_backend,
        rollout_config=RolloutConfig(group_size=1),
        val_rollout_config=RolloutConfig(group_size=1),
        default_group_builder=DefaultEnvGroupBuilder(CalculatorMathEnv),
        converter=VerlTrajectoryConverter(use_torch=False),
    )
    manager = LegoAgentLoopManager.create(workers=[worker])
    manager.generate_sequences(
        [
            {
                "uid": "val0",
                "validate": True,
                "global_steps": 5,
                "data_source": "math_val",
                "raw_prompt": [{"role": "user", "content": "2+2?"}],
                "reward_model": {"style": "rule", "ground_truth": {"answer": 4}},
            }
        ]
    )
    await manager.wait_all()

    entry = tq_backend.fields["val"]["val0_0_0"]
    for required_col in ("uid", "rm_scores", "num_turns", "reward_model", "data_source", "extra_fields", "raw_prompt"):
        assert required_col in entry, f"Missing verl V1 validation column: {required_col}"
    assert entry["data_source"] == "math_val"
    assert entry["reward_model"] == {"style": "rule", "ground_truth": {"answer": 4}}


async def test_verl_continuous_token_builder_concurrent_tools_isolation() -> None:
    """Shared VerlContinuousTokenBuilder must never leak tools across concurrent episodes."""

    @dataclass
    class _MergeRes:
        token_ids: list[int]

    recorded_merge_tools: list[list[str] | None] = []

    class _InspectingVerlCT:
        def __init__(self) -> None:
            self.tokenizer = SimpleUTF8TokenBuilder()

        def build_initial_tokens(self, messages, *, tools=None):
            return [1, 2]

        def merge_assistant_tokens(self, runtime_token_ids, assistant_token_ids):
            return _MergeRes(token_ids=list(runtime_token_ids) + list(assistant_token_ids))

        def merge_context_tokens(self, prev_messages, updated_messages, runtime_token_ids, *, tools=None):
            names = [t["function"]["name"] for t in tools] if tools else None
            recorded_merge_tools.append(names)
            return _MergeRes(token_ids=list(runtime_token_ids) + [99])

    ct = VerlContinuousTokenBuilder(_InspectingVerlCT())
    math_tools = [ToolSchema(name="calculate", description="math")]
    bash_tools = [ToolSchema(name="bash", description="shell")]

    # Interleave encode_messages of episode B before episode A calls append_turn!
    ct.encode_messages([{"role": "user", "content": "math"}], tools=math_tools)
    ct.encode_messages([{"role": "user", "content": "shell"}], tools=bash_tools)

    history = [
        {"role": "user", "content": "math"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "42"},
    ]
    ct.append_turn([1, 2], [10], [{"role": "tool", "content": "42"}], history_messages=history, tools=math_tools)
    ct.append_turn([1, 2], [20], [{"role": "tool", "content": "ok"}], history_messages=history, tools=bash_tools)

    assert recorded_merge_tools == [["calculate"], ["bash"]]


async def test_verl_policy_client_preserves_partial_rollout_min_max_global_steps() -> None:
    """Partial-rollout resume across weight updates must preserve min_global_steps."""

    @dataclass
    class _FakeTokenOutput:
        token_ids: list[int]
        log_probs: list[float]
        stop_reason: str = "completed"
        routed_experts: Any = None
        extra_fields: dict[str, Any] = field(default_factory=dict)

    class _FakeLLMClient:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            return _FakeTokenOutput(
                token_ids=[10, 11],
                log_probs=[-0.1, -0.2],
                extra_fields={
                    "global_steps": 13,
                    "min_global_steps": 10,
                    "max_global_steps": 13,
                },
            )

    tokenizer = SimpleUTF8TokenBuilder()
    policy = VerlPolicyClient(_FakeLLMClient(), tokenizer)
    from lego_rl.bridge import SamplingRequest

    out = await policy.sample_turn(
        SamplingRequest(request_id="req1", prompt_token_ids=[1, 2]),
        turn_index=0,
    )
    assert out.record.policy_version == 13
    assert out.record.min_policy_version == 10
    assert out.record.max_policy_version == 13

    traj = Trajectory(
        meta=TrajectoryMeta(episode_id="ep1", group_id="g1", task_id="t1"),
        turns=[TurnEvent(sampling=out.record, done=True)],
        reward=1.0,
    )
    assert traj.min_policy_version == 10
    assert traj.max_policy_version == 13

    packed = TrajectoryPacker().pack_trajectory(traj)[0]
    assert packed.min_policy_version == 10
    assert packed.max_policy_version == 13

    _, tags = VerlTrajectoryConverter(use_torch=False).to_tq_entry(packed, global_steps=13)
    assert tags["min_global_steps"] == 10
    assert tags["max_global_steps"] == 13


async def test_harbor_acquire_enforces_timeout_and_stops_backend() -> None:
    stopped = {"called": False}

    class _HangingHarborBackend:
        async def start(self, force_build: bool = False) -> None:
            await asyncio.sleep(5.0)

        async def exec(self, command: str, *, cwd=None, env=None, timeout_sec=None):
            raise AssertionError("Should never exec")

        async def upload_file(self, source_path, target_path) -> None:
            pass

        async def download_file(self, source_path, target_path) -> None:
            pass

        async def stop(self, delete: bool = True) -> None:
            stopped["called"] = True

    provider = HarborSandboxProvider(backend_factory=lambda spec: _HangingHarborBackend())
    with pytest.raises(TimeoutError):
        await provider.acquire(SandboxSpec(image="test:latest"), timeout_s=0.05)

    assert stopped["called"] is True
    assert provider.active_count == 0


async def test_warm_pool_broker_prevents_concurrent_cold_start_overshoot() -> None:
    """Concurrent cold-start acquires must respect max_active_sandboxes without TOCTOU overshoot."""
    backend_acquire_calls = {"n": 0}

    class _SlowBackend(SandboxProvider):
        def __init__(self) -> None:
            self._inner = LocalSubprocessSandboxProvider()

        async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
            backend_acquire_calls["n"] += 1
            await asyncio.sleep(0.05)
            return await self._inner.acquire(spec, timeout_s=timeout_s)

        async def exec(self, handle, command, *, timeout_s=30.0, cwd=None, env=None):
            return await self._inner.exec(handle, command, timeout_s=timeout_s, cwd=cwd, env=env)

        async def upload_bytes(self, handle, remote_path, data) -> None:
            await self._inner.upload_bytes(handle, remote_path, data)

        async def download_bytes(self, handle, remote_path) -> bytes:
            return await self._inner.download_bytes(handle, remote_path)

        async def release(self, handle, *, dirty: bool = True) -> None:
            await self._inner.release(handle, dirty=dirty)

    broker = WarmPoolBroker(_SlowBackend(), max_active_sandboxes=2)
    transport = httpx.ASGITransport(app=broker.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://broker.local") as http_client:
        client = WarmPoolSandboxProvider("http://broker.local", http_client=http_client)
        spec = SandboxSpec(image="cold:latest")

        results = await asyncio.gather(
            *(client.acquire(spec) for _ in range(6)),
            return_exceptions=True,
        )
        handles = [r for r in results if isinstance(r, SandboxHandle)]
        errors = [r for r in results if isinstance(r, Exception)]

        assert len(handles) == 2
        assert len(errors) == 4
        assert broker.active_count == 2
        assert backend_acquire_calls["n"] == 2

        for h in handles:
            await client.release(h)


async def test_k8s_upload_large_file_streams_via_stdin_and_chunks_fallback() -> None:
    large_payload = b"A" * 50_000  # > 32KB chunk threshold (~66KB base64)
    stdin_calls: list[tuple[str, bytes | None]] = []

    class _StdinK8sBackend:
        async def create_pod(self, namespace: str, manifest: dict[str, Any], timeout_s: float) -> None:
            pass

        async def exec_in_pod(
            self,
            namespace: str,
            pod_name: str,
            command: str,
            *,
            timeout_s: float,
            stdin_data: bytes | None = None,
        ) -> tuple[bytes, bytes, int, bool]:
            stdin_calls.append((command, stdin_data))
            return b"", b"", 0, False

        async def delete_pod(self, namespace: str, pod_name: str) -> None:
            pass

    provider = K8sSandboxProvider(backend=_StdinK8sBackend())
    handle = await provider.acquire(SandboxSpec(image="python:3.12"))
    await provider.upload_bytes(handle, "/workspace/big.patch", large_payload)
    assert len(stdin_calls) == 1
    assert stdin_calls[0][1] is not None
    assert len(stdin_calls[0][0]) < 256  # never passes payload in argv!
    await provider.release(handle)

    # Also verify safe <=32KB chunked fallback for legacy backends without stdin_data
    chunk_cmds: list[str] = []

    class _LegacyK8sBackend:
        async def create_pod(self, namespace: str, manifest: dict[str, Any], timeout_s: float) -> None:
            pass

        async def exec_in_pod(
            self,
            namespace: str,
            pod_name: str,
            command: str,
            *,
            timeout_s: float,
        ) -> tuple[bytes, bytes, int, bool]:
            chunk_cmds.append(command)
            return b"", b"", 0, False

        async def delete_pod(self, namespace: str, pod_name: str) -> None:
            pass

    legacy_provider = K8sSandboxProvider(backend=_LegacyK8sBackend())
    h2 = await legacy_provider.acquire(SandboxSpec(image="python:3.12"))
    await legacy_provider.upload_bytes(h2, "/workspace/big.patch", large_payload)
    assert len(chunk_cmds) >= 4  # init + >=2 chunks + decode
    assert all(len(cmd) < 40_000 for cmd in chunk_cmds)
    await legacy_provider.release(h2)


async def test_local_harness_proxy_session_lock_and_ttl_reaper() -> None:
    now = [100.0]
    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore(clock=lambda: now[0])
    client = MockPolicyClient(
        lambda req, t: MockTurnScript(text=f"reply-{t}", policy_version=1, delay_s=0.02),
        tokenizer=tokenizer,
        provenance_store=store,
    )
    proxy = LocalHarnessProxy(
        client,
        tokenizer,
        provenance_store=store,
        session_ttl_s=10.0,
        clock=lambda: now[0],
        record_stability_info=True,
    )
    sid = proxy.open_session(task_id="t1", group_id="g1")
    assert proxy.active_session_count == 1

    transport = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy.local") as http_client:
        # Two concurrent requests on the same session are serialized by per-session lock
        r1, r2 = await asyncio.gather(
            http_client.post(
                "/v1/chat/completions",
                headers={"X-Lego-Session-Id": sid},
                json={"messages": [{"role": "user", "content": "turn 0"}]},
            ),
            http_client.post(
                "/v1/chat/completions",
                headers={"X-Lego-Session-Id": sid},
                json={"messages": [{"role": "user", "content": "turn 1"}]},
            ),
        )
        assert r1.status_code == 200 and r2.status_code == 200
        assert store.size == 2

    # Advance past TTL -> abandoned session & its provenance entries are reaped
    now[0] += 15.0
    reaped = await proxy.reap_expired_sessions()
    assert reaped == 1
    assert proxy.active_session_count == 0
    assert store.size == 0
