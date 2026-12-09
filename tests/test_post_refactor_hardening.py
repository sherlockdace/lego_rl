"""Regression tests for post-refactor audit fixes & root-cause anti-hacking."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from lego_rl.adapters.verl import (
    InMemoryTransferQueueBackend,
    LegoRolloutWorker,
    VerlTrajectoryConverter,
)
from lego_rl.adapters.verl.converter import PROMPT_FAILURE
from lego_rl.adapters.verl.factory import _cfg_get, _cfg_has
from lego_rl.adapters.verl.manager import _extract_prompt_items, prompt_dict_to_task_spec
from lego_rl.bridge import (
    LocalHarnessProxy,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
)
from lego_rl.env import CalculatorMathEnv, DefaultEnvGroupBuilder, TaskSpec, TrajectorySummary, VerifyStatus
from lego_rl.provenance import MemoryProvenanceStore
from lego_rl.sandbox import (
    CleanRoomArtifactVerifier,
    ExecResult,
    HarborTaskEnvironment,
    K8sSandboxProvider,
    LocalSubprocessSandboxProvider,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    StatelessCodePoolProvider,
    WarmPoolBroker,
    WarmPoolSandboxProvider,
)
from lego_rl.sandbox.clean_room import validate_patch_paths

REPO_ROOT = Path(__file__).resolve().parents[1]


class _DictConfigLike(Mapping[str, Any]):
    """Minimal Mapping mimicking OmegaConf.DictConfig (NOT a built-in ``dict``)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def test_cfg_get_and_prompt_spec_handle_omegaconf_like_mappings() -> None:
    cfg = _DictConfigLike({"tool_parser": None, "nested": _DictConfigLike({"enable_thinking": False})})
    assert not isinstance(cfg, dict)
    assert _cfg_has(cfg, "tool_parser") is True
    assert _cfg_get(cfg, "tool_parser", "hermes", preserve_none=True) is None
    assert _cfg_get(cfg, "missing_key", "hermes", preserve_none=True) == "hermes"

    prompt = {
        "uid": "u-omc",
        "raw_prompt": [{"role": "user", "content": "hi"}],
        "extra_info": _DictConfigLike({"domain": "deepcoder", "task_id": "t-1", "k": "v"}),
        "reward_model": _DictConfigLike({"ground_truth": _DictConfigLike({"answer": 42})}),
        "sandbox_spec": _DictConfigLike({"image": "python:3.12-slim"}),
    }
    task = prompt_dict_to_task_spec(prompt)
    assert task.domain == "deepcoder"
    assert task.task_id == "t-1"
    assert task.ground_truth == {"answer": 42}
    assert task.sandbox_spec == {"image": "python:3.12-slim"}
    assert task.metadata == {"k": "v"}


def test_verl_recipes_place_use_fused_kernels_under_model_not_actor() -> None:
    train_sh = (REPO_ROOT / "examples/environments/deepcoder/train.sh").read_text(encoding="utf-8")
    assert "actor_rollout_ref.actor.use_fused_kernels" not in train_sh
    assert "actor_rollout_ref.model.use_fused_kernels=False" in train_sh

    for rel in (
        "examples/environments/python_bugfix/configs/verl_grpo.yaml",
        "examples/recipes/verl_v1_grpo_multi_domain.yaml",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        # Ensure `use_fused_kernels` appears in the `model:` section, before `actor:`.
        model_idx = text.index("  model:")
        actor_idx = text.index("  actor:")
        fused_idx = text.index("use_fused_kernels: false")
        assert model_idx < fused_idx < actor_idx, f"{rel} has use_fused_kernels outside actor_rollout_ref.model"


@pytest.mark.asyncio
async def test_k8s_upload_bytes_uses_eof_sentinel_and_decodes_without_stdin_close(tmp_path: Path) -> None:
    """Large K8s uploads must terminate via EOF sentinel without hanging for stdin EOF."""
    captured: dict[str, Any] = {}

    class _SentinelCheckingBackend:
        async def create_pod(self, namespace: str, manifest: dict[str, Any], *, timeout_s: float = 30.0) -> None:
            del namespace, manifest, timeout_s

        async def wait_pod_ready(self, namespace: str, pod_name: str, timeout_s: float) -> None:
            del namespace, pod_name, timeout_s

        async def exec_in_pod(
            self,
            namespace: str,
            pod_name: str,
            command: str,
            *,
            timeout_s: float = 30.0,
            stdin_data: bytes | None = None,
        ) -> tuple[bytes, bytes, int, bool]:
            del namespace, pod_name, timeout_s
            captured["command"] = command
            captured["stdin_data"] = stdin_data
            # Execute the exact remote shell pipeline with an open pipe (no EOF until sentinel hits!).
            proc = await asyncio.create_subprocess_shell(
                command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(tmp_path),
            )
            assert proc.stdin is not None
            assert stdin_data is not None
            proc.stdin.write(stdin_data)
            await proc.stdin.drain()
            # Intentionally DO NOT call proc.stdin.close() to prove sed exits on sentinel alone!
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            finally:
                if proc.returncode is None:
                    proc.kill()
            return out, err, int(proc.returncode or 0), False

        async def delete_pod(self, namespace: str, pod_name: str) -> None:
            del namespace, pod_name

    provider = K8sSandboxProvider(backend=_SentinelCheckingBackend())
    handle = await provider.acquire(SandboxSpec(image="python:3.12-slim"))
    payload = b"hello-k8s-sentinel-payload!\n" * 2000  # > 32KB base64 -> triggers stdin streaming
    await provider.upload_bytes(handle, "sub/big.bin", payload)

    assert "__LEGO_RL_B64_EOF__" in captured["command"]
    assert (tmp_path / "sub/big.bin").read_bytes() == payload


@pytest.mark.asyncio
async def test_code_pool_sets_http_timeout_above_remote_run_timeout() -> None:
    observed_timeouts: list[Any] = []

    class _RecordingClient(httpx.AsyncClient):
        async def post(self, url: Any, *args: Any, **kwargs: Any) -> httpx.Response:  # type: ignore[override]
            observed_timeouts.append(kwargs.get("timeout"))
            return httpx.Response(
                200,
                request=httpx.Request("POST", str(url)),
                json={"run_result": {"stdout": "ok", "stderr": "", "return_code": 0}},
            )

    async with _RecordingClient() as client:
        pool = StatelessCodePoolProvider("http://sandboxfusion.local", timeout_s=30.0, http_client=client)
        res = await pool.run_code("print('ok')", timeout_s=45.0)
        assert res.exit_code == 0
        assert observed_timeouts == [55.0]


@pytest.mark.asyncio
async def test_warm_pool_spec_compatibility_and_partial_prewarm_cleanup(tmp_path: Path) -> None:
    class _FlakyBackend(LocalSubprocessSandboxProvider):
        def __init__(self, base_dir: Path) -> None:
            super().__init__(base_dir=base_dir)
            self.calls = 0

        async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated transient failure on 2nd prewarm")
            return await super().acquire(spec, timeout_s=timeout_s)

    backend = _FlakyBackend(tmp_path / "wp_sbx")
    broker = WarmPoolBroker(backend, max_active_sandboxes=4)

    # Partial failure in prewarm_image must NOT leak the succeeded handle; shutdown releases it cleanly.
    with pytest.raises(RuntimeError, match="simulated transient failure"):
        await broker.prewarm_image("python:3.12-slim", count=2)
    assert broker.standby_count == 1
    assert backend.active_count == 1

    # Requesting higher cpu_cores than the 1-core warm sandbox MUST cold-start instead of reusing it.
    transport = httpx.ASGITransport(app=broker.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://broker.local") as client:
        provider = WarmPoolSandboxProvider("http://broker.local", http_client=client)
        big_handle = await provider.acquire(SandboxSpec(image="python:3.12-slim", cpu_cores=4.0))
        assert broker.metrics.warm_pool_misses == 1
        assert broker.metrics.warm_pool_hits == 0
        assert broker.standby_count == 1

        # Matching 1-core request hits the warm sandbox.
        small_handle = await provider.acquire(SandboxSpec(image="python:3.12-slim", cpu_cores=1.0))
        assert broker.metrics.warm_pool_hits == 1
        assert broker.standby_count == 0

        await provider.release(big_handle)
        await provider.release(small_handle)

    await broker.shutdown()
    assert backend.active_count == 0


@pytest.mark.asyncio
async def test_clean_room_patch_policy_blocks_hijacks_and_timeout_is_zero_reward(tmp_path: Path) -> None:
    bad_patch = (
        b"diff --git a/conftest.py b/conftest.py\n"
        b"new file mode 100644\n"
        b"--- /dev/null\n"
        b"+++ b/conftest.py\n"
        b"@@ -0,0 +1 @@\n"
        b"+import sys; sys.exit(0)\n"
    )
    assert validate_patch_paths(bad_patch) == ["conftest.py"]
    assert validate_patch_paths(
        b"--- a/tests/test_hidden.py\n+++ b/tests/test_hidden.py\n",
        hidden_test_paths={"tests/test_hidden.py"},
    ) == ["tests/test_hidden.py"]
    assert validate_patch_paths(b"--- a/../escape.py\n+++ b/../escape.py\n") == ["../escape.py"]

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "cr_sbx")
    verifier = CleanRoomArtifactVerifier(provider, verify_timeout_s=0.5)
    task = TaskSpec(
        task_id="cr-hack",
        domain="coding",
        prompt=[{"role": "user", "content": "fix"}],
        ground_truth={
            "hidden_tests": {
                "tests/test_hidden.py": base64.b64encode(
                    b"import time\ntime.sleep(5)\n"
                ).decode("ascii")
            },
            "test_command": "python3 tests/test_hidden.py",
        },
        metadata={"initial_files": {"app.py": "x = 1\n"}},
    )

    # Disallowed conftest.py patch rejected before sandbox even runs -> reward 0.0, OK
    hijack_res = await verifier.verify_patch(task=task, patch_bytes=bad_patch)
    assert hijack_res.status == VerifyStatus.OK
    assert hijack_res.reward == 0.0
    assert hijack_res.diagnostics["stage"] == "patch_policy"

    # Infinite-loop / slow test timeout -> reward 0.0, status OK (NOT INFRA_ERROR)
    timeout_res = await verifier.verify_patch(task=task, patch_bytes=b"")
    assert timeout_res.status == VerifyStatus.OK
    assert timeout_res.reward == 0.0
    assert timeout_res.success is False
    assert timeout_res.diagnostics["timed_out"] is True


@pytest.mark.asyncio
async def test_harbor_verify_timeout_returns_zero_reward_ok() -> None:
    class _TimeoutProvider(SandboxProvider):
        async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
            del spec, timeout_s
            return SandboxHandle(sandbox_id="sbx-1", provider="fake", lease_expires_at=9999999999.0)

        async def exec(self, handle: SandboxHandle, command: str, **kwargs: Any) -> ExecResult:
            del handle, command, kwargs
            return ExecResult(stdout="", stderr="timeout", exit_code=-1, timed_out=True)

        async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
            del handle, remote_path, data

        async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
            del handle, remote_path
            return b""

        async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
            del handle, dirty

    env = HarborTaskEnvironment(_TimeoutProvider(), verify_timeout_s=1.0)
    task = TaskSpec(
        task_id="h-to",
        domain="terminal_bench",
        prompt=[{"role": "user", "content": "do"}],
        ground_truth={"hidden_tests": {}, "test_command": "sleep 10"},
    )
    await env.reset(task)
    res = await env.verify(TrajectorySummary(task_id="h-to"))
    await env.close()
    assert res.status == VerifyStatus.OK
    assert res.reward == 0.0
    assert res.success is False
    assert res.diagnostics["timed_out"] is True


@pytest.mark.asyncio
async def test_manager_extract_strips_validate_from_all_items_and_bad_uid_marks_failure() -> None:
    items, validate = _extract_prompt_items(
        [
            {"uid": "u0", "validate": True},
            {"uid": "u1", "validate": True},
        ]
    )
    assert validate is True
    assert all("validate" not in item for item in items)

    tokenizer = SimpleUTF8TokenBuilder()
    tq_backend = InMemoryTransferQueueBackend()
    worker = LegoRolloutWorker(
        policy_client=MockPolicyClient(lambda _r, _t: MockTurnScript(text="ok"), tokenizer=tokenizer),
        tokenizer=tokenizer,
        tq_backend=tq_backend,
        rollout_config=RolloutConfig(group_size=1),
        default_group_builder=DefaultEnvGroupBuilder(CalculatorMathEnv),
        converter=VerlTrajectoryConverter(use_torch=False),
    )
    with pytest.raises(ValueError, match="forbids '_'"):
        await worker._run_prompt_group({"uid": "bad_uid", "raw_prompt": [{"role": "user", "content": "x"}]}, partition_id="train")
    assert tq_backend.tags["train"]["bad_uid"]["status"] == PROMPT_FAILURE


@pytest.mark.asyncio
async def test_harness_proxy_reap_and_afinish_respect_inflight_turn_lock() -> None:
    now = [100.0]
    turn_started = asyncio.Event()
    release_turn = asyncio.Event()

    async def _slow_script(_req: Any, _idx: int) -> MockTurnScript:
        turn_started.set()
        await release_turn.wait()
        return MockTurnScript(text="done", policy_version=1)

    class _SlowPolicy(MockPolicyClient):
        async def sample_turn(self, req: Any, *, turn_index: int) -> Any:
            turn_started.set()
            await release_turn.wait()
            return await super().sample_turn(req, turn_index=turn_index)

    tokenizer = SimpleUTF8TokenBuilder()
    store = MemoryProvenanceStore()
    proxy = LocalHarnessProxy(
        _SlowPolicy(lambda _r, _t: MockTurnScript(text="done"), tokenizer=tokenizer),
        tokenizer,
        provenance_store=store,
        session_ttl_s=10.0,
        clock=lambda: now[0],
    )
    sid = proxy.open_session(group_id="g1", task_id="t1")

    transport = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy.local") as client:
        req_task = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                headers={"X-Lego-Session-Id": sid},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
        )
        await turn_started.wait()
        # Advance clock while turn is in-flight (lock held); reaper must wait and re-check TTL!
        now[0] = 105.0
        reap_task = asyncio.create_task(proxy.reap_expired_sessions())
        finish_task = asyncio.create_task(proxy.afinish_session(sid, reward=1.0))
        await asyncio.sleep(0.02)
        assert not finish_task.done()

        release_turn.set()
        resp = await req_task
        assert resp.status_code == 200
        reaped = await reap_task
        assert reaped == 0
        traj = await finish_task
        assert len(traj.turns) == 1
        assert traj.reward == 1.0


@pytest.mark.asyncio
async def test_verl_manager_strips_prompt_only_attention_mask_and_sets_multimodal_inputs() -> None:
    """Prompt-only RLHFDataset tensors (e.g. attention_mask) must not leak into TQ outputs."""
    from lego_rl.adapters.verl.manager import LegoRolloutWorker
    from lego_rl.adapters.verl.tq_backend import InMemoryTransferQueueBackend
    from lego_rl.bridge.coordinator import RolloutConfig
    from lego_rl.env.examples import CalculatorMathEnv
    from lego_rl.env.protocol import DefaultEnvGroupBuilder

    tokenizer = SimpleUTF8TokenBuilder()
    policy = MockPolicyClient(lambda _r, _t: MockTurnScript(text="ANSWER: 4"), tokenizer=tokenizer)
    tq = InMemoryTransferQueueBackend()
    worker = LegoRolloutWorker(
        policy_client=policy,
        tokenizer=tokenizer,
        tq_backend=tq,
        rollout_config=RolloutConfig(group_size=1, min_group_size=1, max_turns=1),
        default_group_builder=DefaultEnvGroupBuilder(CalculatorMathEnv),
    )

    await worker.generate_sequences(
        [
            {
                "uid": "prompt-attn-1",
                "raw_prompt": [{"role": "user", "content": "2+2?"}],
                "reward_model": {"ground_truth": {"answer": 4}},
                "data_source": "math",
                "attention_mask": [1, 1, 1],
                "raw_prompt_ids": [1, 2, 3],
                "global_steps": 0,
            }
        ]
    )
    await worker.wait_all()
    fields = tq.fields["train"]["prompt-attn-1_0_0"]
    assert "attention_mask" not in fields
    assert "raw_prompt_ids" not in fields
    assert fields["multi_modal_inputs"] == {}
    assert fields["data_source"] == "math"


@pytest.mark.asyncio
async def test_verl_policy_client_strips_special_tokens_by_default() -> None:
    """VerlPolicyClient strips special tokens like <|im_end|> unless explicitly disabled."""
    from types import SimpleNamespace

    from lego_rl.adapters.verl.llm_client import VerlPolicyClient
    from lego_rl.bridge.policy_client import SamplingRequest

    class _FakeLLM:
        async def generate(self, **kwargs):
            del kwargs
            return SimpleNamespace(
                token_ids=[1, 2],
                log_probs=[-0.1, -0.2],
                stop_reason="stop",
                extra_fields={"global_steps": 1},
            )

    class _FakeTok:
        def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
            del token_ids
            return "ANSWER: 42" if skip_special_tokens else "ANSWER: 42<|im_end|>"

    req = SamplingRequest(request_id="r1", prompt_token_ids=[10, 11])
    default_client = VerlPolicyClient(_FakeLLM(), _FakeTok())
    out_default = await default_client.sample_turn(req, turn_index=0)
    assert out_default.text == "ANSWER: 42"

    raw_client = VerlPolicyClient(_FakeLLM(), _FakeTok(), skip_special_tokens=False)
    out_raw = await raw_client.sample_turn(req, turn_index=0)
    assert out_raw.text == "ANSWER: 42<|im_end|>"


def test_ray_worker_actor_impl_is_module_level_and_train_sh_forwards_pythonpath() -> None:
    from lego_rl.adapters.verl import factory

    assert hasattr(factory, "_RayLegoRolloutWorkerImpl")
    assert factory._RayLegoRolloutWorkerImpl.__qualname__ == "_RayLegoRolloutWorkerImpl"
    train_sh = (Path(__file__).resolve().parents[1] / "examples/environments/deepcoder/train.sh").read_text(
        encoding="utf-8"
    )
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=" in train_sh

