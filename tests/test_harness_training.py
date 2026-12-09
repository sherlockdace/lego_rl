"""End-to-end tests for black-box Agent Harness training & verl V1 TransferQueue integration."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from lego_rl.adapters.verl.factory import create_verl_workers
from lego_rl.adapters.verl.llm_client import VerlPolicyClient
from lego_rl.adapters.verl.manager import LegoAgentLoopManager
from lego_rl.adapters.verl.tq_backend import InMemoryTransferQueueBackend
from lego_rl.bridge import (
    AgentHarness,
    GroupRolloutCoordinator,
    HarnessContext,
    HarnessEnvironment,
    LocalHarnessProxy,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SandboxedAgentHarness,
    SimpleUTF8TokenBuilder,
    SubprocessAgentHarness,
    TrajectoryPacker,
)
from lego_rl.env import DefaultEnvGroupBuilder, RewardResult, TaskSpec, ToolCall, VerifyStatus
from lego_rl.sandbox import LocalSubprocessSandboxProvider, SandboxProvider


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _sample_coding_task() -> TaskSpec:
    return TaskSpec(
        task_id="harness-bugfix-1",
        domain="harness_coding",
        prompt=[{"role": "user", "content": "Fix `add(a, b)` in `calc.py` so it returns `a + b`."}],
        ground_truth={
            "hidden_tests": {
                "tests/test_hidden.py": _b64(
                    "import unittest\n"
                    "from calc import add\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(2, 3), 5)\n"
                    "        self.assertEqual(add(-1, 4), 3)\n"
                )
            },
            "test_command": 'python3 -m unittest discover -s tests -p "test_hidden.py"',
        },
        metadata={
            "initial_files": {"calc.py": "def add(a, b):\n    return a - b\n"},
            "setup_command": (
                "git init -q && git config user.email dev@lego-rl.local && "
                "git config user.name dev && git add -A && git commit -q -m init"
            ),
        },
    )


@pytest.mark.asyncio
async def test_harness_proxy_url_routing_sse_streaming_sampling_override_and_semantic_prefix() -> None:
    """Verify all 4 real-world black-box harness protocol features on LocalHarnessProxy."""
    recorded_params: list[dict[str, Any]] = []

    def responder(req, turn_idx: int) -> MockTurnScript:
        recorded_params.append(dict(req.sampling_params))
        if turn_idx == 0:
            return MockTurnScript(
                text="",
                tool_calls=[ToolCall(id="call_1", name="bash", arguments={"command": "echo hi", "flag": True})],
                stop_reason="tool_calls",
            )
        return MockTurnScript(text="Done fixing.", stop_reason="stop")

    tokenizer = SimpleUTF8TokenBuilder()
    policy = MockPolicyClient(responder, tokenizer=tokenizer)
    proxy = LocalHarnessProxy(policy, tokenizer)
    sid = proxy.open_session(
        task_id="t1",
        group_id="g1",
        sampling_params={"temperature": 1.0, "top_p": 1.0, "logprobs": True, "topk_log_probs": 128},
        enforce_sampling_params=True,
    )

    transport = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as client:
        # 1. Model discovery probe works on URL-scoped route
        models_resp = await client.get(f"/sessions/{sid}/v1/models")
        assert models_resp.status_code == 200
        assert models_resp.json()["data"][0]["id"] == "lego-rl-policy"

        # 2. Turn 0: SSE stream=True + greedy client temperature=0.0 (must be overridden to 1.0 + topk=128!)
        turn0_msgs = [{"role": "user", "content": "Run a command."}]
        r0 = await client.post(
            f"/sessions/{sid}/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": turn0_msgs,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "parallel_tool_calls": True,  # extra OpenAI SDK field must be accepted
            },
        )
        assert r0.status_code == 200
        assert "text/event-stream" in r0.headers["content-type"]
        data_lines = [line[6:] for line in r0.text.splitlines() if line.startswith("data: ")]
        assert data_lines[-1] == "[DONE]"
        chunk0 = json.loads(data_lines[0])
        chunk1 = json.loads(data_lines[1])
        assert chunk0["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "bash"
        assert chunk1["choices"][0]["finish_reason"] == "tool_calls"
        assert chunk1["usage"]["completion_tokens"] >= 0

        # 3. Turn 1: Client mutates assistant message shape (content: None, adds index: 0, changes JSON spacing)
        #    Semantic prefix comparison must keep ONE continuous TITO SubTrajectory (no false split!).
        mutated_assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"flag":true,   "command": "echo hi"}'},
                }
            ],
        }
        r1 = await client.post(
            f"/sessions/{sid}/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [
                    *turn0_msgs,
                    mutated_assistant,
                    {"role": "tool", "tool_call_id": "call_1", "content": "hi\n"},
                ],
                "temperature": 0.0,
            },
        )
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "Done fixing."

    # Training-side sampling params overrode greedy client temperature=0.0 on BOTH turns.
    assert len(recorded_params) == 2
    for sp in recorded_params:
        assert sp["temperature"] == 1.0
        assert sp["topk_log_probs"] == 128
        assert sp["logprobs"] is True

    traj = await proxy.afinish_session(sid, reward=1.0, success=True)
    packed = TrajectoryPacker().pack_trajectory(traj)
    # Continuous TITO: 1 SubTrajectory covering both turns!
    assert len(packed) == 1
    assert packed[0].num_turns == 2


@pytest.mark.asyncio
async def test_sandboxed_agent_harness_clean_room_and_infra_retry(tmp_path: Path) -> None:
    """SandboxedAgentHarness runs via GroupRolloutCoordinator with Clean-Room verify and INFRA_ERROR retry."""
    attempts = {"count": 0}

    async def fake_external_agent(ctx: HarnessContext) -> None:
        attempts["count"] += 1
        assert ctx.sandbox_provider is not None and ctx.sandbox_handle is not None
        assert ctx.asgi_app is not None
        if attempts["count"] == 1:
            raise RuntimeError("transient harness crash")

        transport = httpx.ASGITransport(app=ctx.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as client:
            resp = await client.post(
                f"/sessions/{ctx.session_id}/v1/chat/completions",
                json={"messages": list(ctx.task.prompt), "temperature": 0.0},
            )
            assert resp.status_code == 200
            cmd = resp.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            command = json.loads(cmd)["command"]
            await ctx.sandbox_provider.exec(ctx.sandbox_handle, command, timeout_s=10.0)

            resp2 = await client.post(
                f"/sessions/{ctx.session_id}/v1/chat/completions",
                json={
                    "messages": [
                        *ctx.task.prompt,
                        resp.json()["choices"][0]["message"],
                        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    ],
                },
            )
            assert resp2.status_code == 200

    def responder(_req, turn_idx: int) -> MockTurnScript:
        if turn_idx == 0:
            return MockTurnScript(
                text="Fixing calc.py",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "printf 'def add(a, b):\\n    return a + b\\n' > calc.py"},
                    )
                ],
                stop_reason="tool_calls",
            )
        return MockTurnScript(text="Fixed!", stop_reason="stop")

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx")
    builder = DefaultEnvGroupBuilder(
        lambda: HarnessEnvironment(
            SandboxedAgentHarness(provider, fake_external_agent),
            use_tcp_server=False,
        )
    )
    tokenizer = SimpleUTF8TokenBuilder()
    coordinator = GroupRolloutCoordinator(MockPolicyClient(responder, tokenizer=tokenizer), tokenizer)

    result = await coordinator.run_group(
        _sample_coding_task(),
        builder,
        RolloutConfig(group_size=1, min_group_size=1, max_turns=4, infra_error_retries=1),
    )
    assert attempts["count"] == 2  # first attempt retried on INFRA_ERROR
    assert result.is_valid_group is True
    traj = result.group.trajectories[0]
    assert traj.reward == 1.0
    assert traj.success is True
    assert len(traj.turns) == 2


class _FakeTopkTokenOutput:
    def __init__(self, token_ids: list[int], k: int = 4) -> None:
        self.token_ids = token_ids
        n = len(token_ids)
        self.log_probs = [-0.2] * n
        self.stop_reason = "stop"
        self.routed_experts = None
        self.extra_fields = {
            "global_steps": 3,
            "response_topk_ids": np.tile(np.arange(k, dtype=np.int32), (n, 1)),
            "response_topk_log_probs": np.full((n, k), -1.386, dtype=np.float32),
            "response_support_complete": np.ones(n, dtype=np.bool_),
        }


def make_test_verl_harness(sandbox_provider: SandboxProvider | None = None) -> AgentHarness:
    """Module-level factory used to test ``lego_rl.environment.type=harness`` in ``factory.py``."""
    assert sandbox_provider is not None

    async def _agent(ctx: HarnessContext) -> None:
        assert ctx.asgi_app is not None
        assert ctx.sandbox_provider is not None and ctx.sandbox_handle is not None
        transport = httpx.ASGITransport(app=ctx.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as client:
            r = await client.post(
                f"/sessions/{ctx.session_id}/v1/chat/completions",
                json={"messages": list(ctx.task.prompt), "temperature": 0.0},
            )
            assert r.status_code == 200
        await ctx.sandbox_provider.exec(
            ctx.sandbox_handle,
            "printf 'def add(a, b):\\n    return a + b\\n' > calc.py",
            timeout_s=10.0,
        )

    return SandboxedAgentHarness(sandbox_provider, _agent)


@pytest.mark.asyncio
async def test_verl_factory_harness_type_e2e_score_centering_to_transfer_queue(tmp_path: Path) -> None:
    """Config `lego_rl.environment.type=harness` wires through LegoAgentLoopManager to TQ with topk heads."""
    seen_sampling_params: list[dict[str, Any]] = []
    tokenizer = SimpleUTF8TokenBuilder()

    class _FakeVerlLLMClient:
        async def generate(self, *, request_id: str, prompt_ids: list[int], sampling_params: dict[str, Any]):
            del request_id, prompt_ids
            seen_sampling_params.append(dict(sampling_params))
            return _FakeTopkTokenOutput(tokenizer.encode_text("Applied fix."), k=4)

    tq = InMemoryTransferQueueBackend()
    verl_config = {
        "actor_rollout_ref": {
            "model": {"path": "fake-model"},
            "rollout": {
                "n": 1,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "calculate_log_probs": True,
                "topk_log_probs": 4,
                "response_length": 256,
                "agent": {"num_workers": 1},
            },
        },
        "lego_rl": {
            "tool_parser": None,
            "environment": {
                "type": "harness",
                "domain": "harness_coding",
                "harness": f"{__name__}.make_test_verl_harness",
                "enforce_sampling_params": True,
                "use_tcp_server": False,
            },
            "sandbox": {
                "provider": "local",
                "base_dir": str(tmp_path / "verl_harness_sbx"),
            },
            "rollout": {"group_size": 1, "min_group_size": 1, "max_turns": 4},
        },
    }

    workers = create_verl_workers(
        verl_config,
        _FakeVerlLLMClient(),
        use_ray=False,
        tq_backend=tq,
        tokenizer=tokenizer,
    )
    manager = LegoAgentLoopManager.create(config=verl_config, workers=workers)
    task = _sample_coding_task()
    manager.generate_sequences(
        [
            {
                "uid": "prompt-harness-1",
                "raw_prompt": task.prompt,
                "data_source": "harness_coding",
                "reward_model": {"ground_truth": task.ground_truth},
                "extra_info": {"task_id": task.task_id, **task.metadata},
                "global_steps": 3,
            }
        ]
    )
    await manager.wait_all()

    # Score Centering sampling params enforced despite harness requesting temperature=0.0
    assert seen_sampling_params[0]["temperature"] == 1.0
    assert seen_sampling_params[0]["topk_log_probs"] == 4

    # Trajectory landed in TransferQueue with Score Centering topk heads & reward=1.0
    assert tq.tags["train"]["prompt-harness-1"]["status"] == "finished"
    fields = tq.fields["train"]["prompt-harness-1_0_0"]
    assert float(fields["rm_scores"][-1]) == 1.0
    assert "rollout_topk_ids" in fields
    assert "rollout_topk_log_probs" in fields
    assert "rollout_support_complete" in fields
    assert fields["multi_modal_inputs"] == {}


@pytest.mark.asyncio
async def test_subprocess_agent_harness_injects_openai_env_vars_and_scores() -> None:
    """SubprocessAgentHarness launches a real CLI subprocess receiving OPENAI_BASE_URL & LEGO_SESSION_ID."""
    import sys

    captured: dict[str, str] = {}

    async def _verifier(ctx: HarnessContext) -> RewardResult:
        out = json.loads(ctx.metadata["subprocess_stdout"])
        captured.update(out)
        return RewardResult(reward=1.0, success=True, status=VerifyStatus.OK)

    harness = SubprocessAgentHarness(
        [
            sys.executable,
            "-c",
            (
                "import json, os; "
                "print(json.dumps({"
                "'base_url': os.environ['OPENAI_BASE_URL'], "
                "'sid': os.environ['LEGO_SESSION_ID'], "
                "'task_id': os.environ['LEGO_TASK_ID']"
                "}))"
            ),
        ],
        verifier=_verifier,
    )
    ctx = HarnessContext(
        task=_sample_coding_task(),
        base_url="http://127.0.0.1:9999/sessions/ep-abc/v1",
        session_id="ep-abc",
    )
    res = await harness.run(ctx)
    assert res.reward == 1.0
    assert captured == {
        "base_url": "http://127.0.0.1:9999/sessions/ep-abc/v1",
        "sid": "ep-abc",
        "task_id": "harness-bugfix-1",
    }


@pytest.mark.asyncio
async def test_local_harness_proxy_loopback_server_lifecycle() -> None:
    """Verify non-blocking uvicorn loopback start_server / session_base_url / stop_server."""
    import socket

    tokenizer = SimpleUTF8TokenBuilder()
    policy = MockPolicyClient(lambda _r, _t: MockTurnScript(text="pong-from-policy"), tokenizer=tokenizer)
    proxy = LocalHarnessProxy(policy, tokenizer)
    base_url = await proxy.start_server(host="127.0.0.1", port=0)
    try:
        assert base_url.startswith("http://127.0.0.1:")
        sid = proxy.open_session(task_id="tcp-1", group_id="g1")
        assert proxy.session_base_url(sid) == f"{base_url}/sessions/{sid}/v1"

        # If host permits loopback TCP connect (not restricted by Seatbelt sandbox),
        # also exercise a real live HTTP request over TCP.
        port = int(base_url.rsplit(":", 1)[1])
        can_connect = True
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                pass
        except PermissionError:
            can_connect = False

        if can_connect:
            async with httpx.AsyncClient(base_url=proxy.session_base_url(sid), timeout=5.0) as client:
                resp = await client.post(
                    "/chat/completions",
                    json={"messages": [{"role": "user", "content": "ping"}]},
                )
                assert resp.status_code == 200
                assert resp.json()["choices"][0]["message"]["content"] == "pong-from-policy"
        await proxy.abort_session(sid)
    finally:
        await proxy.stop_server()
        assert proxy.base_url is None


@pytest.mark.asyncio
async def test_harness_proxy_enforces_max_turns_and_isolates_per_session_record_flags() -> None:
    """Per-session max_turns stops runaway harnesses; train/val record_* flags stay isolated."""
    seen_flags: list[tuple[str, bool, bool]] = []

    def responder(req, _turn_idx: int) -> MockTurnScript:
        seen_flags.append((req.request_id, req.record_rollout_logprobs, req.record_stability_info))
        return MockTurnScript(text="ok")

    tokenizer = SimpleUTF8TokenBuilder()
    proxy = LocalHarnessProxy(
        MockPolicyClient(responder, tokenizer=tokenizer),
        tokenizer,
        record_rollout_logprobs=True,
        record_stability_info=True,
    )
    train_sid = proxy.open_session(
        task_id="t1",
        group_id="g1",
        record_rollout_logprobs=True,
        record_stability_info=True,
        max_turns=1,
    )
    val_sid = proxy.open_session(
        task_id="t1",
        group_id="g2",
        record_rollout_logprobs=False,
        record_stability_info=False,
        max_turns=2,
    )

    transport = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as client:
        r0 = await client.post(
            f"/sessions/{train_sid}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "turn 0"}]},
        )
        assert r0.status_code == 200
        # Second turn exceeds train_sid's max_turns=1 -> HTTP 400
        r1 = await client.post(
            f"/sessions/{train_sid}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "turn 1"}]},
        )
        assert r1.status_code == 400
        assert "max_turns=1" in r1.json()["detail"]

        # Validation session sharing the same proxy does NOT inherit train's record_stability_info=True
        rv = await client.post(
            f"/sessions/{val_sid}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "val turn"}]},
        )
        assert rv.status_code == 200

    assert seen_flags == [
        (train_sid, True, True),
        (val_sid, False, False),
    ]
    await proxy.abort_session(train_sid)
    await proxy.abort_session(val_sid)


@pytest.mark.asyncio
async def test_sandboxed_harness_propagates_timeout_as_truncated_timeout_not_infra_error(tmp_path: Path) -> None:
    """TimeoutError inside SandboxedAgentHarness becomes TRUNCATED_TIMEOUT (reward=0.0), not INFRA_ERROR."""
    from lego_rl.provenance import TrajectoryStatus

    attempts = {"count": 0}

    async def slow_agent(ctx: HarnessContext) -> None:
        attempts["count"] += 1
        assert ctx.asgi_app is not None
        transport = httpx.ASGITransport(app=ctx.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as client:
            r = await client.post(
                f"/sessions/{ctx.session_id}/v1/chat/completions",
                json={"messages": list(ctx.task.prompt)},
            )
            assert r.status_code == 200
        raise TimeoutError("agent timed out after turn 0")

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx_timeout")
    builder = DefaultEnvGroupBuilder(
        lambda: HarnessEnvironment(
            SandboxedAgentHarness(provider, slow_agent),
            use_tcp_server=False,
        )
    )
    tokenizer = SimpleUTF8TokenBuilder()
    coordinator = GroupRolloutCoordinator(
        MockPolicyClient(lambda _r, _t: MockTurnScript(text="thinking..."), tokenizer=tokenizer),
        tokenizer,
    )
    res = await coordinator.run_group(
        _sample_coding_task(),
        builder,
        RolloutConfig(group_size=1, min_group_size=1, max_turns=4, infra_error_retries=2),
    )
    # Must NOT retry on agent TimeoutError (not INFRA_ERROR!)
    assert attempts["count"] == 1
    assert res.is_valid_group is True
    traj = res.group.trajectories[0]
    assert traj.meta.status == TrajectoryStatus.TRUNCATED_TIMEOUT
    assert traj.reward == 0.0
    assert traj.success is False
    # Rollout sandbox must still be cleaned up in finally
    assert provider.active_count == 0


@pytest.mark.asyncio
async def test_subprocess_harness_kills_entire_process_group_on_timeout(tmp_path: Path) -> None:
    """SubprocessAgentHarness kills spawned grandchild processes on timeout (no orphan leak)."""
    import asyncio
    import os
    import sys

    if os.name != "posix":
        pytest.skip("POSIX process-group test")

    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(child.pid)); "
        "time.sleep(60)"
    )

    async def _noop_verifier(_ctx: HarnessContext) -> RewardResult:
        return RewardResult(reward=1.0, success=True, status=VerifyStatus.OK)

    harness = SubprocessAgentHarness(
        [sys.executable, "-c", script],
        verifier=_noop_verifier,
        timeout_s=0.4,
    )
    ctx = HarnessContext(
        task=_sample_coding_task(),
        base_url="http://harness.local/sessions/s1/v1",
        session_id="s1",
    )
    with pytest.raises(TimeoutError):
        await harness.run(ctx)

    # Wait briefly for kernel to reap SIGKILLed grandchild PID (or become a defunct zombie in containers without a PID-1 reaper).
    assert pid_file.exists()
    grandchild_pid = int(pid_file.read_text().strip())
    alive = True
    proc_stat = Path(f"/proc/{grandchild_pid}/stat")
    for _ in range(20):
        try:
            os.kill(grandchild_pid, 0)
            if proc_stat.exists():
                stat_txt = proc_stat.read_text(encoding="utf-8", errors="ignore")
                rparen = stat_txt.rfind(")")
                if rparen != -1 and stat_txt[rparen + 2 : rparen + 3] == "Z":
                    alive = False
                    break
            await asyncio.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert not alive, f"Grandchild PID {grandchild_pid} leaked after SubprocessAgentHarness timeout"

