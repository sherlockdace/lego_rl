"""Pure-CPU contract tests for ``lego_rl.sandbox`` providers and ``CleanRoomVerifier``."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from lego_rl.env import Action, RewardResult, TaskSpec, ToolCall, TrajectorySummary, VerifyContext, VerifyStatus
from lego_rl.sandbox import (
    CleanRoomOutcome,
    CleanRoomVerifier,
    HarborSandboxProvider,
    K8sSandboxProvider,
    LocalSubprocessSandboxProvider,
    SandboxEnvironment,
    SandboxSpec,
    StatelessCodePoolProvider,
    WarmPoolBroker,
    WarmPoolSandboxProvider,
    parse_git_patch,
)


@pytest.mark.asyncio
async def test_local_sandbox_bounded_output_timeout_kill_and_reaper(tmp_path: Path) -> None:
    clock = [100.0]
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path, clock=lambda: clock[0])
    handle = await provider.acquire(SandboxSpec(lease_ttl_s=10.0, max_output_bytes=256))

    # Huge stdout stream is bounded without OOM and flagged truncated
    spam = await provider.exec(handle, "python3 -c 'print(\"A\" * 10000)'", timeout_s=5.0)
    assert spam.exit_code == 0
    assert spam.truncated is True
    assert spam.stdout.startswith("A" * 256) and "truncated to 256 bytes" in spam.stdout

    # Background child keeping stdout open is killed cleanly as a process group on timeout
    tle = await provider.exec(handle, "sh -c 'sleep 30 & sleep 30'", timeout_s=0.3)
    assert tle.timed_out is True

    # Expired sandbox reaped cleanly
    clock[0] += 20.0
    assert await provider.reap_expired() == 1
    assert provider.active_count == 0


@pytest.mark.asyncio
async def test_harbor_code_pool_warm_pool_and_k8s_providers(tmp_path: Path) -> None:
    # 1. HarborSandboxProvider enforces acquire timeout and stops backend on startup failure
    stopped = []

    class _SlowHarborBackend:
        async def start(self, force_build: bool = False) -> None:
            del force_build
            await asyncio.sleep(5.0)

        async def exec(self, command: str, **kwargs: Any) -> Any:
            del command, kwargs

        async def upload_file(self, s: Any, t: str) -> None:
            del s, t

        async def download_file(self, s: str, t: Any) -> None:
            del s, t

        async def stop(self, delete: bool = True) -> None:
            stopped.append(delete)

    harbor = HarborSandboxProvider(backend_factory=lambda _spec: _SlowHarborBackend())
    with pytest.raises(TimeoutError):
        await harbor.acquire(SandboxSpec(), timeout_s=0.1)
    assert stopped == [True]

    # 2. StatelessCodePoolProvider handles None return_code on timeout & compile errors
    def _pool_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "tle" in body["code"]:
            return httpx.Response(
                200,
                json={"status": "Failed", "run_result": {"status": "TimeLimitExceeded", "return_code": None}},
            )
        return httpx.Response(
            200,
            json={
                "status": "Failed",
                "compile_result": {"status": "Error", "return_code": 1, "stderr": "compile err"},
                "run_result": None,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_pool_handler), base_url="http://pool.local") as http:
        pool = StatelessCodePoolProvider("http://pool.local", http_client=http)
        assert (await pool.run_code("tle")).timed_out is True
        ce = await pool.run_code("bad")
        assert ce.exit_code == 1 and "compile err" in ce.stderr

    # 3. WarmPoolBroker + WarmPoolSandboxProvider lifecycle & metrics
    backing = LocalSubprocessSandboxProvider(base_dir=tmp_path / "wp")
    broker = WarmPoolBroker(backing, max_active_sandboxes=4)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=broker.app), base_url="http://wp.local") as http:
        wp = WarmPoolSandboxProvider("http://wp.local", http_client=http)
        h = await wp.acquire(SandboxSpec(lease_ttl_s=30.0))
        await wp.upload_bytes(h, "hello.txt", b"warm-ok")
        assert await wp.download_bytes(h, "hello.txt") == b"warm-ok"
        res = await wp.exec(h, "cat hello.txt")
        assert res.stdout.strip() == "warm-ok"
        await wp.release(h, dirty=False)
        metrics_resp = await http.get("/metrics")
        assert "lego_sandbox_acquire_total 1" in metrics_resp.text
    await broker.shutdown()

    # 4. K8sSandboxProvider: node_selector={}, >48KB untruncated download_bytes, and pod leak cleanup
    big_blob = b"K8S-DATA-" * 8192
    deleted_pods: list[str] = []

    class _MockK8sBackend:
        def __init__(self, *, fail_wait: bool = False) -> None:
            self.fail_wait = fail_wait
            self.manifest: dict[str, Any] | None = None

        async def create_pod(self, namespace: str, manifest: dict[str, Any], *, timeout_s: float = 60.0) -> None:
            del namespace, timeout_s
            self.manifest = manifest
            if self.fail_wait:
                raise TimeoutError("pod schedule timeout")

        async def wait_until_running(self, namespace: str, pod_name: str, timeout_s: float) -> str:
            del namespace, pod_name, timeout_s
            if self.fail_wait:
                raise TimeoutError("pod schedule timeout")
            return "10.0.0.9"

        async def exec_in_pod(
            self,
            namespace: str,
            pod_name: str,
            command: str,
            *,
            timeout_s: float,
            stdin_data: bytes | None = None,
        ) -> tuple[bytes, bytes, int, bool]:
            del namespace, pod_name, timeout_s, stdin_data
            if command.startswith("base64 <"):
                return base64.b64encode(big_blob), b"", 0, False
            return b"ok", b"", 0, False

        async def delete_pod(self, namespace: str, pod_name: str) -> None:
            del namespace
            deleted_pods.append(pod_name)

    k8s_backend = _MockK8sBackend()
    k8s = K8sSandboxProvider(node_selector={}, backend=k8s_backend)
    kh = await k8s.acquire(SandboxSpec(image="python:3.12-slim", max_output_bytes=512))
    assert k8s_backend.manifest is not None
    assert "nodeSelector" not in k8s_backend.manifest["spec"]
    assert await k8s.download_bytes(kh, "/workspace/blob.bin") == big_blob
    await k8s.release(kh)

    deleted_pods.clear()
    with pytest.raises(TimeoutError):
        await K8sSandboxProvider(backend=_MockK8sBackend(fail_wait=True)).acquire(SandboxSpec())
    assert len(deleted_pods) == 1


@pytest.mark.asyncio
async def test_sandbox_environment_and_clean_room_verifier_large_patch(tmp_path: Path) -> None:
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path)

    async def _prepare(prov: LocalSubprocessSandboxProvider, handle: Any, task: TaskSpec) -> None:
        del task
        await prov.upload_bytes(handle, "mod.py", b"def answer() -> int:\n    return 0\n")
        await prov.exec(
            handle,
            "git init -q && git config user.email a@b.c && git config user.name a && git add -A && git commit -q -m init",
        )

    def _score(outcome: CleanRoomOutcome, _ctx: VerifyContext) -> RewardResult:
        if outcome.stage != "verify" or outcome.exec_result is None:
            return RewardResult(reward=0.0, success=False, diagnostics={"stage": outcome.stage})
        passed = not outcome.exec_result.timed_out and outcome.exec_result.exit_code == 0
        # Custom partial/continuous or binary scoring decided purely by caller
        return RewardResult(
            reward=1.0 if passed else 0.0,
            success=passed,
            diagnostics={"artifact_len": len(outcome.artifact_bytes)},
        )

    verifier = CleanRoomVerifier(
        provider,
        scorer=_score,
        prepare_clean_room=_prepare,
        verify_command="python3 -c 'import mod; assert mod.answer() == 42'",
    )
    env = SandboxEnvironment(provider, verifier=verifier, prepare_sandbox=_prepare)

    # Small max_output_bytes (4096) forces >4KB git diff to exercise temp-file download path
    task = TaskSpec(
        task_id="cr-big",
        prompt=[{"role": "user", "content": "fix answer()"}],
        sandbox_spec={"max_output_bytes": 4096},
    )
    await env.reset(task)
    big_code = "\n".join(f"PAD_{i} = {i}" for i in range(600)) + "\ndef answer() -> int:\n    return 42\n"
    await env.step(
        Action(
            raw_text="",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="bash",
                    arguments={"command": f"cat <<'EOF' > mod.py\n{big_code}EOF"},
                )
            ],
            stop_reason="tool_calls",
        )
    )
    res = await env.verify(TrajectorySummary(task_id="cr-big", final_text="fixed", num_turns=1))
    assert res.status == VerifyStatus.OK
    assert res.reward == 1.0
    assert res.diagnostics["artifact_len"] > 4096
    await env.close()
    assert provider.active_count == 0

    # Git patch structural parser decodes quoted octal escapes and symlink modes
    parsed = parse_git_patch(
        b'diff --git a/x.py b/x.py\nnew file mode 120000\n--- /dev/null\n+++ "b/dir/\\146ile.py"\n'
    )
    assert parsed.has_symlink_mode is True
    assert "dir/file.py" in parsed.touched_paths
