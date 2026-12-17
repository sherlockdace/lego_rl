"""Pure-CPU contract tests for ``lego_rl.sandbox`` providers and ``CleanRoomVerifier``."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from lego_rl.env import Action, RewardResult, StepStatus, TaskSpec, ToolCall, TrajectorySummary, VerifyContext, VerifyStatus
from lego_rl.sandbox import (
    CleanRoomOutcome,
    CleanRoomVerifier,
    ExecResult,
    HarborSandboxProvider,
    K8sSandboxProvider,
    LocalSubprocessSandboxProvider,
    SandboxEnvironment,
    SandboxSpec,
    StatelessCodePoolProvider,
    WarmPoolBroker,
    WarmPoolSandboxProvider,
    build_hardened_pod_manifest,
    build_sandbox_provider,
    parse_git_patch,
)


@pytest.mark.asyncio
async def test_local_sandbox_bounded_output_timeout_kill_and_reaper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use tmp_path and monkeypatch to check real subprocess isolation, resource bounds and expiry."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret-do-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf-host-secret")
    monkeypatch.setenv("KUBECONFIG", "/root/.kube/prod-config")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent.sock")
    monkeypatch.setenv("LEGO_SAFE_HOST_VAR", "visible-ok")

    clock = [100.0]
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path, clock=lambda: clock[0])
    handle = await provider.acquire(
        SandboxSpec(
            lease_ttl_s=10.0,
            max_output_bytes=512,
            env_vars={"TASK_SCOPED_TOKEN": "explicit-allowed"},
        )
    )

    # Host credentials/sockets are scrubbed by default, while normal host vars & explicit spec.env_vars remain
    env_check = await provider.exec(
        handle,
        (
            "python3 -c 'import json, os; print(json.dumps({"
            "\"openai\": os.environ.get(\"OPENAI_API_KEY\"), "
            "\"hf\": os.environ.get(\"HF_TOKEN\"), "
            "\"kube\": os.environ.get(\"KUBECONFIG\"), "
            "\"ssh\": os.environ.get(\"SSH_AUTH_SOCK\"), "
            "\"safe\": os.environ.get(\"LEGO_SAFE_HOST_VAR\"), "
            "\"task\": os.environ.get(\"TASK_SCOPED_TOKEN\")"
            "}))'"
        ),
    )
    parsed_env = json.loads(env_check.stdout.strip())
    assert parsed_env == {
        "openai": None,
        "hf": None,
        "kube": None,
        "ssh": None,
        "safe": "visible-ok",
        "task": "explicit-allowed",
    }

    # Huge stdout stream is bounded without OOM and flagged truncated
    spam = await provider.exec(handle, "python3 -c 'print(\"A\" * 10000)'", timeout_s=5.0)
    assert spam.exit_code == 0
    assert spam.truncated is True
    assert spam.stdout.startswith("A" * 512) and "truncated to 512 bytes" in spam.stdout

    # Background child keeping stdout open is killed cleanly as a process group on timeout
    tle = await provider.exec(handle, "sh -c 'sleep 30 & sleep 30'", timeout_s=0.3)
    assert tle.timed_out is True

    # An expired lease must stop working before the next sweep, even if the caller edits its copy.
    clock[0] = handle.lease_expires_at
    handle.lease_expires_at += 10
    with pytest.raises(KeyError, match="expired"):
        await provider.exec(handle, "touch late")
    with pytest.raises(KeyError, match="expired"):
        await provider.upload_bytes(handle, "late", b"late")
    with pytest.raises(KeyError, match="expired"):
        await provider.download_bytes(handle, "late")
    assert await provider.reap_expired() == 1
    assert provider.active_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["custom", "harbor"])
async def test_bash_distinguishes_rpc_timeout_from_command_timeout(backend: str) -> None:
    service = AsyncMock()
    service.exec.side_effect = [ExecResult(exit_code=-1, timed_out=True), TimeoutError("RPC unavailable")]
    if backend == "harbor":
        provider = HarborSandboxProvider(backend_factory=lambda spec: service)
    else:
        provider = LocalSubprocessSandboxProvider()
        provider.exec = service.exec
    env = SandboxEnvironment(provider, verifier=lambda ctx: RewardResult(reward=1.0))
    action = Action(raw_text="", tool_calls=[ToolCall(id="1", name="bash", arguments={"command": "pwd"})])
    try:
        await env.reset(TaskSpec(task_id="timeouts"))
        command = await env.step(action)
        assert command.status == StepStatus.TIMEOUT and not command.done
        rpc = await env.step(action)
        assert rpc.status == StepStatus.INFRA_ERROR and rpc.done
        assert "RPC unavailable" in rpc.error_detail
    finally:
        await env.close()
    assert provider.active_count == 0


@pytest.mark.asyncio
async def test_harbor_timeout_stops_backend() -> None:
    """A failed startup must release the backend."""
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


@pytest.mark.asyncio
async def test_harbor_limits_concurrent_starts() -> None:
    """Throttle cold starts and preserve the working directory."""
    in_flight = 0
    peak_in_flight = 0

    class _TrackedHarborBackend:
        async def start(self, force_build: bool = False) -> None:
            nonlocal in_flight, peak_in_flight
            del force_build
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            await asyncio.sleep(0.03)
            in_flight -= 1

        async def exec(self, command: str, **kwargs: Any) -> Any:
            return type("R", (), {"stdout": f"{command}:{kwargs.get('cwd')}", "stderr": "", "return_code": 0})()

        async def upload_file(self, s: Any, t: str) -> None:
            del s, t

        async def download_file(self, s: str, t: Any) -> None:
            del s, t

        async def stop(self, delete: bool = True) -> None:
            del delete

    throttled = HarborSandboxProvider(
        backend_factory=lambda _spec: _TrackedHarborBackend(),
        max_concurrent_acquires=2,
    )
    handles = await asyncio.gather(
        *(throttled.acquire(SandboxSpec(workdir="/app")) for _ in range(5))
    )
    assert peak_in_flight == 2
    assert handles[0].workdir == "/app"
    exec_out = await throttled.exec(handles[0], "pwd")
    assert exec_out.stdout == "pwd:/app"
    await throttled.aclose()
    assert throttled.active_count == 0


@pytest.mark.asyncio
async def test_code_pool_distinguishes_timeout_and_compile_error() -> None:
    """Check responses with missing return codes."""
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


@pytest.mark.asyncio
async def test_warm_pool_client_lifecycle(tmp_path: Path) -> None:
    """Exercise broker file transfers and metrics with local leases under tmp_path."""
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


@pytest.mark.asyncio
async def test_warm_pool_expiry_while_waiting_for_lock(tmp_path: Path) -> None:
    """Advance the broker clock under contention and check the lease under tmp_path is released."""
    backing = LocalSubprocessSandboxProvider(base_dir=tmp_path / "wp")
    wp_clock = [500.0]
    race_broker = WarmPoolBroker(backing, max_active_sandboxes=2, clock=lambda: wp_clock[0])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=race_broker.app), base_url="http://wp2.local") as http2:
        wp2 = WarmPoolSandboxProvider("http://wp2.local", http_client=http2)
        rh = await wp2.acquire(SandboxSpec(lease_ttl_s=5.0))
        rentry = race_broker._active[rh.sandbox_id]
        async with rentry.lock:
            waiter = asyncio.create_task(http2.post(f"/v1/sandboxes/{rh.sandbox_id}/exec", json={"command": "true"}))
            await asyncio.sleep(0.01)
            wp_clock[0] += 10.0
        r_exp = await asyncio.wait_for(waiter, timeout=2.0)
        assert r_exp.status_code == 404
        assert rh.sandbox_id not in race_broker._active
        assert backing.active_count == 0
    await race_broker.shutdown()


@pytest.mark.asyncio
async def test_k8s_large_download_and_failed_scheduling() -> None:
    """Check download integrity and release a pod on startup failure."""
    big_blob = b"K8S-DATA-" * 8192
    deleted_pods: list[str] = []

    class _MockK8sBackend:
        def __init__(self, *, fail_wait: bool = False) -> None:
            self.fail_wait = fail_wait
            self.manifest: dict[str, Any] | None = None
            self.last_cmd: str = ""

        async def create_pod(self, namespace: str, manifest: dict[str, Any], *, timeout_s: float = 60.0) -> None:
            del namespace, timeout_s
            self.manifest = manifest
            if self.fail_wait:
                raise TimeoutError("pod schedule timeout")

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
            self.last_cmd = command
            if command.startswith("base64 <"):
                return base64.b64encode(big_blob), b"", 0, False
            return b"ok", b"", 0, False

        async def delete_pod(self, namespace: str, pod_name: str) -> None:
            del namespace
            deleted_pods.append(pod_name)

    k8s_backend = _MockK8sBackend()
    k8s = K8sSandboxProvider(node_selector={}, backend=k8s_backend)
    kh = await k8s.acquire(SandboxSpec(image="python:3.12-slim", workdir="/testbed", max_output_bytes=512))
    assert k8s_backend.manifest is not None
    assert "nodeSelector" not in k8s_backend.manifest["spec"]
    assert k8s_backend.manifest["spec"]["containers"][0]["workingDir"] == "/testbed"
    assert kh.workdir == "/testbed"
    await k8s.exec(kh, "pytest -q")
    assert k8s_backend.last_cmd.startswith("cd /testbed && pytest -q")
    assert await k8s.download_bytes(kh, "/workspace/blob.bin") == big_blob
    await k8s.release(kh)
    with pytest.raises(KeyError):
        await k8s.upload_bytes(kh, "/workspace/late", big_blob)

    await k8s.acquire(SandboxSpec())
    await k8s.aclose()
    await k8s.aclose()
    assert len(set(deleted_pods)) == 2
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


@pytest.mark.asyncio
async def test_harbor_provider_default_sdk_wiring_and_trial_dir_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    captured_calls: list[dict[str, Any]] = []

    class _FakeBackend:
        def __init__(self) -> None:
            self.commands: list[str] = []
            self.uploads: list[str] = []

        async def start(self, force_build: bool = False) -> None:
            del force_build

        async def exec(self, command: str, **kwargs: Any) -> Any:
            del kwargs
            self.commands.append(command)
            return type("R", (), {"stdout": "ok", "stderr": "", "return_code": 0})()

        async def upload_file(self, s: Any, t: str) -> None:
            del s
            self.uploads.append(t)

        async def download_file(self, s: str, t: Any) -> None:
            del s, t

        async def stop(self, delete: bool = True) -> None:
            del delete

    class _FakeEnvironmentFactory:
        @classmethod
        def create_environment(cls, **kwargs: Any) -> _FakeBackend:
            captured_calls.append(kwargs)
            return _FakeBackend()

    class _FakeTrialPaths:
        def __init__(self, trial_dir: Path) -> None:
            self.trial_dir = trial_dir

        def mkdir(self) -> None:
            (self.trial_dir / "verifier").mkdir(parents=True, exist_ok=True)

    class _FakeNetworkMode:
        NO_NETWORK = "no-network"
        PUBLIC = "public"

    for pkg in (
        "harbor",
        "harbor.environments",
        "harbor.environments.factory",
        "harbor.models",
        "harbor.models.environment_type",
        "harbor.models.task",
        "harbor.models.task.config",
        "harbor.models.trial",
        "harbor.models.trial.paths",
    ):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    sys.modules["harbor.environments.factory"].EnvironmentFactory = _FakeEnvironmentFactory  # type: ignore[attr-defined]
    sys.modules["harbor.models.environment_type"].EnvironmentType = lambda name: f"type:{name}"  # type: ignore[attr-defined]
    sys.modules["harbor.models.task.config"].EnvironmentConfig = lambda **kw: kw  # type: ignore[attr-defined]
    sys.modules["harbor.models.task.config"].NetworkMode = _FakeNetworkMode  # type: ignore[attr-defined]
    sys.modules["harbor.models.trial.paths"].TrialPaths = _FakeTrialPaths  # type: ignore[attr-defined]

    env_context = tmp_path / "sample_task" / "environment"
    env_context.mkdir(parents=True)
    trials_root = tmp_path / "trials"

    provider = HarborSandboxProvider(
        backend_name="modal",
        trials_dir=trials_root,
        backend_kwargs={"extra_docker_compose": ["/etc/harbor/gvisor-override.yaml"]},
    )
    handle = await provider.acquire(
        SandboxSpec(
            image="local",
            environment_dir=str(env_context),
            workdir="/workspace",
            cpu_cores=2.0,
            memory_mb=4096,
            network_mode="none",
            labels={"task_id": "tb-sample"},
        )
    )
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["type"] == "type:modal"
    assert call["environment_dir"] == env_context
    assert call["environment_name"] == "tb-sample"
    assert call["task_env_config"]["docker_image"] is None
    assert call["task_env_config"]["network_mode"] == "no-network"
    assert call["task_env_config"]["workdir"] == "/workspace"
    assert call["extra_docker_compose"] == ["/etc/harbor/gvisor-override.yaml"]
    created_trial_dir = call["trial_paths"].trial_dir
    assert created_trial_dir.exists()

    await provider.upload_bytes(handle, "/tests/repo_overlay/sub/fix.py", b"x = 1\n")
    inst_backend = provider._instances[handle.sandbox_id].backend
    assert any("mkdir -p -- /tests/repo_overlay/sub" in cmd for cmd in inst_backend.commands)  # type: ignore[attr-defined]
    assert inst_backend.uploads == ["/tests/repo_overlay/sub/fix.py"]  # type: ignore[attr-defined]

    await provider.release(handle)
    assert not created_trial_dir.exists()


@pytest.mark.parametrize("settings,field", [
    ({"proivder": "k8s"}, "proivder"),
    ({"provider": "gvisor"}, "runtime_class_name"),
    ({"provider": "harbor", "runtime_class_name": "gvisor"}, "runtime_class_name"),
    ({"provider": "k8s", "runtime_class_name": ""}, "runtime_class_name"),
    ({"provider": "warm_pool", "backend": "docker"}, "backend"),
])
def test_invalid_sandbox_choices(settings: dict, field: str) -> None:
    """Reject mixed settings and identify the invalid field before constructing clients."""
    with pytest.raises(ValueError, match=field):
        build_sandbox_provider(settings)


async def test_stateless_pool_rejects_workspace_consumers() -> None:
    """Reject workflows that would silently lose files between commands."""
    async with httpx.AsyncClient() as client:
        pool = StatelessCodePoolProvider("http://pool.test", http_client=client)
        with pytest.raises(ValueError, match="persistent workspace"):
            SandboxEnvironment(pool, verifier=lambda ctx: RewardResult(reward=1.0))
        with pytest.raises(ValueError, match="persistent workspace"):
            CleanRoomVerifier(pool, scorer=lambda outcome: RewardResult(reward=1.0), verify_command="true")
        with pytest.raises(ValueError, match="persistent workspace"):
            WarmPoolBroker(pool)


async def test_provider_isolation_contracts() -> None:
    """Reject unbounded leases, reserved pod labels and unaudited public egress."""
    with pytest.raises(ValueError, match="lease_ttl_s"):
        SandboxSpec(lease_ttl_s=float("inf"))
    for key in ("network-mode", "sandbox-id", "network mode"):
        with pytest.raises(ValueError, match="label"):
            build_hardened_pod_manifest("sample", SandboxSpec(labels={key: "spoof"}))
    with pytest.raises(ValueError, match="egress_proxy"):
        await HarborSandboxProvider().acquire(SandboxSpec(network_mode="egress_proxy"))


async def test_prefetch_replaces_aging_standbys_and_matches_task_specs(tmp_path: Path) -> None:
    """Exercise HTTP prefetch with real local sandboxes in tmp_path and a controlled clock."""
    now = [100.0]
    backing = LocalSubprocessSandboxProvider(base_dir=tmp_path, clock=lambda: now[0])
    broker = WarmPoolBroker(backing, clock=lambda: now[0])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=broker.app), base_url="http://wp") as http:
        client = WarmPoolSandboxProvider("http://wp", http_client=http)
        await client.prefetch_images(["local"])
        now[0] += 601
        results = await asyncio.gather(client.prefetch_images(["local"]), client.prefetch_images(["local"]))
        assert sum(r["warmed"] for r in results) == backing.active_count == 1
        await client.prefetch_images(["local"], lease_ttl_s=1800)
        task = SandboxSpec(lease_ttl_s=1800, labels={"task_id": "test"})
        await client.prefetch_images([task])
        assert broker.standby_count == backing.active_count == 2
        for spec in (task, SandboxSpec(lease_ttl_s=1800)):
            handle = await client.acquire(spec)
            assert handle.lease_expires_at == now[0] + 1800
            await client.release(handle)
        assert broker.metrics.warm_pool_hits == 2
    await broker.shutdown()
    assert backing.active_count == 0


async def test_warm_pool_matches_workspace_and_caps_lease(tmp_path: Path) -> None:
    """Reserve enough lifetime for each borrower, using real workspaces under tmp_path."""
    now = [100.0]
    backing = LocalSubprocessSandboxProvider(base_dir=tmp_path, clock=lambda: now[0])
    broker = WarmPoolBroker(backing, clock=lambda: now[0])
    try:
        spec = SandboxSpec(lease_ttl_s=30)
        assert await broker.prewarm_image("local", base_spec=spec) == 1
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=broker.app), base_url="http://wp.local") as http:
            client = WarmPoolSandboxProvider("http://wp.local", http_client=http)
            different = await client.acquire(SandboxSpec(labels={"team": "another"}))
            await client.release(different, dirty=True)
            assert broker.metrics.warm_pool_misses == 1
            now[0] += 25
            handle = await client.acquire(SandboxSpec(lease_ttl_s=600))
            assert broker.metrics.warm_pool_misses == 2
            assert handle.lease_expires_at == now[0] + 600
            short = await client.acquire(SandboxSpec(lease_ttl_s=4))
            assert broker.metrics.warm_pool_hits == 1
            assert short.lease_expires_at == now[0] + 4
            await client.release(short)
            now[0] += 10
            assert (await client.exec(handle, "true")).exit_code == 0
            await client.release(handle)
            await broker.prewarm_image("local")
            now[0] += 595
            fresh = await client.acquire(SandboxSpec())
            assert broker.metrics.warm_pool_hits == 2
            assert fresh.lease_expires_at == now[0] + 600
            await client.release(fresh)
    finally:
        await broker.shutdown()


@pytest.mark.parametrize(
    "body",
    [
        {},
        [],
        {"status": "Success"},
        {"run_result": {}},
        {"run_result": "invalid", "exit_code": 0},
        {"compile_result": {"return_code": 0}, "run_result": None},
        {"run_result": {"status": "Error", "return_code": None}},
        {"status": "SandboxError", "run_result": {"return_code": 0}},
        {"status": "Failed", "run_result": {"return_code": 0}},
        {"exit_code": 0, "return_code": 1},
        {"status": "Success", "exit_code": 1},
        {"exit_code": False},
        {"return_code": 0, "stdout": []},
        {"timed_out": "false", "exit_code": 0},
    ],
)
async def test_code_pool_rejects_ambiguous_responses(body: object) -> None:
    """Ensure an HTTP 200 body without reliable execution evidence is a protocol failure."""
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=body))
    async with httpx.AsyncClient(transport=transport) as client:
        pool = StatelessCodePoolProvider("http://pool.test", http_client=client)
        with pytest.raises(httpx.RemoteProtocolError):
            await pool.run_code("pass")


@pytest.mark.parametrize(
    "body,expected",
    [
        ({"status": "Success", "run_result": {"status": "Finished", "return_code": 0}}, 0),
        ({"status": "Failed", "run_result": {"status": "Finished", "return_code": 2}}, 2),
        ({"exit_code": 0, "stdout": "done"}, 0),
    ],
)
async def test_code_pool_accepts_execution_results(body: dict, expected: int) -> None:
    """Confirm nested or flat body yields the expected exit code for a completed command."""
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=body))
    async with httpx.AsyncClient(transport=transport) as client:
        pool = StatelessCodePoolProvider("http://pool.test", http_client=client)
        assert (await pool.run_code("pass")).exit_code == expected


async def test_warm_pool_admission_does_not_wait_for_expired_command(tmp_path: Path) -> None:
    """Allow another lease under tmp_path while an expired command still holds its own lock."""
    now = [0.0]
    running, finish = asyncio.Event(), asyncio.Event()

    class SlowBackend(LocalSubprocessSandboxProvider):
        async def exec(self, *args, **kwargs):
            """Run the command in args with kwargs and hold the result until finish is set."""
            result = await super().exec(*args, **kwargs)
            running.set()
            await finish.wait()
            return result

    backing = SlowBackend(base_dir=tmp_path, clock=lambda: now[0])
    broker = WarmPoolBroker(backing, max_active_sandboxes=2, clock=lambda: now[0])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=broker.app), base_url="http://wp") as http:
        client = WarmPoolSandboxProvider("http://wp", http_client=http)
        first = await client.acquire(SandboxSpec(lease_ttl_s=10))
        command = asyncio.create_task(client.exec(first, "true"))
        try:
            await asyncio.wait_for(running.wait(), 2)
            now[0] += 11
            second = await asyncio.wait_for(client.acquire(SandboxSpec()), 1)
            await client.release(second)
            # The broker still owns cleanup if the caller gives up while exec holds the lock.
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(client.release(first), 0.05)
        finally:
            finish.set()
            await command
            await broker.reap_expired()
            await broker.shutdown()
    assert backing.active_count == 0


async def test_warm_pool_bounds_standbys_across_concurrent_specs(tmp_path: Path) -> None:
    """Bound simultaneous starts and ready leases under tmp_path, then reuse a freed slot."""
    backing = LocalSubprocessSandboxProvider(base_dir=tmp_path)
    broker = WarmPoolBroker(backing, max_active_sandboxes=2)
    specs = [SandboxSpec(image=f"img-{i}") for i in range(8)]
    try:
        added = await asyncio.gather(*(broker.prefetch_images([spec]) for spec in specs))
        assert sum(added) == broker.standby_count == backing.active_count == 2
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=broker.app), base_url="http://wp") as http:
            client = WarmPoolSandboxProvider("http://wp", http_client=http)
            handle = await client.acquire(specs[added.index(1)])
            assert await broker.prewarm_image("extra", count=10) == 1
            await client.release(handle)
            assert broker.standby_count == backing.active_count == 2
    finally:
        await broker.shutdown()
    assert backing.active_count == 0
