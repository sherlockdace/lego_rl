"""Phase 3 contract tests for large-scale sandbox providers:
- Tier-1 StatelessCodePoolProvider (SandboxFusion-compatible /run_code)
- Tier-2 WarmPoolBroker + WarmPoolSandboxProvider (hits, prefetch, 503 backpressure,
  orphan Lease Reaper, Prometheus /metrics, and drop-in CleanRoomCodingEnvironment)
- Hardened K8sSandboxProvider (gVisor runtimeClassName, default-deny egress, limits)
- Factory wiring for clean_room_coding + code_pool / warm_pool / k8s configs
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from lego_rl.adapters.verl import build_env_registry_from_lego_config
from lego_rl.env import Action, TaskSpec, ToolCall, TrajectorySummary, VerifyStatus
from lego_rl.sandbox import (
    CleanRoomCodingEnvironment,
    K8sSandboxProvider,
    LocalSubprocessSandboxProvider,
    SandboxSpec,
    StatelessCodePoolProvider,
    WarmPoolBroker,
    WarmPoolSandboxProvider,
    build_hardened_pod_manifest,
)


async def test_stateless_code_pool_provider_sandboxfusion_protocol() -> None:
    app = FastAPI()
    seen: list[dict[str, Any]] = []

    @app.post("/run_code")
    async def run_code(body: dict[str, Any]) -> dict[str, Any]:
        seen.append(body)
        if "SLEEP" in body["code"]:
            return {"status": "Failed", "run_result": {"status": "TimeLimitExceeded", "stdout": "", "stderr": "tle", "return_code": -1}}
        return {
            "status": "Success",
            "run_result": {
                "status": "Finished",
                "stdout": "OK:" + ("X" * 100),
                "stderr": "",
                "return_code": 0,
            },
        }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://codepool.local") as http_client:
        provider = StatelessCodePoolProvider(
            "http://codepool.local",
            default_language="python",
            http_client=http_client,
        )
        # Direct stateless run_code()
        direct = await provider.run_code("print(1+1)", language="python", max_output_bytes=32)
        assert direct.exit_code == 0
        assert direct.truncated is True
        assert "truncated to 32 bytes" in direct.stdout

        # Full SandboxProvider SPI with staged files + timeout
        handle = await provider.acquire(SandboxSpec(image="python:3.12", max_output_bytes=64))
        assert provider.active_count == 1
        await provider.upload_bytes(handle, "helper.py", b"X = 42\n")
        assert await provider.download_bytes(handle, "helper.py") == b"X = 42\n"

        res = await provider.exec(handle, "import helper; print(helper.X)")
        assert res.exit_code == 0
        assert "helper.py" in seen[-1]["files"]

        tle = await provider.exec(handle, "SLEEP")
        assert tle.timed_out is True

        await provider.release(handle)
        assert provider.active_count == 0


async def test_warm_pool_broker_hits_prefetch_backpressure_reaper_metrics_and_clean_room(
    tmp_path: Path,
) -> None:
    now = [1000.0]
    backend = LocalSubprocessSandboxProvider(base_dir=tmp_path / "backend", clock=lambda: now[0])
    broker = WarmPoolBroker(
        backend,
        max_active_sandboxes=2,
        warm_pool_targets={"python:3.12": 2},
        clock=lambda: now[0],
    )
    await broker.prewarm_image("python:3.12", 2)
    assert broker.standby_count == 2

    transport = httpx.ASGITransport(app=broker.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://broker.local") as http_client:
        client = WarmPoolSandboxProvider("http://broker.local", http_client=http_client)

        # Acquire 2 sandboxes -> 100% warm-pool hits!
        h1 = await client.acquire(SandboxSpec(image="python:3.12", lease_ttl_s=20.0))
        h2 = await client.acquire(SandboxSpec(image="python:3.12", lease_ttl_s=20.0))
        assert broker.metrics.warm_pool_hits == 2
        assert broker.metrics.warm_pool_hit_rate == 1.0
        assert broker.active_count == 2

        # 3rd concurrent acquire triggers fast 503 backpressure!
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await client.acquire(SandboxSpec(image="python:3.12", lease_ttl_s=20.0))
        assert exc_info.value.response.status_code == 503

        # Clean release (dirty=False) returns h1 to standby pool; h2 leaks and gets reaped!
        await client.release(h1, dirty=False)
        assert broker.standby_count == 1
        assert broker.active_count == 1

        now[0] += 30.0
        reaped = await broker.reap_expired()
        assert reaped == 1
        assert broker.metrics.reaper_killed_orphans == 1
        assert broker.active_count == 0

        # Prefetch hint warms a new image
        pf = await client.prefetch_images(["swe/repo-a:v1"], count_per_image=1)
        assert pf["warmed"] == 1

        # Prometheus /metrics endpoint exposes required gauges/counters
        prom_text = (await http_client.get("/metrics")).text
        assert "lego_sandbox_warm_pool_hit_rate" in prom_text
        assert "lego_sandbox_reaper_killed_orphans_total 1" in prom_text

        # Drop-in integration: Phase 2 CleanRoomCodingEnvironment runs unmodified on WarmPoolSandboxProvider!
        hidden_test = "#!/bin/sh\npython3 -c 'import m; assert m.double(5) == 10'\n"
        swe_task = TaskSpec(
            task_id="wp-swe",
            domain="swe",
            prompt=[{"role": "user", "content": "Fix m.py"}],
            sandbox_spec={"image": "python:3.12", "lease_ttl_s": 60.0},
            ground_truth={
                "hidden_tests": {"tests/test.sh": base64.b64encode(hidden_test.encode()).decode("ascii")},
                "test_command": "sh tests/test.sh",
            },
            metadata={
                "initial_files": {"m.py": "def double(x):\n    return x\n"},
                "setup_command": (
                    "git init -q && git config user.email t@lego.rl && "
                    "git config user.name t && git add m.py && git commit -q -m init"
                ),
            },
        )
        env = CleanRoomCodingEnvironment(client)
        await env.reset(swe_task)
        await env.step(
            Action(
                raw_text="fix",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "printf 'def double(x):\\n    return x * 2\\n' > m.py"},
                    )
                ],
                stop_reason="tool_calls",
            )
        )
        await env.step(Action(raw_text="done", stop_reason="stop"))
        res = await env.verify(TrajectorySummary(task_id="wp-swe", final_text="done"))
        assert res.status == VerifyStatus.OK
        assert res.reward == 1.0
        assert res.success is True
        assert broker.active_count == 0

    await broker.shutdown()
    assert backend.active_count == 0


async def test_k8s_sandbox_provider_hardened_manifest_and_lifecycle() -> None:
    created_manifests: list[dict[str, Any]] = []
    deleted_pods: list[str] = []
    pod_files: dict[str, bytes] = {}

    class _FakeK8sBackend:
        async def create_pod(self, namespace: str, manifest: dict[str, Any], timeout_s: float) -> None:
            created_manifests.append(manifest)

        async def exec_in_pod(
            self,
            namespace: str,
            pod_name: str,
            command: str,
            *,
            timeout_s: float,
        ) -> tuple[bytes, bytes, int, bool]:
            if "base64 -d >" in command:
                # Extract base64 payload and store
                b64_part = command.split("printf '%s' ")[1].split(" | base64 -d")[0].strip("'")
                pod_files["file"] = base64.b64decode(b64_part.encode("ascii"))
                return b"", b"", 0, False
            if command.startswith("base64 <"):
                return base64.b64encode(pod_files["file"]), b"", 0, False
            return f"ran:{command}".encode("utf-8"), b"", 0, False

        async def delete_pod(self, namespace: str, pod_name: str) -> None:
            deleted_pods.append(pod_name)

    spec = SandboxSpec(
        image="swe/django:v1",
        cpu_cores=2.0,
        memory_mb=4096,
        disk_mb=8192,
        network_mode="none",
        labels={"task_id": "django-1"},
    )
    manifest = build_hardened_pod_manifest("pod-1", spec, runtime_class_name="gvisor")
    assert manifest["spec"]["runtimeClassName"] == "gvisor"
    assert manifest["spec"]["automountServiceAccountToken"] is False
    assert manifest["metadata"]["labels"]["lego-rl.io/network-mode"] == "none"
    container = manifest["spec"]["containers"][0]
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert container["resources"]["limits"] == {
        "cpu": "2",
        "memory": "4096Mi",
        "ephemeral-storage": "8192Mi",
    }

    provider = K8sSandboxProvider(namespace="sandboxes", runtime_class_name="kata", backend=_FakeK8sBackend())
    handle = await provider.acquire(spec)
    assert handle.provider == "k8s:kata"
    assert created_manifests[0]["spec"]["runtimeClassName"] == "kata"

    await provider.upload_bytes(handle, "/workspace/patch.diff", b"diff-data")
    assert await provider.download_bytes(handle, "/workspace/patch.diff") == b"diff-data"

    exec_res = await provider.exec(handle, "pytest -q", cwd="/workspace", env={"CI": "1"})
    assert exec_res.exit_code == 0
    assert "cd /workspace && export CI=1 && pytest -q" in exec_res.stdout

    # Idempotent release
    await provider.release(handle)
    await provider.release(handle)
    assert len(deleted_pods) == 1
    assert provider.active_count == 0


def test_factory_builds_phase3_sandbox_providers_and_clean_room_env() -> None:
    lego_cfg = {
        "environments": {
            "swe_bench": {
                "type": "clean_room_coding",
                "sandbox": {"provider": "warm_pool", "endpoint": "http://broker:8090"},
            },
            "livecode": {
                "type": "harbor_task",
                "sandbox": {"provider": "code_pool", "endpoint": "http://sandbox-fusion:8080"},
            },
        }
    }
    registry, default_domain = build_env_registry_from_lego_config(lego_cfg)
    assert default_domain == "swe_bench"
    assert set(registry.list_group_builders()) == {"swe_bench", "livecode"}
