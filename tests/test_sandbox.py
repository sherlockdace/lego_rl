"""Contract tests for SandboxProvider SPI, LocalSubprocess, Harbor, and anti-hacking verify."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from lego_rl.env import Action, StepStatus, ToolCall, TrajectorySummary, VerifyStatus
from lego_rl.sandbox import (
    HarborSandboxProvider,
    HarborTaskAdapter,
    HarborTaskEnvironment,
    LocalSubprocessSandboxProvider,
    SandboxSpec,
)


async def test_local_subprocess_sandbox_exec_timeout_truncation_and_reaper(tmp_path: Path) -> None:
    now = [1000.0]
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path, clock=lambda: now[0])
    spec = SandboxSpec(lease_ttl_s=30.0, max_output_bytes=32)

    handle = await provider.acquire(spec)
    assert provider.active_count == 1

    # Upload / download + path-traversal defense
    await provider.upload_bytes(handle, "sub/hello.txt", b"world")
    assert await provider.download_bytes(handle, "sub/hello.txt") == b"world"
    with pytest.raises(ValueError, match="escapes sandbox root"):
        await provider.upload_bytes(handle, "../escape.txt", b"bad")

    # Bounded output truncation
    res = await provider.exec(handle, "python3 -c \"print('A' * 200)\"")
    assert res.exit_code == 0
    assert res.timed_out is False
    assert res.truncated is True
    assert "truncated to 32 bytes" in res.stdout

    # Command timeout
    timeout_res = await provider.exec(handle, "python3 -c 'import time; time.sleep(5)'", timeout_s=0.1)
    assert timeout_res.timed_out is True
    assert timeout_res.exit_code == -1

    # Lease expiration reaper destroys sandbox cleanly
    now[0] += 40.0
    reaped = await provider.reap_expired()
    assert reaped == 1
    assert provider.active_count == 0
    # Idempotent release after reap
    await provider.release(handle)


async def test_harbor_sandbox_provider_adapter() -> None:
    @dataclass
    class _RawExec:
        stdout: str
        stderr: str = ""
        return_code: int = 0
        timed_out: bool = False

    class _FakeHarborBackend:
        def __init__(self) -> None:
            self.started = False
            self.stopped = False
            self.files: dict[str, bytes] = {}

        async def start(self, force_build: bool = False) -> None:
            self.started = True

        async def exec(self, command: str, *, cwd=None, env=None, timeout_sec=None) -> _RawExec:
            return _RawExec(stdout=f"ran:{command}" + "x" * 100, return_code=0)

        async def upload_file(self, source_path: str | Path, target_path: str) -> None:
            self.files[target_path] = Path(source_path).read_bytes()

        async def download_file(self, source_path: str, target_path: str | Path) -> None:
            Path(target_path).write_bytes(self.files[source_path])

        async def stop(self, delete: bool = True) -> None:
            self.stopped = True

    created: list[_FakeHarborBackend] = []

    def factory(_spec: SandboxSpec) -> _FakeHarborBackend:
        b = _FakeHarborBackend()
        created.append(b)
        return b

    provider = HarborSandboxProvider(backend_factory=factory, backend_name="modal")
    handle = await provider.acquire(SandboxSpec(image="ubuntu:24.04", max_output_bytes=40))
    assert handle.provider == "harbor:modal"
    assert created[0].started is True

    await provider.upload_bytes(handle, "/app/data.txt", b"abc123")
    assert await provider.download_bytes(handle, "/app/data.txt") == b"abc123"

    exec_res = await provider.exec(handle, "echo hi")
    assert exec_res.exit_code == 0
    assert exec_res.truncated is True

    await provider.release(handle)
    assert created[0].stopped is True
    assert provider.active_count == 0


async def test_harbor_task_post_rollout_test_injection_anti_hacking(tmp_path: Path) -> None:
    # Create a minimal Harbor task directory with hidden tests/test.sh
    task_dir = tmp_path / "create-hello"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "instruction.md").write_text("Create a file named answer.txt containing '42'.", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'task_id = "create-hello"\n[environment]\ndocker_image = "python:3.12-slim"\n',
        encoding="utf-8",
    )
    (task_dir / "tests" / "test.sh").write_text(
        '#!/bin/sh\ntest "$(cat answer.txt)" = "42"\n',
        encoding="utf-8",
    )

    task = HarborTaskAdapter.load_task_dir(task_dir)
    assert task.task_id == "create-hello"
    assert task.domain == "terminal_bench"
    assert "tests/test.sh" in task.ground_truth["hidden_tests"]
    assert "test.sh" not in task.prompt[0]["content"]

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sandboxes")
    env = HarborTaskEnvironment(provider, exec_timeout_s=0.2)
    try:
        obs, tools = await env.reset(task)
        assert [t.name for t in tools] == ["bash"]
        assert "42" in obs.messages[0]["content"]

        # Step 1: Model attempts to peek at hidden tests -> MUST NOT exist during rollout!
        peek = await env.step(
            Action(
                raw_text="ls tests",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": "test -e tests/test.sh"})],
                stop_reason="tool_calls",
            )
        )
        assert peek.status == StepStatus.OK
        assert "[exit_code=1]" in peek.observation.messages[0]["content"]

        # Step 2: Command timeout inside sandbox classifies as StepStatus.TIMEOUT (NOT INFRA_ERROR!)
        hang = await env.step(
            Action(
                raw_text="hang",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="bash",
                        arguments={"command": "python3 -c 'import time; time.sleep(2)'"},
                    )
                ],
                stop_reason="tool_calls",
            )
        )
        assert hang.status == StepStatus.TIMEOUT
        assert hang.done is False

        # Step 3: Model solves the task legitimately
        solve = await env.step(
            Action(
                raw_text="write answer",
                tool_calls=[ToolCall(id="c3", name="bash", arguments={"command": "printf '42' > answer.txt"})],
                stop_reason="tool_calls",
            )
        )
        assert solve.status == StepStatus.OK

        # Step 4: Model finishes
        done_step = await env.step(Action(raw_text="Done!", stop_reason="stop"))
        assert done_step.done is True

        # Verify: hidden tests are injected NOW and succeed!
        reward = await env.verify(TrajectorySummary(task_id=task.task_id, final_text="Done!"))
        assert reward.status == VerifyStatus.OK
        assert reward.reward == 1.0
        assert reward.success is True
    finally:
        await env.close()
        assert provider.active_count == 0
