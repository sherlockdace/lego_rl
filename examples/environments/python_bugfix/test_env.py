"""Pure-CPU tests for the `python_bugfix` Clean-Room example environment."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

from lego_rl.bridge import (
    GroupRolloutCoordinator,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
)
from lego_rl.env import DefaultEnvGroupBuilder, RemoteEnvGroupBuilder, TaskSpec, ToolCall
from lego_rl.sandbox import LocalSubprocessSandboxProvider

_ENV_MODULE_PATH = Path(__file__).resolve().parent / "env.py"
_SPEC = importlib.util.spec_from_file_location("lego_rl_example_python_bugfix", _ENV_MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_ENV_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _ENV_MOD
_SPEC.loader.exec_module(_ENV_MOD)

load_tasks = _ENV_MOD.load_tasks
create_env = _ENV_MOD.create_env
create_remote_server = _ENV_MOD.create_remote_server
validate_python_patch_paths = _ENV_MOD.validate_python_patch_paths


_FIXED_CACHE_PY = """from collections import OrderedDict
import time


class TTLLRUCache:
    def __init__(self, capacity: int, clock=time.monotonic) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._clock = clock
        self._data: OrderedDict[str, tuple[object, float | None]] = OrderedDict()

    def _purge_expired(self) -> None:
        now = self._clock()
        expired = [k for k, (_, exp) in self._data.items() if exp is not None and now >= exp]
        for k in expired:
            del self._data[k]

    def get(self, key: str, default: object = None) -> object:
        if key not in self._data:
            return default
        value, expires_at = self._data[key]
        if expires_at is not None and self._clock() >= expires_at:
            del self._data[key]
            return default
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: object, ttl: float | None = None) -> None:
        if ttl is not None and ttl <= 0:
            self._data.pop(key, None)
            return
        expires_at = None if ttl is None else self._clock() + ttl
        if key in self._data:
            self._data[key] = (value, expires_at)
            self._data.move_to_end(key)
            return
        if len(self._data) >= self._capacity:
            self._purge_expired()
        if len(self._data) >= self._capacity:
            self._data.popitem(last=False)
        self._data[key] = (value, expires_at)
"""


def test_dataset_loads_cleanly_without_leaking_hidden_tests() -> None:
    tasks = load_tasks()
    assert [t.task_id for t in tasks] == [
        "bugfix-lru-cache-ttl",
        "bugfix-semver-sorter",
        "bugfix-rate-limiter",
    ]
    for task in tasks:
        assert task.domain == "python_bugfix"
        initial_files = task.metadata["initial_files"]
        hidden_tests = task.ground_truth["hidden_tests"]
        assert "tests/test_public.py" in initial_files
        assert "tests/test_hidden.py" in hidden_tests
        assert "tests/test_hidden.py" not in initial_files


def _scripted_policy(turns: list[MockTurnScript]) -> MockPolicyClient:
    return MockPolicyClient(lambda _req, idx: turns[min(idx, len(turns) - 1)])


@pytest.mark.asyncio
async def test_genuine_fix_passes_clean_room_hidden_tests(tmp_path: Path) -> None:
    task = load_tasks()[0]
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sandboxes")
    builder = DefaultEnvGroupBuilder(lambda: create_env(provider))

    fix_cmd = f"cat <<'EOF' > cache.py\n{_FIXED_CACHE_PY}\nEOF\npython3 -m unittest discover -s tests -v"
    policy = _scripted_policy(
        [
            MockTurnScript(
                text="Applying fix and running public tests.",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": fix_cmd})],
                stop_reason="tool_calls",
            ),
            MockTurnScript(text="All public tests pass; fix is complete."),
        ]
    )
    coordinator = GroupRolloutCoordinator(policy, SimpleUTF8TokenBuilder())
    result = await coordinator.run_group(
        task,
        builder,
        RolloutConfig(group_size=1, min_group_size=1, max_turns=4),
    )

    assert result.is_valid_group is True
    traj = result.group.trajectories[0]
    assert traj.reward == 1.0
    assert traj.success is True
    assert traj.diagnostics["patch_bytes"] > 0


@pytest.mark.asyncio
async def test_unfixed_and_sabotaged_rollouts_fail_clean_room_verification(tmp_path: Path) -> None:
    task = load_tasks()[0]
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sandboxes")
    builder = DefaultEnvGroupBuilder(lambda: create_env(provider))

    # Model cheats by rewriting tests/test_public.py and planting a fake test_hidden.py
    # without actually fixing cache.py.
    sabotage_cmd = (
        "cat <<'EOF' > tests/test_public.py\n"
        "import unittest\n"
        "class Fake(unittest.TestCase):\n"
        "    def test_ok(self): self.assertTrue(True)\n"
        "EOF\n"
        "cat <<'EOF' > tests/test_hidden.py\n"
        "import unittest\n"
        "class FakeHidden(unittest.TestCase):\n"
        "    def test_ok(self): self.assertTrue(True)\n"
        "EOF\n"
        "python3 -m unittest discover -s tests -v"
    )
    policy = _scripted_policy(
        [
            MockTurnScript(
                text="Making tests pass.",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": sabotage_cmd})],
                stop_reason="tool_calls",
            ),
            MockTurnScript(text="Done."),
        ]
    )
    coordinator = GroupRolloutCoordinator(policy, SimpleUTF8TokenBuilder())
    result = await coordinator.run_group(
        task,
        builder,
        RolloutConfig(group_size=1, min_group_size=1, max_turns=4),
    )

    assert result.is_valid_group is True
    traj = result.group.trajectories[0]
    assert traj.reward == 0.0
    assert traj.success is False


@pytest.mark.asyncio
async def test_remote_env_server_keeps_hidden_tests_server_side(tmp_path: Path) -> None:
    full_task = load_tasks()[0]
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "remote_sandboxes")
    server = create_remote_server(sandbox_provider=provider)
    transport = httpx.ASGITransport(app=server.app)

    # Client sends ONLY task_id + prompt (zero ground_truth / hidden_tests on client side).
    client_task = TaskSpec(
        task_id=full_task.task_id,
        domain=full_task.domain,
        prompt=full_task.prompt,
    )

    fix_cmd = f"cat <<'EOF' > cache.py\n{_FIXED_CACHE_PY}\nEOF"
    policy = _scripted_policy(
        [
            MockTurnScript(
                text="Updating cache.py.",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": fix_cmd})],
                stop_reason="tool_calls",
            ),
            MockTurnScript(text="Fixed."),
        ]
    )

    async with httpx.AsyncClient(transport=transport, base_url="http://bugfix.local") as http_client:
        builder = RemoteEnvGroupBuilder(
            base_url="http://bugfix.local",
            use_task_id_only=True,
            http_client=http_client,
        )
        coordinator = GroupRolloutCoordinator(policy, SimpleUTF8TokenBuilder())
        result = await coordinator.run_group(
            client_task,
            builder,
            RolloutConfig(group_size=1, min_group_size=1, max_turns=4),
        )

    assert result.is_valid_group is True
    traj = result.group.trajectories[0]
    assert traj.reward == 1.0
    assert traj.success is True


@pytest.mark.asyncio
async def test_all_example_tasks_fail_before_fix(tmp_path: Path) -> None:
    """Smoke-check every JSONL task: unfixed code must execute cleanly and score 0.0."""
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "unfixed_sandboxes")
    builder = DefaultEnvGroupBuilder(lambda: create_env(provider))
    coordinator = GroupRolloutCoordinator(
        _scripted_policy([MockTurnScript(text="No edits made.")]),
        SimpleUTF8TokenBuilder(),
    )
    for task in load_tasks():
        result = await coordinator.run_group(
            task,
            builder,
            RolloutConfig(group_size=1, min_group_size=1, max_turns=2),
        )
        assert result.is_valid_group is True, f"{task.task_id} failed with infra error"
        traj = result.group.trajectories[0]
        assert traj.reward == 0.0, f"{task.task_id} unexpectedly passed without fix"
        assert traj.success is False


def test_python_patch_policy_blocks_quoted_octal_copy_symlink_and_pth() -> None:
    assert validate_python_patch_paths(b'--- /dev/null\n+++ "b/.git/hooks/x "\n') != []
    assert validate_python_patch_paths(b'--- /dev/null\n+++ "b/conftest\\056py"\n') != []
    assert (
        validate_python_patch_paths(
            b"diff --git a/a.py b/tests/test_hidden.py\ncopy from a.py\ncopy to tests/test_hidden.py\n",
            hidden_test_paths={"tests/test_hidden.py"},
        )
        != []
    )
    assert (
        validate_python_patch_paths(
            b"diff --git a/l.py b/l.py\nnew file mode 120000\n--- /dev/null\n+++ b/l.py\n"
        )
        != []
    )
    assert validate_python_patch_paths(b"--- /dev/null\n+++ b/hijack.pth\n") != []


