"""Pure-CPU end-to-end test for the `harness_coding` streaming Agent Harness example."""

from __future__ import annotations

import base64
import importlib.util
import sys
from pathlib import Path

import pytest

from lego_rl.bridge import (
    GroupRolloutCoordinator,
    HarnessEnvironment,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
    TrajectoryPacker,
)
from lego_rl.env import DefaultEnvGroupBuilder, TaskSpec, ToolCall
from lego_rl.sandbox import LocalSubprocessSandboxProvider

_MOD_PATH = Path(__file__).resolve().parent / "harness.py"
_SPEC = importlib.util.spec_from_file_location("lego_rl_example_harness_coding", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


@pytest.mark.asyncio
async def test_streaming_harness_coding_e2e_continuous_tito_and_clean_room(tmp_path: Path) -> None:
    task = TaskSpec(
        task_id="harness-ex-1",
        domain="harness_coding",
        prompt=[{"role": "user", "content": "Fix `mul(a, b)` in `math_ops.py`."}],
        ground_truth={
            "hidden_tests": {
                "tests/test_hidden.py": _b64(
                    "import unittest\n"
                    "from math_ops import mul\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_mul(self):\n"
                    "        self.assertEqual(mul(3, 4), 12)\n"
                    "        self.assertEqual(mul(-2, 5), -10)\n"
                )
            },
            "test_command": 'python3 -m unittest discover -s tests -p "test_hidden.py"',
        },
        metadata={
            "initial_files": {"math_ops.py": "def mul(a, b):\n    return a + b\n"},
            "setup_command": (
                "git init -q && git config user.email dev@lego-rl.local && "
                "git config user.name dev && git add -A && git commit -q -m init"
            ),
        },
    )

    def responder(_req, turn_idx: int) -> MockTurnScript:
        if turn_idx == 0:
            return MockTurnScript(
                text="",
                tool_calls=[
                    ToolCall(
                        id="call_fix",
                        name="bash",
                        arguments={"command": "printf 'def mul(a, b):\\n    return a * b\\n' > math_ops.py"},
                    )
                ],
                stop_reason="tool_calls",
            )
        return MockTurnScript(text="Fixed `mul` in `math_ops.py`.", stop_reason="stop")

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx")
    builder = DefaultEnvGroupBuilder(
        lambda: HarnessEnvironment(_MOD.create_harness(provider), use_tcp_server=False)
    )
    tokenizer = SimpleUTF8TokenBuilder()
    coordinator = GroupRolloutCoordinator(MockPolicyClient(responder, tokenizer=tokenizer), tokenizer)

    result = await coordinator.run_group(
        task,
        builder,
        RolloutConfig(group_size=1, min_group_size=1, max_turns=4),
    )
    assert result.is_valid_group is True
    traj = result.group.trajectories[0]
    assert traj.reward == 1.0
    assert traj.success is True
    assert len(traj.turns) == 2

    packed = TrajectoryPacker().pack_trajectory(traj)
    assert len(packed) == 1
    assert packed[0].num_turns == 2
