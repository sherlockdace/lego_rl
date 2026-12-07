"""Pure-CPU tests for the `deepcoder` environment, data normalizer, and verl factory wiring."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from lego_rl.adapters.verl.factory import build_env_registry_from_lego_config
from lego_rl.adapters.verl.manager import prompt_dict_to_task_spec
from lego_rl.bridge import (
    GroupRolloutCoordinator,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
)
from lego_rl.env import DefaultEnvGroupBuilder
from lego_rl.provenance import TrajectoryStatus
from lego_rl.sandbox import LocalSubprocessSandboxProvider

_DIR = Path(__file__).resolve().parent


def _load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_PREP = _load_local_module("lego_rl_example_deepcoder_prepare", _DIR / "prepare_data.py")
_ENV = _load_local_module("lego_rl_example_deepcoder_env", _DIR / "env.py")


def _scripted_policy(text: str) -> MockPolicyClient:
    return MockPolicyClient(lambda _req, _idx: MockTurnScript(text=text))


def test_normalize_deepcoder_heterogeneous_test_formats() -> None:
    # 1. TACO dict stdio format
    taco = _PREP.normalize_deepcoder_tests(
        '{"inputs": ["1 2\\n", "3 4\\n"], "outputs": ["3\\n", "7\\n"]}',
        max_cases=1,
    )
    assert taco == {"mode": "stdio", "fn_name": None, "cases": [{"input": "1 2\n", "output": "3\n"}]}

    # 2. LCB dict functional format
    lcb = _PREP.normalize_deepcoder_tests(
        {"inputs": [[[1, 2], 3]], "outputs": [[0, 1]], "fn_name": "twoSum"},
    )
    assert lcb["mode"] == "functional"
    assert lcb["fn_name"] == "twoSum"
    assert len(lcb["cases"]) == 1

    # 3. PrimeIntellect list format
    pi = _PREP.normalize_deepcoder_tests(
        [{"type": "stdin_stdout", "input": "5\n", "output": "10\n"}],
    )
    assert pi == {"mode": "stdio", "fn_name": None, "cases": [{"input": "5\n", "output": "10\n"}]}


@pytest.mark.asyncio
async def test_stdio_task_pass_wrong_and_timeout(tmp_path: Path) -> None:
    row = _PREP._smoke_rows()[0]
    task = prompt_dict_to_task_spec({**row, "uid": "u-stdio", "raw_prompt": row["prompt"]})
    assert task.domain == "deepcoder"

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx_stdio")
    builder = DefaultEnvGroupBuilder(lambda: _ENV.create_env(provider, per_case_timeout_s=1.0, verify_timeout_s=5.0))

    # Correct Kadane solution -> reward 1.0
    ok_code = (
        "```python\n"
        "import sys\n"
        "data = list(map(int, sys.stdin.read().split()))\n"
        "nums = data[1:1 + data[0]]\n"
        "best = cur = nums[0]\n"
        "for x in nums[1:]:\n"
        "    cur = max(x, cur + x)\n"
        "    best = max(best, cur)\n"
        "print(best)\n"
        "```"
    )
    ok_res = await GroupRolloutCoordinator(_scripted_policy(ok_code), SimpleUTF8TokenBuilder()).run_group(
        task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert ok_res.is_valid_group is True
    assert ok_res.group.trajectories[0].reward == 1.0
    assert ok_res.group.trajectories[0].success is True

    # Buggy solution (fails all-negative case) -> reward 0.0
    bad_code = "```python\nprint(0)\n```"
    bad_res = await GroupRolloutCoordinator(_scripted_policy(bad_code), SimpleUTF8TokenBuilder()).run_group(
        task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert bad_res.is_valid_group is True
    assert bad_res.group.trajectories[0].reward == 0.0

    # Infinite loop -> reward 0.0 (task failure, NOT infra_error)
    loop_code = "```python\nwhile True:\n    pass\n```"
    loop_res = await GroupRolloutCoordinator(_scripted_policy(loop_code), SimpleUTF8TokenBuilder()).run_group(
        task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert loop_res.is_valid_group is True
    traj = loop_res.group.trajectories[0]
    assert traj.meta.status == TrajectoryStatus.COMPLETED
    assert traj.reward == 0.0


@pytest.mark.asyncio
async def test_functional_leetcode_task_passes_and_verl_factory_injects_sandbox(tmp_path: Path) -> None:
    row = _PREP._smoke_rows()[1]
    task = prompt_dict_to_task_spec({**row, "uid": "u-func", "raw_prompt": row["prompt"]})

    lego_cfg = {
        "environment": {
            "type": "custom",
            "domain": "deepcoder",
            "factory": f"{_ENV.__name__}.create_env",
        },
        "sandbox": {
            "provider": "local",
            "base_dir": str(tmp_path / "injected_sbx"),
        },
    }
    registry, default_domain = build_env_registry_from_lego_config(lego_cfg)
    builder = registry.resolve_group_builder(task, default_name=default_domain)

    # Uses `List[int]` without explicit typing import (common in LeetCode starter code)
    sol = (
        "```python\n"
        "class Solution:\n"
        "    def search(self, nums: List[int], target: int) -> int:\n"
        "        lo, hi = 0, len(nums) - 1\n"
        "        while lo <= hi:\n"
        "            mid = (lo + hi) // 2\n"
        "            if nums[mid] == target:\n"
        "                return mid\n"
        "            if nums[mid] < target:\n"
        "                lo = mid + 1\n"
        "            else:\n"
        "                hi = mid - 1\n"
        "        return -1\n"
        "```"
    )
    res = await GroupRolloutCoordinator(_scripted_policy(sol), SimpleUTF8TokenBuilder()).run_group(
        task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert res.is_valid_group is True
    assert res.group.trajectories[0].reward == 1.0
    assert res.group.trajectories[0].success is True
