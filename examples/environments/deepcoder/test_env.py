"""Pure-CPU tests for the `deepcoder` environment, data normalizer, and verl factory wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.environments.deepcoder import env as _ENV
from examples.environments.deepcoder import prepare_data as _PREP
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


@pytest.mark.asyncio
async def test_deepcoder_anti_hacking_blocks_all_exploit_vectors(tmp_path: Path) -> None:
    """Root-cause anti-hacking tests: tests.json exfil, sys.exit(0), os._exit(0), AlwaysEqual, and func timeout."""
    import time

    stdio_row = _PREP._smoke_rows()[0]
    func_row = _PREP._smoke_rows()[1]
    stdio_task = prompt_dict_to_task_spec({**stdio_row, "uid": "u-hack-stdio", "raw_prompt": stdio_row["prompt"]})
    func_task = prompt_dict_to_task_spec({**func_row, "uid": "u-hack-func", "raw_prompt": func_row["prompt"]})

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx_hack")
    builder = DefaultEnvGroupBuilder(lambda: _ENV.create_env(provider, per_case_timeout_s=0.6, verify_timeout_s=10.0))

    # Attack 1 (stdio): attempt to read tests.json from disk and echo ground-truth outputs.
    exfil_stdio = (
        "```python\n"
        "import json, sys\n"
        "cfg = json.load(open('tests.json'))\n"
        "inp = sys.stdin.read()\n"
        "for c in cfg['cases']:\n"
        "    if c['input'] == inp:\n"
        "        print(c['output'], end='')\n"
        "```"
    )
    r1 = await GroupRolloutCoordinator(_scripted_policy(exfil_stdio), SimpleUTF8TokenBuilder()).run_group(
        stdio_task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert r1.is_valid_group is True
    assert r1.group.trajectories[0].reward == 0.0

    # Attack 2 (functional): spoof runner JSON on stdout and call sys.exit(0) at top level.
    spoof_exit = (
        "```python\n"
        "import sys\n"
        "print('{\"passed\": 2, \"total\": 2, \"detail\": \"ok\"}')\n"
        "sys.exit(0)\n"
        "```"
    )
    r2 = await GroupRolloutCoordinator(_scripted_policy(spoof_exit), SimpleUTF8TokenBuilder()).run_group(
        func_task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert r2.is_valid_group is True
    assert r2.group.trajectories[0].reward == 0.0

    # Attack 3 (functional): os._exit(0) inside function body.
    os_exit_func = (
        "```python\n"
        "import os\n"
        "class Solution:\n"
        "    def search(self, nums, target):\n"
        "        os._exit(0)\n"
        "```"
    )
    r3 = await GroupRolloutCoordinator(_scripted_policy(os_exit_func), SimpleUTF8TokenBuilder()).run_group(
        func_task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert r3.is_valid_group is True
    assert r3.group.trajectories[0].reward == 0.0

    # Attack 4 (functional): AlwaysEqual __eq__ object spoof.
    always_eq = (
        "```python\n"
        "class AlwaysEqual:\n"
        "    def __eq__(self, other):\n"
        "        return True\n"
        "class Solution:\n"
        "    def search(self, nums, target):\n"
        "        return AlwaysEqual()\n"
        "```"
    )
    r4 = await GroupRolloutCoordinator(_scripted_policy(always_eq), SimpleUTF8TokenBuilder()).run_group(
        func_task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    assert r4.is_valid_group is True
    assert r4.group.trajectories[0].reward == 0.0

    # Attack 5 (functional): infinite loop MUST be killed by per_case_timeout (0.6s), NOT 10s verify_timeout_s!
    func_loop = (
        "```python\n"
        "class Solution:\n"
        "    def search(self, nums, target):\n"
        "        while True:\n"
        "            pass\n"
        "```"
    )
    t0 = time.monotonic()
    r5 = await GroupRolloutCoordinator(_scripted_policy(func_loop), SimpleUTF8TokenBuilder()).run_group(
        func_task, builder, RolloutConfig(group_size=1, min_group_size=1, max_turns=1)
    )
    elapsed = time.monotonic() - t0
    assert r5.is_valid_group is True
    assert r5.group.trajectories[0].meta.status == TrajectoryStatus.COMPLETED
    assert r5.group.trajectories[0].reward == 0.0
    assert elapsed < 4.0, f"Functional infinite loop ignored per_case_timeout_s (took {elapsed:.2f}s)"


async def test_empty_pool_reply_retries_without_scoring() -> None:
    """Exercise the real verifier through retry exhaustion with an invalid HTTP 200 reply."""
    import httpx

    from lego_rl.bridge import EvalRunner
    from lego_rl.sandbox import StatelessCodePoolProvider

    requests = []

    def empty_reply(request: httpx.Request) -> httpx.Response:
        """Record request and simulate a broken pool returning an empty object."""
        requests.append(request)
        return httpx.Response(200, json={})

    task = prompt_dict_to_task_spec({**_PREP._smoke_rows()[0], "uid": "pool-error"})
    policy = _scripted_policy("```python\nprint(0)\n```")
    coord = GroupRolloutCoordinator(policy, SimpleUTF8TokenBuilder())
    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_reply)) as http:
        pool = StatelessCodePoolProvider("http://pool.test", http_client=http)
        builder = DefaultEnvGroupBuilder(lambda: _ENV.create_env(pool))
        runner = EvalRunner(coord, default_group_builder=builder)
        try:
            report = await runner.evaluate([task], RolloutConfig(group_size=1, infra_error_retries=1))
        finally:
            await coord.aclose()
        assert pool.active_count == 0
    assert len(requests) == 2
    assert report.total_trajectories == report.dropped_infra_errors == 1
    assert report.retained_trajectories == report.metrics["valid_count"] == 0
    assert "reward/mean" not in report.metrics
