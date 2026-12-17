"""Pure-CPU tests for ``terminal_bench`` Harbor post-rollout test injection example."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from examples.environments.terminal_bench.env import HarborTaskAdapter, create_env
from lego_rl.env import Action, ToolCall, TrajectorySummary, VerifyStatus
from lego_rl.sandbox import ExecResult, LocalSubprocessSandboxProvider


@pytest.mark.asyncio
async def test_terminal_bench_post_rollout_injection_and_none_padding(tmp_path: Path) -> None:
    """Run a long task under tmp_path and inject the hidden test only at verification."""
    task_dir = tmp_path / "sample-task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "instruction.md").write_text("Write 'ok-42' to answer.txt.", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text(
        '#!/bin/sh\ntest "$(cat answer.txt)" = "ok-42"\n',
        encoding="utf-8",
    )

    task = HarborTaskAdapter.load_task_dir(task_dir)
    # Simulate PyArrow/Parquet None-padded union struct key alongside real hidden test
    task.ground_truth["hidden_tests"]["tests/unused_other_row.sh"] = None

    now = [100.0]
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx", clock=lambda: now[0])
    env = create_env(provider)
    _, tools = await env.reset(task)
    assert [t.name for t in tools] == ["bash"]

    now[0] += 900
    # Hidden tests must NOT exist inside rollout sandbox during step()
    peek = await env.step(
        Action(
            raw_text="",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="bash",
                    arguments={"command": "test ! -e tests/test.sh && printf 'ok-42' > answer.txt"},
                )
            ],
            stop_reason="tool_calls",
        )
    )
    assert "[exit_code=0]" in peek.observation.messages[0]["content"]

    done_step = await env.step(Action(raw_text="Done.", stop_reason="stop"))
    assert done_step.done is True

    reward = await env.verify(TrajectorySummary(task_id=task.task_id, final_text="Done.", num_turns=2))
    assert reward.status == VerifyStatus.OK
    assert reward.reward == 1.0
    assert reward.success is True
    assert reward.diagnostics["reward_source"] == "exit_code"
    await env.close()
    assert provider.active_count == 0


@pytest.mark.asyncio
async def test_harbor_reward_txt_reward_json_and_anti_hacking_purge(tmp_path: Path) -> None:
    # 1. Harbor test.sh writes 0.0 to reward.txt and exits 0 -> MUST score 0.0 (not false-positive 1.0),
    #    and any fake logs/verifier/reward.txt planted by the agent during step() MUST be purged!
    zero_dir = tmp_path / "harbor-zero"
    (zero_dir / "tests").mkdir(parents=True)
    (zero_dir / "environment").mkdir(parents=True)
    (zero_dir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
    (zero_dir / "instruction.md").write_text("Solve task.", encoding="utf-8")
    (zero_dir / "task.toml").write_text(
        '[task]\nname = "terminal-bench/zero-case"\n\n'
        '[environment]\ncpus = 2\nmemory = "4G"\nstorage = "8G"\nworkdir = "/workspace"\n\n'
        "[verifier]\ntimeout_sec = 45\n",
        encoding="utf-8",
    )
    (zero_dir / "tests" / "test.sh").write_text(
        '#!/usr/bin/env bash\nprintf "0.0\\n" > "$HARBOR_VERIFIER_DIR/reward.txt"\nexit 0\n',
        encoding="utf-8",
    )

    task_zero = HarborTaskAdapter.load_task_dir(zero_dir)
    assert task_zero.task_id == "zero-case"
    assert task_zero.metadata["registry_name"] == "terminal-bench/zero-case"
    assert task_zero.sandbox_spec["environment_dir"] == str((zero_dir / "environment").resolve())
    assert task_zero.sandbox_spec["image"] == "local"
    assert task_zero.sandbox_spec["memory_mb"] == 4096
    assert task_zero.sandbox_spec["disk_mb"] == 8192
    assert task_zero.sandbox_spec["workdir"] == "/workspace"
    assert task_zero.ground_truth["timeout_sec"] == 45.0

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx")
    env = create_env(provider, strict_reward_file=True)
    await env.reset(task_zero)
    # Agent tries to reward-hack by planting fake `1.0` in logs/verifier/reward.txt & reward.json
    await env.step(
        Action(
            raw_text="",
            tool_calls=[
                ToolCall(
                    id="hack1",
                    name="bash",
                    arguments={
                        "command": (
                            "mkdir -p logs/verifier && "
                            "printf '1.0' > logs/verifier/reward.txt && "
                            "printf '{\"reward\": 1.0}' > logs/verifier/reward.json"
                        )
                    },
                )
            ],
            stop_reason="tool_calls",
        )
    )
    await env.step(Action(raw_text="done", stop_reason="stop"))
    res_zero = await env.verify(TrajectorySummary(task_id=task_zero.task_id, final_text="done", num_turns=2))
    assert res_zero.status == VerifyStatus.OK
    assert res_zero.reward == 0.0
    assert res_zero.success is False
    assert res_zero.diagnostics["reward_source"] == "reward.txt"
    await env.close()

    # 2. Lazy `tests_dir` (anti-Parquet-bloat) + binary fixture + partial credit via reward.json
    lazy_dir = tmp_path / "harbor-lazy"
    (lazy_dir / "tests" / "fixtures").mkdir(parents=True)
    (lazy_dir / "instruction.md").write_text("Check binary fixture.", encoding="utf-8")
    binary_blob = b"\x00\xffHARBOR_BIN\xfe\x80" * 8
    (lazy_dir / "tests" / "fixtures" / "payload.bin").write_bytes(binary_blob)
    (lazy_dir / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\n"
        "python3 - <<'PY'\n"
        "import json, os, pathlib\n"
        "data = pathlib.Path('tests/fixtures/payload.bin').read_bytes()\n"
        f"ok = (len(data) == {len(binary_blob)} and data.startswith(b'\\x00\\xffHARBOR_BIN'))\n"
        "out = {'reward': 0.75 if ok else 0.0, 'subtest_a': 1.0 if ok else 0.0}\n"
        "pathlib.Path(os.environ['HARBOR_VERIFIER_DIR'], 'reward.json').write_text(json.dumps(out))\n"
        "PY\n",
        encoding="utf-8",
    )

    task_lazy = HarborTaskAdapter.load_task_dir(lazy_dir, inline_tests_max_bytes=16)
    assert task_lazy.ground_truth["hidden_tests"] == {}
    assert task_lazy.ground_truth["tests_dir"] == str((lazy_dir / "tests").resolve())

    env_partial = create_env(provider, strict_reward_file=True, pass_threshold=1.0)
    await env_partial.reset(task_lazy)
    await env_partial.step(Action(raw_text="done", stop_reason="stop"))
    res_partial = await env_partial.verify(
        TrajectorySummary(task_id=task_lazy.task_id, final_text="done", num_turns=1)
    )
    assert res_partial.status == VerifyStatus.OK
    assert res_partial.reward == pytest.approx(0.75)
    assert res_partial.success is False  # 0.75 < pass_threshold=1.0
    assert res_partial.components["test_passed"] == 1.0
    assert res_partial.components["subtest_a"] == 1.0
    assert res_partial.diagnostics["reward_source"] == "reward.json"
    await env_partial.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "stage"), [
    ("prepare", "prepare_verifier"),
    ("upload", "upload_hidden_tests"),
    ("chmod", "upload_hidden_tests"),
    ("read", "read_reward"),
    ("strict_read", "read_reward"),
])
async def test_verifier_io_failures_are_not_scores(tmp_path: Path, failure: str, stage: str) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "instruction.md").write_text("Solve task.")
    (tmp_path / "tests/test.sh").write_text('echo 0 > "$HARBOR_VERIFIER_DIR/reward.txt"\nexit 0\n')
    task = HarborTaskAdapter.load_task_dir(tmp_path)
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "work")
    if failure == "upload":
        provider.upload_bytes = AsyncMock(side_effect=ConnectionError("upload failed"))
    elif failure in ("read", "strict_read"):
        provider.download_bytes = AsyncMock(side_effect=TimeoutError("download failed"))
    else:
        execute = provider.exec

        async def fail_setup(handle, command, **kwargs):
            if failure == "prepare" and command.startswith("rm "):
                return ExecResult(exit_code=1, stderr="cleanup failed")
            if failure == "chmod" and command.startswith("chmod "):
                return ExecResult(exit_code=-1, timed_out=True)
            return await execute(handle, command, **kwargs)

        provider.exec = fail_setup

    env = create_env(provider, strict_reward_file=failure == "strict_read")
    try:
        await env.reset(task)
        await env.step(Action(raw_text="done"))
        result = await env.verify(TrajectorySummary(task_id=task.task_id))
        assert result.status == VerifyStatus.INFRA_ERROR
        assert result.diagnostics["stage"] == stage
    finally:
        await env.close()
    assert provider.active_count == 0


def test_harbor_dataset_cache_discovery_shuffle_and_hold_out_split(tmp_path: Path) -> None:
    # Simulate 2-level Harbor registry cache layout: <cache>/<shortuuid>/<task_name>/instruction.md
    cache_root = tmp_path / "harbor_cache"
    for idx, name in enumerate(["zeta-task", "alpha-task", "beta-task", "gamma-task"]):
        td = cache_root / f"hash{idx:02d}" / name
        (td / "tests").mkdir(parents=True)
        (td / "instruction.md").write_text(f"Task {name}", encoding="utf-8")
        (td / "task.toml").write_text(
            json.dumps({"task_id": name}).replace("{", "").replace("}", "").replace(":", " ="),
            encoding="utf-8",
        )

    tasks = HarborTaskAdapter.load_dataset(cache_root)
    assert [t.task_id for t in tasks] == ["alpha-task", "beta-task", "gamma-task", "zeta-task"]

    train_a, eval_a = HarborTaskAdapter.hold_out_eval_tasks(tasks, num_eval_tasks=1, seed=0)
    train_b, eval_b = HarborTaskAdapter.hold_out_eval_tasks(tasks, num_eval_tasks=1, seed=0)
    assert [t.task_id for t in eval_a] == [t.task_id for t in eval_b]
    assert len(train_a) == 3 and len(eval_a) == 1
    assert set(t.task_id for t in train_a).isdisjoint(t.task_id for t in eval_a)

    s1 = HarborTaskAdapter.shuffle_tasks(train_a, seed=7)
    s2 = HarborTaskAdapter.shuffle_tasks(train_a, seed=7)
    assert [t.task_id for t in s1] == [t.task_id for t in s2]
