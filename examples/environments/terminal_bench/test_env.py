"""Pure-CPU tests for ``terminal_bench`` Harbor post-rollout test injection example."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.environments.terminal_bench.env import HarborTaskAdapter, create_env
from lego_rl.env import Action, ToolCall, TrajectorySummary, VerifyStatus
from lego_rl.sandbox import LocalSubprocessSandboxProvider


@pytest.mark.asyncio
async def test_terminal_bench_post_rollout_injection_and_none_padding(tmp_path: Path) -> None:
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

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sbx")
    env = create_env(provider)
    _, tools = await env.reset(task)
    assert [t.name for t in tools] == ["bash"]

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
    await env.close()
    assert provider.active_count == 0
