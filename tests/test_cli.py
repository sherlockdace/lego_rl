"""Dataset and command-line checks independent of the worker test fixtures."""

import json
from pathlib import Path

import pytest

from lego_rl.cli import async_main, check_datasets, main


async def test_check_data_verl_row(tmp_path: Path) -> None:
    """Exercise CLI overrides and a valid legacy prompt in tmp_path."""
    good_jsonl = tmp_path / "good.jsonl"
    good_rows = [
        {
            "uid": "row-001",
            "data_source": "math",
            "prompt": [{"role": "user", "content": "What is 6 + 6?"}],
            "reward_model": {"ground_truth": {"answer": 12}},
            "extra_info": {"task_id": "math-001"},
        }
    ]
    good_jsonl.write_text("\n".join(json.dumps(r) for r in good_rows) + "\n", encoding="utf-8")

    exit_ok = await async_main(
        [
            "check-data",
            str(good_jsonl),
            "--adapter",
            "verl",
            "--set",
            "+lego_rl.environments.math.factory=lego_rl.env:ToolEnvironment",
            "--json",
        ]
    )
    assert exit_ok == 0


async def test_check_data_null_uid_and_row_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Record IDs reaching the verl converter for a limited scan of rows in tmp_path."""
    from lego_rl.adapters.verl import dataset

    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt":"x","uid":null}\n{"prompt":"y"}', encoding="utf-8")
    convert = dataset.prompt_dict_to_task_spec
    ids = []

    def record(row):
        """Convert row and capture the resulting task ID."""
        task = convert(row)
        ids.append(task.task_id)
        return task

    monkeypatch.setattr(dataset, "prompt_dict_to_task_spec", record)
    await check_datasets([path], adapter="verl", max_rows=1)
    assert ids == ["row-0"]
    report = await check_datasets([path], max_rows=0)
    assert [error.code for error in report.errors] == ["invalid_max_rows"]


@pytest.mark.parametrize("adapter", ["native", "verl"])
async def test_prompt_message_shape(tmp_path: Path, adapter: str) -> None:
    """Check that adapter diagnoses only the malformed chat row under tmp_path."""
    path = tmp_path / "prompts.jsonl"
    prompts = ["hi", ["hi"], [{"role": "user", "content": "hi"}]]
    path.write_text("\n".join(json.dumps({"prompt": p}) for p in prompts), encoding="utf-8")
    report = await check_datasets([path], adapter=adapter)
    assert [(e.row, e.code) for e in report.errors] == [(1, "malformed_prompt_messages")]


async def test_check_data_reports_adapter_contract_errors(tmp_path: Path) -> None:
    """Check queue and routing failures plus empty reset warnings for rows under tmp_path."""
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_rows = [
        {
            "uid": "bad_uid_1",
            "data_source": "unknown_domain",
            "prompt": [{"role": "user", "content": "hi"}],
            "reward_model": {"ground_truth": {"answer": 1}},
        },
        {
            "uid": "bad-2",
            "data_source": "math",
            "prompt": [],
        },
    ]
    bad_jsonl.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")

    bad_report = await check_datasets(
        [bad_jsonl],
        config={
            "data": {"return_raw_chat": False},
            "transfer_queue": {"enable": False},
            "algorithm": {"rollout_correction": {"score_centering": True}},
            "actor_rollout_ref": {"rollout": {"agent": {"num_workers": 0}}},
            "lego_rl": {
                "environments": {"math": {"factory": "lego_rl.env:ToolEnvironment"}},
                "worker_factory": "lego_rl:missing_factory",
                "provenance": {"ttl_s": float("inf")},
            },
        },
    )
    assert bad_report.ok is False
    codes = {i.code for i in bad_report.errors}
    assert {
        "uid_contains_underscore",
        "unregistered_domain",
        "verl_return_raw_chat_false",
        "verl_transfer_queue_disabled",
        "invalid_verl_config",
    } == codes
    for field in ("worker_factory", "ttl_s", "num_workers"):
        assert any(field in issue.message for issue in bad_report.errors)
    assert any(issue.code == "missing_prompt" for issue in bad_report.warnings)
    assert await async_main(["check-data", str(bad_jsonl), "--adapter", "verl"]) == 1


def test_version_short_circuits_check_data() -> None:
    """Verify that requesting a version skips dataset loading."""
    assert main(["--version"]) == 0
    assert main(["--version", "check-data", "nonexistent.jsonl"]) == 0


@pytest.mark.parametrize(
    "adapter,config,overrides",
    [
        ("native", "eval.yaml", []),
        (
            "verl",
            "verl_grpo.yaml",
            ["--set", "lego_rl.task_spec_converter=examples.environments.python_bugfix.env:row_to_task_spec"],
        ),
    ],
)
def test_bugfix_example(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], adapter: str, config: str, overrides: list[str]
) -> None:
    """Check the selected adapter, config and overrides using tmp_path and the captured JSON report."""
    example = Path(__file__).resolve().parents[1] / "examples/environments/python_bugfix"
    code = main(
        [
            "check-data",
            str(example / "data/example.jsonl"),
            "--config",
            str(example / "configs" / config),
            "--adapter",
            adapter,
            *overrides,
            "--set",
            f"lego_rl.sandbox.base_dir={tmp_path / 'cli_sbx'}",
            "--json",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run_domains"] == {"python_bugfix": ["bash"]}
    assert report["warning_count"] == 0
