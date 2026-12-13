# lego-rl

English | [简体中文](README_CN.md)

Use the same agent environments, tools, and verifiers for RL training and standalone evaluation. A task can run in Python, behind an HTTP service, or in a sandbox. Standalone evaluation needs no trainer, GPU, or API key when using a mock policy.

## Run a complete episode on CPU

From the repository root with Python 3.12+ and uv, run the following commands. The calculator verifier checks the final answer and returns a reward of 1.

```bash
uv sync --locked
uv run python - <<'PY'
import asyncio
from lego_rl.bridge import MockPolicyClient, MockTurnScript, evaluate_from_config

config = {"environment": {"factory": "examples.environments.calculator_math.env:create_env"}}
rows = [{"task_id": "sum_1", "prompt": "2+2?", "ground_truth": {"answer": 4}}]
policy = MockPolicyClient(lambda request, turn: MockTurnScript(text="ANSWER: 4"))
report = asyncio.run(evaluate_from_config(config, rows, policy))
print(report.group_results[0].group.trajectories[0].reward)
PY
```

For the [bug repair example](examples/environments/python_bugfix/configs/eval.yaml), check the dataset and run one reset in a temporary working directory. Local subprocesses have host access. Use only trusted fixtures and configurations here.

```bash
uv run lego-rl check-data examples/environments/python_bugfix/data/example.jsonl \
  --adapter native --config examples/environments/python_bugfix/configs/eval.yaml
uv run pytest
```

## Choose an integration

| Goal | Start here |
| --- | --- |
| Drive an environment from your own loop | [Environment protocol](docs/architecture/03-environment-and-reward-protocol.md) with `reset`, `step`, `verify`, and `close` |
| Evaluate one or more domains | Pass the `lego_rl` node, task rows or `TaskSpec` objects, and a policy client to [evaluate_from_config](src/lego_rl/bridge/eval_runner.py). Harnesses with their own model can omit the client. For exact token budgets pass the model's tokenizer. |
| Add a tool, verifier, remote service, or harness | [Integration guide](docs/guides/custom-integration-guide.md) and [examples](examples/README.md) |
| Choose workspace persistence, isolation, and pooling | [Sandbox selection](docs/architecture/05-sandbox-management.md). Install optional providers with `uv sync --extra harbor` or `uv sync --extra k8s`. |
| Attach a training runtime | [Optional verl V1 adapter](docs/architecture/06-verl-integration-and-roadmap.md) owns prompt conversion, engine sampling and TransferQueue publishing. Training algorithms live upstream. |

Use Python 3.12 and `uv sync --locked --extra verl` for the optional adapter. The extra pins [verl 0.11.0.dev0 at da2978ea](https://github.com/verl-project/verl/commit/da2978ea1dff19a50f3e19606c31db41f785eb78) and TransferQueue 0.1.12. Python 3.13+ skips these dependencies. See the [GPU smoke tests](tests/test_gpu_verl_e2e.py) for additional runtime requirements.

[Quickstart](docs/guides/quickstart-and-env-guide.md) · [Configuration](docs/guides/configuration-reference.md) · [Design comparisons](docs/architecture/01-research-and-landscape.md) · [Architecture](docs/architecture/02-system-architecture.md) · [Token alignment](docs/architecture/04-sampling-provenance-and-algorithms.md) · [Contributing](AGENTS.md)
