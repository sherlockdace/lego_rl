# lego-rl

[English](README.md) | 简体中文

在 RL 训练和独立评测中复用同一套智能体环境、工具和验证器。环境可以在进程内运行，也可以部署成 HTTP 服务，按需使用沙箱。下面的本地评测无需训练框架、GPU 或 API 密钥。

## 在 CPU 上跑完一次交互和判分

在仓库根目录运行下面的示例，需要 Python 3.12+ 和 uv。模拟策略给出答案，计算器环境的真实验证器判分，预期输出为 `1.0`。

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

用[修复代码的独立配置](examples/environments/python_bugfix/configs/eval.yaml)检查数据，并抽样执行一次环境重置。本地子进程可以访问宿主机，只应用于可信配置和样例。

```bash
uv run lego-rl check-data examples/environments/python_bugfix/data/example.jsonl \
  --adapter native --config examples/environments/python_bugfix/configs/eval.yaml
uv run pytest
```

## 按需求选择接入方式

| 目标 | 从哪里开始 |
| --- | --- |
| 自己控制智能体循环 | 只用[环境协议](docs/architecture/03-environment-and-reward-protocol.md)的 `reset`、`step`、`verify`、`close` |
| 运行单域或多域评测 | 向 [evaluate_from_config](src/lego_rl/bridge/eval_runner.py) 传入 `lego_rl` 节点、原始行或 `TaskSpec`、策略客户端。自带模型的 Harness 可省略策略客户端。需要精确 token 预算时传入模型对应的 tokenizer。 |
| 接入工具、验证器、服务或外部智能体 | [自定义接入指南](docs/guides/custom-integration-guide.md)及[示例目录](examples/README.md) |
| 选择工作区、隔离方式和预热策略 | 参阅[沙箱选型](docs/architecture/05-sandbox-management.md)。按需执行 `uv sync --extra harbor` 或 `uv sync --extra k8s`。 |
| 接入训练框架 | [可选的 verl V1 适配器](docs/architecture/06-verl-integration-and-roadmap.md)负责数据转换、引擎采样和 TransferQueue 写入。训练算法由上游提供。 |

使用可选适配器时，选择 Python 3.12 并运行 `uv sync --locked --extra verl`。该扩展固定到 [verl 0.11.0.dev0 的 da2978ea 提交](https://github.com/verl-project/verl/commit/da2978ea1dff19a50f3e19606c31db41f785eb78) 和 TransferQueue 0.1.12。Python 3.13+ 会跳过该扩展的依赖。实际部署还需准备推理引擎与模型，见 [GPU 冒烟测试](tests/test_gpu_verl_e2e.py)。

[快速上手](docs/guides/quickstart-and-env-guide.md) · [配置手册](docs/guides/configuration-reference.md) · [开源框架调研](docs/architecture/01-research-and-landscape.md) · [架构](docs/architecture/02-system-architecture.md) · [轨迹对齐](docs/architecture/04-sampling-provenance-and-algorithms.md) · [贡献指南](AGENTS.md)
