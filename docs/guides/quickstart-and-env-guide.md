# 从一个任务到多域评测

在仓库根目录使用 Python 3.12+ 和 uv。前两步可以离线运行，无需 GPU、模型服务或训练框架。

## 1. 直接驱动环境

首次安装运行 `uv sync --locked`。如果已有智能体循环，只需让它消费观察和工具定义，产生语义动作，在结束后调用判分并释放环境。

```bash
uv run python - <<'PY'
import asyncio
from examples.environments.calculator_math.env import create_env
from lego_rl.env import Action, TaskSpec, TrajectorySummary

async def main():
    """Run one deterministic task and print its verified reward."""
    task = TaskSpec(task_id="sum_1", prompt=[{"role": "user", "content": "2+2?"}],
                    ground_truth={"answer": 4})
    env = create_env()
    try:
        obs, tools = await env.reset(task)
        print(obs.messages, [t.name for t in tools])
        action = Action(raw_text="ANSWER: 4")
        result = await env.step(action)
        assert result.done
        score = await env.verify(TrajectorySummary(
            task_id=task.task_id, final_text=action.raw_text, num_turns=1))
        print(score.status.value, score.reward)
    finally:
        await env.close()

asyncio.run(main())
PY
```

预期最后一行是 `ok 1.0`。多轮任务中，循环将 `result.observation.messages` 追加到会话，直至 `done` 或达到任务预算。自行驱动时也要区分基础设施故障和正常判错，见[协议](../architecture/03-environment-and-reward-protocol.md)。

## 2. 用框架调度和汇总

`evaluate_from_config` 接收 YAML 中的 `lego_rl` 子节点。下面让两个域使用同一个环境工厂，各自设置采样次数。策略固定返回 4，第二道题会被判错。

```bash
uv run python - <<'PY'
import asyncio
from lego_rl.bridge import MockPolicyClient, MockTurnScript, evaluate_from_config

factory = "examples.environments.calculator_math.env:create_env"
cfg = {"environments": {"single": {"factory": factory},
                        "pair": {"factory": factory, "rollout": {"group_size": 2}}}}
rows = [{"domain": "single", "prompt": "2+2?", "ground_truth": {"answer": 4}},
        {"domain": "pair", "prompt": "2+3?", "ground_truth": {"answer": 5}}]
policy = MockPolicyClient(lambda request, turn: MockTurnScript(text="ANSWER: 4"))
report = asyncio.run(evaluate_from_config(cfg, rows, policy, max_concurrency=2))
print(report.valid_groups, report.total_trajectories, report.metrics["reward/mean"])
PY
```

预期为 `2 3 0.3333333333333333`。有效组表示拿到了足够的有效评分，答错也有评分。查看 `report.group_results[i].infra_error_details` 排查缺失评分。输入原始行时可以配置转换器，直接传入 `TaskSpec` 时会跳过转换。已有事件循环中直接 `await evaluate_from_config(...)`。

## 3. 预检自己的数据

```bash
uv run lego-rl check-data examples/environments/python_bugfix/data/example.jsonl \\
  --adapter native --config examples/environments/python_bugfix/configs/eval.yaml
```

示例有三行任务，默认抽样重置一行。预检会导入工厂、初始化环境，并可能在本机执行准备命令。只使用可信输入。设置 `--dry-run-reset 0` 可跳过重置。远程 HTTP 和 Harness 需要单独跑一次真实交互。可参考[配置参考](configuration-reference.md)和[混合工作流测试](../../tests/test_environment_config.py)。

## 4. 更换策略与执行后端

使用已有 OpenAI 兼容服务时，先在环境变量中提供对应的密钥，再从仓库根目录按模块运行。下面的示例会把模型命令交给本地子进程。请在隔离的测试机上运行，只连接可信的测试服务。外部模型或不可信任务应先把示例中的 `local` 换成隔离后端。

```bash
uv run python -m examples.recipes.eval_openai_api --help
uv run python -m examples.recipes.eval_openai_api --base-url http://127.0.0.1:8000/v1 --model my-model
```

脚本读取 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`。显式指定目标地址和模型，避免把密钥发给其他服务。自建客户端由调用方关闭。默认文本长度按 UTF-8 字节估算，精确预算需要匹配模型的 tokenizer。参见[示例](../../examples/README.md)、[沙箱选型](../architecture/05-sandbox-management.md)和[可选训练适配器](../architecture/06-verl-integration-and-roadmap.md)。
