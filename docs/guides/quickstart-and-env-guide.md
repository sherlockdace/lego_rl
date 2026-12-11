# 快速上手与自定义 Environment 集成指南

如果你是第一次接触 `lego-rl`，只需要看这一篇文档就能在 **5 分钟内跑通本地验证**，并把你自己的 RL 环境（无论是数学/逻辑、代码沙箱还是独立 HTTP 微服务）无缝接入离线 Eval 和新版 `verl` V1 大规模训练。

> **按你的目标直达深入指南**：
> - 适配**自己的自定义环境、`EnvGroupBuilder` 组打分、非 Python 远程服务协议、外部 CLI/SDK Harness、私有云沙箱 SPI 或内部 Judge 服务** → [`custom-integration-guide.md`](custom-integration-guide.md)
> - 查全量 **`lego_rl.*` 与 `verl` V1 配置参数、并发模型、Parquet 契约** → [`configuration-reference.md`](configuration-reference.md)

---

## 1. 5 分钟快速上手（纯 CPU，零 GPU 依赖）

### 1.1 安装与运行测试

`lego-rl` 全面使用原生 `uv` 管理依赖（Python `>=3.12`，兼容 `verl 0.11.0.dev` 与 Python `3.13+`）：

```bash
git clone https://github.com/sherlockdace/lego_rl.git
cd lego_rl

# 1. 安装核心轻量依赖（零 torch / verl / ray，几秒完成）
uv sync

# 2. 运行全部纯 CPU 契约与单元测试（验证本机环境完全正常）
uv run pytest
```

> 按需安装可选集成：
> - 接入 Harbor 容器后端：`uv sync --extra harbor`
> - 接入新版 `verl` 训练集群：`uv sync --extra verl`
> - 接入 Kubernetes 加固沙箱：`uv sync --extra k8s`

### 1.2 用内置环境和真实 API 跑一次离线 Eval

仓库内置了通用多域离线评测脚本 [`examples/recipes/eval_openai_api.py`](../../examples/recipes/eval_openai_api.py)，以及 5 个自包含示范环境：
- **多轮工具数学范例**：[`examples/environments/calculator_math/`](../../examples/environments/calculator_math/)（`@tool` + `ToolEnvironment`，零 `step()` 工具分发样板）；
- **竞赛编程真实训练范例**：[`examples/environments/deepcoder/`](../../examples/environments/deepcoder/)（`Qwen/Qwen3-4B-Instruct-2507` + `DeepCoder-Preview-Dataset` / `LiveCodeBench v5` + `verl` V1 Score Centering）；
- **Clean-Room 防作弊代码修复范例**：[`examples/environments/python_bugfix/`](../../examples/environments/python_bugfix/)（`SandboxEnvironment` 多轮 `bash` + `CleanRoomVerifier` 净室验证 + `RemoteEnvServer`）；
- **Harbor / Terminal-Bench 2.0 终端范例**：[`examples/environments/terminal_bench/`](../../examples/environments/terminal_bench/)（`HarborTaskAdapter` `environment/Dockerfile` 构建上下文 + Post-Rollout 防刷分 `/logs/verifier/reward.{txt,json}` 判分 + [`configs/verl_grpo.yaml`](../../examples/environments/terminal_bench/configs/verl_grpo.yaml)）；
- **外部黑盒 Agent Harness 范例**：[`examples/environments/harness_coding/`](../../examples/environments/harness_coding/)（OpenAI `stream=True` SSE 外部 Agent + `LocalHarnessProxy` + `CleanRoomVerifier`）。

直接用任意 OpenAI 兼容 API（如 DeepSeek、OpenAI、vLLM）验证多轮工具调用环境与本地沙箱：

```bash
export DEEPSEEK_API_KEY="sk-..."
uv run python examples/recipes/eval_openai_api.py
# 或直接评测 Clean-Room 代码修复示例环境：
uv run python examples/environments/python_bugfix/env.py --mode eval
```

---

## 2. 如何集成你自己的 Environment（4 种主流形态）

在 `lego-rl` 中，写一个环境只需要继承 `lego_rl.env.Environment` 并实现 **4 个异步方法**：
1. `reset(task, seed) -> (Observation, list[ToolSchema])`：初始化环境，返回初始消息和工具声明；
2. `step(action) -> StepResult`：接收模型的语义级 `Action`（含 `raw_text` 与 `tool_calls`），推进环境并返回观察；
3. `verify(trajectory_summary) -> RewardResult`：Rollout 彻底结束后打分（支持主标量 `reward`、`success`、分项 `components` 与诊断信息）；
4. `close() -> None`：幂等释放所有资源（沙箱、临时文件、会话）。

> **核心原则**：环境代码中**不要**涉及任何 `token_ids`、`logprobs`、`verl` 或 `torch`——这些全部由 `lego-rl` Bridge 层自动完成。

---

### 形态 A：轻量纯 Python 进程内环境（`@tool` + `ToolEnvironment`，零样板代码）

借鉴 NVIDIA NeMo-Gym `SimpleResourcesServer` 的理念，90% 的纯 Python 单轮问答或多轮工具任务都可以直接用 `ToolEnvironment` + `@tool` 拼装——**无需手写 `step()` 工具分发样板**（纯无状态环境甚至无需写 `close()`），写完立刻可用 `EvalRunner` 做并发评测：

```python
import asyncio
from lego_rl.env import (
    DefaultEnvGroupBuilder,
    RewardResult,
    TaskSpec,
    ToolEnvironment,
    VerifyContext,
    tool,
)
from lego_rl.bridge import (
    EvalRunner,
    GroupRolloutCoordinator,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
)


@tool
def lookup_capital(country: str) -> str:
    """Look up the capital city of a country."""
    db = {"france": "Paris", "japan": "Tokyo"}
    if country.lower() not in db:
        raise ValueError(f"Unknown country: {country}")  # 自动转为 StepStatus.TASK_ERROR 反馈给模型
    return db[country.lower()]


def verify_keyword(ctx: VerifyContext) -> RewardResult:
    expected = str(ctx.task.ground_truth["keyword"]).lower()
    hit = expected in ctx.summary.final_text.lower()
    return RewardResult(
        reward=1.0 if hit else 0.0,
        success=hit,
        components={"keyword_match": 1.0 if hit else 0.0},
    )


def create_quiz_env() -> ToolEnvironment:
    # 单轮无工具任务只需传 tools=()；多轮工具任务直接传入 @tool 函数列表（或继承 ToolEnvironment）
    return ToolEnvironment(tools=[lookup_capital], verifier=verify_keyword)


async def main() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    policy = MockPolicyClient(
        lambda req, turn: MockTurnScript(text="The capital of France is Paris."),
        tokenizer=tokenizer,
    )
    coordinator = GroupRolloutCoordinator(policy, tokenizer)
    runner = EvalRunner(
        coordinator,
        default_group_builder=DefaultEnvGroupBuilder(create_quiz_env),
    )

    tasks = [
        TaskSpec(
            task_id="geo-1",
            domain="quiz",
            prompt=[{"role": "user", "content": "What is the capital of France?"}],
            ground_truth={"keyword": "paris"},
        )
    ]
    report = await runner.evaluate(tasks, RolloutConfig(group_size=2, max_turns=2))
    print(report.metrics)


if __name__ == "__main__":
    asyncio.run(main())
```

#### 进阶：多维门控打分与 LLM-as-a-Judge 自由组合（原生 Python，零 DSL 束缚）
`lego-rl` 不强制任何算子 DSL——直接在普通 `async def verify(ctx: VerifyContext) -> RewardResult` 中用原生 Python 控制流组合规则门控与 [`examples/verifiers/llm_judge.py`](../../examples/verifiers/llm_judge.py)（如果 judge 返回 `INFRA_ERROR` / `TIMEOUT`，原样透传即可触发框架重试隔离）：

```python
from examples.verifiers.llm_judge import LLMJudgeVerifier
from lego_rl.env import RewardResult, VerifyContext, VerifyStatus

judge = LLMJudgeVerifier(
    model="deepseek-chat",
    api_key="sk-...",
    base_url="https://api.deepseek.com/v1",
    rubric="Score 1.0 (passed=true) if factually accurate and concise, else 0.0.",
)


async def verify_with_gate_and_judge(ctx: VerifyContext) -> RewardResult:
    # 1. 低成本规则门控：格式不达标直接短路归零，不花钱调 Judge
    if "ANSWER:" not in ctx.summary.final_text:
        return RewardResult(reward=0.0, success=False, components={"format": 0.0, "judge": 0.0})

    # 2. 异步调用独立 Judge 服务（保留 INFRA_ERROR / TIMEOUT 故障状态）
    j_res = await judge.verify(ctx)
    if j_res.status != VerifyStatus.OK:
        return j_res

    total = 0.2 * 1.0 + 0.8 * j_res.reward
    return RewardResult(
        reward=total,
        success=j_res.success,
        components={"format": 1.0, "judge": j_res.reward},
    )
```

---

### 形态 B / C / D 速览（完整实战模板见 [`custom-integration-guide.md`](custom-integration-guide.md)）

除纯 Python 进程内环境外，`lego-rl` 原生提供另外三种主流生产接入形态：

- **形态 B — 沙箱驱动 Coding / Terminal 环境（策略与机制解耦）**：
  - 核心积木 `SandboxEnvironment(provider, verifier=..., prepare_sandbox=...)` 提供隔离沙箱生命周期与内置 `bash` + 自定义扩展工具；
  - 搭配 Post-Rollout 隐藏测试注入（参考 [`examples/environments/terminal_bench/`](../../examples/environments/terminal_bench/)）或双沙箱净室验证积木 `CleanRoomVerifier(verify_provider, scorer=...)`（参考 [`examples/environments/python_bugfix/`](../../examples/environments/python_bugfix/)）。
- **形态 C — 独立进程 / 多语言远程环境服务（`RemoteEnvServer`）**：
  - 5 行代码把任意 `Environment` 暴露为独立 HTTP 服务（1 个服务默认并发承载 `max_sessions=1024` 条跨任务 rollout，支持 `use_task_id_only=True` 让 `ground_truth` 永不出服务端），或由 Go/Rust/Java 微服务直接实现 5 个 REST 端点（详见 [`custom-integration-guide.md` 第 2 节](custom-integration-guide.md#2-接入你自己的远程环境服务python-或任意语言)）。
- **形态 D — 外部黑盒 Agent Harness（SWE-agent / OpenHands / Codex CLI / OpenAI SDK）**：
  - 用 `SubprocessAgentHarness` 或 `SandboxedAgentHarness` 包装，配 `lego_rl.environment.type: harness` 即可经 Worker 本机 `LocalHarnessProxy` 自动保留 TITO 与 Score Centering `topk_log_probs`（详见 [`custom-integration-guide.md` 第 3 节](custom-integration-guide.md#3-接入外部黑盒-agent-harnesscodex-cli--claude-code--swe-agent--openhands--openai-sdk) 及 [`examples/environments/harness_coding/`](../../examples/environments/harness_coding/)）。

---

## 3. 一键接入新版 `verl` V1 大规模训练

`lego-rl` 通过 `verl` V1 官方配置项 `actor_rollout_ref.rollout.agent.agent_loop_manager_class` 零侵入挂载，**不需要 fork 或修改 `verl` 任何一行代码**。

> **查阅全部配置参数与并发模型**：所有 `lego_rl.*` 配置项的精确含义、默认值、多任务远程环境并发关系、Parquet 列契约以及 Score Centering 必配清单，请参见 [**`docs/guides/configuration-reference.md`**](configuration-reference.md)。

### 3.1 注册并配置你的自定义环境

将你的自定义环境工厂（无参 `() -> Environment`，或声明 `sandbox_provider` 参数以自动接收 `lego_rl.sandbox` 注入的沙箱后端，如 `create_env(sandbox_provider=None) -> Environment`）写在任意可 import 的模块里，然后参考 [examples/recipes/verl_v1_grpo_multi_domain.yaml](../../examples/recipes/verl_v1_grpo_multi_domain.yaml) 或 [examples/environments/deepcoder/train.sh](../../examples/environments/deepcoder/train.sh) 配置 Hydra：

```yaml
data:
  train_files: data/train.parquet
  val_files: data/val.parquet
  return_raw_chat: true        # 必配：保留原始对话消息列表给 LegoAgentLoopManager

transfer_queue:
  enable: true                 # 必配：启用 verl V1 TransferQueue 数据通道

actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-7B-Instruct
  rollout:
    name: vllm
    n: 8
    calculate_log_probs: true
    response_length: 4096
    agent:
      num_workers: 4
      agent_loop_manager_class: lego_rl.adapters.verl.manager.LegoAgentLoopManager

lego_rl:
  tool_parser: hermes          # 复用 verl 原生 ToolParser（无工具环境自动跳过解析，多域零冲突）
  # 单环境配置（4 种通用接入模式: custom | custom_group | remote_http | harness）：
  environment:
    type: custom
    factory: my_pkg.envs:create_quiz_env
  # 或多领域混合训练（按数据集中 domain / data_source 自动路由，支持按域独立 sandbox 与 rollout 超参）：
  # environments:
  #   math:
  #     factory: examples.environments.calculator_math.env:create_env
  #     rollout:
  #       max_turns: 4
  #   swe:
  #     factory: examples.environments.python_bugfix.env:create_env
  #     rollout:
  #       max_turns: 30
  #       episode_timeout_s: 900.0
  #   remote_env:
  #     endpoint: http://env-server:8080
  #     use_task_id_only: true
  sandbox:
    provider: local            # 按规模平滑切换: local -> harbor -> code_pool / warm_pool / k8s
  rollout:
    group_size: 8
    min_group_size: 6          # Partial-Group Fallback：单条沙箱故障不浪费整组算力
    max_turns: 16
    step_timeout_s: 30.0
    verify_timeout_s: 120.0
    episode_timeout_s: 300.0
    infra_error_retries: 2
```

### 3.2 通过 `verl` CLI 启动（注意 `+lego_rl...` 语法）

因为 `lego_rl` 是上游 `verl` 默认 Hydra struct schema 之外的顶层配置节点，通过命令行覆盖时需加 `+` 前缀：

```bash
uv run python -m verl.trainer.main_ppo \
  data.return_raw_chat=True \
  transfer_queue.enable=True \
  ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=lego_rl.adapters.verl.manager.LegoAgentLoopManager \
  +lego_rl.tool_parser=hermes \
  +lego_rl.environment.type=custom \
  +lego_rl.environment.factory=my_pkg.envs:create_quiz_env \
  +lego_rl.sandbox.provider=harbor \
  +lego_rl.sandbox.backend=docker
```

### 3.3 从本地开发平滑扩展到大规模集群（代码零修改）

只需改 `lego_rl.sandbox.provider` 一行配置：
- **本地/单卡调试**：`provider: local`（零 Docker 依赖，基于临时目录子进程，默认 `scrub_host_env: true` 自动剥离宿主机 `*_API_KEY`/`*_TOKEN`/`KUBECONFIG`/`SSH_AUTH_SOCK`；无 OS 隔离，不用于多卡正式集群）
- **小中规模（10 ~ 200 并发）**：`provider: harbor` + `backend: docker | modal | daytona | e2b | kata`（原生支持 `environment/Dockerfile` 构建上下文与 `max_concurrent_acquires` 冷启动限流）
- **算法竞赛单文件代码（Tier 1）**：`provider: code_pool` + `endpoint: http://sandboxfusion:8080`
- **千级~万级自建集群（Tier 2）**：先执行 `kubectl apply -f examples/recipes/k8s_sandbox_network_policy.yaml`，部署独立 `WarmPoolBroker`（后端接 `K8sSandboxProvider(runtime_class_name="gvisor")`），训练侧配 `provider: warm_pool` + `endpoint: http://warm-pool-broker:8090`

---

## 4. 新手必看避坑自检清单

在把新环境送上 GPU 集群前，请逐条核对以下 6 项：

1. **绝不把基础设施故障标为 `reward = 0.0`**：
   - 模型写错语法/调错工具 → 返回 `StepStatus.TASK_ERROR`（属于模型能力，正常训练）；
   - 沙箱 OOM / 网络断连 / Verifier 5xx → 返回 `StepStatus.INFRA_ERROR` 或 `VerifyStatus.INFRA_ERROR`（自动重试，仍失败则剔除，绝不污染梯度；在有状态容器/终端环境中建议设 `lego_rl.rollout.retry_after_first_turn: false`，仅对首轮前启动故障重试，避免对模型行动后引发的崩溃反复重抽带来 GRPO Selection Bias）。
2. **重型 CPU 校验必须进程外隔离**：
   - 不要在进程内 `async def verify()` 中直接跑耗时的同步 `SymPy` 或本地编译；放到 `RemoteEnvServer` 或沙箱中执行，避免卡死 `asyncio` 事件循环。
3. **隐藏测试绝不能放进初始沙箱**：
   - 使用 Post-Rollout 隐藏测试注入（参考 [`examples/environments/terminal_bench/env.py`](../../examples/environments/terminal_bench/env.py)）或 `CleanRoomVerifier` 洁净室产物验证（参考 [`examples/environments/python_bugfix/env.py`](../../examples/environments/python_bugfix/env.py)），确保 `step()` 期间模型无法看到或篡改测试集。
4. **数据集 `uid` 不能包含下划线 `_`**：
   - `verl` V1 的 `tq_schema.uid_of()` 按首个 `_` 切分键名，确保 prompt `uid` 使用连字符或十六进制（如 `task-001` 而非 `task_001`）。
5. **`close()` 必须幂等且不抛异常**：
   - 超时、取消或失败时 `EpisodeRunner` 会自动在 `finally` 中调用 `close()`；确保重复调用 `close()` 安全无副作用。
6. **上 GPU 前跑一次 `lego-rl check-data` 预检，并按需开启 `lego_rl.debug` 抽样落盘**：
   - 先用 `MockPolicyClient` 跑单测（毫秒级），再用 `OpenAIPolicyClient` 接真实模型 API 跑 10~20 道题验证工具与打分；
   - 启动 `verl` 前执行 `uv run lego-rl check-data data/train.parquet --config your_cfg.yaml`，1 秒拦截 `uid` 下划线、未注册 `data_source` 域名或 `env.reset()` 初始化错误；
   - 真机训练时可加 `+lego_rl.debug.dump_jsonl_dir=/path/to/rollout_logs`（默认 5% 抽样 + `INFRA_ERROR` / 超时 / 工具报错 100% 落盘），随时用 `jq` 查看多轮对话、`diagnostics` 与 `response_mask` token 统计。

---

## 下一步推荐阅读

- 需要对接**非 Python 远程环境服务、自定义组级打分（`custom_group`）、外部 CLI Harness（`SubprocessAgentHarness`）或私有沙箱平台（`SandboxProvider` SPI）** → [`custom-integration-guide.md`](custom-integration-guide.md)
- 查阅全部 **`lego_rl.*` 与 `verl` V1 配置参数字典及 Parquet 契约** → [`configuration-reference.md`](configuration-reference.md)
