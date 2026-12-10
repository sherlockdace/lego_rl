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

仓库内置了通用多域离线评测脚本 [`examples/recipes/eval_openai_api.py`](../../examples/recipes/eval_openai_api.py)，以及两个完整示范环境：
- **竞赛编程真实训练范例**：[`examples/environments/deepcoder/`](../../examples/environments/deepcoder/)（`Qwen/Qwen3-4B-Instruct-2507` + `DeepCoder-Preview-Dataset` / `LiveCodeBench v5` + `verl` V1 Score Centering）；
- **Clean-Room 防作弊代码修复范例**：[`examples/environments/python_bugfix/`](../../examples/environments/python_bugfix/)（多轮 `bash` + `git diff` 净室验证 + `RemoteEnvServer`）。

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

### 形态 A：轻量纯 Python 进程内环境（数学 / 逻辑 / API 模拟）

适合无隔离需求、单步耗时 `< 50ms` 的任务。写完后立刻可用 `EvalRunner` 做并发评测：

```python
import asyncio
from lego_rl.env import (
    Action,
    DefaultEnvGroupBuilder,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)
from lego_rl.bridge import (
    EvalRunner,
    GroupRolloutCoordinator,
    MockPolicyClient,
    MockTurnScript,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
)


class KeywordQuizEnv(Environment):
    """最小自定义环境示例：要求模型回答包含目标关键词。"""

    def __init__(self) -> None:
        self._task: TaskSpec | None = None

    async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
        self._task = task
        return Observation(messages=list(task.prompt)), []

    async def step(self, action: Action) -> StepResult:
        # 单轮问答：收到模型输出即结束
        return StepResult(observation=Observation(messages=[]), done=True, status=StepStatus.OK)

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        assert self._task is not None
        expected = str(self._task.ground_truth["keyword"]).lower()
        hit = expected in trajectory_summary.final_text.lower()
        return RewardResult(
            reward=1.0 if hit else 0.0,
            success=hit,
            components={"keyword_match": 1.0 if hit else 0.0},
            status=VerifyStatus.OK,
        )

    async def close(self) -> None:
        self._task = None


async def main() -> None:
    tokenizer = SimpleUTF8TokenBuilder()
    # 本地单测用 MockPolicyClient；接入真实模型直接换成 OpenAIPolicyClient
    policy = MockPolicyClient(
        lambda req, turn: MockTurnScript(text="The capital of France is Paris."),
        tokenizer=tokenizer,
    )
    coordinator = GroupRolloutCoordinator(policy, tokenizer)
    runner = EvalRunner(
        coordinator,
        default_group_builder=DefaultEnvGroupBuilder(KeywordQuizEnv),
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

#### 进阶：多维打分与 LLM-as-a-Judge 组合
可以使用 `CompositeVerifier` 把规则检查和异步 `LLMJudgeVerifier` 拼成带门控（gate）的组合打分器：

```python
from lego_rl.env import CallableVerifier, CompositeVerifier, LLMJudgeVerifier, RewardResult, VerifierComponent

verifier = CompositeVerifier(
    [
        # 门控项：格式不达标直接短路归零，不花钱调 Judge
        VerifierComponent(
            name="format",
            verifier=CallableVerifier(lambda t, s: RewardResult(reward=1.0 if s.final_text else 0.0)),
            weight=0.2,
            gate=True,
        ),
        VerifierComponent(
            name="llm_judge",
            verifier=LLMJudgeVerifier(
                model="deepseek-chat",
                api_key="sk-...",
                base_url="https://api.deepseek.com",
                rubric="Score 1.0 if factually accurate and concise, else 0.0.",
            ),
            weight=0.8,
        ),
    ]
)
```

---

### 形态 B：沙箱驱动的 Coding / Terminal 环境（原生防 Reward Hacking）

对于需要执行 shell 命令或代码测试的任务，直接复用 `SandboxProvider` SPI 与两种内置防作弊环境——**同一套环境代码无需修改，即可在本地子进程、Harbor (Docker/Modal/Daytona)、WarmPool Broker 和加固 K8s 之间自由切换**：

1. **Post-Rollout Test Injection（适合 Terminal-Bench / OS 状态任务）**：
   - 使用 `HarborTaskEnvironment(provider)`：初始沙箱中**没有任何隐藏测试**，模型完成全部 `step()` 后，`verify()` 再通过 `upload_hidden_tests()` 上传 `task.ground_truth["hidden_tests"]` 并执行测试。
   - 若已有 Terminal-Bench / Harbor 目录结构（`instruction.md` + `task.toml` + `tests/`），直接一行加载：
     ```python
     from lego_rl.sandbox import HarborTaskAdapter, HarborTaskEnvironment, LocalSubprocessSandboxProvider

     task = HarborTaskAdapter.load_task_dir("/path/to/my-task")
     provider = LocalSubprocessSandboxProvider()  # 上集群直接换成 HarborSandboxProvider / WarmPoolSandboxProvider
     env = HarborTaskEnvironment(provider, exec_timeout_s=30.0, verify_timeout_s=120.0)
     ```

2. **Clean-Room Artifact Verification（推荐用于 SWE / 代码修复任务）**：
   - 使用 `CleanRoomCodingEnvironment(rollout_provider, verify_provider=...)`：`verify()` 仅从 rollout 沙箱提取纯 `git diff` 补丁并**立刻释放 rollout 沙箱**；先经 `validate_patch_paths()` 拦截越界路径（`..`、`.git/`、`hidden_tests` 以及 `sitecustomize.py`/`conftest.py`/`pytest.py` 等测试劫持文件），再在一个全新洁净室沙箱中 `git apply` 并运行隐藏测试。
   - **防幸存者偏差**：隐藏测试阶段若因模型写出死循环而超时，按 `reward=0.0`（`VerifyStatus.OK`）正常扣分，而不是当作 `INFRA_ERROR` 丢弃。

---

### 形态 C：独立进程 / 多语言远程环境服务（`RemoteEnvServer`）

当你的环境有重型纯 Python CPU 校验（如复杂 `SymPy`）、特殊系统依赖、或希望由独立团队维护时，用 5 行代码把任意 `Environment` 暴露成独立 HTTP 服务。**只需启动 1 个远程服务进程（默认 `max_sessions=1024`），即可同时并发承载几百个不同任务、不同 GRPO 组的 rollout**（每条 rollout 自动分配独立 `session_id` 与 `lease_ttl_s` 租约，无需按任务起多个服务）：

```python
# run_env_server.py
import uvicorn
from lego_rl.env import CalculatorMathEnv, RemoteEnvServer, TaskSpec

# 服务端持有含 ground_truth 的任务库，客户端只需传 task_id，隐藏答案永不出服务端
TASK_STORE: dict[str, TaskSpec] = {
    "math-1": TaskSpec(
        task_id="math-1",
        domain="math",
        prompt=[{"role": "user", "content": "Compute 123 * 456."}],
        ground_truth={"answer": 56088},
    )
}

server = RemoteEnvServer(
    CalculatorMathEnv,
    task_loader=lambda tid: TASK_STORE[tid],
    max_sessions=512,
    default_lease_ttl_s=600.0,
)

if __name__ == "__main__":
    uvicorn.run(server.app, host="0.0.0.0", port=8080)
```

训练或评测侧只需配置 `RemoteEnvGroupBuilder`（共享 HTTP 连接池 + 自动 Session 亲和性 + 断连自动映射为 `INFRA_ERROR`）：

```python
from lego_rl.env import RemoteEnvGroupBuilder

builder = RemoteEnvGroupBuilder(
    base_url="http://127.0.0.1:8080",
    use_task_id_only=True,  # 只传 task_id，ground_truth 留在服务端
)
```

---

### 形态 D：接入外部黑盒 Agent Harness（SWE-agent / OpenHands / Codex CLI / OpenAI SDK）

如果你已有一套自己控制多轮循环的外部 Agent（只认 OpenAI `OPENAI_BASE_URL`，含 `stream=True` SSE），无需把它拆写成 `reset/step`，直接用 `SandboxedAgentHarness` 或 `SubprocessAgentHarness` 包装，通过 `lego_rl.environment.type: harness` 一键接入 `verl` V1（底层由 `LocalHarnessProxy` 自动保留 TITO 与 Score Centering `topk_log_probs`）：

```python
from lego_rl.bridge import SandboxedAgentHarness, SubprocessAgentHarness
from lego_rl.sandbox import LocalSubprocessSandboxProvider

# 方式 1：用外部 CLI 进程（自动注入 OPENAI_BASE_URL=http://127.0.0.1:<port>/sessions/{sid}/v1）
cli_harness = SubprocessAgentHarness(
    ["python3", "my_external_agent.py"],
    verifier=my_async_verifier,
)

# 方式 2：外部 Agent + 沙箱 + Clean-Room 自动防作弊评分（完整范例见 examples/environments/harness_coding/）
coding_harness = SandboxedAgentHarness(
    LocalSubprocessSandboxProvider(),
    run_agent=my_streaming_openai_agent,
)
```

---

## 3. 一键接入新版 `verl` V1 大规模训练

`lego-rl` 通过 `verl` V1 官方配置项 `actor_rollout_ref.rollout.agent.agent_loop_manager_class` 零侵入挂载，**不需要 fork 或修改 `verl` 任何一行代码**。

> **查阅全部配置参数与并发模型**：所有 `lego_rl.*` 配置项的精确含义、默认值、多任务远程环境并发关系、Parquet 列契约以及 Score Centering 必配清单，请参见 [**`docs/guides/configuration-reference.md`**](configuration-reference.md)。

### 3.1 注册并配置你的自定义环境

将你的自定义环境工厂（无参 `() -> Environment`，或声明 `sandbox_provider` 参数以自动接收 `lego_rl.sandbox` 注入的沙箱后端，如 `create_env(sandbox_provider=None) -> Environment`）写在任意可 import 的模块里，然后参考 [examples/recipes/verl_v1_grpo_multi_domain.yaml](../../examples/recipes/verl_v1_grpo_multi_domain.yaml) 或 [examples/environments/deepcoder/train.sh](../../examples/environments/deepcoder/train.sh) 配置 Hydra：

```yaml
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
  tool_parser: hermes          # 复用 verl 原生 ToolParser（hermes / qwen / deepseek / ...）
  # 单环境配置：
  environment:
    type: custom               # 可选: calculator_math | remote_http | harbor_task | clean_room_coding | harness | custom | custom_group
    factory: my_pkg.envs.make_quiz_env
  # 或多领域混合训练（按数据集中 domain / data_source 自动路由）：
  # environments:
  #   math:
  #     type: calculator_math
  #   swe:
  #     type: clean_room_coding
  #     exec_timeout_s: 30.0
  #   remote_env:
  #     type: remote_http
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
    episode_timeout_s: 600.0
    infra_error_retries: 2
```

### 3.2 通过 `verl` CLI 启动（注意 `+lego_rl...` 语法）

因为 `lego_rl` 是上游 `verl` 默认 Hydra struct schema 之外的顶层配置节点，通过命令行覆盖时需加 `+` 前缀：

```bash
uv run python -m verl.trainer.main_ppo \
  ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=lego_rl.adapters.verl.manager.LegoAgentLoopManager \
  +lego_rl.tool_parser=hermes \
  +lego_rl.environment.type=custom \
  +lego_rl.environment.factory=my_pkg.envs.make_quiz_env \
  +lego_rl.sandbox.provider=harbor \
  +lego_rl.sandbox.backend=docker
```

### 3.3 从本地开发平滑扩展到大规模集群（代码零修改）

只需改 `lego_rl.sandbox.provider` 一行配置：
- **本地/单卡调试**：`provider: local`（零 Docker 依赖，基于临时目录子进程）
- **小中规模（10 ~ 200 并发）**：`provider: harbor` + `backend: docker | modal | daytona`
- **算法竞赛单文件代码（Tier 1）**：`provider: code_pool` + `endpoint: http://sandboxfusion:8080`
- **千级~万级自建集群（Tier 2）**：部署独立 `WarmPoolBroker`（后端接 `K8sSandboxProvider(runtime_class_name="gvisor")`），训练侧配 `provider: warm_pool` + `endpoint: http://warm-pool-broker:8090`

---

## 4. 新手必看避坑自检清单

在把新环境送上 GPU 集群前，请逐条核对以下 6 项：

1. **绝不把基础设施故障标为 `reward = 0.0`**：
   - 模型写错语法/调错工具 → 返回 `StepStatus.TASK_ERROR`（属于模型能力，正常训练）；
   - 沙箱 OOM / 网络断连 / Verifier 5xx → 返回 `StepStatus.INFRA_ERROR` 或 `VerifyStatus.INFRA_ERROR`（自动重试，仍失败则剔除，绝不污染梯度）。
2. **重型 CPU 校验必须进程外隔离**：
   - 不要在进程内 `async def verify()` 中直接跑耗时的同步 `SymPy` 或本地编译；放到 `RemoteEnvServer` 或沙箱中执行，避免卡死 `asyncio` 事件循环。
3. **隐藏测试绝不能放进初始沙箱**：
   - 使用 `HarborTaskEnvironment`（Post-Rollout Test Injection）或 `CleanRoomCodingEnvironment`（Clean-Room Patch Verification），确保 `step()` 期间模型无法看到或篡改测试集。
4. **数据集 `uid` 不能包含下划线 `_`**：
   - `verl` V1 的 `tq_schema.uid_of()` 按首个 `_` 切分键名，确保 prompt `uid` 使用连字符或十六进制（如 `task-001` 而非 `task_001`）。
5. **`close()` 必须幂等且不抛异常**：
   - 超时、取消或失败时 `EpisodeRunner` 会自动在 `finally` 中调用 `close()`；确保重复调用 `close()` 安全无副作用。
6. **在本地先用 `EvalRunner` 跑通再上 GPU**：
   - 先用 `MockPolicyClient` 跑单测（毫秒级），再用 `OpenAIPolicyClient` 接真实模型 API 跑 10~20 道题检查 tool 解析与打分逻辑，确认零 Bug 后再切 `verl` 上 GPU 训练。

---

## 下一步推荐阅读

- 需要对接**非 Python 远程环境服务、自定义组级打分（`custom_group`）、外部 CLI Harness（`SubprocessAgentHarness`）或私有沙箱平台（`SandboxProvider` SPI）** → [`custom-integration-guide.md`](custom-integration-guide.md)
- 查阅全部 **`lego_rl.*` 与 `verl` V1 配置参数字典及 Parquet 契约** → [`configuration-reference.md`](configuration-reference.md)
