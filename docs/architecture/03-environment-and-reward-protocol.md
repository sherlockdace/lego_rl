# 03. 环境与 Reward 协议设计（Decoupled Env Spec）

本文档详细定义 `lego-rl` 的 **Environment & Verifier Plane** 协议。该层融合了 **NVIDIA NeMo-Gym（Resources Server + 独立 Verifier）** 与 **Thinking Machines Tinker Cookbook（`Env` / `EnvGroupBuilder`）** 的设计精华，确保环境代码**完全独立于 `verl` 与训练算法**，一次编写即可同时用于本地单测、离线 Benchmark 评估与大规模 RL 训练。

---

## 1. 设计目标与核心约束

1. **零训练框架依赖**：编写一个新环境只需要 `lego_rl.env`（纯 Python + `pydantic` / `asyncio`），绝不需要安装 `verl`、`torch`、`vllm` 或 `ray`。
2. **双部署形态统一抽象**：
   - **In-Process Async Mode**：轻量环境（数学校验、逻辑推理、结构化格式、轻量规则/API 模拟）直接以 Python 协程运行，零网络开销。
   - **Remote Env Server Mode**：有状态、多语言、重依赖或需要挂载大型沙箱的环境（SWE、Terminal、Browser、OS、数据库）可独立部署为无侵入的 HTTP REST 微服务（类 NeMo-Gym `ResourcesServer`），训练侧通过 `RemoteEnvClient` 无缝调用——**对上层 `GroupRolloutCoordinator` 呈现完全一致的 `Environment` 接口**。
3. **支持多样化 Reward 形态**：
   - **Outcome Reward（终态验证）**：轨迹结束后调用 `verify()`，支持单元测试执行、正则/符号数学校验、LLM-as-a-Judge 或多维 Rubric 组合。
   - **Step / Process Reward（过程奖励）**：每次 `step()` 可返回可选的 `step_reward`（默认累加进轨迹总奖励 `rm_scores[-1]`；开启 `lego_rl.rollout.place_step_rewards=True` 时可按 `TurnSpan` 落于各轮末位 token）。
   - **Group-Level Reward（组级对比奖励）**：支持 `EnvGroupBuilder.compute_group_rewards()`（借鉴 Tinker Cookbook），用于需要组内横向比较或共享校验资源的场景（如 pairwise judge、多样性奖励、共享测试编译产物）。

---

## 2. 核心抽象模型

### 2.1 数据契约（Pydantic Schema 概念定义）

```python
# 对应 src/lego_rl/env/protocol.py

class TaskSpec(BaseModel):
    task_id: str                                # 全局唯一任务 ID
    domain: str = "default"                     # 领域标识，如 "terminal_bench", "swe", "math"
    prompt: list[dict[str, Any]] = Field(default_factory=list)  # 可省略，由环境或 Harness 生成初始消息
    ground_truth: dict[str, Any] = {}           # 仅环境/Verifier可见，严禁泄露给模型
    sandbox_spec: dict[str, Any] | None = None  # 可选沙箱规格（传给 SandboxSpec.model_validate）
    metadata: dict[str, Any] = {}               # 难度、数据源、initial_files、setup_command 等

class Observation(BaseModel):
    messages: list[dict[str, Any]] = []         # 追加到对话上下文的观察消息（tool / user 角色）
    raw_content: str | None = None              # 可选原始文本（调试/日志用）
    attachments: list[dict[str, Any]] = []      # 预留多模态扩展（图片/截图引用）
    info: dict[str, Any] = {}

class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    raw_text: str                               # 模型本轮解码的原始文本（不含 token_ids/logprobs！）
    tool_calls: list[ToolCall] = []             # 解析后的结构化工具调用列表
    stop_reason: Literal["stop", "tool_calls", "length"] = "stop"

class StepResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    observation: Observation = Field(default_factory=Observation)
    step_reward: float = 0.0                    # 过程奖励（默认 0.0）
    done: bool = False                          # 是否终止 episode
    status: StepStatus = StepStatus.OK          # OK | TASK_ERROR | TIMEOUT | INFRA_ERROR
    error_detail: str | None = None
    metrics: dict[str, float] = {}              # 步级诊断指标（如命令耗时、退出码）

class RewardResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    reward: float                               # 主标量奖励（供 RL 算法直接消费）
    success: bool | None = None                 # 可选二值成功标志（用于 Pass@K 统计）
    components: dict[str, float] = {}           # 分项打分（如 {"tests": 0.8, "format": 0.2}）
    status: VerifyStatus = VerifyStatus.OK      # OK | INFRA_ERROR | TIMEOUT
    diagnostics: dict[str, Any] = {}            # 失败日志、测试输出摘要（用于离线归因分析）

class TrajectorySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str
    messages: list[dict[str, Any]] = []
    final_text: str = ""
    num_turns: int = 0
    step_rewards: list[float] = []
    metadata: dict[str, Any] = {}
```

> **架构红线**：注意 `Action` 中**故意不包含** `token_ids`、`logprobs`、`routed_experts` 或 `policy_version`。所有与模型内部概率和分词相关的信息全部留在 `lego-rl` 的 Bridge/Provenance 层，环境永远只看业务语义。

---

### 2.2 单环境接口：`Environment`

```python
class Environment(ABC):
    """单个 Episode 的有状态环境抽象。每次 Rollout 对应一个独立实例/Session。"""

    @abstractmethod
    async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
        """初始化环境（如租借沙箱、注入题目数据），返回初始观察与可用工具声明。"""

    @abstractmethod
    async def step(self, action: Action) -> StepResult:
        """执行一步动作（调用工具 / 运行命令 / 推进状态机），返回观察与过程奖励。"""

    @abstractmethod
    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        """轨迹结束后执行最终验证与打分（如跑隐藏单元测试、校验最终状态）。"""

    async def close(self) -> None:
        """幂等释放资源（归还/销毁沙箱、清理临时 Session 状态）。纯内存无状态环境默认空实现即可。"""
        return None
```

### 2.3 组级工厂接口：`EnvGroupBuilder`（借鉴 Tinker Cookbook）

在 GRPO、RLOO、Best-of-N 等算法中，一道题需要并行展开 $G$ 个环境实例。`EnvGroupBuilder` 提供了组级抽象，既能统一创建组内环境，又支持组级共享优化与组级打分：

```python
class EnvGroupBuilder(ABC):
    """负责为同一 Task 构建一组（G 个）相互隔离的 Environment，并支持可选的组级打分。"""

    @abstractmethod
    async def make_envs(self, task: TaskSpec, group_size: int) -> list[Environment]:
        """创建 G 个相互隔离的环境实例（可在底层复用只读镜像/快照以加速）。"""

    async def compute_group_rewards(
        self,
        task: TaskSpec,
        results: Sequence[RewardResult],
        summaries: Sequence[TrajectorySummary],
    ) -> list[RewardResult]:
        """可选钩子：默认直接透传单条 RewardResult；可覆写实现 Pairwise Judge 或多样性加成。"""
        return list(results)
```

`make_envs` 应返回恰好 `group_size` 个独立实例。返回前出现异常或被取消时，构建器负责关闭已经创建的实例。默认构建器已处理这一情况。返回后由调度器负责关闭。每次异步分配和每次 `reset()` 分别受 `reset_timeout_s` 限制，同步工厂应避免阻塞事件循环。

首批分配遇到超时、连接错误或 HTTP 客户端异常时，调度器按 `infra_error_retries` 和指数退避重试。主批次最终失败时，按请求的主轨迹数记入基础设施错误，不计超采名额。探针分配失败时保留主批次。单条轨迹重试时只申请一个替代环境，沿用该轨迹的重试预算。配置错误和返回数量错误会直接抛出。

`compute_group_rewards` 按输入顺序为每条轨迹返回一个 `RewardResult`。组级评分每次调用受 `verify_timeout_s` 限制。发生异常、返回数量或类型不符、返回 `INFRA_ERROR` 或 `TIMEOUT` 时，调度器按 `infra_error_retries` 与指数退避策略重试整个组的评分，复用已有轨迹和摘要，不再采样。设置 `retry_after_first_turn=false` 会关闭组级评分重试。评分服务应支持幂等调用，并将输入视为只读。

最终调用如有个别评分失败，调度器剔除对应轨迹，清理其侧车记录，并重新判断 `min_group_size`。若整次调用异常或返回结构不合法，则整组不可用。有效轨迹使用最终评分计算分项指标，训练奖励保留逐步奖励之和。

**独立评测在组筛选前统计主轨迹**。`total_trajectories` 和 `metrics["count"]` 统计参与判分的主轨迹与最终基础设施失败。每条轨迹的内部重试只计一次，额外探针、取消的任务和超采后未选中的成功结果不计入。基础设施失败只进入错误率，缺失评分用 `None` 表示。`metrics["valid_count"]`、平均轮数、奖励与成功率使用有效判分结果，奖励包含步骤奖励。`retained_trajectories` 统计通过组门槛后实际保留的主轨迹。

例如同组两条主轨迹中一条成功，另一条基础设施失败，错误率为 50%。当 `min_group_size=2` 时该组没有可交付轨迹，评测仍保留一条有效评分。

---

## 3. Remote Env Server 协议（类 NeMo-Gym `ResourcesServer`）

当环境满足以下任意条件时，推荐将其部署为独立的 **Remote Env Server**，而非跑在 `verl` Worker 进程内：
- 环境依赖与其他环境或训练镜像冲突（例如不同 Python/OS/数据库依赖）；
- 环境本身需要挂载远程沙箱集群或重型第三方服务（浏览器、代码库、评测沙箱）；
- 希望由独立业务团队维护环境与 Verifier 服务，通过标准接口向多个训练任务供数。

### 3.1 HTTP REST 标准端点

借鉴 NeMo-Gym 的 `seed_session` / `verify` 与会话隔离设计，Remote Env Server 只需暴露 5 个极简 REST 端点：

| 方法与路径 | 功能 | 说明 |
| :--- | :--- | :--- |
| `POST /v1/sessions` | 对应 `reset()` | 传入 `TaskSpec`（或 `task_id`）+ `seed` + `lease_ttl_s`，创建隔离 Session，返回 `session_id`、`observation`、`tools`、`lease_expires_at`、`worker_url`。 |
| `POST /v1/sessions/{id}/step` | 对应 `step()` | 传入 `Action`，路由至对应 Session 状态执行，返回 `StepResult`。 |
| `POST /v1/sessions/{id}/verify` | 对应 `verify()` | 传入 `TrajectorySummary`，在服务端隔离状态中运行隐藏测试/校验，返回 `RewardResult`。 |
| `DELETE /v1/sessions/{id}` | 对应 `close()` | 幂等销毁 Session 并释放底层沙箱。 |
| `GET /v1/health` | 健康与容量探针 | 返回当前活跃 Session 数、最大并发水位、平均延迟，供上层限流与负载均衡。 |

### 3.2 并发模型、参数说明与防泄漏机制（Session Lease）

- **1 个远程服务支撑多任务高并发**：单个 `RemoteEnvServer` 进程内部以 `session_id -> _SessionEntry` 隔离并发 rollout，**不需要**为每个任务或每条 rollout 启动独立服务器。关键构造参数：
  - `max_sessions`（默认 `1024`）：单副本最大并发活跃 session 数（含创建中会话），超限返回 HTTP `503` 触发背压；
  - `default_lease_ttl_s`（默认 `600.0`）：未显式指定时的默认会话租约秒数；
  - `reaper_interval_s`（默认 `5.0`）：后台孤儿清理循环扫描间隔；
  - `max_step_cache_size`（默认 `2`）：每 session 保留的最近 `turn_index` 幂等结果条数上限（防止长对话缓存无限增长）；
  - `advertised_url`（可选）：多副本水平扩展时返回给客户端的本副本直连地址。
- **Ground Truth 不出服务端**：对于防作弊敏感任务，客户端只需传 `task_id`（`use_task_id_only=True`），`Env Server` 通过 `task_loader(task_id)` 从受控存储加载 `ground_truth` 与测试脚本，防止任何环节泄露给模型。
- **强制租约（Lease TTL）**：每个 Session 创建时绑定 `lease_ttl_s`，返回的 `lease_expires_at` 统一使用 **UTC Unix 时间戳（`time.time()`）** 以确保跨进程/跨主机可比；每次 `step` 自动续租；一旦训练进程崩溃未调用 `DELETE`，服务端后台 Reaper 自动回收 Session 及关联沙箱。
- **幂等键（Idempotency Key）**：`step` 请求携带 `(session_id, turn_index)`，网络超时重试时避免重复执行有副作用的命令（如重复写入文件或重复提交）。
- **多副本粘性路由与共享连接池**：水平扩展多个 `RemoteEnvServer` 副本时，服务端通过 `advertised_url` 在 `CreateSessionResponse.worker_url` 返回归属副本地址，`RemoteEnvClient` 后续 `step`/`verify`/`close` 自动直连该副本，避免跨副本 404；高并发下通过 `RemoteEnvGroupBuilder` 共享单个 `httpx.AsyncClient` 连接池，防止每个环境实例独立建池耗尽文件描述符。

---

## 4. Verifier 极简契约与自由打分（NeMo-Gym 风格）

参考 NVIDIA NeMo-Gym `SimpleResourcesServer.verify()` 的设计哲学，`lego_rl.env.verifier` **绝不强加僵化的组合算子 DSL 或绑定特定业务打分公式**，而是只提供统一、零束缚的 `VerifyContext` 与极简 `Verifier` 接口：

```python
@dataclass
class VerifyContext:
    task: TaskSpec
    summary: TrajectorySummary
    state: dict[str, Any] = field(default_factory=dict)
    sandbox_provider: Any | None = None
    sandbox_handle: Any | None = None
    _rollout_sandbox_released: bool = field(default=False, init=False, repr=False)

    def mark_rollout_sandbox_released(self) -> None: ...
    @property
    def rollout_sandbox_released(self) -> bool: ...

class Verifier(ABC):
    @abstractmethod
    async def verify(self, ctx: VerifyContext) -> RewardResult: ...
```

任务开发者可以用任意原生 Python 控制流（`if/else`、`asyncio.gather`、权重加总、门控逻辑）自由编写打分函数（`CallableVerifier` 自动兼容单参数 `fn(ctx)` 与双参数 `fn(task, summary)` 的同步/异步函数）：

1. **Deterministic Verifier（确定性验证器）**：
   - 代码单元测试执行（退出码 / 按通过率连续给分）、数学等价性校验、JSON Schema / IFEval 约束、Terminal-Bench 状态断言。
2. **Model-Based Verifier（独立 Judge 验证器，参考示例 [`examples/verifiers/llm_judge.py`](../../examples/verifiers/llm_judge.py)）**：
   - 通过独立异步 Judge Endpoint（与训练 Policy 推理池隔离，避免争抢训练 GPU 显存与吞吐）进行 Rubric 打分，保持严格的 `INFRA_ERROR` / `TIMEOUT` 故障隔离。
3. **分项指标自动汇总**：
   - 任何任务写入 `RewardResult.components`（如 `{"tests": 0.8, "format": 0.2}`）的细粒度分数，都会通过 `aggregate_metrics` 与 `aggregate_metrics_by_domain` 自动按域汇总上报，无需任何框架侧组合器包装。

### 4.1 Verifier 与 Rollout 的解耦及防 Reward Hacking 设计

在 Coding / Terminal / SWE 类任务中，必须严格防止两类风险：**（1）模型在 rollout 期间偷看或篡改答案/测试集（Reward Hacking）；（2）耗时/重 CPU 验证阻塞调度事件循环。**

`lego-rl` 的 `Environment`（`reset` / `step` / `verify` / `close`）+ `RemoteEnvServer`（`use_task_id_only` + 服务端 `task_loader`）+ `SandboxProvider`（`upload_bytes` / `download_bytes` / `exec`）天然支持以下两种防作弊解耦验证模式：

| 验证模式 | 执行流程 | 适用场景 | 防作弊强度 |
| :--- | :--- | :--- | :--- |
| **模式 1：Post-Rollout Test Injection（结束后注入隐藏测试）** | 1) `reset()` 拉起**不含隐藏测试**的干净沙箱；<br>2) `step()` 阶段模型完全看不到测试文件；<br>3) Rollout 彻底结束后，`verify()` 先强清 `/tests` 与 `/logs/verifier/reward.{txt,json}`（防模型在 `step()` 预置伪造满分文件），再上传隐藏测试执行并读取 `/logs/verifier/reward.{txt,json}`（或回退退出码）；<br>4) `close()` 销毁沙箱。 | **Terminal-Bench 2.0 / OS 状态变更类任务**（需检查容器内文件、进程、配置等完整终态） | **高**：杜绝 rollout 期间偷看测试与伪造 `reward.txt`，但仍需注意极端模型在 rollout 期间篡改系统二进制。 |
| **模式 2：Clean-Room Artifact Verification（洁净室产物验证，Coding 推荐）** | 1) `step()` 结束后，通用积木 `CleanRoomVerifier` 仅从 rollout 沙箱提取**纯产物**（如 `git diff` patch）并立刻释放 rollout 沙箱（`ctx.mark_rollout_sandbox_released()`）；<br>2) 经任务侧可插拔 `artifact_validator`（如 [`examples/environments/python_bugfix/env.py`](../../examples/environments/python_bugfix/env.py) 的 `validate_python_patch_paths()`，拦截 `..`、绝对路径、符号链接及 `sitecustomize.py`/`conftest.py`/`pytest.py` 等劫持文件）校验；<br>3) 将合法纯 patch 投递给**全新的验证沙箱**执行 `git apply` + 隐藏单元测试（超时记 `reward=0.0, VerifyStatus.OK`，防幸存者偏差）。 | **SWE-bench / 代码生成类任务**（终态可由代码补丁完整表达） | **最高**：即使模型在 rollout 沙箱内篡改了 `pytest`、留了后台进程或试图在补丁里夹带测试劫持脚本，也无法影响洁净室打分；且 rollout 沙箱可立刻归还温池复用。 |

> **重型 Verifier 隔离纪律**：无论采用哪种模式，任何重型纯 Python CPU 校验（如复杂 SymPy 化简、本地编译）或长耗时验证，都**严禁**同步运行在 `GroupRolloutCoordinator` 的 `asyncio` 事件循环线程内，必须通过 `RemoteEnvServer`、独立沙箱或专用 CPU Verifier Worker 进程池做进程外隔离，并为 `verify()` 配置独立的 `verify_timeout_s`。

---

## 5. “一次编写，处处运行”的工作流

因为 `Environment` 完全解耦，一个新环境从开发到上大规模训练的完整生命周期极其顺滑：

```mermaid
flowchart LR
    Dev["1. 本地编写 Environment & Verifier\n(纯 Python, pytest 毫秒级单测)"]
    Eval["2. 离线 Eval Harness\n(接任意 OpenAI/vLLM API 跑基准分)"]
    Smoke["3. 单机小规模 RL 联调\n(verl + In-Process/Docker Harbor)"]
    Scale["4. 大规模集群训练\n(verl + Remote Env Server + K8s WarmPool)"]

    Dev --> Eval --> Smoke --> Scale
```

这套流程把“环境 Bug / Reward Hacking”的排查成本从昂贵的数百卡 GPU 训练阶段，彻底前移到了免费的本地 CPU 单测和离线 Eval 阶段。

### 5.1 借鉴 `NeMo-RL + NeMo-Gym` 的克制增强（取其精华、去其冗余）

针对多任务混合训练与离线验证，只吸收 `NeMo-RL + NeMo-Gym` 中最实用的三项轻能力，**绝不引入其 4 层 HTTP 微服务或环境侧 `ModelServer`**：
1. **按 `task.domain` 自动路由（多任务混合）**：`EnvRegistry.resolve_group_builder(task)` 允许同一训练 batch 混合不同领域任务（Math / Terminal / SWE），调度层自动分发至对应的 `EnvGroupBuilder`。
2. **分域指标聚合（`aggregate_metrics_by_domain`）**：按 `domain` 自动输出 `domain/<name>/reward/mean`、`success_rate`、`infra_error_rate`，方便多任务 RL 监控各子域收敛。
3. **独立离线评测器（`lego_rl.bridge.EvalRunner`）**：复用同一个 `GroupRolloutCoordinator`，在上 GPU 集群前即可本地批量验证环境吞吐、`infra_error_rate`、平均轮次与奖励分布。
