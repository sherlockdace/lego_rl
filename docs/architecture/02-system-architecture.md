# 02. 总体系统架构设计

本文档定义 **`lego-rl`** 的顶层系统架构、三层解耦边界、核心数据流、Python 包结构与大规模运行时治理策略（拖尾治理、故障隔离、同步/半异步演进）。

---

## 1. 核心架构思想：三权分立（Three-Plane Separation）

环境可以直接由调用者驱动。独立评测入口接收环境配置、任务和策略客户端。训练框架可以选择复用环境或复用整个调度流程。

每个任务域可以独立决定由谁推进交互。同一批次中，逐步执行的环境与已有 Harness 共用域路由、并发控制、重试、组级评分和结果汇总。

```text
独立评测 / 可选训练适配器
          ↓
GroupRolloutCoordinator → EpisodeRunner
                            ├─ 环境提供 reset / step / verify，由框架推进
                            └─ Harness 提供 run(ctx)，自行组织模型调用和判分
```

Harness 通过 `ctx.base_url` 调用模型，代理记录轨迹。当前至少需要一次可追踪的模型调用。`HarnessEnvironment` 仅用于复用现有注册与调度接口，调用者通过 `harness` 工厂接入。无需额外定义 Agent 类。任务也可由外部调用方直接驱动环境协议。

1. **Environment & Verifier Plane（环境与验证面）**：
   - 负责任务状态管理、工具执行、环境反馈与 Reward 打分（`reset / step / verify / close`）。
   - **绝对不包含**任何 LLM 推理代码、Tokenizer、PyTorch 张量或 `verl` 依赖。
   - **同时支持两种运行形态**：进程内异步对象（In-Process Async，适合数学/逻辑/规则环境）与独立网络服务（Remote Env Server，类 NeMo-Gym `ResourcesServer`，适合代码/OS/多语言/强隔离环境）。
2. **Rollout Bridge & Provenance Plane（`lego-rl` 融合桥接面）**：
   - `evaluate_from_config` 负责原生数据转换、环境装配和资源回收。`EvalRunner` 负责并发评测和指标汇总。
   - 协调器通过 `EnvGroupBuilder` 创建独立实例，处理组超时、提前结束和基础设施故障。采样由 `AbstractPolicyClient` 实现，逐轮记录由 `provenance` 保存。
   - 接入 verl 时，适配器实现策略客户端、token 构建器和轨迹转换器。下文涉及 Ray、TransferQueue 和训练集群的图均描述这一可选部署。
3. **Sandbox Execution Plane（沙箱执行面）**：
   - 通过极简 `SandboxProvider` SPI 隐藏底层运行时差异（Harbor / Docker / Modal / SandboxFusion / K8s WarmPool）。
   - 沙箱只向 Environment 暴露隔离执行能力，不直接与 `verl` 通信。

---

## 2. 系统总体架构图

```mermaid
flowchart TB
    subgraph VERL["verl Training & Serving Runtime (Upstream, Unmodified)"]
        Trainer["RL Trainer V1 (All RL Algos: PPO / GRPO / IS / Score Centering)"]
        TQ["TransferQueue (tq_schema)"]
        LLM["LLMServerClient (vLLM / SGLang Fleet)"]
        Loader["StreamingDataLoader"]
    end

    subgraph BRIDGE["lego-rl Bridge & Provenance Plane"]
        Adapter["LegoAgentLoopManager\n(verl agent_loop_manager_class)"]
        Coord["GroupRolloutCoordinator (EnvGroupBuilder + Straggler Control)"]
        Policy["AbstractPolicyClient / VerlPolicyClient\n(TITO + Metadata Passthrough)"]
        Packer["TrajectoryPacker (Mask Align + Multi-SubTraj Split)"]
    end

    subgraph ENV["lego-rl Environment & Verifier Plane (Zero verl/torch Deps)"]
        EnvLocal["In-Process Async Env\n(Math / Logic / Mock)"]
        EnvClient["RemoteEnvClient (HTTP REST)"]
        EnvSrv["Remote Env Server\n(Session State + Tools + Verifier)"]
    end

    subgraph SANDBOX["Sandbox Execution Plane (SandboxProvider SPI)"]
        Harbor["HarborSandboxProvider\n(Docker / Modal / Daytona)"]
        CodePool["StatelessCodePoolProvider\n(SandboxFusion / Micro-Pool)"]
        K8sPool["WarmPoolSandboxProvider / K8sSandboxProvider\n(WarmPool Broker + gVisor/Kata)"]
    end

    Loader -->|"generate_sequences(prompts)"| Adapter
    Adapter --> Coord
    Coord --> Policy
    Policy <-->|"TITO generate() + logprobs + extra"| LLM
    Coord --> EnvLocal
    Coord --> EnvClient
    EnvClient <-->|"reset / step / verify / close"| EnvSrv
    EnvLocal -.->|"Optional SPI"| CodePool
    EnvSrv --> Harbor
    EnvSrv --> CodePool
    EnvSrv --> K8sPool
    Coord --> Packer
    Packer -->|"tq_schema TensorDict (native tensors + extra_fields)"| TQ
    TQ --> Trainer
```

---

## 3. 端到端多轮 Rollout 时序图

下面的时序图展示了一个典型的 GRPO / StableReinforce 组内多轮轨迹是如何完整执行的：

```mermaid
sequenceDiagram
    participant M as LegoAgentLoopManager
    participant C as GroupRolloutCoordinator
    participant P as VerlPolicyClient
    participant L as verl LLMServerClient
    participant S as ProvenanceStore (Optional)
    participant E as Environment (Local or Remote)
    participant B as SandboxProvider
    participant TQ as verl TransferQueue

    M->>C: run_group(task_spec, group_size=G, current_step=v)
    par For each trajectory i in 1..G
        C->>E: reset(task_spec, seed=i)
        E->>B: acquire(sandbox_spec, timeout_s)
        B-->>E: sandbox_handle
        E-->>C: initial_observation, tools
        loop Until done or max_turns or timeout
            C->>P: sample_turn(prompt_token_ids, sampling_params)
            P->>L: generate(request_id, prompt_ids, sampling_params)
            L-->>P: TokenOutput(token_ids, log_probs, routed_experts, extra_fields)
            opt If record_stability_info=True (off by default)
                P->>S: put(sequence_id, custom_heavy_payload, ttl)
                S-->>P: ProvenanceRef(sequence_id)
            end
            P-->>C: TurnSamplingRecord(tokens, logprobs, topk, routed_experts, policy_version)
            C->>E: step(parsed_action)
            E->>B: exec(sandbox_handle, cmd/tool)
            B-->>E: exec_result
            E-->>C: StepResult(observation, step_reward, done, status)
        end

        C->>E: verify(trajectory_summary)
        E->>B: exec(verifier_tests)
        B-->>E: test_report
        E-->>C: RewardResult(scalar_reward, components, diagnostics)
        C->>E: close()
        E->>B: release(sandbox_handle)
    end

    C->>C: Filter infra_errors & enforce Partial-Group Fallback
    C->>TQ: async_kv_batch_put(tq_schema keys, TensorDict + extra_fields)
    C->>TQ: publish PROMPT_FINISHED / PROMPT_FAILURE tag
```

---

## 4. Python 包结构与依赖隔离红线

为了让“环境完全独立于训练框架”落到工程实处，而非停留在口头上，`lego-rl` 在包依赖层面设立**强单向依赖红线**（由 [`tests/test_import_boundaries.py`](../../tests/test_import_boundaries.py) 基于 AST 自动强制校验）：

```text
src/lego_rl/
├── cli.py                # `uv run lego-rl check-data` 训练前数据集、配置与 env.reset() 静态预检工具
├── env/                  # [纯净层] 零 verl / 零 torch / 零 ray / 零 numpy / 零 sandbox 依赖
│   ├── protocol.py       # Environment, EnvGroupBuilder, TaskSpec, Observation, Action, RewardResult
│   ├── tools.py          # ToolEnvironment (@tool 装饰器与可组合单轮/多轮工具分发基座)
│   ├── server.py         # RemoteEnvServer (FastAPI) 与 RemoteEnvClient / RemoteEnvGroupBuilder
│   ├── verifier.py       # VerifyContext、极简无束缚 Verifier 协议、CallableVerifier、指标聚合
│   └── registry.py       # 环境与任务分域注册表
├── sandbox/              # [沙箱层] 零 verl / 零 torch 依赖
│   ├── spi.py            # SandboxProvider SPI、SandboxSpec/Handle/ExecResult、LocalSubprocessSandboxProvider
│   ├── shell.py          # SandboxEnvironment（通用沙箱工具环境积木）与 bash / upload_files 辅助函数
│   ├── harbor.py         # HarborSandboxProvider（纯底层 Docker / Modal / Daytona 沙箱后端 SPI）
│   ├── clean_room.py     # CleanRoomVerifier（策略无关双阶段洁净室产物验证积木）与通用 Git Patch 解析工具
│   ├── code_pool.py      # StatelessCodePoolProvider（Tier-1 SandboxFusion 协议）
│   ├── warm_pool.py      # WarmPoolBroker（预热池/限流/Lease Reaper/Prometheus）与 WarmPoolSandboxProvider
│   └── k8s.py            # 加固型 K8sSandboxProvider（gVisor/Kata + Default-Deny Egress）
├── provenance/           # [采样元数据层] 仅依赖 pydantic + numpy + 标准库
│   ├── records.py        # TurnSamplingRecord, Trajectory, TrajectoryGroup, ProvenanceRef
│   ├── store.py          # 可选侧车 ProvenanceStore 与 MemoryProvenanceStore（UTC TTL + step GC）
│   └── schema.py         # PluginTensorRegistry（声明响应对齐与 padding 规则）
├── bridge/               # [编排桥接层] 独立于具体 trainer，依赖 env + sandbox + provenance
│   ├── rollout_config.py # 独立评测和多域共用参数
│   ├── environment_config.py # 训练、预检和离线评测共用的环境装配与沙箱注入
│   ├── episode.py        # EpisodeRunner（单条轨迹异步多轮执行、超时与首轮前无偏重试、Provenance 防泄漏）
│   ├── coordinator.py    # GroupRolloutCoordinator（组级协程并发调度、早停、故障与陈旧度治理）
│   ├── rollout_logger.py # RolloutDebugConfig & RolloutJsonlLogger（非阻塞 O_APPEND 轨迹抽样与错误落盘）
│   ├── policy_client.py  # AbstractPolicyClient、ToolParser（HermesToolParser）、MockPolicyClient
│   ├── openai_client.py  # OpenAIPolicyClient（DeepSeek / OpenAI / vLLM 离线评测客户端）
│   ├── token_builder.py  # ConversationTokenBuilder（只追加新观察 delta token，绝不重分词历史生成）
│   ├── packer.py         # TrajectoryPacker（mask 对齐、routed_experts/topk 对齐、多子轨迹拆分）
│   ├── eval_runner.py    # EvalRunner（离线批量并发评测与分域指标报告）
│   ├── openai_protocol.py # OpenAI 请求模型、语义消息归一化与 SSE 流式分块纯函数
│   ├── harness_proxy.py  # LocalHarnessProxy（URL 路由/SSE 流式/采样强制覆盖/回环服务代理）
│   └── harness_runner.py # AgentHarness、SandboxedAgentHarness、SubprocessAgentHarness、HarnessEpisodeExecutor
└── adapters/             # [框架适配层] 唯一允许 import verl / torch / ray 的目录（纯数据面透传，不含 RL 算法）
    └── verl/
        ├── manager.py    # LegoAgentLoopManager & LegoRolloutWorker（对接 agent_loop_manager_class）
        ├── tq_backend.py # TransferQueueBackend、VerlTransferQueueBackend 与 InMemoryTransferQueueBackend
        ├── llm_client.py # VerlPolicyClient（对接 LLMServerClient）与无状态 VerlContinuousTokenBuilder
        ├── converter.py  # VerlTrajectoryConverter（PackedSubTrajectory -> tq_schema 变长 TensorDict）
        ├── rollout_config.py # 全局和分域参数合并、训练与验证配置校验
        └── factory.py    # 默认 Hydra Worker 装配器（Ray / Local CPU 双模式）
```

### 依赖隔离铁律（Dependency Rules，权威定义见 [`AGENTS.md`](../../AGENTS.md)）
1. `lego_rl.env` **禁止** import `verl`、`torch`、`ray`、`vllm`、`sglang`、`numpy`、`lego_rl.sandbox`、`lego_rl.provenance`、`lego_rl.bridge` 或 `lego_rl.adapters`。
2. `lego_rl.sandbox` **禁止** import `verl`、`torch`、`ray`、`vllm`、`sglang`、`lego_rl.provenance`、`lego_rl.bridge` 或 `lego_rl.adapters`。
3. `lego_rl.provenance` **禁止** import `verl`、`torch`、`ray`、`vllm`、`sglang`、`lego_rl.bridge` 或 `lego_rl.adapters`。
4. `lego_rl.bridge` **禁止** import `verl`、`torch`、`ray`、`vllm`、`sglang` 或 `lego_rl.adapters`，仅通过抽象协议交互。
5. 通过 `pyproject.toml` 的 optional dependencies 配合原生 `uv` 命令分离安装形态：
   - 环境开发者 / 独立 Eval：`uv sync`（极轻，秒级安装）
   - 接入 Harbor：`uv sync --extra harbor`（或作为下游依赖 `uv add "lego-rl[harbor]"`）
   - 接入 Kubernetes 加固沙箱：`uv sync --extra k8s`（或 `uv add "lego-rl[k8s]"`）
   - Python 3.12 的可选训练适配器使用 `uv sync --locked --extra verl`
   - 统一使用原生 `uv` 工作流管理依赖与运行：`uv add <pkg>`、`uv sync`、`uv run -m <module>`、`uv run pytest`。

---

## 5. 大规模运行时关键治理机制

直接借鉴 Microsoft MAI-2 (`Rocket`)、Thinking Machines (`Tinker`) 与生产级 Agentic RL 实战经验，`bridge/episode.py` 与 `bridge/coordinator.py` 内置三项轻量但至关重要的治理机制：

### 5.1 故障分级隔离（`infra_error` 严禁等于 `reward = 0`）

在大规模沙箱 rollout 中，容器拉取超时、宿主机 OOM、网络抖动、沙箱进程被抢占是常态。如果将其静默标为 `reward = 0.0`：
- 在 GRPO 组内相对优势中，该轨迹会获得强负优势，模型会受到错误的惩罚梯度（甚至学会逃避调用工具）。

因此每条轨迹必须携带明确的终止状态枚举 `TrajectoryStatus`：

| 状态枚举 | 含义 | 处理策略 |
| :--- | :--- | :--- |
| `COMPLETED` | 正常完成（模型主动结束或达成目标） | 正常参与训练 |
| `TRUNCATED_LENGTH` | 超过 `max_response_tokens` | 按算法配置决定：参与训练（带截断惩罚）或 `loss_mask=0` |
| `TRUNCATED_TURNS` | 超过 `max_turns` | 正常打分并参与训练 |
| `TRUNCATED_TIMEOUT` | 达到 `episode_timeout_s` 软截止时间或沙箱内命令执行超时（`StepStatus.TIMEOUT`） | **属于模型/任务耗时问题（非基础设施故障）**：正常执行 `verify()` 打分（注：Coding 环境下隐藏测试因模型死循环超时也直接记 `reward=0.0, VerifyStatus.OK`，防止丢弃差轨迹导致幸存者偏差），**严禁当作 `INFRA_ERROR` 重试丢弃** |
| `ENV_TASK_ERROR` | 模型发出非法命令/语法错误导致环境报错 | **属于模型能力问题**，正常返回观察或低分参与训练 |
| `INFRA_ERROR` | 沙箱创建失败、网络断连、控制面 RPC 挂死、Verifier 服务 5xx、宿主机 OOM | **严禁当作 0 分训练！** 先按策略自动重试（如最多 2 次；有状态容器任务可设 `retry_after_first_turn=False`，仅重试首轮前启动故障而对行动后崩溃直接剔除，消除 GRPO Selection Bias）；若仍失败则从组内剔除（`RolloutJsonlLogger` 在 `always_log_errors=True` 下仍会落盘完整诊断轨迹） |

### 5.2 组级拖尾治理（Group Straggler Control）

GRPO 类算法要求同一题目采样 $G$ 条轨迹（如 $G=8$ 或 $16$）。在长尾环境下（例如 7 条轨迹 30 秒完成，第 8 条在沙箱里编译 C++ 卡了 10 分钟），整组都会被拖死。协调器提供三种可配置策略：
1. **单步超时 + 单轨迹软截止时间 + 兜底看门狗**（`step_timeout_s`、`episode_timeout_s`）：区分“模型命令执行超时（`StepStatus.TIMEOUT` -> `TRUNCATED_TIMEOUT`，仍执行 `verify()`）”与“控制面挂死（`INFRA_ERROR`）”。
2. **Partial-Group Fallback（推荐默认）**：当某组因 `INFRA_ERROR` 损失少量轨迹但仍满足 `valid_count >= min_group_size`（如 $G=8$ 至少成活 6 条）时，允许以有效子集计算组内 baseline，避免浪费其余 6 条已完成轨迹的昂贵 GPU 算力，且不引入完成速度偏差。
3. **Oversampling + Early Group Cutoff（可选，默认关闭）**：例如目标组大小 $G=8$，可发起 $G_{\text{launch}}=10$ 个并发轨迹，最先合法完成的 8 条立即成组提交，其余 2 条立即 cancel 并释放沙箱。**注意**：在长短推理耗时差异大的任务中，按完成速度早停会系统性淘汰认真多步思考的慢轨迹（Length/Selection Bias），因此仅建议在耗时同质场景谨慎开启并持续监控 `straggler_cancelled_count`。

### 5.3 同步与半异步（Staleness-Bounded Async）双模式支持

- **同步 / 混合模式（`trainer_mode=sync`）**：接入 `verl` V1 `TransferQueue` 管线，每步等当前 batch 完成 rollout 后立即更新权重，调试直观、零 staleness。
- **异步拆分模式（`trainer_mode=separate_async`）**：原生兼容 `verl` V1 物理拆分的异步 Actor / Rollout 管线。每条轨迹在每个采样 turn 都从推理引擎精确记录 `policy_version`（及 `min_policy_version` / `max_policy_version`）。当设置了 `max_staleness` 时，协调器检查 `(current_step - min_policy_version) <= max_staleness`：
  - 超龄轨迹自动丢弃（Drop）；
  - 合法的轻微 off-policy 轨迹带着精确的 `rollout_log_probs` 与 `min_global_steps` / `max_global_steps` 标签写入 `TransferQueue`，交由上游 `verl` 的 Rollout IS/RS 进行无偏重要性修正。

### 5.4 调度层语言栈决策（Python vs. Rust/Go）

- **`lego-rl` 调度与编排层（`env` / `provenance` / `bridge` / `adapters.verl`）坚持纯 Python（`asyncio` + Ray 多 Worker 水平扩展）**：
  - 在多轮 Agent RL 中，99%+ 的耗时在 LLM 推理（`0.5s~30s`）与沙箱执行（`50ms~60s`），单 Worker 调度吞吐远低于 `asyncio` 上限，且核心热点（`tokenizers`、`pydantic-core`、`NumPy`/`PyTorch`、`Ray`）底层已是 Rust/C++（宿主环境亦可按需搭配 `uvloop` 或 `orjson`/`msgspec`）。
  - 严禁在 `lego-rl` 调度层引入自定义 Rust/PyO3 跨语言绑定，避免牺牲算法与环境迭代速度及增加跨边界序列化复杂度。
  - **Python 调度性能守则**：绝不阻塞 `asyncio` 事件循环（SymPy/大正则等 CPU 密集型校验丢进进程外 `RemoteEnvServer` 或独立沙箱）；复用 `httpx.AsyncClient` 连接池；重张量直接走 `TransferQueue` 零拷贝通道（或按需 `ProvenanceStore` 引用）。
- **唯一考虑 Go / Rust 的边界**：Phase 3 独立部署的超大规模 **Sandbox WarmPool Broker / K8s Controller**（管理 5,000~20,000+ 容器与高频 gRPC 隧道），因其位于 `SandboxProvider` SPI 网络边界之外，未来可无缝替换为 Go/Rust 微服务而不改动 `lego-rl` 一行代码。
