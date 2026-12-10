# lego-rl

[English](README.md) | 简体中文

> **面向新版 `verl` 的可组合、完全解耦 RL 环境、Verifier 与大规模沙箱融合层。**

`lego-rl` 旨在以**零魔改、薄适配、职责纯净**的方式，将**完全解耦的 RL 环境、多维打分器（Verifier）与大规模沙箱集群**优雅地融合进新版 **`verl`** 训练框架，原生保障 Token-In-Token-Out (TITO) 一致性与采样元数据无损透传，同时把所有 RL 算法（PPO / GRPO / Rollout IS / Score Centering 等）100% 留给上游 `verl`。

> **当前阶段**：Phase 0–3 核心架构已全部落地，通过 **107 项纯 CPU 契约/单测**与 **11 项真实 GPU `verl` V1 端到端测试**（覆盖 FSDP2 & Megatron-Core、SGLang、`sync` & `separate_async`、外部 CLI SSE Harness、故障重试/慢节点取消及 `EvalRunner` + `LLMJudgeVerifier`）。首次使用请先读 [**快速上手指南**](docs/guides/quickstart-and-env-guide.md)，适配个人环境与外部服务请看 [**自定义适配实战**](docs/guides/custom-integration-guide.md)。

---

## 快速开始

```bash
git clone https://github.com/sherlockdace/lego_rl.git
cd lego_rl

uv sync                # 轻量安装核心依赖（无需 torch / verl / ray）
uv run pytest          # 运行全量纯 CPU 单元与契约测试
```

按需安装可选扩展：`uv sync --extra harbor` | `uv sync --extra verl` | `uv sync --extra k8s`。

**推荐阅读路线**：
1. **5 分钟跑通本地验证**：[`docs/guides/quickstart-and-env-guide.md`](docs/guides/quickstart-and-env-guide.md)
2. **适配自己的环境 / 外部 CLI Harness / 远程微服务 / 私有沙箱 / Judge**：[`docs/guides/custom-integration-guide.md`](docs/guides/custom-integration-guide.md)
3. **查全部 `lego_rl.*` 与 `verl` V1 配置参数与 Parquet 契约**：[`docs/guides/configuration-reference.md`](docs/guides/configuration-reference.md)
4. **开箱即用示例环境与配方**：[`examples/README.md`](examples/README.md)（[`deepcoder`](examples/environments/deepcoder/)、[`harness_coding`](examples/environments/harness_coding/)、[`python_bugfix`](examples/environments/python_bugfix/)）

---

## 为什么做 `lego-rl`？

在 `verl` 底座上规模化训练 Agentic RL（代码、终端操作、多轮工具调用）时，存在四个核心工程矛盾：

1. **环境解耦 vs. 采样保真**：若照搬纯 HTTP 代理模式（把推理 Model Server 放在环境框架侧），虽然解耦了环境，但会绕过新版 `verl` 的原生 TITO 推理、引入高昂序列化开销，且容易因重分词（retokenization）破坏 off-policy 重要性采样。
2. **无损采样元数据透传（绝不越界写算法）**：现代 `verl` 训练算法（Rollout IS/RS、Score Centering、MoE Router Replay、异步陈旧度过滤）依赖精确的 `rollout_log_probs`、`routed_experts`、top-k 采样分布与逐轮 `global_steps`。`lego-rl` 不写任何 Loss/Advantage 公式，只负责在多轮 rollout 中严格对齐并无损写入 `TransferQueue`，且不污染环境层。
3. **沙箱弹性演进而不被供应商锁死**：**Harbor** 非常适合快速启动和接入 Terminal-Bench 生态，但当训练扩展到数千至上万并发自建集群时，需要按任务分级执行（轻量无状态代码池 + 物理隔离的 K8s WarmPool / gVisor / Lease 回收）。
4. **保持克制的工程边界**：无需重造微软 MAI-2 (`Rocket`) 级别的万卡自研全栈框架，也无需搭建 Thinking Machines (`Tinker`) 级别的多租户托管平台；`lego-rl` 吸收其最核心的架构精华，**只聚焦于把 Environment / Sandbox 与 `verl` 合理融合**。

---

## 核心架构：三权分立（Three-Plane Separation）

```mermaid
flowchart TB
    subgraph VERL["verl V1 训练与推理底座（上游原版，零 Fork）"]
        Trainer["RL Trainer V1（全部 RL 算法：PPO / GRPO / IS / Score Centering）"]
        TQ["TransferQueue (tq_schema)"]
        LLM["LLMServerClient (vLLM / SGLang)"]
        Loader["StreamingDataLoader"]
    end

    subgraph BRIDGE["lego-rl 融合桥接与数据对齐层"]
        Adapter["LegoAgentLoopManager\n(verl agent_loop_manager_class)"]
        Coord["GroupRolloutCoordinator (EnvGroupBuilder + 拖尾治理)"]
        Policy["PolicySamplingClient (TITO + 元数据无损采集)"]
        Packer["TrajectoryPacker (Mask 严格对齐 + 子轨迹切分)"]
    end

    subgraph ENV["lego-rl 环境与验证层（零 verl / torch 依赖）"]
        EnvLocal["进程内异步环境\n(Math / Logic / Mock)"]
        EnvSrv["Remote Env Server\n(Session 隔离 + Tools + Verifier)"]
    end

    subgraph SANDBOX["沙箱执行层（SandboxProvider SPI）"]
        Harbor["Harbor Provider\n(Docker / Modal / Daytona)"]
        CodePool["Tier-1 轻量代码池\n(SandboxFusion)"]
        K8sPool["Tier-2 K8s WarmPool\n(Broker + gVisor/Kata)"]
    end

    Loader --> Adapter --> Coord
    Coord --> Policy <-->|"TITO generate()"| LLM
    Coord --> EnvLocal
    Coord --> EnvSrv
    EnvSrv --> Harbor & CodePool & K8sPool
    Coord --> Packer --> TQ --> Trainer
```

### 核心设计亮点

- **完全解耦的环境与 Verifier 层（`lego_rl.env`）**：融合 **NeMo-Gym**（`ResourcesServer` + 独立 `/verify`）与 **Tinker Cookbook**（`Env` / `EnvGroupBuilder`）。**零 `verl` / `torch` 依赖**，同一套协议同时支持进程内异步执行与远程 HTTP/gRPC 服务；一次编写即可无缝用于本地单测、离线 Eval 与大规模 RL 训练。
- **无损采样元数据透传管道（`lego_rl.provenance`）**：采样控制权留在训练侧，所有 RL Loss 与 Advantage 计算完全交由上游 `verl`。`lego-rl` 仅负责逐轮精确采集、按 `response_mask` 对齐并直通写入 `TransferQueue`，环境层对概率和算法 100% 无感知。
- **多轮安全打包与故障隔离（`lego_rl.bridge`）**：强制校验 TITO 前缀连续性（发生 Context Compaction 自动切分 `SubTrajectory`），在 `TrajectoryGroup` 层原生支持额外采样/基线探测，内置组级拖尾超时与 **`INFRA_ERROR` 强隔离**（沙箱故障绝不标为 `reward = 0.0` 污染梯度）。
- **可插拔沙箱治理与 Harbor 决策（`lego_rl.sandbox`）**：通过 5 原语 `SandboxProvider` SPI 解耦底层运行时——**阶段一默认用 Harbor** 快速跑通 Docker/Modal/Daytona 与 Terminal-Bench；**大规模平滑切换**至 Tier-1 无状态代码池与物理隔离的 **K8s WarmPool Broker**（gVisor/Kata + 默认断网 + Lease 自动回收），环境业务代码一行不改。
- **零侵入新版 `verl` V1 统一适配（`lego_rl.adapters.verl`）**：将所有 `verl` 依赖隔离在单一薄适配目录，统一通过 `agent_loop_manager_class` 接入 `LegoAgentLoopManager` 并按 `TransferQueue` `tq_schema` 直写——一条统一路径同时覆盖简单任务、组级调度、外部黑盒 Harness、Partial-Group Fallback 与额外采样，轻松跟随上游升级。

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [`docs/guides/quickstart-and-env-guide.md`](docs/guides/quickstart-and-env-guide.md) | **1. 新手必读**：5 分钟快速上手、4 种常见环境集成概览与接入 `verl` V1 基本步骤 |
| [`docs/guides/custom-integration-guide.md`](docs/guides/custom-integration-guide.md) | **2. 自定义适配实战**：适配自定义 `Environment`/`EnvGroupBuilder`（`custom_group`）、非 Python 远程服务 5 端点 REST 协议、外部 CLI/SDK Harness（`LocalHarnessProxy` & `SubprocessAgentHarness`）、私有沙箱 `SandboxProvider` SPI + `WarmPoolBroker` 与自定义 Judge |
| [`docs/guides/configuration-reference.md`](docs/guides/configuration-reference.md) | **3. 配置参数完整手册**：逐项详解 `lego_rl.*` 与 `verl` V1（GRPO+TIS / Megatron / Score Centering）全部配置、远程环境/沙箱并发模型与 Parquet 契约 |
| [`docs/architecture/01-research-and-landscape.md`](docs/architecture/01-research-and-landscape.md) | 业界方案深度调研（`verl` / `uni-agent` / `NeMo-Gym` / `Tinker` / `MAI-2 Rocket` / `Harbor`）、原始想法逐条验证与 Borrow-vs-Skip 边界 |
| [`docs/architecture/02-system-architecture.md`](docs/architecture/02-system-architecture.md) | 三层解耦总体架构、多轮 Rollout 时序图、包依赖红线、组级拖尾治理与 `infra_error` 隔离 |
| [`docs/architecture/03-environment-and-reward-protocol.md`](docs/architecture/03-environment-and-reward-protocol.md) | 完全解耦的 `Environment`、`EnvGroupBuilder`、`Remote Env Server` 协议与可组合 `Verifier` 设计 |
| [`docs/architecture/04-sampling-provenance-and-algorithms.md`](docs/architecture/04-sampling-provenance-and-algorithms.md) | 采样元数据无损透传边界、`TransferQueue` 原生张量对齐、TITO 连续性与 Context Compaction 切分 |
| [`docs/architecture/05-sandbox-management.md`](docs/architecture/05-sandbox-management.md) | Tier 0/1/2 分级执行模型、Harbor 深度评估与适配方案、`SandboxProvider` SPI 与万级并发 K8s WarmPool 治理 |
| [`docs/architecture/06-verl-integration-and-roadmap.md`](docs/architecture/06-verl-integration-and-roadmap.md) | 新版 `verl` 精确挂载点、可选外部黑盒 Agent 代理方案、组合式配置与 Phase 0–3 演进路线 |
| [`AGENTS.md`](AGENTS.md) | 面向 AI Coding Agent 与贡献者的架构红线、依赖约束与工程规范 |

---

## 演进路线图

- **Phase 0（已完成）— 纯 CPU 契约与核心桥接层**：落地 `lego_rl.env`、`lego_rl.provenance`、`lego_rl.bridge`，通过纯 CPU 单测与包依赖边界校验。
- **Phase 1（已完成）— 新版 `verl` V1 适配、Harbor 与离线评测**：落地 `LegoAgentLoopManager`（`TransferQueue`/`tq_schema`）、`VerlPolicyClient` (TITO)、`VerlContinuousTokenBuilder`、`HarborSandboxProvider`、`LocalHarnessProxy`、`EvalRunner` 与 `OpenAIPolicyClient`。
- **Phase 2（已完成）— 原生多轮张量直通与生产级 Verifier**：补齐 `routed_experts` 与多轮 `rollout_topk_*` 对齐直通 `TransferQueue`（零算法代码）、`CleanRoomCodingEnvironment` 洁净室产物验证与异步 `LLMJudgeVerifier`。
- **Phase 3（已完成）— 生产级大规模沙箱集群**：落地 `StatelessCodePoolProvider`（Tier-1 SandboxFusion 适配）、`WarmPoolBroker` / `WarmPoolSandboxProvider`（预热温池、批量预取、背压限流、Lease Reaper 与 Prometheus `/metrics`）及加固型 `K8sSandboxProvider`（gVisor/Kata + 默认断网）。
