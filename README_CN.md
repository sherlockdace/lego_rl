# lego-rl

[English](README.md) | 简体中文

> **面向新版 `verl` 的可组合、完全解耦 RL 环境、Verifier 与大规模沙箱融合层。**

`lego-rl` 旨在以**零魔改、薄适配**的方式，将**完全解耦的 RL 环境、多维打分器（Verifier）与大规模沙箱集群**优雅地融合进新版 **`verl`** 训练框架，同时原生保障 Token-In-Token-Out (TITO) 一致性与前沿算法所需的额外采样/概率元数据传导（如 `StableReinforce`、Rollout IS/RS、MoE Router Replay 与额外探索/基线采样）。

> **当前阶段**：架构调研与方案设计阶段。完整设计文档已沉淀在 [`docs/`](docs/) 目录中；后续代码实现将严格按 [`docs/06-verl-integration-and-roadmap.md`](docs/06-verl-integration-and-roadmap.md) 的分阶段路线图推进。

---

## 为什么做 `lego-rl`？

在 `verl` 底座上规模化训练 Agentic RL（代码、终端操作、多轮工具调用）时，存在四个核心工程矛盾：

1. **环境解耦 vs. 采样保真**：若照搬纯 HTTP 代理模式（把推理 Model Server 放在环境框架侧），虽然解耦了环境，但会绕过新版 `verl` 的原生 TITO 推理、引入高昂序列化开销，且容易因重分词（retokenization）破坏 off-policy 重要性采样。
2. **算法扩展元数据传导（`StableReinforce` 等）**：现代异步/稳定化算法需要 `rollout_logprobs`、截断后真实采样分布 `sampling_logprobs`、逐轮 `policy_version`、`sequence_id` 关联的 stability tensors、MoE `routed_experts` 或额外基线采样——这些信息既不能污染环境层，也不能塞进单控制器引发 OOM。
3. **沙箱弹性演进而不被供应商锁死**：**Harbor** 非常适合快速启动和接入 Terminal-Bench 生态，但当训练扩展到数千至上万并发自建集群时，需要按任务分级执行（轻量无状态代码池 + 物理隔离的 K8s WarmPool / gVisor / Lease 回收）。
4. **保持克制的工程边界**：无需重造微软 MAI-2 (`Rocket`) 级别的万卡自研全栈框架，也无需搭建 Thinking Machines (`Tinker`) 级别的多租户托管平台；`lego-rl` 吸收其最核心的架构精华，**只聚焦于把 Environment / Sandbox 与 `verl` 合理融合**。

---

## 核心架构：三权分立（Three-Plane Separation）

```mermaid
flowchart TB
    subgraph VERL["verl V1 训练与推理底座（上游原版，零 Fork）"]
        Trainer["RL Trainer V1 (PPO / GRPO / StableReinforce)"]
        TQ["TransferQueue (tq_schema)"]
        LLM["LLMServerClient (vLLM / SGLang)"]
        Loader["StreamingDataLoader"]
    end

    subgraph BRIDGE["lego-rl 融合桥接与 Provenance 层"]
        Adapter["LegoAgentLoopManager\n(verl agent_loop_manager_class)"]
        Coord["GroupRolloutCoordinator (EnvGroupBuilder + 拖尾治理)"]
        Policy["PolicySamplingClient (TITO + 采样元数据捕获)"]
        Packer["TrajectoryPacker (Mask 严格对齐 + 子轨迹切分)"]
        ProvStore[("ProvenanceStore 侧车存储\n(sequence_id + TTL 回收)")]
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
    Policy -->|"重型张量 -> sequence_id"| ProvStore
    Coord --> EnvLocal
    Coord --> EnvSrv
    EnvSrv --> Harbor & CodePool & K8sPool
    Coord --> Packer --> TQ --> Trainer
    Trainer -.->|"按 sequence_id 按需水合"| ProvStore
```

### 核心设计亮点

- **完全解耦的环境与 Verifier 层（`lego_rl.env`）**：融合 **NeMo-Gym**（`ResourcesServer` + 独立 `/verify`）与 **Tinker Cookbook**（`Env` / `EnvGroupBuilder`）。**零 `verl` / `torch` 依赖**，同一套协议同时支持进程内异步执行与远程 HTTP/gRPC 服务；一次编写即可无缝用于本地单测、离线 Eval 与大规模 RL 训练。
- **分级采样 Provenance 管道（`lego_rl.provenance`）**：采样控制权牢牢留在训练侧。轻量逐 token 标量（`rollout_logprobs`、`sampling_logprobs`、`token_policy_versions`）随轨迹 inline 传递；重型多维张量（`StableReinforce` stability info、top-k 分布、MoE 路由缓存）写入带 TTL 的侧车 `ProvenanceStore`，以轻量 `sequence_id` 引用并在 Loss 计算时按需水合，彻底防 OOM 与内存泄漏。
- **多轮安全打包与故障隔离（`lego_rl.bridge`）**：强制校验 TITO 前缀连续性（发生 Context Compaction 自动切分 `SubTrajectory`），在 `TrajectoryGroup` 层原生支持额外采样/基线探测，内置组级拖尾超时与 **`INFRA_ERROR` 强隔离**（沙箱故障绝不标为 `reward = 0.0` 污染梯度）。
- **可插拔沙箱治理与 Harbor 决策（`lego_rl.sandbox`）**：通过 5 原语 `SandboxProvider` SPI 解耦底层运行时——**阶段一默认用 Harbor** 快速跑通 Docker/Modal/Daytona 与 Terminal-Bench；**大规模平滑切换**至 Tier-1 无状态代码池与物理隔离的 **K8s WarmPool Broker**（gVisor/Kata + 默认断网 + Lease 自动回收），环境业务代码一行不改。
- **零侵入新版 `verl` V1 统一适配（`lego_rl.adapters.verl`）**：将所有 `verl` 依赖隔离在单一薄适配目录，统一通过 `agent_loop_manager_class` 接入 `LegoAgentLoopManager` 并按 `TransferQueue` `tq_schema` 直写——一条统一路径同时覆盖简单任务、组级调度、外部黑盒 Harness、Partial-Group Fallback 与额外采样，轻松跟随上游升级。

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [`docs/01-research-and-landscape.md`](docs/01-research-and-landscape.md) | 业界方案深度调研（`verl` / `uni-agent` / `NeMo-Gym` / `Tinker` / `MAI-2 Rocket` / `Harbor`）、原始想法逐条验证与 Borrow-vs-Skip 边界 |
| [`docs/02-system-architecture.md`](docs/02-system-architecture.md) | 三层解耦总体架构、多轮 Rollout 时序图、包依赖红线、组级拖尾治理与 `infra_error` 隔离 |
| [`docs/03-environment-and-reward-protocol.md`](docs/03-environment-and-reward-protocol.md) | 完全解耦的 `Environment`、`EnvGroupBuilder`、`Remote Env Server` 协议与可组合 `Verifier` 设计 |
| [`docs/04-sampling-provenance-and-algorithms.md`](docs/04-sampling-provenance-and-algorithms.md) | `StableReinforce`、额外采样、三级 Provenance 存储与传导机制、TITO 对齐与 Context Compaction 切分 |
| [`docs/05-sandbox-management.md`](docs/05-sandbox-management.md) | Tier 0/1/2 分级执行模型、Harbor 深度评估与适配方案、`SandboxProvider` SPI 与万级并发 K8s WarmPool 治理 |
| [`docs/06-verl-integration-and-roadmap.md`](docs/06-verl-integration-and-roadmap.md) | 新版 `verl` 精确挂载点、可选外部黑盒 Agent 代理方案、组合式配置与 Phase 0–3 演进路线 |
| [`AGENTS.md`](AGENTS.md) | 面向 AI Coding Agent 与贡献者的架构红线、依赖约束与工程规范 |

---

## 演进路线图

- **Phase 0 — 纯 CPU 契约与核心桥接层**：落地 `lego_rl.env`、`lego_rl.provenance`、`lego_rl.bridge`，通过纯 CPU 单测与包依赖边界校验。
- **Phase 1 — 新版 `verl` V1 适配 + Harbor 打通**：落地 `LegoAgentLoopManager`（`TransferQueue`/`tq_schema`）、`VerlPolicyClient` (TITO)、`HarborSandboxProvider` 与本地 Harness Proxy，跑通 Terminal-Bench / Docker / Modal 端到端 GRPO 训练。
- **Phase 2 — `StableReinforce`、额外采样与半异步**：集成 `RayObjectStoreProvenanceStore` / `TransferQueue` 侧车与 TTL GC、Loss 水合钩子、基线探测采样与 `max_staleness` 控制。
- **Phase 3 — 生产级大规模沙箱集群**：接入 Tier-1 无状态代码池与独立 K8s WarmPool Broker（gVisor/Kata、默认断网、Lease Reaper、Prometheus 监控）及可选黑盒 Harness Proxy。
