# 05. 大规模沙箱管理架构与 Harbor 选型决策

本文档直接回答项目中最棘手的工程选型问题：

> **大规模 RL 训练下的 Sandbox 应该如何管理？到底用不用 Harbor？随着并发从 10 涨到 10,000，沙箱架构应该如何平滑演进？**

---

## 1. 明确决策结论（Architecture Decision Record）

我们做出清晰、可落地的架构决策，不模棱两可：

1. **核心抽象：绝不把 `lego-rl` 锁死在任何单一沙箱工具（包括 Harbor）上。**
   - 在 `lego_rl.sandbox` 定义极简的 5 原语异步接口 **`SandboxProvider` SPI**，所有环境只依赖该 SPI。
2. **阶段一（0 ~ 200 并发，研发启动 & Benchmark 接入）：默认采用 `Harbor`！**
   - 通过核心 `HarborSandboxProvider` 搭配示例侧 [`examples/environments/terminal_bench/env.py`](../../examples/environments/terminal_bench/env.py)（`HarborTaskAdapter` + `SandboxEnvironment`）直接承接 Terminal-Bench 2.0/3.0 等现成任务生态与 Docker / Modal / Daytona 后端，**1 天内跑通端到端多轮 Agent RL**。
3. **阶段二（200 ~ 2,000 并发，持续训练）：按工作负载分层 + 引入独立 Sandbox WarmPool Broker。**
   - 无状态代码单测不再起完整 OS 容器，改走轻量代码执行池（如 SandboxFusion / 微容器池）；
   - 有状态 OS/Repo 沙箱通过独立 **Sandbox Broker（预热温池 + 限流 + Lease 回收）** 统一调度云沙箱或自建集群。
4. **阶段三（2,000 ~ 20,000+ 并发，超大规模自建 GPU 集群）：物理隔离 CPU 沙箱集群 + `WarmPoolBroker` + `K8sSandboxProvider`（Kubernetes Pod + gVisor / Kata / Firecracker）。**
   - 彻底消除第三方云沙箱的跨网延迟、数据合规隐患与按秒计费成本爆炸；
   - GPU 训练集群与 CPU 沙箱集群物理隔离，业务环境代码**一行不改**。

---

## 2. 按工作负载分级执行（Tiered Execution Model）

大规模 RL 训练往往是**混合多任务（Multi-Task Mixture）**，绝不能“拿大炮打蚊子”——用重型 OS 容器去跑数学公式校验或简单 Python 函数单测会浪费 95% 的算力与 I/O。`lego-rl` 将执行环境划分为三级：

| 层级 | 典型任务 | 推荐运行方式 | 延迟量级 | 隔离强度 | 是否需要 Harbor / K8s 沙箱 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 0：无沙箱纯函数** | 数学验证（SymPy）、格式/JSON 约束、逻辑推理、Mock API | `In-Process Async Env`（进程池/协程） | `< 5 ms` | 进程/线程 | **不需要** |
| **Tier 1：轻量无状态代码池** | 算法竞赛（LiveCodeBench）、单文件 Python/C++ 单元测试 | 常驻轻量执行池（如 **SandboxFusion** / 预热容器池 + seccomp） | `20 ~ 200 ms` | 容器 / Namespace | **不建议用重型 OS 容器** |
| **Tier 2：有状态重型 OS/Repo 沙箱** | SWE-bench、Terminal-Bench、OS/Shell 操作、数据库、浏览器 Agent | **`SandboxProvider`（Harbor / WarmPool Broker / K8s + gVisor/Kata）** | 启动 `0.5 ~ 5s`（温池 `< 200ms`），单步 `50 ~ 500ms` | gVisor / Kata / MicroVM | **核心主战场** |

---

## 3. 对 `Harbor` 的深度评估与接入策略

### 3.1 为什么阶段一必须用 Harbor？
- **任务标准事实化**：Terminal-Bench（2.0 / 2.1 / 3.0+）及越来越多开源 CLI/SWE 任务直接采用 Harbor Task 格式（`instruction` + `Dockerfile` + `tests/verifier`）。
- **多后端开箱即用**：一套配置即可在本地 Docker 调试，无缝切到 Modal / Daytona / E2B 跑几百并发验证算法收益，省去前期数周基础设施搭建时间。
- **已被社区 RL 验证**：SkyRL 等框架已验证过 Harbor + RL 训练链路的可行性。

### 3.2 为什么不能把核心架构直接绑死在 Harbor 上？
当进入自建多机多卡长期训练时，直接使用 Harbor CLI/Trial 循环会撞上四堵墙：
1. **粒度冲突（Trial-Centric vs. Step-Centric）**：Harbor 原生偏向“拉起 Trial -> 运行黑盒 Agent -> 跑 Verifier -> 退出”，而我们在 `lego-rl` 中需要细粒度掌控每一步的 `PolicySamplingClient`（以支持 TITO、`StableReinforce` provenance、组超时早停与步骤级监控）。
2. **温池与镜像预热不足**：千并发同时冷启动多 GB 的 SWE 镜像会把镜像仓库和节点磁盘 IO 打爆，必须有**预热池（Warm Pool）与镜像预分发**。
3. **同题多 Rollout 复用受限**：GRPO 一道题并发 8~16 个相同基础环境的沙箱，大规模集群需要支持 OverlayFS / Copy-on-Write / Snapshot 复用，而不是重复解压全量文件系统。
4. **自建集群成本与内网安全**：在自有 GPU 集群上跑几周 RL，若全部调用外部 Modal/Daytona，不仅网络跨公网带来高延迟抖动和代码合规风险，按秒计费的沙箱账单很快会超过预期。

### 3.3 `lego-rl` 接入 Harbor 的正确姿势（薄适配）
我们把 Harbor 拆为两个独立适配器，**不让任何 Harbor 类泄漏到 `lego_rl.bridge` 或 `lego_rl.adapters.verl`**：
1. **核心机制积木 `HarborSandboxProvider(SandboxProvider)`（`lego_rl.sandbox.harbor`）**：对接 `harbor>=0.26` `EnvironmentFactory.create_environment` 与 `TrialPaths` 生命周期回收，支持 `SandboxSpec.environment_dir`（`environment/Dockerfile` 构建上下文）与 `workdir`、`max_concurrent_acquires` 冷启动并发信号量限流及 `backend_kwargs` 透传，实现纯粹的 5 原语 `acquire / exec / upload_bytes / download_bytes / release` SPI，不包含任何特定数据集目录约定或打分规则。
2. **任务侧领域适配 `HarborTaskAdapter` + `HarborTaskEnvironment`（[`examples/environments/terminal_bench/env.py`](../../examples/environments/terminal_bench/env.py)）**：在 `examples/` 中组合 `SandboxEnvironment` 实现，将 Harbor 格式任务目录与 `~/.cache/harbor/tasks/` 缓存（`task.toml` / `instruction.md` / `environment/` / `tests/`，含 >256 KiB 大夹具 `tests_dir` 懒加载）转换为标准 `TaskSpec`，并在 `verify()` 阶段先强清预置刷分文件、再注入隐藏测试读取 `/logs/verifier/reward.{txt,json}` 判分。

---

## 4. `SandboxProvider` SPI 设计

无论底层是 Harbor、SandboxFusion 还是自建 K8s WarmPool，都实现以下极简异步契约（对应 [`src/lego_rl/sandbox/spi.py`](../../src/lego_rl/sandbox/spi.py)，零 `verl` / `torch` 依赖）：

```python
class SandboxSpec(BaseModel):
    image: str = "local"                # 预构建镜像名或环境模板 ID
    environment_dir: str | None = None  # 可选构建上下文目录（如 Harbor 任务的 environment/Dockerfile）
    workdir: str | None = None          # 可选容器默认工作目录
    cpu_cores: float = 1.0
    memory_mb: int = 2048
    disk_mb: int = 4096
    network_mode: Literal["none", "egress_proxy"] = "none"  # 默认断网！
    lease_ttl_s: float = 600.0          # 强制租约时长（秒），到期自动回收
    max_output_bytes: int = 65536       # 单次 exec stdout/stderr 字节截断上限（防刷屏 OOM）
    env_vars: dict[str, str] = {}
    labels: dict[str, str] = {}         # task_id, run_id, group_id（用于审计与排障）

class SandboxHandle(BaseModel):
    sandbox_id: str
    provider: str
    endpoint: str | None = None
    lease_expires_at: float
    workdir: str | None = None

class SandboxProvider(ABC):
    @abstractmethod
    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        """从温池租借或按需创建沙箱（调用方无需关心是复用还是冷启动）。"""

    @abstractmethod
    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """在沙箱内执行命令（注意 timeout_s/cwd/env 为 keyword-only 参数），返回有界 ExecResult。"""

    @abstractmethod
    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None: ...

    @abstractmethod
    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes: ...

    @abstractmethod
    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        """幂等释放沙箱（dirty 为 keyword-only 参数）。若 dirty=False 且底层支持重置，可归还温池；否则销毁。"""

    async def snapshot(self, handle: SandboxHandle) -> str:
        """可选能力：保存当前沙箱文件系统状态，返回 snapshot_id（供树搜索/分支采样使用）。"""
        raise NotImplementedError
```

---

## 5. 大规模（千级~万级并发）沙箱治理架构

当并发突破数百进入千级/万级自建集群时，单纯把容器创建调用放在 Python Worker 里会迅速压垮容器守护进程和 Kubernetes API Server。标准生产架构是引入一层无状态/轻状态的 **Sandbox WarmPool Broker**（前期可用 Python 快速实现，进入 5,000+ 并发后可无缝替换为 **Go** 或 **Rust** 独立微服务以获得原生 K8s `client-go` 生态、低常驻内存与无 GC 抖动，且对 `lego-rl` 上层代码完全透明）：

```mermaid
flowchart TB
    subgraph GPU["GPU Training Cluster (verl + lego-rl)"]
        W1["LegoRolloutWorker 1..N"]
    end

    subgraph BROKER["Sandbox Control Plane (Dedicated Broker Service)"]
        API["Broker API Gateway\n(Acquire / Exec Proxy / Release)"]
        PoolMgr["WarmPool Manager\n(按高频 Image 预维护热容器池)"]
        Limiter["Concurrency & Backpressure\n(令牌桶限流 + 排队超时)"]
        Reaper["Lease Reaper\n(定时强制清理过期/孤儿容器)"]
    end

    subgraph CPU["Dedicated CPU Sandbox Cluster (Physically Isolated)"]
        K1["K8s Node 1..M\n(Image Pre-cached + NVMe Scratch)"]
        RT["Hardened Runtime\n(gVisor / Kata / Firecracker)"]
        NP["Default-Deny Egress Policy\n(仅允许受控白名单代理)"]
    end

    W1 <-->|"HTTP REST (or future gRPC)"| API
    API --> Limiter
    Limiter --> PoolMgr
    PoolMgr --> K1
    Reaper -.->|"TTL 到期强杀"| K1
    K1 --- RT --- NP
```

### 生产级沙箱必须遵守的 6 条安全与稳定性红线

1. **CPU 沙箱集群与 GPU 训练集群物理隔离**：
   - 绝对不要把不受信任的 agent 代码容器直接跑在 H100/B200 训练宿主机上！失控的编译任务、fork bomb 或磁盘写满会直接导致 NCCL 超时、整场千卡训练崩溃。
2. **强制 Lease TTL + 孤儿回收器（Lease Reaper）**：
   - 训练任务被 `Ctrl+C`、抢占或 OOM Kill 是常态。每个沙箱创建时必须携带 `lease_ttl_s`，`WarmPoolBroker` 后台周期性（默认 `reaper_interval_s=5.0`s）扫描过期租约与过期热备容器并回收（K8s Pod 同时带有 `activeDeadlineSeconds` 集群级兜底），绝不积累僵尸容器。
3. **镜像预热与按镜像分池（Warm Pool + Image Caching）**：
   - 对高频镜像（如基础 Python / 常用 Linux / 热点 SWE 镜像）在 CPU 节点提前缓存层并维持热 Pod 池，把冷启动从 15~60 秒压低到 `< 300ms`。
   - 对长尾低频镜像（如 SWE-bench 几百个不同 repo 镜像），采用按 Batch 预取提示（`prefetch_images(next_batch_images)`）提前在后台拉取镜像，隐藏拉取延迟。
4. **严格安全加固（Untrusted Code Defense）**：
   - 运行时必须使用 **gVisor (`runsc`) / Kata Containers / Firecracker MicroVM**，而非裸 runc Docker；
   - 默认 `network_mode="none"`（彻底阻断模型在 RL 中作弊搜答案、攻击内网元数据服务 `169.254.169.254` 或挖矿；K8s 集群配套部署清单见 [`examples/recipes/k8s_sandbox_network_policy.yaml`](../../examples/recipes/k8s_sandbox_network_policy.yaml)）；
   - **沙盒零凭证（Zero-Credential Sandbox）**：绝不将宿主 API Key / K8s ServiceAccount Token / SSH Agent 放入沙盒（`K8sSandboxProvider` 默认 `automountServiceAccountToken=False`，`LocalSubprocessSandboxProvider` 默认 `scrub_host_env=True` 自动剔除宿主机 `*_API_KEY` / `*_TOKEN` / `*_SECRET` / `KUBECONFIG` / `SSH_AUTH_SOCK`）；若任务需访问受控外部服务，统一经由外部 Egress Proxy 代填凭证；
   - cgroup 硬限制 CPU、内存、PID 数（防 fork bomb）与磁盘写入配额，且 `exec()` 输出必须强制有界流式截断（默认 stdout/stderr 上限 64KB），防输出炸弹打爆通信链路或宿主机内存。
5. **背压控制（Backpressure）与快速失败**：
   - 当活跃 + 创建中沙箱数达到 `max_active_sandboxes` 上限时，`WarmPoolBroker` 立即返回 `HTTP 503` 背压信号（供上层 `EpisodeRunner` 映射为 `INFRA_ERROR` 指数退避重试，绝不无限堆积协程导致 OOM；超大规模 Go/Rust Broker 可进一步扩展 90% 水位排队）。
6. **核心可观测性指标（Prometheus `/metrics`）**：
   - 内置 `WarmPoolBroker` 原生暴露：`lego_sandbox_active`、`lego_sandbox_warm_standby`、`lego_sandbox_acquire_total`、`lego_sandbox_warm_pool_hit_rate`、`lego_sandbox_acquire_latency_avg_ms`、`lego_sandbox_infra_errors_total`、`lego_sandbox_reaper_killed_orphans_total`、`lego_sandbox_exec_total`、`lego_sandbox_exec_timeouts_total`（生产环境接 OpenTelemetry / Prometheus 时可进一步叠加延迟分位数直方图 p50/p95/p99）。

---

## 6. 各沙箱后端实操部署速查

自定义后端可通过 `provider: custom` 和同步 `factory` 注入，无需在框架中登记平台名。配置工厂按 Worker、按域构造 Provider，环境负责逐条释放租约。注册表关闭时依次调用所持有的组级构建器和 Provider 的可选异步 `aclose()`。调用方显式传入的实例仍由调用方管理。

> 完整 Hydra 参数表见 [`docs/guides/configuration-reference.md`](../guides/configuration-reference.md#23-沙箱配置lego_rlsandbox)。

### 6.1 Tier-1 无状态代码池（SandboxFusion）

适合算法刷题 / 单文件单测（如 [`examples/environments/deepcoder/`](../../examples/environments/deepcoder/)）：

```bash
# 1. 启动 SandboxFusion 服务（以官方镜像为例）
docker run -d --name sandboxfusion -p 8080:8080 volcengine/sandbox-fusion:server-20250609

# 2. 训练侧一行切换（环境代码零修改）
SANDBOX_PROVIDER=code_pool SANDBOX_ENDPOINT=http://127.0.0.1:8080 \
  bash examples/environments/deepcoder/train.sh
```

### 6.2 Tier-2 独立 `WarmPoolBroker` + 加固 K8s Pod

将 `WarmPoolBroker` 部署在独立 CPU 管理节点，后端接 `K8sSandboxProvider(runtime_class_name="gvisor")`：

```python
# run_warm_pool_broker.py
import uvicorn
from lego_rl.sandbox import K8sSandboxProvider, WarmPoolBroker

backend = K8sSandboxProvider(
    namespace="lego-rl-sandboxes",
    runtime_class_name="gvisor",  # 或 "kata"
    in_cluster=True,              # 集群外本地 kubeconfig 改为 False
)
broker = WarmPoolBroker(
    backend,
    max_active_sandboxes=512,
    warm_pool_targets={"python:3.12-slim": 32},
    prewarm_concurrency=8,
    reaper_interval_s=5.0,
)

if __name__ == "__main__":
    # 暴露 REST API + Prometheus /metrics 指标
    uvicorn.run(broker.app, host="0.0.0.0", port=8090)
```

训练侧只需配置 `lego_rl.sandbox.provider=warm_pool` + `lego_rl.sandbox.endpoint=http://warm-pool-broker:8090`；`WarmPoolBroker` 内部会自动校验 `image`/`cpu_cores`/`memory_mb`/`disk_mb`/`max_output_bytes`/`network_mode`/`env_vars` 兼容性，不会把不匹配的预热容器误发给请求方。

**K8s 集群前置要求（Node Label 与 Default-Deny `NetworkPolicy`）**：
1. `K8sSandboxProvider` 默认设置 `nodeSelector: {"lego-rl.io/pool": "cpu-sandbox"}` 以强制将沙箱调度到独立 CPU 节点池（请为沙箱节点打标签 `kubectl label nodes <node> lego-rl.io/pool=cpu-sandbox`，或在单池开发集群传 `node_selector={}`）。
2. `build_hardened_pod_manifest()` 会给沙箱 Pod 打上 `app.kubernetes.io/managed-by: lego-rl` 与 `lego-rl.io/network-mode: none | egress_proxy` 标签；在集群启动前请直接应用仓库提供的完整隔离清单 [`examples/recipes/k8s_sandbox_network_policy.yaml`](../../examples/recipes/k8s_sandbox_network_policy.yaml)（同时包含 `Namespace`、`gvisor` `RuntimeClass`、`network-mode: none` 全禁 `Ingress/Egress` 以及 `egress_proxy` 封禁私网与 `169.254.169.254` 的 `NetworkPolicy`）：

```bash
kubectl apply -f examples/recipes/k8s_sandbox_network_policy.yaml
```
