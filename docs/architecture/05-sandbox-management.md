# 05. 沙箱选型与部署

## 1. 哪些选项互相替代

先判断任务是否执行代码，再判断一次命令产生的文件是否必须留给下一次命令。并发量影响容量和预热策略，无法决定任务需要哪种工作区。

| 选择维度 | 可选项 | 组合规则 |
| --- | --- | --- |
| 环境运行位置 | 本地工厂、远程 HTTP 服务 | 谁运行环境，谁负责获取沙箱。远程服务在服务端选后端。 |
| 任务格式 | 原生任务、自定义转换器、Harbor 任务目录 | 统一转成 `TaskSpec`。使用 Harbor 格式不要求用 Harbor 启动容器。 |
| 执行接口 | 无、`local`、`code_pool`、`harbor`、`k8s`、`warm_pool`、`custom` | 每个 `sandbox` 或 `verify_sandbox` 配置段各选一个。无执行需求时直接省略。 |
| 容器创建 | Harbor SDK 的后端、直接调用 Kubernetes API、私有平台 | Harbor 和直接创建 Pod 在这里是替代方案。Harbor 支持的后端由所装 SDK 决定。 |
| 运行时隔离 | gVisor、Kata 等 | 为 Kubernetes 选择集群中已有的 RuntimeClass。Harbor 是否能用某种隔离方案取决于其具体后端。 |
| 池化与限流 | 直接申请、通过 WarmPoolBroker 申请 | Broker 可包装 K8s、Harbor 或其他有状态 Provider。客户端只配服务地址，具体后端在 Broker 端选择。 |
| 判分隔离 | 执行结束后注入测试、提取产物后用新租约验证 | 可复用 Provider，洁净室验证始终使用独立工作区。隐藏测试只在验证阶段可见。 |

## 2. 从任务出发

- 纯问答和安全的 Python 工具可以直接运行。重型判分移到 CPU 服务或沙箱，避免阻塞事件循环。
- 单次提交和单次执行可使用 `code_pool`。每次执行独立，文件修改无法传给下一条命令。参见 [DeepCoder](../../examples/environments/deepcoder/)。
- 需要多轮编辑、构建、测试时，选择有状态 Provider。`local` 适合可信联调，生产环境的不可信代码部署在物理隔离的 CPU 节点。宿主子进程和环境变量过滤无法提供系统级安全隔离。
- 已有 [Harbor 任务目录](https://github.com/harbor-framework/harbor/blob/main/docs-mintlify/tasks/configuration.mdx)时，[HarborTaskAdapter](../../examples/environments/terminal_bench/env.py) 负责读取目录。需要从 `environment/Dockerfile` 构建时选 Harbor 的合适后端。直接 K8s 路径只使用预构建的 `image`，需要先构建并推送镜像，还要确认工作目录和测试依赖。
- 当实测发现冷启动或并发配额影响吞吐时，再在有状态后端前加 Broker。预热同镜像的不同工作区仍需检查兼容性。

## 3. 三种有状态部署

下表每一行都是独立的 `lego_rl.sandbox` 值。环境工厂通过 `sandbox_provider` 接收实例。

| 场景 | YAML 值 |
| --- | --- |
| Harbor 调用 Docker | `{provider: harbor, backend: docker}` |
| 直接申请使用 gVisor 的 Pod | `{provider: k8s, runtime_class_name: gvisor}` |
| 访问已有的 Broker | `{provider: warm_pool, endpoint: "http://broker:8090"}` |

配置检查会拒绝不同 Provider 的参数混用，例如 Harbor 段中的 `runtime_class_name` 或客户端段中的 `backend`。可用 `lego_rl.sandbox.build_sandbox_provider(settings)` 在 Broker 服务端复用同一构造逻辑。

[RuntimeClass](https://kubernetes.io/docs/concepts/containers/runtime-class/) 选择执行容器的运行时。[gVisor 的 Kubernetes 指南](https://gvisor.dev/docs/user_guide/quick_start/kubernetes/)展示如何将类名映射到已安装的运行时处理器。网络访问由集群另行控制，见下方部署要求。内置 Harbor 路径只请求禁网模式，要求 `egress_proxy` 时会报错。需要代理时请提供具备对应能力的自定义实现。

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
    # 无状态后端须设为 False。交互式 bash、洁净室验证和 Broker 会检查此能力。
    supports_persistent_workspace = True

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

## 5. 租约、隔离与故障

- `lease_ttl_s` 必须为正且有限，每次命令限制输出。调用方在清理路径中幂等释放租约，失败或污染过的工作区按 `dirty=True` 销毁。仅在确认没有残留状态时才可显式归还干净租约。Broker 不负责擦除工作区。
- Broker 校验镜像、构建目录、工作目录、标签、资源、输出上限、网络模式和环境变量。对外租约和续期以底层租约的到期时间为上限。使用预热实例时检查剩余的有效时长。
- 达到 `max_active_sandboxes` 时服务会返回 HTTP 503。基础设施失败由调度器按策略重试，耗尽后按 `INFRA_ERROR` 排除。通过 `/metrics` 观察命中率、获取延迟、超时和回收数量。
- 生产集群单独验证运行时、网络、凭证、挂载、CPU、内存及磁盘限制。禁用宿主凭证与服务账号令牌，按工作负载实测容量。

## 6. 各沙箱后端实操部署速查

自定义后端可通过 `provider: custom` 和同步 `factory` 注入，无需在框架中登记平台名。配置工厂按 Worker、按域构造 Provider，环境负责逐条释放租约。注册表关闭时依次调用所持有的组级构建器和 Provider 的可选异步 `aclose()`。调用方显式传入的实例仍由调用方管理。

> 完整 Hydra 参数表见 [`docs/guides/configuration-reference.md`](../guides/configuration-reference.md)。

### 6.1 Tier-1 无状态代码池（SandboxFusion）

代码池支持 [SandboxFusion 的嵌套结果](https://bytedance.github.io/SandboxFusion/docs/api/run-code-run-code-post/) 和扁平响应。执行结果必须提供整数 `return_code` 或 `exit_code`，明确的执行超时允许缺少退出码。只有编译阶段的结果时，仅接受可确认的编译失败或超时。空响应、状态冲突、服务异常和缺失执行结果均按协议错误处理，由调用方按基础设施故障策略重试或剔除。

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
from lego_rl.sandbox import build_sandbox_provider, WarmPoolBroker

backend = build_sandbox_provider({
    "provider": "k8s",
    "runtime_class_name": "gvisor",  # 使用集群中已安装的类
    "in_cluster": True,              # 读取集群内凭证
})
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

客户端选择上表中的 `warm_pool`。服务端与客户端可能处在不同主机上，生产环境须限制管理接口的访问范围。

### 6.3 Kubernetes 前置条件

默认节点选择器为 `lego-rl.io/pool=cpu-sandbox`。需要管理员准备独立节点池、运行时、镜像和网络策略。参考[示例清单](../../examples/recipes/k8s_sandbox_network_policy.yaml)，按集群实际情况配置。任务标签不能覆盖保留的 `sandbox-id` 和 `network-mode`。

Pod 上的网络标签只供策略选择。根据 [Kubernetes NetworkPolicy 文档](https://kubernetes.io/docs/concepts/services-networking/network-policies/)，网络插件必须支持该策略，且多条允许规则会叠加。部署后分别验证禁网和受控代理模式。代理服务、目标白名单及凭证由部署方维护。
