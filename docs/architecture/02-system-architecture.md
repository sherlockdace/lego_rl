# 02. 运行架构与异步并发

## 从入口追踪一次请求

```mermaid
flowchart TD
    A[已有智能体循环] --> E[Environment]
    B[evaluate_from_config] --> R[EvalRunner]
    V[可选训练适配器] --> G[GroupRolloutCoordinator]
    R --> G
    G --> P[EpisodeRunner]
    P --> E
    P --> H[HarnessEpisodeExecutor]
    H -->|注入策略时| X[LocalHarnessProxy]
    P --> C[AbstractPolicyClient]
    X --> C
    E --> T[工具或远程服务]
    E --> J[验证器]
    H --> J
    T --> S[可选 SandboxProvider]
    J --> S
```

| 代码入口 | 职责与所有权 |
| --- | --- |
| [env](../../src/lego_rl/env/) | 定义任务、语义动作、观察和评分。环境不接触 token、模型版本、训练队列或具体沙箱后端。 |
| [environment_config](../../src/lego_rl/bridge/environment_config.py) | 转换输入，按域绑定工厂和共享资源。注册表持有它所构建的 Provider 和组工厂，关闭时逆序释放。 |
| [eval_runner](../../src/lego_rl/bridge/eval_runner.py) | 按域路由，限制同时运行的任务组，按输入顺序返回报告。独立入口关闭注册表和协调器，调用方保留策略客户端。 |
| [coordinator](../../src/lego_rl/bridge/coordinator.py) | 批量申请，启动主轨迹和可选探针，处理超采、陈旧度、组级判分和资源回收。 |
| [episode](../../src/lego_rl/bridge/episode.py) | 逐次执行、超时、重试和关闭。逐步环境在每轮调用策略与 step。已有智能体通过 [Harness](../../src/lego_rl/bridge/harness_runner.py) 自行推进循环，可自带模型评测或通过代理请求策略。两条路径共享组调度和评分契约。 |
| [sandbox](../../src/lego_rl/sandbox/) | 为命令、文件传输、验证工作区提供租约。远程环境由服务端管理工作区。 |
| [provenance](../../src/lego_rl/provenance/) 与 [packer](../../src/lego_rl/bridge/packer.py) | 保存采样信息、按前缀连续性切段并对齐字段。训练框架专用转换在 [adapters](../../src/lego_rl/adapters/) 中。 |

## 并发、内存与取消

- `max_concurrency` 是独立评测中同时推进的组数，默认 16。固定数量的协程从输入迭代器取任务，空出一个位置即可开始下一组。组内单独并发。比如 4 个组、每组超采 6 条、另加 1 条探针，最多同时推进 28 条 episode。该数字不包含额外验证工作区、外部智能体自己的并发或其他进程。
- 报告会保留各组的轨迹，输入转换和完整结果仍占用与数据量相关的内存。长数据集建议分批调用、消费后释放报告。合并奖励均值时按有效评分数加权。独立评测的并发参数不控制外部训练框架的派发速率。
- 同一注册表内继承顶层沙箱配置的域共享 Provider 和它的连接池。域内显式配置可隔离资源。每次尝试有独立环境和租约。构建失败由构建器清理部分结果，返回后由执行器在 finally 中关闭。取消评测时先取消并等待在途协程，再关闭共享资源。
- 运行期网络请求和子进程等待使用异步接口。文件读写由异步文件接口处理，文件系统和同步 SDK 的阻塞工作在事件循环外执行。磁盘和 SDK 线程容量仍然有限。自定义工厂应只做轻量构造，有 I/O 的初始化放在异步 `make_envs`、`reset` 或 `run`。同步工具、转换器和回调只适合短时内存操作。重型验证交给隔离的 CPU 服务或沙箱。
- JSONL 调试日志按组等待写入，同一个记录器串行追加，慢存储会增加该组延迟。大规模运行时使用抽样和独立的进程文件。文件日志不承担任务恢复职责。

## 发生故障时看哪里

1. 初始化超时先查 `reset_timeout_s`、后端容量和组分配日志。组分配失败可能没有轨迹文件，错误在 `infra_error_details`。
2. 逐步环境与 `SandboxedAgentHarness` 在自身交互预算耗尽时验证已有成果，验证成功的轨迹标记为 `TRUNCATED_TIMEOUT`。策略服务、工具或验证器抛出的独立超时按基础设施故障处理，缺失评分的轨迹会被排除。组级判分重试复用已有摘要。具体口径见[环境协议](03-environment-and-reward-protocol.md)。
3. 对比 `total_trajectories`、`retained_trajectories` 和各组取消数。超采达到目标后会取消长尾。提供当前版本并设置 `max_staleness` 时，以轨迹最早的已知版本判定陈旧度。
4. 查 [沙箱租约](05-sandbox-management.md)、[采样记录](04-sampling-provenance-and-algorithms.md)和[适配器交付](06-verl-integration-and-roadmap.md)。依赖约束和测试入口见 [AGENTS.md](../../AGENTS.md)。
