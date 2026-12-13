# 03. 环境、远程服务与验证协议

## 1. 任务与交互

[完整类型](../../src/lego_rl/env/protocol.py)由环境包定义。可运行的单轮循环见[快速上手](../guides/quickstart-and-env-guide.md)。观察和动作只包含任务语义，采样参数、token、概率和队列键由执行方管理。

| 对象 | 必需信息与约定 |
| --- | --- |
| `TaskSpec` | Python 构造时需要 `task_id`，默认域为 `default`，缺省提示为 `[]`。动态任务可在 reset 中生成消息。原生输入行的字符串 prompt 由转换层转换。 |
| `Observation` | `messages` 为要追加的消息，另有 `raw_content`、`attachments` 和 `info`。不要放入隐藏答案或测试。 |
| `Action` | `raw_text` 必传，可以为空字符串。结构化工具调用在 `tool_calls` 中。模型额外字段会被拒绝。 |
| `StepResult` | 返回观察、是否结束、可选步骤奖励、状态与诊断。任务错误允许继续交互。命令超时与服务不可用含义不同。 |
| `TrajectorySummary` | 验证器读取的语义摘要，包括任务标识、消息、最终文本与轮数。 |
| `RewardResult` | `reward` 为有限数值。状态为 `ok` 时计分，可附加 `success`、`components` 和 `diagnostics`。状态为 `infra_error` 或 `timeout` 时数值不参与奖励统计。 |

## 2. 生命周期

每个实例独立处理一次尝试。先 `await env.reset(task, seed=...)` 得到初始观察与工具，再逐轮 `await env.step(action)`。正常结束或任务预算耗尽后由 `await env.verify(summary)` 判分。出错和取消时也要在 finally 中 `await env.close()`，关闭操作应幂等。重型验证移到独立服务或隔离沙箱。

### 2.1 组级构建与判分

`make_envs` 应返回恰好 `group_size` 个独立实例。返回前出现异常或被取消时，构建器负责关闭已经创建的实例。默认构建器已处理这一情况。返回后由调度器负责关闭。每次异步分配和每次 `reset()` 分别受 `reset_timeout_s` 限制，同步工厂应避免阻塞事件循环。

首批分配遇到超时、连接错误或 HTTP 客户端异常时，调度器按 `infra_error_retries` 和指数退避重试。主批次最终失败时，按请求的主轨迹数记入基础设施错误，不计超采名额。探针分配失败时保留主批次。单条轨迹重试时只申请一个替代环境，沿用该轨迹的重试预算。配置错误和返回数量错误会直接抛出。

`compute_group_rewards` 按输入顺序为每条轨迹返回一个 `RewardResult`。组级评分每次调用受 `verify_timeout_s` 限制。发生异常、返回数量或类型不符、返回 `INFRA_ERROR` 或 `TIMEOUT` 时，调度器按 `infra_error_retries` 与指数退避策略重试整个组的评分，复用已有轨迹和摘要，不再采样。设置 `retry_after_first_turn=false` 会关闭组级评分重试。评分服务应支持幂等调用，并将输入视为只读。

重试时保留有效评分最多的一次完整返回，数量相同时采用最近一次。不同轮次的组内相对评分不混用。超时或返回结构错误不会覆盖先前结果。调度器剔除未获有效评分的轨迹，清理其侧车记录，并重新判断 `min_group_size`。有效轨迹使用最终评分计算分项指标，训练奖励保留逐步奖励之和。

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
- 会话创建时绑定 `lease_ttl_s`，响应中的 `lease_expires_at` 使用 UTC Unix 时间戳。开始执行新动作或验证时续租，缓存命中和被拒绝的请求不续租。调用方应在结束时发送 `DELETE`，后台回收器负责清理过期会话。
- 创建会话不等待旧会话清理。关闭完成前仍占用名额，满载时返回 HTTP 503。调用方取消删除请求后，服务端继续清理。嵌入运行时请启用 ASGI lifespan，或定期调用 `reap_expired_sessions()` 并在退出时调用 `close_all_sessions()`。
- 网络重试可用相同的 `(session_id, turn_index)` 读取缓存。步骤返回 `done=true` 后，服务端允许读取已有缓存或开始验证，对新动作返回 HTTP 409。
- 交互提前截断时也可以直接验证。服务端在调用验证器前清空步骤缓存并封闭会话，因为验证器可能已写入隐藏测试。此后所有 `step` 和重复的 `verify` 均返回 HTTP 409。验证失败或取消后也要创建新会话才能重新交互。
- **多副本粘性路由与共享连接池**：水平扩展多个 `RemoteEnvServer` 副本时，服务端通过 `advertised_url` 在 `CreateSessionResponse.worker_url` 返回归属副本地址，`RemoteEnvClient` 后续 `step`/`verify`/`close` 自动直连该副本，避免跨副本 404；高并发下通过 `RemoteEnvGroupBuilder` 共享单个 `httpx.AsyncClient` 连接池，防止每个环境实例独立建池耗尽文件描述符。

---

## 4. 验证器与隐藏测试

使用 [Verifier](../../src/lego_rl/env/verifier.py) 的异步 `verify(ctx)` 方法，也可向 `ToolEnvironment` 传入接收 `ctx` 或 `task, summary` 的函数。涉及网络、文件和进程的工作使用异步实现。纯内存比较可以直接返回 `RewardResult`。

- [Terminal-Bench](../../examples/environments/terminal_bench/env.py) 在交互结束后注入测试。工作区可能仍有智能体留下的状态，适合需要完整环境的任务。
- [Python Bugfix](../../examples/environments/python_bugfix/env.py) 提取补丁，验证路径，再到干净工作区应用补丁和隐藏测试。验证器提前归还交互沙箱时调用 `ctx.mark_rollout_sandbox_released()`。
- [LLM Judge](../../examples/verifiers/llm_judge.py) 演示外部服务判分。连接失败、响应无效或超时都需要单独诊断，不能据此判定答案错误。

本地子进程能访问宿主机。隐藏测试的注入时机无法替代系统隔离，部署前检查[后端能力](05-sandbox-management.md)。
