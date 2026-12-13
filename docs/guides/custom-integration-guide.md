# 自定义环境、外部 Agent、远程服务与私有沙箱适配实战

本指南面向**要把自己的真实业务环境、外部 Agent Harness、已有微服务或私有沙箱平台接入 `lego-rl`** 的开发者。所有接口签名、HTTP 路由与配置项均严格对照当前仓库源码核对，可直接照抄落地。

> 如果你是第一次接触 `lego-rl`，建议先花 5 分钟跑通 [`quickstart-and-env-guide.md`](quickstart-and-env-guide.md)；查全量配置参数请看 [`configuration-reference.md`](configuration-reference.md)。

---

## 0. 10 秒选型：我该走哪条接入路径？

| 你手里有什么 | 推荐接入方式 | Hydra `lego_rl` 配置 | 需要改 `verl` 吗 |
| :--- | :--- | :--- | :---: |
| 新的 Python 单/多轮任务（数学、工具调用、代码、问答） | 用 `ToolEnvironment` + `@tool`（或 `SandboxEnvironment` / 继承 `Environment`） | `environment.type: custom` | 否 |
| 需要**组级相对打分**（如 pairwise/group judge）或组内共享初始化 | 继承 `EnvGroupBuilder`（重写 `make_envs` / `compute_group_rewards`） | `environment.type: custom_group` | 否 |
| 重型 Python 依赖（SymPy/编译/数据库）或希望独立团队维护环境 | 用 `RemoteEnvServer` 包装为 HTTP 服务 | `environment.type: remote_http` | 否 |
| **已有非 Python 远程环境服务**（Go / Rust / Java / Node 微服务） | 按第 2.2 节实现 5 个 REST 端点直连 | `environment.type: remote_http` | 否 |
| **外部黑盒 CLI / SDK Agent**（Codex CLI / Claude Code / SWE-agent / OpenHands / 自研 OpenAI 循环） | 用 `SubprocessAgentHarness` 或 `SandboxedAgentHarness` 包装 | `environment.type: harness` | 否 |
| **自己的云沙箱 / 内部容器平台**（自建 K8s / Firecracker / E2B / 内部 Sandbox 服务） | 实现 `SandboxProvider` 5 原语，直传环境或经 `WarmPoolBroker` 暴露 | `sandbox.provider: warm_pool`（或在自定义工厂内注入） | 否 |
| 独立模型打分 / 内部评测打分 API | 自定义 `Verifier` / 原生 Python `verify(ctx)` 函数（参考 `examples/verifiers/llm_judge.py`） | 在 `ToolEnvironment`、`SandboxEnvironment` 或 `AgentHarness` 中传入 `verifier=` | 否 |

---

## 1. 接入你自己的 Python `Environment` 与 `EnvGroupBuilder`

### 1.1 标准自定义环境（`type: custom`）

创建一个可被 Python import 的模块（例如 `my_rl_envs/sql_env.py`），继承 `lego_rl.env.Environment` 并提供一个工厂函数。如果你的环境需要沙箱，**只要在工厂函数参数中声明 `sandbox_provider`**，`lego-rl` 会自动按 `lego_rl.sandbox` 配置构造并注入对应的 `SandboxProvider`（开发机用 `local`，上集群零代码切 `harbor` / `warm_pool` / `k8s`）：

```python
# my_rl_envs/sql_env.py
from __future__ import annotations

from lego_rl.env import (
    Action,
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
from lego_rl.sandbox import LocalSubprocessSandboxProvider, SandboxHandle, SandboxProvider, SandboxSpec


class MyToolEnv(Environment):
    def __init__(self, sandbox_provider: SandboxProvider | None = None) -> None:
        self._provider = sandbox_provider or LocalSubprocessSandboxProvider()
        self._handle: SandboxHandle | None = None
        self._task: TaskSpec | None = None

    async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
        self._task = task
        spec = SandboxSpec.model_validate(task.sandbox_spec) if task.sandbox_spec else SandboxSpec()
        self._handle = await self._provider.acquire(spec)
        tools = [
            ToolSchema(
                name="run_cmd",
                description="Run a shell command inside the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
            )
        ]
        return Observation(messages=list(task.prompt)), tools

    async def step(self, action: Action) -> StepResult:
        if not action.tool_calls:
            # 模型不再调用工具 -> 正常结束 rollout，进入 verify()
            return StepResult(observation=Observation(messages=[]), done=True, status=StepStatus.OK)

        assert self._handle is not None
        messages = []
        status = StepStatus.OK
        for tc in action.tool_calls:
            if tc.name != "run_cmd":
                # 模型调错工具属于模型能力错误 -> 返回 TASK_ERROR，不要标成 INFRA_ERROR
                status = StepStatus.TASK_ERROR
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": f"Unknown tool: {tc.name}"}
                )
                continue
            cmd = str(tc.arguments.get("cmd", ""))
            res = await self._provider.exec(self._handle, cmd, timeout_s=20.0)
            if res.timed_out:
                status = StepStatus.TIMEOUT
            output = f"exit_code={res.exit_code}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": output})

        return StepResult(observation=Observation(messages=messages), done=False, status=status)

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        assert self._task is not None
        # 基础设施故障应返回 VerifyStatus.INFRA_ERROR，切勿返回 reward=0.0
        expected = str(self._task.ground_truth.get("expected", ""))
        ok = expected in trajectory_summary.final_text
        return RewardResult(
            reward=1.0 if ok else 0.0,
            success=ok,
            components={"exact_match": 1.0 if ok else 0.0},
            status=VerifyStatus.OK,
        )

    async def close(self) -> None:
        # 必须幂等且不抛异常；超时或取消时 EpisodeRunner 会在 finally 中调用
        if self._handle is not None:
            handle, self._handle = self._handle, None
            await self._provider.release(handle, dirty=True)


def create_my_env(sandbox_provider: SandboxProvider | None = None) -> Environment:
    return MyToolEnv(sandbox_provider=sandbox_provider)
```

在 `verl` V1 中挂载：

```bash
+lego_rl.environment.type=custom \
+lego_rl.environment.domain=my_sql \
+lego_rl.environment.factory=my_rl_envs.sql_env.create_my_env \
+lego_rl.sandbox.provider=local
```

> **关于无工具环境与多域混训**：当环境在 `reset()` 时返回空工具列表 `tools=[]` 时，`EpisodeRunner` 与 `VerlPolicyClient` 会自动在本轮跳过 `stop_token_ids` 注入与工具解析，因此在多域混合训练中无需担心有工具域的 `tool_parser` 污染无工具域；若整场单域训练完全不使用 tool calling，亦可直接设置 `+lego_rl.tool_parser=null`。

### 1.2 自定义组级编排与组级打分（`type: custom_group`）

如果你需要：
- 对同一道题的整个 GRPO 组一起做**相对排序 / 组内 Pairwise Judge / 组内去重奖励塑形**；或
- 在 `make_envs(task, group_size)` 中按组一次性准备共享只读快照、按槽位分配不同环境配置；

继承 `lego_rl.env.EnvGroupBuilder`，重写 `make_envs()` 和 `compute_group_rewards()`，并通过 `type: custom_group` 挂载：

```python
# my_rl_envs/group_builder.py
from collections.abc import Sequence
from lego_rl.env import EnvGroupBuilder, Environment, RewardResult, TaskSpec, TrajectorySummary
from lego_rl.sandbox import SandboxProvider
from my_rl_envs.sql_env import MyToolEnv


class MyGroupBuilder(EnvGroupBuilder):
    def __init__(self, sandbox_provider: SandboxProvider | None = None) -> None:
        self._provider = sandbox_provider

    async def make_envs(self, task: TaskSpec, group_size: int) -> list[Environment]:
        # 注意：单条 INFRA_ERROR 重试与验证集（val_kwargs.n=1）时会以 group_size=1 调用
        return [MyToolEnv(sandbox_provider=self._provider) for _ in range(group_size)]

    async def compute_group_rewards(
        self,
        task: TaskSpec,
        results: Sequence[RewardResult],
        summaries: Sequence[TrajectorySummary],
    ) -> list[RewardResult]:
        # 例如：按组内最短正确解法给额外奖励，并记录分项指标到 verl 日志
        correct_lens = [len(s.final_text) for r, s in zip(results, summaries, strict=True) if r.success]
        min_len = min(correct_lens) if correct_lens else None
        out: list[RewardResult] = []
        for r, s in zip(results, summaries, strict=True):
            bonus = 0.1 if (r.success and min_len is not None and len(s.final_text) == min_len) else 0.0
            out.append(
                r.model_copy(
                    update={
                        "reward": r.reward + bonus,
                        "components": {**r.components, "conciseness_bonus": bonus},
                    }
                )
            )
        return out


def create_my_group_builder(sandbox_provider: SandboxProvider | None = None) -> EnvGroupBuilder:
    return MyGroupBuilder(sandbox_provider=sandbox_provider)
```

在 `verl` V1 中挂载：

```bash
+lego_rl.environment.type=custom_group \
+lego_rl.environment.domain=my_sql \
+lego_rl.environment.factory=my_rl_envs.group_builder.create_my_group_builder \
+lego_rl.sandbox.provider=local
```

### 1.3 错误状态码红线（绝不把基础设施故障当 `reward=0.0`）

| 场景 | 正确返回值 | `lego-rl` 的行为 |
| :--- | :--- | :--- |
| 模型生成非法 JSON、调错工具名、代码跑错/死循环超时 | `StepStatus.TASK_ERROR` 或 `VerifyStatus.OK` (`reward=0.0`) | 属于模型策略表现，正常参与梯度更新 |
| 沙箱 OOM / 镜像拉取失败 / 容器被驱逐 / HTTP 5xx / 评测服务宕机 | `StepStatus.INFRA_ERROR` 或 `VerifyStatus.INFRA_ERROR`（或直接抛未捕获异常） | 自动按 `infra_error_retries` 重试；仍失败则剔除该条（触发 Partial-Group Fallback），**绝不污染梯度** |
| 外部 Judge API 网络超时 | `VerifyStatus.TIMEOUT` | 与 `INFRA_ERROR` 同等隔离重试 |

### 1.4 准备训练 / 验证 Parquet 数据集

`verl` 加载 `data.train_files` / `data.val_files`（必须配 `data.return_raw_chat=True`），每行字段按如下方式映射为 `TaskSpec`：

```python
import pyarrow as pa
import pyarrow.parquet as pq

rows = [
    {
        "data_source": "my_sql",                          # -> task.domain（用于多域路由与指标聚合）
        "prompt": [{"role": "user", "content": "..."}],   # -> task.prompt（OpenAI messages 列表）
        "ability": "code",
        "reward_model": {
            "style": "rule",
            "ground_truth": {"expected": "42"},           # -> task.ground_truth
        },
        "extra_info": {
            "task_id": "sql-0001",                        # 原生任务标识，可以包含下划线
            "domain": "my_sql",
            # 可选：每题自定义沙箱规格（如不同预构建镜像、Harbor environment/Dockerfile 构建上下文目录、默认工作目录与内存）
            # "sandbox_spec": {"image": "python:3.12-slim", "environment_dir": null, "workdir": "/workspace", "memory_mb": 4096},
        },
    }
]
pq.write_table(pa.Table.from_pylist(rows), "train.parquet")
```

> **三条必避深坑**：
> 1. **只有作为队列键的 `uid` 禁用下划线，原生 `task_id` 可以包含下划线**：`verl` V1 `tq_schema.uid_of()` 按首个 `_` 切分键名，统一用连字符 `-`（如 `sql-0001`）。
> 2. **异构任务 Parquet 的 `None`-padding**：如果同一张 Parquet 表里不同题目的 `initial_files` 或 `hidden_tests` 字典 key 集合不同，PyArrow 会把每行缺失的 key 补成 `None`。可使用内置的 `lego_rl.sandbox.upload_files()`（已自动跳过 `None` 值并支持 `base64_encoded=True`）。
> 3. **使用 `CleanRoomVerifier` 时的基线约定**：若提取命令为默认的 `git diff`，请在 `prepare_sandbox` 与 `prepare_clean_room` 中运行 `git init && git add -A && git commit ...` 建立干净提交基线（完整模板参考 [`examples/environments/python_bugfix/env.py`](../../examples/environments/python_bugfix/env.py)）。

### 1.5 四步验证法（先 CPU 再 GPU，极速排错）

1. **毫秒级单测**：用 `MockPolicyClient` + `EpisodeRunner` 验证正向拿分、错解 0 分、异常 `INFRA_ERROR` 与 `close()` 清理（参考 [`examples/environments/python_bugfix/test_env.py`](../../examples/environments/python_bugfix/test_env.py)）。
2. **真实 API 离线评测**：用 `OpenAIPolicyClient` + `EvalRunner` 跑 5–20 道题，确认 tool calling 格式、轮数与打分完全符合预期（参考 [`examples/recipes/eval_openai_api.py`](../../examples/recipes/eval_openai_api.py)）。
3. **本地单卡 SGLang/vLLM 评测与静态预检**：起单卡 `python -m sglang.launch_server` 指向你真正要训的基座模型验证 tool parser 与通过率，并执行 `uv run lego-rl check-data train.parquet val.parquet --config your_cfg.yaml` 校验 `uid`、域名注册、`verl` 开关与 `env.reset()` 干跑。
4. **接入 `verl` V1 训练**：先跑 2 步冒烟检查 `rollout_actor_probs_pearson_corr`、`rollout_corr/kl` 与奖励趋势，可开启 `+lego_rl.debug.dump_jsonl_dir=/tmp/rollout_logs` 抽样核查多轮轨迹与 `response_mask` 统计（全量配置参数见 [`configuration-reference.md`](configuration-reference.md)，端到端测试参考 [`tests/test_gpu_verl_e2e.py`](../../tests/test_gpu_verl_e2e.py)）。

---

## 2. 接入你自己的远程环境服务（Python 或任意语言）

### 2.1 用 `RemoteEnvServer` 把 Python 环境一键服务化

适用场景：重型 CPU 校验（如 SymPy / 编译器）、隔离依赖、或跨团队共享环境服务。**1 个服务进程即可并发服务数百条来自不同任务和不同 GRPO 组的 rollout**（每条 rollout 拥有独立 `session_id` 与自动回收租约 `lease_ttl_s`）：

```python
# serve_my_env.py
import uvicorn
from lego_rl.env import RemoteEnvServer, TaskSpec
from my_rl_envs.sql_env import MyToolEnv

TASK_DB: dict[str, TaskSpec] = {
    "sql-0001": TaskSpec(
        task_id="sql-0001",
        domain="my_sql",
        prompt=[{"role": "user", "content": "..."}],
        ground_truth={"expected": "42"},
    )
}

server = RemoteEnvServer(
    MyToolEnv,
    task_loader=lambda tid: TASK_DB[tid],   # 支持同步或 async def
    advertised_url=None,                    # 多副本负载均衡时填本副本直连 URL（开启 session 亲和）
    max_sessions=1024,                      # 超过上限返回 HTTP 503 背压
    default_lease_ttl_s=600.0,              # 客户端崩溃后超时自动调用 env.close() 回收
    reaper_interval_s=5.0,
)

if __name__ == "__main__":
    uvicorn.run(server.app, host="0.0.0.0", port=8100)
```

训练侧配置（若 `use_task_id_only=true`，`ground_truth` 与隐藏测试永远不会离开环境服务端）：

```bash
+lego_rl.environment.type=remote_http \
+lego_rl.environment.domain=my_sql \
+lego_rl.environment.endpoint=http://env-service:8100 \
+lego_rl.environment.use_task_id_only=true \
+lego_rl.environment.lease_ttl_s=600.0 \
+lego_rl.environment.timeout_s=60.0
```

### 2.2 已有非 Python 远程服务直连协议（Go / Rust / Java / Node）

如果你已经有一套用其他语言写好的环境/判题微服务，只需暴露以下 **5 个 JSON REST 端点**（源码权威定义见 [`src/lego_rl/env/server.py`](../../src/lego_rl/env/server.py)），即可直接被 `lego_rl.environment.type=remote_http`（即 `RemoteEnvGroupBuilder`）零胶水调用：

| 方法与路径 | 请求体 JSON | 响应体 JSON（HTTP 200） |
| :--- | :--- | :--- |
| `POST /v1/sessions` | `{"task": <TaskSpec\|null>, "task_id": "sql-0001"\|null, "seed": 0, "lease_ttl_s": 600.0\|null}`（注：若传 `task_id` 且服务端配了 `task_loader`，优先由服务端加载；`lease_ttl_s` 为 `null` 时使用服务端 `default_lease_ttl_s`） | `{"session_id": "s-1", "observation": {"messages": [...], "info": {}}, "tools": [<ToolSchema>...], "lease_expires_at": 1700000600.0, "worker_url": null}` |
| `POST /v1/sessions/{session_id}/step` | `{"action": {"raw_text": "...", "tool_calls": [{"id": "c1", "name": "run_cmd", "arguments": {"cmd": "ls"}}], "stop_reason": "tool_calls"}, "turn_index": 0}` | `{"observation": {"messages": [{"role": "tool", "tool_call_id": "c1", "name": "run_cmd", "content": "..."}], "info": {}}, "step_reward": 0.0, "done": false, "status": "ok", "metrics": {}}` |
| `POST /v1/sessions/{session_id}/verify` | `{"trajectory_summary": {"task_id": "sql-0001", "final_text": "...", "num_turns": 2, "step_rewards": [], "messages": [...], "metadata": {}}}` | `{"reward": 1.0, "success": true, "components": {"accuracy": 1.0}, "status": "ok", "diagnostics": {}}` |
| `DELETE /v1/sessions/{session_id}` | 无 | `{"closed": true, "session_id": "s-1"}`（必须幂等，已关闭返回 200） |
| `GET /v1/health` | 无 | `{"status": "ok", "active_sessions": 12, "max_sessions": 1024, "reaped_sessions": 0, "avg_step_latency_ms": 18.5}` |

**服务端实现 4 条关键约定**：
1. **`turn_index` 幂等**：若网络抖动客户端重发同一 `turn_index` 的 `/step`，服务端应返回缓存结果，避免重复执行同一轮动作。
2. **Session 亲和性**：如果你在负载均衡器后面部署了多个有状态副本，在 `POST /v1/sessions` 响应中填 `worker_url: "http://<pod-ip>:8100"`，`RemoteEnvClient` 会自动把后续 `/step`、`/verify`、`DELETE` 直连到该副本。
3. **背压与错误码**：容量满返回 `HTTP 503`，内部异常返回 `HTTP 500`，Session 过期返回 `HTTP 404`；客户端会自动将其映射为 `INFRA_ERROR` 并重试，绝不当成 0 分。
4. **租约自动回收**：每条 session 记录 `expires_at = now + lease_ttl_s`，每次 `/step` 续期，后台定时器清理超时孤儿 session 并释放底层资源。

---

## 3. 接入外部黑盒 Agent Harness（Codex CLI / Claude Code / SWE-agent / OpenHands / OpenAI SDK）

### 3.1 底层原理：为什么外部 Agent 不用改造就能精确拿到 `rollout_log_probs`？

很多用户担心“外部 CLI 只会调 OpenAI HTTP 接口，怎么拿训练用的 token ID 和 logprob？”。`lego-rl` 在每个 `LegoRolloutWorker` **本机回环地址**拉起轻量级 `LocalHarnessProxy`：

```text
外部 CLI / Agent（只认 OPENAI_BASE_URL）
   │  首选: POST http://127.0.0.1:<随机端口>/sessions/{sid}/v1/chat/completions  (支持 stream=True SSE)
   │  备选: POST http://127.0.0.1:<随机端口>/v1/chat/completions + Header `X-Lego-Session-Id: {sid}` (或请求体 `session_id`)
   ▼
LocalHarnessProxy（Worker 本机回环网关）
   │  1. 按语义前缀比对历史 messages：连续则沿用精确 TITO token_ids；发生 Context Compaction 则自动切分 SubTrajectory
   │  2. enforce_sampling_params=True 强制覆盖为训练侧 temperature / top_p / logprobs / topk_log_probs
   │  3. 直调 VerlPolicyClient -> verl 原生 LLMServerClient.generate(prompt_ids=...)（零外部 HTTP 推理代理）
   ▼
verl 推理引擎（SGLang / vLLM）
   │  返回精确 token_ids + rollout_log_probs + routed_experts + rollout_topk_* + global_steps
   ▼
LocalHarnessProxy 把文本/tool_calls 按 OpenAI JSON 或 SSE 返回给外部 Agent，同时无损记录 TurnSamplingRecord -> TransferQueue
```

### 3.2 方式 A：接入外部 CLI 二进制 / 脚本（`SubprocessAgentHarness`）

只要你的 CLI Agent 支持通过环境变量指定 OpenAI 兼容接口，`SubprocessAgentHarness` 就能零改造直接拉起它：

`SubprocessAgentHarness` 会自动给子进程注入以下环境变量：
- `OPENAI_BASE_URL`：`http://127.0.0.1:<port>/sessions/{sid}/v1`
- `OPENAI_API_KEY`：`ctx.api_key`
- `OPENAI_MODEL`：`ctx.model`
- `LEGO_SESSION_ID`：`ctx.session_id`
- `LEGO_TASK_ID`：`ctx.task.task_id`
- `LEGO_SANDBOX_ID` / `LEGO_SANDBOX_ENDPOINT`（当绑定了沙箱时）

并且超时或被 GRPO straggler 取消时，会自动对子进程整个 POSIX 进程组发送 `SIGKILL`，防止孤儿进程泄漏。

```python
# my_rl_envs/my_cli_harness.py
from lego_rl.bridge import AgentHarness, HarnessContext, SubprocessAgentHarness
from lego_rl.env import RewardResult, VerifyStatus


async def verify_cli_output(ctx: HarnessContext) -> RewardResult:
    stdout = str(ctx.metadata.get("subprocess_stdout") or "")
    expected = str(ctx.task.ground_truth["answer"])
    ok = expected in stdout
    return RewardResult(reward=1.0 if ok else 0.0, success=ok, status=VerifyStatus.OK)


def create_cli_harness() -> AgentHarness:
    return SubprocessAgentHarness(
        # 也可换成任意外部 CLI，例如 ["codex", "exec", ...] 或 ["python3", "my_agent.py", ...]
        command=lambda ctx: ["python3", "/path/to/my_agent.py", "--prompt", str(ctx.task.prompt[-1]["content"])],
        verifier=verify_cli_output,
        timeout_s=180.0,
        fail_on_nonzero_exit=True,  # 非零退出自动映射为 INFRA_ERROR，不当成 0 分
        max_output_bytes=65536,     # stdout/stderr 有界流式读取上限（默认 64KB，防子进程刷屏 OOM；大结果建议写沙箱文件校验）
    )
```

在 `verl` V1 中挂载：

```bash
+lego_rl.tool_parser=qwen3_coder \
+lego_rl.environment.type=harness \
+lego_rl.environment.domain=my_cli_agent \
+lego_rl.environment.harness=my_rl_envs.my_cli_harness.create_cli_harness \
+lego_rl.environment.enforce_sampling_params=true \
+lego_rl.environment.use_tcp_server=true
```

> 纯 CPU 子进程组强杀单测见 [`tests/test_bridge.py`](../../tests/test_bridge.py)，真机 SGLang SSE Harness 冒烟测试见 [`tests/test_gpu_verl_e2e.py`](../../tests/test_gpu_verl_e2e.py)。

### 3.3 方式 B：外部 Agent + 沙箱 + Clean-Room 防作弊（`SandboxedAgentHarness`）

如果你的外部 Agent 需要在沙箱里改代码并通过隐藏测试打分，直接用 `SandboxedAgentHarness` 自动接管 `acquire -> prepare -> run_agent -> git diff Clean-Room 验证 -> release`，详见 [`examples/environments/harness_coding/`](../../examples/environments/harness_coding/)。

### 3.4 方式 C：外部 Agent 内部做 Context Compaction（上下文压缩）

如果你的外部 Agent 在多轮中主动总结并重写了历史 `messages`：
- `LocalHarnessProxy` 检测到前缀不再连续时，会重新编码新消息并保留两段完整的 `TurnSamplingRecord`；
- `TrajectoryPacker` 会自动将其拆分为多条独立的 `SubTrajectory` 写入 `TransferQueue`（同一 `group_id`、共享最终 `reward`），既不会拼接错位前缀破坏 TITO，也能让每一段上下文正常参与梯度更新。

---

## 4. 接入你自己的私有沙箱平台或云沙箱服务

### 4.1 实现 `SandboxProvider` 5 原语 SPI

所有沙箱后端共享同一个 5 原语异步接口 [`SandboxProvider`](../../src/lego_rl/sandbox/spi.py)（严禁在沙箱模块里 import `verl` / `torch` / `ray`）：

```python
# my_infra/custom_sandbox.py
from __future__ import annotations

import time
from lego_rl.sandbox import ExecResult, SandboxHandle, SandboxProvider, SandboxSpec, truncate_output


class MyCloudSandboxProvider(SandboxProvider):
    """对接私有云沙箱 / 内部容器平台（例如 Lavas Sandbox / E2B / Firecracker）模板。"""

    def __init__(self, api_base: str, api_token: str) -> None:
        self._api_base = api_base.rstrip("/")
        self._api_token = api_token
        self._specs: dict[str, SandboxSpec] = {}

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        # 1. 调用你的平台 API 创建/借用隔离容器，必须透传 spec.lease_ttl_s、spec.network_mode 及可选的 spec.environment_dir / spec.workdir
        sandbox_id = ...  # 平台返回的唯一 ID
        self._specs[sandbox_id] = spec
        return SandboxHandle(
            sandbox_id=sandbox_id,
            provider="my_cloud",
            endpoint=f"{self._api_base}/sandboxes/{sandbox_id}",
            lease_expires_at=time.time() + spec.lease_ttl_s,
            workdir=spec.workdir or "/workspace",
        )

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        # 2. 执行命令（未传 cwd 时回退到 spec.workdir），务必按 spec.max_output_bytes 截断 stdout/stderr 并在超时时返回 timed_out=True
        spec = self._specs[handle.sandbox_id]
        effective_cwd = cwd if cwd is not None else spec.workdir
        raw_out, raw_err, exit_code, timed_out, duration_ms = ...  # 使用 effective_cwd 执行
        stdout, trunc_out = truncate_output(raw_out, max_bytes=spec.max_output_bytes)
        stderr, trunc_err = truncate_output(raw_err, max_bytes=spec.max_output_bytes)
        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=trunc_out or trunc_err,
            duration_ms=duration_ms,
        )

    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        # 3. 写入二进制文件（必要时先确保父目录存在）
        ...

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        # 4. 读取二进制文件
        ...

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        # 5. 必须幂等（重复调用或沙箱已被回收时不应报错），且尽快销毁/归还资源
        ...
```

### 4.2 通过配置接入自定义 SandboxProvider

**直接注入**适合已经实现 `SandboxProvider` 的项目。下面的工厂路径可直接运行，示范如何通过同一接口加载本地后端。切换私有平台时，换成自己的同步工厂并填写它需要的非敏感参数即可。密钥由工厂从部署环境读取。

```yaml
lego_rl:
  task_spec_converter: examples.environments.python_bugfix.env:row_to_task_spec  # 解析示例原始 JSONL 行
  environment:
    domain: python_bugfix  # 与示例数据集的任务域一致
    factory: examples.environments.python_bugfix.env:create_env  # 声明 sandbox_provider 参数的同步工厂
  sandbox:
    provider: custom  # 加载下方指定的 SandboxProvider 子类或返回其实例的函数
    factory: lego_rl.sandbox:LocalSubprocessSandboxProvider  # 仅用于可信本地调试
    kwargs:
      scrub_host_env: true  # 过滤宿主机敏感变量，不能替代进程隔离
```

同一 Worker 的同一域共享注入的 Provider，逐条创建独立的环境和沙箱租约。需要不同的验证后端时，单独配置 `verify_sandbox`。未配置时，`verify_provider` 复用 `sandbox_provider`。环境在 `close()` 归还自己的租约，Provider 如需释放共享连接池可实现异步 `aclose()`。默认 Worker 和预检负责关闭它们。

离线评测可直接复用 [eval.yaml](../../examples/environments/python_bugfix/configs/eval.yaml) 的 `lego_rl` 节点。下面的代码在异步函数内运行。调用方提供原始行列表 `rows` 或已转换的 `TaskSpec` 列表，并管理策略客户端的生命周期。

```python
from lego_rl.bridge import evaluate_from_config

report = await evaluate_from_config(config["lego_rl"], rows, policy_client, max_concurrency=8)
```

入口自动关闭协调器、注册表和注入的共享资源。即使后续域配置有误，独立评测和 `check-data` 也会关闭已注册的资源。默认用 UTF-8 字节估计长度，需要精确 token 预算时传入 `tokenizer=`。

若调用方已有协调器，可先创建 `registry = EnvRegistry()`，再调用 `bridge.environment_config.build_env_registry_from_lego_config(lego_cfg, registry=registry)`。用 `bridge.rollout_config.build_eval_rollout_configs` 的返回值给 `EvalRunner.evaluate` 传入基础设置及 `domain_configs`。把构建和评测都放进同一个 `try` 块，在 `finally` 中执行 `await registry.aclose()`。

### 4.3 用 `WarmPoolBroker` 包装成共享温池服务

把你的 `MyCloudSandboxProvider` 套上 `WarmPoolBroker`，立刻获得**按镜像预热温池、HTTP 503 背压、孤儿租约自动回收（Lease Reaper）和 Prometheus `/metrics`**，并且所有接收 `sandbox_provider` 注入的环境与 `harness` 都能通过 `+lego_rl.sandbox.provider=warm_pool` 直接复用：

```python
# serve_warm_pool.py
import os
import uvicorn
from lego_rl.sandbox import WarmPoolBroker
from my_infra.custom_sandbox import MyCloudSandboxProvider

backend = MyCloudSandboxProvider(api_base="http://my-sandbox-api", api_token=os.environ["SANDBOX_API_TOKEN"])
broker = WarmPoolBroker(
    backend,
    max_active_sandboxes=512,
    warm_pool_targets={"python:3.12-slim": 32},
    reaper_interval_s=5.0,
)

if __name__ == "__main__":
    uvicorn.run(broker.app, host="0.0.0.0", port=8090)
```
训练侧直接配置：
```bash
+lego_rl.sandbox.provider=warm_pool \
+lego_rl.sandbox.endpoint=http://warm-pool-broker:8090 \
+lego_rl.sandbox.timeout_s=60.0
```

> **进阶：用 Go / Rust 实现高性能 WarmPool Broker**：只需实现 [`src/lego_rl/sandbox/warm_pool.py`](../../src/lego_rl/sandbox/warm_pool.py) 中定义的 8 个 REST 接口（`POST /v1/sandboxes/acquire`、`POST /v1/sandboxes/{id}/exec`、`PUT /v1/sandboxes/{id}/files`、`GET /v1/sandboxes/{id}/files?remote_path=...`、`DELETE /v1/sandboxes/{id}?dirty=true`、`POST /v1/prefetch`、`GET /v1/health`、`GET /metrics`），`WarmPoolSandboxProvider` 即可无缝切换，训练侧零改动。
>
> **无状态单文件判题捷径（`StatelessCodePoolProvider.run_code`）**：如果你的 Verifier 只需向 SandboxFusion 发送一次无状态代码执行请求（不需要多轮跨 `exec` 保留磁盘变更），可直接调用 `await code_pool.run_code(code, language="python", timeout_s=10.0, stdin="...", files={"helper.py": b"..."})`（20–200ms 延迟）。注意：通过 SPI `exec()` 调用 `StatelessCodePoolProvider` 时，每次 `/run_code` 均在独立临时环境中运行，**前一次 `exec()` 在远端磁盘上产生的文件变更不会跨 `exec()` 持久化**（仅 `upload_bytes()` 暂存的文件会随每次请求发送）。

---

## 5. 接入你自己的打分 / Judge 服务（NeMo-Gym 风格零束缚 `Verifier`）

`lego_rl.env` 只定义统一的 `VerifyContext(task, summary, state, sandbox_provider, sandbox_handle)` 与单方法 `Verifier.verify(ctx) -> RewardResult`（或任意普通 `def` / `async def` 函数），把打分策略 100% 交给具体任务。

### 5.1 异步 `LLMJudgeVerifier` 示例（外部 API 或本地 GPU SGLang/vLLM）

可直接使用或按业务提示词定制 [`examples/verifiers/llm_judge.py`](../../examples/verifiers/llm_judge.py)：

```python
from examples.verifiers.llm_judge import LLMJudgeVerifier

# 指向本地单卡 SGLang/vLLM 服务（注意 base_url 需包含 /v1）
judge = LLMJudgeVerifier(
    model="/mdata/llm/models/Qwen3.5-2B",
    api_key="EMPTY",
    base_url="http://127.0.0.1:30000/v1",
    rubric="Score 1.0 (passed=true) if final answer matches reference, else 0.0.",
    temperature=0.0,
    max_tokens=1024,
    score_min=0.0,            # 自动将模型输出的 score 裁剪至 [score_min, score_max]
    score_max=1.0,
    pass_threshold=0.5,       # 若 Judge JSON 未返回布尔 passed，则按 score >= pass_threshold 判定 success
    max_concurrency=32,       # 异步信号量并发上限，避免打爆 Judge 服务
)
```

> **避坑**：HTTP 超时会自动返回 `VerifyStatus.TIMEOUT`；4xx/5xx、无法解析 JSON（自动剥离 `<think>...</think>` CoT 块后解析）或非有限数值（`NaN`/`Inf`/布尔值）均返回 `VerifyStatus.INFRA_ERROR`，绝不会误标为 0 分或满分。

### 5.2 规则门控 + Judge 自由组合（原生 Python 函数）

用最直观的 Python `if` 把低成本格式/编译检查放在前面，不通过直接短路返回 `0.0`，省去大量 Judge 调用开销：

```python
from lego_rl.env import RewardResult, VerifyContext, VerifyStatus


async def gated_judge_verifier(ctx: VerifyContext) -> RewardResult:
    if "ANSWER:" not in ctx.summary.final_text:
        return RewardResult(reward=0.0, success=False, components={"format": 0.0, "judge": 0.0})

    j_res = await judge.verify(ctx)
    if j_res.status != VerifyStatus.OK:
        return j_res  # 透传 INFRA_ERROR / TIMEOUT 以便框架重试隔离

    return RewardResult(
        reward=0.2 + 0.8 * j_res.reward,
        success=j_res.success,
        components={"format": 1.0, "judge": j_res.reward},
    )
```

### 5.3 调用你自己的内部打分微服务（自定义 `Verifier`）

```python
import httpx
from lego_rl.env import RewardResult, Verifier, VerifyContext, VerifyStatus


class InternalGraderVerifier(Verifier):
    def __init__(self, endpoint: str, timeout_s: float = 30.0) -> None:
        self._endpoint = endpoint
        self._client = httpx.AsyncClient(timeout=timeout_s)

    async def verify(self, ctx: VerifyContext) -> RewardResult:
        try:
            resp = await self._client.post(
                self._endpoint,
                json={"task_id": ctx.task.task_id, "response": ctx.summary.final_text},
            )
            if resp.status_code >= 500:
                return RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR, diagnostics={"http": resp.status_code})
            resp.raise_for_status()
            data = resp.json()
            return RewardResult(
                reward=float(data["score"]),
                success=bool(data.get("passed", data["score"] > 0.5)),
                components=dict(data.get("components") or {}),
                status=VerifyStatus.OK,
            )
        except httpx.TimeoutException as exc:
            return RewardResult(reward=0.0, status=VerifyStatus.TIMEOUT, diagnostics={"error": str(exc)})
        except httpx.HTTPError as exc:
            return RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR, diagnostics={"error": str(exc)})
```
