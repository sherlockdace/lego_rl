# `terminal_bench` — Harbor / Terminal-Bench 2.0 RL Environment

基于 `lego_rl.sandbox.SandboxEnvironment` 与 **Post-Rollout Test Injection（结束后注入隐藏测试）** 组装的官方 **Harbor / Terminal-Bench 2.0** 格式环境示例。

## 沙箱租期

`HarborTaskAdapter` 默认把 1800 秒写入任务的 `sandbox_spec.lease_ttl_s`，覆盖示例中的准备、交互和判分时间。沙箱操作不会延长租期。需要更长时间时，可用 `HarborTaskAdapter.load_dataset(path, lease_ttl_s=3600)`。已导出的数据保留原租期，请重新导出或更新该字段。

## 核心特性

1. **完整兼容官方 Harbor 任务目录规范（`HarborTaskAdapter`）**：
   - 解析 `instruction.md`、`task.toml`（`[task].name`、`[environment]`、`[verifier].timeout_sec`、`[agent].timeout_sec`）及容量字符串（如 `memory = "4G"`、`storage = "10G"`）；
   - 原生支持 `environment/Dockerfile` 构建上下文目录（映射至 `SandboxSpec.environment_dir` 与 `workdir`），无需预先手工推送镜像；
   - **防 Parquet 膨胀（大夹具懒加载）**：`tests/` 总大小 `<= 256 KiB`（`inline_tests_max_bytes`）时以 base64 内联（保留二进制夹具无损），超过阈值时自动只记录 `tests_dir` 磁盘路径在 `verify()` 时按需加载，并校验符号链接不越出任务根目录；
   - 支持自动发现单任务目录、1 层任务集目录与 `~/.cache/harbor/tasks/<hash>/<task>/` 2 层缓存目录，并提供确定性随机打乱 `shuffle_tasks(seed=...)` 与固定种子留出验证集 `hold_out_eval_tasks(num_eval_tasks=..., seed=0)`。
2. **防作弊 Post-Rollout 判分与官方奖励文件读取（`make_post_rollout_test_verifier`）**：
   - `step()` 阶段沙箱内**不存在**任何隐藏测试文件；
   - `verify()` 注入测试前，先强制执行 `rm -rf /tests /logs/verifier/reward.txt /logs/verifier/reward.json`，**彻底清除模型在 `step()` 阶段可能伪造的满分文件或符号链接陷阱**；
   - 自动为 `.sh` 脚本赋可执行权限，并对未显式声明 `WORKDIR` 的镜像做 `PWD != /` 保护（防止部分 Harbor `test.sh` 检测到 `PWD=/` 早退）；
   - 严格按 Harbor 规范优先解析 `/logs/verifier/reward.txt`（支持 `[0, 1]` 连续部分分，解决 `test.sh` 写 `0.0` 但 `exit 0` 的误判问题）与 `/logs/verifier/reward.json`（自动提取数值指标写入 `RewardResult.components`），未产出奖励文件时默认回退 `exit_code == 0`（或设 `strict_reward_file: true` 强制要求奖励文件）。
3. **无采样偏置重试与冷启动限流（[`configs/verl_grpo.yaml`](configs/verl_grpo.yaml)）**：
   - `lego_rl.sandbox.max_concurrent_acquires: 16` 限制瞬时容器冷启动/构建并发峰值；
   - `lego_rl.rollout.retry_after_first_turn: false` 仅对首轮采样前的镜像拉取/启动抖动无偏重试，对模型行动后引发的容器崩溃直接作为 `INFRA_ERROR` 剔除，配合 `min_group_size: 6` 消除 GRPO 组内正向 Selection Bias。

---

## 目录结构

```text
examples/environments/terminal_bench/
├── README.md                  # 本文档
├── env.py                     # HarborTaskAdapter + Post-Rollout Verifier + HarborTaskEnvironment
├── configs/
│   ├── env_defaults.yaml      # 默认阈值、测试命令与懒加载字节上限（PyYAML 加载）
│   └── verl_grpo.yaml         # verl V1 GRPO + Harbor 沙箱参考训练配置
└── test_env.py                # 纯 CPU 单元测试（含 reward.txt/json、防刷分清理、大夹具懒加载与缓存发现）
```

---

## 快速上手

### 1. 纯 CPU 单元测试（零 Docker 依赖）

```bash
uv run pytest examples/environments/terminal_bench/test_env.py -v
```

### 2. 下载 Harbor 数据集并导出 `verl` V1 Parquet（含确定性 Train / Val 切分）

```bash
# 1) 安装 Harbor 与 Parquet 导出依赖，下载 Terminal-Bench 2.0 到 ~/.cache/harbor/tasks/
uv sync --extra harbor
uvx harbor datasets download terminal-bench@2.0 -o ~/.cache/harbor/tasks/terminal-bench-2.0
```

使用内置 `HarborTaskAdapter` 导出 `data/train.parquet` 与 `data/val.parquet`（注意将 `uid` 中的 `_` 和 `/` 统一替换为 `-` 以满足 `verl` V1 `tq_schema.uid_of()` 约束）：

```python
from pathlib import Path
import re
import pyarrow as pa
import pyarrow.parquet as pq
from examples.environments.terminal_bench.env import HarborTaskAdapter

tasks = HarborTaskAdapter.load_dataset("terminal-bench-2.0")
train_tasks, val_tasks = HarborTaskAdapter.hold_out_eval_tasks(tasks, num_eval_tasks=15, seed=0)
train_tasks = HarborTaskAdapter.shuffle_tasks(train_tasks, seed=42)


def to_verl_rows(items):
    rows = []
    for idx, t in enumerate(items):
        safe_uid = re.sub(r"[^A-Za-z0-9-]+", "-", f"tb-{t.task_id}-{idx}").strip("-")
        rows.append(
            {
                "uid": safe_uid,
                "data_source": t.domain,
                "prompt": t.prompt,
                "reward_model": {"style": "rule", "ground_truth": t.ground_truth},
                "extra_info": {
                    "task_id": safe_uid,
                    "domain": t.domain,
                    "sandbox_spec": t.sandbox_spec,
                    **t.metadata,
                },
            }
        )
    return rows


Path("data").mkdir(exist_ok=True)
pq.write_table(pa.Table.from_pylist(to_verl_rows(train_tasks)), "data/train.parquet")
pq.write_table(pa.Table.from_pylist(to_verl_rows(val_tasks)), "data/val.parquet")
```

### 3. 训练前静态预检与启动 `verl` V1 训练

```bash
# 1 秒校验 Parquet 列结构、uid 合法性与配置开关（本地无 Docker 时可加 --dry-run-reset 0）
uv run lego-rl check-data data/train.parquet data/val.parquet \
  --config examples/environments/terminal_bench/configs/verl_grpo.yaml \
  --dry-run-reset 0
```

随后将 [`configs/verl_grpo.yaml`](configs/verl_grpo.yaml) 中的参数传给 `python -m verl.trainer.main_ppo`（本地 Docker 用 `+lego_rl.sandbox.backend=docker`，云端 Modal 用 `+lego_rl.sandbox.backend=modal`）即可开训。
