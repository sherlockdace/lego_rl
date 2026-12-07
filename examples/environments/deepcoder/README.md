# `deepcoder` — `Qwen3-4B-Instruct-2507` + DeepCoder/LiveCodeBench + `verl` Score Centering

面向强代码能力模型 **`Qwen/Qwen3-4B-Instruct-2507`** 的端到端竞赛编程 RL 示例：

- **为什么选这个组合**：`Qwen/Qwen3-4B-Instruct-2507` 在 LiveCodeBench v6 上基线约 **35.1%**（同尺寸 Thinking 版 55.2%），处于 GRPO 组内方差最健康的黄金难度区间，避免 MBPP/HumanEval 饱和无梯度。
- **数据集**：来自 HuggingFace [`agentica-org/DeepCoder-Preview-Dataset`](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset)
  - 训练集 `data/train.parquet`：`taco` + `primeintellect` + `lcbv5[train]`（约 24K 清洗题，每题上限 16 个用例加速训练）
  - 验证集 `data/val.parquet`：`lcbv5[test]`（LiveCodeBench v5 独立测试集）
- **职责边界**：所有 RL 训练算法（GRPO + 原生 **Score Centering** + FSDP2 + vLLM）均运行在**上游 `verl`** 中；本目录只负责数据准备、沙箱判题环境与启动参数模板。

---

## 3 步开跑

### 1. 纯 CPU 单测（无需 GPU / 联网）

```bash
uv run pytest examples/environments/deepcoder/test_env.py -v
```

### 2. 导出真实的 DeepCoder 训练/验证 Parquet

```bash
uv run --with datasets --with pyarrow python examples/environments/deepcoder/prepare_data.py

# 若只想快速实验，可先只导出 taco + lcbv5（约 8K 题）：
uv run --with datasets --with pyarrow python examples/environments/deepcoder/prepare_data.py \
  --train-subsets taco lcbv5
```

### 3. 启动上游 `verl` V1 Score Centering 训练

```bash
# 开发机快速联调（local 子进程沙箱）
bash examples/environments/deepcoder/train.sh

# 正式 GPU 集群训练（强烈建议切到 SandboxFusion code_pool 沙箱，环境代码零修改）
SANDBOX_PROVIDER=code_pool \
SANDBOX_ENDPOINT=http://127.0.0.1:8080 \
N_GPUS=4 \
bash examples/environments/deepcoder/train.sh
```
