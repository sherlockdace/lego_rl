# lego-rl

English | [简体中文](README_CN.md)

> **Composable Environment, Verifier & Large-Scale Sandbox Bridge for Modern `verl` RL Training.**

`lego-rl` is a lightweight, composable integration layer designed to cleanly fuse **completely decoupled RL environments and large-scale execution sandboxes** with the **latest `verl` training runtime**—without forking `verl`, duplicating RL training algorithms, or sacrificing Token-In-Token-Out (TITO) fidelity.

> **Project Status**: Phases 0–3 are fully implemented and verified by a fast pure-CPU unit/contract suite (`uv run pytest`, <7s) plus an opt-in **real-GPU smoke suite** ([`tests/test_gpu_verl_e2e.py`](tests/test_gpu_verl_e2e.py): live SGLang `EvalRunner` + SSE `LocalHarnessProxy` + `LLMJudgeVerifier`, and multi-domain `verl` V1 `separate_async` GRPO + `TransferQueue`). New users should start with [`docs/guides/quickstart-and-env-guide.md`](docs/guides/quickstart-and-env-guide.md) *(docs in Chinese)*.

---

## Quick Start

```bash
git clone https://github.com/sherlockdace/lego_rl.git
cd lego_rl

# 1. Install core dependencies (Python >= 3.12, uv-native, zero torch/verl/ray required)
uv sync

# 2. Run the full pure-CPU unit & contract test suite
uv run pytest -v

# 3. Validate a dataset + verl/lego_rl config + live env.reset() dry-run before GPU launch
uv run lego-rl check-data examples/environments/python_bugfix/data/example.jsonl \
  --config examples/environments/python_bugfix/configs/verl_grpo.yaml

# 4. Install optional extras as needed
uv sync --extra harbor   # Harbor / Docker / Modal sandbox integration
uv sync --extra k8s      # Kubernetes Pod / gVisor / Kata sandbox integration
uv sync --extra verl     # Upstream verl V1 training runtime integration
```

- **1. 5-Minute Onboarding & Quickstart**: [`docs/guides/quickstart-and-env-guide.md`](docs/guides/quickstart-and-env-guide.md)
- **2. Adapting Your Own Env, Harness, Service & Sandbox**: [`docs/guides/custom-integration-guide.md`](docs/guides/custom-integration-guide.md)
- **3. Configuration & Concepts Reference**: [`docs/guides/configuration-reference.md`](docs/guides/configuration-reference.md)
- **Examples Catalog (Environments, Verifiers & Recipes)**: [`examples/README.md`](examples/README.md) ([`calculator_math`](examples/environments/calculator_math/), [`deepcoder`](examples/environments/deepcoder/), [`python_bugfix`](examples/environments/python_bugfix/), [`terminal_bench`](examples/environments/terminal_bench/), [`harness_coding`](examples/environments/harness_coding/))
- **Multi-Domain Offline API Eval Recipe**: [`examples/recipes/eval_openai_api.py`](examples/recipes/eval_openai_api.py)
- **`verl` V1 Multi-Domain Training Recipe**: [`examples/recipes/verl_v1_grpo_multi_domain.yaml`](examples/recipes/verl_v1_grpo_multi_domain.yaml)
- **Production K8s Sandbox `NetworkPolicy` & `gVisor` Manifest**: [`examples/recipes/k8s_sandbox_network_policy.yaml`](examples/recipes/k8s_sandbox_network_policy.yaml)

---

## Why `lego-rl`?

Scaling agentic Reinforcement Learning (coding, terminal use, multi-turn tool execution) on top of `verl` exposes four fundamental tensions:

1. **Decoupled Environments vs. Sampling Fidelity**: Pure proxy frameworks (e.g., routing LLM inference through an external environment Model Server) decouple environments well, but break native `verl` TITO inference, add heavy HTTP serialization overhead, and lose sampling-time metadata.
2. **Lossless Rollout Metadata Passthrough (Zero Algorithm Creep)**: Modern `verl` training algorithms (Rollout IS/RS, Score Centering, MoE Router Replay, async staleness control) require exact `rollout_log_probs`, `routed_experts`, top-k sampler heads, and per-turn `global_steps`. `lego-rl` keeps all RL loss/advantage math strictly in `verl`, acting purely as a lossless aligned data channel into `TransferQueue` without polluting environment code.
3. **Sandbox Scaling Without Vendor Lock-In**: Frameworks like **Harbor** excel for rapid iteration and Terminal-Bench compatibility, while multi-thousand-concurrency self-hosted training requires tiered execution (stateless code pools + isolated K8s WarmPools with gVisor/Kata and lease reaping).
4. **Focused Complexity**: Instead of rebuilding a full-stack custom training cluster (like Microsoft MAI-2's `Rocket`) or a multi-tenant hosted platform (like Thinking Machines' `Tinker`), `lego-rl` absorbs their best abstractions while staying laser-focused on **bridging environments and `verl`**.

---

## Core Architecture: Three-Plane Separation

```mermaid
flowchart TB
    subgraph VERL["verl V1 Runtime (Upstream, Unmodified)"]
        Trainer["RL Trainer V1 (All RL Algos: PPO / GRPO / IS / Score Centering)"]
        TQ["TransferQueue (tq_schema)"]
        LLM["LLMServerClient (vLLM / SGLang)"]
        Loader["StreamingDataLoader"]
    end

    subgraph BRIDGE["lego-rl Bridge & Provenance Plane"]
        Adapter["LegoAgentLoopManager\n(verl agent_loop_manager_class)"]
        Coord["GroupRolloutCoordinator (EnvGroupBuilder + Straggler Control)"]
        Policy["AbstractPolicyClient / VerlPolicyClient\n(TITO + Metadata Passthrough)"]
        Packer["TrajectoryPacker (Mask Align + SubTrajectory Split)"]
    end

    subgraph ENV["lego-rl Environment Plane (Zero verl/torch Deps)"]
        EnvLocal["In-Process Async Env"]
        EnvSrv["Remote Env Server\n(Session State + Tools + Verifier)"]
    end

    subgraph SANDBOX["Sandbox Execution Plane (SandboxProvider SPI)"]
        Harbor["Harbor Provider\n(Docker / Modal / Daytona)"]
        CodePool["Tier-1 Code Pool\n(SandboxFusion)"]
        K8sPool["Tier-2 K8s WarmPool\n(Broker + gVisor/Kata)"]
    end

    Loader --> Adapter --> Coord
    Coord --> Policy <-->|"TITO generate()"| LLM
    Coord --> EnvLocal
    Coord --> EnvSrv
    EnvSrv --> Harbor & CodePool & K8sPool
    Coord --> Packer --> TQ --> Trainer
```

### Key Design Highlights

- **Zero-Dependency Environment Layer (`lego_rl.env`)**: Inspired by **NeMo-Gym** (`ResourcesServer` + `/verify`) and **Tinker Cookbook** (`Env` / `EnvGroupBuilder`). Zero `verl` or `torch` dependencies—supports both in-process async environments and remote HTTP REST Env Servers (`RemoteEnvServer`). Write once; run locally for unit tests, offline evals, and large-scale RL training.
- **Lossless Rollout Provenance Passthrough (`lego_rl.provenance`)**: Keeps sampling control on the `verl` side and all RL loss/advantage math inside `verl`. Aligns per-token scalars (`rollout_logprobs`, `sampling_logprobs`, `token_policy_versions`) and native `verl` tensors directly into `TransferQueue`, while keeping `Environment` 100% unaware of training internals.
- **Safe Multi-Turn & Extra Sampling (`lego_rl.bridge`)**: Enforces strict TITO alignment, automatic `SubTrajectory` splitting on context compaction, `TrajectoryGroup` modeling for extra/probe rollouts, group straggler timeouts, unbiased pre-first-turn retry control (`retry_after_first_turn`), non-blocking JSONL trajectory debugging (`RolloutJsonlLogger` / `lego_rl.debug`), and strict **`INFRA_ERROR` isolation** (infrastructure failures are never turned into `reward = 0.0`).
- **Pluggable Sandbox Management (`lego_rl.sandbox`)**: Defines a 5-primitive `SandboxProvider` SPI with host-credential scrubbing (`scrub_host_env=True`). Ships with **Harbor** (`harbor>=0.26`, `environment/Dockerfile` build contexts & `max_concurrent_acquires` cold-start throttling) for rapid Terminal-Bench 2.0 onboarding, while allowing seamless migration to stateless code pools and physically isolated **K8s WarmPool Brokers** (`gVisor`/`Kata` + default-deny `NetworkPolicy`) at 2,000–20,000+ concurrency with zero changes to environment code.
- **Zero-Fork `verl` V1 Adapter (`lego_rl.adapters.verl`)**: Confines all `verl` imports to a single thin adapter package plugging `LegoAgentLoopManager` into `verl` V1 via `agent_loop_manager_class` and publishing directly to `TransferQueue` (`tq_schema`)—a single unified path covering simple tasks, full group orchestration, external black-box harnesses, partial-group fallback, and extra sampling.

---

## Documentation

*(User guides and architecture specifications under `docs/` are written in Chinese.)*

| Document | Description |
| :--- | :--- |
| [`docs/guides/quickstart-and-env-guide.md`](docs/guides/quickstart-and-env-guide.md) | **1. Beginner Onboarding & Quickstart**: 5-minute pure-CPU setup, 4 integration patterns overview, and `verl` V1 launch basics |
| [`docs/guides/custom-integration-guide.md`](docs/guides/custom-integration-guide.md) | **2. Custom Env, Harness, Service & Sandbox Playbook**: Custom `Environment`/`EnvGroupBuilder` (`custom_group`), 5-endpoint REST spec for non-Python services, `LocalHarnessProxy` & `SubprocessAgentHarness` (CLI SSE), custom `SandboxProvider` SPI + `WarmPoolBroker`, and custom `Verifier`/Judge |
| [`docs/guides/configuration-reference.md`](docs/guides/configuration-reference.md) | **3. Configuration & Concepts Reference**: Complete parameter dictionary for `lego_rl.*` & `verl` V1 (GRPO+TIS / Megatron / Score Centering), concurrency model, and Parquet schema |
| [`docs/README.md`](docs/README.md) | **Full Documentation Index**: Complete catalog of user guides (`docs/guides/`) and architecture specs (`docs/architecture/01..06`) |
| [`AGENTS.md`](AGENTS.md) | Engineering invariants, dependency red lines, GPU E2E test execution, and workflow rules for contributors and AI agents |

---

## Roadmap

- **Phase 0 (Done) — Pure-CPU Contracts & Core Bridge**: `lego_rl.env`, `lego_rl.provenance`, `lego_rl.bridge`, mock policy/env tests, and import-boundary checks.
- **Phase 1 (Done) — `verl` V1 Adapter, Harbor & Offline Eval**: `LegoAgentLoopManager` (`TransferQueue`/`tq_schema`), `VerlPolicyClient` (TITO), `VerlContinuousTokenBuilder`, `HarborSandboxProvider`, `LocalHarnessProxy`, `EvalRunner`, and `OpenAIPolicyClient`.
- **Phase 2 (Done) — Native Multi-Turn Tensor Passthrough & Composable Mechanism Bricks**: Aligned passthrough of `verl` native `routed_experts` and multi-turn `rollout_topk_*` tensors into `TransferQueue` (zero algorithm code), `ToolEnvironment` (`@tool`), `SandboxEnvironment`, policy-free two-stage `CleanRoomVerifier`, and example `LLMJudgeVerifier`.
- **Phase 3 (Done) — Production-Scale Sandbox Fleet**: `StatelessCodePoolProvider` (SandboxFusion Tier-1), `WarmPoolBroker` / `WarmPoolSandboxProvider` (pre-warming, prefetch, backpressure, lease reaper, Prometheus `/metrics`), and hardened `K8sSandboxProvider` (gVisor/Kata + default-deny egress).
