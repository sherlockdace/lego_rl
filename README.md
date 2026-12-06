# lego-rl

English | [简体中文](README_CN.md)

> **Composable Environment, Verifier & Large-Scale Sandbox Bridge for Modern `verl` RL Training.**

`lego-rl` is an architecture and Python package designed to cleanly fuse **completely decoupled RL environments and large-scale execution sandboxes** with the **latest `verl` training runtime**—without forking `verl` or sacrificing Token-In-Token-Out (TITO) fidelity and advanced off-policy algorithm support (such as `StableReinforce`, Rollout IS/RS, MoE Router Replay, and extra/probe sampling).

> **Project Status**: Architecture & Research Phase. Core system specifications are finalized in [`docs/`](docs/); implementation will follow the phased roadmap in [`docs/06-verl-integration-and-roadmap.md`](docs/06-verl-integration-and-roadmap.md).

---

## Why `lego-rl`?

Scaling agentic Reinforcement Learning (coding, terminal use, multi-turn tool execution) on top of `verl` exposes four fundamental tensions:

1. **Decoupled Environments vs. Sampling Fidelity**: Pure proxy frameworks (e.g., routing LLM inference through an external environment Model Server) decouple environments well, but break native `verl` TITO inference, add heavy HTTP serialization overhead, and lose sampling-time metadata.
2. **Algorithmic Provenance (`StableReinforce`, IS/RS, Router Replay)**: Modern asynchronous/off-policy RL algorithms require exact `rollout_logprobs`, truncated `sampling_logprobs`, per-turn `policy_version`, `sequence_id`-keyed stability tensors, or extra baseline rollouts—none of which should pollute environment code or OOM the central controller.
3. **Sandbox Scaling Without Vendor Lock-In**: Frameworks like **Harbor** excel for rapid iteration and Terminal-Bench compatibility, while multi-thousand-concurrency self-hosted training requires tiered execution (stateless code pools + isolated K8s WarmPools with gVisor/Kata and lease reaping).
4. **Focused Complexity**: Instead of rebuilding a full-stack custom training cluster (like Microsoft MAI-2's `Rocket`) or a multi-tenant hosted platform (like Thinking Machines' `Tinker`), `lego-rl` absorbs their best abstractions while staying laser-focused on **bridging environments and `verl`**.

---

## Core Architecture: Three-Plane Separation

```mermaid
flowchart TB
    subgraph VERL["verl V1 Runtime (Upstream, Unmodified)"]
        Trainer["RL Trainer V1 (PPO / GRPO / StableReinforce)"]
        TQ["TransferQueue (tq_schema)"]
        LLM["LLMServerClient (vLLM / SGLang)"]
        Loader["StreamingDataLoader"]
    end

    subgraph BRIDGE["lego-rl Bridge & Provenance Plane"]
        Adapter["LegoAgentLoopManager\n(verl agent_loop_manager_class)"]
        Coord["GroupRolloutCoordinator (EnvGroupBuilder + Straggler Control)"]
        Policy["PolicySamplingClient (TITO + Provenance Capture)"]
        Packer["TrajectoryPacker (Mask Align + SubTrajectory Split)"]
        ProvStore[("ProvenanceStore Sidecar\n(sequence_id + TTL)")]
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
    Policy -->|"Heavy tensors -> sequence_id"| ProvStore
    Coord --> EnvLocal
    Coord --> EnvSrv
    EnvSrv --> Harbor & CodePool & K8sPool
    Coord --> Packer --> TQ --> Trainer
    Trainer -.->|"Hydrate by sequence_id"| ProvStore
```

### Key Design Highlights

- **Zero-Dependency Environment Layer (`lego_rl.env`)**: Inspired by **NeMo-Gym** (`ResourcesServer` + `/verify`) and **Tinker Cookbook** (`Env` / `EnvGroupBuilder`). Zero `verl` or `torch` dependencies—supports both in-process async environments and remote HTTP/gRPC Env Servers. Write once; run locally for unit tests, offline evals, and large-scale RL training.
- **Tiered Sampling Provenance (`lego_rl.provenance`)**: Keeps sampling control on the `verl` side. Lightweight per-token scalars (`rollout_logprobs`, `sampling_logprobs`, `token_policy_versions`) flow inline; heavy multi-dim tensors (`StableReinforce` stability info, top-k distributions, MoE routing buffers) live in a TTL-managed sidecar `ProvenanceStore` referenced by `sequence_id` and hydrated directly inside the loss worker.
- **Safe Multi-Turn & Extra Sampling (`lego_rl.bridge`)**: Enforces strict TITO alignment, automatic `SubTrajectory` splitting on context compaction, `TrajectoryGroup` modeling for extra/probe rollouts, group straggler timeouts, and strict **`INFRA_ERROR` isolation** (infrastructure failures are never turned into `reward = 0.0`).
- **Pluggable Sandbox Management (`lego_rl.sandbox`)**: Defines a 5-primitive `SandboxProvider` SPI. Ships with **Harbor** as the Stage 1 default for rapid onboarding and Terminal-Bench compatibility, while allowing seamless migration to stateless code pools and physically isolated **K8s WarmPool Brokers** at 2,000–20,000+ concurrency with zero changes to environment code.
- **Zero-Fork `verl` V1 Adapter (`lego_rl.adapters.verl`)**: Confines all `verl` imports to a single thin adapter package plugging `LegoAgentLoopManager` into `verl` V1 via `agent_loop_manager_class` and publishing directly to `TransferQueue` (`tq_schema`)—a single unified path covering simple tasks, full group orchestration, external black-box harnesses, partial-group fallback, and extra sampling.

---

## Documentation

| Document | Description |
| :--- | :--- |
| [`docs/01-research-and-landscape.md`](docs/01-research-and-landscape.md) | Research synthesis (`verl`, `uni-agent`, `NeMo-Gym`, `Tinker`, `MAI-2 Rocket`, `Harbor`), hypothesis validation, and Borrow-vs-Skip boundaries |
| [`docs/02-system-architecture.md`](docs/02-system-architecture.md) | Three-plane architecture, end-to-end sequence flow, package dependency rules, straggler control, and `infra_error` isolation |
| [`docs/03-environment-and-reward-protocol.md`](docs/03-environment-and-reward-protocol.md) | Decoupled `Environment`, `EnvGroupBuilder`, `Remote Env Server` protocol, and composable `Verifier` / reward design |
| [`docs/04-sampling-provenance-and-algorithms.md`](docs/04-sampling-provenance-and-algorithms.md) | `StableReinforce`, extra sampling, `ProvenanceStore(sequence_id)`, TITO alignment, and context compaction splitting |
| [`docs/05-sandbox-management.md`](docs/05-sandbox-management.md) | Tiered execution model, Harbor evaluation & adapter design, `SandboxProvider` SPI, and large-scale K8s WarmPool governance |
| [`docs/06-verl-integration-and-roadmap.md`](docs/06-verl-integration-and-roadmap.md) | New `verl` integration hooks, optional external harness proxy, configuration model, and Phase 0–3 roadmap |
| [`AGENTS.md`](AGENTS.md) | Engineering invariants, dependency red lines, and workflow rules for contributors and AI agents |

---

## Roadmap

- **Phase 0 — Pure-CPU Contracts & Core Bridge**: `lego_rl.env`, `lego_rl.provenance`, `lego_rl.bridge`, mock policy/env tests, and import-boundary checks.
- **Phase 1 — `verl` V1 Adapter & Harbor Integration**: `LegoAgentLoopManager` (`TransferQueue`/`tq_schema`), `VerlPolicyClient` (TITO), `HarborSandboxProvider`, local Harness Proxy, and end-to-end GRPO training on Terminal-Bench / Docker / Modal.
- **Phase 2 — `StableReinforce`, Extra Sampling & Bounded Async**: `RayObjectStoreProvenanceStore` / `TransferQueue` sidecar with TTL GC, loss hydration hooks, baseline probe rollouts, and staleness bounds.
- **Phase 3 — Production-Scale Sandbox Fleet**: Tier-1 code pool integration, dedicated K8s WarmPool Broker (gVisor/Kata, default-deny egress, lease reaper, Prometheus telemetry), and optional external harness proxy.
