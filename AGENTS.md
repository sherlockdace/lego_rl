# AGENTS.md — Engineering Guidelines for `lego-rl`

This document defines the architectural invariants, package boundaries, and engineering workflow for AI coding agents and human contributors working in **`lego-rl`**.

---

## 1. Project Mission & Scope

**`lego-rl`** is an independent framework for agent environments, verifiers, sandboxes, and evaluation. Users can drive an environment directly or call `lego_rl.bridge.evaluate_from_config` without installing or importing a training adapter.

Keep environment and evaluation contracts independent of any trainer version. Runtime-specific batch schemas, tokenization, queue protocols, and framework configuration belong in optional adapters. Keep training algorithms and their configuration validation upstream. A new environment must be runnable and testable without a trainer.

- **In Scope**:
  - Framework-agnostic `Environment`, `EnvGroupBuilder`, `Verifier`, and `Remote Env Server` protocol (`lego_rl.env`).
  - Unified `SandboxProvider` SPI with pluggable backends: local subprocess, Harbor, stateless code pools, Kubernetes, and an optional WarmPool Broker for persistent backends (`lego_rl.sandbox`).
  - Algorithm-agnostic sampling provenance records, alignment schema, and lossless rollout data-channel passthrough (`lego_rl.provenance`).
  - Rollout orchestration, Token-In-Token-Out (TITO) trajectory packing, group straggler control, fault isolation, offline eval, and optional local harness proxy (`lego_rl.bridge`).
  - Optional, zero-fork data-plane adapter for the pinned `verl` V1 (`LegoAgentLoopManager` plugged via `agent_loop_manager_class` + `VerlPolicyClient` + `VerlContinuousTokenBuilder` + `VerlTrajectoryConverter` + default worker `factory`, publishing directly to `TransferQueue`/`tq_schema`) (`lego_rl.adapters.verl`).
- **Out of Scope (Do Not Build)**:
  - **RL training algorithms, loss functions, advantage estimators, or IS/RS math** (PPO, GRPO, RLOO, StableReinforce, Score Centering, Rollout IS/RS, etc.). All training-side algorithms belong strictly in upstream `verl` (`core_algos.py`, `rollout_corr_helper.py`, `score_centering.py`)—`lego-rl` MUST NEVER implement `loss_hooks` or training loss/advantage calculations.
  - Custom distributed training engines (FSDP / Megatron-LM / weight sync live in `verl`).
  - Custom forks of vLLM or SGLang.
  - Redundant distributed sidecar object stores competing with `verl`'s `TransferQueue` for native `verl` rollout tensors (`routed_experts`, `rollout_topk_ids`, `rollout_topk_log_probs`, `rollout_support_complete`).
  - Multi-tenant SaaS training API platforms or bare-metal GPU cluster schedulers.

---

## 2. Architectural Design Docs (Source of Truth)

Before designing or implementing any component, read the corresponding design document in `docs/`:

0. [`docs/guides/quickstart-and-env-guide.md`](docs/guides/quickstart-and-env-guide.md) — Beginner quickstart, custom `Environment` / `Verifier` / `RemoteEnvServer` integration recipes, and `verl` V1 launch checklist.
1. [`docs/guides/custom-integration-guide.md`](docs/guides/custom-integration-guide.md) — Step-by-step cookbook for adapting custom `Environment`/`EnvGroupBuilder` (`custom_group`), non-Python remote HTTP services (5-endpoint REST spec), external CLI/SDK Agent Harnesses (`LocalHarnessProxy`, `SubprocessAgentHarness`), custom `SandboxProvider` SPI + `WarmPoolBroker`, and custom Judge/Verifier services.
2. [`docs/guides/configuration-reference.md`](docs/guides/configuration-reference.md) — Environment configuration and optional adapter input contracts, concurrency model, and Parquet schema.
3. [`docs/architecture/01-research-and-landscape.md`](docs/architecture/01-research-and-landscape.md) — Landscape analysis (`verl`, `uni-agent`, `NeMo-Gym`, `Tinker`, Google ADK, `Harbor`) & Borrow-vs-Skip boundaries.
4. [`docs/architecture/02-system-architecture.md`](docs/architecture/02-system-architecture.md) — Three-plane separation, end-to-end sequence flow, package layout, straggler control, and fault isolation.
5. [`docs/architecture/03-environment-and-reward-protocol.md`](docs/architecture/03-environment-and-reward-protocol.md) — `Environment`, `EnvGroupBuilder`, `Remote Env Server`, and composable `Verifier` contracts.
6. [`docs/architecture/04-sampling-provenance-and-algorithms.md`](docs/architecture/04-sampling-provenance-and-algorithms.md) — Lossless sampling provenance passthrough (`TurnSamplingRecord`, `TransferQueue` native tensor alignment, optional `ProvenanceStore`), TITO alignment, and Context Compaction splitting.
7. [`docs/architecture/05-sandbox-management.md`](docs/architecture/05-sandbox-management.md) — Tier 0/1/2 execution model, `SandboxProvider` SPI, Harbor integration, and large-scale K8s WarmPool / security governance.
8. [`docs/architecture/06-verl-integration-and-roadmap.md`](docs/architecture/06-verl-integration-and-roadmap.md) — Exact `verl` extension points, optional external harness proxy, and Phase 0–3 roadmap.

---

## 3. Non-Negotiable Architectural Red Lines

Every PR and implementation MUST uphold the following invariants:

1. **Strict Unidirectional Package Dependencies** (enforced by [`tests/test_import_boundaries.py`](tests/test_import_boundaries.py)):
   - `lego_rl.env` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, `numpy`, `lego_rl.sandbox`, `lego_rl.provenance`, `lego_rl.bridge`, or `lego_rl.adapters`.
   - `lego_rl.sandbox` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, `lego_rl.provenance`, `lego_rl.bridge`, or `lego_rl.adapters`.
   - `lego_rl.provenance` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, `lego_rl.bridge`, or `lego_rl.adapters`.
   - `lego_rl.bridge` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, or `lego_rl.adapters`; interact only via abstract protocols.
   - `lego_rl.adapters.verl` is the **only** package allowed to depend directly on `verl`, `torch`, or `ray` (via lazy/optional imports so pure-CPU tests run without GPU packages).
2. **Environment Zero-Awareness of Sampling & Algorithms**:
   - Never pass `token_ids`, `rollout_logprobs`, `sampling_logprobs`, `routed_experts`, or `policy_version` into `Environment` or `SandboxProvider`.
   - LLM sampling stays with the caller or bridge policy client. Only the optional verl adapter uses its `LLMServerClient` for TITO.
3. **Never Treat `INFRA_ERROR` as `reward = 0.0`**:
   - Sandbox OOMs, image pull failures, network timeouts, and verifier 5xx errors MUST be classified as `INFRA_ERROR`, retried according to policy, and excluded from gradient updates if still failing—never converted into a zero reward.
4. **Lossless Rollout Data Passthrough & No Algorithm Creep ("什么活归什么模块")**:
   - Keep strict module responsibility: `lego_rl` owns environment interaction, sandbox isolation, rollout orchestration, TITO alignment, and lossless data forwarding; **upstream `verl` owns all RL algorithms, advantage estimators, policy losses, Rollout IS/RS, and Score Centering**.
   - Never add algorithm-specific loss hooks, custom advantage estimators, or training-side math into `lego_rl`.
   - Native `verl` rollout tensors (`rollout_log_probs`, `routed_experts`, `rollout_topk_ids`, `rollout_topk_log_probs`, `rollout_support_complete`) MUST flow directly into `verl`'s zero-copy `TransferQueue` `TensorDict` in `verl`'s native aligned format. The optional `ProvenanceStore` sidecar (with explicit TTL and cleanup) is reserved strictly for non-`verl` or custom external blobs outside `TransferQueue`.
5. **Strict Token Alignment & Prefix Continuity**:
   - All `align="response"` tensors MUST match `len(response_ids)` exactly, with `response_mask == 0` protecting environment observation tokens.
   - Any context compaction or history rewrite that breaks token prefix continuity MUST split into a new `SubTrajectory` rather than concatenating mismatched prefixes.
6. **Sandbox Safety & Resource Hygiene**:
   - Every acquired sandbox MUST carry a finite `lease_ttl_s`, bounded stdout/stderr output limits, and idempotent `release()`.
   - Tier 2 untrusted code execution MUST default to `network_mode="none"` and run physically isolated from GPU training hosts in production.
7. **Event-Loop Hygiene, Heavy Verifier Isolation & Anti-Hacking Verification**:
   - The rollout scheduler (`lego_rl.bridge`) MUST remain pure non-blocking `asyncio` coroutines (no threads, multiprocessing pools, or blocking `time.sleep`).
   - Heavy CPU-bound or long-running verifiers (e.g., complex SymPy simplification, test compilation, heavy parsing) MUST be isolated out-of-process behind `RemoteEnvServer`, a sandbox, or a dedicated CPU verifier worker pool—never executed synchronously on the rollout event loop.
   - Hidden test files and `ground_truth` MUST NEVER be placed inside the rollout sandbox during `step()`. Enforce strict rollout-verifier separation via either **Post-Rollout Test Injection** (upload hidden tests only inside `verify()` after `step()` ends) or **Clean-Room Artifact Verification** (extract pure patch/artifact from the rollout sandbox, then verify inside a fresh clean sandbox/service).

---

## 4. Repository Structure

```text
lego_rl/
├── AGENTS.md                  # Agent & contributor rules (this file)
├── README.md                  # English overview
├── README_CN.md               # Chinese overview
├── pyproject.toml             # uv / Python >=3.12 project configuration
├── docs/                      # User guides (guides/) & architecture specs (architecture/)
├── examples/                  # Self-contained environments (environments/), verifiers (verifiers/), & recipes (recipes/)
├── tests/                     # Pure-CPU unit/contract tests + opt-in real-GPU smoke suite
└── src/
    └── lego_rl/
        ├── cli.py             # `uv run lego-rl check-data` environment dataset & config validator
        ├── env/               # Pure Environment, ToolEnvironment (@tool), EnvGroupBuilder, minimal Verifier, RemoteEnvServer
        ├── sandbox/           # SandboxProvider SPI, SandboxEnvironment, CleanRoomVerifier, Harbor, CodePool, WarmPool, K8s
        ├── provenance/        # TurnSamplingRecord, PluginTensorRegistry, optional ProvenanceStore
        ├── bridge/            # EpisodeRunner, GroupRolloutCoordinator, RolloutJsonlLogger, token_builder, packer, eval_runner, openai_client, harness_proxy, harness_runner
        └── adapters/
            └── verl/          # Thin, zero-fork verl V1 data-plane adapter (manager, tq_backend, llm_client, converter, factory)
```

---

## 5. Development & Contribution Workflow

- **Environment & Tooling (`uv`-Native Only)**:
  - Managed strictly with `uv` and `requires-python = ">=3.12"` (`.python-version = 3.12`) for the core. Use Python 3.12 for the optional `verl` extra. Its dependencies are skipped on Python 3.13+.
  - Always use native `uv` commands for dependency management and execution: `uv add <pkg>`, `uv add --optional <extra> <pkg>`, `uv sync`, `uv sync --extra <extra>`, `uv run -m <module>`, `uv run pytest`. Avoid `pip install` or `uv pip install` unless strictly unavoidable for external tooling.
  - Keep base dependencies minimal; put heavy integrations (`harbor`, `verl`, `k8s`) under `[project.optional-dependencies]`.
- **Upstream `verl` Collaboration Strategy (No Git Submodules)**:
  - Do NOT add `verl` as a `git submodule` inside `lego_rl`.
  - **Default (Level 0)**: Pin the optional `verl` extra by full upstream commit in `pyproject.toml` and lock it with its matching TransferQueue version in `uv.lock`. On upgrade, verify V1 extension points, queue schema, CPU contracts, and the opt-in GPU suite where available. Keep standalone execution independent of the pin.
  - **Local Patching (Level 1)**: Keep a sibling clone at `../verl` (backed by a private mirror repo or public fork with `upstream` pointing to `verl-project/verl`). For local co-development, temporarily point `[tool.uv.sources]` at `../verl` (`editable = true`) or `uv add --editable ../verl`, and lock published patches by commit `rev` in `pyproject.toml`. Keep any `verl` patches minimal and periodically rebase onto `upstream/main`.
- **Language Stack Boundary**:
  - Keep all `lego_rl` orchestration, scheduling, provenance, and adapter layers in pure Python (`asyncio` + FastAPI/httpx/Pydantic/NumPy + Ray horizontal scaling; optional event-loop/JSON accelerators like `uvloop` or `orjson`/`msgspec` may be used by host runtimes without hard-requiring C/Rust extensions). Do not introduce Rust/PyO3 bindings into the core scheduling loop.
  - Only the standalone Phase 3 Sandbox WarmPool Broker / K8s controller (outside the `SandboxProvider` RPC boundary) is a candidate for Go or Rust.
- **Git Branching**:
  - Before editing any files for a new task, create and switch to a dedicated branch from `main` (e.g., `git switch -c feat/add-verifier main`). Never reuse another task's branch.
  - Use a descriptive branch name with the prefix `feat/`, `fix/`, `refactor/`, `docs/`, or `chore/`.
  - Keep all changes, tests, and commits for the task on its branch. Never develop or commit directly on `main`.
- **Testing & Verification**:
  - **Pure-CPU Contract & Unit Suite**: `lego_rl.env`, `lego_rl.sandbox`, `lego_rl.provenance`, `lego_rl.bridge`, and `lego_rl.adapters.verl` (via lazy third-party imports) MUST remain 100% unit-testable on pure CPU without `verl`, `torch`, or GPUs installed (`uv run pytest`).
  - Maintain contract tests verifying: (a) AST import boundary isolation (`tests/test_import_boundaries.py`), (b) TITO prefix continuity & truncation slicing, (c) `infra_error` exclusion from training batches, and (d) `ProvenanceStore` TTL cleanup.
  - **Real-GPU Smoke Suite** (`tests/test_gpu_verl_e2e.py`, skipped by default): Run on a GPU host with `verl` and SGLang/vLLM installed via:
    ```bash
    LEGO_RL_RUN_GPU_TESTS=1 \
    LEGO_RL_GPU_MODEL_PATH=/path/to/model \
    uv run pytest tests/test_gpu_verl_e2e.py -v -s
    ```
    Optional knobs: `LEGO_RL_GPU_N_GPUS`, `LEGO_RL_GPU_TRAINER_MODE` (`sync` | `separate_async`), `LEGO_RL_GPU_ACTOR_GPUS`, `LEGO_RL_GPU_ROLLOUT_GPUS`, `LEGO_RL_GPU_TRAIN_BATCH_SIZE`, `LEGO_RL_GPU_ROLLOUT_NAME`, `LEGO_RL_GPU_TOOL_PARSER`, `LEGO_RL_GPU_TIMEOUT_S`.
- **Documentation Sync**:
  - Any change to core protocols (`Environment`, `SandboxProvider`, `TurnSamplingRecord`, `ProvenanceRef`, or `verl` adapter contracts) MUST update the corresponding specification in `docs/` in the same branch/PR.
