# AGENTS.md — Engineering Guidelines for `lego-rl`

This file records durable engineering decisions for all agents and contributors. Keep task status, review findings, and temporary workarounds in the relevant issue or commit. Update this file when a project-wide decision changes.

---

## 1. Project Mission & Scope

**`lego-rl`** provides reusable agent environments for RL training and standalone evaluation. Both uses share task execution, sandboxing, and verification. Trainer adapters turn recorded interactions into the data each runtime needs. Users can drive an environment directly or call `lego_rl.bridge.evaluate_from_config` without installing or importing a training adapter.

### Design principles — 简洁但不简陋

- **Start from a real use case.** Identify the user-visible failure, integration difficulty, or measured bottleneck. Choose the smallest complete solution that handles errors, cancellation, and cleanup. A review comment is a hypothesis until checked.
- **Keep the common path short.** A new task should normally need a factory, its verification logic, and an explicit configuration. Keep task-specific prompts, reward rules, data conversion, and file layouts in the task package. Users should be able to add a task without editing the scheduler or a trainer adapter.
- **Give workflows equal standing.** A caller can drive an environment step by step, or an existing agent can own the loop through a Harness. Share lifecycle, failure, and scoring semantics. The Harness owns its model SDK, context, tools, and internal retries. The framework manages the attempt deadline and resources it owns. Consume explicit verification results and leave SDK-specific recovery to the Harness.
- **Distinguish a score from a training sample.** Accept verified scores in standalone evaluation even when the agent supplies its own model. Never invent model calls, tokens, or log probabilities. For training, preserve real sampling records and check usable primary trajectories after packing, before publishing a group. Probes and context splits cannot make up a missing primary.
- **Separate independent choices.** Task format, workflow, sandbox backend, runtime isolation, pooling, and trainer integration can vary independently. For example, loading a Harbor task does not require the Harbor backend. See [sandbox composition](docs/architecture/05-sandbox-management.md).
- **Prefer explicit configuration.** Several readable YAML recipes are fine. Add a setting when users need a meaningful choice. Keep defaults and precedence easy to trace, and share parsing between preflight and execution.
- **Refactor around responsibilities.** Extract a boundary when it isolates a dependency, removes competing implementations of a rule, or lets callers replace a component they actually use. Function length alone is a weak signal. Avoid speculative registries, base classes, wrappers, and new dependencies.

### Scope and ownership

- `env` defines environment, group builder, verifier, and remote session contracts. `sandbox` provides execution and isolation. `bridge` coordinates asynchronous rollouts, evaluation, Harness integration, and token alignment. `provenance` preserves sampling records.
- Every environment must run and be testable without a trainer. The optional `adapters.verl` integration targets a pinned upstream version without requiring a fork. Keep its worker configuration, tokenizer integration, batch schemas, `TensorDict`, and `TransferQueue` at that boundary. A different trainer can use its own formats and protocols.
- Training algorithms, loss hooks, advantage estimation, IS/RS math, score centering, training configuration validation, and distributed training engines belong upstream. Do not build inference engine forks, duplicate stores for native rollout tensors, multi-tenant training platforms, or GPU cluster schedulers here.

---

## 2. Design references

Read the relevant guide or design document before changing a component. Check it against current behavior and the invariants below. Resolve discrepancies in the same change so later agents can rely on the written contract.

- Start with the [quickstart](docs/guides/quickstart-and-env-guide.md), [custom integration guide](docs/guides/custom-integration-guide.md), or [configuration reference](docs/guides/configuration-reference.md).
- For design decisions, see [project boundaries](docs/architecture/01-research-and-landscape.md), [async execution and ownership](docs/architecture/02-system-architecture.md), and [environment and reward contracts](docs/architecture/03-environment-and-reward-protocol.md).
- For specialized changes, see [sampling provenance and alignment](docs/architecture/04-sampling-provenance-and-algorithms.md), [sandbox management](docs/architecture/05-sandbox-management.md), and [verl integration and upgrades](docs/architecture/06-verl-integration-and-roadmap.md).

---

## 3. Architectural invariants

1. **Strict Unidirectional Package Dependencies** (enforced by [`tests/test_import_boundaries.py`](tests/test_import_boundaries.py)):
   - `lego_rl.env` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, `numpy`, `lego_rl.sandbox`, `lego_rl.provenance`, `lego_rl.bridge`, or `lego_rl.adapters`.
   - `lego_rl.sandbox` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, `lego_rl.provenance`, `lego_rl.bridge`, or `lego_rl.adapters`.
   - `lego_rl.provenance` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, `lego_rl.bridge`, or `lego_rl.adapters`.
   - `lego_rl.bridge` MUST NOT import `verl`, `torch`, `ray`, `vllm`, `sglang`, or `lego_rl.adapters`. Use abstract protocols.
   - `lego_rl.adapters.verl` is the **only** package allowed to depend directly on `verl`, `torch`, or `ray` (via lazy/optional imports so pure-CPU tests run without GPU packages).
2. **Environment Zero-Awareness of Sampling & Algorithms**:
   - Never pass `token_ids`, `rollout_logprobs`, `sampling_logprobs`, `routed_experts`, or `policy_version` into `Environment` or `SandboxProvider`.
   - LLM sampling stays with the caller or bridge policy client. Only the optional verl adapter uses its `LLMServerClient` for TITO.
3. **Never Treat `INFRA_ERROR` as `reward = 0.0`**:
   - Classify sandbox OOMs, image pull failures, network timeouts, and verifier 5xx errors as `INFRA_ERROR`. Retry according to policy. Exclude missing scores from reward averages and training updates, and report failure counts separately.
   - Distinguish a task exhausting its own time budget from a dependency timing out. Preserve whether sampling has started across failures so a retry cannot silently replay actions against policy.
4. **Lossless Rollout Data Passthrough**:
   - Native `verl` rollout tensors (`rollout_log_probs`, `routed_experts`, `rollout_topk_ids`, `rollout_topk_log_probs`, `rollout_support_complete`) MUST flow directly into `verl`'s zero-copy `TransferQueue` `TensorDict` in `verl`'s native aligned format. The optional `ProvenanceStore` sidecar (with explicit TTL and cleanup) is reserved strictly for non-`verl` or custom external blobs outside `TransferQueue`.
5. **Strict Token Alignment & Prefix Continuity**:
   - All `align="response"` tensors MUST match `len(response_ids)` exactly, with `response_mask == 0` protecting environment observation tokens.
   - Start a new `SubTrajectory` whenever compaction or history rewriting breaks token prefix continuity.
6. **Sandbox Safety & Resource Hygiene**:
   - Every acquired sandbox MUST carry a finite `lease_ttl_s`, bounded stdout/stderr output limits, and idempotent `release()`.
   - Tier 2 untrusted code execution MUST default to `network_mode="none"` and run physically isolated from GPU training hosts in production.
7. **Event-Loop Hygiene, Heavy Verifier Isolation & Anti-Hacking Verification**:
   - Use non-blocking `asyncio` for runtime I/O and scheduling. Keep the rollout scheduler in `lego_rl.bridge` coroutine-only. Do not run scheduling in threads or process pools. Keep synchronous helpers short and limited to in-memory work.
   - Bound concurrency and resource use at the layer that owns them. Give each background task an owner that observes failures and drains or cancels work before releasing shared resources. Keep blocking file and SDK operations off the event loop.
   - Heavy CPU-bound or long-running verifiers (e.g., complex SymPy simplification, test compilation, heavy parsing) MUST be isolated out-of-process behind `RemoteEnvServer`, a sandbox, or a dedicated CPU verifier worker pool—never executed synchronously on the rollout event loop.
   - Hidden test files and `ground_truth` MUST NEVER be placed inside the rollout sandbox during `step()`. Enforce strict rollout-verifier separation via either **Post-Rollout Test Injection** (upload hidden tests only inside `verify()` after `step()` ends) or **Clean-Room Artifact Verification** (extract pure patch/artifact from the rollout sandbox, then verify inside a fresh clean sandbox/service).

---

## 4. Repository map

- [Source](src/lego_rl/) contains the packages described above. [cli.py](src/lego_rl/cli.py) provides `uv run lego-rl check-data`.
- [Examples](examples/) include self-contained environments, verifiers, and recipes. The [English](README.md) and [Chinese](README_CN.md) READMEs introduce standalone usage.
- [Tests](tests/) cover core contracts and optional integrations. Task-specific tests live alongside their [environments](examples/environments/).

---

## 5. Development workflow

- **Tooling**
  - Use Python 3.12 and native `uv` commands for dependencies and execution. The core supports Python >=3.12. The `verl` extra skips Python 3.13+. Use `pip` only when unavoidable for external tools.
  - Keep base dependencies minimal. Add heavy integrations such as `harbor`, `verl`, and `k8s` as optional extras. Use `uv sync --locked` for the core.
  - Keep orchestration, scheduling, provenance, and adapters in Python. Host runtimes may supply optional accelerators. Keep Rust/PyO3 bindings out of the scheduler. Only the standalone broker or K8s controller outside the provider RPC boundary may use Go or Rust.
- **Optional verl integration**
  - Pin `verl` by full upstream commit in `pyproject.toml` and lock the matching TransferQueue version in `uv.lock`. On upgrade, check the V1 extension points, queue schema, CPU contracts, and GPU smoke suite where available. Keep standalone execution independent of this pin.
  - Do not add a Git submodule. For local co-development, use a sibling clone at `../verl` and a temporary editable `[tool.uv.sources]` entry. Keep patches minimal, rebase on `upstream/main`, and pin published changes by commit.
- **Branches and multi-agent work**
  - Check the current branch and working tree first. Start each new task on a dedicated branch from `main` before editing files (e.g., `git switch -c feat/add-verifier main`). Continue an existing task on its branch.
  - For concurrent tasks, prefer separate Git worktrees so branch switches and edits stay isolated. Preserve other contributors' files and commits. Flag overlapping changes and review them together before integration.
  - Use a descriptive branch name with the prefix `feat/`, `fix/`, `refactor/`, `docs/`, or `chore/`.
  - Keep code, tests, examples, and documentation together on the task branch. Never develop or commit directly on `main`. Finish and verify the complete change before an authorized merge or push. Confirm the remote commit after pushing.
  - For handoff, identify the branch and commits, summarize decisions and compatibility changes, and state what was verified and what remains unverified.
- **Testing and verification**
  - For a bug report, reproduce it on the current revision when feasible, then repeat the same check after the fix. If reproduction is unavailable, state the evidence and uncertainty. Distinguish local simulations from real service or GPU runs.
  - Prefer a small behavioral regression test that fails for the original bug. Reuse existing coverage and remove obsolete duplication. Avoid tests coupled to implementation details, arbitrary coverage targets, or extra CI gates without a demonstrated need.
  - Keep all packages CPU-testable with `uv run --locked pytest` without `verl`, `torch`, or GPUs. Preserve tests for import boundaries, TITO prefix continuity and truncation, exclusion of infrastructure failures, and provenance TTL cleanup.
  - When changing trainer integration, verify the pinned runtime’s training and validation data paths where available. Report which components were real, which were simulated, and whether a training step ran.
  - GPU smoke tests are opt-in. On a GPU host with the pinned `verl` and SGLang or vLLM installed, use the following command.
    ```bash
    LEGO_RL_RUN_GPU_TESTS=1 \
    LEGO_RL_GPU_MODEL_PATH=/path/to/model \
    uv run --locked --extra verl pytest tests/test_gpu_verl_e2e.py -v -s
    ```
    See [GPU smoke tests](tests/test_gpu_verl_e2e.py) for optional settings.
- **Documentation**
  - Update affected commands, examples, and defaults in the same branch. Run the documented path when feasible and check its actual result. Remove obsolete instructions and dead code within the scope of the change.
  - Any change to core protocols (`Environment`, `SandboxProvider`, `TurnSamplingRecord`, `ProvenanceRef`, or `verl` adapter contracts) MUST update the corresponding specification in `docs/` in the same branch/PR.
