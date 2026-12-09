"""Clean-Room Artifact Verification (Anti-Hacking Mode 2) for SWE / Coding RL.

Workflow:
1. During rollout ``step()``, the model works inside a dirty rollout sandbox
   containing NO hidden tests.
2. When ``verify()`` begins, ONLY the pure artifact (e.g. ``git diff`` patch)
   is extracted from the rollout sandbox, and the rollout sandbox is
   **immediately released**.
3. A brand-new clean-room sandbox is provisioned, initialized to the base repo
   state, given the pure patch + hidden tests, and executed. Even if the model
   sabotaged test binaries, environment variables, or left background processes
   in the rollout sandbox, clean-room scoring remains 100% uncontaminated.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import PurePosixPath

from lego_rl.env.protocol import (
    Action,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    TaskSpec,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)
from lego_rl.sandbox.shell import (
    BASH_TOOL_SCHEMA,
    execute_bash_tool_calls,
    upload_hidden_tests,
)
from lego_rl.sandbox.spi import SandboxHandle, SandboxProvider, SandboxSpec

SandboxSetupHook = Callable[[SandboxProvider, SandboxHandle, TaskSpec], Awaitable[None]]

# Files commonly abused to hijack Python test runners (e.g., pytest/unittest shadowing
# or interpreter startup hooks). Rejected in model patches unless explicitly part of
# the task's initial files.
_DEFAULT_DISALLOWED_PATCH_BASENAMES: frozenset[str] = frozenset(
    {
        "sitecustomize.py",
        "usercustomize.py",
        "conftest.py",
        "unittest.py",
        "pytest.py",
    }
)


def _extract_patch_paths(patch_text: str) -> list[str]:
    """Extract all touched file paths from a unified git diff."""
    paths: list[str] = []
    for raw_line in patch_text.splitlines():
        candidate: str | None = None
        if raw_line.startswith("+++ ") or raw_line.startswith("--- "):
            candidate = raw_line[4:].split("\t", 1)[0].strip()
            if candidate in ("/dev/null", "dev/null"):
                continue
            if candidate.startswith("a/") or candidate.startswith("b/"):
                candidate = candidate[2:]
        elif raw_line.startswith("rename from "):
            candidate = raw_line[len("rename from ") :].strip()
        elif raw_line.startswith("rename to "):
            candidate = raw_line[len("rename to ") :].strip()
        if candidate:
            if candidate.startswith('"') and candidate.endswith('"') and len(candidate) >= 2:
                candidate = candidate[1:-1]
            paths.append(candidate)
    return list(dict.fromkeys(paths))


def validate_patch_paths(
    patch_bytes: bytes,
    *,
    hidden_test_paths: set[str] | frozenset[str] = frozenset(),
    initial_file_paths: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """Return a list of disallowed paths touched by ``patch_bytes`` (empty iff safe)."""
    normalized_hidden = {PurePosixPath(p).as_posix().lstrip("./") for p in hidden_test_paths}
    normalized_initial = {PurePosixPath(p).as_posix().lstrip("./") for p in initial_file_paths}
    text = patch_bytes.decode("utf-8", errors="replace")
    disallowed: list[str] = []
    for raw_path in _extract_patch_paths(text):
        p = PurePosixPath(raw_path)
        norm = p.as_posix().lstrip("./")
        if p.is_absolute() or ".." in p.parts or (p.parts and p.parts[0] == ".git"):
            disallowed.append(raw_path)
            continue
        if norm in normalized_hidden:
            disallowed.append(raw_path)
            continue
        if p.name in _DEFAULT_DISALLOWED_PATCH_BASENAMES and norm not in normalized_initial:
            disallowed.append(raw_path)
            continue
    return disallowed


async def _default_prepare_sandbox(
    provider: SandboxProvider,
    handle: SandboxHandle,
    task: TaskSpec,
) -> None:
    """Populate optional ``initial_files`` and run optional ``setup_command``."""
    initial_files = task.metadata.get("initial_files")
    if isinstance(initial_files, dict):
        for rel_path, content in initial_files.items():
            if content is None:
                # PyArrow/Parquet union-schemas heterogeneous nested dicts by padding
                # absent per-row keys with None; skip absent files cleanly.
                continue
            raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
            await provider.upload_bytes(handle, str(rel_path), raw)

    setup_cmd = task.metadata.get("setup_command")
    if setup_cmd:
        res = await provider.exec(handle, str(setup_cmd), timeout_s=60.0)
        if res.exit_code != 0 or res.timed_out:
            raise RuntimeError(f"Sandbox setup_command failed (exit={res.exit_code}): {res.stderr}")


class CleanRoomArtifactVerifier:
    """Extracts a pure patch from a rollout sandbox and scores it in a fresh clean-room sandbox."""

    def __init__(
        self,
        verify_provider: SandboxProvider,
        *,
        extract_command: str = "git diff",
        patch_path: str = ".lego_clean_room.patch",
        apply_command: str = "git apply --whitespace=nowarn .lego_clean_room.patch && rm -f .lego_clean_room.patch",
        extract_timeout_s: float = 30.0,
        verify_timeout_s: float = 120.0,
        prepare_clean_room: SandboxSetupHook | None = None,
        validate_patch: bool = True,
    ) -> None:
        self._verify_provider = verify_provider
        self._extract_command = extract_command
        self._patch_path = patch_path
        self._apply_command = apply_command
        self._extract_timeout_s = extract_timeout_s
        self._verify_timeout_s = verify_timeout_s
        self._prepare_clean_room = prepare_clean_room or _default_prepare_sandbox
        self._validate_patch = validate_patch

    async def verify_from_rollout_sandbox(
        self,
        *,
        task: TaskSpec,
        rollout_provider: SandboxProvider,
        rollout_handle: SandboxHandle,
    ) -> RewardResult:
        """Extract artifact, release rollout sandbox immediately, then score in a clean room."""
        try:
            extract_res = await rollout_provider.exec(
                rollout_handle,
                self._extract_command,
                timeout_s=self._extract_timeout_s,
            )
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "extract_artifact", "error": str(exc)},
            )
        finally:
            # Always release rollout sandbox BEFORE clean-room verification starts!
            await rollout_provider.release(rollout_handle, dirty=True)

        if extract_res.timed_out:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.TIMEOUT,
                diagnostics={"stage": "extract_artifact", "stderr": extract_res.stderr},
            )
        if extract_res.exit_code != 0:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={
                    "stage": "extract_artifact",
                    "exit_code": extract_res.exit_code,
                    "stderr": extract_res.stderr,
                },
            )

        patch_bytes = extract_res.stdout.encode("utf-8")
        return await self.verify_patch(task=task, patch_bytes=patch_bytes)

    async def verify_patch(self, *, task: TaskSpec, patch_bytes: bytes) -> RewardResult:
        """Apply ``patch_bytes`` inside a fresh clean-room sandbox and execute hidden tests."""
        if self._validate_patch and patch_bytes.strip():
            hidden_tests_map = task.ground_truth.get("hidden_tests", {})
            initial_files_map = task.metadata.get("initial_files", {})
            disallowed = validate_patch_paths(
                patch_bytes,
                hidden_test_paths=(
                    {k for k, v in hidden_tests_map.items() if v is not None}
                    if isinstance(hidden_tests_map, dict)
                    else set()
                ),
                initial_file_paths=(
                    {k for k, v in initial_files_map.items() if v is not None}
                    if isinstance(initial_files_map, dict)
                    else set()
                ),
            )
            if disallowed:
                return RewardResult(
                    reward=0.0,
                    success=False,
                    components={"patch_policy": 0.0, "patch_apply": 0.0, "tests": 0.0},
                    status=VerifyStatus.OK,
                    diagnostics={"stage": "patch_policy", "disallowed_paths": disallowed},
                )

        spec = SandboxSpec.model_validate(task.sandbox_spec) if task.sandbox_spec else SandboxSpec()
        clean_handle: SandboxHandle | None = None
        try:
            clean_handle = await self._verify_provider.acquire(spec)
            await self._prepare_clean_room(self._verify_provider, clean_handle, task)

            if patch_bytes.strip():
                await self._verify_provider.upload_bytes(clean_handle, self._patch_path, patch_bytes)
                apply_res = await self._verify_provider.exec(
                    clean_handle,
                    self._apply_command,
                    timeout_s=30.0,
                )
                if apply_res.timed_out:
                    return RewardResult(
                        reward=0.0,
                        status=VerifyStatus.TIMEOUT,
                        diagnostics={"stage": "apply_patch", "stderr": apply_res.stderr},
                    )
                if apply_res.exit_code != 0:
                    return RewardResult(
                        reward=0.0,
                        success=False,
                        components={"patch_apply": 0.0, "tests": 0.0},
                        status=VerifyStatus.OK,
                        diagnostics={
                            "stage": "apply_patch",
                            "exit_code": apply_res.exit_code,
                            "stderr": apply_res.stderr,
                        },
                    )

            hidden_tests: dict[str, str] = task.ground_truth.get("hidden_tests", {})
            test_command = str(task.ground_truth.get("test_command") or "bash tests/test.sh")
            await upload_hidden_tests(self._verify_provider, clean_handle, hidden_tests)

            test_res = await self._verify_provider.exec(
                clean_handle,
                test_command,
                timeout_s=self._verify_timeout_s,
            )
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "clean_room_verify", "error": str(exc)},
            )
        finally:
            if clean_handle is not None:
                await self._verify_provider.release(clean_handle, dirty=True)

        if test_res.timed_out:
            # Infinite-loop / slow patch during hidden test execution is a 0.0 task failure,
            # NOT an infrastructure error (avoiding survivor bias from dropping bad rollouts).
            return RewardResult(
                reward=0.0,
                success=False,
                components={"patch_apply": 1.0, "tests": 0.0},
                status=VerifyStatus.OK,
                diagnostics={
                    "stage": "tests",
                    "timed_out": True,
                    "stdout": test_res.stdout,
                    "stderr": test_res.stderr,
                },
            )

        passed = test_res.exit_code == 0
        return RewardResult(
            reward=1.0 if passed else 0.0,
            success=passed,
            components={"patch_apply": 1.0, "tests": 1.0 if passed else 0.0},
            status=VerifyStatus.OK,
            diagnostics={
                "exit_code": test_res.exit_code,
                "stdout": test_res.stdout,
                "stderr": test_res.stderr,
                "patch_bytes": len(patch_bytes),
            },
        )


class CleanRoomCodingEnvironment(Environment):
    """Coding/SWE ``Environment`` enforcing strict Clean-Room Artifact Verification."""

    def __init__(
        self,
        rollout_provider: SandboxProvider,
        *,
        verify_provider: SandboxProvider | None = None,
        verifier: CleanRoomArtifactVerifier | None = None,
        exec_timeout_s: float = 30.0,
        prepare_rollout: SandboxSetupHook | None = None,
    ) -> None:
        self._rollout_provider = rollout_provider
        self._verifier = verifier or CleanRoomArtifactVerifier(verify_provider or rollout_provider)
        self._exec_timeout_s = exec_timeout_s
        self._prepare_rollout = prepare_rollout or _default_prepare_sandbox
        self._task: TaskSpec | None = None
        self._handle: SandboxHandle | None = None

    @property
    def sandbox_handle(self) -> SandboxHandle | None:
        return self._handle

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        if self._handle is not None:
            await self.close()

        self._task = task
        spec = SandboxSpec.model_validate(task.sandbox_spec) if task.sandbox_spec else SandboxSpec()
        handle = await self._rollout_provider.acquire(spec)
        try:
            await self._prepare_rollout(self._rollout_provider, handle, task)
        except Exception:
            await self._rollout_provider.release(handle, dirty=True)
            raise
        self._handle = handle

        obs = Observation(
            messages=list(task.prompt),
            info={"seed": seed, "sandbox_id": handle.sandbox_id},
        )
        return obs, [BASH_TOOL_SCHEMA]

    async def step(self, action: Action) -> StepResult:
        if self._handle is None:
            raise RuntimeError("CleanRoomCodingEnvironment.reset() must be called before step().")
        return await execute_bash_tool_calls(
            self._rollout_provider,
            self._handle,
            action,
            exec_timeout_s=self._exec_timeout_s,
        )

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        del trajectory_summary
        if self._handle is None or self._task is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "No active rollout sandbox for clean-room verification."},
            )
        handle = self._handle
        self._handle = None
        return await self._verifier.verify_from_rollout_sandbox(
            task=self._task,
            rollout_provider=self._rollout_provider,
            rollout_handle=handle,
        )

    async def close(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None:
            await self._rollout_provider.release(handle, dirty=True)
