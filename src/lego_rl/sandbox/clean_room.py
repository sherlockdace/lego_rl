"""Policy-free Two-Stage Clean-Room Verification Mechanism (``CleanRoomVerifier``).

Provides the reusable infrastructure mechanism for Clean-Room Artifact Verification
without dictating dataset schemas, file blacklists, or reward formulas:
1. Extracts raw artifact bytes (e.g. ``git diff`` or generated files) from the dirty
   rollout sandbox, transparently handling outputs larger than ``exec``'s stream cap.
2. **Immediately releases the dirty rollout sandbox** before grading begins.
3. Runs an optional task-provided ``artifact_validator`` hook.
4. Provisions a fresh clean-room sandbox, prepares it, applies the artifact, executes
   the verification command, releases the clean-room sandbox, and delegates all
   reward calculation to the task's ``scorer(outcome, ctx) -> RewardResult`` callback.

Because ``CleanRoomVerifier`` implements ``lego_rl.env.Verifier``, the exact same
instance plugs into both ``SandboxEnvironment`` (white-box multi-turn loop) and
``SandboxedAgentHarness`` (black-box external CLI/SDK agent).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import inspect
from pathlib import PurePosixPath
import re
import shlex

from lego_rl.env.protocol import RewardResult, VerifyStatus
from lego_rl.env.verifier import Verifier, VerifyContext
from lego_rl.sandbox.shell import SandboxSetupHook
from lego_rl.sandbox.spi import ExecResult, SandboxHandle, SandboxProvider, SandboxSpec

_OCTAL_ESCAPE_RE = re.compile(r"\\([0-3][0-7]{2})")
_C_ESCAPES: dict[str, str] = {
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    '"': '"',
}


def unquote_git_path(raw: str) -> str:
    """Decode Git C-style quoted paths (octal UTF-8 escapes & ``\\\"``) before prefix stripping."""
    s = raw.strip()
    if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
        inner = s[1:-1]
        buf = bytearray()
        i = 0
        n = len(inner)
        while i < n:
            if inner[i] == "\\" and i + 1 < n:
                oct_match = _OCTAL_ESCAPE_RE.match(inner, i)
                if oct_match:
                    buf.append(int(oct_match.group(1), 8))
                    i += 4
                    continue
                nxt = inner[i + 1]
                mapped = _C_ESCAPES.get(nxt, nxt)
                buf.extend(mapped.encode("utf-8"))
                i += 2
                continue
            buf.extend(inner[i].encode("utf-8"))
            i += 1
        return buf.decode("utf-8", errors="replace")
    return s


def _strip_ab_prefix(path_str: str) -> str | None:
    if path_str in ("/dev/null", "dev/null"):
        return None
    if path_str.startswith("a/") or path_str.startswith("b/"):
        return path_str[2:]
    return path_str


def _parse_diff_git_header(rest: str) -> list[str]:
    try:
        tokens = shlex.split(rest)
        if len(tokens) == 2:
            out: list[str] = []
            for tok in tokens:
                unquoted = unquote_git_path(f'"{tok}"' if "\\" in tok else tok)
                stripped = _strip_ab_prefix(unquoted)
                if stripped:
                    out.append(stripped)
            if out:
                return out
    except ValueError:
        pass
    parts = rest.split(" b/", 1)
    if len(parts) == 2:
        left = _strip_ab_prefix(unquote_git_path(parts[0]))
        right = _strip_ab_prefix(unquote_git_path(f"b/{parts[1]}"))
        return [p for p in (left, right) if p]
    return []


@dataclass(frozen=True)
class ParsedGitPatch:
    """Pure structural summary of a unified Git diff (paths & special file modes)."""

    touched_paths: tuple[str, ...]
    has_symlink_mode: bool = False


def parse_git_patch(patch_bytes: bytes) -> ParsedGitPatch:
    """Parse all touched relative paths and symlink modes from a unified Git diff.

    Generic Git diff inspection utility (contains no language-specific filename policies).
    """
    paths: list[str] = []
    has_symlink = False
    text = patch_bytes.decode("utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith(("new file mode 120000", "old mode 120000", "new mode 120000")):
            has_symlink = True
            continue
        if line.startswith("diff --git "):
            paths.extend(_parse_diff_git_header(line[11:].strip()))
            continue
        raw_path: str | None = None
        if line.startswith(("+++ ", "--- ")):
            raw_path = line[4:].split("\t", 1)[0].strip()
        elif line.startswith("rename from "):
            raw_path = line[12:].strip()
        elif line.startswith("rename to "):
            raw_path = line[10:].strip()
        elif line.startswith("copy from "):
            raw_path = line[10:].strip()
        elif line.startswith("copy to "):
            raw_path = line[8:].strip()
        if not raw_path:
            continue
        unquoted = unquote_git_path(raw_path)
        stripped = _strip_ab_prefix(unquoted)
        if stripped:
            paths.append(stripped)
    return ParsedGitPatch(touched_paths=tuple(paths), has_symlink_mode=has_symlink)


def is_safe_relative_posix_path(path_str: str) -> bool:
    """Return ``True`` iff ``path_str`` is a normalized relative path outside ``.git``."""
    p = PurePosixPath(path_str)
    if p.is_absolute() or not p.parts:
        return False
    if ".." in p.parts or ".git" in p.parts:
        return False
    return True


@dataclass(frozen=True)
class CleanRoomOutcome:
    """Raw execution outcome produced by ``CleanRoomVerifier`` and passed to ``scorer``."""

    stage: str  # "extract" | "oversize" | "apply" | "verify"
    artifact_bytes: bytes
    exec_result: ExecResult | None = None
    error: str | None = None


CleanRoomScorer = Callable[[CleanRoomOutcome, VerifyContext], RewardResult | Awaitable[RewardResult]]
ArtifactValidator = Callable[[bytes, VerifyContext], RewardResult | None | Awaitable[RewardResult | None]]
CleanRoomApplyHook = Callable[[SandboxProvider, SandboxHandle, bytes, VerifyContext], Awaitable[ExecResult | None]]
CleanRoomVerifyHook = Callable[[SandboxProvider, SandboxHandle, VerifyContext], Awaitable[ExecResult]]


class CleanRoomVerifier(Verifier):
    """Two-stage Clean-Room sandbox verifier brick with pluggable ``scorer``.

    Mechanism only:
    - Extracts ``artifact_bytes`` from the rollout sandbox (handling >64KB outputs via
      temporary file download) and **immediately releases the rollout sandbox**.
    - Acquires a fresh clean-room sandbox from ``verify_provider``, prepares the base
      workspace, applies the artifact, executes ``verify_command`` (or ``run_verify``),
      releases the clean-room sandbox, and invokes ``scorer(outcome, ctx)``.
    - Infrastructure exceptions during sandbox ``acquire`` / ``prepare`` / RPC transport
      return ``VerifyStatus.INFRA_ERROR`` directly without calling ``scorer``.
    """

    def __init__(
        self,
        verify_provider: SandboxProvider,
        *,
        scorer: CleanRoomScorer,
        extract_command: str = "git diff",
        artifact_path: str = ".lego_clean_room.patch",
        apply_command: str | None = None,
        apply_artifact: CleanRoomApplyHook | None = None,
        prepare_clean_room: SandboxSetupHook | None = None,
        verify_command: str | Callable[[VerifyContext], str] | None = None,
        run_verify: CleanRoomVerifyHook | None = None,
        artifact_validator: ArtifactValidator | None = None,
        extract_timeout_s: float = 30.0,
        apply_timeout_s: float = 30.0,
        verify_timeout_s: float = 120.0,
        max_artifact_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        if verify_command is None and run_verify is None:
            raise ValueError("CleanRoomVerifier requires either `verify_command` or `run_verify`.")
        quoted_artifact = shlex.quote(artifact_path)
        verify_provider.require_persistent_workspace("CleanRoomVerifier")
        self._verify_provider = verify_provider
        self._scorer = scorer
        self._extract_command = extract_command
        self._artifact_path = artifact_path
        self._apply_command = (
            apply_command
            if apply_command is not None
            else f"git apply --whitespace=nowarn {quoted_artifact} && rm -f {quoted_artifact}"
        )
        self._apply_artifact = apply_artifact
        self._prepare_clean_room = prepare_clean_room
        self._verify_command = verify_command
        self._run_verify = run_verify
        self._artifact_validator = artifact_validator
        self._extract_timeout_s = extract_timeout_s
        self._apply_timeout_s = apply_timeout_s
        self._verify_timeout_s = verify_timeout_s
        self._max_artifact_bytes = max_artifact_bytes

    async def _invoke_scorer(self, outcome: CleanRoomOutcome, ctx: VerifyContext) -> RewardResult:
        res = self._scorer(outcome, ctx)
        if inspect.isawaitable(res):
            return await res
        return res

    async def verify(self, ctx: VerifyContext) -> RewardResult:
        rollout_provider: SandboxProvider | None = ctx.sandbox_provider
        rollout_handle: SandboxHandle | None = ctx.sandbox_handle
        if rollout_provider is None or rollout_handle is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "extract", "error": "CleanRoomVerifier requires ctx.sandbox_provider & ctx.sandbox_handle."},
            )

        full_artifact_bytes: bytes | None = None
        try:
            extract_res = await rollout_provider.exec(
                rollout_handle,
                self._extract_command,
                timeout_s=self._extract_timeout_s,
            )
            if not extract_res.timed_out and extract_res.exit_code == 0 and extract_res.truncated:
                tmp_extract = ".lego_extracted_artifact.bin"
                quoted_tmp = shlex.quote(tmp_extract)
                redir_res = await rollout_provider.exec(
                    rollout_handle,
                    f"( {self._extract_command} ) > {quoted_tmp}",
                    timeout_s=self._extract_timeout_s,
                )
                if not redir_res.timed_out and redir_res.exit_code == 0:
                    full_artifact_bytes = await rollout_provider.download_bytes(rollout_handle, tmp_extract)
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "extract", "error": str(exc)},
            )
        finally:
            ctx.mark_rollout_sandbox_released()
            await rollout_provider.release(rollout_handle, dirty=True)

        if extract_res.timed_out or extract_res.exit_code != 0:
            return await self._invoke_scorer(
                CleanRoomOutcome(stage="extract", artifact_bytes=b"", exec_result=extract_res),
                ctx,
            )

        if full_artifact_bytes is not None:
            artifact_bytes = full_artifact_bytes
        elif extract_res.truncated:
            return await self._invoke_scorer(
                CleanRoomOutcome(
                    stage="extract",
                    artifact_bytes=b"",
                    exec_result=extract_res,
                    error="artifact output truncated",
                ),
                ctx,
            )
        else:
            artifact_bytes = extract_res.stdout.encode("utf-8")

        return await self.verify_artifact(artifact_bytes=artifact_bytes, ctx=ctx)

    async def verify_artifact(self, *, artifact_bytes: bytes, ctx: VerifyContext) -> RewardResult:
        """Verify already-extracted ``artifact_bytes`` inside a fresh clean-room sandbox."""
        if len(artifact_bytes) > self._max_artifact_bytes:
            return await self._invoke_scorer(
                CleanRoomOutcome(
                    stage="oversize",
                    artifact_bytes=artifact_bytes,
                    error=f"artifact size {len(artifact_bytes)} exceeds max_artifact_bytes ({self._max_artifact_bytes})",
                ),
                ctx,
            )

        if self._artifact_validator is not None:
            verdict = self._artifact_validator(artifact_bytes, ctx)
            if inspect.isawaitable(verdict):
                verdict = await verdict
            if verdict is not None:
                return verdict

        spec = SandboxSpec.model_validate(ctx.task.sandbox_spec) if ctx.task.sandbox_spec else SandboxSpec()
        clean_handle: SandboxHandle | None = None
        try:
            clean_handle = await self._verify_provider.acquire(spec)
            if self._prepare_clean_room is not None:
                maybe = self._prepare_clean_room(self._verify_provider, clean_handle, ctx.task)
                if inspect.isawaitable(maybe):
                    await maybe

            if self._apply_artifact is not None:
                apply_res = await self._apply_artifact(self._verify_provider, clean_handle, artifact_bytes, ctx)
            elif artifact_bytes.strip():
                await self._verify_provider.upload_bytes(clean_handle, self._artifact_path, artifact_bytes)
                apply_res = await self._verify_provider.exec(
                    clean_handle,
                    self._apply_command,
                    timeout_s=self._apply_timeout_s,
                )
            else:
                apply_res = None

            if apply_res is not None:
                if apply_res.timed_out:
                    return RewardResult(
                        reward=0.0,
                        status=VerifyStatus.TIMEOUT,
                        diagnostics={"stage": "apply", "stderr": apply_res.stderr},
                    )
                if apply_res.exit_code != 0:
                    return await self._invoke_scorer(
                        CleanRoomOutcome(stage="apply", artifact_bytes=artifact_bytes, exec_result=apply_res),
                        ctx,
                    )

            if self._run_verify is not None:
                verify_res = await self._run_verify(self._verify_provider, clean_handle, ctx)
            else:
                assert self._verify_command is not None
                cmd = self._verify_command(ctx) if callable(self._verify_command) else str(self._verify_command)
                verify_res = await self._verify_provider.exec(
                    clean_handle,
                    cmd,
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

        return await self._invoke_scorer(
            CleanRoomOutcome(stage="verify", artifact_bytes=artifact_bytes, exec_result=verify_res),
            ctx,
        )
