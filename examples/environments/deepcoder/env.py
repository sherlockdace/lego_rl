"""DeepCoder / LiveCodeBench Competitive Coding RL Environment.

Designed for ``Qwen/Qwen3-4B-Instruct-2507`` + ``verl`` V1 GRPO + Score Centering:
- Extracts the final ```` ```python ... ``` ```` solution block from model output.
- Evaluates BOTH ``stdio`` (Codeforces / AtCoder) and ``functional`` (LeetCode) tasks
  inside an isolated ``SandboxProvider`` using a single self-contained runner script.
- Zero environment code changes when switching sandbox backend:
  ``local`` (dev smoke test) -> ``code_pool`` (SandboxFusion) / ``harbor`` / ``k8s``.
"""

from __future__ import annotations

import json
import re
import secrets
from typing import Any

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
from lego_rl.sandbox import (
    LocalSubprocessSandboxProvider,
    SandboxProvider,
    SandboxSpec,
)

DOMAIN = "deepcoder"
_PYTHON_FENCE_RE = re.compile(r"```(?:python3?|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)

# Executed strictly inside the isolated sandbox; reads tests.json, unlinks it
# immediately before any untrusted code runs, and executes every stdio/functional
# test case in a fresh isolated child subprocess with per-case timeout.
_SANDBOX_RUNNER_PY = r'''
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_FUNC_WORKER_PY = r"""
import bisect, collections, functools, heapq, inspect, itertools, json, math, os, sys, typing
from pathlib import Path

sol_path = sys.argv[1]
fn_name = sys.argv[2]
res_fd = int(sys.argv[3])
raw_in = json.loads(sys.stdin.read())
sys.argv = [sol_path]


def _write_result(payload: dict) -> None:
    with os.fdopen(res_fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()


ns: dict = {
    "bisect": bisect,
    "collections": collections,
    "functools": functools,
    "heapq": heapq,
    "itertools": itertools,
    "math": math,
    **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Set", "Tuple")},
}
try:
    exec(compile(Path(sol_path).read_text(encoding="utf-8"), "solution.py", "exec"), ns)
except Exception as exc:
    _write_result({"ok": False, "error": f"import error: {exc}"})
    sys.exit(1)

fn = ns.get(fn_name)
if fn is None and "Solution" in ns:
    try:
        inst = ns["Solution"]()
        fn = getattr(inst, fn_name, None)
    except Exception as exc:
        _write_result({"ok": False, "error": f"Solution() init error: {exc}"})
        sys.exit(1)
if not callable(fn):
    _write_result({"ok": False, "error": f"missing callable {fn_name!r}"})
    sys.exit(1)

try:
    n_params = len(inspect.signature(fn).parameters)
    if isinstance(raw_in, dict):
        got = fn(**raw_in)
    elif isinstance(raw_in, list) and len(raw_in) == n_params:
        got = fn(*raw_in)
    else:
        got = fn(raw_in)
except Exception as exc:
    _write_result({"ok": False, "error": f"exception: {exc}"})
    sys.exit(1)

try:
    encoded = json.dumps({"ok": True, "value": got}, allow_nan=False)
except (TypeError, ValueError) as exc:
    _write_result({"ok": False, "error": f"non-JSON return value: {exc}"})
    sys.exit(1)

with os.fdopen(res_fd, "w", encoding="utf-8") as fh:
    fh.write(encoded)
    fh.flush()
"""


def _norm_stdio(s: str) -> list[str]:
    lines = [line.rstrip() for line in s.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _parse_maybe_json(val):
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except Exception:
        return val


def _strict_json_equal(got, expected) -> bool:
    if isinstance(got, bool) != isinstance(expected, bool):
        return False
    if isinstance(got, list) and isinstance(expected, list):
        return len(got) == len(expected) and all(
            _strict_json_equal(a, b) for a, b in zip(got, expected)
        )
    if isinstance(got, dict) and isinstance(expected, dict):
        return got.keys() == expected.keys() and all(
            _strict_json_equal(got[k], expected[k]) for k in got
        )
    return got == expected


def _clean_env(case_dir: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": case_dir,
        "TMPDIR": case_dir,
    }
    for key in ("LANG", "LC_ALL", "VIRTUAL_ENV"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def run_stdio(sol_src: str, cases: list[dict], per_case_timeout: float) -> tuple[int, int, str]:
    passed = 0
    for idx, case in enumerate(cases):
        inp = case["input"]
        if isinstance(inp, list):
            inp = "\n".join(str(x) for x in inp) + "\n"
        else:
            inp = str(inp)
        exp = case["output"]
        if isinstance(exp, list):
            exp = "\n".join(str(x) for x in exp)
        else:
            exp = str(exp)
        with tempfile.TemporaryDirectory(prefix="lego_stdio_") as case_dir:
            sol_file = Path(case_dir) / "solution.py"
            sol_file.write_text(sol_src, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(sol_file)],
                    input=inp,
                    capture_output=True,
                    text=True,
                    cwd=case_dir,
                    env=_clean_env(case_dir),
                    timeout=per_case_timeout,
                )
            except subprocess.TimeoutExpired:
                return passed, len(cases), f"case {idx}: timeout"
        if proc.returncode != 0:
            return passed, len(cases), f"case {idx}: runtime error: {proc.stderr[:300]}"
        if _norm_stdio(proc.stdout) != _norm_stdio(exp):
            return passed, len(cases), f"case {idx}: wrong answer"
        passed += 1
    return passed, len(cases), "ok"


def run_functional(
    sol_src: str, fn_name: str, cases: list[dict], per_case_timeout: float
) -> tuple[int, int, str]:
    passed = 0
    for idx, case in enumerate(cases):
        raw_in = _parse_maybe_json(case["input"])
        expected = _parse_maybe_json(case["output"])
        with tempfile.TemporaryDirectory(prefix="lego_func_") as case_dir:
            sol_file = Path(case_dir) / "solution.py"
            sol_file.write_text(sol_src, encoding="utf-8")
            with tempfile.TemporaryFile(mode="w+b") as res_file:
                res_fd = res_file.fileno()
                os.set_inheritable(res_fd, True)
                try:
                    proc = subprocess.run(
                        [sys.executable, "-c", _FUNC_WORKER_PY, str(sol_file), fn_name, str(res_fd)],
                        input=json.dumps(raw_in),
                        capture_output=True,
                        text=True,
                        cwd=case_dir,
                        env=_clean_env(case_dir),
                        pass_fds=(res_fd,),
                        timeout=per_case_timeout,
                    )
                except subprocess.TimeoutExpired:
                    return passed, len(cases), f"case {idx}: timeout"
                res_file.seek(0)
                raw_res = res_file.read().decode("utf-8", errors="replace").strip()

        if not raw_res:
            detail = (proc.stderr or "").strip()[:300] or f"child exited with code {proc.returncode} without result"
            return passed, len(cases), f"case {idx}: {detail}"
        try:
            payload = json.loads(raw_res)
        except json.JSONDecodeError:
            return passed, len(cases), f"case {idx}: malformed worker result"
        if not payload.get("ok"):
            return passed, len(cases), f"case {idx}: {payload.get('error', 'execution failed')}"
        if proc.returncode != 0:
            return passed, len(cases), f"case {idx}: non-zero exit ({proc.returncode})"
        got = payload.get("value")
        if not _strict_json_equal(got, expected):
            return passed, len(cases), f"case {idx}: got {got!r}, expected {expected!r}"
        passed += 1
    return passed, len(cases), "ok"


def main() -> None:
    tests_path = Path("tests.json")
    sol_path = Path("solution.py")
    cfg = json.loads(tests_path.read_text(encoding="utf-8"))
    sol_src = sol_path.read_text(encoding="utf-8")

    # Anti-hacking: remove tests.json (and solution.py from parent dir) BEFORE spawning
    # any untrusted child subprocess so solution code can never read hidden test cases.
    tests_path.unlink(missing_ok=True)
    sol_path.unlink(missing_ok=True)

    nonce = cfg.get("_nonce")
    per_case_timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    mode = cfg.get("mode", "stdio")
    cases = cfg.get("cases") or []
    if mode == "functional":
        passed, total, detail = run_functional(sol_src, str(cfg.get("fn_name") or ""), cases, per_case_timeout)
    else:
        passed, total, detail = run_stdio(sol_src, cases, per_case_timeout)
    print(json.dumps({"nonce": nonce, "passed": passed, "total": total, "detail": detail}))
    sys.exit(0 if total > 0 and passed == total else 1)


if __name__ == "__main__":
    main()
'''


def extract_python_code(text: str) -> str | None:
    """Extract the last Python Markdown code block from model output (outside ``<think>``)."""
    if not text or not text.strip():
        return None
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        text = text.split("<think>", 1)[0]
    if not text.strip():
        return None
    py_matches = _PYTHON_FENCE_RE.findall(text)
    if py_matches:
        code = py_matches[-1].strip()
        return code if code else None
    any_matches = _ANY_FENCE_RE.findall(text)
    if any_matches:
        code = any_matches[-1].strip()
        return code if code else None
    return None


class DeepCoderEnv(Environment):
    """Single-turn competitive coding RL environment backed by ``SandboxProvider``."""

    def __init__(
        self,
        sandbox_provider: SandboxProvider | None = None,
        *,
        per_case_timeout_s: float = 4.0,
        verify_timeout_s: float = 30.0,
    ) -> None:
        self._provider = sandbox_provider or LocalSubprocessSandboxProvider()
        self._per_case_timeout_s = per_case_timeout_s
        self._verify_timeout_s = verify_timeout_s
        self._task: TaskSpec | None = None
        self._code: str | None = None

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        self._task = task
        self._code = None
        return Observation(messages=list(task.prompt), info={"seed": seed}), []

    async def step(self, action: Action) -> StepResult:
        if self._task is None:
            raise RuntimeError("DeepCoderEnv.reset() must be called before step().")
        self._code = extract_python_code(action.raw_text)
        return StepResult(observation=Observation(messages=[]), done=True, status=StepStatus.OK)

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        if self._task is None:
            return RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR, diagnostics={"error": "no active task"})

        code = self._code if self._code is not None else extract_python_code(trajectory_summary.final_text)
        if not code:
            return RewardResult(
                reward=0.0,
                success=False,
                status=VerifyStatus.OK,
                diagnostics={"reason": "no_code_block"},
            )

        tests_json = self._task.ground_truth.get("tests_json")
        if not tests_json:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "missing ground_truth['tests_json']"},
            )
        try:
            tests_cfg = json.loads(tests_json) if isinstance(tests_json, str) else dict(tests_json)
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"invalid ground_truth['tests_json']: {exc}"},
            )
        cases = tests_cfg.get("cases")
        if not isinstance(cases, list) or not cases:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "ground_truth['tests_json'] has no test cases"},
            )
        expected_total = len(cases)
        nonce = secrets.token_hex(16)
        runner_tests_payload = json.dumps({**tests_cfg, "_nonce": nonce}, ensure_ascii=False)

        spec = SandboxSpec.model_validate(self._task.sandbox_spec) if self._task.sandbox_spec else SandboxSpec()
        handle = None
        try:
            handle = await self._provider.acquire(spec)
            await self._provider.upload_bytes(handle, "solution.py", code.encode("utf-8"))
            await self._provider.upload_bytes(handle, "tests.json", runner_tests_payload.encode("utf-8"))
            await self._provider.upload_bytes(handle, "_runner.py", _SANDBOX_RUNNER_PY.encode("utf-8"))
            res = await self._provider.exec(
                handle,
                f"python3 _runner.py {self._per_case_timeout_s}",
                timeout_s=self._verify_timeout_s,
            )
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "sandbox_verify", "error": str(exc)},
            )
        finally:
            if handle is not None:
                await self._provider.release(handle, dirty=True)

        if res.timed_out:
            # Slow/infinite-loop solution is a 0.0 task failure, not a cluster infra error.
            return RewardResult(
                reward=0.0,
                success=False,
                status=VerifyStatus.OK,
                diagnostics={"timed_out": True},
            )

        summary: dict[str, Any] = {}
        last_line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        try:
            parsed = json.loads(last_line)
            if isinstance(parsed, dict):
                summary = parsed
        except json.JSONDecodeError:
            summary = {"detail": (res.stderr or res.stdout)[:400]}

        passed = (
            res.exit_code == 0
            and summary.get("nonce") == nonce
            and summary.get("total") == expected_total
            and summary.get("passed") == expected_total
        )
        safe_diagnostics = {k: v for k, v in summary.items() if k != "nonce"}
        return RewardResult(
            reward=1.0 if passed else 0.0,
            success=passed,
            status=VerifyStatus.OK,
            diagnostics=safe_diagnostics,
        )

    async def close(self) -> None:
        self._task = None
        self._code = None


def create_env(
    sandbox_provider: SandboxProvider | None = None,
    *,
    per_case_timeout_s: float = 4.0,
    verify_timeout_s: float = 30.0,
) -> DeepCoderEnv:
    """Factory plugged into ``verl`` via ``lego_rl.environment.type=custom``."""
    return DeepCoderEnv(
        sandbox_provider=sandbox_provider,
        per_case_timeout_s=per_case_timeout_s,
        verify_timeout_s=verify_timeout_s,
    )
