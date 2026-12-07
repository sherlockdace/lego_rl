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

# Executed strictly inside the isolated sandbox; reads solution.py + tests.json.
_SANDBOX_RUNNER_PY = r'''
import json
import subprocess
import sys
from pathlib import Path


def _norm_stdio(s: str) -> list[str]:
    return [line.strip() for line in s.strip().splitlines() if line.strip()]


def _parse_maybe_json(val):
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except Exception:
        return val


def run_stdio(cases: list[dict], per_case_timeout: float) -> tuple[int, int, str]:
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
        try:
            proc = subprocess.run(
                [sys.executable, "solution.py"],
                input=inp,
                capture_output=True,
                text=True,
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


def run_functional(fn_name: str, cases: list[dict], per_case_timeout: float) -> tuple[int, int, str]:
    import bisect, collections, functools, heapq, inspect, itertools, math, typing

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
        exec(compile(Path("solution.py").read_text(encoding="utf-8"), "solution.py", "exec"), ns)
    except Exception as exc:
        return 0, len(cases), f"import error: {exc}"

    fn = ns.get(fn_name)
    if fn is None and "Solution" in ns:
        inst = ns["Solution"]()
        fn = getattr(inst, fn_name, None)
    if not callable(fn):
        return 0, len(cases), f"missing callable {fn_name!r}"

    n_params = len(inspect.signature(fn).parameters)
    passed = 0
    for idx, case in enumerate(cases):
        raw_in = _parse_maybe_json(case["input"])
        expected = _parse_maybe_json(case["output"])
        try:
            if isinstance(raw_in, dict):
                got = fn(**raw_in)
            elif isinstance(raw_in, list) and len(raw_in) == n_params:
                got = fn(*raw_in)
            else:
                got = fn(raw_in)
        except Exception as exc:
            return passed, len(cases), f"case {idx}: exception: {exc}"
        if got != expected:
            return passed, len(cases), f"case {idx}: got {got!r}, expected {expected!r}"
        passed += 1
    return passed, len(cases), "ok"


def main() -> None:
    cfg = json.loads(Path("tests.json").read_text(encoding="utf-8"))
    per_case_timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    mode = cfg.get("mode", "stdio")
    cases = cfg.get("cases") or []
    if mode == "functional":
        passed, total, detail = run_functional(str(cfg.get("fn_name") or ""), cases, per_case_timeout)
    else:
        passed, total, detail = run_stdio(cases, per_case_timeout)
    print(json.dumps({"passed": passed, "total": total, "detail": detail}))
    sys.exit(0 if total > 0 and passed == total else 1)


if __name__ == "__main__":
    main()
'''


def extract_python_code(text: str) -> str | None:
    """Extract the last Python Markdown code block from model output."""
    if not text or not text.strip():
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

        if not self._code:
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
        if not isinstance(tests_json, str):
            tests_json = json.dumps(tests_json, ensure_ascii=False)

        spec = SandboxSpec.model_validate(self._task.sandbox_spec) if self._task.sandbox_spec else SandboxSpec()
        handle = None
        try:
            handle = await self._provider.acquire(spec)
            await self._provider.upload_bytes(handle, "solution.py", self._code.encode("utf-8"))
            await self._provider.upload_bytes(handle, "tests.json", tests_json.encode("utf-8"))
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
            summary = json.loads(last_line)
        except json.JSONDecodeError:
            summary = {"detail": (res.stderr or res.stdout)[:400]}

        passed = res.exit_code == 0
        return RewardResult(
            reward=1.0 if passed else 0.0,
            success=passed,
            status=VerifyStatus.OK,
            diagnostics=summary,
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
