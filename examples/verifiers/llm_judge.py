"""Reference LLM-as-a-Judge ``Verifier`` example.

Demonstrates implementing ``lego_rl.env.Verifier`` against an independent
OpenAI-compatible Judge serving endpoint (with bounded concurrency and strict
``VerifyStatus.INFRA_ERROR`` / ``TIMEOUT`` isolation so judge API outages are
never disguised as ``reward = 0.0``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
import math
import re
from typing import Any

import httpx

from lego_rl.env import RewardResult, TaskSpec, TrajectorySummary, Verifier, VerifyContext, VerifyStatus

JudgePromptBuilder = Callable[[TaskSpec, TrajectorySummary], list[dict[str, Any]]]

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_last_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the last JSON object (preferring one containing ``'score'``) from judge CoT text."""
    text = raw_text.strip()
    if not text:
        return None
    try:
        direct = json.loads(text)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    found: list[dict[str, Any]] = []
    for match in _FENCED_JSON_RE.finditer(text):
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                found.append(parsed)
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    idx = 0
    while True:
        brace_idx = text.find("{", idx)
        if brace_idx == -1:
            break
        try:
            parsed, end_idx = decoder.raw_decode(text, brace_idx)
        except json.JSONDecodeError:
            idx = brace_idx + 1
            continue
        if isinstance(parsed, dict):
            found.append(parsed)
        idx = max(brace_idx + 1, end_idx)

    for candidate in reversed(found):
        if "score" in candidate:
            return candidate
    return found[-1] if found else None


def default_judge_messages(
    task: TaskSpec,
    summary: TrajectorySummary,
    *,
    rubric: str | None = None,
) -> list[dict[str, Any]]:
    system_prompt = (
        "You are an impartial RL grading judge. Evaluate the candidate response strictly "
        "according to the task instructions, reference answer (if provided), and rubric. "
        'Respond ONLY with a valid JSON object: {"score": <float between 0.0 and 1.0>, '
        '"passed": <true or false>, "reason": "<concise explanation>"}.'
    )
    sections = [f"## Task Prompt\n{json.dumps(task.prompt, ensure_ascii=False)}"]
    if task.ground_truth:
        sections.append(f"## Reference / Ground Truth\n{json.dumps(task.ground_truth, ensure_ascii=False)}")
    if rubric:
        sections.append(f"## Grading Rubric\n{rubric}")
    sections.append(f"## Candidate Final Response\n{summary.final_text}")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


class LLMJudgeVerifier(Verifier):
    """Example OpenAI-compatible LLM-as-a-Judge implementing ``lego_rl.env.Verifier``."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        rubric: str | None = None,
        timeout_s: float = 60.0,
        temperature: float | None = 0.0,
        max_tokens: int = 1024,
        score_min: float = 0.0,
        score_max: float = 1.0,
        pass_threshold: float = 0.5,
        max_concurrency: int | None = None,
        prompt_builder: JudgePromptBuilder | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if score_max <= score_min:
            raise ValueError(f"score_max ({score_max}) must be > score_min ({score_min}).")
        self._model = model
        self._rubric = rubric
        self._timeout_s = timeout_s
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._score_min = score_min
        self._score_max = score_max
        self._pass_threshold = pass_threshold
        self._prompt_builder = prompt_builder
        self._semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else None
        self._owns_client = http_client is None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = http_client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_s,
        )

    async def verify(self, ctx: VerifyContext) -> RewardResult:
        if self._semaphore is not None:
            async with self._semaphore:
                return await self._verify_once(ctx.task, ctx.summary)
        return await self._verify_once(ctx.task, ctx.summary)

    async def _verify_once(self, task: TaskSpec, summary: TrajectorySummary) -> RewardResult:
        messages = (
            self._prompt_builder(task, summary)
            if self._prompt_builder is not None
            else default_judge_messages(task, summary, rubric=self._rubric)
        )
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_tokens,
        }
        if self._temperature is not None:
            body["temperature"] = self._temperature

        try:
            resp = await self._client.post("/chat/completions", json=body, timeout=self._timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.TIMEOUT,
                diagnostics={"error": f"Judge timeout: {exc}"},
            )
        except (httpx.HTTPError, ValueError) as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Judge request error: {exc}"},
            )

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Judge returned empty choices."},
            )
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        parsed = extract_last_json_object(content)
        if parsed is None or "score" not in parsed:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Judge output missing valid JSON 'score'.", "raw": content[:500]},
            )

        raw_score_val = parsed["score"]
        if isinstance(raw_score_val, bool):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Judge 'score' cannot be boolean."},
            )
        try:
            raw_score = float(raw_score_val)
        except (TypeError, ValueError):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Non-numeric judge score: {raw_score_val!r}"},
            )
        if not math.isfinite(raw_score):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Non-finite judge score: {raw_score_val!r}"},
            )

        clamped = min(max(raw_score, self._score_min), self._score_max)
        normalized = (clamped - self._score_min) / (self._score_max - self._score_min)
        raw_passed = parsed.get("passed")
        passed = raw_passed if isinstance(raw_passed, bool) else (normalized >= self._pass_threshold)
        return RewardResult(
            reward=normalized,
            success=passed,
            components={"judge_score": normalized, "judge_raw": raw_score},
            status=VerifyStatus.OK,
            diagnostics={"reason": str(parsed.get("reason", "")), "model": self._model},
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> LLMJudgeVerifier:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
