"""Asynchronous Model-Based Judge Verifier (LLM-as-a-Judge).

Runs against an independent OpenAI-compatible Judge endpoint (e.g. DeepSeek API
or a dedicated Judge serving pool) without contending with policy training GPUs.
Composes directly with ``CompositeVerifier`` and strictly separates judge API
faults (``INFRA_ERROR`` / ``TIMEOUT``) from model quality scores.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from typing import Any

import httpx

from lego_rl.env.protocol import RewardResult, TaskSpec, TrajectorySummary, VerifyStatus
from lego_rl.env.verifier import Verifier

JudgePromptBuilder = Callable[[TaskSpec, TrajectorySummary], list[dict[str, Any]]]

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_BRACE_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None
    for candidate in (
        text,
        *(m.group(1) for m in _FENCED_JSON_RE.finditer(text)),
        *(m.group(0) for m in _BRACE_JSON_RE.finditer(text)),
    ):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _default_judge_messages(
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
    sections = [
        f"## Task Prompt\n{json.dumps(task.prompt, ensure_ascii=False)}",
    ]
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
    """Async OpenAI-compatible LLM-as-a-Judge verifier with concurrency & fault isolation."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        rubric: str | None = None,
        timeout_s: float = 60.0,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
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
        if max_concurrency is not None and max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be positive, got {max_concurrency}")

        self._model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._rubric = rubric
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._max_tokens = max_tokens
        self._score_min = score_min
        self._score_max = score_max
        self._pass_threshold = pass_threshold
        self._semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
        self._prompt_builder = prompt_builder
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    async def verify(
        self,
        task: TaskSpec,
        summary: TrajectorySummary,
    ) -> RewardResult:
        if self._semaphore is not None:
            async with self._semaphore:
                return await self._call_judge(task, summary)
        return await self._call_judge(task, summary)

    async def _call_judge(
        self,
        task: TaskSpec,
        summary: TrajectorySummary,
    ) -> RewardResult:
        messages = (
            self._prompt_builder(task, summary)
            if self._prompt_builder is not None
            else _default_judge_messages(task, summary, rubric=self._rubric)
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_tokens,
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._reasoning_effort is not None:
            payload["reasoning_effort"] = self._reasoning_effort

        try:
            resp = await self._client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except httpx.TimeoutException as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.TIMEOUT,
                diagnostics={"error": f"Judge request timed out: {exc}"},
            )
        except httpx.HTTPError as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Judge transport error: {exc}"},
            )

        if resp.status_code >= 400:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"http_status": resp.status_code, "body": resp.text[:500]},
            )

        try:
            body = resp.json()
            raw_content = str(body["choices"][0]["message"].get("content") or "")
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Malformed judge API response: {exc}"},
            )

        parsed = _extract_json_object(raw_content)
        if parsed is None or "score" not in parsed:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Judge output missing valid JSON score", "raw": raw_content[:500]},
            )

        try:
            score = float(parsed["score"])
        except (TypeError, ValueError):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Non-numeric judge score: {parsed.get('score')!r}"},
            )

        clamped = max(self._score_min, min(self._score_max, score))
        passed_raw = parsed.get("passed")
        passed = bool(passed_raw) if isinstance(passed_raw, bool) else (clamped >= self._pass_threshold)
        return RewardResult(
            reward=clamped,
            success=passed,
            components={"judge": clamped},
            status=VerifyStatus.OK,
            diagnostics={"reason": str(parsed.get("reason", "")), "model": self._model},
        )

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def __aenter__(self) -> LLMJudgeVerifier:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
