"""Thin verl V1 ``LLMServerClient`` and ``ContinuousTokenBuilder`` adapters.

This package (``lego_rl.adapters.verl``) is the ONLY package allowed to depend
on ``verl``, ``torch``, or ``ray``. All third-party imports remain optional/lazy
so pure-CPU contract tests run cleanly without GPU dependencies installed.
"""

from __future__ import annotations

import inspect
import uuid
from typing import Any, Literal

from lego_rl.bridge.policy_client import (
    AbstractPolicyClient,
    SamplingOutput,
    SamplingRequest,
)
from lego_rl.bridge.token_builder import TurnTokenUpdate
from lego_rl.env.protocol import ToolCall, ToolSchema, parse_tool_arguments, tools_to_openai
from lego_rl.provenance.records import TurnSamplingRecord
from lego_rl.provenance.store import ProvenanceStore


def _normalize_stop_reason(raw: str | None) -> Literal["stop", "tool_calls", "length"]:
    if raw == "length":
        return "length"
    if raw == "tool_calls":
        return "tool_calls"
    return "stop"


def _is_untruncated_sampling(sampling_params: dict[str, Any]) -> bool:
    top_p = sampling_params.get("top_p", 1.0)
    top_k = sampling_params.get("top_k", -1)
    return float(top_p) >= 1.0 and (top_k is None or int(top_k) <= 0)


def _convert_tools_for_verl_parser(raw_tools: list[dict[str, Any]] | None) -> list[Any] | None:
    """Convert OpenAI tool dicts into ``verl`` ``OpenAIFunctionToolSchema`` instances when available."""
    if not raw_tools:
        return None
    try:
        from verl.experimental.agent_loop.tools.schemas import (  # type: ignore[import-not-found]
            OpenAIFunctionToolSchema,
        )

        converted: list[Any] = []
        for item in raw_tools:
            try:
                converted.append(OpenAIFunctionToolSchema.model_validate(item))
            except Exception:
                continue
        return converted or None
    except ImportError:
        return raw_tools


def _convert_verl_function_calls(fn_calls: Any) -> list[ToolCall]:
    """Convert ``verl.experimental.agent_loop.tool_parser.FunctionCall`` items to ``ToolCall``."""
    calls: list[ToolCall] = []
    for idx, fc in enumerate(fn_calls or ()):
        name = getattr(fc, "name", None)
        if not name:
            continue
        args = parse_tool_arguments(getattr(fc, "arguments", "{}"))
        call_id = getattr(fc, "tool_call_id", None) or f"call_{idx}_{uuid.uuid4().hex[:6]}"
        calls.append(ToolCall(id=str(call_id), name=str(name), arguments=args))
    return calls


class VerlPolicyClient(AbstractPolicyClient):
    """Wraps ``verl.workers.rollout.llm_server.LLMServerClient`` for TITO sampling."""

    def __init__(
        self,
        llm_client: Any,
        tokenizer: Any,
        *,
        verl_tool_parser: Any | None = None,
        provenance_store: ProvenanceStore | None = None,
        default_sampling_params: dict[str, Any] | None = None,
        default_policy_version: int = 0,
        provenance_schema: str = "verl_provenance_v1",
        skip_special_tokens: bool = True,
    ) -> None:
        self._llm_client = llm_client
        self._tokenizer = tokenizer
        self._verl_tool_parser = verl_tool_parser
        self._provenance_store = provenance_store
        self._default_sampling_params = dict(default_sampling_params or {})
        self._default_policy_version = default_policy_version
        self._provenance_schema = provenance_schema
        self._skip_special_tokens = skip_special_tokens

    async def sample_turn(
        self,
        request: SamplingRequest,
        *,
        turn_index: int,
    ) -> SamplingOutput:
        """Generate request at turn_index and return the original aligned token records."""
        params = request.resolved_sampling_params(self._default_sampling_params)
        if request.record_rollout_logprobs:
            params.setdefault("logprobs", True)
        else:
            params.pop("logprobs", None)

        use_tool_parser = self._verl_tool_parser is not None and request.enable_tool_parser
        if use_tool_parser:
            parser_stops = list(getattr(self._verl_tool_parser, "stop_token_ids", None) or [])
            if parser_stops:
                existing_stops = list(params.get("stop_token_ids") or [])
                params["stop_token_ids"] = list(dict.fromkeys([*existing_stops, *parser_stops]))

        output = await self._llm_client.generate(
            request_id=request.request_id,
            prompt_ids=list(request.prompt_token_ids),
            sampling_params=params,
        )

        raw_stop_reason = getattr(output, "stop_reason", None)
        if raw_stop_reason in ("aborted", "abort"):
            raise RuntimeError(
                f"Rollout generation aborted by inference server (request_id={request.request_id}, turn={turn_index})."
            )

        gen_ids = [int(t) for t in output.token_ids]
        if request.remaining_response_tokens is not None and len(gen_ids) > request.remaining_response_tokens:
            raise RuntimeError("Inference server exceeded the remaining response budget.")
        extra_fields: dict[str, Any] = dict(getattr(output, "extra_fields", None) or {})
        raw_step = extra_fields.get("global_steps")
        policy_version = int(raw_step) if raw_step is not None else self._default_policy_version
        raw_min_step = extra_fields.get("min_global_steps")
        raw_max_step = extra_fields.get("max_global_steps")
        min_policy_version = int(raw_min_step) if raw_min_step is not None else policy_version
        max_policy_version = int(raw_max_step) if raw_max_step is not None else policy_version

        raw_lps = getattr(output, "log_probs", None)
        if not request.record_rollout_logprobs:
            rollout_lps = None
        elif raw_lps is not None:
            rollout_lps = [float(x) for x in raw_lps]
        else:
            rollout_lps = None

        # Prefer engine-provided truncated sampling_log_probs; under untruncated
        # temperature sampling (top_p=1.0, top_k=-1), rollout_logprobs is exact.
        sampling_lps: list[float] | None = None
        if request.record_sampling_logprobs:
            if "sampling_log_probs" in extra_fields and extra_fields["sampling_log_probs"] is not None:
                sampling_lps = [float(x) for x in extra_fields["sampling_log_probs"]]
            elif rollout_lps is not None and _is_untruncated_sampling(params):
                sampling_lps = list(rollout_lps)

        routed_experts = getattr(output, "routed_experts", None)
        topk_ids = extra_fields.get("response_topk_ids")
        topk_logprobs = extra_fields.get("response_topk_log_probs")
        support_complete = extra_fields.get("response_support_complete")

        sequence_id = f"{request.request_id}:t{turn_index}:{uuid.uuid4().hex[:8]}"
        stop_reason = _normalize_stop_reason(getattr(output, "stop_reason", None))
        tool_calls: list[ToolCall] = []
        if use_tool_parser and self._verl_tool_parser is not None:
            extract_fn = self._verl_tool_parser.extract_tool_calls
            extract_params = inspect.signature(extract_fn).parameters
            supports_tools = "tools" in extract_params or any(
                p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for p in extract_params.values()
            )
            if supports_tools and request.tools:
                verl_tools = _convert_tools_for_verl_parser(request.tools)
                text, fn_calls = await extract_fn(gen_ids, verl_tools)
            else:
                text, fn_calls = await extract_fn(gen_ids)
            tool_calls = _convert_verl_function_calls(fn_calls)
            if tool_calls and stop_reason == "stop":
                stop_reason = "tool_calls"
        else:
            text = self._decode_tokens(gen_ids)

        prov_ref = None
        if request.record_stability_info and self._provenance_store is not None:
            heavy_payload: dict[str, Any] = {}
            if routed_experts is not None:
                heavy_payload["routed_experts"] = routed_experts
            for key in ("response_topk_ids", "response_topk_log_probs", "response_support_complete"):
                if key in extra_fields and extra_fields[key] is not None:
                    heavy_payload[key] = extra_fields[key]
            if heavy_payload:
                prov_ref = await self._provenance_store.put(
                    sequence_id=sequence_id,
                    payload=heavy_payload,
                    schema_name=self._provenance_schema,
                    policy_version=policy_version,
                )

        record = TurnSamplingRecord(
            sequence_id=sequence_id,
            turn_index=turn_index,
            policy_version=policy_version,
            min_policy_version=min_policy_version,
            max_policy_version=max_policy_version,
            prompt_token_ids=list(request.prompt_token_ids),
            gen_token_ids=gen_ids,
            rollout_logprobs=rollout_lps,
            sampling_logprobs=sampling_lps,
            routed_experts=routed_experts,
            topk_ids=topk_ids,
            topk_logprobs=topk_logprobs,
            support_complete=support_complete,
            provenance_ref=prov_ref,
            finish_reason=stop_reason,
        )
        return SamplingOutput(
            record=record,
            text=str(text),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
        )

    def _decode_tokens(self, token_ids: list[int]) -> str:
        try:
            return str(self._tokenizer.decode(token_ids, skip_special_tokens=self._skip_special_tokens))
        except TypeError:
            return str(self._tokenizer.decode(token_ids))


class VerlContinuousTokenBuilder:
    """Stateless adapter wrapping ``verl``'s ``ContinuousTokenBuilder``.

    Concurrency safety: holds no per-episode mutable state (``tools`` is passed
    explicitly per call) so a single instance can safely serve hundreds of
    concurrent multi-domain rollout coroutines.
    """

    def __init__(self, verl_builder: Any) -> None:
        self._builder = verl_builder

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        model_family: str = "auto",
        hf_model_type: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        processor: Any | None = None,
    ) -> VerlContinuousTokenBuilder:
        from verl.utils.tokenizer.continuous_token_wiring import (  # type: ignore[import-not-found]
            create_continuous_token_builder,
        )

        builder = create_continuous_token_builder(
            tokenizer,
            model_family=model_family,
            hf_model_type=hf_model_type,
            chat_template_kwargs=chat_template_kwargs,
            processor=processor,
        )
        return cls(builder)

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSchema] | None = None,
    ) -> list[int]:
        openai_tools = tools_to_openai(tools)
        return [int(t) for t in self._builder.build_initial_tokens(messages, tools=openai_tools)]

    def append_turn(
        self,
        prev_prompt_ids: list[int],
        gen_token_ids: list[int],
        obs_messages: list[dict[str, Any]],
        *,
        stop_reason: str = "stop",
        history_messages: list[dict[str, Any]] | None = None,
        tools: list[ToolSchema] | None = None,
    ) -> TurnTokenUpdate:
        del stop_reason
        asst_merge = self._builder.merge_assistant_tokens(list(prev_prompt_ids), list(gen_token_ids))
        if not obs_messages:
            return TurnTokenUpdate(obs_token_ids=[], next_prompt_ids=list(asst_merge.token_ids))

        if history_messages is None or len(history_messages) < len(obs_messages):
            raise ValueError(
                "VerlContinuousTokenBuilder.append_turn() requires history_messages "
                "ending with obs_messages."
            )
        prev_messages = list(history_messages[: -len(obs_messages)])
        ctx_merge = self._builder.merge_context_tokens(
            prev_messages,
            list(history_messages),
            list(asst_merge.token_ids),
            tools=tools_to_openai(tools),
        )
        next_ids = [int(t) for t in ctx_merge.token_ids]
        prefix = list(prev_prompt_ids) + list(gen_token_ids)
        removed = int(getattr(ctx_merge, "removed_prefix_token_count", 0) or 0)
        if removed == 0 and next_ids[: len(prefix)] == prefix:
            obs_ids = next_ids[len(prefix) :]
            trimmed_gen = 0
        elif (
            0 < removed <= len(gen_token_ids)
            and next_ids[: len(prefix) - removed] == prefix[: len(prefix) - removed]
        ):
            # Model-specific boundary token trimming (e.g. GLM / Gemma4 / DeepSeek):
            # preserve prefix continuity by trimming trailing boundary tokens from gen_token_ids.
            obs_ids = next_ids[len(prefix) - removed :]
            trimmed_gen = removed
        else:
            # Prefix was rewritten (e.g. template stripped thinking tokens or context compacted);
            # TrajectoryPacker will automatically split a new SubTrajectory.
            obs_ids = []
            trimmed_gen = 0
        return TurnTokenUpdate(
            obs_token_ids=obs_ids,
            next_prompt_ids=next_ids,
            trimmed_gen_tokens=trimmed_gen,
        )

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        tokenizer = self._builder.tokenizer
        try:
            return str(tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens))
        except TypeError:
            return str(tokenizer.decode(token_ids))
