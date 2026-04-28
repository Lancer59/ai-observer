"""
ObserverCallbackHandler — BaseCallbackHandler implementation for langchain-core 0.3.x.

Hooks into every LLM, chain, tool, and agent lifecycle event and writes
telemetry records to the configured exporter via the async write queue.
"""
from __future__ import annotations

import sys
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Union

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from ai_observer import context as ctx
from ai_observer.config import get_config
from ai_observer.models import LLMCallEvent, ToolCallEvent, TraceEvent
from ai_observer.writer import fire_and_forget


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _ms(start: datetime, end: Optional[datetime] = None) -> int:
    end = end or _now()
    return int((end - start).total_seconds() * 1000)


def _redact(data: Any, redact_fields: list[str]) -> Any:
    if not redact_fields or not isinstance(data, dict):
        return data
    return {
        k: "***REDACTED***" if k in redact_fields else v
        for k, v in data.items()
    }


def _extract_usage(response: LLMResult) -> dict:
    """
    Extract token usage from LLMResult.
    Primary: AIMessage.usage_metadata (langchain-core 0.3.x standard)
    Fallback: llm_output["token_usage"] (legacy provider-specific dict)
    """
    usage: dict = {}

    # Primary path — iterate ChatGeneration outputs
    for generations in response.generations:
        for gen in generations:
            if isinstance(gen, ChatGeneration):
                msg = gen.message
                if isinstance(msg, AIMessage) and msg.usage_metadata:
                    um = msg.usage_metadata
                    usage["input_tokens"] = um.get("input_tokens")
                    usage["output_tokens"] = um.get("output_tokens")
                    usage["total_tokens"] = um.get("total_tokens")
                    # Extended fields (langchain-core >= 0.3.9)
                    itd = um.get("input_token_details") or {}
                    otd = um.get("output_token_details") or {}
                    usage["cache_read_tokens"] = itd.get("cache_read")
                    usage["cache_creation_tokens"] = itd.get("cache_creation")
                    usage["reasoning_tokens"] = otd.get("reasoning")
                    # finish_reason
                    usage["finish_reason"] = (
                        msg.response_metadata.get("finish_reason")
                        or msg.response_metadata.get("stop_reason")
                    )
                    return usage

    # Fallback — legacy llm_output dict
    lo = response.llm_output or {}
    tu = lo.get("token_usage") or lo.get("usage") or {}
    if tu:
        usage["input_tokens"] = tu.get("prompt_tokens") or tu.get("input_tokens")
        usage["output_tokens"] = tu.get("completion_tokens") or tu.get("output_tokens")
        usage["total_tokens"] = tu.get("total_tokens")

    return usage


class ObserverCallbackHandler(BaseCallbackHandler):
    """
    Attaches to a LangChain invocation and collects telemetry into
    the provided TraceEvent, then persists via the exporter.
    """

    def __init__(self, trace: TraceEvent, exporter: Any) -> None:
        super().__init__()
        self.trace = trace
        self.exporter = exporter
        self._cfg = get_config()

        # run_id (str) → LLMCallEvent (in-flight)
        self._llm_calls: dict[str, LLMCallEvent] = {}
        # run_id (str) → ToolCallEvent (in-flight)
        self._tool_calls: dict[str, ToolCallEvent] = {}

    # ------------------------------------------------------------------
    # LLM / Chat model
    # ------------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        self._start_llm_call(run_id=str(run_id), serialized=serialized, kwargs=kwargs)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        self._start_llm_call(run_id=str(run_id), serialized=serialized, kwargs=kwargs)

    def _start_llm_call(
        self, run_id: str, serialized: dict[str, Any], kwargs: dict
    ) -> None:
        model_name = (
            serialized.get("name")
            or serialized.get("id", [None])[-1]
            or kwargs.get("invocation_params", {}).get("model_name")
        )
        deployment_name = (
            kwargs.get("invocation_params", {}).get("deployment_name")
            or kwargs.get("invocation_params", {}).get("azure_deployment")
        )
        call_index = len(self._llm_calls)
        call = LLMCallEvent(
            id=run_id,
            trace_id=self.trace.id,
            call_index=call_index,
            model_name=model_name,
            deployment_name=deployment_name,
            started_at=_now(),
            status="partial",
        )
        self._llm_calls[run_id] = call
        ctx.set_active_llm_run_id(run_id)
        fire_and_forget(lambda c=call: self.exporter.insert_llm_call(c))

    def on_llm_new_token(
        self,
        token: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        call = self._llm_calls.get(str(run_id))
        if call is None:
            return
        call.is_streaming = True
        call.chunk_count += 1
        if call.first_token_latency_ms is None and call.started_at:
            call.first_token_latency_ms = _ms(call.started_at)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        call = self._llm_calls.get(str(run_id))
        if call is None:
            return
        call.ended_at = _now()
        call.latency_ms = _ms(call.started_at, call.ended_at)
        call.status = "success"

        usage = _extract_usage(response)
        call.input_tokens = usage.get("input_tokens")
        call.output_tokens = usage.get("output_tokens")
        call.total_tokens = usage.get("total_tokens")
        call.cache_read_tokens = usage.get("cache_read_tokens")
        call.cache_creation_tokens = usage.get("cache_creation_tokens")
        call.reasoning_tokens = usage.get("reasoning_tokens")
        call.finish_reason = usage.get("finish_reason")

        fire_and_forget(lambda c=call: self.exporter.update_llm_call(c))

        # Roll up into trace
        self.trace.llm_call_count += 1
        self.trace.total_input_tokens += call.input_tokens or 0
        self.trace.total_output_tokens += call.output_tokens or 0
        self.trace.total_tokens += call.total_tokens or 0
        self.trace.llm_calls.append(call)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        call = self._llm_calls.get(str(run_id))
        if call is None:
            return
        call.ended_at = _now()
        call.latency_ms = _ms(call.started_at, call.ended_at)
        call.error = str(error)
        call.status = "error"
        fire_and_forget(lambda c=call: self.exporter.update_llm_call(c))
        self.trace.llm_call_count += 1
        self.trace.llm_calls.append(call)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        cfg = self._cfg
        tool_name = serialized.get("name", "unknown")
        try:
            import json
            raw_input = json.loads(input_str)
        except Exception:
            raw_input = {"input": input_str}

        tool_input = (
            _redact(raw_input, cfg.redact_fields) if cfg.log_tool_inputs else None
        )
        call = ToolCallEvent(
            id=str(uuid.uuid4()),
            trace_id=self.trace.id,
            llm_call_id=ctx.get_active_llm_run_id(),
            tool_name=tool_name,
            tool_input=tool_input,
            started_at=_now(),
        )
        self._tool_calls[str(run_id)] = call
        fire_and_forget(lambda c=call: self.exporter.insert_tool_call(c))

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        call = self._tool_calls.get(str(run_id))
        if call is None:
            return
        call.ended_at = _now()
        call.duration_ms = _ms(call.started_at, call.ended_at)
        if self._cfg.log_tool_outputs:
            call.tool_output = str(output) if not isinstance(output, (dict, list)) else output
        fire_and_forget(lambda c=call: self.exporter.update_tool_call(c))
        self.trace.tool_call_count += 1
        self.trace.tool_calls.append(call)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        call = self._tool_calls.get(str(run_id))
        if call is None:
            return
        call.ended_at = _now()
        call.duration_ms = _ms(call.started_at, call.ended_at)
        call.error = str(error)
        fire_and_forget(lambda c=call: self.exporter.update_tool_call(c))
        self.trace.tool_call_count += 1
        self.trace.tool_calls.append(call)

    # ------------------------------------------------------------------
    # Chain (no-op for telemetry, but required to not suppress events)
    # ------------------------------------------------------------------

    def on_chain_start(self, serialized: dict, inputs: dict, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        pass

    def on_chain_end(self, outputs: dict, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        pass

    def on_chain_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self.trace.status = "error"

    # ------------------------------------------------------------------
    # Agent
    # ------------------------------------------------------------------

    def on_agent_action(self, action: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        # The tool invocation will be captured by on_tool_start; nothing extra needed
        pass

    def on_agent_finish(self, finish: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        pass
