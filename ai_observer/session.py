"""ObserverSession — context manager for grouping multiple traces under one session."""
from __future__ import annotations

from typing import Any, Optional

from ai_observer import context as ctx
from ai_observer.decorator import _get_exporter, _make_session, _make_trace, _finish_trace
from ai_observer.models import SessionEvent, TraceEvent
from ai_observer.writer import fire_and_forget


class ObserverSession:
    """
    Groups multiple @observe traces under a single session_id.

    Usage:
        with ObserverSession(session_id="batch-run", tags={"env": "prod"}) as session:
            for item in items:
                chain.invoke({"input": item})

        print(session.summary())
    """

    def __init__(self, session_id: Optional[str] = None, tags: Optional[dict] = None) -> None:
        self._tags = tags or {}
        self._session = _make_session(session_id, self._tags)
        self._traces: list[TraceEvent] = []

    def __enter__(self) -> "ObserverSession":
        exporter = _get_exporter()
        fire_and_forget(lambda s=self._session: exporter.upsert_session(s))
        ctx.set_active_trace("", self._session.id)  # pre-set session_id in context
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        ctx.clear_active_trace()

    async def __aenter__(self) -> "ObserverSession":
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)

    @property
    def session_id(self) -> str:
        return self._session.id

    def summary(self) -> dict[str, Any]:
        total_tokens = sum(t.total_tokens for t in self._traces)
        total_input = sum(t.total_input_tokens for t in self._traces)
        total_output = sum(t.total_output_tokens for t in self._traces)
        total_llm_calls = sum(t.llm_call_count for t in self._traces)
        total_tool_calls = sum(t.tool_call_count for t in self._traces)
        latencies = [t.total_latency_ms for t in self._traces if t.total_latency_ms]
        models = list({
            c.model_name
            for t in self._traces
            for c in t.llm_calls
            if c.model_name
        })
        return {
            "session_id": self._session.id,
            "auto_generated": self._session.auto_generated,
            "total_traces": len(self._traces),
            "total_llm_calls": total_llm_calls,
            "total_tool_calls": total_tool_calls,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_tokens,
            "avg_latency_ms": int(sum(latencies) / len(latencies)) if latencies else None,
            "models_used": models,
        }
