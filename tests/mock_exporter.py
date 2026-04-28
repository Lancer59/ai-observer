"""
In-memory exporter for testing — captures all writes without needing MySQL.
"""
from __future__ import annotations

from ai_observer.db.base import BaseExporter
from ai_observer.models import LLMCallEvent, SessionEvent, ToolCallEvent, TraceEvent


class MockExporter(BaseExporter):
    def __init__(self):
        self.sessions: dict[str, SessionEvent] = {}
        self.traces: dict[str, TraceEvent] = {}
        self.llm_calls: dict[str, LLMCallEvent] = {}
        self.tool_calls: dict[str, ToolCallEvent] = {}

    async def init(self) -> None:
        pass

    async def upsert_session(self, session: SessionEvent) -> None:
        if session.id in self.sessions:
            # Only update counters, preserve name/auto_generated from first insert
            existing = self.sessions[session.id]
            existing.total_traces += session.total_traces
            existing.total_tokens += session.total_tokens
        else:
            self.sessions[session.id] = session

    async def insert_trace(self, trace: TraceEvent) -> None:
        self.traces[trace.id] = trace

    async def update_trace(self, trace: TraceEvent) -> None:
        if trace.id in self.traces:
            existing = self.traces[trace.id]
            existing.ended_at = trace.ended_at
            existing.total_latency_ms = trace.total_latency_ms
            existing.llm_call_count = trace.llm_call_count
            existing.tool_call_count = trace.tool_call_count
            existing.total_input_tokens = trace.total_input_tokens
            existing.total_output_tokens = trace.total_output_tokens
            existing.total_tokens = trace.total_tokens
            existing.status = trace.status

    async def insert_llm_call(self, call: LLMCallEvent) -> None:
        self.llm_calls[call.id] = call

    async def update_llm_call(self, call: LLMCallEvent) -> None:
        if call.id in self.llm_calls:
            existing = self.llm_calls[call.id]
            existing.input_tokens = call.input_tokens
            existing.output_tokens = call.output_tokens
            existing.total_tokens = call.total_tokens
            existing.cache_read_tokens = call.cache_read_tokens
            existing.cache_creation_tokens = call.cache_creation_tokens
            existing.reasoning_tokens = call.reasoning_tokens
            existing.finish_reason = call.finish_reason
            existing.latency_ms = call.latency_ms
            existing.first_token_latency_ms = call.first_token_latency_ms
            existing.chunk_count = call.chunk_count
            existing.ended_at = call.ended_at
            existing.error = call.error
            existing.status = call.status

    async def insert_tool_call(self, call: ToolCallEvent) -> None:
        self.tool_calls[call.id] = call

    async def update_tool_call(self, call: ToolCallEvent) -> None:
        if call.id in self.tool_calls:
            existing = self.tool_calls[call.id]
            existing.tool_output = call.tool_output
            existing.duration_ms = call.duration_ms
            existing.ended_at = call.ended_at
            existing.error = call.error

    async def close(self) -> None:
        pass

    def dump(self) -> None:
        """Pretty-print everything captured."""
        import json
        from dataclasses import asdict
        print("\n" + "=" * 60)
        print("SESSIONS")
        for s in self.sessions.values():
            print(f"  [{s.id[:8]}] name={s.name!r} auto={s.auto_generated}")
        print("\nTRACES")
        for t in self.traces.values():
            print(
                f"  [{t.id[:8]}] status={t.status} "
                f"latency={t.total_latency_ms}ms "
                f"llm_calls={t.llm_call_count} "
                f"tool_calls={t.tool_call_count} "
                f"tokens={t.total_tokens}"
            )
        print("\nLLM CALLS")
        for c in self.llm_calls.values():
            print(
                f"  [{c.id[:8]}] model={c.model_name} "
                f"in={c.input_tokens} out={c.output_tokens} "
                f"streaming={c.is_streaming} status={c.status} "
                f"finish={c.finish_reason}"
            )
        print("\nTOOL CALLS")
        for c in self.tool_calls.values():
            print(
                f"  [{c.id[:8]}] tool={c.tool_name} "
                f"duration={c.duration_ms}ms "
                f"error={c.error}"
            )
        print("=" * 60)
