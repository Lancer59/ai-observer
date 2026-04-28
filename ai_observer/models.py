"""Dataclasses representing telemetry events."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class LLMCallEvent:
    id: str                                   # run_id from LangChain
    trace_id: str
    call_index: int
    model_name: Optional[str] = None
    deployment_name: Optional[str] = None
    is_streaming: bool = False
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None
    cache_creation_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    latency_ms: Optional[int] = None
    first_token_latency_ms: Optional[int] = None
    chunk_count: int = 0
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    error: Optional[str] = None
    status: str = "success"                   # success | partial | error


@dataclass
class ToolCallEvent:
    id: str                                   # uuid
    trace_id: str
    llm_call_id: Optional[str] = None
    tool_name: str = ""
    tool_input: Optional[dict[str, Any]] = None
    tool_output: Optional[Any] = None
    duration_ms: Optional[int] = None
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    error: Optional[str] = None


@dataclass
class TraceEvent:
    id: str                                   # trace_id (uuid)
    session_id: str
    started_at: datetime
    ended_at: Optional[datetime] = None
    total_latency_ms: Optional[int] = None
    llm_call_count: int = 0
    tool_call_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    status: str = "success"                   # success | error
    tags: dict[str, Any] = field(default_factory=dict)
    llm_calls: list[LLMCallEvent] = field(default_factory=list)
    tool_calls: list[ToolCallEvent] = field(default_factory=list)


@dataclass
class SessionEvent:
    id: str
    name: str
    auto_generated: bool
    created_at: datetime
    tags: dict[str, Any] = field(default_factory=dict)
    total_traces: int = 0
    total_tokens: int = 0
