"""Abstract exporter interface — implement this to add new DB/sink backends."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ai_observer.models import LLMCallEvent, SessionEvent, ToolCallEvent, TraceEvent


class BaseExporter(ABC):

    @abstractmethod
    async def init(self) -> None:
        """Initialize connection pool / create tables if needed."""

    @abstractmethod
    async def upsert_session(self, session: SessionEvent) -> None:
        """Insert or update a session row."""

    @abstractmethod
    async def insert_trace(self, trace: TraceEvent) -> None:
        """Insert a new trace row."""

    @abstractmethod
    async def update_trace(self, trace: TraceEvent) -> None:
        """Update trace row on completion (tokens, latency, status)."""

    @abstractmethod
    async def insert_llm_call(self, call: LLMCallEvent) -> None:
        """Insert a new llm_calls row (may be partial for streaming)."""

    @abstractmethod
    async def update_llm_call(self, call: LLMCallEvent) -> None:
        """Update llm_calls row after streaming completes."""

    @abstractmethod
    async def insert_tool_call(self, call: ToolCallEvent) -> None:
        """Insert a tool_calls row."""

    @abstractmethod
    async def update_tool_call(self, call: ToolCallEvent) -> None:
        """Update tool_calls row on completion."""

    @abstractmethod
    async def close(self) -> None:
        """Dispose connection pool."""
