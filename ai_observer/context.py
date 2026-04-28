"""contextvars for propagating active trace/session across sync and async call stacks."""
from __future__ import annotations

from contextvars import ContextVar
from typing import Optional

# Holds the active TraceEvent being built during an @observe call
_active_trace_id: ContextVar[Optional[str]] = ContextVar("_active_trace_id", default=None)
_active_session_id: ContextVar[Optional[str]] = ContextVar("_active_session_id", default=None)
# Tracks the run_id of the most recent LLM call (for tool → llm_call association)
_active_llm_run_id: ContextVar[Optional[str]] = ContextVar("_active_llm_run_id", default=None)


def get_active_trace_id() -> Optional[str]:
    return _active_trace_id.get()


def get_active_session_id() -> Optional[str]:
    return _active_session_id.get()


def get_active_llm_run_id() -> Optional[str]:
    return _active_llm_run_id.get()


def set_active_trace(trace_id: str, session_id: str):
    _active_trace_id.set(trace_id)
    _active_session_id.set(session_id)


def set_active_llm_run_id(run_id: Optional[str]):
    _active_llm_run_id.set(run_id)


def clear_active_trace():
    _active_trace_id.set(None)
    _active_session_id.set(None)
    _active_llm_run_id.set(None)
