"""
@observe decorator and @observe.tool decorator.

Supports:
  - sync functions returning a value
  - sync generator functions (stream)
  - async functions
  - async generator functions (astream)
Auto-detects streaming via inspect.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from ai_observer import context as ctx
from ai_observer.callback import ObserverCallbackHandler, _ms, _now
from ai_observer.config import get_config
from ai_observer.models import LLMCallEvent, SessionEvent, ToolCallEvent, TraceEvent
from ai_observer.writer import fire_and_forget
from langchain_core.runnables.config import var_child_runnable_config

_exporter: Any = None  # set by configure() / __init__.py


def _get_exporter():
    global _exporter
    if _exporter is None:
        from ai_observer.db.mysql import MySQLExporter
        cfg = get_config()
        if not cfg.db_url:
            raise RuntimeError(
                "ai-observer: no db_url configured. Call ai_observer.configure(db_url=...) first."
            )
        _exporter = MySQLExporter(cfg.db_url)
        # Init is async -- schedule it; first writes will queue behind it
        fire_and_forget(_exporter.init)
    return _exporter


def _make_session(session_id: Optional[str], tags: dict) -> SessionEvent:
    auto = session_id is None
    sid = session_id or str(uuid.uuid4())
    return SessionEvent(
        id=sid,
        name="__auto__" if auto else session_id,
        auto_generated=auto,
        created_at=_now(),
        tags=tags,
    )


def _make_trace(session_id: str, tags: dict) -> TraceEvent:
    return TraceEvent(
        id=str(uuid.uuid4()),
        session_id=session_id,
        started_at=_now(),
        tags=tags,
    )


def _build_handler(trace: TraceEvent) -> ObserverCallbackHandler:
    return ObserverCallbackHandler(trace=trace, exporter=_get_exporter())


def _finish_trace(trace: TraceEvent) -> None:
    trace.ended_at = _now()
    trace.total_latency_ms = _ms(trace.started_at, trace.ended_at)
    exporter = _get_exporter()
    fire_and_forget(lambda t=trace: exporter.update_trace(t))
    ctx.clear_active_trace()


class observe:
    """
    Decorator that wraps a function (or callable) with ai-observer telemetry.

    Usage:
        @observe(session_id="my-session", tags={"env": "prod"})
        def run(...): ...

        @observe()
        async def run_async(...): ...

        result = observe(chain.invoke)({"input": "hello"})
    """

    def __new__(cls, fn: Optional[Callable] = None, *, session_id: Optional[str] = None, tags: Optional[dict] = None):
        # Called as @observe (no parens) or observe(callable)
        if callable(fn):
            instance = super().__new__(cls)
            instance.__init__(session_id=session_id, tags=tags or {})
            return instance(fn)
        # Called as @observe() or @observe(session_id=...) -- return decorator
        instance = super().__new__(cls)
        return instance

    def __init__(self, fn: Optional[Callable] = None, *, session_id: Optional[str] = None, tags: Optional[dict] = None):
        self._session_id = session_id
        self._tags = tags or {}

    def __call__(self, fn: Callable) -> Callable:
        if inspect.isasyncgenfunction(fn):
            return self._wrap_async_gen(fn)
        elif asyncio.iscoroutinefunction(fn):
            return self._wrap_async(fn)
        elif inspect.isgeneratorfunction(fn):
            return self._wrap_sync_gen(fn)
        else:
            return self._wrap_sync(fn)

    # ------------------------------------------------------------------
    # Sync
    # ------------------------------------------------------------------

    def _wrap_sync(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            session, trace, handler = self._setup()
            token = var_child_runnable_config.set({"callbacks": [handler]})
            try:
                result = fn(*args, **kwargs)
                return result
            except Exception:
                trace.status = "error"
                raise
            finally:
                var_child_runnable_config.reset(token)
                _finish_trace(trace)
        return wrapper

    def _wrap_sync_gen(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            session, trace, handler = self._setup()
            token = var_child_runnable_config.set({"callbacks": [handler]})
            try:
                yield from fn(*args, **kwargs)
            except Exception:
                trace.status = "error"
                raise
            finally:
                var_child_runnable_config.reset(token)
                _finish_trace(trace)
        return wrapper

    # ------------------------------------------------------------------
    # Async
    # ------------------------------------------------------------------

    def _wrap_async(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            session, trace, handler = self._setup()
            token = var_child_runnable_config.set({"callbacks": [handler]})
            try:
                result = await fn(*args, **kwargs)
                return result
            except Exception:
                trace.status = "error"
                raise
            finally:
                var_child_runnable_config.reset(token)
                _finish_trace(trace)
        return wrapper

    def _wrap_async_gen(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            session, trace, handler = self._setup()
            token = var_child_runnable_config.set({"callbacks": [handler]})
            try:
                async for chunk in fn(*args, **kwargs):
                    yield chunk
            except Exception:
                trace.status = "error"
                raise
            finally:
                var_child_runnable_config.reset(token)
                _finish_trace(trace)
        return wrapper

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _setup(self):
        exporter = _get_exporter()
        session = _make_session(self._session_id, self._tags)
        trace = _make_trace(session.id, self._tags)
        ctx.set_active_trace(trace.id, session.id)
        handler = _build_handler(trace)
        fire_and_forget(lambda s=session: exporter.upsert_session(s))
        fire_and_forget(lambda t=trace: exporter.insert_trace(t))
        return session, trace, handler

    # ------------------------------------------------------------------
    # @observe.tool
    # ------------------------------------------------------------------

    @staticmethod
    def tool(fn: Callable) -> Callable:
        """
        Decorator for standalone tool functions (outside LangChain chains).
        Associates the call with the active trace if one exists, or creates
        a standalone trace automatically.
        """
        if asyncio.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                call, exporter, standalone_trace = _tool_setup(fn, args, kwargs)
                try:
                    result = await fn(*args, **kwargs)
                    _tool_finish(call, result, exporter)
                    return result
                except Exception as exc:
                    _tool_error(call, exc, exporter)
                    raise
                finally:
                    if standalone_trace:
                        _finish_trace(standalone_trace)
            return async_wrapper
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args, **kwargs):
                call, exporter, standalone_trace = _tool_setup(fn, args, kwargs)
                try:
                    result = fn(*args, **kwargs)
                    _tool_finish(call, result, exporter)
                    return result
                except Exception as exc:
                    _tool_error(call, exc, exporter)
                    raise
                finally:
                    if standalone_trace:
                        _finish_trace(standalone_trace)
            return sync_wrapper


# ------------------------------------------------------------------
# Tool helper functions
# ------------------------------------------------------------------

def _tool_setup(fn: Callable, args: tuple, kwargs: dict):
    import inspect as _inspect
    exporter = _get_exporter()
    cfg = get_config()

    trace_id = ctx.get_active_trace_id()
    standalone_trace = None

    if trace_id is None:
        # No active trace -- create a standalone one
        session = _make_session(None, {})
        standalone_trace = _make_trace(session.id, {})
        ctx.set_active_trace(standalone_trace.id, session.id)
        trace_id = standalone_trace.id
        fire_and_forget(lambda s=session: exporter.upsert_session(s))
        fire_and_forget(lambda t=standalone_trace: exporter.insert_trace(t))

    # Build tool_input from function args
    try:
        sig = _inspect.signature(fn)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        raw_input = dict(bound.arguments)
    except Exception:
        raw_input = {"args": str(args), "kwargs": str(kwargs)}

    tool_input = (
        _redact_tool(raw_input, cfg.redact_fields) if cfg.log_tool_inputs else None
    )

    call = ToolCallEvent(
        id=str(uuid.uuid4()),
        trace_id=trace_id,
        llm_call_id=ctx.get_active_llm_run_id(),
        tool_name=fn.__name__,
        tool_input=tool_input,
        started_at=_now(),
    )
    fire_and_forget(lambda c=call: exporter.insert_tool_call(c))
    return call, exporter, standalone_trace


def _tool_finish(call: ToolCallEvent, result: Any, exporter: Any) -> None:
    cfg = get_config()
    call.ended_at = _now()
    call.duration_ms = _ms(call.started_at, call.ended_at)
    if cfg.log_tool_outputs:
        call.tool_output = result if isinstance(result, (dict, list)) else str(result)
    fire_and_forget(lambda c=call: exporter.update_tool_call(c))


def _tool_error(call: ToolCallEvent, exc: Exception, exporter: Any) -> None:
    call.ended_at = _now()
    call.duration_ms = _ms(call.started_at, call.ended_at)
    call.error = str(exc)
    fire_and_forget(lambda c=call: exporter.update_tool_call(c))


def _redact_tool(data: dict, redact_fields: list[str]) -> dict:
    if not redact_fields:
        return data
    return {k: "***REDACTED***" if k in redact_fields else v for k, v in data.items()}


# ------------------------------------------------------------------
# Callback injection helper
# ------------------------------------------------------------------

def _inject_callbacks(fn: Callable, kwargs: dict, handler: ObserverCallbackHandler) -> dict:
    """
    Inject our callback handler into the invocation.

    LangChain Runnables (invoke/ainvoke/stream/astream) accept callbacks via:
      - config={"callbacks": [...]}   <-- langchain-core 0.3+ / 1.x standard
      - callbacks=[...]               <-- legacy / direct kwarg

    We prefer the config path since it propagates through the full chain.
    """
    try:
        sig = inspect.signature(fn)
        params = sig.parameters

        if "config" in params:
            # Merge into existing config dict
            existing_config = kwargs.get("config") or {}
            if isinstance(existing_config, dict):
                existing_callbacks = existing_config.get("callbacks") or []
                kwargs["config"] = {
                    **existing_config,
                    "callbacks": list(existing_callbacks) + [handler],
                }
            # If config is already a RunnableConfig object, wrap it
            else:
                kwargs["config"] = {"callbacks": [handler]}

        elif "callbacks" in params:
            # Legacy direct callbacks kwarg
            existing = kwargs.get("callbacks") or []
            kwargs["callbacks"] = list(existing) + [handler]

    except (ValueError, TypeError):
        pass
    return kwargs



