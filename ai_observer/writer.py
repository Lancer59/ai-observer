"""
Async fire-and-forget write queue.

All DB writes go through here so they never block the observed call.
For sync call paths, we schedule writes via the running event loop
(or a background thread loop if no loop is running).
"""
from __future__ import annotations

import asyncio
import sys
import threading
from typing import Awaitable, Callable, Optional

from ai_observer.config import get_config

# Background event loop used when the caller is in a sync context
_bg_loop: Optional[asyncio.AbstractEventLoop] = None
_bg_thread: Optional[threading.Thread] = None
_bg_lock = threading.Lock()


def _get_or_create_bg_loop() -> asyncio.AbstractEventLoop:
    global _bg_loop, _bg_thread
    with _bg_lock:
        if _bg_loop is None or not _bg_loop.is_running():
            _bg_loop = asyncio.new_event_loop()
            _bg_thread = threading.Thread(
                target=_bg_loop.run_forever, daemon=True, name="ai-observer-writer"
            )
            _bg_thread.start()
    return _bg_loop


def fire_and_forget(coro_fn: Callable[[], Awaitable[None]]) -> None:
    """
    Schedule an async DB write without awaiting it.
    Works from both sync and async contexts.
    """
    try:
        loop = asyncio.get_running_loop()
        # We're inside an async context — schedule as a task
        loop.create_task(_safe_run(coro_fn))
    except RuntimeError:
        # No running loop — use the background loop
        bg = _get_or_create_bg_loop()
        asyncio.run_coroutine_threadsafe(_safe_run(coro_fn), bg)


async def _safe_run(coro_fn: Callable[[], Awaitable[None]]) -> None:
    try:
        await coro_fn()
    except Exception as exc:
        print(f"[ai-observer] DB write failed: {exc}", file=sys.stderr)
