"""MySQL exporter using SQLAlchemy async engine + aiomysql."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from ai_observer.db.base import BaseExporter
from ai_observer.models import LLMCallEvent, SessionEvent, ToolCallEvent, TraceEvent


def _j(value: Any) -> Optional[str]:
    """Serialize to JSON string, return None if value is None."""
    if value is None:
        return None
    try:
        return json.dumps(value, default=str)
    except Exception:
        return str(value)


def _dt(value: Optional[datetime]) -> Optional[str]:
    """Format datetime to MySQL-compatible string with ms precision."""
    if value is None:
        return None
    return value.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # trim to ms


class MySQLExporter(BaseExporter):
    """
    Async MySQL exporter.
    Uses aiomysql driver via SQLAlchemy async engine.
    db_url format: mysql+aiomysql://user:pass@host:3306/dbname
    """

    def __init__(self, db_url: str) -> None:
        # Accept both pymysql and aiomysql URLs, normalise to aiomysql
        self._db_url = db_url.replace("mysql+pymysql://", "mysql+aiomysql://")
        self._engine: Optional[AsyncEngine] = None
        self._session_factory: Optional[sessionmaker] = None

    async def init(self) -> None:
        self._engine = create_async_engine(
            self._db_url,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            echo=False,
        )
        self._session_factory = sessionmaker(
            self._engine, class_=AsyncSession, expire_on_commit=False
        )
        await self._create_tables()

    async def _create_tables(self) -> None:
        stmts = [
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id             VARCHAR(36)   NOT NULL PRIMARY KEY,
                name           VARCHAR(128),
                auto_generated BOOLEAN       NOT NULL DEFAULT FALSE,
                created_at     DATETIME(3)   NOT NULL,
                tags           JSON,
                total_traces   INT           NOT NULL DEFAULT 0,
                total_tokens   INT           NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS traces (
                id                  VARCHAR(36)  NOT NULL PRIMARY KEY,
                session_id          VARCHAR(36)  NOT NULL,
                started_at          DATETIME(3)  NOT NULL,
                ended_at            DATETIME(3),
                total_latency_ms    INT,
                llm_call_count      INT          NOT NULL DEFAULT 0,
                tool_call_count     INT          NOT NULL DEFAULT 0,
                total_input_tokens  INT          NOT NULL DEFAULT 0,
                total_output_tokens INT          NOT NULL DEFAULT 0,
                total_tokens        INT          NOT NULL DEFAULT 0,
                status              VARCHAR(16)  NOT NULL DEFAULT 'success',
                tags                JSON,
                CONSTRAINT fk_traces_session FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS llm_calls (
                id                      VARCHAR(36)  NOT NULL PRIMARY KEY,
                trace_id                VARCHAR(36)  NOT NULL,
                call_index              INT,
                model_name              VARCHAR(128),
                deployment_name         VARCHAR(128),
                is_streaming            BOOLEAN      NOT NULL DEFAULT FALSE,
                input_tokens            INT,
                output_tokens           INT,
                total_tokens            INT,
                cache_read_tokens       INT,
                cache_creation_tokens   INT,
                reasoning_tokens        INT,
                finish_reason           VARCHAR(32),
                latency_ms              INT,
                first_token_latency_ms  INT,
                chunk_count             INT          NOT NULL DEFAULT 0,
                started_at              DATETIME(3),
                ended_at                DATETIME(3),
                error                   TEXT,
                status                  VARCHAR(16)  NOT NULL DEFAULT 'success',
                CONSTRAINT fk_llm_calls_trace FOREIGN KEY (trace_id) REFERENCES traces(id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS tool_calls (
                id           VARCHAR(36)  NOT NULL PRIMARY KEY,
                trace_id     VARCHAR(36)  NOT NULL,
                llm_call_id  VARCHAR(36),
                tool_name    VARCHAR(128) NOT NULL,
                tool_input   JSON,
                tool_output  JSON,
                duration_ms  INT,
                started_at   DATETIME(3),
                ended_at     DATETIME(3),
                error        TEXT,
                CONSTRAINT fk_tool_calls_trace FOREIGN KEY (trace_id) REFERENCES traces(id)
            )
            """,
        ]
        index_stmts = [
            "CREATE INDEX IF NOT EXISTS idx_traces_session    ON traces(session_id, started_at)",
            "CREATE INDEX IF NOT EXISTS idx_traces_started_at ON traces(started_at)",
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_trace   ON llm_calls(trace_id, started_at)",
            "CREATE INDEX IF NOT EXISTS idx_tool_calls_trace  ON tool_calls(trace_id, started_at)",
        ]
        async with self._engine.begin() as conn:
            for stmt in stmts:
                await conn.execute(text(stmt))
            for stmt in index_stmts:
                try:
                    await conn.execute(text(stmt))
                except Exception:
                    pass  # index may already exist on older MySQL versions

    # ------------------------------------------------------------------
    # Session
    # ------------------------------------------------------------------

    async def upsert_session(self, session: SessionEvent) -> None:
        sql = text("""
            INSERT INTO sessions (id, name, auto_generated, created_at, tags, total_traces, total_tokens)
            VALUES (:id, :name, :auto_generated, :created_at, :tags, :total_traces, :total_tokens)
            ON DUPLICATE KEY UPDATE
                total_traces = VALUES(total_traces),
                total_tokens = VALUES(total_tokens)
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, {
                "id": session.id,
                "name": session.name,
                "auto_generated": session.auto_generated,
                "created_at": _dt(session.created_at),
                "tags": _j(session.tags),
                "total_traces": session.total_traces,
                "total_tokens": session.total_tokens,
            })

    # ------------------------------------------------------------------
    # Trace
    # ------------------------------------------------------------------

    async def insert_trace(self, trace: TraceEvent) -> None:
        sql = text("""
            INSERT INTO traces
                (id, session_id, started_at, status, tags,
                 llm_call_count, tool_call_count,
                 total_input_tokens, total_output_tokens, total_tokens)
            VALUES
                (:id, :session_id, :started_at, :status, :tags,
                 :llm_call_count, :tool_call_count,
                 :total_input_tokens, :total_output_tokens, :total_tokens)
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, {
                "id": trace.id,
                "session_id": trace.session_id,
                "started_at": _dt(trace.started_at),
                "status": trace.status,
                "tags": _j(trace.tags),
                "llm_call_count": trace.llm_call_count,
                "tool_call_count": trace.tool_call_count,
                "total_input_tokens": trace.total_input_tokens,
                "total_output_tokens": trace.total_output_tokens,
                "total_tokens": trace.total_tokens,
            })

    async def update_trace(self, trace: TraceEvent) -> None:
        sql = text("""
            UPDATE traces SET
                ended_at            = :ended_at,
                total_latency_ms    = :total_latency_ms,
                llm_call_count      = :llm_call_count,
                tool_call_count     = :tool_call_count,
                total_input_tokens  = :total_input_tokens,
                total_output_tokens = :total_output_tokens,
                total_tokens        = :total_tokens,
                status              = :status
            WHERE id = :id
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, {
                "id": trace.id,
                "ended_at": _dt(trace.ended_at),
                "total_latency_ms": trace.total_latency_ms,
                "llm_call_count": trace.llm_call_count,
                "tool_call_count": trace.tool_call_count,
                "total_input_tokens": trace.total_input_tokens,
                "total_output_tokens": trace.total_output_tokens,
                "total_tokens": trace.total_tokens,
                "status": trace.status,
            })

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    async def insert_llm_call(self, call: LLMCallEvent) -> None:
        sql = text("""
            INSERT INTO llm_calls
                (id, trace_id, call_index, model_name, deployment_name,
                 is_streaming, input_tokens, output_tokens, total_tokens,
                 cache_read_tokens, cache_creation_tokens, reasoning_tokens,
                 finish_reason, latency_ms, first_token_latency_ms, chunk_count,
                 started_at, ended_at, error, status)
            VALUES
                (:id, :trace_id, :call_index, :model_name, :deployment_name,
                 :is_streaming, :input_tokens, :output_tokens, :total_tokens,
                 :cache_read_tokens, :cache_creation_tokens, :reasoning_tokens,
                 :finish_reason, :latency_ms, :first_token_latency_ms, :chunk_count,
                 :started_at, :ended_at, :error, :status)
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, self._llm_call_params(call))

    async def update_llm_call(self, call: LLMCallEvent) -> None:
        sql = text("""
            UPDATE llm_calls SET
                input_tokens           = :input_tokens,
                output_tokens          = :output_tokens,
                total_tokens           = :total_tokens,
                cache_read_tokens      = :cache_read_tokens,
                cache_creation_tokens  = :cache_creation_tokens,
                reasoning_tokens       = :reasoning_tokens,
                finish_reason          = :finish_reason,
                latency_ms             = :latency_ms,
                first_token_latency_ms = :first_token_latency_ms,
                chunk_count            = :chunk_count,
                ended_at               = :ended_at,
                error                  = :error,
                status                 = :status
            WHERE id = :id
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, self._llm_call_params(call))

    def _llm_call_params(self, call: LLMCallEvent) -> dict:
        return {
            "id": call.id,
            "trace_id": call.trace_id,
            "call_index": call.call_index,
            "model_name": call.model_name,
            "deployment_name": call.deployment_name,
            "is_streaming": call.is_streaming,
            "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens,
            "total_tokens": call.total_tokens,
            "cache_read_tokens": call.cache_read_tokens,
            "cache_creation_tokens": call.cache_creation_tokens,
            "reasoning_tokens": call.reasoning_tokens,
            "finish_reason": call.finish_reason,
            "latency_ms": call.latency_ms,
            "first_token_latency_ms": call.first_token_latency_ms,
            "chunk_count": call.chunk_count,
            "started_at": _dt(call.started_at),
            "ended_at": _dt(call.ended_at),
            "error": call.error,
            "status": call.status,
        }

    # ------------------------------------------------------------------
    # Tool call
    # ------------------------------------------------------------------

    async def insert_tool_call(self, call: ToolCallEvent) -> None:
        sql = text("""
            INSERT INTO tool_calls
                (id, trace_id, llm_call_id, tool_name, tool_input,
                 tool_output, duration_ms, started_at, ended_at, error)
            VALUES
                (:id, :trace_id, :llm_call_id, :tool_name, :tool_input,
                 :tool_output, :duration_ms, :started_at, :ended_at, :error)
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, self._tool_call_params(call))

    async def update_tool_call(self, call: ToolCallEvent) -> None:
        sql = text("""
            UPDATE tool_calls SET
                tool_output = :tool_output,
                duration_ms = :duration_ms,
                ended_at    = :ended_at,
                error       = :error
            WHERE id = :id
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, self._tool_call_params(call))

    def _tool_call_params(self, call: ToolCallEvent) -> dict:
        return {
            "id": call.id,
            "trace_id": call.trace_id,
            "llm_call_id": call.llm_call_id,
            "tool_name": call.tool_name,
            "tool_input": _j(call.tool_input),
            "tool_output": _j(call.tool_output) if call.tool_output is not None else None,
            "duration_ms": call.duration_ms,
            "started_at": _dt(call.started_at),
            "ended_at": _dt(call.ended_at),
            "error": call.error,
        }

    async def close(self) -> None:
        if self._engine:
            await self._engine.dispose()
