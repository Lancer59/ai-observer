# ai-observer

Transparent telemetry decorator for LangChain. Drop `@observe` on any function that calls a chain or model and get full visibility into token usage, tool calls, latency, and costs — persisted to MySQL, no changes to your existing code required.

Built against **langchain-core 0.3.x** (tested on 1.2.x).

---

## Features

- Token counts (`input`, `output`, `total`, `cache_read`, `cache_creation`, `reasoning`) via `AIMessage.usage_metadata`
- Tool call capture — both LangChain-native tools and standalone `@observe.tool` functions
- Multi-LLM-call traces — all calls within one `@observe` invocation grouped under a single trace
- Streaming support — auto-detected, writes a partial record then updates on final chunk
- Async-first — all DB writes are fire-and-forget via `asyncio.create_task` / background thread loop
- Session grouping — `ObserverSession` context manager for batching multiple traces
- Auto-generated sessions tagged with `__auto__` marker
- Field redaction for sensitive tool inputs
- MySQL storage with dashboard-ready schema (normalized, indexed)
- Extensible `BaseExporter` interface for future backends

---

## Installation

```bash
pip install ai-observer
```

Or from source:

```bash
git clone https://github.com/your-org/ai-observer
cd ai-observer
pip install -e ".[dev]"
```

**Dependencies:**
```
langchain-core>=0.3.9
sqlalchemy>=2.0
aiomysql>=0.2.0
pymysql>=1.1.0
```

---

## Quick Start

```python
from ai_observer import configure, observe

configure(db_url="mysql+aiomysql://user:pass@localhost:3306/ai_observer")

@observe(session_id="my-session", tags={"env": "prod"})
def run(user_input: str):
    return chain.invoke({"input": user_input})
```

That's it. Every `llm.invoke()`, `chain.invoke()`, or tool call inside `run()` is automatically captured.

---

## Usage

### Basic decorator

```python
from ai_observer import observe

# With session and tags
@observe(session_id="prod-run", tags={"env": "prod", "version": "2.1"})
def run(q: str):
    return chain.invoke({"input": q})

# No args — session auto-generated, tagged __auto__
@observe()
def run_simple(q: str):
    return llm.invoke([HumanMessage(content=q)])

# Inline wrap (no decorator syntax)
result = observe(chain.invoke)({"input": "hello"})
```

### Async

```python
@observe(session_id="async-session")
async def run_async(q: str):
    return await chain.ainvoke({"input": q})
```

### Streaming (auto-detected)

```python
@observe()
def run_stream(q: str):
    for chunk in chain.stream({"input": q}):
        yield chunk

@observe()
async def run_astream(q: str):
    async for chunk in chain.astream({"input": q}):
        yield chunk
```

### Standalone tool observation

```python
from ai_observer import observe

@observe.tool
def search(query: str) -> str:
    return requests.get(f"https://api.example.com/search?q={query}").text

@observe.tool
async def fetch_data(url: str) -> dict:
    async with aiohttp.ClientSession() as s:
        async with s.get(url) as r:
            return await r.json()
```

`@observe.tool` associates the call with the active trace if one exists (via `contextvars`). If called outside any `@observe` trace, it creates a standalone trace automatically.

### Session context manager

```python
from ai_observer import ObserverSession

with ObserverSession(session_id="batch-run", tags={"job": "nightly"}) as session:
    for item in items:
        chain.invoke({"input": item})

print(session.summary())
# {
#   "session_id": "batch-run",
#   "total_traces": 42,
#   "total_tokens": 18400,
#   "avg_latency_ms": 820,
#   "models_used": ["gpt-4o"]
# }
```

---

## Configuration

```python
from ai_observer import configure

configure(
    db_url="mysql+aiomysql://user:pass@host:3306/ai_observer",
    log_tool_inputs=True,       # capture tool inputs (default: True)
    log_tool_outputs=True,      # capture tool outputs (default: True)
    redact_fields=["api_key", "password", "secret"],  # redacted to ***REDACTED***
    write_queue_max_size=1000,  # max pending async DB writes
)
```

Call `configure()` once at application startup before any `@observe` usage.

---

## Database Schema

Tables are created automatically on first use. No migration needed.

```
sessions      — one row per session (user-provided or auto-generated)
traces        — one row per @observe invocation
llm_calls     — one row per LLM call within a trace
tool_calls    — one row per tool invocation within a trace
```

See [`ai_observer/db/schema.sql`](ai_observer/db/schema.sql) for the full DDL.

The schema is designed to support a future web dashboard — all tables are indexed for time-series and aggregation queries (token usage over time, cost by model, tool error rates, etc.).

---

## What Gets Captured

| Field | Source |
|---|---|
| `input_tokens` | `AIMessage.usage_metadata.input_tokens` |
| `output_tokens` | `AIMessage.usage_metadata.output_tokens` |
| `cache_read_tokens` | `usage_metadata.input_token_details.cache_read` |
| `reasoning_tokens` | `usage_metadata.output_token_details.reasoning` |
| `finish_reason` | `AIMessage.response_metadata.finish_reason` |
| `model_name` | `serialized["name"]` from callback |
| `latency_ms` | wall-clock time per LLM call |
| `first_token_latency_ms` | time to first token (streaming) |
| `tool_name`, `tool_input`, `tool_output` | `on_tool_start` / `on_tool_end` callbacks |

---

## How It Works

`@observe` sets LangChain's `var_child_runnable_config` context variable with an `ObserverCallbackHandler` before your function runs. This causes every `llm.invoke()`, `chain.invoke()`, and tool call inside the function to automatically receive the callback — no changes to your code needed.

```
@observe
  └── sets var_child_runnable_config(callbacks=[ObserverCallbackHandler])
        └── llm.invoke() picks up callbacks automatically
              ├── on_chat_model_start → insert llm_calls row (status=partial)
              ├── on_llm_new_token   → increment chunk_count, record TTFT
              └── on_llm_end         → update llm_calls row with token counts
```

All DB writes go through an async fire-and-forget queue — zero latency added to your observed calls.

---

## Project Structure

```
ai_observer/
├── __init__.py       public API: observe, configure, ObserverSession
├── config.py         configure() singleton
├── context.py        contextvars (trace_id, session_id, llm_run_id)
├── models.py         TraceEvent, LLMCallEvent, ToolCallEvent, SessionEvent
├── callback.py       BaseCallbackHandler -- all LangChain lifecycle hooks
├── decorator.py      @observe + @observe.tool (sync/async/stream auto-detected)
├── session.py        ObserverSession context manager
├── writer.py         async fire-and-forget write queue
└── db/
    ├── base.py       BaseExporter ABC
    ├── mysql.py      MySQLExporter (aiomysql + SQLAlchemy async)
    └── schema.sql    raw DDL
tests/
├── mock_exporter.py  in-memory exporter for testing
└── test_dummy_agent.py  full integration test (no API key / DB needed)
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Tests use a `MockExporter` (in-memory) and a `FakeChatModel` — no API keys or MySQL instance required.

---

## Roadmap

- [ ] Web dashboard (sessions, token usage over time, cost estimation)
- [ ] PostgreSQL / SQLite exporters
- [ ] OpenTelemetry exporter
- [ ] LangGraph support
- [ ] Streaming token count accuracy improvements
