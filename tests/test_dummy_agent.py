"""Dummy agent test for ai-observer -- no API keys, no real DB needed."""
from __future__ import annotations
import asyncio, time
from typing import Any, List, Optional
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool as lc_tool
import ai_observer.decorator as dec_module
from ai_observer import ObserverSession, configure, observe
from tests.mock_exporter import MockExporter

MOCK = MockExporter()
dec_module._exporter = MOCK
configure(db_url="mysql+aiomysql://mock:mock@localhost/mock", log_tool_inputs=True, log_tool_outputs=True, redact_fields=["secret"])


class FakeChatModel(BaseChatModel):
    call_count: int = 0
    @property
    def _llm_type(self): return "fake-chat-model"
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.call_count += 1
        if self.call_count == 1:
            msg = AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "search", "args": {"query": "LangChain"}, "type": "tool_call"}],
                usage_metadata=UsageMetadata(input_tokens=120, output_tokens=30, total_tokens=150),
                response_metadata={"finish_reason": "tool_calls", "model_name": "fake-gpt-4o"},
            )
        else:
            msg = AIMessage(
                content="LangChain observability is great.",
                usage_metadata=UsageMetadata(input_tokens=200, output_tokens=50, total_tokens=250),
                response_metadata={"finish_reason": "stop", "model_name": "fake-gpt-4o"},
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@lc_tool
def search(query: str) -> str:
    """Search the web."""
    time.sleep(0.01)
    return f"Results for: {query}"

@lc_tool
def calculator(expression: str) -> str:
    """Evaluate math."""
    try: return str(eval(expression, {"__builtins__": {}}))
    except Exception as e: return f"Error: {e}"

TOOLS = {"search": search, "calculator": calculator}

def run_agent(llm, user_input):
    msgs = [HumanMessage(content=user_input)]
    for _ in range(5):
        resp = llm.invoke(msgs)
        msgs.append(resp)
        if not resp.tool_calls: return resp.content
        for tc in resp.tool_calls:
            fn = TOOLS.get(tc["name"])
            result = fn.invoke(tc["args"]) if fn else "unknown"
            msgs.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    return "max iterations"

@observe.tool
def standalone_lookup(term: str, secret: str = "hidden") -> dict:
    time.sleep(0.005)
    return {"term": term, "result": f"Definition of {term}"}

@observe.tool
async def async_standalone_lookup(term: str) -> str:
    await asyncio.sleep(0.005)
    return f"Async result for {term}"

def _drain(): time.sleep(0.3)


def test_sync_invoke_captures_llm_call():
    llm = FakeChatModel(call_count=0)
    @observe(session_id="test-sync", tags={"test": "sync"})
    def run(q): return llm.invoke([HumanMessage(content=q)])
    result = run("Hello")
    _drain()
    assert isinstance(result, AIMessage)
    traces = [t for t in MOCK.traces.values() if t.session_id == "test-sync"]
    assert len(traces) >= 1
    trace = traces[-1]
    assert trace.status == "success"
    assert trace.total_latency_ms is not None
    llm_calls = [c for c in MOCK.llm_calls.values() if c.trace_id == trace.id]
    assert len(llm_calls) >= 1
    c = llm_calls[0]
    assert c.input_tokens == 120
    assert c.output_tokens == 30
    assert c.total_tokens == 150
    assert c.status == "success"
    assert c.finish_reason == "tool_calls"
    print(f"\n  trace={trace.id[:8]} tokens={trace.total_tokens} finish={c.finish_reason}")


def test_session_auto_generated():
    llm = FakeChatModel(call_count=0)
    @observe()
    def run_auto(): return llm.invoke([HumanMessage(content="hi")])
    run_auto()
    _drain()
    auto = [s for s in MOCK.sessions.values() if s.auto_generated]
    assert len(auto) >= 1
    assert auto[-1].name == "__auto__"
    print(f"\n  auto session id={auto[-1].id[:8]}")


def test_tool_calls_captured_via_callback():
    llm = FakeChatModel(call_count=0)
    before = len(MOCK.tool_calls)
    @observe(session_id="test-agent")
    def go(q): return run_agent(llm, q)
    go("Search for LangChain observability")
    _drain()
    new = list(MOCK.tool_calls.values())[before:]
    assert len(new) >= 1
    sc = next((c for c in new if c.tool_name == "search"), None)
    assert sc is not None
    assert sc.duration_ms is not None
    assert sc.tool_input is not None
    print(f"\n  tool={sc.tool_name} input={sc.tool_input} duration={sc.duration_ms}ms")


def test_multiple_llm_calls_in_one_trace():
    llm = FakeChatModel(call_count=0)
    @observe(session_id="test-multi-llm")
    def go(q): return run_agent(llm, q)
    go("Search and answer")
    _drain()
    traces = [t for t in MOCK.traces.values() if t.session_id == "test-multi-llm"]
    assert len(traces) >= 1
    t = traces[-1]
    assert t.llm_call_count == 2
    assert t.total_tokens == 400
    print(f"\n  llm_calls={t.llm_call_count} total_tokens={t.total_tokens}")


def test_standalone_observe_tool_sync():
    before = len(MOCK.tool_calls)
    result = standalone_lookup(term="observability", secret="my-secret")
    _drain()
    assert result["term"] == "observability"
    c = list(MOCK.tool_calls.values())[before]
    assert c.tool_name == "standalone_lookup"
    assert c.duration_ms is not None
    assert c.tool_input.get("secret") == "***REDACTED***"
    assert c.tool_input.get("term") == "observability"
    print(f"\n  tool={c.tool_name} input={c.tool_input}")


def test_standalone_observe_tool_async():
    before = len(MOCK.tool_calls)
    result = asyncio.run(async_standalone_lookup(term="async-test"))
    _drain()
    assert "async-test" in result
    c = list(MOCK.tool_calls.values())[before]
    assert c.tool_name == "async_standalone_lookup"
    assert c.duration_ms is not None
    print(f"\n  tool={c.tool_name} duration={c.duration_ms}ms")


def test_observer_session_context_manager():
    llm1, llm2 = FakeChatModel(call_count=0), FakeChatModel(call_count=0)
    with ObserverSession(session_id="batch-session") as session:
        sid = session.session_id
        @observe(session_id=sid)
        def c1(): return llm1.invoke([HumanMessage(content="call 1")])
        @observe(session_id=sid)
        def c2(): return llm2.invoke([HumanMessage(content="call 2")])
        c1(); c2()
    _drain()
    session_traces = [t for t in MOCK.traces.values() if t.session_id == sid]
    assert len(session_traces) >= 2
    print(f"\n  session={sid[:8]} traces={len(session_traces)}")


def test_error_trace():
    @observe(session_id="test-error")
    def broken(): raise ValueError("something went wrong")
    with pytest.raises(ValueError, match="something went wrong"):
        broken()
    _drain()
    err = [t for t in MOCK.traces.values() if t.status == "error"]
    assert len(err) >= 1
    print(f"\n  error trace status={err[-1].status}")


def test_async_invoke():
    llm = FakeChatModel(call_count=0)
    @observe(session_id="test-async")
    async def go(q): return await llm.ainvoke([HumanMessage(content=q)])
    result = asyncio.run(go("async question"))
    _drain()
    assert isinstance(result, AIMessage)
    traces = [t for t in MOCK.traces.values() if t.session_id == "test-async"]
    assert len(traces) >= 1
    assert traces[-1].total_tokens > 0
    print(f"\n  trace={traces[-1].id[:8]} tokens={traces[-1].total_tokens}")


def test_final_dump():
    MOCK.dump()
    assert True
