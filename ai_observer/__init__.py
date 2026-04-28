"""
ai-observer — transparent telemetry decorator for LangChain (langchain-core 0.3.x).

Quick start:
    from ai_observer import configure, observe, ObserverSession

    configure(db_url="mysql+aiomysql://user:pass@host:3306/ai_observer")

    @observe(session_id="my-session", tags={"env": "prod"})
    def run(input: str):
        return chain.invoke({"input": input})
"""
from ai_observer.config import configure, get_config
from ai_observer.decorator import observe
from ai_observer.session import ObserverSession

__all__ = ["configure", "get_config", "observe", "ObserverSession"]
__version__ = "0.1.0"
