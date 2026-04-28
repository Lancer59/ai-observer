"""Global configuration singleton for ai-observer."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ObserverConfig:
    db_url: str = ""
    log_tool_inputs: bool = True
    log_tool_outputs: bool = True
    redact_fields: list[str] = field(default_factory=list)
    auto_session_id: bool = True
    write_queue_max_size: int = 1000  # max pending async DB writes


_config = ObserverConfig()


def configure(
    db_url: str = "",
    log_tool_inputs: bool = True,
    log_tool_outputs: bool = True,
    redact_fields: Optional[list[str]] = None,
    auto_session_id: bool = True,
    write_queue_max_size: int = 1000,
) -> None:
    """Configure ai-observer. Call once at application startup."""
    global _config
    _config = ObserverConfig(
        db_url=db_url,
        log_tool_inputs=log_tool_inputs,
        log_tool_outputs=log_tool_outputs,
        redact_fields=redact_fields or [],
        auto_session_id=auto_session_id,
        write_queue_max_size=write_queue_max_size,
    )


def get_config() -> ObserverConfig:
    return _config
