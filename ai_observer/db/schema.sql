-- ai-observer MySQL schema
-- All timestamps are UTC DATETIME(3) (millisecond precision)

CREATE TABLE IF NOT EXISTS sessions (
    id             VARCHAR(36)   NOT NULL PRIMARY KEY,
    name           VARCHAR(128),                          -- "__auto__" if auto-generated
    auto_generated BOOLEAN       NOT NULL DEFAULT FALSE,
    created_at     DATETIME(3)   NOT NULL,
    tags           JSON,
    total_traces   INT           NOT NULL DEFAULT 0,
    total_tokens   INT           NOT NULL DEFAULT 0
);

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
);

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
);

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
);

-- Indexes for dashboard / aggregation queries
CREATE INDEX IF NOT EXISTS idx_traces_session     ON traces(session_id, started_at);
CREATE INDEX IF NOT EXISTS idx_traces_started_at  ON traces(started_at);
CREATE INDEX IF NOT EXISTS idx_llm_calls_trace    ON llm_calls(trace_id, started_at);
CREATE INDEX IF NOT EXISTS idx_tool_calls_trace   ON tool_calls(trace_id, started_at);
