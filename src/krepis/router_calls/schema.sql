CREATE SCHEMA IF NOT EXISTS {schema};
CREATE TABLE IF NOT EXISTS {table} (
    request_id text PRIMARY KEY,      -- LiteLLM's; a caller can choose it
    started_at timestamptz NOT NULL,
    ended_at timestamptz NOT NULL,
    status text,                      -- success or failure
    call_type text NOT NULL,
    provider text,
    model text NOT NULL,              -- the one that answered
    group_asked text,                 -- NULL: a fallback answered, and LiteLLM did not record for which group
    app text,                         -- the router key's name
    callsite text,                    -- this and the next three: as the caller declared them
    trace_id text,
    span_id text,
    run_id text,
    fallbacks integer,                -- NULL: not recorded
    spend_usd double precision NOT NULL,
    input_tokens bigint NOT NULL,
    output_tokens bigint NOT NULL,
    total_tokens bigint NOT NULL,
    cached_tokens bigint,             -- NULL: not reported
    cache_hit text                    -- True when LiteLLM's own cache answered
);
CREATE INDEX IF NOT EXISTS {name}_started_at ON {table} (started_at);
