-- Not IF NOT EXISTS: that needs the right to create schemas even when the schema is there.
DO $$ BEGIN IF to_regnamespace('{schema}') IS NULL THEN CREATE SCHEMA {schema}; END IF; END $$;
CREATE TABLE IF NOT EXISTS {table} (
    request_id text NOT NULL,         -- LiteLLM's; a caller can choose it, and use it again once the router has cleared the call
    started_at timestamptz NOT NULL,
    ended_at timestamptz NOT NULL,
    status text,                      -- success or failure
    call_type text NOT NULL,
    provider text,
    model text NOT NULL,              -- the one that answered
    group_asked text,                 -- NULL: LiteLLM did not record it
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
    cache_hit text,                   -- True when LiteLLM's own cache answered
    scan_seconds double precision,    -- includes the wait for the scanner
    scan_failed boolean,              -- true when the scan could not finish
    failure text,                     -- only of agentgateway's calls: the HTTP status, if one was sent, and the reason
    instructions text,                -- only of agentgateway's calls: the version of the operator's instructions in the call, none without them; NULL: not looked at
    PRIMARY KEY (request_id, started_at)
);
-- A table from before a column. ALTER only then: even one that changes nothing waits for every reader, and each run would.
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_attribute WHERE attrelid = '{table}'::regclass AND attname = 'failure') THEN
        ALTER TABLE {table} ADD COLUMN failure text; END IF;
    IF NOT EXISTS (SELECT FROM pg_attribute WHERE attrelid = '{table}'::regclass AND attname = 'instructions') THEN
        ALTER TABLE {table} ADD COLUMN instructions text; END IF;
END $$;
CREATE INDEX IF NOT EXISTS {name}_started_at ON {table} (started_at);
