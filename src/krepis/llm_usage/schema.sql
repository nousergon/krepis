CREATE SCHEMA IF NOT EXISTS {schema};
CREATE TABLE IF NOT EXISTS {table} (
    day date NOT NULL,
    source text NOT NULL,             -- router, trace, or ALL for the day's total
    category text NOT NULL,           -- ALL on a total; sum only the rows below the totals
    model text NOT NULL,
    state text NOT NULL CHECK (state IN ('complete', 'partial')),
    day_start timestamptz NOT NULL,
    day_end timestamptz NOT NULL,
    written_at timestamptz NOT NULL DEFAULT now(),
    kept_at timestamptz,              -- on the day's total: when a source was first seen to hold less than is stored
    reported_at timestamptz,          -- on the day's total: when a check record named the day as partial or kept
    first_call_at timestamptz,        -- on a source's total: its first call read
    calls_seen bigint,                -- on a source's total: calls read, with traced ones the router row counts
    calls bigint,                     -- NULL: the source held no call, so its usage is unknown
    calls_failed bigint,
    calls_unknown bigint,             -- no outcome, or one that is not known here
    calls_unpriced bigint,            -- did not fail and has no proven cost, so spend_usd is a floor
    calls_fallback bigint,            -- NULL here and below: no call reported it
    runs bigint,
    input_tokens bigint,
    output_tokens bigint,
    cached_tokens bigint,
    input_tokens_p50 double precision,
    input_tokens_p95 double precision,
    input_tokens_max bigint,
    output_tokens_p95 double precision,
    latency_ms_p50 double precision,  -- latency covers successful calls only
    latency_ms_p95 double precision,
    spend_usd double precision,
    PRIMARY KEY (day, source, category, model)
);
