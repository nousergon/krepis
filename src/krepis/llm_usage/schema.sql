-- Not IF NOT EXISTS: that needs the right to create schemas even when the schema is there.
DO $$ BEGIN IF to_regnamespace('{schema}') IS NULL THEN CREATE SCHEMA {schema}; END IF; END $$;
CREATE TABLE IF NOT EXISTS {table} (
    day date NOT NULL,
    source text NOT NULL,             -- router, trace, or ALL for the day's total
    category text NOT NULL,           -- ALL on a total; sum only the rows below the totals
    model text NOT NULL,
    app text NOT NULL,                -- the router key's name, else the configured category of the call site, or unknown
    state text NOT NULL CHECK (state IN ('complete', 'partial')),
    day_start timestamptz NOT NULL,
    day_end timestamptz NOT NULL,
    written_at timestamptz NOT NULL DEFAULT now(),
    calls_elsewhere bigint,           -- on a source's total only: calls it also holds that count in the router's rows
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
    PRIMARY KEY (day, source, category, model, app)
);
-- A table from before `app`: its stored days did not record one, and the recent ones are computed again.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_attribute WHERE attrelid = '{table}'::regclass AND attname = 'app') THEN
        ALTER TABLE {table} ADD app text NOT NULL DEFAULT 'unknown';
        UPDATE {table} SET app = 'ALL' WHERE category = 'ALL';
        EXECUTE (SELECT format('ALTER TABLE {table} DROP CONSTRAINT %I', conname) FROM pg_constraint
                 WHERE conrelid = '{table}'::regclass AND contype = 'p');
        ALTER TABLE {table} ALTER app DROP DEFAULT, ADD PRIMARY KEY (day, source, category, model, app);
    END IF;
END $$;
-- What a console reads, by name and column. A view runs with its owner's rights, so a login that may read only the
-- console's schema needs no grant on the table.
DO $$ BEGIN IF to_regnamespace('{console_schema}') IS NULL THEN CREATE SCHEMA {console_schema}; END IF; END $$;
CREATE OR REPLACE VIEW {view} AS
SELECT day, source, category, model, app, state, calls, calls_failed, calls_unknown, calls_unpriced, input_tokens,
       output_tokens, cached_tokens, latency_ms_p50, latency_ms_p95, spend_usd, day_start, day_end, written_at
FROM {table};
