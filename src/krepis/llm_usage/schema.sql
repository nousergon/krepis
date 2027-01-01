-- Not IF NOT EXISTS: that needs the right to create schemas even when the schema is there.
DO $$ BEGIN IF to_regnamespace('{schema}') IS NULL THEN CREATE SCHEMA {schema}; END IF; END $$;
CREATE TABLE IF NOT EXISTS {table} (
    day date NOT NULL,
    source text NOT NULL,             -- router, or ALL for the day's total (older days can also have trace rows)
    category text NOT NULL,           -- ALL on a total; sum only the rows below the totals
    model text NOT NULL,
    app text NOT NULL,                -- the router key's name, else the configured category of the call site, or unknown
    state text NOT NULL CHECK (state IN ('complete', 'partial')),
    day_start timestamptz NOT NULL,
    day_end timestamptz NOT NULL,
    written_at timestamptz NOT NULL DEFAULT now(),
    calls_elsewhere bigint,           -- unused, retained for historical exports
    calls bigint,                     -- NULL: the router held no call, so its usage is unknown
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
        EXECUTE (SELECT format('ALTER TABLE {table} DROP CONSTRAINT %%I', conname) FROM pg_constraint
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

-- The router's calls by UTC day and provider, as a provider bills them. The table above has neither: its days start at a
-- configured hour. Nothing is stored, so days older than the router's calls are not here, and today's row still grows.
-- Only the last 35 days, today included: a full read of 90 busy ones took more than 5 seconds.
CREATE OR REPLACE VIEW {console_schema}.router_usage_day AS
SELECT (started_at AT TIME ZONE 'UTC')::date AS day,
       nullif(provider, '') AS provider,             -- NULL: not known
       model, app,
       nullif(split_part(ltrim(callsite), ' ', 1), '') AS part,  -- callers name their part and then the task
       count(*) AS calls,
       count(*) FILTER (WHERE status = 'failure') AS calls_failed,
       -- The router stores zero tokens for a call that reported none.
       count(*) FILTER (WHERE status IS DISTINCT FROM 'failure' AND input_tokens = 0 AND output_tokens = 0)
           AS calls_unreported,
       sum(input_tokens)::bigint AS input_tokens,
       sum(cached_tokens)::bigint AS cached_tokens,  -- NULL: no call reported it
       sum(output_tokens)::bigint AS output_tokens,
       sum(spend_usd) AS spend_usd, min(started_at) AS first_call, max(started_at) AS last_call
FROM {router_calls_table}
WHERE started_at >= ((now() AT TIME ZONE 'UTC')::date - 34)::timestamp AT TIME ZONE 'UTC'
GROUP BY 1, 2, 3, 4, 5;

-- A PostgreSQL view keeps the credit in step with backfills and corrections to stored days.
CREATE OR REPLACE VIEW {console_schema}.credit_day AS
WITH daily AS (
    SELECT t.day, c.source, c.amount_usd,
           date_trunc('month', (t.day - (c.day_of_month - 1))::timestamp)::date + (c.day_of_month - 1) AS starts,
           bool_or(t.source = 'router' AND t.category = 'ALL' AND t.state = 'complete') AS complete,
           sum(t.spend_usd::numeric) FILTER (WHERE counted) AS spend,
           bool_or(t.calls_unpriced IS DISTINCT FROM 0) FILTER (WHERE counted) AS unpriced
    FROM {table} t CROSS JOIN jsonb_to_recordset(%(credits)s::jsonb)
        AS c(source text, amount_usd numeric, day_of_month int, model_prefix text)
    CROSS JOIN LATERAL (
        SELECT t.source = 'router' AND t.category <> 'ALL' AND starts_with(t.model, c.model_prefix) AS counted
    ) matched
    GROUP BY t.day, c.source, c.amount_usd, c.day_of_month
), periods AS (
    SELECT *, day - starts + 1 AS passed, (starts + interval '1 month')::date - starts AS days
    FROM daily
), running AS (
    -- A missing day leaves the count short for the rest of this period.
    SELECT *, CASE WHEN count(*) FILTER (WHERE complete AND unpriced IS NOT TRUE) OVER period = passed
                   THEN coalesce(sum(spend) OVER period, 0) END AS used
    FROM periods
    WINDOW period AS (PARTITION BY source, starts ORDER BY day)
)
SELECT day, source, 'usd'::text AS unit, used, amount_usd * passed / days AS even,
       CASE WHEN used IS NOT NULL THEN greatest(0, amount_usd - used * days / passed) END AS will_lapse,
       starts + days - 1 AS ends
FROM running;
