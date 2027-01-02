-- Not IF NOT EXISTS: that needs the right to create schemas even when the schema is there.
DO $$ BEGIN IF to_regnamespace('{console_schema}') IS NULL THEN CREATE SCHEMA {console_schema}; END IF; END $$;
CREATE TABLE IF NOT EXISTS {days} (
    day date NOT NULL,                -- UTC; a call belongs to the day on which it started
    app text NOT NULL,                -- the router key's name, or unknown
    calls bigint NOT NULL,
    calls_without_trace bigint NOT NULL,  -- calls that carry no trace id
    traces bigint NOT NULL,           -- distinct trace ids; one that runs past midnight counts on both days
    traces_missing bigint NOT NULL,   -- of these, without a stored file
    traces_early bigint NOT NULL,     -- of these, with a file from before the run's last call ended
    bytes_stored bigint NOT NULL,     -- size of their files
    written_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (day, app)
);
-- A view runs with its owner's rights, so a login that may read only the console's schema needs no grant on the table.
CREATE OR REPLACE VIEW {console_schema}.trace_day AS
SELECT day, app, calls, calls_without_trace, traces, traces_missing, traces_early, bytes_stored, written_at FROM {days};
