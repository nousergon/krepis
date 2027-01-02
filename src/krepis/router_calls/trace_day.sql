-- One UTC day's calls by app, each run of them beside its stored file.
WITH stored AS (
    SELECT app, trace_id, max(stored_at) AS stored_at, sum(bytes) AS bytes
    FROM json_to_recordset(%(files)s) AS file(app text, trace_id text, stored_at timestamptz, bytes bigint)
    GROUP BY app, trace_id
), runs AS (
    -- A run's last call can be on the next day. The calls without a trace id are one group here.
    SELECT coalesce(nullif(app, ''), 'unknown') AS app, nullif(trace_id, '') AS trace_id, max(ended_at) AS ended_at,
           count(*) FILTER (WHERE started_at < until) AS calls
    FROM {table} CROSS JOIN LATERAL (SELECT (%(day)s::date + 1)::timestamp AT TIME ZONE 'UTC' AS until) bound
    WHERE started_at >= %(day)s::date::timestamp AT TIME ZONE 'UTC'
      AND started_at < (%(day)s::date + 2)::timestamp AT TIME ZONE 'UTC'
    GROUP BY 1, 2
)
SELECT app, sum(calls)::bigint AS calls, coalesce(sum(calls) FILTER (WHERE trace_id IS NULL), 0)::bigint AS calls_without_trace,
       count(trace_id) AS traces, count(trace_id) FILTER (WHERE stored_at IS NULL) AS traces_missing,
       -- The store tells whole seconds.
       count(trace_id) FILTER (WHERE stored_at < date_trunc('second', ended_at)) AS traces_early,
       coalesce(sum(bytes), 0)::bigint AS bytes_stored
FROM runs LEFT JOIN stored USING (app, trace_id)
WHERE calls > 0
GROUP BY app ORDER BY app
