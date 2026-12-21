-- The closed days to compute: the recent ones, any the table has missed since its first day, or all from `since`.
CREATE TEMP TABLE usage_days ON COMMIT DROP AS
WITH closed AS (
    SELECT *, max(day) OVER () AS newest
    FROM (SELECT day::date AS day,
                 (day::date + make_time(%(hour)s, 0, 0)) AT TIME ZONE %(zone)s AS day_start,
                 (day::date + 1 + make_time(%(hour)s, 0, 0)) AT TIME ZONE %(zone)s AS day_end
          FROM generate_series(least(%(since)s::date, (SELECT min(day) FROM {table}),
                                     %(now)s::timestamptz::date - %(recompute)s::int - 2)::timestamp,
                               %(now)s::timestamptz::date + 1, '1 day') day) days
    WHERE day_end <= %(now)s::timestamptz
)
SELECT day, day_start, day_end FROM closed
WHERE CASE WHEN %(since)s::date IS NOT NULL THEN day >= %(since)s::date
           ELSE day > newest - %(recompute)s::int
                OR (day > (SELECT min(day) FROM {table}) AND day NOT IN (SELECT day FROM {table})) END;

-- Every call that started in those days. A traced call that also went through the router is seen but not
-- counted: its router row is the call, on that row's day, even when the two rows straddle a boundary.
-- LiteLLM stores UTC in columns without a zone, and one zero for both "none" and "not reported":
-- a zero token count is a fact only beside a count that is not zero, a zero price only on a cache hit.
CREATE TEMP TABLE usage_calls ON COMMIT DROP AS
WITH router AS MATERIALIZED (
    SELECT *, "startTime" AT TIME ZONE 'UTC' AS started_at, prompt_tokens + completion_tokens > 0 AS measured,
           metadata -> 'spend_logs_metadata' AS caller, metadata -> 'usage_object' AS usage
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= (SELECT min(day_start) - interval '1 day' FROM usage_days) AT TIME ZONE 'UTC'
      AND "startTime" < (SELECT max(day_end) + interval '1 day' FROM usage_days) AT TIME ZONE 'UTC'
), calls AS (
    SELECT 'router' AS source, started_at, true AS counted,
           coalesce(caller ->> 'callsite_id', (
               SELECT substr(tag, 10) FROM jsonb_array_elements_text(
                   CASE jsonb_typeof(request_tags) WHEN 'array' THEN request_tags ELSE '[]' END) tag
               WHERE tag LIKE 'callsite:%%' LIMIT 1)) AS callsite,
           model,
           CASE status WHEN 'success' THEN true WHEN 'failure' THEN false END AS ok,
           caller ->> 'run_id' AS run_id,
           (metadata ->> 'attempted_fallbacks')::numeric > 0 AS fell_back,
           CASE WHEN measured THEN prompt_tokens END::bigint AS input_tokens,
           CASE WHEN measured THEN completion_tokens END::bigint AS output_tokens,
           coalesce(usage #>> '{prompt_tokens_details,cached_tokens}',
                    usage ->> 'cache_read_input_tokens')::numeric::bigint AS cached_tokens,
           extract(epoch FROM "endTime" - "startTime") * 1000 AS latency_ms,
           CASE WHEN spend <> 0 OR lower(cache_hit) = 'true' THEN spend END::double precision AS spend_usd
    FROM router
    UNION ALL
    SELECT 'trace', started_at,
           NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogs" r
                       WHERE r.request_id = t.record #>> '{krepis,route,edge_request_id}')
           AND (trace_id, span_id) NOT IN (
               SELECT caller ->> 'trace_id', caller ->> 'span_id' FROM router
               WHERE caller ->> 'trace_id' IS NOT NULL AND caller ->> 'span_id' IS NOT NULL),
           callsite, coalesce(nullif(response_model, ''), nullif(request_model, '')),
           CASE WHEN status = 'success' THEN true WHEN status IN ('failed', 'failure', 'error') THEN false END,
           run_id, (record #>> '{krepis,route,fallback_used}')::boolean,
           CASE WHEN reported THEN tokens_in END, CASE WHEN reported THEN tokens_out END,
           CASE WHEN reported THEN tokens_cached END, duration_ms, cost_usd_estimate
    FROM {trace_table} t
    CROSS JOIN LATERAL (SELECT (record #>> '{krepis,usage,usage_unknown}')::boolean IS NOT true AS reported) u
)
SELECT day, source, counted, coalesce(nullif(model, ''), 'unknown') AS model, ok, run_id, fell_back, input_tokens,
       output_tokens, cached_tokens, latency_ms, spend_usd, coalesce(
    (SELECT rule ->> 0 FROM jsonb_array_elements(%(categories)s::jsonb) WITH ORDINALITY rules (rule, position)
     WHERE callsite ~* (rule ->> 1) ORDER BY position LIMIT 1),
    nullif(callsite, ''), 'unattributed') AS category
FROM calls JOIN usage_days ON started_at >= day_start AND started_at < day_end;

-- The one definition of a day's state. A source is complete for a day when it holds a call from it, reaches back to
-- its start, and has a call no earlier than the longest normal gap before its end. An outage inside the day that has
-- ended by then looks like a quiet spell and cannot be detected. A complete source is replaced only by a complete
-- read, so a day the source no longer retains keeps its stored rows.
CREATE TEMP TABLE usage_states ON COMMIT DROP AS
SELECT d.*, source, seen, CASE WHEN seen > 0 AND oldest <= day_start
                                    AND newest >= day_end - make_interval(hours => %(gap)s) THEN 'complete'
                               ELSE 'partial' END AS state
FROM usage_days d
CROSS JOIN (SELECT 'router' AS source, min("startTime") AT TIME ZONE 'UTC' AS oldest,
                   max("startTime") AT TIME ZONE 'UTC' AS newest FROM "LiteLLM_SpendLogs"
            UNION ALL SELECT 'trace', min(started_at), max(started_at) FROM {trace_table}) o
CROSS JOIN LATERAL (SELECT count(*) AS seen FROM usage_calls c WHERE c.day = d.day AND c.source = o.source) s;
DELETE FROM usage_states WHERE day IN (
    SELECT s.day FROM usage_states s JOIN {table} t USING (day, source) WHERE t.state = 'complete' AND s.state = 'partial');

DELETE FROM {table} WHERE day IN (SELECT day FROM usage_states);
INSERT INTO {table} (
    day, state, day_start, day_end, source, category, model, calls, calls_failed, calls_unknown, calls_unpriced,
    calls_fallback, runs, input_tokens, output_tokens, cached_tokens, input_tokens_p50, input_tokens_p95,
    input_tokens_max, output_tokens_p95, latency_ms_p50, latency_ms_p95, spend_usd)
-- Three levels: each category and model, each source's total (always written: it carries the source's state), the day.
SELECT s.day, CASE WHEN bool_and(s.state = 'complete') THEN 'complete' ELSE 'partial' END, day_start, day_end,
       coalesce(s.source, 'ALL'),
       CASE GROUPING(category) WHEN 1 THEN 'ALL' ELSE category END,
       CASE GROUPING(model) WHEN 1 THEN 'ALL' ELSE model END,
       CASE WHEN max(seen) > 0 THEN count(c.source) END,
       CASE WHEN max(seen) > 0 THEN count(*) FILTER (WHERE NOT ok) END,
       CASE WHEN max(seen) > 0 THEN count(c.source) FILTER (WHERE ok IS NULL) END,
       CASE WHEN max(seen) > 0 THEN count(c.source) FILTER (WHERE ok IS NOT false AND spend_usd IS NULL) END,
       CASE WHEN count(fell_back) > 0 THEN count(*) FILTER (WHERE fell_back) END,
       nullif(count(DISTINCT run_id), 0),
       sum(input_tokens), sum(output_tokens), sum(cached_tokens),
       percentile_cont(0.5) WITHIN GROUP (ORDER BY input_tokens),
       percentile_cont(0.95) WITHIN GROUP (ORDER BY input_tokens),
       max(input_tokens),
       percentile_cont(0.95) WITHIN GROUP (ORDER BY output_tokens),
       percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE ok),
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE ok),
       sum(spend_usd)
FROM usage_states s LEFT JOIN usage_calls c ON c.day = s.day AND c.source = s.source AND counted
GROUP BY GROUPING SETS ((s.day, day_start, day_end, s.source, category, model),
                        (s.day, day_start, day_end, s.source), (s.day, day_start, day_end))
HAVING GROUPING(category) = 1 OR category IS NOT NULL;

-- The verdict is the stored state of the newest closed day.
SELECT min(day), max(day), ARRAY(
    SELECT source FROM {table} WHERE day = (SELECT max(day) FROM usage_days)
    AND source <> 'ALL' AND category = 'ALL' AND state = 'partial' ORDER BY source)
FROM usage_days
