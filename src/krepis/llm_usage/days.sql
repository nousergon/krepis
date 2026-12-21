CREATE TEMP TABLE usage_days ON COMMIT DROP AS
SELECT day::date AS day,
       (day::date + make_time(%(hour)s, 0, 0)) AT TIME ZONE %(zone)s AS day_start,
       (day::date + 1 + make_time(%(hour)s, 0, 0)) AT TIME ZONE %(zone)s AS day_end
FROM generate_series(%(first)s::date::timestamp, %(last)s::date::timestamp, '1 day') day;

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
           nullif(model, '') AS model,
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
           callsite, coalesce(response_model, request_model),
           CASE WHEN status = 'success' THEN true WHEN status IN ('failed', 'failure', 'error') THEN false END,
           run_id, (record #>> '{krepis,route,fallback_used}')::boolean,
           tokens_in, tokens_out, tokens_cached, duration_ms, cost_usd_estimate
    FROM {trace_table} t
)
SELECT day, calls.*, coalesce(
    (SELECT rule ->> 0 FROM jsonb_array_elements(%(categories)s::jsonb) WITH ORDINALITY rules (rule, position)
     WHERE callsite ~* (rule ->> 1) ORDER BY position LIMIT 1),
    nullif(callsite, ''), 'unattributed') AS category
FROM calls JOIN usage_days ON started_at >= day_start AND started_at < day_end;

-- A source covers a day when it holds a call from it and still reaches back to its start. A stored day is
-- kept as it is once a source that had calls no longer reaches back that far.
CREATE TEMP TABLE usage_coverage ON COMMIT DROP AS
SELECT d.*, source, coalesce(oldest <= day_start, false) AND seen > 0 AS covered, seen,
       NOT coalesce(oldest <= day_start, false) AND EXISTS (
           SELECT 1 FROM {table} t WHERE t.day = d.day AND t.source = o.source AND t.calls > 0) AS expired
FROM usage_days d
CROSS JOIN (SELECT 'router' AS source, min("startTime") AT TIME ZONE 'UTC' AS oldest FROM "LiteLLM_SpendLogs"
            UNION ALL SELECT 'trace', min(started_at) FROM {trace_table}) o
CROSS JOIN LATERAL (SELECT count(*) AS seen FROM usage_calls c WHERE c.day = d.day AND c.source = o.source) s;
DELETE FROM usage_coverage WHERE day IN (SELECT day FROM usage_coverage WHERE expired);

DELETE FROM {table} WHERE day IN (SELECT day FROM usage_coverage);
INSERT INTO {table} (
    day, state, day_start, day_end, source, category, model, calls, calls_failed, calls_unknown, calls_unpriced,
    calls_fallback, runs, input_tokens, output_tokens, cached_tokens, input_tokens_p50, input_tokens_p95,
    input_tokens_max, output_tokens_p95, latency_ms_p50, latency_ms_p95, spend_usd)
SELECT day, state, day_start, day_end,
       CASE GROUPING(source) WHEN 1 THEN 'ALL' ELSE source END,
       CASE GROUPING(category) WHEN 1 THEN 'ALL' ELSE category END,
       CASE GROUPING(model) WHEN 1 THEN 'ALL' ELSE coalesce(model, 'unknown') END,
       count(*), count(*) FILTER (WHERE NOT ok), count(*) FILTER (WHERE ok IS NULL),
       count(*) FILTER (WHERE ok IS NOT false AND spend_usd IS NULL),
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
FROM usage_calls
JOIN (SELECT day, day_start, day_end, CASE WHEN bool_and(covered) THEN 'complete' ELSE 'partial' END AS state
      FROM usage_coverage GROUP BY day, day_start, day_end) measured USING (day)
WHERE counted
GROUP BY GROUPING SETS ((day, state, day_start, day_end, source, category, model), (day, state, day_start, day_end));
INSERT INTO {table} (day, state, day_start, day_end, source, category, model)
SELECT day, 'partial', day_start, day_end, source, 'ALL', 'ALL' FROM usage_coverage WHERE seen = 0;

SELECT source FROM usage_coverage WHERE day = %(last)s AND NOT covered ORDER BY source
