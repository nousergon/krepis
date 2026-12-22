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
SELECT day, day_start, day_end, min(day_start) OVER () - interval '24 hours' AS read_from,
       least(max(day_end) OVER () + interval '24 hours', %(now)s::timestamptz) AS read_to
FROM closed
WHERE CASE WHEN %(since)s::date IS NOT NULL THEN day >= %(since)s::date
           ELSE day > newest - %(recompute)s::int
                OR (day > (SELECT min(day) FROM {table}) AND day NOT IN (SELECT day FROM {table})) END;

-- Every call that started in those days, or within 24 hours of them (`day` is then NULL). A traced call that also went
-- through the router is seen but not counted: its router row is the call, on that row's day. LiteLLM stores UTC in
-- columns without a zone. Both sources store 0 for a figure they lack, so tokens count as reported only when some are
-- not zero, and a zero price only on a cache hit or beside reported tokens in a trace.
CREATE TEMP TABLE usage_calls ON COMMIT DROP AS
WITH router AS MATERIALIZED (
    SELECT *, "startTime" AT TIME ZONE 'UTC' AS started_at,
           metadata -> 'spend_logs_metadata' AS caller, metadata -> 'usage_object' AS usage
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= (SELECT min(read_from) FROM usage_days) AT TIME ZONE 'UTC'
      AND "startTime" < (SELECT max(read_to) FROM usage_days) AT TIME ZONE 'UTC'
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
           false AS usage_unknown, prompt_tokens::bigint AS input_tokens, completion_tokens::bigint AS output_tokens,
           coalesce(usage #>> '{prompt_tokens_details,cached_tokens}',
                    usage ->> 'cache_read_input_tokens')::numeric::bigint AS cached_tokens,
           extract(epoch FROM "endTime" - "startTime") * 1000 AS latency_ms,
           spend::double precision AS spend_usd, lower(cache_hit) = 'true' AS free
    FROM router
    UNION ALL
    SELECT 'trace', started_at,
           NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogs" r
                       WHERE r.request_id = t.record #>> '{krepis,route,edge_request_id}')
           AND routed.span IS NULL,
           callsite, coalesce(nullif(response_model, ''), nullif(request_model, '')),
           CASE WHEN status = 'success' THEN true WHEN status IN ('failed', 'failure', 'error') THEN false END,
           run_id, (record #>> '{krepis,route,fallback_used}')::boolean,
           coalesce((record #>> '{krepis,usage,usage_unknown}')::boolean, false), tokens_in, tokens_out, tokens_cached,
           duration_ms, cost_usd_estimate, true
    FROM {trace_table} t
    LEFT JOIN (SELECT DISTINCT caller ->> 'trace_id' AS trace, caller ->> 'span_id' AS span FROM router) routed
           ON routed.trace = trace_id AND routed.span = span_id
    WHERE started_at >= (SELECT min(read_from) FROM usage_days) AND started_at < (SELECT max(read_to) FROM usage_days)
)
SELECT day, source, started_at, counted, coalesce(nullif(model, ''), 'unknown') AS model, ok, run_id, fell_back,
       CASE WHEN reported THEN input_tokens END AS input_tokens,
       CASE WHEN reported THEN output_tokens END AS output_tokens,
       CASE WHEN reported THEN cached_tokens END AS cached_tokens, latency_ms,
       CASE WHEN spend_usd <> 0 OR (free AND reported) THEN spend_usd END AS spend_usd, coalesce(
    (SELECT rule ->> 0 FROM jsonb_array_elements(%(categories)s::jsonb) WITH ORDINALITY rules (rule, position)
     WHERE callsite ~* (rule ->> 1) ORDER BY position LIMIT 1),
    nullif(nullif(callsite, ''), 'ALL'), 'unattributed') AS category
FROM calls
CROSS JOIN LATERAL (SELECT NOT usage_unknown AND coalesce(input_tokens, 0) + coalesce(output_tokens, 0) > 0 AS reported) r
LEFT JOIN usage_days ON started_at >= day_start AND started_at < day_end;

-- The one definition of a day's state: a source is partial for a day that any longer gap between two of its
-- neighbouring calls touches. The time after its last call so far is a gap too, and so is the time before its first.
-- An outage no longer than that limit looks like a quiet spell and cannot be told apart from one.
CREATE TEMP TABLE usage_states ON COMMIT DROP AS
WITH gaps AS MATERIALIZED (
    SELECT * FROM (
        SELECT source, at AS until, coalesce(lag(at) OVER (PARTITION BY source ORDER BY at), '-infinity') AS since
        FROM (SELECT source, started_at AS at FROM usage_calls
              UNION ALL SELECT source, max(read_to) FROM usage_days, unnest(ARRAY['router', 'trace']) source
              GROUP BY source) stamps) neighbours
    WHERE until > since + make_interval(hours => %(gap)s)
)
SELECT d.*, source, coalesce(c.seen, 0) AS seen,
       CASE WHEN g.touching > 0 THEN 'partial' ELSE 'complete' END AS state,
       (SELECT until FROM gaps WHERE gaps.source = s.source AND since = '-infinity') AS oldest
FROM usage_days d CROSS JOIN unnest(ARRAY['router', 'trace']) s (source)
LEFT JOIN (SELECT day, source, count(*) AS seen FROM usage_calls GROUP BY day, source) c USING (day, source)
CROSS JOIN LATERAL (SELECT count(*) AS touching FROM gaps
                    WHERE gaps.source = s.source AND since < day_end AND until > day_start) g;
-- A stored day is kept whole once either source may hold less of it: fewer calls, or a complete day that now starts
-- before the source's oldest call. After a change of the day's bounds the counts cover different hours, so any stored
-- calls are kept when either version of the day starts before that oldest call. The sources are deduplicated against
-- each other, so neither can be rewritten alone, and a trace that arrives after its day's router rows are gone is not
-- added. Not detected: a traced call whose router row lay just before the day counts again once that row is gone.
DELETE FROM usage_states WHERE day IN (
    SELECT s.day FROM usage_states s JOIN {table} t USING (day, source)
    WHERE t.category = 'ALL' AND CASE WHEN (t.day_start, t.day_end) = (s.day_start, s.day_end)
        THEN t.calls_seen > s.seen OR (t.state = 'complete' AND s.oldest > s.day_start)
        ELSE t.calls_seen > 0 AND s.oldest > least(t.day_start, s.day_start) END);

DELETE FROM {table} WHERE day IN (SELECT day FROM usage_states);
INSERT INTO {table} (
    day, state, day_start, day_end, source, category, model, calls_seen, calls, calls_failed, calls_unknown, calls_unpriced,
    calls_fallback, runs, input_tokens, output_tokens, cached_tokens, input_tokens_p50, input_tokens_p95,
    input_tokens_max, output_tokens_p95, latency_ms_p50, latency_ms_p95, spend_usd)
-- Three levels: each category and model, each source's total (always written: it carries the source's state), the day.
SELECT s.day, CASE WHEN bool_and(s.state = 'complete') THEN 'complete' ELSE 'partial' END, day_start, day_end,
       coalesce(s.source, 'ALL'),
       CASE GROUPING(category) WHEN 1 THEN 'ALL' ELSE category END,
       CASE GROUPING(model) WHEN 1 THEN 'ALL' ELSE model END,
       CASE WHEN GROUPING(category) = 1 AND GROUPING(s.source) = 0 THEN max(seen) END,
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

-- The verdict: the newest closed day, the days written, the days kept, and the newest day's partial sources.
SELECT max(day), array_agg(day ORDER BY day) FILTER (WHERE written), array_agg(day ORDER BY day) FILTER (WHERE NOT written),
       ARRAY(SELECT source FROM {table} WHERE day = (SELECT max(day) FROM usage_days)
             AND source <> 'ALL' AND category = 'ALL' AND state = 'partial' ORDER BY source)
FROM (SELECT day, day IN (SELECT day FROM usage_states) AS written FROM usage_days) days
