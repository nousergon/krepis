-- Each pattern is tried once, so that a day is never written under a list of which only the first rules were read.
SELECT '' ~* (rule ->> 1) FROM jsonb_array_elements(%(categories)s::jsonb) rule;

-- The closed days to compute. The recent ones, any the table has missed since its first day and all from `since` are
-- `due`. So that late calls are added, each stored day for which the router now has more calls than were stored is computed
-- too, however old, with the day on either side of it. Those can be picked in every run, so they never fail one: they are
-- named when partial or kept. A day is `held` while the router must still have every call that decides it: retention has not
-- reached the 24 hours before it. Only a missed day can be computed when it is not, and it is then partial.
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
), seen AS (
    SELECT width_bucket(started_at, (SELECT array_agg(day_start ORDER BY day) FROM closed)) AS nth, count(*) AS seen
    FROM {router_calls_table} GROUP BY 1
), grown AS MATERIALIZED (
    SELECT day FROM (SELECT day, row_number() OVER (ORDER BY day) AS nth FROM closed) days
    JOIN seen USING (nth) JOIN {table} t USING (day)
    WHERE source = 'router' AND category = 'ALL' AND seen > coalesce(calls, 0)
)
SELECT day, day_start, day_end, due, held,
       min(day_start) OVER () - interval '24 hours' AS read_from,
       least(max(day_end) OVER () + interval '24 hours', %(now)s::timestamptz) AS read_to
FROM closed CROSS JOIN LATERAL (
    SELECT day_start - interval '24 hours' >= %(now)s::timestamptz - %(retention)s::int * interval '24 hours' AS held) h
CROSS JOIN LATERAL (
    SELECT coalesce(day >= %(since)s::date, false) OR day > newest - %(recompute)s::int
           OR (day > (SELECT min(day) FROM {table}) AND day NOT IN (SELECT day FROM {table})) AS due) d
WHERE (due OR (held AND EXISTS (SELECT 1 FROM grown WHERE abs(grown.day - closed.day) <= 1)))
  -- Only the newest day can replace a stored day that includes calls from traces.
  AND (day = newest OR NOT EXISTS (SELECT 1 FROM {table} t WHERE t.day = closed.day AND source = 'trace' AND calls > 0));

-- Every router call in those days or within 24 hours of them (day is then NULL). The router stores zero for missing
-- figures. A zero price is known for a cache hit with reported tokens or a call covered by a subscription.
CREATE TEMP TABLE usage_calls ON COMMIT DROP AS
SELECT day, started_at, coalesce(nullif(model, ''), 'unknown') AS model,
       CASE status WHEN 'success' THEN true WHEN 'failure' THEN false END AS ok, run_id, fallbacks > 0 AS fell_back,
       CASE WHEN reported THEN input_tokens END AS input_tokens,
       CASE WHEN reported THEN output_tokens END AS output_tokens,
       CASE WHEN reported THEN cached_tokens END AS cached_tokens,
       extract(epoch FROM ended_at - started_at) * 1000 AS latency_ms,
       CASE WHEN spend_usd <> 0 OR (lower(cache_hit) = 'true' AND reported) OR provider IN ('chatgpt', 'claude-plan')
            THEN spend_usd END AS spend_usd,
       coalesce(configured, nullif(nullif(coalesce(callsite, app), ''), 'ALL'), 'unattributed') AS category,
       coalesce(nullif(nullif(app, ''), 'ALL'), configured, 'unknown') AS app
FROM {router_calls_table}
CROSS JOIN LATERAL (SELECT (
    SELECT rule ->> 0 FROM jsonb_array_elements(%(categories)s::jsonb) WITH ORDINALITY rules (rule, position)
    WHERE coalesce(callsite, app) ~* (rule ->> 1) ORDER BY position LIMIT 1) AS configured) c
CROSS JOIN LATERAL (SELECT input_tokens + output_tokens > 0 AS reported) r
LEFT JOIN usage_days ON started_at >= day_start AND started_at < day_end
WHERE started_at >= (SELECT min(read_from) FROM usage_days) AND started_at < (SELECT max(read_to) FROM usage_days);

-- A long gap makes every day it touches partial, including gaps before the first call and after the last.
CREATE TEMP TABLE usage_states ON COMMIT DROP AS
WITH gaps AS MATERIALIZED (
    SELECT * FROM (
        SELECT at AS until, coalesce(lag(at) OVER (ORDER BY at), '-infinity') AS since
        FROM (SELECT started_at AS at FROM usage_calls UNION ALL SELECT max(read_to) FROM usage_days) stamps) neighbours
    WHERE until > since + make_interval(hours => %(gap)s)
)
SELECT d.*, 'router' AS source, coalesce(seen, 0) AS seen,
       CASE WHEN NOT held OR EXISTS (SELECT 1 FROM gaps WHERE since < day_end AND until > day_start)
            THEN 'partial' ELSE 'complete' END AS state
FROM usage_days d LEFT JOIN (SELECT day, count(*) AS seen FROM usage_calls GROUP BY day) c USING (day);

-- The router never holds fewer calls for a closed day unless it lost some. Keep the stored rows in that case.
CREATE TEMP TABLE usage_kept ON COMMIT DROP AS
SELECT day FROM usage_states s JOIN {table} t USING (day, source)
WHERE t.category = 'ALL' AND s.seen < t.calls;
DELETE FROM usage_states WHERE day IN (SELECT day FROM usage_kept);

DELETE FROM {table} WHERE day IN (SELECT day FROM usage_states);
INSERT INTO {table} (
    day, state, day_start, day_end, source, category, model, app, calls, calls_failed, calls_unknown, calls_unpriced,
    calls_fallback, runs, input_tokens, output_tokens, cached_tokens, input_tokens_p50, input_tokens_p95,
    input_tokens_max, output_tokens_p95, latency_ms_p50, latency_ms_p95, spend_usd)
-- Keep both totals for compatibility with days when the router's total differed from the day's.
SELECT s.day, state, day_start, day_end, coalesce(s.source, 'ALL'),
       CASE GROUPING(category) WHEN 1 THEN 'ALL' ELSE category END,
       CASE GROUPING(model) WHEN 1 THEN 'ALL' ELSE model END,
       CASE GROUPING(app) WHEN 1 THEN 'ALL' ELSE app END,
       CASE WHEN max(seen) > 0 THEN count(c.day) END,
       CASE WHEN max(seen) > 0 THEN count(*) FILTER (WHERE NOT ok) END,
       CASE WHEN max(seen) > 0 THEN count(c.day) FILTER (WHERE ok IS NULL) END,
       CASE WHEN max(seen) > 0 THEN count(c.day) FILTER (WHERE ok IS NOT false AND spend_usd IS NULL) END,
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
FROM usage_states s LEFT JOIN usage_calls c USING (day)
GROUP BY GROUPING SETS ((s.day, state, day_start, day_end, s.source, category, model, app),
                        (s.day, state, day_start, day_end, s.source), (s.day, state, day_start, day_end))
HAVING GROUPING(category) = 1 OR category IS NOT NULL;

-- The verdict: the newest closed day, the days written, the due days kept, the others, the due days that are
-- partial, and the other partial days of the export.
WITH partial AS (SELECT day FROM {table} WHERE source = 'ALL' AND state = 'partial')
SELECT (SELECT max(day) FROM usage_days), ARRAY(SELECT day FROM usage_states ORDER BY day),
       ARRAY(SELECT day FROM usage_kept JOIN usage_days USING (day) WHERE due ORDER BY day),
       ARRAY(SELECT day FROM usage_kept JOIN usage_days USING (day) WHERE NOT due ORDER BY day),
       ARRAY(SELECT day FROM partial WHERE day IN (SELECT day FROM usage_days WHERE due) ORDER BY day),
       ARRAY(SELECT day FROM partial WHERE day NOT IN (SELECT day FROM usage_days WHERE due)
             AND day > (SELECT max(day) FROM usage_days) - %(export)s::int ORDER BY day)
