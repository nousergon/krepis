-- Each pattern is tried once, so that a day is never written under a list of which only the first rules were read.
SELECT '' ~* (rule ->> 1) FROM jsonb_array_elements(%(categories)s::jsonb) rule;

-- The closed days to compute. The recent ones, any the table has missed since its first day and all from `since` are
-- `due`. So that late calls are added, each stored day for which a source now has more calls than were stored is computed
-- too, however old, with the day on either side of it. Those can be picked in every run, so they never fail one: they are
-- named when partial or kept. A day is `held` while both sources must still have every call that decides it: retention has not reached the
-- 24 hours before it. Only a missed day can be computed when it is not, and it is then partial.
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
    SELECT source, width_bucket(at, (SELECT array_agg(day_start ORDER BY day) FROM closed)) AS nth, count(*) AS seen
    FROM (SELECT 'router' AS source, "startTime" AT TIME ZONE 'UTC' AS at FROM "LiteLLM_SpendLogs"
          WHERE custom_llm_provider IS DISTINCT FROM 'chatgpt'
          UNION ALL SELECT 'trace', started_at FROM {trace_table}) starts
    GROUP BY 1, 2
), grown AS MATERIALIZED (
    SELECT day FROM (SELECT day, row_number() OVER (ORDER BY day) AS nth FROM closed) days
    JOIN seen USING (nth) JOIN {table} t USING (day, source)
    WHERE category = 'ALL' AND seen > coalesce(calls, 0) + calls_elsewhere
)
SELECT day, day_start, day_end, due, held,
       min(day_start) OVER () - interval '24 hours' AS read_from,
       least(max(day_end) OVER () + interval '24 hours', %(now)s::timestamptz) AS read_to
FROM closed CROSS JOIN LATERAL (
    SELECT day_start - interval '24 hours' >= %(now)s::timestamptz - %(retention)s::int * interval '24 hours' AS held) h
CROSS JOIN LATERAL (
    SELECT coalesce(day >= %(since)s::date, false) OR day > newest - %(recompute)s::int
           OR (day > (SELECT min(day) FROM {table}) AND day NOT IN (SELECT day FROM {table})) AS due) d
WHERE due OR (held AND EXISTS (SELECT 1 FROM grown WHERE abs(grown.day - closed.day) <= 1));

-- Every call that started in those days, or within 24 hours of them (`day` is then NULL). A traced call that went through
-- the router never counts, whether its router row is there yet or not: that row is the call, on that row's own day. One
-- with fewer router rows than answers is `unrecorded`: each of its attempts that was answered has a row of its own, and
-- one that did not fail was answered at least once. LiteLLM stores UTC in columns without a zone. Both sources store 0
-- for a figure they lack, so tokens count as reported only when some are not zero, and a zero price only on a cache hit
-- or beside reported tokens in a trace. A call with a ChatGPT sign-in, such as Codex makes, is left out of the router's:
-- LiteLLM gives it no tokens and no price, and the program that ran the session traces the session.
CREATE TEMP TABLE usage_calls ON COMMIT DROP AS
WITH router AS MATERIALIZED (
    SELECT *, "startTime" AT TIME ZONE 'UTC' AS started_at,
           metadata -> 'spend_logs_metadata' AS caller, metadata -> 'usage_object' AS usage
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= (SELECT min(read_from) FROM usage_days) AT TIME ZONE 'UTC'
      AND "startTime" < (SELECT max(read_to) FROM usage_days) AT TIME ZONE 'UTC'
      AND custom_llm_provider IS DISTINCT FROM 'chatgpt'
), calls AS (
    SELECT 'router' AS source, started_at, true AS counted, false AS unrecorded,
           coalesce(nullif(caller ->> 'callsite_id', ''), (
               SELECT nullif(substr(tag, 10), '') FROM jsonb_array_elements_text(
                   CASE jsonb_typeof(request_tags) WHEN 'array' THEN request_tags ELSE '[]' END) tag
               WHERE tag LIKE 'callsite:%%' LIMIT 1),
               metadata ->> 'user_api_key_alias') AS callsite,
           metadata ->> 'user_api_key_alias' AS key_name,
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
    SELECT 'trace', started_at, provider IS DISTINCT FROM %(edge)s AND routed.span IS NULL AND NOT identified,
           provider = %(edge)s AND greatest(answered, identified::int)
               < greatest((record #>> '{krepis,usage,attempts}')::int, (ok IS NOT false)::int),
           callsite, NULL, coalesce(nullif(response_model, ''), nullif(request_model, '')), ok, run_id,
           (record #>> '{krepis,route,fallback_used}')::boolean,
           coalesce((record #>> '{krepis,usage,usage_unknown}')::boolean, false), tokens_in, tokens_out, tokens_cached,
           duration_ms, cost_usd_estimate, true
    FROM {trace_table} t
    CROSS JOIN LATERAL (SELECT CASE
        WHEN status IN ('success', 'completed', 'settled', 'overrun') THEN true  -- An overrun was answered, above its quote.
        WHEN status IN ('failed', 'failure', 'error') THEN false END AS ok) answer
    CROSS JOIN LATERAL (SELECT EXISTS (
        SELECT 1 FROM "LiteLLM_SpendLogs" r
        WHERE r.request_id = t.record #>> '{krepis,route,edge_request_id}') AS identified) by_id
    LEFT JOIN (SELECT caller ->> 'trace_id' AS trace, caller ->> 'span_id' AS span,
                      count(*) FILTER (WHERE status IS DISTINCT FROM 'failure') AS answered
               FROM router GROUP BY 1, 2) routed ON routed.trace = trace_id AND routed.span = span_id
    WHERE started_at >= (SELECT min(read_from) FROM usage_days) AND started_at < (SELECT max(read_to) FROM usage_days)
)
SELECT day, source, started_at, counted, unrecorded, coalesce(nullif(model, ''), 'unknown') AS model, ok, run_id, fell_back,
       CASE WHEN reported THEN input_tokens END AS input_tokens,
       CASE WHEN reported THEN output_tokens END AS output_tokens,
       CASE WHEN reported THEN cached_tokens END AS cached_tokens, latency_ms,
       CASE WHEN spend_usd <> 0 OR (free AND reported) THEN spend_usd END AS spend_usd,
       coalesce(configured, nullif(nullif(callsite, ''), 'ALL'), 'unattributed') AS category,
       coalesce(nullif(nullif(key_name, ''), 'ALL'), configured, 'unknown') AS app
FROM calls
CROSS JOIN LATERAL (SELECT (
    SELECT rule ->> 0 FROM jsonb_array_elements(%(categories)s::jsonb) WITH ORDINALITY rules (rule, position)
    WHERE callsite ~* (rule ->> 1) ORDER BY position LIMIT 1) AS configured) c
CROSS JOIN LATERAL (SELECT NOT usage_unknown AND coalesce(input_tokens, 0) + coalesce(output_tokens, 0) > 0 AS reported) r
LEFT JOIN usage_days ON started_at >= day_start AND started_at < day_end;

-- The one definition of a day's state: a source is partial for a day that any longer gap between two of its
-- neighbouring calls touches. The time after its last call so far is a gap too, and so is the time before its first.
-- The router is partial too for a day with an unrecorded call: its row may be on that day or the next, or lost.
-- Another outage no longer than that limit looks like a quiet spell and cannot be told apart from one.
CREATE TEMP TABLE usage_states ON COMMIT DROP AS
WITH gaps AS MATERIALIZED (
    SELECT * FROM (
        SELECT source, at AS until, coalesce(lag(at) OVER (PARTITION BY source ORDER BY at), '-infinity') AS since
        FROM (SELECT source, started_at AS at FROM usage_calls
              UNION ALL SELECT source, max(read_to) FROM usage_days, unnest(ARRAY['router', 'trace']) source
              GROUP BY source) stamps) neighbours
    WHERE until > since + make_interval(hours => %(gap)s)
)
SELECT d.*, source, coalesce(seen, 0) AS seen, coalesce(elsewhere, 0) AS elsewhere,
       CASE WHEN NOT held
              OR EXISTS (SELECT 1 FROM gaps WHERE gaps.source = s.source AND since < day_end AND until > day_start)
              OR (s.source = 'router' AND EXISTS (SELECT 1 FROM usage_calls c WHERE c.day = d.day AND unrecorded))
            THEN 'partial' ELSE 'complete' END AS state
FROM usage_days d CROSS JOIN unnest(ARRAY['router', 'trace']) s (source)
LEFT JOIN (SELECT day, source, count(*) AS seen, count(*) FILTER (WHERE NOT counted) AS elsewhere
           FROM usage_calls GROUP BY day, source) c USING (day, source);

-- A source never holds fewer calls for a closed day than it did, unless it lost some. Such a day keeps its stored rows,
-- and the run fails. An outage loses none: its day is written again, now as partial.
CREATE TEMP TABLE usage_kept ON COMMIT DROP AS
SELECT DISTINCT day FROM usage_states s JOIN {table} t USING (day, source)
WHERE t.category = 'ALL'
  AND s.seen < coalesce(t.calls, 0) + t.calls_elsewhere;
DELETE FROM usage_states WHERE day IN (SELECT day FROM usage_kept);

DELETE FROM {table} WHERE day IN (SELECT day FROM usage_states);
INSERT INTO {table} (
    day, state, day_start, day_end, source, category, model, app, calls_elsewhere, calls, calls_failed, calls_unknown, calls_unpriced,
    calls_fallback, runs, input_tokens, output_tokens, cached_tokens, input_tokens_p50, input_tokens_p95,
    input_tokens_max, output_tokens_p95, latency_ms_p50, latency_ms_p95, spend_usd)
-- Three levels: each category, model and app, each source's total (always written: it carries the source's state), the day.
SELECT s.day, CASE WHEN bool_and(s.state = 'complete') THEN 'complete' ELSE 'partial' END, day_start, day_end,
       coalesce(s.source, 'ALL'),
       CASE GROUPING(category) WHEN 1 THEN 'ALL' ELSE category END,
       CASE GROUPING(model) WHEN 1 THEN 'ALL' ELSE model END,
       CASE GROUPING(app) WHEN 1 THEN 'ALL' ELSE app END,
       CASE WHEN GROUPING(s.source) = 0 AND GROUPING(category) = 1 THEN max(elsewhere) END,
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
GROUP BY GROUPING SETS ((s.day, day_start, day_end, s.source, category, model, app),
                        (s.day, day_start, day_end, s.source), (s.day, day_start, day_end))
HAVING GROUPING(category) = 1 OR category IS NOT NULL;

-- The verdict: the newest closed day, the days written, the due days kept, the others, the due days that are
-- partial, by the sources that are, and the other partial days of the export.
WITH partial AS (
    SELECT day, string_agg(source, ', ' ORDER BY source) AS sources
    FROM {table} WHERE source <> 'ALL' AND category = 'ALL' AND state = 'partial' GROUP BY day
)
SELECT (SELECT max(day) FROM usage_days), ARRAY(SELECT DISTINCT day FROM usage_states ORDER BY day),
       ARRAY(SELECT day FROM usage_kept JOIN usage_days USING (day) WHERE due ORDER BY day),
       ARRAY(SELECT day FROM usage_kept JOIN usage_days USING (day) WHERE NOT due ORDER BY day),
       (SELECT coalesce(jsonb_object_agg(sources, days), '{}')
        FROM (SELECT sources, array_agg(day ORDER BY day) AS days
              FROM partial WHERE day IN (SELECT day FROM usage_days WHERE due) GROUP BY sources) grouped),
       ARRAY(SELECT day FROM partial WHERE day NOT IN (SELECT day FROM usage_days WHERE due)
             AND day > (SELECT max(day) FROM usage_days) - %(export)s::int ORDER BY day)
