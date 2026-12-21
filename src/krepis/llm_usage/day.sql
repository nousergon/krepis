-- LiteLLM stores UTC in columns without a zone, 'failure' in status, and 0 for a figure it lacks.
WITH router AS (
    SELECT request_id, model, "startTime", "endTime", status IS DISTINCT FROM 'failure' AS ok,
           prompt_tokens, completion_tokens, spend, metadata,
           metadata -> 'spend_logs_metadata' AS caller,
           metadata -> 'usage_object' AS usage,
           (SELECT substr(tag, 10) FROM jsonb_array_elements_text(
                CASE jsonb_typeof(request_tags) WHEN 'array' THEN request_tags ELSE '[]' END) tag
            WHERE tag LIKE 'callsite:%%' LIMIT 1) AS callsite_tag
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= %(start)s::timestamptz AT TIME ZONE 'UTC'
      AND "startTime" < %(end)s::timestamptz AT TIME ZONE 'UTC'
), calls AS (
    SELECT 'router' AS source,
           coalesce(caller ->> 'callsite_id', callsite_tag) AS callsite,
           nullif(model, '') AS model, ok, caller ->> 'run_id' AS run_id,
           (metadata ->> 'attempted_fallbacks')::numeric > 0 AS fell_back,
           nullif(prompt_tokens, 0)::bigint AS input_tokens,
           nullif(completion_tokens, 0)::bigint AS output_tokens,
           coalesce(usage #>> '{prompt_tokens_details,cached_tokens}',
                    usage ->> 'cache_read_input_tokens')::numeric::bigint AS cached_tokens,
           extract(epoch FROM "endTime" - "startTime") * 1000 AS latency_ms,
           nullif(spend, 0)::double precision AS spend_usd
    FROM router
    UNION ALL
    SELECT 'trace', callsite, coalesce(response_model, request_model),
           status IS NOT DISTINCT FROM 'success', run_id,
           (record #>> '{krepis,route,fallback_used}')::boolean,
           tokens_in, tokens_out, tokens_cached, duration_ms, cost_usd_estimate
    FROM {trace_table} t
    WHERE started_at >= %(start)s AND started_at < %(end)s
      -- A traced call that went through the router is already in its spend log.
      AND NOT EXISTS (SELECT 1 FROM router r
                      WHERE r.request_id = t.record #>> '{krepis,route,edge_request_id}')
      AND NOT EXISTS (SELECT 1 FROM router r
                      WHERE r.caller ->> 'trace_id' = t.trace_id AND r.caller ->> 'span_id' = t.span_id)
), labelled AS (
    SELECT calls.*, coalesce(
        (SELECT rule ->> 0 FROM jsonb_array_elements(%(categories)s::jsonb) WITH ORDINALITY rules (rule, position)
         WHERE callsite ~* (rule ->> 1) ORDER BY position LIMIT 1),
        nullif(callsite, ''), 'unattributed') AS category
    FROM calls
)
INSERT INTO {table} (
    day, state, day_start, day_end, source, category, model, calls, calls_failed, calls_unpriced,
    calls_fallback, runs, input_tokens, output_tokens, cached_tokens, input_tokens_p50, input_tokens_p95,
    input_tokens_max, output_tokens_p95, latency_ms_p50, latency_ms_p95, spend_usd)
SELECT %(day)s, %(state)s, %(start)s, %(end)s,
       CASE GROUPING(source) WHEN 1 THEN 'ALL' ELSE source END,
       CASE GROUPING(category) WHEN 1 THEN 'ALL' ELSE category END,
       CASE GROUPING(model) WHEN 1 THEN 'ALL' ELSE coalesce(model, 'unknown') END,
       count(*), count(*) FILTER (WHERE NOT ok), count(*) FILTER (WHERE ok AND spend_usd IS NULL),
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
FROM labelled
GROUP BY GROUPING SETS ((source, category, model), ())
HAVING count(*) > 0
