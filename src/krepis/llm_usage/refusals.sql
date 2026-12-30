-- Whether a stored day was cut at other hours than these settings cut it, and whether `since` is a day whose calls, or
-- those of the 24 hours before it, the router may have dropped.
SELECT EXISTS (SELECT 1 FROM {table}
               WHERE day_start <> (day + make_time(%(hour)s, 0, 0)) AT TIME ZONE %(zone)s
                  OR day_end <> (day + 1 + make_time(%(hour)s, 0, 0)) AT TIME ZONE %(zone)s),
       (%(since)s::date + make_time(%(hour)s, 0, 0)) AT TIME ZONE %(zone)s - interval '24 hours'
           < %(now)s::timestamptz - %(retention)s::int * interval '24 hours'
