-- Wording misses a bench recorded without refusing (reply_check.STYLE).
ALTER TABLE {slot_runs_table} ADD COLUMN IF NOT EXISTS style_misses integer NOT NULL DEFAULT 0;
