ALTER TABLE {slot_runs_table} ADD COLUMN IF NOT EXISTS runner_version text NOT NULL DEFAULT '';
