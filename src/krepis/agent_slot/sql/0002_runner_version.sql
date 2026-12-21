ALTER TABLE praxis.agent_slot_runs ADD COLUMN IF NOT EXISTS runner_version text NOT NULL DEFAULT '';
