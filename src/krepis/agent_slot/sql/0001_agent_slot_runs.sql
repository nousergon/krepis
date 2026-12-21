CREATE SCHEMA IF NOT EXISTS praxis;

CREATE TABLE IF NOT EXISTS praxis.agent_slot_runs (
    run_id text PRIMARY KEY,
    agent text NOT NULL,
    ops_sha text NOT NULL,
    inputs_sha256 text NOT NULL,
    image_digest text NOT NULL,
    verdict text NOT NULL,
    reason text NOT NULL,
    reused boolean NOT NULL,
    cases integer NOT NULL,
    passed integer NOT NULL,
    build_s double precision,
    run_s double precision,
    ran_at timestamptz NOT NULL,
    written_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS agent_slot_runs_agent_ran_at
    ON praxis.agent_slot_runs (agent, ran_at);
