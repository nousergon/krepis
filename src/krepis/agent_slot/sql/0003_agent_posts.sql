-- One row for each message that an agent's scheduled job sent to its person, as `agens job list` gives it (post_rows).
-- lead_runs holds the runs of track leads, which mostly send nothing, so it doesn't fit.
CREATE TABLE IF NOT EXISTS praxis.agent_posts (
    agent text NOT NULL,
    event_id text NOT NULL,           -- Agens's own id of the run
    job text,
    run_id text,
    returned boolean NOT NULL,        -- the summary for a person who was just back
    sent_at timestamptz,
    text text,
    written_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (agent, event_id)
);
