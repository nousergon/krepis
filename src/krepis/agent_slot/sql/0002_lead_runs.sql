-- One row for each run of a track lead, kept after the run folder has dropped it (lead_rows).
-- agent_slot_runs holds release tests, with test cases and an image for each row, so it doesn't fit.
CREATE TABLE IF NOT EXISTS praxis.lead_runs (
    agent text NOT NULL,
    fire text NOT NULL,
    track text,                       -- owner/repository#issue
    started_at timestamptz,
    ended_at timestamptz,             -- empty until the run has ended
    step text NOT NULL,               -- waiting, working, review or stopped, as in lead_run.ledger
    reason text,                      -- the fixed code of what stopped the run or holds it
    model text,
    item text,                        -- the issue the run worked on, owner/repository#issue
    pull_request text,                -- its address
    planned jsonb NOT NULL,           -- the issues the plan changes, a list of owner/repository#issue
    refused jsonb NOT NULL,           -- the changes that the bot refused, with its reasons
    question text,                    -- what a person has to decide
    said text,                        -- the lead's own words on what the run changed
    trace_id text,                    -- empty when the run has no trace
    written_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (agent, fire)
);
