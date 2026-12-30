"""Each program that keeps a table runs with a login that may create tables in the schemas it uses, but no schema."""
from __future__ import annotations

import os
from contextlib import closing

import pytest

from krepis.llm_usage import daily
from krepis.llm_usage.settings import DailySettings
from krepis.router_calls import sync
from krepis.router_probes import funded_depth, model_probe_host

USAGE = DailySettings(dsn_parameter="example", table="rights_a.usage_day", router_calls_table="rights_a.call",
                      timezone="UTC",
                      day_start_hour=0, retention_days=90, categories={"example": "x"},
                      export={"bucket": "example", "key": "table.json"}, console_schema="rights_b")
PROGRAMS = {
    "router_calls": ("rights_a",
                     [sync._sql("schema.sql").format(schema="rights_a", table="rights_a.call", name="call")]),
    "llm_usage": ("rights_a, rights_b", [daily._sql("schema.sql", USAGE)]),
    "funded_depth": ("praxis", funded_depth.DDL),
    "model_probe": ("praxis", model_probe_host.DDL),
}


@pytest.mark.parametrize("program", PROGRAMS)
def test_a_login_that_may_not_create_schemas_can_prepare_its_tables(program):
    dsn = os.environ.get("KREPIS_TEST_DSN")
    if not dsn:
        if os.environ.get("CI"):
            pytest.fail("KREPIS_TEST_DSN is unset in CI")
        pytest.skip("set KREPIS_TEST_DSN to a scratch PostgreSQL database")
    psycopg2 = pytest.importorskip("psycopg2")
    schemas, statements = PROGRAMS[program]
    with closing(psycopg2.connect(dsn)) as conn:  # Nothing is committed, so the server keeps none of this.
        cursor = conn.cursor()
        cursor.execute("SELECT pg_advisory_xact_lock(1)")
        for schema in schemas.split(", "):
            cursor.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE; CREATE SCHEMA {schema}")
        cursor.execute(f"CREATE ROLE rights_test; GRANT USAGE, CREATE ON SCHEMA {schemas} TO rights_test;"
                       "SET LOCAL ROLE rights_test")
        for _ in range(2):  # The first run and every later one.
            for statement in statements:
                cursor.execute(statement, {"credits": "[]"} if program == "llm_usage" else None)
