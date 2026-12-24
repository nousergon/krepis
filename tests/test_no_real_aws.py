"""A swallowed SDK exception must still fail the test at teardown."""

import os
from pathlib import Path
import subprocess
import sys


def test_a_test_that_calls_real_aws_passes_unnoticed(tmp_path):
    (tmp_path / "conftest.py").write_text(
        Path(__file__).with_name("conftest.py").read_text()
    )
    (tmp_path / "test_attempt.py").write_text(
        """
import boto3
from botocore.config import Config


def test_swallowed_request():
    # Loopback keeps the negative control safe even before the guard exists.
    client = boto3.client(
        "s3", endpoint_url="http://127.0.0.1:9",
        config=Config(retries={"max_attempts": 0}),
    )
    try:
        client.list_buckets()
    except Exception:
        pass
"""
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in sys.path)
    env["PYTEST_ADDOPTS"] = ""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_attempt.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "1 passed, 1 error" in output, output
    assert "ERROR at teardown of test_swallowed_request" in output, output
    assert "Real AWS requests attempted: GET 127.0.0.1" in output, output
