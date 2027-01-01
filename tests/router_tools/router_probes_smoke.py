"""Run the installed spend export in a venv that holds only its extras.

A package missing there makes it fail every day and shows nowhere else: the test suite's own
environment has them all. The stores are a closed port, so the run ends unmeasured (exit 2), and
the libraries log those failures with text that must not get out.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

root = Path(tempfile.mkdtemp())
row = {"id": "one", "provider": "p1", "status": "active", "reachable_from": ["ec2"], "model": "m", "route": "egress_proxy",
       "api_key_env": "SMOKE_KEY", "api_base": "http://127.0.0.1:1", "upstream_host": "localhost",
       "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0}
(root / "registry.yaml").write_text(yaml.safe_dump({"schema_version": 1, "model_groups": {"low": ["one"]}, "models": [row]}))
(root / "settings.yaml").write_text(yaml.safe_dump({"router_probes": {
    "region": "us-east-1", "exec_context": "ec2", "registry_path": str(root / "registry.yaml"),
    "metrics_dsn_parameter": "/x/DSN",
    "results_bucket": "bucket-x", "spend_export_prefix": "spend", "router_calls_table": "x.call",
    "state_dir": str(root)}}))
(root / "spend").mkdir(mode=0o755)
environment = {"PATH": os.environ["PATH"], "HOME": str(root),
               "AWS_ENDPOINT_URL": "https://localhost:1", "AWS_MAX_ATTEMPTS": "1", "AWS_EC2_METADATA_DISABLED": "true",
               "AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x"}
summary = "0 of 1 ok; NOT MEASURED: input (RuntimeError at metrics.py"
done = subprocess.run([sys.executable, "-I", "-m", "krepis.router_probes.spend_export", "--config", root / "settings.yaml"],
                      env=environment, capture_output=True, text=True, check=False)
lines = done.stderr.splitlines() or [""]
bad = [text for text in ("Traceback", "Could not connect", "ModuleNotFound") if text in done.stdout + done.stderr]
if done.returncode != 2 or summary not in lines[-1] or bad:
    sys.exit(f"spend_export exited {done.returncode}, expected 2 and {summary!r}, with {bad}:\n{done.stdout}{done.stderr}")
print(lines[-1])
