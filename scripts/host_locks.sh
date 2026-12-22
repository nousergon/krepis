#!/usr/bin/env bash
# host_locks.sh PIN DIR: compile each locks/<name>.in into DIR/<name>-host.lock, with every package
# hashed, and prove that a host can install it. PIN is what follows "krepis[extras]": "==1.2.3" for a
# published version, " @ file:///path/to/krepis.whl" for a wheel under test.
set -euo pipefail
pin=$1
mkdir -p "$2"
out=$(cd "$2" && pwd)
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# PyPI's servers show a new version at different times: one that has it proves nothing about the next.
retry() {
  for _ in $(seq 7); do if "$@"; then return; fi; sleep 45; done
  "$@"
}
for source in locks/*.in; do
  name=$(basename "$source" .in)
  sed "s|^krepis\(\[.*\]\)\$|krepis\1$pin|" "$source" > "$work/$name.in"
  grep -qF "]$pin" "$work/$name.in"  # an unpinned krepis would lock whatever is newest
  rm -f "$out/$name-host.lock"  # uv keeps the hashes of a lock it finds there
  retry uv --no-config pip compile --quiet --universal --python-version 3.12 --generate-hashes --no-header \
    --no-annotate --refresh-package krepis --output-file "$out/$name-host.lock" "$work/$name.in"
  # As nousergon_lib.host_release installs it.
  python3.12 -m venv "$work/$name"
  retry "$work/$name/bin/pip" install --quiet --no-deps --require-hashes -r "$out/$name-host.lock"
  "$work/$name/bin/pip" check
  # uv and pip only warn about an extra that a package does not have, and leave its packages out.
  "$work/$name/bin/python" - "$source" <<'EOF'
import re, sys
from importlib.metadata import metadata
for package, extras in re.findall(r"^([\w.-]+)\[(.+?)\]", open(sys.argv[1]).read(), re.M):
    missing = set(extras.split(",")) - set(metadata(package).get_all("Provides-Extra") or [])
    if missing:
        sys.exit(f"{package} has no extra {sorted(missing)}")
EOF
done
"$work/router/bin/litellm" --version
