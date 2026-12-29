#!/bin/sh
# package.sh VERSION FOLDER: a file that locks the program's wheel in FOLDER and its installer by hash. Then it installs them
# the way a server does.
set -eu
version=$1
out=$(cd "$2" && pwd)
wheel=$(basename "$out"/krepis_router-*.whl)
printf 'krepis-router @ file://%s\nnousergon-lib[github-app]\n' "$out/$wheel" > "$out/gateway.in"
uv --no-config pip compile --quiet --universal --python-version 3.12 --generate-hashes --no-header --no-annotate \
    --output-file "$out/here.lock" "$out/gateway.in"
sed "s|file://$out/|https://github.com/nousergon/krepis/releases/download/v$version/|" "$out/here.lock" > "$out/gateway-host.lock"
python -m venv "$out/venv"
"$out/venv/bin/pip" install --quiet --no-deps --require-hashes -r "$out/here.lock"
# It names its use and stops, so it runs here.
"$out/venv/bin/krepis-router" 2>&1 | grep -F 'usage: krepis-router'
