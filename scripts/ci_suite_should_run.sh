#!/usr/bin/env bash
# Print "true" or "false": should the full suite run for this event?
#
# "false" only for a pull request whose entire diff is documentation.
# Every other case prints "true", including a diff that cannot be read,
# so a failure here runs the suite instead of skipping it.
#
# Documentation paths (docs-only when nothing else changed):
#   **/*.md **/*.markdown **/*.mdx **/*.rst **/*.adoc
#   docs/**
#   LICENSE LICENSE.* NOTICE NOTICE.* COPYING COPYING.*
#   AUTHORS AUTHORS.* CHANGELOG CHANGELOG.* CODE_OF_CONDUCT CODE_OF_CONDUCT.*
set -u

decision() {
  printf '%s\n' "$1"
}

event="${EVENT_NAME:-}"
base="${BASE_SHA:-}"

if [ "$event" != "pull_request" ] || [ -z "$base" ]; then
  decision true
  exit 0
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  decision true
  exit 0
fi

root="$(git rev-parse --show-toplevel)" || {
  decision true
  exit 0
}
cd "$root" || {
  decision true
  exit 0
}

if ! git cat-file -e "${base}^{commit}" >/dev/null 2>&1; then
  if ! git fetch --no-tags --depth=1 origin "$base" >/dev/null 2>&1; then
    decision true
    exit 0
  fi
fi

if ! git cat-file -e "${base}^{commit}" >/dev/null 2>&1; then
  decision true
  exit 0
fi

# git pathspec globs. A non-empty diff that excludes down to nothing is
# documentation-only. An empty diff is not: run the suite.
excludes=(
  ':(exclude,glob)**/*.md'
  ':(exclude,glob)**/*.markdown'
  ':(exclude,glob)**/*.mdx'
  ':(exclude,glob)**/*.rst'
  ':(exclude,glob)**/*.adoc'
  ':(exclude,glob)docs/**'
  ':(exclude,glob)LICENSE'
  ':(exclude,glob)LICENSE.*'
  ':(exclude,glob)NOTICE'
  ':(exclude,glob)NOTICE.*'
  ':(exclude,glob)COPYING'
  ':(exclude,glob)COPYING.*'
  ':(exclude,glob)AUTHORS'
  ':(exclude,glob)AUTHORS.*'
  ':(exclude,glob)CHANGELOG'
  ':(exclude,glob)CHANGELOG.*'
  ':(exclude,glob)CODE_OF_CONDUCT'
  ':(exclude,glob)CODE_OF_CONDUCT.*'
)

if ! all="$(git diff --name-only "$base" HEAD)"; then
  decision true
  exit 0
fi
if ! code="$(git diff --name-only "$base" HEAD "${excludes[@]}")"; then
  decision true
  exit 0
fi

if [ -n "$all" ] && [ -z "$code" ]; then
  decision false
  exit 0
fi

decision true
exit 0
