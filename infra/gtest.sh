#!/bin/bash
# Push local source to the host, then run a command in the task image (archbench-env:0.2) with the
# source mounted at /src (cwd /src, PYTHONPATH=/src). Example:
#   infra/gtest.sh python3 -m pytest -q archbench/grader2/tests
set -euo pipefail
cd "$(dirname "$0")/.."
infra/sync.sh
CMD=$(printf '%q ' "$@")
ssh -F infra/ssh_config archbench "touch /var/tmp/archbench-keepalive; docker run --rm -v ~/archbench/src:/src -w /src -e PYTHONPATH=/src -e MPLBACKEND=Agg archbench-env:0.2 bash -c $(printf '%q' "$CMD")"
