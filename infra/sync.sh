#!/bin/bash
# Push local source (code, tasks, docs) to the host's ~/archbench/src. Never sends keys or host state.
set -euo pipefail
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'infra/known_hosts' --exclude 'infra/host.env' \
  --exclude 'web/data' --exclude '*.egg-info' -cf - pyproject.toml archbench tests tasks tasks-v2 harness web docs IMPLEMENTATION_PLAN.md 2>/dev/null \
  | ssh -F infra/ssh_config archbench 'mkdir -p ~/archbench/src && tar -C ~/archbench/src -xf - 2>/dev/null'
