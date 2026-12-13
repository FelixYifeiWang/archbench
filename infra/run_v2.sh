#!/bin/bash
# v2 evaluation: harness v2 (archbench_agent) on the v2 tasks, each model at its provider default effort.
# HARNESS=<dir> runs another copy of the harness (e.g. src/harness20, the 2.0.0 the leaderboard ran on).
# Runs on the host.   usage: run_v2.sh <job_name> <models_file> [k=1] [concurrency=16]
set -euo pipefail
export PATH=~/.local/bin:$PATH
cd ~/archbench
JOB=${1:?job name}; MODELS_FILE=${2:?models file}; K=${3:-1}; N=${4:-16}
TASKS=${TASKS:-$HOME/archbench/harbor-tasks-v3}
ARGS=()
while read -r m; do
  [[ -z "$m" || "$m" == \#* ]] && continue
  ARGS+=(-m "$m")
done < "$MODELS_FILE"
[ ${#ARGS[@]} -gt 0 ] || { echo "no models in $MODELS_FILE" >&2; exit 1; }
PYTHONPATH=${HARNESS:-$HOME/archbench/src/harness} harbor run -p "$TASKS" -a archbench_agent.agent:ArchbenchAgent "${ARGS[@]}" \
  --ak max_turns=150 -k "$K" -n "$N" --env-file ~/archbench/.env -o jobs --job-name "$JOB" -y -q
