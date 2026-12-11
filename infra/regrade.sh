#!/bin/bash
# Re-grade every finished trial of a Harbor job with a freshly built grader, offline.
# Runs the verifier's own test.sh in the task image, no network, the agent's saved output mounted read-only,
# and writes <trial>/regrade/{report,reward}.json. The in-run verifier result is left untouched.
#   usage: regrade.sh <job_name> [tasks_dir]
set -euo pipefail
JOB=${1:?job name}
TASKS=${2:-$HOME/archbench/harbor-tasks-v2}
JOBDIR=$HOME/archbench/jobs/$JOB
GRADER_MD5=$(md5sum "$TASKS"/*/tests/grade.py | awk '{print $1}' | sort -u)
[ "$(echo "$GRADER_MD5" | wc -l)" -eq 1 ] || { echo "tasks in $TASKS carry different graders" >&2; exit 1; }
for d in "$JOBDIR"/*/; do
  [ -f "$d/result.json" ] || continue
  jq -e '.finished_at != null' "$d/result.json" >/dev/null || { echo "skip (running) $(basename "$d")"; continue; }
  task=$(jq -r '.task_name' "$d/result.json" | awk -F/ '{print $NF}')
  out="$d/artifacts/app/output"
  mkdir -p "$d/regrade" && rm -f "$d/regrade/"*.json
  if [ -d "$out" ]; then
    docker run --rm --network none --cpus 1 --memory 4g \
      -v "$out":/app/output:ro -v "$TASKS/$task/tests":/tests:ro -v "$d/regrade":/logs/verifier \
      archbench-env:0.1 bash /tests/test.sh > "$d/regrade/stdout.txt" 2>&1 || true
  fi
  [ -s "$d/regrade/reward.json" ] || echo '{"reward": 0.0}' > "$d/regrade/reward.json"
  echo "$GRADER_MD5" > "$d/regrade/grader.md5"
  printf '%-28s %-14s in-run=%s regrade=%s\n' "$(basename "$d")" "$task" \
    "$(jq -r '.verifier_result.rewards.reward // "-"' "$d/result.json")" "$(jq -r '.reward' "$d/regrade/reward.json")"
done
