#!/bin/bash
# Re-grade every finished trial of a Harbor job with the current grader2 source, offline and in parallel.
# Mounts the latest grader2, spec and site.json straight from ~/archbench/src (no task rebuild needed),
# runs in the task image with no network, the agent's saved output read-only, and writes
# <trial>/regrade/{report,reward}.json. Blends in <trial>/style/style.json when style2.sh has made it.
# The in-run verifier result is left untouched.
#   usage: regrade2.sh <job_name> [parallel=4]
#   ONLY=<glob> limits it to matching trial dirs, e.g. ONLY='city-lot-house__*'.
set -euo pipefail
JOB=${1:?job name}; P=${2:-4}
export SRC=$HOME/archbench/src
JOBDIR=$HOME/archbench/jobs/$JOB
GRADER_MD5=$(cat "$SRC"/archbench/grader2/*.py | md5sum | awk '{print $1}')
export GRADER_MD5
one() {
  d=${1%/}
  jq -e '.finished_at != null' "$d/result.json" >/dev/null 2>&1 || { echo "skip (running) $(basename "$d")"; return; }
  task=$(jq -r '.task_name' "$d/result.json" | awk -F/ '{print $NF}')
  out="$d/artifacts/app/output"
  # Up to date: same grader source and no newer style score. FORCE=1 re-grades anyway.
  if [ -z "${FORCE:-}" ] && [ -s "$d/regrade/reward.json" ] && [ "$(cat "$d/regrade/grader.md5" 2>/dev/null)" = "$GRADER_MD5" ] \
     && { [ ! -s "$d/style/style.json" ] || [ "$d/style/style.json" -ot "$d/regrade/reward.json" ]; }; then
    printf '%-34s up to date regrade=%s\n' "$(basename "$d")" "$(jq -r '.reward' "$d/regrade/reward.json")"; return
  fi
  mkdir -p "$d/regrade" "$d/style" && rm -f "$d/regrade/"*.json
  if [ -d "$out" ]; then
    timeout 1800 docker run --rm --network none --cpus 1 --memory 6g \
      -v "$out":/app/output:ro -v "$SRC/archbench/grader2":/tests/grader2:ro \
      -v "$SRC/tasks-v2/$task/spec":/tests/spec:ro -v "$SRC/tasks-v2/$task/site.json":/tests/site.json:ro \
      -v "$d/regrade":/logs/verifier -v "$d/style":/style:ro archbench-env:0.2 \
      python3 -I /tests/grader2/run.py --spec /tests/spec --site /tests/site.json --output /app/output \
        --report /logs/verifier/report.json --reward /logs/verifier/reward.json --style /style/style.json \
      > "$d/regrade/stdout.txt" 2>&1 || true
  fi
  [ -s "$d/regrade/reward.json" ] || echo '{"reward": 0.0}' > "$d/regrade/reward.json"
  echo "$GRADER_MD5" > "$d/regrade/grader.md5"
  printf '%-34s %-15s in-run=%s regrade=%s\n' "$(basename "$d")" "$task" \
    "$(jq -r '.verifier_result.rewards.reward // "-"' "$d/result.json")" "$(jq -r '.reward' "$d/regrade/reward.json")"
}
export -f one
ls -d "$JOBDIR"/${ONLY:-*}/ 2>/dev/null | while read -r d; do [ -f "$d/result.json" ] && echo "$d"; done | xargs -P "$P" -I{} bash -c 'one "$@"' _ {}
