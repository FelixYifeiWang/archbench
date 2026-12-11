#!/bin/bash
# Style judge for every finished trial of a job. Renders each submission in the task image (no network),
# then asks the two judges (keys loaded from ~/archbench/.env, never printed). Writes <trial>/style/
# {view-*.png, plan-*.png, views.json, style.json}. Re-runs skip what is already there.
#   usage: style2.sh <job_name> [parallel=4]
set -euo pipefail
JOB=${1:?job name}; P=${2:-4}
export SRC=$HOME/archbench/src PY=/home/ubuntu/.local/share/uv/tools/harbor/bin/python
JOBDIR=$HOME/archbench/jobs/$JOB
set -a; . "$HOME/archbench/.env"; set +a
one() {
  d=${1%/}
  jq -e '.finished_at != null' "$d/result.json" >/dev/null 2>&1 || return 0
  task=$(jq -r '.task_name' "$d/result.json" | awk -F/ '{print $NF}')
  out="$d/artifacts/app/output"
  [ -d "$out" ] || { printf '%-34s no output\n' "$(basename "$d")"; return 0; }
  mkdir -p "$d/style"
  if [ ! -s "$d/style/views.json" ]; then
    timeout 900 docker run --rm --network none --cpus 1 --memory 6g -v "$SRC":/src:ro -v "$out":/app/output:ro \
      -v "$SRC/tasks-v2/$task/site.json":/site.json:ro -v "$d/style":/dest archbench-env:0.2 \
      python3 -I /src/archbench/style/render.py /app/output /site.json /dest > "$d/style/render.log" 2>&1 || true
  fi
  if ls "$d/style"/view-*.png >/dev/null 2>&1 && [ ! -s "$d/style/style.json" ]; then
    timeout 900 "$PY" -I "$SRC/archbench/style/judge.py" --views "$d/style" --brief "$SRC/tasks-v2/$task/brief.md" \
      --out "$d/style/style.json" > "$d/style/judge.log" 2>&1 || true
  fi
  printf '%-34s %s\n' "$(basename "$d")" "$(jq -c '{score, agreement}' "$d/style/style.json" 2>/dev/null || echo 'no style')"
}
export -f one
ls -d "$JOBDIR"/*/ | while read -r d; do [ -f "$d/result.json" ] && echo "$d"; done | xargs -P "$P" -I{} bash -c 'one "$@"' _ {}
