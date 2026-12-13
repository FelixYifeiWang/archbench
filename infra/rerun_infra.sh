#!/bin/bash
# Re-run the (task, model) pairs that only have infrastructure failures so far (see rerun_pairs.py).
# One Harbor job per task: <prefix>-<task>. HARNESS=<dir> picks the harness copy, as in run_v2.sh.   usage: [ONLY=regex] rerun_infra.sh <prefix> <job> [<job> ...]
set -euo pipefail
export PATH=~/.local/bin:$PATH
cd ~/archbench
PREFIX=${1:?prefix}; shift
PAIRS=$(PYTHONPATH=~/archbench/src python3 rerun_pairs.py ~/archbench/jobs "$@" | grep -E "${ONLY:-.}" || true)  # ONLY=openai/ limits to one provider
[ -n "$PAIRS" ] || { echo "nothing to re-run"; exit 0; }
echo "$PAIRS"
for task in $(echo "$PAIRS" | awk '{print $1}' | sort -u); do
  ARGS=()
  for m in $(echo "$PAIRS" | awk -v t="$task" '$1 == t {print $2}'); do ARGS+=(-m "$m"); done
  PYTHONPATH=${HARNESS:-$HOME/archbench/src/harness} setsid nohup harbor run -p "harbor-tasks-v3/$task" \
    -a archbench_agent.agent:ArchbenchAgent "${ARGS[@]}" --ak max_turns=150 -k 1 -n 8 \
    --env-file ~/archbench/.env -o jobs --job-name "$PREFIX-$task" -y -q > "$PREFIX-$task.log" 2>&1 < /dev/null &
  echo "started $PREFIX-$task (${#ARGS[@]} args)"
done
