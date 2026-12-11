#!/bin/bash
# OpenAI-only run on the current harness, end to end: every OpenAI model k=1 (frontier ones k=3 in all),
# up to two re-run rounds for infra failures, style + regrade, then collect into ~/archbench/web2data-oa.
# Writes ~/archbench/pipeline-oa.done when finished (log: ~/archbench/pipeline-oa.log).
#   usage: pipeline_oa.sh <prefix>      e.g. pipeline_oa.sh oa22
set -uo pipefail
PFX=${1:?job prefix}
cd ~/archbench
rm -f pipeline-oa.done
HARBOR='^/home/ubuntu/.local/share/uv/tools/harbor/bin/python /home/ubuntu/.local/bin/harbor run'
wait_harbor() { while pgrep -f "$HARBOR" >/dev/null; do sleep 30; done; }
log() { echo "[$(date -u +%H:%M)] $*"; }

log "start $PFX"
./run_v2.sh "$PFX" models/openai.txt 1 16 > "$PFX.log" 2>&1 &
./run_v2.sh "$PFX-frontier" models/openai-frontier.txt 2 8 > "$PFX-frontier.log" 2>&1 &
wait
wait_harbor
JOBS="$PFX $PFX-frontier"
for round in 1 2; do
  log "infra re-run round $round"
  ONLY=openai/ ./rerun_infra.sh "$PFX-rr$round" $JOBS
  sleep 20
  wait_harbor
  JOBS="$JOBS $(cd jobs && ls -d "$PFX-rr$round"-* 2>/dev/null | tr '\n' ' ')"
done
log "scoring: $JOBS"
./post2.sh 6 $JOBS >> post2.log 2>&1
log "collect"
VER=$(grep -o 'return "[0-9][0-9.]*"' src/harness/archbench_agent/agent.py | grep -o '[0-9][0-9.]*')
JOBARGS=$(for j in $JOBS; do echo -n " --job $j"; done)
rm -rf web2data-oa
(cd src && python3 -m archbench.collect2 --jobs-dir ~/archbench/jobs $JOBARGS --tasks-src ~/archbench/src/tasks-v2 \
  --web ~/archbench/web2data-oa --calibration ~/archbench/calibration.json \
  --notice "OpenAI models only for now, on harness $VER. Claude models are left out until they are re-run on the same harness.")
log "done"
touch pipeline-oa.done
