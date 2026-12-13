#!/bin/bash
# After the gpt-6.3-astra run (job astra63, harness 2.0.0 in src/harness20): re-run pairs with only infra
# failures (two rounds, same harness), score offline (style + regrade), then collect every v2 job into
# ~/archbench/web2data-v39. Writes ~/archbench/astra63.done when finished.   log: ~/archbench/astra63_post.log
set -uo pipefail
cd ~/archbench
export HARNESS=$HOME/archbench/src/harness20
rm -f astra63.done
(while [ ! -f astra63.done ]; do touch /var/tmp/archbench-keepalive; sleep 300; done) &
wait_harbor() { while pgrep -f "[h]arbor run -p" >/dev/null; do sleep 60; done; }
log() { echo "[$(date -u +%H:%M)] $*"; }
wait_harbor
JOBS=astra63
for round in 1 2; do
  log "infra re-run round $round"
  ONLY=openai/gpt-6.3-astra ./rerun_infra.sh "astra63-rr$round" $JOBS
  sleep 20
  wait_harbor
  JOBS="$JOBS $(cd jobs && ls -d "astra63-rr$round"-* 2>/dev/null | tr '\n' ' ')"
done
log "scoring: $JOBS"
./post2.sh 6 $JOBS >> post2.log 2>&1
log "collect"
OLD="pilot-v2 eval-v2 frontier-v2 rerun1-city-lot-house rerun1-stream-retreat rerun2-city-lot-house rerun3-meadow-villa rerun3-stream-retreat rerun4-meadow-villa"
JOBARGS=$(for j in $OLD $JOBS; do echo -n " --job $j"; done)
rm -rf web2data-v39
(cd src && python3 -m archbench.collect2 --jobs-dir ~/archbench/jobs $JOBARGS --tasks-src ~/archbench/src/tasks-v2 \
  --web ~/archbench/web2data-v39 --calibration ~/archbench/calibration.json --exclude-provider Anthropic \
  --notice "OpenAI models only for now.") 2>&1 | tail -20
log "done"
touch astra63.done
