#!/bin/bash
# Offline scoring pass over every v2 job: style judge, then regrade (both skip trials already done).
# Safe to run while Harbor jobs are still going: unfinished trials are skipped and picked up next pass.
#   usage: post2.sh [parallel=4] [job ...]   (log: ~/archbench/post2.log)
set -uo pipefail
P=${1:-4}
cd "$HOME/archbench"
# Jobs to score: the arguments after the parallelism, or the first v2 run's jobs.
shift || true
JOBS=${*:-"pilot-v2 eval-v2 frontier-v2 $(cd jobs && ls -d rerun*-* 2>/dev/null | tr '\n' ' ')"}
for j in $(for x in $JOBS; do [ -d "jobs/$x" ] && echo "jobs/$x"; done); do
  job=$(basename "$j")
  echo "== $job style $(date -u +%H:%M)"
  ./style2.sh "$job" "$P" | grep -v '^$' | tail -n +1 >/dev/null
  echo "== $job regrade $(date -u +%H:%M)"
  ./regrade2.sh "$job" "$P" | grep -v 'up to date'
done
echo "== done $(date -u +%H:%M)"
