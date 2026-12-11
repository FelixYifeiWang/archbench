#!/bin/bash
# Grader calibration: for each task, break one base submission in known ways (stress2.py) and check that
# the score falls where it should (calibrate2.py). Bases are trial dirs given as task=trial_dir pairs.
# Writes ~/archbench/calibration/<task>.json and the merged ~/archbench/calibration.json.
#   usage: calib2.sh "<label>" meadow-villa=jobs/x/meadow-villa__abc [stream-retreat=...] [city-lot-house=...]
set -euo pipefail
LABEL=${1:?label}; shift
cd "$HOME/archbench"
SRC=$HOME/archbench/src
mkdir -p calibration
for pair in "$@"; do
  task=${pair%%=*}; trial=${pair#*=}
  (
    work=/tmp/calib-$task; rm -rf "$work"; mkdir -p "$work"
    model=$(jq -r '.agent.model_name // "?"' "$trial/config.json" | awk -F/ '{print $NF}')
    docker run --rm --network none --cpus 1 --memory 6g --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$SRC":/src:ro -v "$PWD/$trial/artifacts/app/output":/base:ro -v "$SRC/tasks-v2/$task":/task:ro -v "$work":/work \
      archbench-env:0.2 python3 -I /src/archbench/calibrate2.py --base /base --site /task/site.json --spec /task/spec \
        --work /work/v --out /work/out.json --label "$model ($LABEL)" > "calibration/$task.log" 2>&1
    cp "$work/out.json" "calibration/$task.json"
  ) &
done
wait
python3 - <<'PY'
import json, pathlib
d = pathlib.Path("calibration")
merged = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
pathlib.Path("calibration.json").write_text(json.dumps(merged, indent=1))
for t, r in merged.items():
    print(f"{t}: base {r['base']['score']:.3f}, {r['passed']}/{r['total']} ok")
PY
