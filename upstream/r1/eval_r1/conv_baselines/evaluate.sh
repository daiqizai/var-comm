#!/usr/bin/env bash
# Start a fresh run or resume missing jobs without overwriting scored results.
set -eo pipefail
cd "$(dirname "$0")"
source env_conv.sh
mkdir -p "$CONV"/{jobs,stage,errors}
exec 9>"$CONV/eval.lock"
flock -n 9 || { echo "Evaluation already running"; exit 1; }
if [[ -f "$CONV/pool_done" ]]; then mv "$CONV/pool_done" "$CONV/pool_previous"; fi
if [[ ! -s "$CONV/benchmark.json" ]]; then "$PY" benchmark.py > "$CONV/bench.log"; fi
"$PY" validate_search.py
"$PY" verify_fit.py > "$CONV/verify.log"
"$PY" score.py >> "$CONV/scoring.log" 2>&1 &
scorer=$!
for pass in 1 2 3; do
    "$PY" run_suites.py >> "$CONV/pool-$pass.log" 2>&1
    "$PY" report.py
    if "$PY" -c 'import json,sys;sys.exit(not json.load(open("audit_conv_r1.json"))["complete"])'; then break; fi
done
touch "$CONV/pool_done"
wait "$scorer"
"$PY" report.py
"$PY" -c 'import json; assert json.load(open("audit_conv_r1.json"))["complete"], "Missing jobs, review runtime logs"'
sha256sum --check SHA256SUMS
"$PY" verify_results.py
