#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh cpu
exec 9>>runtime/pipeline.lock
flock -n 9
MALLOC_PERTURB_=255 "$PY" -u pareto_b3.py &
b3=$!
"$PY" -u pareto_plan.py
wait "$b3"
"$PY" -u pareto_export.py
"$PY" test_pareto.py
bash checksum.sh
