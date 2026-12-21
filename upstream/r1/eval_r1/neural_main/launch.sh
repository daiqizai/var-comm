#!/bin/bash
set -eu
source env.sh
for rank in 0 1 2 3; do
    "$PY" -u worker.py "$rank" 4 >> "$R/worker$rank.log" 2>&1 &
done
wait
