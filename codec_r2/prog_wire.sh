#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runtime/prog
pids=()
for shard in {0..19}; do
    "$P" -u prog_wire.py "$shard" 20 > "runtime/prog/$shard.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
