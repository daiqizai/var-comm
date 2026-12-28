#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath "$1")"
source "$out/select76/env.sh"
export PYTHONDONTWRITEBYTECODE=1
pids=()
for spec in MHEALTH:5 PAMAP2:3 DSADS:4; do
    for ((i=0;i<${spec#*:};i++));do
        name="${spec%:*}"
        "$PY" -B "$here/transmit.py" "$out" "$name" "$i" > "$out/logs/$name$i.log" 2>&1 &
        pids+=($!)
        if ((${#pids[@]}==6));then
            rc=0;for j in "${pids[@]}";do wait "$j" || rc=1;done
            if ((rc)); then tail -n12 "$out"/logs/*.log;exit 1;fi
            pids=()
        fi
    done
done
for j in "${pids[@]}";do wait "$j";done
tail -n2 "$out"/logs/*.log
