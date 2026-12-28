#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../select76/env.sh
mkdir -p cache logs tables
pids=()
run_one(){
 "$PY" proxy.py "$1" "$2" "$3" >"logs/${1}_${2}_${3}.log" 2>&1 & pids+=($!)
}
for f in 0 1 2 3 4;do run_one MHEALTH MHEALTH "$f";done
for f in 0 1 2;do run_one PAMAP2 PAMAP2 "$f";done
run_one MHEALTH PAMAP2 all
run_one PAMAP2 MHEALTH all
rc=0
for id in "${pids[@]}";do wait "$id"||rc=1;done
if ((rc));then tail -n 7 logs/*.log;exit 1;fi
for t in MHEALTH PAMAP2;do "$PY" proxy.py "$t";done
