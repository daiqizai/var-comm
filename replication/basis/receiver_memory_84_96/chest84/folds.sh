#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../select76/env.sh
case "$1" in
MHEALTH) dir=.; n=5;;
PAMAP2) dir=../pam85; n=3;;
*) exit 2;;
esac
mkdir -p "$dir"/{logs,tables,cache}
pids=()
for (( i=0; i<n; ++i )); do
 "$PY" trial.py "$1" "$i" >"$dir/logs/fold$i.log" 2>&1 & pids+=($!)
done
res=0
for k in "${pids[@]}";do wait "$k" || res=1; done
tail -n 4 "$dir"/logs/fold*.log
exit "$res"
