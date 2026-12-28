#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../select76/env.sh
mkdir -p logs tables
"$PY" matched.py MHEALTH PAMAP2 >logs/PAMAP2.log 2>&1 & a=$!
"$PY" matched.py PAMAP2 MHEALTH >logs/MHEALTH.log 2>&1 & b=$!
rc=0;for pid in "$a" "$b";do wait "$pid"||rc=1;done
cat logs/{PAMAP2,MHEALTH}.log;exit "$rc"
