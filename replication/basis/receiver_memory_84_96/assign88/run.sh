#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ../select76/env.sh
mkdir -p tables logs cache
if [[ "$1" == "build" ]];then
 g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared multi.cpp -o cache/multi.so
 "$PY" allocate.py dp
 exit
fi
n=5; if [[ "$1" == "PAMAP2" ]];then n=3;fi
pids=()
for ((i=0;i<n;i++));do "$PY" allocate.py "$1" "$i" >"logs/$1$i.log" 2>&1 & pids+=($!);done
rc=0;for k in "${pids[@]}";do wait "$k" || rc=1;done
tail -n 6 logs/"$1"*.log
exit "$rc"
