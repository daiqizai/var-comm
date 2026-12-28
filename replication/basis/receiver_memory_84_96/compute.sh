#!/usr/bin/env bash
# Intended for a fresh copy. Recompile the packet codecs using the local compiler.
set -euo pipefail
cd "$(dirname "$0")"
source select76/env.sh
for d in follow68 relay69 chest84 pam85 work86 rows87 assign88 exact89 cut90 quota91; do mkdir -p "$d"/{cache,tables,logs}; done
compile_source(){
  g++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror "$1" -o "$2"
}
compile_source follow68/refine.cpp follow68/cache/refine.so
compile_source relay69/rank.cpp relay69/cache/rank.so
compile_source extra61/integral.cpp cut90/cache/integral.so
bash align79/build.sh
bash rows87/run.sh build
bash assign88/run.sh build
"$PY" cut90/link.py >cut90/logs/link.log
"$PY" exact89/exact.py >exact89/logs/verify.log
"$PY" free94/frontier.py >free94/verification.log
"$PY" hier96/cap.py >hier96/verification.log
run_source(){
  local name="$1"
  bash chest84/folds.sh "$name"
  "$PY" chest84/analyze.py "$name"
  "$PY" work86/moment.py "$name" &
  local moment_id=$!
  bash rows87/run.sh "$name"
  "$PY" rows87/compare.py "$name"
  bash assign88/run.sh "$name"
  "$PY" assign88/results.py "$name"
  "$PY" cut90/replay.py "$name"
  bash quota91/run.sh "$name"
  "$PY" quota91/match.py "$name"
  wait "$moment_id"
}
run_source MHEALTH >mhealth.log 2>&1 & a=$!
run_source PAMAP2 >pamap2.log 2>&1 & b=$!
rc=0
for pid in "$a" "$b";do wait "$pid" || rc=1; done
if ((rc));then tail -n 18 mhealth.log pamap2.log;exit 1;fi
"$PY" work86/moment.py transfer MHEALTH PAMAP2 >work86/logs/to_PAMAP2.log 2>&1 & a=$!
"$PY" work86/moment.py transfer PAMAP2 MHEALTH >work86/logs/to_MHEALTH.log 2>&1 & b=$!
for pid in "$a" "$b";do wait "$pid" || rc=1; done
if ((rc));then tail -n 10 work86/logs/*.log;exit 1;fi
bash shift92/run.sh >diagnostic.log 2>&1
bash blend93/run.sh >matched.log 2>&1
bash proxy95/run.sh >proxy.log 2>&1
