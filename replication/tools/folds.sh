#!/usr/bin/env bash
set -euo pipefail
source select76/env.sh
name="$1"
case "$name" in
 MHEALTH) n=5;;
 PAMAP2) n=3;;
 DSADS) n=4;;
 *) exit 1;;
esac
fold_job(){
 local i="$1"
 for script in chest84/trial.py rows87/shadow.py assign88/allocate.py quota91/sweep.py;do
   echo "$script"; "$PY" -u "$script" "$name" "$i" || return 1
 done
 "$PY" -u proxy95/proxy.py "$name" "$name" "$i"
}
pids=()
for ((i=0;i<n;i++));do fold_job "$i" >"extra99/logs/$name$i.log" 2>&1 & pids+=($!);done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
if ((rc));then tail -n15 extra99/logs/"$name"*.log;exit 1;fi
for script in chest84/analyze.py rows87/compare.py assign88/results.py cut90/replay.py quota91/match.py;do
 "$PY" "$script" "$name"
done
if [[ "$name" == DSADS ]];then "$PY" proxy95/proxy.py DSADS;fi
