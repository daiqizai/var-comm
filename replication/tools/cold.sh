#!/usr/bin/env bash
# The three inputs are a frozen base tree, the DSADS evidence folder, and a new run directory.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
base="$(realpath "$1")"
evidence="$(realpath "$2")"
mkdir "$3"
dest="$(realpath "$3")"
export VAR_PY="${VAR_PY:-python3}"
"$VAR_PY" "$HERE/stage.py" "$base" "$dest"
cp -r "$evidence/." "$dest/dsads98/evidence/"
cp "$HERE/controls.py" "$HERE/host.cpp" "$dest/extra99"
cd "$dest"
source select76/env.sh
bash "$HERE/build.sh"
g++ -O3 -Wall -Wextra -Werror -std=c++17 -fPIC -shared extra99/host.cpp -o extra99/cache/host.so
jobs=()
for name in DSADS MHEALTH PAMAP2;do
  bash "$HERE/folds.sh" "$name" >"$name.log" 2>&1 & jobs+=($!)
done
rc=0
for pid in "${jobs[@]}";do wait "$pid" || rc=1;done
if ((rc)); then tail -n10 ./*.log;exit 1;fi
bash "$HERE/transfer.sh" >transfer.log 2>&1 & other=$!
"$PY" extra99/controls.py MHEALTH PAMAP2 DSADS >native.log 2>&1
wait "$other"
echo "All three sources finished"
