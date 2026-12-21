#!/bin/bash
set -eu
source env.sh cpu
exec 9>runtime/pipeline.lock
flock -n 9
if [[ ${1:-} == resume ]]; then
    bash rd.sh 0 1 2 3 4 5
else
    while [[ $(find runtime/rd -name '*.json' | wc -l) -lt 504 ]]; do sleep 10; done
fi
test "$(find runtime/rd -name '*.json' | wc -l)" = 504
(source env.sh 1; "$PY" -u wireless.py >runtime/logs/sanity 2>&1)
"$PY" -u schedule.py
(source env.sh 3; "$PY" -u film.py)
"$PY" -u export.py
bash checksum.sh
