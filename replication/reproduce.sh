#!/usr/bin/env bash
# Full run in a new directory. Uses only the included derived inputs.
set -euo pipefail
cd "$(dirname "$0")"
export VAR_PY="$(command -v "${VAR_PY:-python3}")"
export PYTHONDONTWRITEBYTECODE=1
source basis/receiver_memory_84_96/select76/env.sh
"$VAR_PY" -B verify.py
logdir="$(mktemp -d "$PWD/reproduction.XXXXXX")"
dest="$logdir/trial"
echo "New output in $logdir"
export MPLCONFIGDIR="$logdir/mpl" XDG_CACHE_HOME="$logdir/cache"
bash tools/cold.sh basis/receiver_memory_84_96 trial/dsads98/evidence "$dest"
bash tools/testmore.sh "$dest" basis
"$VAR_PY" -B tools/snapshot.py "$dest" "$logdir/results.csv"
"$VAR_PY" -B tools/plots.py "$dest" math "$logdir/figs"
"$VAR_PY" -B tools/compare.py trial "$dest"

bash extension/rerun.sh "$PWD" "$logdir/static_slots"
bash extension/decoder/validate.sh "$logdir/static_slots"
"$VAR_PY" -B extension/tools/plot.py "$logdir/figs"
