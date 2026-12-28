#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache" PYTHONPYCACHEPREFIX="$PWD/.cache/pycache"
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
if [[ "$#" != 2 || "$1" != --mode || "$2" != dev ]]; then
    echo 'Dev only. Confirmation requires external authorization and a separately provisioned verifier.' >&2
    exit 2
fi
mkdir -p .cache
start=$SECONDS
"$PY" -B check.py
for phase in design years interpolation posterior tighten polish complete channel evaluate validate; do
    echo "$SECONDS start $phase"
    "$PY" -B "$phase.py" --mode dev
done
echo "CPU development completed in $((SECONDS-start)) seconds"
