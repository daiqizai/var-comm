#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p .cache results
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export HOME="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache" JOBLIB_TEMP_FOLDER="$PWD/.cache"
export MPLCONFIGDIR="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache" PYTHONHASHSEED=0
exec $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B -u "$@"
