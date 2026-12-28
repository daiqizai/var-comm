#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p .cache
export TMPDIR="$PWD/.cache" TEMP="$PWD/.cache" TMP="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD/.cache"
export CUDA_VISIBLE_DEVICES="" NUMBA_CACHE_DIR="$PWD/.cache" JOBLIB_TEMP_FOLDER="$PWD/.cache" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=20261228
exec $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -u "$@"
