#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache"
mkdir -p .cache results
python_bin=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$python_bin" run_stage_a.py
"$python_bin" run_stage_b.py
"$python_bin" run_stage_c_bfcl.py
"$python_bin" verify.py
"$python_bin" make_report.py
