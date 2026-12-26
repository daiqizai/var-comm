#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1
export PYTHONPATH="/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src:/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/external_l1_l2_parallel_verify_20261226/runtime/pydeps"
PY=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export TMPDIR="${TMPDIR:-/tmp}"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor_liulu_wave1"
export TRITON_CACHE_DIR="$TMPDIR/triton_liulu_wave1" CUDA_CACHE_PATH="$TMPDIR/cuda_liulu_wave1"
export MPLCONFIGDIR="$TMPDIR/mplwave2" OPENBLAS_NUM_THREADS=1
"$PY" -u tests/test_wave2.py
"$PY" -u experiments/run_exp4_matryoshka_mimo.py --stage train
"$PY" -u experiments/run_exp4_matryoshka_mimo.py --stage eval
"$PY" -u experiments/run_exp3_ada_rdp.py
"$PY" -u experiments/check_exp3_endpoint.py
"$PY" -u experiments/run_exp5_subband_mimo_diff.py
"$PY" -u experiments/run_exp3_ada_rdp.py --projected
"$PY" -u experiments/run_exp5_subband_mimo_diff.py --consistent
"$PY" -u experiments/wave2_contrasts.py
"$PY" -u experiments/verify_wave2.py
"$PY" -u experiments/plot_all_figures.py
