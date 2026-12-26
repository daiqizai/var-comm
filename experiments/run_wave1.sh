#!/usr/bin/env bash
# Run from the repository with the verified offline environment. Existing JSON
# rows resume interrupted evaluation. Use a fresh results directory for a rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1
export PYTHONPATH="/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-l1l2-semcom-lab/src:/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/external_l1_l2_parallel_verify_20261226/runtime/pydeps"
PY=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export TMPDIR="${TMPDIR:-/tmp}"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor_liulu_wave1"
export TRITON_CACHE_DIR="$TMPDIR/triton_liulu_wave1" CUDA_CACHE_PATH="$TMPDIR/cuda_liulu_wave1"
"$PY" -u tests/test_core.py
"$PY" -u tests/test_mechanisms.py
if [[ ! -s results/checkpoints/global.pt || ! -s results/checkpoints/shell.pt ]]; then
    "$PY" -u experiments/run_exp1_shell_csi.py --stage train
fi
"$PY" -u experiments/run_exp1_shell_csi.py --stage eval
"$PY" -u experiments/verify_wave1.py --exp1-only
"$PY" -u experiments/run_exp2_common_fade.py
"$PY" -u experiments/verify_wave1.py --audit-cache
