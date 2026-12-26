REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1
export PYTHONPATH="$REPO_ROOT/src:/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/external_l1_l2_parallel_verify_20261226/runtime/pydeps"
PY=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export TMPDIR="${TMPDIR:-/tmp}"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor_liulu_wave1"
export TRITON_CACHE_DIR="$TMPDIR/triton_liulu_wave1" CUDA_CACHE_PATH="$TMPDIR/cuda_liulu_wave1"
export MPLCONFIGDIR="$TMPDIR/mplwave2" OPENBLAS_NUM_THREADS=1
