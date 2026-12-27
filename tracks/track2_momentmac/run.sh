#!/bin/bash
set -eu
cd "$(dirname "$0")"
root=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/.inductor" TRITON_CACHE_DIR="$PWD/.triton" CUDA_CACHE_PATH="$PWD/.cuda" MPLCONFIGDIR="$PWD/.mpl"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 PYTHONPATH="$root/src" TMPDIR="$root/runtime/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -u "$@"
