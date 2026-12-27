#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$PWD/cuda_cache" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p cache cuda_cache
function track1_python() {
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab/src TMPDIR=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab/runtime/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B -u "$@"
}
track1_python part1a_analytical.py | tee analytical.log
track1_python data_flow.py | tee encode.log
track1_python check_cache.py | tee cache/check.log
track1_python train.py | tee train.log
track1_python run_track1_vecflow.py | tee eval.log
track1_python diagnostic.py | tee cache/diagnostic.log
track1_python summarize.py
track1_python report.py
track1_python verify.py
