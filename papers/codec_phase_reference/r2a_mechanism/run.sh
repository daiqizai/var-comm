#!/bin/bash
set -eu
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab
D="$PWD/papers/codec_phase_reference/r2a_mechanism"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD/src:$PWD/papers/codec_phase_reference TMPDIR=$PWD/runtime/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH=$D/cache/cuda XDG_CACHE_HOME=$D/cache TORCH_HOME=$D/cache/torch TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor MPLCONFIGDIR=$D/cache/mpl OMP_NUM_THREADS=4
mkdir -p "$D/cache"
cd "$D"
exec /mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B -u "$@"
