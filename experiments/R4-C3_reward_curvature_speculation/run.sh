#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p .cache/{hf,cuda,inductor}
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME=$PWD/.cache HF_HOME=$PWD/.cache/hf TMPDIR=$PWD/.cache CUDA_CACHE_PATH=$PWD/.cache/cuda TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/inductor PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B guard.py "$@"
