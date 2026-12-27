R=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$R/src:$R/papers/codec_phase_reference TMPDIR=$R/runtime/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$PWD/cache CUDA_CACHE_PATH=$PWD/cache/cuda TRITON_CACHE_DIR=$PWD/cache/triton TORCH_HOME=$PWD/cache/torch MPLCONFIGDIR=$PWD/cache/mpl HF_HOME=$PWD/cache/hf OMP_NUM_THREADS=6
PY=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
