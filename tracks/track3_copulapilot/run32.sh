#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab/src TMPDIR=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab/runtime/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -u "$@"
