export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
L=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu
R=$L/s2_plh_r1_flagship_20261216
W=$R/runtime_r1/neural
O=$L/s2_wnvc_twc_flagship_20261216
D=$L/semvideo_dual_pilot_20261216
P=$L/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export PYTHONPATH=$R:$L/h264_mimo_eass_v2_20261215/runtime/extra:$L/analysis/dir2_causal_video_binning_20261207/runtime/extra:$L/analysis/dir2_delivery_beyond_prefix_20261207/runtime/extra
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W HOME=$W XDG_CACHE_HOME=$W/cache CUDA_CACHE_PATH=$W/cuda

export PILOT=$D REF=$L/analysis/dir2_causal_video_binning_20261207
export O W P
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMP=$W TEMP=$W
mkdir -p "$W"
ulimit -c 0
