export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
unset SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE REQUESTS_CA_BUNDLE
export ARENA=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT=$(dirname "$ARENA") BASE=$(dirname "$(dirname "$ARENA")")
export RT=$ROOT/runtime_r1/arena OLD=$BASE/s2_wnvc_twc_flagship_20261216/arena_v2 DCVC=$BASE/semvideo_dual_pilot_20261216/pretrained_dcvc
export PY=$BASE/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export PYTHONPATH=$ROOT:$BASE/h264_mimo_eass_v2_20261215/runtime/extra:$BASE/analysis/dir2_causal_video_binning_20261207/runtime/extra:$BASE/analysis/dir2_delivery_beyond_prefix_20261207/runtime/extra:$RT/pytools
export PATH=$(dirname "$PY"):$RT/pytools/bin:$PATH
export http_proxy=http://127.0.0.1:21946 https_proxy=http://127.0.0.1:21946
export HOME=$RT TMPDIR=$RT/tmp TORCH_HOME=$RT/torch XDG_CACHE_HOME=$RT/cache PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export REF=$BASE/analysis/dir2_causal_video_binning_20261207 PYTHONNOUSERSITE=1
export CUDA_CACHE_PATH=$RT/cuda NUMBA_CACHE_DIR=$RT/numba TRITON_CACHE_DIR=$RT/triton TORCHINDUCTOR_CACHE_DIR=$RT/inductor
ulimit -c 0
export VV=$RT/vvenc/bin/release-static/vvencFFapp
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CONFIG_HOME=$RT/conf XDG_DATA_HOME=$RT/share MPLCONFIGDIR=$RT/mpl HF_HOME=$RT/hf
export RUFF_CACHE_DIR=$RT/ruff PIP_CACHE_DIR=$RT/pip
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy
mkdir -p "$TMPDIR" "$ARENA/data/hd720_extra" "$RT/pytools" "$RT/vvenc"
