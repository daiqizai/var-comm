export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${1:?specify GPU index (e.g. 0, 1, 3) or cpu}
case "$CUDA_VISIBLE_DEVICES" in
    [0-9]|[0-9][0-9]) ;;
    cpu) export CUDA_VISIBLE_DEVICES="" ;;
    *) echo "Invalid device '$CUDA_VISIBLE_DEVICES' (expected GPU index or 'cpu')" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
source "$PWD/../scripts/common_env.sh"
export R="$PWD/runtime" W="$PWD/runtime"
export RT="$R" CONV="$R" HOME="$R" XDG_CACHE_HOME="$R/cache" TMPDIR="$R/tmp" TEMP="$R/tmp" TMP="$R/tmp" CUDA_CACHE_PATH="$R/cuda" TORCH_HOME="$R/torch" TRITON_CACHE_DIR="$R/triton" NUMBA_CACHE_DIR="$R/numba" MPLCONFIGDIR="$R/mpl"
mkdir -p "$R"/{tmp,cache,cuda,torch/hub/checkpoints,rd,jobs,logs}
s2_link_alexnet "$TORCH_HOME"
ulimit -c 0
