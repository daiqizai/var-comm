export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${S2_GPU:-3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../scripts/common_env.sh"
export R="$HERE/runtime" W="$HERE/runtime"
export HOME="$R" XDG_CACHE_HOME="$R/cache" TMPDIR="$R/tmp" TEMP="$R/tmp" TMP="$R/tmp" CUDA_CACHE_PATH="$R/cuda" TORCH_HOME="$R/torch" TRITON_CACHE_DIR="$R/triton" NUMBA_CACHE_DIR="$R/numba"
mkdir -p "$R"/{tmp,cache,cuda,ppv}
ulimit -c 0
