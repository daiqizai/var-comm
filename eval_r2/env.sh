export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_PERTURB_=255
export E="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$E/../scripts/common_env.sh"
export BASE="$BASE_PARENT"
export RT="$E/runtime" CONV="$E/runtime" W="$E/runtime" R="$E/runtime"
export HOME="$RT" TMPDIR="$RT/tmp" TEMP="$RT/tmp" TMP="$RT/tmp" TORCH_HOME="$RT/torch" XDG_CACHE_HOME="$RT/cache" NUMBA_CACHE_DIR="$RT/numba" MPLCONFIGDIR="$RT/mpl"
mkdir -p "$RT"/{tmp,ppv,cache,jobs,rd}
s2_link_alexnet "$TORCH_HOME"
ulimit -c 0
