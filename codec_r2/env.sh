export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${S2_GPU:-1}"
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_HERE/../scripts/common_env.sh"
W="$_HERE/runtime"
R="$ROOT"
O="$WORKSPACE_ROOT/upstream"
D="$PILOT"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$W" HOME="$W" XDG_CACHE_HOME="$W/cache" CUDA_CACHE_PATH="$W/cuda"
export O W P R
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 TMP="$W" TEMP="$W" OPENBLAS_NUM_THREADS=1
mkdir -p "$W" "$W/cache" "$W/cuda" "$_HERE/checkpoints"
ulimit -c 0
