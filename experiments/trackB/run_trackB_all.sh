#!/usr/bin/env bash
# Replay B1 and B2 in the frozen visual environment, then audit and typeset.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-3}"
if [[ "$CUDA_VISIBLE_DEVICES" != 3 ]]; then
    echo "Track B requires CUDA_VISIBLE_DEVICES=3. Aborting before CUDA initialization." >&2
    exit 2
fi
unset PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_ROOT/src:/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/external_l1_l2_parallel_verify_20261226/runtime/pydeps"
PY=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2
# Seed a private, writable cache from the installed offline assets.
source_cache="${XDG_CACHE_HOME:-$HOME/.cache}"
alex="${TORCH_HOME:-$source_cache/torch}/hub/checkpoints/alexnet-owt-7be5be79.pth"
[[ -s "$alex" && -d "$source_cache/tectonic" ]] || {
    echo "Missing offline AlexNet weights or Tectonic bundle under $source_cache" >&2
    exit 1
}
scratch="$(mktemp -d "${TMPDIR:?Set TMPDIR to a writable scratch directory}/trackB-all.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch/cache" HF_HOME="$scratch/hf"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$scratch/cuda"
export MPLCONFIGDIR="$scratch/mpl" TRITON_CACHE_DIR="$scratch/triton"
mkdir -p "$TORCH_HOME/hub/checkpoints" "$TORCH_HOME/kernels" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
ln -s "$alex" "$TORCH_HOME/hub/checkpoints/"
cp -a "$source_cache/tectonic" "$XDG_CACHE_HOME/"
"$PY" tests/test_trackB.py
"$PY" experiments/trackB/run_b1_kappa_matryoshka.py --resume
"$PY" experiments/trackB/run_b2_practical_stress.py --resume
"$PY" experiments/trackB/verify_trackB.py
"$PY" experiments/trackB/plot_trackB.py
(cd "$REPO_ROOT/papers/trackB_kappa_matryoshka_mimo" && /root/.liulu-isolated/home/.local/bin/tectonic main.tex)
