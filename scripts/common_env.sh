#!/usr/bin/env bash
# Shared portable environment resolver for the S2-PLH R2 workspace.
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE_ROOT="$(cd "$_COMMON_DIR/.." && pwd)"
export BASE_PARENT="$(cd "$WORKSPACE_ROOT/.." && pwd)"
if [[ -n "${S2_PFS_ROOT:-}" && -d "${S2_PFS_ROOT}" ]]; then
    _PFS_CAND="$S2_PFS_ROOT"
elif [[ -d "$BASE_PARENT/var_comm_runtime_20261010" ]]; then
    _PFS_CAND="$BASE_PARENT"
elif [[ -d "/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010" ]]; then
    _PFS_CAND="/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu"
else
    _PFS_CAND="$BASE_PARENT"
fi

# 1. Resolve Python interpreter ($S2_PYTHON -> .venv -> shared PFS env -> system python3)
if [[ -n "${S2_PYTHON:-}" && -x "${S2_PYTHON}" ]]; then
    export PY="${S2_PYTHON}"
elif [[ -x "$WORKSPACE_ROOT/.venv/bin/python" ]]; then
    export PY="$WORKSPACE_ROOT/.venv/bin/python"
elif [[ -x "$_PFS_CAND/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python" ]]; then
    export PY="$_PFS_CAND/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
else
    export PY="$(command -v python3 || command -v python)"
fi
export P="$PY"

# 2. Resolve self-contained upstream modules inside this repository
export ROOT="$WORKSPACE_ROOT/upstream/r1"
export S2_NEURAL_CORE="${S2_NEURAL_CORE:-$WORKSPACE_ROOT/upstream/neural_core}"

# 3. Resolve dataset & pretrained DCVC-RT roots (env override -> workspace-local -> PFS sibling fallback)
if [[ -n "${S2_REF_DIR:-}" ]]; then
    export REF="$S2_REF_DIR"
elif [[ -d "$_PFS_CAND/analysis/dir2_causal_video_binning_20261207/data/davis" ]]; then
    export REF="$_PFS_CAND/analysis/dir2_causal_video_binning_20261207"
else
    export REF="$WORKSPACE_ROOT/upstream/ref"
fi

if [[ -z "${S2_DATA_DIR:-}" && -d "$REF/data" ]]; then
    export S2_DATA_DIR="$REF/data"
fi

if [[ -n "${S2_PILOT_DIR:-}" ]]; then
    export PILOT="$S2_PILOT_DIR"
elif [[ -f "$WORKSPACE_ROOT/pretrained_dcvc/checkpoints/cvpr2025_image.pth.tar" ]]; then
    export PILOT="$WORKSPACE_ROOT"
elif [[ -d "$_PFS_CAND/semvideo_dual_pilot_20261216/pretrained_dcvc" ]]; then
    export PILOT="$_PFS_CAND/semvideo_dual_pilot_20261216"
else
    export PILOT="$WORKSPACE_ROOT"
fi

# 4. Resolve VVEnc binary for conventional H.266/VVC baseline
if [[ -n "${S2_VVENC_BIN:-}" ]]; then
    export VV="$S2_VVENC_BIN"
elif [[ -x "$WORKSPACE_ROOT/upstream/r1/runtime_r1/arena/vvenc/build/bin/release-static/vvencFFapp" ]]; then
    export VV="$WORKSPACE_ROOT/upstream/r1/runtime_r1/arena/vvenc/build/bin/release-static/vvencFFapp"
elif [[ -x "$_PFS_CAND/s2_plh_r1_flagship_20261216/runtime_r1/arena/vvenc/bin/release-static/vvencFFapp" ]]; then
    export VV="$_PFS_CAND/s2_plh_r1_flagship_20261216/runtime_r1/arena/vvenc/bin/release-static/vvencFFapp"
else
    export VV="$(command -v vvencFFapp || true)"
fi

# 5. Build self-contained PYTHONPATH (appending optional PFS extra wheel directories only when present)
_PYPATH="$WORKSPACE_ROOT/codec_r2:$WORKSPACE_ROOT/ctrl_arena_r2:$WORKSPACE_ROOT/eval_r2:$WORKSPACE_ROOT/eval_neural_r2"
_PYPATH="$_PYPATH:$ROOT/eval_r1/neural_main:$ROOT/eval_r1/conv_baselines:$ROOT:$WORKSPACE_ROOT/upstream/pydeps"
for _extra in \
    "$_PFS_CAND/h264_mimo_eass_v2_20261215/runtime/extra" \
    "$_PFS_CAND/analysis/dir2_causal_video_binning_20261207/runtime/extra" \
    "$_PFS_CAND/analysis/dir2_delivery_beyond_prefix_20261207/runtime/extra" \
    "$_PFS_CAND/s2_plh_r1_flagship_20261216/runtime_r1/arena/pytools"; do
    if [[ -d "$_extra" ]]; then
        _PYPATH="$_PYPATH:$_extra"
    fi
done
export PYTHONPATH="${_PYPATH}${PYTHONPATH:+:$PYTHONPATH}"

# Helper to link or locate LPIPS AlexNet weights if cached locally
s2_link_alexnet() {
    local target_dir="$1/hub/checkpoints"
    local weights="alexnet-owt-7be5be79.pth"
    mkdir -p "$target_dir"
    if [[ -e "$target_dir/$weights" ]]; then
        return 0
    fi
    for cand in \
        "$WORKSPACE_ROOT/pretrained_dcvc/$weights" \
        "$_PFS_CAND/s2_plh_r1_flagship_20261216/runtime_r1/arena/torch/hub/checkpoints/$weights"; do
        if [[ -f "$cand" ]]; then
            ln -sf "$cand" "$target_dir/$weights"
            return 0
        fi
    done
}
