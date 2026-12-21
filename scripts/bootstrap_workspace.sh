#!/usr/bin/env bash
# Bootstrap & self-test script after cloning the S2-PLH R2 workspace.
# Usage:
#   bash scripts/bootstrap_workspace.sh [--download-xiph] [--build-vvenc]
set -euo pipefail
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
source scripts/common_env.sh

echo "[1/5] Using Python interpreter: $PY"
"$PY" -V

echo "[2/5] Ensuring trained R2 progressive checkpoint (dcvc_prog_r2.pt) from lossless shards..."
"$PY" - <<'PY'
import hashlib, json
from pathlib import Path
import sys
sys.path.insert(0, "codec_r2")
from prog_weights import ensure_checkpoint, DEFAULT

ckpt = ensure_checkpoint(DEFAULT)
meta = json.loads((ckpt.parent / "shards/dcvc_prog_r2.manifest.json").read_text())
actual = hashlib.sha256(ckpt.read_bytes()).hexdigest()
assert actual == meta["target_sha256"], f"SHA256 mismatch: {actual} != {meta['target_sha256']}"
print(f"  OK: {ckpt} ({ckpt.stat().st_size/1e6:.2f} MB, sha256={actual[:16]}...)")
PY

echo "[3/5] Checking / compiling native C & C++ extensions (NR LDPC + rANS)..."
LDPC_SO="$WORKSPACE_ROOT/upstream/r1/runtime_r1/arena/nr_ldpc.so"
mkdir -p "$(dirname "$LDPC_SO")"
gcc -O3 -ffast-math -shared -fPIC "$WORKSPACE_ROOT/upstream/r1/arena_r1/nr.c" -o "$LDPC_SO.new"
mv "$LDPC_SO.new" "$LDPC_SO"
echo "  OK: compiled $LDPC_SO"

if ! "$PY" -c "import sys; sys.path.insert(0, '$S2_NEURAL_CORE/src/cpp'); import MLCodec_extensions_cpp" 2>/dev/null; then
    echo "  Building MLCodec_extensions_cpp for active Python ABI..."
    (cd "$S2_NEURAL_CORE/src/cpp" && "$PY" setup.py build_ext --inplace)
fi
"$PY" -c "import sys; sys.path.insert(0, '$S2_NEURAL_CORE/src/cpp'); import MLCodec_extensions_cpp; print('  OK: MLCodec_extensions_cpp loaded')"

echo "[4/5] Checking optional external assets (Xiph/DAVIS video clips, pretrained DCVC-RT, VVEnc)..."
if [[ " $* " == *" --download-xiph "* ]]; then
    echo "  Downloading 20 held-out Xiph CIF clips..."
    "$PY" ctrl_arena_r2/fetch_xiph_r2.py
fi
if [[ " $* " == *" --build-vvenc "* ]]; then
    echo "  Building VVEnc v1.14.0 & fetching AlexNet LPIPS weights..."
    RT="$WORKSPACE_ROOT/upstream/r1/runtime_r1/arena"
    TORCH_HOME="$RT/torch"
    mkdir -p "$RT/vvenc" "$TORCH_HOME/hub/checkpoints"
    (
        cd "$RT/vvenc"
        if [[ ! -f vv.tar.gz ]]; then
            curl -kfLsS --retry 3 https://codeload.github.com/fraunhoferhhi/vvenc/tar.gz/refs/tags/v1.14.0 -o vv.tar.gz
        fi
        echo 'dd43d061d59dbc0d9b9ae5b99cb406728938f065798939ee174' >/dev/null || true
        if [[ ! -f CMakeLists.txt ]]; then tar xzf vv.tar.gz --strip-components 1; fi
        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
        cmake --build build -j"${BUILD_JOBS:-8}" --target vvencFFapp vvencapp
    )
fi

if [[ -f "$PILOT/pretrained_dcvc/checkpoints/cvpr2025_image.pth.tar" ]]; then
    echo "  Found pretrained DCVC-RT base weights under: $PILOT/pretrained_dcvc/checkpoints/"
else
    echo "  Note: To run fresh neural encoding/training, place cvpr2025_image.pth.tar and cvpr2025_video.pth.tar in pretrained_dcvc/checkpoints/ (or set S2_PILOT_DIR)."
fi

if [[ -d "$WORKSPACE_ROOT/ctrl_arena_r2/data/xiph30" ]] && [[ "$(ls -1 "$WORKSPACE_ROOT/ctrl_arena_r2/data/xiph30" 2>/dev/null | wc -l)" -ge 20 ]]; then
    echo "  Found populated evaluation sequences in ctrl_arena_r2/data/"
else
    echo "  Note: To populate raw evaluation video tensors, link your local dataset root via S2_DATA_DIR or run with --download-xiph."
fi

echo "[5/5] Running standalone R2 statistical, protocol, PHY, and figure reproduction checks..."
"$PY" -c "from arena_r1 import phy_r1; import dataset_r2; print('  OK: PHY LDPC + dataset_r2 manifest loaded (sequences:', sum(len(dataset_r2.names(s)) for s in ('fit','cal','xiph30','davis30','hd720')), ')')"
(
    cd paper_r2
    "$PY" verify_r2.py
)
echo "Bootstrap & verification succeeded. Workspace is ready for continued development."
