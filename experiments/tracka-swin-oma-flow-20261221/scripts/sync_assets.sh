#!/usr/bin/env bash
# Syncs gitignored Track-A trained checkpoints, SwinJSCC backbone, and evaluation caches
# between a fresh `git clone` and the persistent PFS archive (or checks external-machine setup).
set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PFS_ARCHIVE="${TRACKA_PFS_ARCHIVE:-/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/liulu/var_comm/tracka_swin_oma_flow_20261221}"
MODE="${1:---pull}"
FORCE="${2:-}"

mkdir -p "$EXP_DIR/checkpoints" "$EXP_DIR/weights" "$EXP_DIR/cache" "$EXP_DIR/data"

if [[ "$MODE" == "--status" ]]; then
  echo "[TrackA] Local experiment root : $EXP_DIR"
  echo "[TrackA] PFS archive root      : $PFS_ARCHIVE (exists=$([[ -d "$PFS_ARCHIVE" ]] && echo yes || echo no))"
  echo "[TrackA] Local checkpoints     : $(find "$EXP_DIR/checkpoints" -maxdepth 1 -name '*.pt' | wc -l) .pt files (incl. 27 v31_* + 36 v32_* multi-seed ckpts)"
  echo "[TrackA] Local Swin backbone   : $([[ -f "$EXP_DIR/weights/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model" ]] && echo present || echo fallback/missing)"
  echo "[TrackA] Local cache items     : $(find "$EXP_DIR/cache" -maxdepth 1 -type f -o -type l | wc -l) files"
  exit 0
fi

if [[ ! -d "$PFS_ARCHIVE" ]]; then
  cat <<EOF
[TrackA] Cluster PFS archive not mounted at: $PFS_ARCHIVE
For an external GPU machine, place assets under:
  1. Official SwinJSCC pretrained backbone (optional if training from scratch with pretrained=False):
     $EXP_DIR/weights/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model
  2. Trained Track-A checkpoints (for evaluation / Fig. A4 reproduction):
     $EXP_DIR/checkpoints/{meta_lmmse_mcbr,hua_icl_gauss_mcbr,hua_icl_zc_mcbr,hua_icl_4ring_mcbr,ours_a1_zc_det_mcbr,ours_2ring_conjorth_det_mcbr,ours_frozen4ring_det_mcbr,ours_a2_4ring_det_mcbr,ours_a3_direct_refiner_head,ours_full_oma_flow_head,hua_icl_gauss_flow_head}.pt
  3. Datasets (for full training / evaluation):
     - $EXP_DIR/data/train_15k.npy & val_500.npy       (uint8 [N, 3, 256, 256])
     - $EXP_DIR/data/kodak24/kodim01.png..kodim24.png  (or cache/kodak24_fullres.pt)
     - $EXP_DIR/data/imagenet_ext200_clean.pt          (or cache/imagenet_ext200_clean.pt)
     - $EXP_DIR/data/coco2017/{val2017,annotations/captions_val2017.json} (or cache/coco256_val200.pt)
Note: Pure architecture smoke tests, unit tests, C++ 5G NR LDPC auto-compilation, JSON table verification,
      Fig. A1/A2/A3/A5/A6 generation, and LaTeX PDF compilation work immediately WITHOUT any external files:
      bash scripts/run_tracka_pipeline.sh
EOF
  exit 0
fi

if [[ "$MODE" == "--link" ]]; then
  echo "[TrackA] Linking gitignored checkpoints, backbone, and caches from $PFS_ARCHIVE ..."
  for f in "$PFS_ARCHIVE/checkpoints/"*.pt; do
    dst="$EXP_DIR/checkpoints/$(basename "$f")"
    if [[ -f "$dst" && ! -L "$dst" && "$FORCE" != "--force" ]]; then
      echo "[TrackA] ERROR: Refusing to replace regular local checkpoint $dst with symlink (pass '--link --force' to override)." >&2
      exit 1
    fi
    ln -sfn "$f" "$dst"
  done
  ln -sfn "$PFS_ARCHIVE/backbone/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model" \
    "$EXP_DIR/weights/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"
  for f in "$PFS_ARCHIVE/cache/"*; do
    dst="$EXP_DIR/cache/$(basename "$f")"
    if [[ -f "$dst" && ! -L "$dst" && "$FORCE" != "--force" ]]; then
      continue
    fi
    ln -sfn "$f" "$dst"
  done
  echo "[TrackA] Linked all assets into $EXP_DIR!"
elif [[ "$MODE" == "--pull" ]]; then
  echo "[TrackA] Copying gitignored checkpoints, backbone, and caches from $PFS_ARCHIVE ..."
  cp -af "$PFS_ARCHIVE/checkpoints/"*.pt "$EXP_DIR/checkpoints/"
  cp -af "$PFS_ARCHIVE/backbone/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model" "$EXP_DIR/weights/"
  cp -af "$PFS_ARCHIVE/cache/"* "$EXP_DIR/cache/"
  echo "[TrackA] Copied all assets into $EXP_DIR!"
elif [[ "$MODE" == "--push-to-pfs" ]]; then
  echo "[TrackA] Archiving local checkpoints/*.pt and cache/* back to $PFS_ARCHIVE ..."
  mkdir -p "$PFS_ARCHIVE/checkpoints" "$PFS_ARCHIVE/cache"
  cp -af "$EXP_DIR/checkpoints/"*.pt "$PFS_ARCHIVE/checkpoints/"
  shopt -s nullglob
  cache_files=("$EXP_DIR/cache/"*)
  if (( ${#cache_files[@]} > 0 )); then
    cp -af "${cache_files[@]}" "$PFS_ARCHIVE/cache/"
  fi
  shopt -u nullglob
  echo "[TrackA] Updated persistent PFS archive at $PFS_ARCHIVE!"
else
  echo "Usage: bash scripts/sync_assets.sh [--pull | --link [--force] | --status | --push-to-pfs]"
  exit 1
fi
