"""Verified read-only local asset paths and offline environment setup."""
from __future__ import annotations

import os
import sys
from pathlib import Path

PFS_BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
LIULU_BASE = PFS_BASE / "code/liulu"

ASSETS_ROUTEB = PFS_BASE / "liberai-checkpoint/liulu/var_comm/routeB_swin_nq_uclr_20261221/assets"
COCO_ROOT = LIULU_BASE / "public_vision_datasets/coco2017"
EXT_VERIFY_ROOT = LIULU_BASE / "external_l1_l2_parallel_verify_20261226"
WEIGHTS_ROOT = EXT_VERIFY_ROOT / "checkpoints"
PYDEPS_DIR = EXT_VERIFY_ROOT / "runtime/pydeps"
HF_CACHE_DIR = EXT_VERIFY_ROOT / "runtime/hf_cache"

VAR_UPSTREAM_ROOT = LIULU_BASE / "var_comm_runtime_20261010/assets/var_upstream_candidate_v1"
CKPT_VQVAE = (
    PFS_BASE
    / "liberai-checkpoint/liulu/var_comm/code_assets_20261028/"
    "var_comm_runtime_20261010/assets/model_seed_v1/external/home/liulu/projects/VAR-MAP-GATE0/checkpoints/vae_ch160v4096z32.pth"
)
CKPT_VAR_D16 = (
    PFS_BASE
    / "liberai-checkpoint/liulu/var_comm/code_assets_20261028/"
    "var_comm_runtime_20261010/assets/model_seed_v1/external/home/liulu/projects/VAR-MAP-GATE0/checkpoints/var_d16.pth"
)
ROUTEB_SRC = LIULU_BASE / "code/VAR_COMM.routeB-swin-nq/experiments/routeB-swin-nq-uclr-20261221/src"
ROUTEB_CFG = LIULU_BASE / "code/VAR_COMM.routeB-swin-nq/experiments/routeB-swin-nq-uclr-20261221/configs"
SWIN_CKPT = ASSETS_ROUTEB / "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"


def setup_offline_env() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    for p in (str(PYDEPS_DIR), str(ROUTEB_SRC), str(VAR_UPSTREAM_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
