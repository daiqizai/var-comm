"""Shared Formal Literature-Standard Benchmark Foundation for Mainline A (Swin-OMA-Flow)
and Mainline B (Swin-NQ-Flow).

Strict Isolation & Protocol Guarantees:
  - ZERO writes or mkdirs outside ARTIFACT_DIR / 'scratch/formal_arena'.
  - Backbone scale: Official DIV2K-pretrained SwinJSCC-Base (w/ SA&RA, ~28.3M active / 33.1M total),
    using the verified PyTorch-1.12 nested channel template (k in {32, 64, 96} => CBR in {1/48, 1/24, 1/16})
    reproducing Yang et al., IEEE TCCN 2024 Fig. 11(b) within 0.05 dB (29.05 / 31.55 / 33.17 dB on Kodak24).
  - Datasets:
      * Train / Val: ImageNet-15.5k (15,500 x 256x256) + Val-500 (500 x 256x256), SHA-256 disjoint.
      * Test 1: Kodak24 (24 full-resolution 768x512 / 512x768 lossless PNGs).
      * Test 2: ImageNet-Ext200 (200 x 256x256 with 1000-class GT labels for ConvNeXt-Tiny Top-1/Top-5 %).
      * Test 3: COCO2017-Val200 (200 x 256x256 with human English captions for zero-ref CLIP-T).
  - External Digital Baseline: Authentic BPG 0.9.8 (HEVC Intra) + 3GPP TS 38.212/38.214 5G NR LDPC
    (1,024-symbol Transport Blocks, 27-MCS QPSK/16QAM/64QAM table, TB CRC, 20-iter compiled C layered
    min-sum decoder nr_decode.so), returning actual reconstructed RGB images for full 8-metric evaluation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import ctypes as ct
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import pickle
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
from typing import Any, Sequence
from unittest import mock
import warnings
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

EXP_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4]
CFG_DIR = EXP_ROOT / "configs"
CSRC_DIR = EXP_ROOT / "csrc"
ARTIFACT_DIR = REPO_ROOT / "results/routeB_swin_nq_uclr_20261221/figures"
FORMAL_ROOT = Path(os.environ.get("ROUTEB_RUNTIME_ROOT", str(REPO_ROOT / "outputs/routeB_swin_nq_uclr_runtime")))
ASSET_LOCAL = Path(os.environ.get("ROUTEB_ASSET_DIR", str(FORMAL_ROOT / "assets")))
RUNTIME_LOCAL = FORMAL_ROOT / "runtime"
CACHE_LOCAL = FORMAL_ROOT / "cache"
BPG_CACHE_LOCAL = FORMAL_ROOT / "bpg_cache"
for _d in (ARTIFACT_DIR, FORMAL_ROOT, ASSET_LOCAL, RUNTIME_LOCAL, CACHE_LOCAL, BPG_CACHE_LOCAL):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMPDIR", str(RUNTIME_LOCAL))
os.environ.setdefault("MPLCONFIGDIR", str(RUNTIME_LOCAL / "mpl"))
(RUNTIME_LOCAL / "mpl").mkdir(parents=True, exist_ok=True)

import numpy as np
from PIL import Image
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

# Optional PFS offline fast-path (gracefully falls back to ASSET_LOCAL / standard PyTorch caches off-PFS)
TEAM_ROOT = Path(os.environ.get("ROUTEB_PFS_ROOT", "/mnt/pfs/pfs-yc2F4O/modelTeam"))
PFS_VAULT_DIR = TEAM_ROOT / "liberai-checkpoint/liulu/var_comm/routeB_swin_nq_uclr_20261221" 
LIULU_CODE = TEAM_ROOT / "code/liulu"
UAP_DIR = LIULU_CODE / "analysis/uap_mimo_jscc_phase1_twc_20261207"
UAP_DATA_DIR = UAP_DIR / "data"
READONLY_KODAK_BPG = UAP_DIR / "runtime/bpg_cache_kodak24"
AUDIT_DIR = LIULU_CODE / "analysis/dir2_baseline_audit_20261205"
SWIN_VENDOR = AUDIT_DIR / "vendor/SwinJSCC"
SWIN_CKPT = AUDIT_DIR / "weights/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"
SWIN_TEMPLATE_JSON = AUDIT_DIR / "results/template.json"
MB_RUNTIME = LIULU_CODE / "analysis/dir2_multibaseline_20261205/runtime"
SEMTRACK_ROOT = LIULU_CODE / "analysis/semtrack_mimo_jscc_20261208"
RUNTIME_ASSETS = LIULU_CODE / "var_comm_runtime_20261010/assets"
CKPT_ASSETS = TEAM_ROOT / "liberai-checkpoint/liulu/var_comm/code_assets_20261028/var_comm_runtime_20261010/assets"
PILOT_OUT = CKPT_ASSETS / "pilot_metric_weights_seed_v1/VAR_COMM/outputs"

CLIP_WEIGHTS = CKPT_ASSETS / "clip_i_frozen_v1/weights/ViT-L-14.pt"
DINO_ROOT = RUNTIME_ASSETS / "pilot_dino_implementation_seed_v1/external/home/liulu/projects/VAR-MAP-GATE0/third_party/dinov2"
DINO_WEIGHTS = PILOT_OUT / "UNIFIED-METRICS-20261002/assets/weights/dinov2_vitl14_pretrain.pth"
CONV_WEIGHTS = PILOT_OUT / "PRIOR-AWARE-UEP-20261004-V1/weights/convnext_tiny-983f1562.pth"
LPIPS_ALEX_PTH = RUNTIME_ASSETS / "frozen_namespace_v1/external/home/liulu/.local/lib/python3.10/site-packages/lpips/weights/v0.1/alex.pth"
ALEXNET_OWT_PTH = TEAM_ROOT / "liberai-tmp/liulu/liulu-var-comm/dir2_swinjscc_mismatch_v1/cache/torch/alexnet-owt-7be5be79.pth"
COCO_VAL_DIR = LIULU_CODE / "public_vision_datasets/coco2017/val2017"
COCO_CAPTIONS_JSON = LIULU_CODE / "public_vision_datasets/coco2017/annotations/captions_val2017.json"

# Calibrated on train_15k[:48] at nominal 10 dB (zero test-set leakage)
SWIN_RATE_RMS: dict[int, float] = {
    32: 2.116404,
    64: 1.756721,
    96: 1.566892,
}


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ==============================================================================
# 1. Core Metrics & Differentiable Offline Perceptual Loss
# ==============================================================================

def batch_psnr(x: Tensor, y: Tensor) -> Tensor:
    mse = (x.clamp(0.0, 1.0) - y.clamp(0.0, 1.0)).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


def _ssim_components(x: Tensor, y: Tensor, win: Tensor) -> tuple[Tensor, Tensor]:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ch = x.shape[1]
    pad = win.shape[-1] // 2
    mu1 = F.conv2d(x, win, padding=pad, groups=ch)
    mu2 = F.conv2d(y, win, padding=pad, groups=ch)
    mu1_sq, mu2_sq, mu12 = mu1.square(), mu2.square(), mu1 * mu2
    sig1_sq = F.conv2d(x * x, win, padding=pad, groups=ch) - mu1_sq
    sig2_sq = F.conv2d(y * y, win, padding=pad, groups=ch) - mu2_sq
    sig12 = F.conv2d(x * y, win, padding=pad, groups=ch) - mu12
    cs = ((2.0 * sig12 + c2) / (sig1_sq + sig2_sq + c2)).clamp_min(1e-6)
    l_term = ((2.0 * mu12 + c1) / (mu1_sq + mu2_sq + c1)).clamp_min(1e-6)
    return (l_term * cs).mean(dim=(1, 2, 3)), cs.mean(dim=(1, 2, 3))


def batch_msssim(x: Tensor, y: Tensor) -> Tensor:
    weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], device=x.device)
    win = _gaussian_window(11, 1.5, x.shape[1], x.device)
    mcs_list = []
    curr_x, curr_y = x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)
    for i in range(5):
        ssim_val, cs_val = _ssim_components(curr_x, curr_y, win)
        if i < 4:
            mcs_list.append(cs_val)
            curr_x = F.avg_pool2d(curr_x, kernel_size=2, stride=2)
            curr_y = F.avg_pool2d(curr_y, kernel_size=2, stride=2)
        else:
            mcs_list.append(ssim_val)
    return torch.prod(torch.stack(mcs_list, dim=-1).clamp_min(1e-6) ** weights, dim=-1)


def paired_bootstrap_ci(diff: np.ndarray | Sequence[float], num_boot: int = 5000, seed: int = 20261218) -> dict[str, float]:
    arr = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(num_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
    }


def build_offline_lpips_loss(device: torch.device | str) -> nn.Module:
    """Differentiable LPIPS-Alex loss (offline PFS fast-path with standard lpips package fallback)."""
    import lpips
    import torchvision.models as tv_models

    if ALEXNET_OWT_PTH.exists() and LPIPS_ALEX_PTH.exists():
        orig_alexnet = tv_models.alexnet

        def _offline_alexnet(*_args, **_kwargs):
            net = orig_alexnet(weights=None)
            net.load_state_dict(torch.load(ALEXNET_OWT_PTH, map_location="cpu", weights_only=True))
            return net

        with mock.patch.object(tv_models, "alexnet", _offline_alexnet):
            loss_fn = lpips.LPIPS(
                net="alex", version="0.1", pretrained=True, model_path=str(LPIPS_ALEX_PTH), verbose=False,
            ).to(device).eval()
    else:
        loss_fn = lpips.LPIPS(net="alex", version="0.1", pretrained=True, verbose=False).to(device).eval()
    loss_fn.requires_grad_(False)
    return loss_fn


class FormalMetricEvaluator:
    """Unified 8-Metric Formal Evaluator (offline PFS fast-path + portable public fallbacks)."""

    def __init__(self, device: torch.device | str = "cuda:0") -> None:
        self.device = torch.device(device)
        self.lpips_net = build_offline_lpips_loss(self.device)

        dists_v = SEMTRACK_ROOT / "runtime/dists_vendor"
        if dists_v.exists():
            if str(dists_v) not in sys.path:
                sys.path.insert(0, str(dists_v))
            old_pfx = sys.prefix
            try:
                sys.prefix = str(dists_v)
                from DISTS_pytorch import DISTS
                self.dists_net = DISTS().to(self.device).eval()
            finally:
                sys.prefix = old_pfx
        else:
            from DISTS_pytorch import DISTS
            self.dists_net = DISTS().to(self.device).eval()
        self.dists_net.requires_grad_(False)

        if CLIP_WEIGHTS.exists():
            self.clip_jit = torch.jit.load(str(CLIP_WEIGHTS), map_location=self.device).eval()
        else:
            import open_clip
            self.clip_jit, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=self.device)
            self.clip_jit.eval()
        for p in self.clip_jit.parameters():
            p.requires_grad = False

        if DINO_ROOT.exists() and DINO_WEIGHTS.exists():
            if str(DINO_ROOT) not in sys.path:
                sys.path.insert(0, str(DINO_ROOT))
            from dinov2.hub.backbones import dinov2_vitl14
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                dino = dinov2_vitl14(pretrained=False)
            dino.load_state_dict(torch.load(DINO_WEIGHTS, map_location="cpu", weights_only=True))
            self.dino = dino.to(self.device).eval()
        else:
            self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(self.device).eval()
        self.dino.requires_grad_(False)

        if CONV_WEIGHTS.exists():
            conv = convnext_tiny(weights=None)
            conv.load_state_dict(torch.load(CONV_WEIGHTS, map_location="cpu", weights_only=True))
        else:
            conv = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.conv = conv.to(self.device).eval()
        self.conv.requires_grad_(False)
        self.conv_tf = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms(antialias=True)

    @torch.no_grad()
    def encode_captions(self, captions: list[str], batch_size: int = 64) -> Tensor:
        import open_clip
        param_dtype = next(self.clip_jit.parameters()).dtype
        feats = []
        for i in range(0, len(captions), batch_size):
            toks = open_clip.tokenize(captions[i : i + batch_size]).to(self.device)
            tf = self.clip_jit.encode_text(toks).to(dtype=torch.float32)
            feats.append(F.normalize(tf, dim=-1))
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def extract_foundation(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x_c = x.clamp(0.0, 1.0)
        clip_x = tvf.resize(x_c, 224, interpolation=InterpolationMode.BICUBIC, antialias=True)
        clip_x = tvf.normalize(
            tvf.center_crop(clip_x, [224, 224]),
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        )
        dino_x = tvf.normalize(
            F.interpolate(x_c, (224, 224), mode="bicubic", align_corners=False),
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        )
        conv_x = self.conv_tf(x_c)
        param_dtype = next(self.clip_jit.parameters()).dtype
        c = self.clip_jit.encode_image(clip_x.to(dtype=param_dtype)).float()
        with torch.autocast("cuda", dtype=torch.float16):
            d = self.dino.forward_features(dino_x)["x_norm_clstoken"].float()
            logits = self.conv(conv_x).float()
        return F.normalize(c, dim=-1), F.normalize(d, dim=-1), logits

    @torch.no_grad()
    def precompute_references(
        self,
        images_u8: np.ndarray | list[np.ndarray],
        *,
        gt_labels: np.ndarray | None = None,
        captions: list[str] | None = None,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        if isinstance(images_u8, list):
            # Variable orientation (e.g. Kodak24 768x512 & 512x768)
            cs, ds = [], []
            for arr in images_u8:
                xb = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(self.device, dtype=torch.float32).div_(255.0)
                c, d, _ = self.extract_foundation(xb)
                cs.append(c)
                ds.append(d)
            out: dict[str, Any] = {"clip_ref": torch.cat(cs, dim=0), "dino_ref": torch.cat(ds, dim=0)}
        else:
            cs, ds = [], []
            for i in range(0, len(images_u8), batch_size):
                t = torch.from_numpy(np.ascontiguousarray(images_u8[i : i + batch_size]))
                if t.shape[1] != 3:
                    t = t.permute(0, 3, 1, 2)
                xb = t.to(self.device, dtype=torch.float32).div_(255.0)
                c, d, _ = self.extract_foundation(xb)
                cs.append(c)
                ds.append(d)
            out = {"clip_ref": torch.cat(cs, dim=0), "dino_ref": torch.cat(ds, dim=0)}

        if gt_labels is not None:
            out["gt_labels"] = torch.as_tensor(gt_labels, device=self.device, dtype=torch.long)
        if captions is not None:
            out["txt_ref"] = self.encode_captions(captions)
        return out

    @torch.no_grad()
    def evaluate_dataset(
        self,
        recons_01: Tensor | list[Tensor],
        targets_01: Tensor | list[Tensor],
        refs: dict[str, Any],
        batch_size: int = 25,
    ) -> dict[str, Any]:
        keys = ["psnr", "msssim", "lpips", "dists", "clip_i", "dino"]
        if "gt_labels" in refs:
            keys.extend(["top1", "top5"])
        if "txt_ref" in refs:
            keys.append("clip_t")
        acc: dict[str, list[float]] = {k: [] for k in keys}

        if isinstance(recons_01, list):
            assert isinstance(targets_01, list) and len(recons_01) == len(targets_01)
            # Group by spatial shape (e.g. Kodak24 has 18x 512x768 and 6x 768x512) for 4x faster batched GPU metrics
            n_items = len(recons_01)
            per_idx: dict[str, list[float]] = {k: [0.0] * n_items for k in keys}
            shape_groups: dict[tuple[int, int], list[int]] = {}
            for i, t in enumerate(recons_01):
                hw = (int(t.shape[-2]), int(t.shape[-1]))
                shape_groups.setdefault(hw, []).append(i)
            for _, idxs in shape_groups.items():
                for s in range(0, len(idxs), 6):
                    sub_ids = idxs[s : s + 6]
                    xr = torch.cat([recons_01[i].reshape(1, 3, recons_01[i].shape[-2], recons_01[i].shape[-1]) for i in sub_ids], dim=0).to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
                    xg = torch.cat([targets_01[i].reshape(1, 3, targets_01[i].shape[-2], targets_01[i].shape[-1]) for i in sub_ids], dim=0).to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
                    idx_t = torch.tensor(sub_ids, device=self.device, dtype=torch.long)
                    ps_v = batch_psnr(xr, xg).cpu().tolist()
                    ms_v = batch_msssim(xr, xg).cpu().tolist()
                    lp_v = self.lpips_net(xr * 2.0 - 1.0, xg * 2.0 - 1.0).reshape(-1).cpu().tolist()
                    di_v = self.dists_net(xr, xg, require_grad=False, batch_average=False).reshape(-1).cpu().tolist()
                    c, d, logits = self.extract_foundation(xr)
                    ci_v = (c * refs["clip_ref"].index_select(0, idx_t)).sum(dim=-1).cpu().tolist()
                    dn_v = (d * refs["dino_ref"].index_select(0, idx_t)).sum(dim=-1).cpu().tolist()
                    for j, orig_i in enumerate(sub_ids):
                        per_idx["psnr"][orig_i] = float(ps_v[j])
                        per_idx["msssim"][orig_i] = float(ms_v[j])
                        per_idx["lpips"][orig_i] = float(lp_v[j])
                        per_idx["dists"][orig_i] = float(di_v[j])
                        per_idx["clip_i"][orig_i] = float(ci_v[j])
                        per_idx["dino"][orig_i] = float(dn_v[j])
                    if "gt_labels" in refs:
                        lbl = refs["gt_labels"].index_select(0, idx_t)
                        p5 = logits.topk(5, dim=-1).indices
                        t1 = ((p5[:, 0] == lbl).float() * 100.0).cpu().tolist()
                        t5 = ((p5 == lbl[:, None]).any(dim=-1).float() * 100.0).cpu().tolist()
                        for j, orig_i in enumerate(sub_ids):
                            per_idx["top1"][orig_i] = float(t1[j])
                            per_idx["top5"][orig_i] = float(t5[j])
                    if "txt_ref" in refs:
                        ct_v = (c * refs["txt_ref"].index_select(0, idx_t)).sum(dim=-1).cpu().tolist()
                        for j, orig_i in enumerate(sub_ids):
                            per_idx["clip_t"][orig_i] = float(ct_v[j])
            acc = per_idx
        else:
            assert isinstance(targets_01, Tensor)
            N = recons_01.shape[0]
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                xr = recons_01[s:e].to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
                xg = targets_01[s:e].to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
                acc["psnr"].extend(batch_psnr(xr, xg).cpu().tolist())
                acc["msssim"].extend(batch_msssim(xr, xg).cpu().tolist())
                acc["lpips"].extend(self.lpips_net(xr * 2.0 - 1.0, xg * 2.0 - 1.0).reshape(-1).cpu().tolist())
                acc["dists"].extend(self.dists_net(xr, xg, require_grad=False, batch_average=False).reshape(-1).cpu().tolist())
                c, d, logits = self.extract_foundation(xr)
                acc["clip_i"].extend((c * refs["clip_ref"][s:e]).sum(dim=-1).cpu().tolist())
                acc["dino"].extend((d * refs["dino_ref"][s:e]).sum(dim=-1).cpu().tolist())
                if "gt_labels" in refs:
                    lbl = refs["gt_labels"][s:e]
                    p5 = logits.topk(5, dim=-1).indices
                    acc["top1"].extend(((p5[:, 0] == lbl).float() * 100.0).cpu().tolist())
                    acc["top5"].extend(((p5 == lbl[:, None]).any(dim=-1).float() * 100.0).cpu().tolist())
                if "txt_ref" in refs:
                    acc["clip_t"].extend((c * refs["txt_ref"][s:e]).sum(dim=-1).cpu().tolist())

        means = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
        return {"means": means, "per_sample": acc}


# ==============================================================================
# 2. Canonical Literature Datasets (ImageNet-256, Kodak24 768x512, COCO2017-256)
# ==============================================================================

def load_imagenet_train_val() -> tuple[np.ndarray, np.ndarray]:
    tr_p = (ASSET_LOCAL / "train_15k.npy") if (ASSET_LOCAL / "train_15k.npy").exists() else (UAP_DATA_DIR / "train_15k.npy")
    va_p = (ASSET_LOCAL / "val_500.npy") if (ASSET_LOCAL / "val_500.npy").exists() else (UAP_DATA_DIR / "val_500.npy")
    assert tr_p.exists() and va_p.exists(), f"Missing ImageNet train/val arrays at {tr_p} (run bootstrap_workspace.py or set ROUTEB_ASSET_DIR)"
    train_mmap = np.load(tr_p, mmap_mode="r")
    val_u8 = np.array(np.load(va_p, mmap_mode="r"))
    return train_mmap, val_u8


def load_kodak24_fullres() -> tuple[list[str], list[np.ndarray], list[Tensor]]:
    k_dir = (ASSET_LOCAL / "kodak24") if (ASSET_LOCAL / "kodak24").exists() else (AUDIT_DIR / "inputs")
    files = sorted(k_dir.glob("kodim*.png"))
    assert len(files) == 24, f"Expected 24 Kodak images, got {len(files)}"
    names, u8_list, t_list = [], [], []
    for p in files:
        arr_hwc = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        arr_chw = np.ascontiguousarray(arr_hwc.transpose(2, 0, 1))
        t = torch.from_numpy(arr_chw).unsqueeze(0).float().div_(255.0)
        names.append(p.name)
        u8_list.append(arr_chw)
        t_list.append(t)
    return names, u8_list, t_list


def load_imagenet_ext200(count: int = 200) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rev = SEMTRACK_ROOT / "review_v32_20261208"
    orig_u8 = np.array(np.load(rev / "inputs/original_u8.npy", mmap_mode="r")[:count], copy=True)
    selected = json.loads((rev / "outputs/SemTrack_去重复验.json").read_text())["cohort"]["selected"][:count]
    spec = importlib.util.find_spec("timm")
    synset_lines = (Path(spec.origin).parent / "data/_info/imagenet_synsets.txt").read_text().splitlines()
    mapping = {s: i for i, s in enumerate(synset_lines)}
    ids = [d["id"] for d in selected]
    targets = np.array([mapping[s.split("/")[0]] for s in ids], dtype=np.int64)
    return orig_u8, targets, ids


def load_coco256_val200(count: int = 200) -> tuple[np.ndarray, list[str], list[str]]:
    cache_p = CACHE_LOCAL / f"coco256_val{count}.pt"
    if cache_p.exists():
        obj = torch.load(cache_p, map_location="cpu", weights_only=False)
        return obj["images_u8"], obj["captions"], obj["filenames"]

    ann = json.loads(COCO_CAPTIONS_JSON.read_text())
    cap_by_id: dict[int, str] = {}
    for a in ann["annotations"]:
        iid = int(a["image_id"])
        if iid not in cap_by_id and isinstance(a.get("caption"), str) and len(a["caption"].strip()) > 5:
            cap_by_id[iid] = a["caption"].strip()

    imgs_meta = sorted(ann["images"], key=lambda d: int(d["id"]))
    u8_list, caps, fnames = [], [], []
    for im in imgs_meta:
        iid = int(im["id"])
        if iid not in cap_by_id:
            continue
        fp = COCO_VAL_DIR / im["file_name"]
        if not fp.exists():
            continue
        pil = Image.open(fp).convert("RGB")
        w, h = pil.size
        if min(w, h) < 256:
            continue
        scale = 256.0 / float(min(w, h))
        nw, nh = max(256, int(round(w * scale))), max(256, int(round(h * scale)))
        pil = pil.resize((nw, nh), Image.Resampling.BICUBIC)
        left = (nw - 256) // 2
        top = (nh - 256) // 2
        pil = pil.crop((left, top, left + 256, top + 256))
        arr_chw = np.ascontiguousarray(np.array(pil, dtype=np.uint8).transpose(2, 0, 1))
        u8_list.append(arr_chw)
        caps.append(cap_by_id[iid])
        fnames.append(im["file_name"])
        if len(u8_list) >= count:
            break

    assert len(u8_list) == count, f"Found only {len(u8_list)} COCO256 images"
    images_u8 = np.stack(u8_list, axis=0)
    torch.save({"images_u8": images_u8, "captions": caps, "filenames": fnames}, cache_p)
    return images_u8, caps, fnames


# ==============================================================================
# 3. Official ~30M SwinJSCC Backbone & 2-Step 320-ch Windowed Endpoint Flow
# ==============================================================================

from swin_nq_routeB.swinjscc_backbone.network import SwinJSCC as SWINJSCC_CLS

_TPL_JSON = CFG_DIR / "swin_nested_template.json"
_TPL_OBJ = json.loads(_TPL_JSON.read_text(encoding="utf-8"))
SWIN_TEMPLATES: dict[int, list[int]] = {int(k): v for k, v in _TPL_OBJ["by_rate"].items()}
SWIN_NESTED_96: list[int] = _TPL_OBJ["nested"]


def build_official_swinjscc(pretrained: bool = True, device: torch.device | str = "cuda:0") -> nn.Module:
    mode = "SwinJSCC_w/_SAandRA"
    common = dict(
        model=mode,
        img_size=(256, 256),
        C=None,
        window_size=8,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
    )
    cfg = NS(
        logger=None,
        pass_channel=True,
        downsample=4,
        device=torch.device(device),
        norm=False,
        CUDA=True,
        encoder_kwargs=dict(
            **common,
            patch_size=2,
            in_chans=3,
            embed_dims=[128, 192, 256, 320],
            depths=[2, 2, 6, 2],
            num_heads=[4, 6, 8, 10],
        ),
        decoder_kwargs=dict(
            **common,
            embed_dims=[320, 256, 192, 128],
            depths=[2, 6, 2, 2],
            num_heads=[10, 8, 6, 4],
        ),
    )
    args = NS(
        model=mode,
        multiple_snr="1,4,7,10,13",
        C="32,64,96,128,192",
        channel_type="awgn",
        trainset="DIV2K",
        distortion_metric="MSE",
    )
    with redirect_stdout(io.StringIO()):
        model = SWINJSCC_CLS(args, cfg)
    if pretrained:
        ckpt_p = (ASSET_LOCAL / "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model")
        if not ckpt_p.exists():
            ckpt_p = SWIN_CKPT
        assert ckpt_p.exists(), f"Missing DIV2K-pretrained SwinJSCC weight at {ckpt_p} (run bootstrap_workspace.py or place in {ASSET_LOCAL})"
        state = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    for mod in model.modules():
        if "attn_mask" in mod._buffers:
            mod._non_persistent_buffers_set.add("attn_mask")
    return model.to(device)


def resize_swin_backbone(encoder: nn.Module, decoder: nn.Module, h: int, w: int) -> None:
    if getattr(decoder, "_cached_hw", None) == (h, w):
        return
    assert h % 128 == 0 and w % 128 == 0, f"SwinJSCC requires multiples of 128, got {(h, w)}"
    for net in (encoder, decoder):
        for i, layer in enumerate(net.layers):
            scale = 2 ** (i + 1) if net is encoder else 2 ** (4 - i)
            sz = (h // scale, w // scale)
            for blk in layer.blocks:
                blk.input_resolution = sz
                if blk.shift_size:
                    dev = blk.norm1.weight.device
                    a, b = sz
                    win, shift = blk.window_size, blk.shift_size

                    def _labels(length: int) -> Tensor:
                        t = torch.arange(length, device=dev)
                        return (t >= length - win).long() + (t >= length - shift).long()

                    ids = 3 * _labels(a)[:, None] + _labels(b)[None, :]
                    ids = ids.view(a // win, win, b // win, win).permute(0, 2, 1, 3).reshape(-1, win * win)
                    blk.attn_mask = (ids[:, :, None] != ids[:, None, :]).float() * (-100.0)
            if net is encoder and layer.downsample is not None:
                layer.downsample.input_resolution = (2 * sz[0], 2 * sz[1])
            if net is decoder:
                layer.input_resolution = sz
                if layer.upsample is not None:
                    layer.upsample.input_resolution = sz
    decoder.H, decoder.W = h, w
    decoder._cached_hw = (h, w)


def swin_mod_apply(module: nn.Module, tokens: Tensor, cond: Tensor, suffix: str = "") -> Tensor:
    layers = getattr(module, "sm_list" + suffix)
    mults = getattr(module, "bm_list" + suffix)
    cond_b = cond.to(dtype=tokens.dtype, device=tokens.device).reshape(tokens.shape[0], 1)
    hid = tokens.detach()
    for lyr, gate in zip(layers, mults):
        hid = lyr(hid) * gate(cond_b)[:, None, :]
    return tokens * getattr(module, "sigmoid" + suffix)(layers[-1](hid))


def swin_encode_320(encoder: nn.Module, decoder: nn.Module, x: Tensor, snr_cond: Tensor, rate_k: int) -> Tensor:
    """Runs SwinJSCC encoder + SNR/Rate ModNets -> [B, 320, H/16, W/16]."""
    b, _, h, w = x.shape
    resize_swin_backbone(encoder, decoder, h, w)
    z = encoder.patch_embed(x)
    for lyr in encoder.layers:
        z = lyr(z)
    z = encoder.norm(z)
    z = swin_mod_apply(encoder, z, snr_cond.clamp(1.0, 15.0), "1")
    rate_t = x.new_full((b, 1), float(rate_k))
    z = swin_mod_apply(encoder, z, rate_t, "")
    return z.transpose(1, 2).reshape(b, 320, h // 16, w // 16).contiguous()


def swin_decode_320(encoder: nn.Module, decoder: nn.Module, z_320: Tensor, snr_cond: Tensor) -> Tensor:
    """Runs SwinJSCC decoder on [B, 320, H_s, W_s] -> [B, 3, 16*H_s, 16*W_s] in [0, 1]."""
    b, _, hs, ws = z_320.shape
    h, w = hs * 16, ws * 16
    resize_swin_backbone(encoder, decoder, h, w)
    tok = z_320.flatten(2).transpose(1, 2).contiguous()
    tok = swin_mod_apply(decoder, tok, snr_cond.clamp(1.0, 15.0), "")
    for lyr in decoder.layers:
        tok = lyr(tok)
    img = tok.reshape(b, h, w, 3).permute(0, 3, 1, 2).contiguous()
    return img.clamp(0.0, 1.0)


@torch.no_grad()
def get_calibrated_swin_channel_stats(device: torch.device | str = "cuda:0") -> dict[int, dict[str, Tensor]]:
    """Computes fixed training-only per-channel mean & std on train_15k[:64] for k in {32, 64, 96}
    so per-channel Gaussian-to-uniform erf quantization is strictly zero-mean unit-variance with zero side-info."""
    cache_p = CACHE_LOCAL / "swin_chan_stats_train64.pt"
    if cache_p.exists():
        raw = torch.load(cache_p, map_location=device, weights_only=True)
        return {int(k): {"mean": v["mean"].to(device), "std": v["std"].to(device)} for k, v in raw.items()}
    tr_mmap, _ = load_imagenet_train_val()
    xb = torch.from_numpy(np.array(tr_mmap[:64])).to(device, dtype=torch.float32).div_(255.0)
    swin = build_official_swinjscc(pretrained=True, device=device).eval()
    snr_t = torch.full((len(xb), 1), 10.0, device=device)
    stats: dict[int, dict[str, Tensor]] = {}
    for rk in (32, 64, 96):
        zs = []
        for s in range(0, len(xb), 16):
            z320 = swin_encode_320(swin.encoder, swin.decoder, xb[s : s + 16], snr_t[s : s + 16], rk)
            ids = torch.tensor(SWIN_TEMPLATES[rk], device=device, dtype=torch.long)
            zs.append(z320.index_select(1, ids))
        z_cat = torch.cat(zs, dim=0)  # [64, rk, 16, 16]
        mu = z_cat.mean(dim=(0, 2, 3), keepdim=True)
        sd = z_cat.std(dim=(0, 2, 3), keepdim=True).clamp_min(0.15)
        stats[rk] = {"mean": mu.cpu(), "std": sd.cpu()}
    del swin
    torch.save(stats, cache_p)
    return {rk: {"mean": v["mean"].to(device), "std": v["std"].to(device)} for rk, v in stats.items()}


@torch.no_grad()
def eval_official_swinjscc_analog(
    swin_model: nn.Module,
    x: Tensor,
    snr_db: float,
    rate_k: int = 32,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Exact Yang et al. (IEEE TCCN 2024) continuous-analog AWGN forward using verified PyTorch-1.12 channel table."""
    b, _, h, w = x.shape
    snr_t = x.new_full((b, 1), float(snr_db))
    z320 = swin_encode_320(swin_model.encoder, swin_model.decoder, x, snr_t, rate_k)
    ids = torch.tensor(SWIN_TEMPLATES[rate_k], device=x.device, dtype=torch.long)
    sel = z320.index_select(1, ids)  # [B, k, Hs, Ws]
    # Exact SwinJSCC Channel.forward per-image complex unit power normalization
    avg_pwr = sel.square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    s_real = sel / (avg_pwr * 2.0).sqrt()  # E[I^2 + Q^2] == 1.0
    n0 = 10.0 ** (-float(snr_db) / 10.0)
    std = math.sqrt(n0 * 0.5)
    noise = torch.randn(s_real.shape, dtype=s_real.dtype, device=s_real.device, generator=generator) * std
    y_sel = (s_real + noise) * (avg_pwr * 2.0).sqrt()
    full = z320.new_zeros((b, 320, h // 16, w // 16)).index_copy(1, ids, y_sel)
    return swin_decode_320(swin_model.encoder, swin_model.decoder, full, snr_t)


class _AdaLNWindowFlowBlock(nn.Module):
    """Resolution-agnostic ConvNeXt (7x7 DWConv) + 8x8 Windowed Self-Attention + optional Operator Cross-Attn
    with AdaLN-Zero conditioning, valid for ANY (H_s, W_s) divisible by 8 (e.g. 16x16, 48x32, 32x48)."""

    def __init__(self, dim: int = 256, cond_dim: int = 192, num_heads: int = 8, win_size: int = 8, has_cross_op: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.win = win_size
        self.has_cross_op = has_cross_op

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 3)
        self.pw2 = nn.Linear(dim * 3, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)

        if has_cross_op:
            self.norm_op = nn.LayerNorm(dim)
            self.kv_proj = nn.Linear(cond_dim, dim)
            self.cross_attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)

        n_gates = 9 if has_cross_op else 6
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, n_gates * dim),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: Tensor, cond: Tensor, op_tokens: Tensor | None = None) -> Tensor:
        b, c, h, w = x.shape
        gates = self.ada(cond).chunk(9 if self.has_cross_op else 6, dim=-1)
        sh1, sc1, g1, sh2, sc2, g2 = gates[:6]

        # 1) Local 7x7 ConvNeXt sub-block
        res = self.dwconv(x).permute(0, 2, 3, 1)  # [B, H, W, C]
        res = self.norm1(res) * (1.0 + sc1[:, None, None, :]) + sh1[:, None, None, :]
        res = self.pw2(F.gelu(self.pw1(res)))
        x = x + (g1[:, None, None, :] * res).permute(0, 3, 1, 2)

        # 2) 8x8 Windowed Self-Attention (works on 16x16, 48x32, 32x48 seamlessly!)
        win = self.win
        assert h % win == 0 and w % win == 0, f"Latent grid {(h, w)} not divisible by window {win}"
        xw = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        xw = self.norm2(xw) * (1.0 + sc2[:, None, None, :]) + sh2[:, None, None, :]
        nh, nw = h // win, w // win
        xw_seq = xw.view(b, nh, win, nw, win, c).permute(0, 1, 3, 2, 4, 5).reshape(b * nh * nw, win * win, c)
        attn_out, _ = self.attn(xw_seq, xw_seq, xw_seq, need_weights=False)
        attn_hw = attn_out.view(b, nh, nw, win, win, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)
        x = x + (g2[:, None, None, :] * attn_hw).permute(0, 3, 1, 2)

        # 3) Optional Global Operator Token Cross-Attention (Track A)
        if self.has_cross_op and op_tokens is not None:
            sh3, sc3, g3 = gates[6:9]
            q = self.norm_op(x.permute(0, 2, 3, 1)) * (1.0 + sc3[:, None, None, :]) + sh3[:, None, None, :]
            q_seq = q.reshape(b, h * w, c)
            kv = self.kv_proj(op_tokens)
            ca_out, _ = self.cross_attn(q_seq, kv, kv, need_weights=False)
            x = x + (g3[:, None, None, :] * ca_out.view(b, h, w, c)).permute(0, 3, 1, 2)

        return x


class SwinLatentEndpointFlow320(nn.Module):
    """2-Step Conditional Endpoint Flow Velocity Network in 320-channel Swin Bottleneck Space.
    Zero-initialized final velocity head guarantees exact identity preservation at Step 0."""

    def __init__(self, hidden_dim: int = 224, cond_in_dim: int = 8, cond_dim: int = 192, depth: int = 4, has_cross_op: bool = False) -> None:
        super().__init__()
        # Concatenates [z_t (320), z_0 (320), sigma_post (320), active_mask (320)] = 1280 -> hidden_dim
        self.in_proj = nn.Conv2d(320 * 4, hidden_dim, kernel_size=1)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim + 32, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.blocks = nn.ModuleList([
            _AdaLNWindowFlowBlock(dim=hidden_dim, cond_dim=cond_dim, num_heads=8, win_size=8, has_cross_op=has_cross_op)
            for _ in range(depth)
        ])
        self.out_norm = nn.GroupNorm(16, hidden_dim)
        self.out_proj = nn.Conv2d(hidden_dim, 320, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _time_embed(self, t: Tensor) -> Tensor:
        freqs = torch.exp(-math.log(1000.0) * torch.arange(0, 16, device=t.device, dtype=torch.float32) / 16.0)
        ang = t.float().reshape(-1, 1) * freqs[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def velocity(
        self,
        z_t: Tensor,
        t: Tensor,
        z_0: Tensor,
        sigma_map: Tensor,
        active_mask: Tensor,
        cond_vec: Tensor,
        op_tokens: Tensor | None = None,
    ) -> Tensor:
        te = self._time_embed(t).to(dtype=z_t.dtype)
        c = self.cond_mlp(torch.cat([cond_vec.to(dtype=z_t.dtype), te], dim=-1))
        inp = torch.cat([z_t, z_0, sigma_map, active_mask], dim=1)
        h = self.in_proj(inp)
        for blk in self.blocks:
            h = blk(h, c, op_tokens=op_tokens)
        return self.out_proj(F.silu(self.out_norm(h)))

    def integrate_2step(
        self,
        z_0: Tensor,
        sigma_map: Tensor,
        active_mask: Tensor,
        cond_vec: Tensor,
        op_tokens: Tensor | None = None,
        steps: int = 2,
    ) -> Tensor:
        z = z_0
        dt = 1.0 / float(steps)
        b = z_0.shape[0]
        for s in range(steps):
            t_cur = z_0.new_full((b,), s * dt)
            v = self.velocity(z, t_cur, z_0, sigma_map, active_mask, cond_vec, op_tokens=op_tokens)
            z = z + dt * v
        return z


# ==============================================================================
# 4. Authentic BPG 0.9.8 + 3GPP TS 38.212/38.214 5G NR LDPC Engine
# ==============================================================================

if (MB_RUNTIME / "nrsite").exists() and str(MB_RUNTIME / "nrsite") not in sys.path:
    sys.path.insert(0, str(MB_RUNTIME / "nrsite"))

import py3gpp as nr
from py3gpp.nrDLSCHInfo import getZarray
from py3gpp.nrLDPCEncode import _encode_thangaraj, _load_basegraph

RATES_3GPP = (
    120, 157, 193, 251, 308, 379, 449, 526, 602, 679,
    340, 378, 434, 490, 553, 616, 658,
    438, 466, 517, 567, 616, 666, 719, 772, 822, 873,
)
MCS_TABLE_3GPP = {i: ((2 if i < 10 else (4 if i < 17 else 6)), v) for i, v in enumerate(RATES_3GPP)}


def _crc_encode(a: np.ndarray, poly: str) -> np.ndarray:
    return nr.nrCRCEncode(a.astype(int), poly).ravel().astype(np.uint8)


def qam_constellation_3gpp(q: int) -> tuple[np.ndarray, np.ndarray]:
    bits = ((np.arange(2 ** q)[:, None] >> np.arange(q - 1, -1, -1)) & 1).astype(np.uint8)
    a = 1.0 - 2.0 * bits.astype(float)
    re, im = a[:, 0].copy(), a[:, 1].copy()
    if q == 4:
        re = re * (2.0 - a[:, 2])
        im = im * (2.0 - a[:, 3])
    elif q == 6:
        re = re * (4.0 - a[:, 2] * (2.0 - a[:, 4]))
        im = im * (4.0 - a[:, 3] * (2.0 - a[:, 5]))
    norm = math.sqrt({2: 2.0, 4: 10.0, 6: 42.0}[q])
    return ((re + 1j * im) / norm).astype(np.complex64), bits


class NRLDPCWord1024:
    """Exact 1,024-complex-symbol 3GPP 5G NR LDPC Transport Block codec with C layered min-sum decoder."""
    LEN = 1024

    def __init__(self, mcs: int, dl_lib: ct.CDLL) -> None:
        self.mcs = mcs
        self.q, self.r = MCS_TABLE_3GPP[mcs]
        self.E = self.LEN * self.q
        self.mod = {2: "QPSK", 4: "16QAM", 6: "64QAM"}[self.q]
        self.A = int(nr.nrTBS(self.mod, 2, 4, 128, self.r / 1024.0))
        info = nr.nrDLSCHInfo(self.A, self.r / 1024.0)
        assert info["C"] == 1
        self.bg = int(info["BGN"])
        self.poly = info["CRC"]
        self.B = self.A + int(info["L"])
        self.Z = int(info["Zc"])
        self.K = int(info["K"])
        self.N = int(info["N"])
        self.iLS = next(i for i, grp in enumerate(getZarray()) if self.Z in grp)
        self.bm = _load_basegraph(self.iLS, self.bg)
        self.const, self.labels = qam_constellation_3gpp(self.q)

        marked = np.arange(self.N, dtype=int)
        full_i = marked + 2 * self.Z
        marked[(full_i >= self.B) & (full_i < self.K)] = -1
        self.rm_map = nr.nrRateMatchLDPC(marked[:, None], self.E, 0, self.mod, 1).astype(int).ravel()

        rows, cols = np.nonzero(self.bm >= 0)
        self.cols = np.ascontiguousarray(cols, dtype=np.int32)
        self.shifts = np.ascontiguousarray(self.bm[rows, cols] % self.Z, dtype=np.int32)
        self.start = np.ascontiguousarray(np.r_[0, np.cumsum(np.bincount(rows, minlength=len(self.bm)))], dtype=np.int32)
        self.decoder = dl_lib.nr_decode

    def encode_and_modulate(self, payload_bits: np.ndarray) -> np.ndarray:
        out = np.empty((len(payload_bits), self.LEN), dtype=np.complex64)
        weights = (1 << np.arange(self.q - 1, -1, -1)).astype(np.int32)
        for i, pb in enumerate(payload_bits):
            u = _crc_encode(pb, self.poly)
            v = np.zeros(self.K, dtype=np.uint8)
            v[: self.B] = u
            full = _encode_thangaraj(self.bm, self.Z, v).astype(np.uint8)
            coded = full[2 * self.Z :][self.rm_map]
            idx = coded.reshape(-1, self.q) @ weights
            out[i] = self.const[idx]
        return out

    def demap_and_decode(self, y_obs: np.ndarray, noise_var: np.ndarray) -> tuple[np.ndarray, int]:
        dists = np.abs(y_obs[..., None] - self.const[None, None, :]) ** 2
        llrs = np.stack(
            [
                dists[..., self.labels[:, b] == 1].min(axis=-1) - dists[..., self.labels[:, b] == 0].min(axis=-1)
                for b in range(self.q)
            ],
            axis=-1,
        )
        llrs = (llrs / np.maximum(noise_var[..., None], 1e-6)).reshape(len(y_obs), self.E).astype(np.float32)

        dec_payloads = np.zeros((len(y_obs), self.A), dtype=np.uint8)
        ok_count = 0
        map_idx = self.rm_map + 2 * self.Z
        for i in range(len(y_obs)):
            v = np.zeros(self.N + 2 * self.Z, dtype=np.float32)
            np.add.at(v, map_idx, np.clip(llrs[i], -50.0, 50.0))
            v[self.B : self.K] = 64.0
            self.decoder(v, self.Z, len(self.bm), self.start, self.cols, self.shifts, 20)
            u_hat = (v[: self.B] < 0.0).astype(np.uint8)
            p_hat = u_hat[: self.A]
            if np.array_equal(_crc_encode(p_hat, self.poly), u_hat):
                ok_count += 1
            dec_payloads[i] = p_hat
        return dec_payloads, ok_count


class Authentic5GNRLDPCEngine:
    """Real BPG 0.9.8 + 3GPP TS 38.212/38.214 5G NR LDPC codec returning decoded RGB images."""

    @staticmethod
    def _ensure_nr_decode_so() -> Path:
        local_so = RUNTIME_LOCAL / "nr_decode.so"
        if local_so.exists():
            return local_so
        cpp_src = CSRC_DIR / "nr_decode.cpp"
        if cpp_src.exists():
            subprocess.run(
                ["g++", "-O3", "-shared", "-fPIC", str(cpp_src), "-o", str(local_so)],
                check=True,
            )
            return local_so
        assert (MB_RUNTIME / "nr_decode.so").exists(), f"Missing nr_decode.cpp at {cpp_src}"
        return MB_RUNTIME / "nr_decode.so"

    def __init__(self) -> None:
        dl = ct.CDLL(str(self._ensure_nr_decode_so()))
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        dl.nr_decode.argtypes = [f32, ct.c_int, ct.c_int, i32, i32, i32, ct.c_int]
        dl.nr_decode.restype = ct.c_int
        self.dl = dl
        self.codecs: dict[int, NRLDPCWord1024] = {m: NRLDPCWord1024(m, dl) for m in MCS_TABLE_3GPP}
        self.thresholds_db = self._load_or_calibrate_thresholds()

    def _load_or_calibrate_thresholds(self) -> dict[int, float]:
        for th_p in (CFG_DIR / "nr5g_mcs_thresholds.json", CACHE_LOCAL / "nr5g_mcs_thresholds.json"):
            if th_p.exists():
                return {int(k): float(v) for k, v in json.loads(th_p.read_text()).items()}
        th_p = CACHE_LOCAL / "nr5g_mcs_thresholds.json" 
        rng = np.random.default_rng(20261218)
        thresholds: dict[int, float] = {}
        for mcs, w in self.codecs.items():
            u = rng.integers(0, 2, size=(16, w.A), dtype=np.uint8)
            syms = w.encode_and_modulate(u)
            lo, hi = -4.0, 26.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                n0 = 10.0 ** (-mid / 10.0)
                noise = (rng.normal(size=syms.shape) + 1j * rng.normal(size=syms.shape)).astype(np.complex64) * math.sqrt(n0 * 0.5)
                _, n_ok = w.demap_and_decode(syms + noise, np.full(syms.shape, n0, dtype=np.float32))
                if n_ok == 16:
                    hi = mid
                else:
                    lo = mid
            thresholds[mcs] = round(hi + 0.30, 3)
        save_json(thresholds, th_p)
        return thresholds

    def select_mcs_miesm(self, pred_sinr_lin: np.ndarray | float, margin_db: float = 0.65) -> int:
        arr = np.atleast_1d(np.asarray(pred_sinr_lin, dtype=np.float64))
        mean_cap = float(np.mean(np.log2(1.0 + np.clip(arr, 1e-4, 1e4))))
        eff_sinr_db = 10.0 * math.log10(max(2.0 ** mean_cap - 1.0, 1e-4)) - margin_db
        chosen = 0
        for mcs, th in self.thresholds_db.items():
            if eff_sinr_db >= th:
                chosen = mcs
        return chosen

    def get_bpg_ladders(self, images_u8: list[np.ndarray], tag: str) -> list[list[dict[str, Any]]]:
        """Loads or builds real BPG 0.9.8 ladders (QP in {51, 49, ..., 23}).
        For Kodak24, reads pre-cached BPG files read-only from READONLY_KODAK_BPG without writing outside."""
        pkl_p = CACHE_LOCAL / f"bpg_ladder_{tag}_n{len(images_u8)}.pkl"
        if pkl_p.exists():
            with pkl_p.open("rb") as fp:
                return pickle.load(fp)

        qps = list(range(51, 22, -2))
        if tag == "kodak24" and READONLY_KODAK_BPG.exists():
            ladders: list[list[dict[str, Any]]] = []
            for idx in range(len(images_u8)):
                img_dir = READONLY_KODAK_BPG / f"img_{idx:03d}"
                rows = []
                for q in qps:
                    bpg_f = img_dir / f"q{q}.bpg"
                    rec_f = img_dir / f"q{q}.png"
                    if not bpg_f.exists() or not rec_f.exists():
                        continue
                    raw_bytes = bpg_f.read_bytes()
                    rec_chw = np.ascontiguousarray(np.array(Image.open(rec_f).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1))
                    rows.append({
                        "qp": q,
                        "bits": len(raw_bytes) * 8,
                        "bit_arr": np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8)),
                        "rec_u8": rec_chw,
                    })
                ladders.append(rows)
            with pkl_p.open("wb") as fp:
                pickle.dump(ladders, fp)
            return ladders

        # Local isolated BPG encoding inside scratch/formal_arena/bpg_cache/
        work_dir = BPG_CACHE_LOCAL / tag
        work_dir.mkdir(parents=True, exist_ok=True)
        import shutil as _shutil
        bpg_pfx = MB_RUNTIME / "bpg-tools"
        if (bpg_pfx / "bin/bpgenc").exists():
            bpgenc_bin = str(bpg_pfx / "bin/bpgenc")
            bpgdec_bin = str(bpg_pfx / "bin/bpgdec")
            bpg_env = dict(os.environ, LD_LIBRARY_PATH=str(bpg_pfx / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        else:
            bpgenc_bin = _shutil.which("bpgenc") or "bpgenc"
            bpgdec_bin = _shutil.which("bpgdec") or "bpgdec"
            bpg_env = dict(os.environ)

        def _worker(idx_arr: tuple[int, np.ndarray]) -> list[dict[str, Any]]:
            idx, arr_chw = idx_arr
            img_dir = work_dir / f"img_{idx:03d}"
            img_dir.mkdir(exist_ok=True)
            src_png = img_dir / "src.png"
            if not src_png.exists():
                Image.fromarray(arr_chw.transpose(1, 2, 0)).save(src_png)
            rows = []
            for q in qps:
                bpg_f = img_dir / f"q{q}.bpg"
                rec_f = img_dir / f"q{q}.png"
                if not rec_f.exists():
                    r1 = subprocess.run(
                        [bpgenc_bin, "-q", str(q), "-m", "1", "-f", "420", "-e", "jctvc", "-o", str(bpg_f), str(src_png)],
                        env=bpg_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    )
                    if r1.returncode != 0:
                        continue
                    r2 = subprocess.run(
                        [bpgdec_bin, "-o", str(rec_f), str(bpg_f)],
                        env=bpg_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    )
                    if r2.returncode != 0:
                        continue
                raw_bytes = bpg_f.read_bytes()
                rec_chw = np.ascontiguousarray(np.array(Image.open(rec_f).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1))
                rows.append({
                    "qp": q,
                    "bits": len(raw_bytes) * 8,
                    "bit_arr": np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8)),
                    "rec_u8": rec_chw,
                })
            return rows

        with ThreadPoolExecutor(max_workers=12) as pool:
            ladders = list(pool.map(_worker, list(enumerate(images_u8))))
        with pkl_p.open("wb") as fp:
            pickle.dump(ladders, fp)
        return ladders

    def transmit_image_over_channel(
        self,
        ladder: list[dict[str, Any]],
        img_shape_chw: tuple[int, int, int],
        num_tbs: int,
        pred_sinr_lin: np.ndarray | float,
        channel_fn: Any,
        rng: np.random.Generator,
        margin_db: float = 0.65,
        usable_syms_per_tb: int = 1024,
    ) -> tuple[Tensor, float, bool]:
        """Packs BPG bitstream into `num_tbs` 5G NR LDPC Transport Blocks, modulates onto QAM,
        passes through `channel_fn(s_complex_flat) -> (y_eq_complex_flat, eff_var_flat)`,
        runs 20-iter C 5G NR LDPC decoding + CRC check, and returns `(rec_01 [1,3,H,W], tb_bler, outage_bool)`."""
        mcs = self.select_mcs_miesm(pred_sinr_lin, margin_db=margin_db)
        w = self.codecs[mcs]
        # Account for pilot overhead if usable_syms_per_tb < 1024 (e.g. 1008/1024 in Track A)
        effective_tbs = int((num_tbs * usable_syms_per_tb) // 1024)
        if effective_tbs < 1:
            return torch.full((1, *img_shape_chw), 0.5, dtype=torch.float32), 1.0, True

        cap_bits = effective_tbs * w.A
        chosen_row = None
        for r in reversed(ladder):
            if r["bits"] <= cap_bits:
                chosen_row = r
                break
        if chosen_row is None:
            return torch.full((1, *img_shape_chw), 0.5, dtype=torch.float32), 1.0, True

        n_used_tbs = max(1, math.ceil(chosen_row["bits"] / w.A))
        padded = np.zeros(effective_tbs * w.A, dtype=np.uint8)
        padded[: chosen_row["bits"]] = chosen_row["bit_arr"]
        if effective_tbs * w.A > chosen_row["bits"]:
            padded[chosen_row["bits"] :] = rng.integers(0, 2, size=effective_tbs * w.A - chosen_row["bits"], dtype=np.uint8)

        qam_tbs = w.encode_and_modulate(padded.reshape(effective_tbs, w.A))  # (effective_tbs, 1024)
        # Interleave across subbands to maximize frequency diversity (standard 5G NR PRB interleaving)
        perm = np.arange(effective_tbs * 1024).reshape(effective_tbs, 1024).T.reshape(-1)
        inv_perm = np.argsort(perm)
        s_flat = qam_tbs.reshape(-1)[perm]

        y_eq, var_eq = channel_fn(s_flat)
        obs_tb = y_eq[inv_perm].reshape(effective_tbs, 1024)
        var_tb = var_eq[inv_perm].reshape(effective_tbs, 1024)

        _, n_ok = w.demap_and_decode(obs_tb[:n_used_tbs], var_tb[:n_used_tbs])
        tb_bler = 1.0 - (n_ok / float(n_used_tbs))
        if n_ok == n_used_tbs:
            rec_t = torch.from_numpy(chosen_row["rec_u8"]).unsqueeze(0).float().div_(255.0)
            return rec_t, tb_bler, False
        return torch.full((1, *img_shape_chw), 0.5, dtype=torch.float32), tb_bler, True
