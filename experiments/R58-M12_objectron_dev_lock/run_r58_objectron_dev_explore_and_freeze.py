#!/usr/bin/env python3
"""
run_r58_objectron_dev_explore_and_freeze.py — R58 DEV-ONLY Feature Extraction,
Reinforcement 1 (Non-Turntable Real Multi-View Transfer) & Reinforcement 2
(2A Iso-3V Matched-Parameter + 2B Exact-Iso-1V) Training/Selection on Google Objectron (C-UDA-1.0).

STRICT DATA ISOLATION:
  - Reads ONLY official Objectron `train` extracted objects in the local private cache
    (`<LOCAL_CACHE_ROOT>/r58_objectron_dev/dev_qualified_manifest.json`, 216 objects).
  - Splits strictly by physical object (`sequence_id`) into:
      * OBJECTRON-DEV-TRAIN (100 objects, 11 per category + 1 chair)
      * OBJECTRON-DEV-CALIB (100 disjoint objects, 11 per category + 1 cup)
  - NEVER touches or downloads ANY official `test` sequence (`OBJECTRON-BLIND-EVAL` remains
    100% physically absent from disk until R59 after GO audit & Plan-A push!).
  - NEVER touches raw ALOI-BIFURC-CONFIRM, legacy ALOI-CONFIRM (101..200), or COCO (128).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

T0 = time.monotonic()
ROOT = Path(__file__).resolve().parents[2]
R50_DIR = ROOT / "experiments/R50-C1_cross_arch_strong_fusion"
R51_DIR = ROOT / "experiments/R51-C1_threeway_crossdomain_fusion"
R54_DIR = ROOT / "experiments/R54-LOCK_bifurc_confirm_protocol"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(R54_DIR), str(R51_DIR), str(R50_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Pre-parse --py-overlay early so isolated Python (-I) locates overlay packages cleanly
for _i, _a in enumerate(sys.argv):
    if _a == "--py-overlay" and _i + 1 < len(sys.argv):
        sys.path.insert(0, sys.argv[_i + 1])

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoImageProcessor

import bifurc_core as bc


CATS = ("bike", "book", "bottle", "camera", "cereal_box", "chair", "cup", "laptop", "shoe")
SEEDS_L2 = (2401, 2402, 2403, 2404)
L2_CFG = dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15)
BETA_CAP = 5000.0
COMMON_W_GRID = (
    ("w_0.10", Fraction(1, 10)),
    ("w_0.15", Fraction(3, 20)),
    ("w_0.18", Fraction(9, 50)),
    ("w_0.20", Fraction(1, 5)),
    ("w_0.22", Fraction(11, 50)),
    ("w_0.25", Fraction(1, 4)),
    ("w_0.30", Fraction(3, 10)),
    ("w_0.34", Fraction(17, 50)),
    ("w_0.40", Fraction(2, 5)),
)

# 3 cyclic permutations of the 3-view triplet so all 3 slots share identical marginal view distribution
CYCLIC_PERMS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


def gauss_blur_gpu(x: torch.Tensor, sigma: float) -> torch.Tensor:
    rad = int(math.ceil(3.0 * sigma))
    coords = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    kh = k1.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    y = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="reflect"), kh, groups=3)
    return F.conv2d(F.pad(y, (0, 0, rad, rad), mode="reflect"), kv, groups=3)


def degrade_l2_gpu(x_01: torch.Tensor, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=x_01.device).manual_seed(seed)
    N = x_01.shape[0]
    y = gauss_blur_gpu(x_01, L2_CFG["blur_sigma"])
    cy = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
    cx = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
    cut = L2_CFG["cutout"]
    half = cut // 2
    yy = torch.arange(128, device=x_01.device).view(1, 128, 1)
    xx = torch.arange(128, device=x_01.device).view(1, 1, 128)
    mask = (
        (yy >= (cy.view(N, 1, 1) - half))
        & (yy < (cy.view(N, 1, 1) - half + cut))
        & (xx >= (cx.view(N, 1, 1) - half))
        & (xx < (cx.view(N, 1, 1) - half + cut))
    )
    y = y.masked_fill(mask.unsqueeze(1), 0.0)
    noise = torch.randn(y.shape, generator=gen, device=x_01.device, dtype=torch.float32) * L2_CFG["noise_sigma"]
    return (y + noise).clamp_(0.0, 1.0)


def resize_224_bicubic_01(x_01: torch.Tensor) -> torch.Tensor:
    r = F.interpolate(x_01, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    return r[:, :, 16:240, 16:240]


def center_square_crop_128(im: Image.Image) -> np.ndarray:
    """Aspect-preserving center square crop (480x640 -> 480x480) -> 128x128 BICUBIC in [0,1] float32 CHW."""
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    im_sq = im.crop((left, top, left + side, top + side))
    im128 = im_sq.resize((128, 128), Image.Resampling.BICUBIC)
    return (np.asarray(im128, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def partition_dev_objects(manifest: dict) -> tuple[list[dict], list[dict]]:
    """Deterministic stratified split: 100 DEV-train + 100 disjoint DEV-cal (ZERO overlap!)."""
    by_cat = {c: [] for c in CATS}
    seen_seqs = set()
    for obj in manifest["objects"]:
        sid = obj["seq_id"]
        assert sid not in seen_seqs, f"Duplicate seq_id: {sid}"
        seen_seqs.add(sid)
        by_cat[obj["cat"]].append(obj)

    dev_train, dev_cal = [], []
    for c in CATS:
        ranked = sorted(by_cat[c], key=lambda o: hashlib.sha256(f"R58-OBJECTRON-SPLIT-v1/{o['seq_id']}".encode()).hexdigest())
        n_tr = 12 if c == "chair" else 11
        n_ca = 12 if c == "cup" else 11
        assert len(ranked) >= n_tr + n_ca, f"Category {c} has only {len(ranked)} objects"
        dev_train.extend(ranked[:n_tr])
        dev_cal.extend(ranked[n_tr:n_tr + n_ca])

    assert len(dev_train) == 100 and len(dev_cal) == 100
    assert len({o["seq_id"] for o in dev_train} & {o["seq_id"] for o in dev_cal}) == 0
    return dev_train, dev_cal


def load_cohort_arrays(objs: list[dict], obj_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (100, 3, 3, 128, 128) gallery [0,3,6], cal [1,4,7], eval [2,5,8] views."""
    n = len(objs)
    gal = np.empty((n, 3, 3, 128, 128), dtype=np.float32)
    cal = np.empty((n, 3, 3, 128, 128), dtype=np.float32)
    evl = np.empty((n, 3, 3, 128, 128), dtype=np.float32)
    for oi, meta in enumerate(objs):
        odir = obj_root / meta["safe_id"]
        fids = meta["selected_fids"]
        for vi, fid in enumerate(fids):
            fp = odir / f"v{vi:02d}_f{fid:04d}.jpg"
            raw = fp.read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta["frame_shas"][vi]:
                raise RuntimeError(f"Frame SHA-256 mismatch: {fp}")
            arr = center_square_crop_128(Image.open(fp).convert("RGB"))
            sub, rem = vi // 3, vi % 3
            if rem == 0:
                gal[oi, sub] = arr
            elif rem == 1:
                cal[oi, sub] = arr
            else:
                evl[oi, sub] = arr
    return gal, cal, evl


@torch.no_grad()
def extract_backbone_objectron(
    backbone_name: str,
    gal_128: np.ndarray,
    cal_128: np.ndarray | None,
    evl_128: np.ndarray,
    dino_ckpt: Path,
    vggt_ckpt: Path,
    vggt_repo: Path,
    device: torch.device,
    seed_offset: int,
) -> dict:
    """Extract BOTH Objectron-Natural (unmodified real photos) and Objectron-L2 (4 seeds) embeddings."""
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    if str(vggt_repo) not in sys.path:
        sys.path.insert(0, str(vggt_repo))
    from vggt.models.aggregator import Aggregator

    if backbone_name == "DINOv2-B":
        proc = AutoImageProcessor.from_pretrained(str(dino_ckpt), local_files_only=True)
        model = AutoModel.from_pretrained(str(dino_ckpt), local_files_only=True).to(device).eval()
        mean_t = torch.tensor(proc.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(proc.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = (x_224_01 - mean_t) / std_t
            return F.normalize(model(pixel_values=xn).last_hidden_state[:, 0].float(), p=2, dim=-1)
    elif backbone_name == "VGGT-DINOv2-L":
        agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        sd = load_file(str(vggt_ckpt), device="cpu")
        agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
        agg.load_state_dict(agg_sd, strict=True)
        patch_embed = agg.patch_embed.to(device=device, dtype=torch.bfloat16).eval()
        mean_t = agg._resnet_mean.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        std_t = agg._resnet_std.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        del agg, sd, agg_sd
        torch.cuda.empty_cache()

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = ((x_224_01 - mean_t) / std_t).to(torch.bfloat16)
            out = patch_embed(xn)
            tok = out["x_norm_clstoken"] if isinstance(out, dict) else out[:, 0]
            return F.normalize(tok.float(), p=2, dim=-1)
    else:
        raise ValueError(backbone_name)

    n_obj = gal_128.shape[0]

    def _run_flat(arr_n_3: np.ndarray, deg_seed: int | None) -> np.ndarray:
        x_all = torch.from_numpy(arr_n_3.reshape(n_obj * 3, 3, 128, 128)).to(device)
        if deg_seed is not None:
            x_all = degrade_l2_gpu(x_all, deg_seed)
        embs = []
        for i in range(0, len(x_all), 120):
            x224 = resize_224_bicubic_01(x_all[i:i + 120])
            embs.append(_fwd(x224).double().cpu().numpy())
        del x_all
        return np.concatenate(embs, axis=0).reshape(n_obj, 3, -1)

    gal_emb = _run_flat(gal_128, None)
    cal_nat = _run_flat(cal_128, None)[None, ...] if cal_128 is not None else None   # (1, N, 3, D)
    evl_nat = _run_flat(evl_128, None)[None, ...]   # (1, N, 3, D)
    cal_l2 = (
        np.stack([_run_flat(cal_128, sd * 100 + 2 + seed_offset) for sd in SEEDS_L2], axis=0)
        if cal_128 is not None else None
    )      # (4, N, 3, D)
    evl_l2 = np.stack([_run_flat(evl_128, sd * 100 + 1002 + seed_offset) for sd in SEEDS_L2], axis=0)   # (4, N, 3, D)

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    dt = time.monotonic() - t0
    if backbone_name == "DINOv2-B":
        del model
    else:
        del patch_embed
    torch.cuda.empty_cache()
    print(f"[R58-DEV] Extracted {backbone_name} (off={seed_offset}, D={gal_emb.shape[-1]}) in {dt:.1f}s, peak={peak_gib:.2f} GiB", flush=True)
    return dict(
        gal=gal_emb,
        natural=dict(cal=cal_nat, evl=evl_nat),
        l2=dict(cal=cal_l2, evl=evl_l2),
        wall_s=round(dt, 2),
        peak_gib=round(peak_gib, 3),
    )


class SubspaceQualityGateHead(nn.Module):
    """Exact R51/R54 architecture (180,994 params on D=1024; 148,226 on D=768)."""
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.scorer = nn.Sequential(
            nn.Linear(hidden * 3 + 1, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        if views.shape[1] == 1:
            return F.normalize(views[:, 0, :], p=2, dim=-1)
        mean_v = F.normalize(views.mean(dim=1, keepdim=True), p=2, dim=-1)
        cos_to_mean = (views * mean_v).sum(dim=-1, keepdim=True)
        h = self.ln(self.proj(views))
        h_mean = h.mean(dim=1, keepdim=True).expand_as(h)
        feat = torch.cat([h, h_mean, (h - h_mean).abs(), cos_to_mean], dim=-1)
        w = torch.softmax(self.scorer(feat), dim=1)
        return F.normalize((w * views).sum(dim=1), p=2, dim=-1)


class ResidualCrossViewAttentionHead(nn.Module):
    """Exact R51/R54 architecture (1,052,930 params on D=1024; 921,602 on D=768), with gamma_1 toggle for 2A!"""
    def __init__(self, dim: int, hidden: int = 256, n_heads: int = 4, dropout: float = 0.1, gamma_1: float = 1.0):
        super().__init__()
        self.gamma_1 = float(gamma_1)
        self.proj_in = nn.Linear(dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, num_heads=n_heads, batch_first=True, dropout=dropout)
        self.ln2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.gate = nn.Linear(hidden, 1)
        self.proj_out = nn.Linear(hidden, dim)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        if views.shape[1] == 1 and self.gamma_1 == 0.0:
            return F.normalize(views[:, 0, :], p=2, dim=-1)
        h = self.proj_in(views)
        h_n = self.ln1(h)
        a_out, _ = self.attn(h_n, h_n, h_n, need_weights=False)
        h = h + a_out
        h = h + self.ffn(self.ln2(h))
        w = torch.softmax(self.gate(h), dim=1)
        base = (w * views).sum(dim=1)
        delta = (w * self.proj_out(h)).sum(dim=1)
        if views.shape[1] == 1:
            delta = self.gamma_1 * delta
        return F.normalize(base + delta, p=2, dim=-1)


class SingletonResidualEncoder(nn.Module):
    """Frozen single-view residual denoiser f_1(e) shared identically across all three Intervention 2B arms."""
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + self.net(x), p=2, dim=-1)


def expand_triplets_for_masks(q_s_n_3_d: np.ndarray) -> dict[int, np.ndarray]:
    """
    Build all 7 non-empty mask views over 3 cyclic permutations of the 3 views -> (S * N * 3, |m|, D).
    Order matches (S, N, perm=3) so reshaping back to (S, N, 3, C) preserves object alignment!
    """
    n_s, n_obj, n_v, D = q_s_n_3_d.shape
    assert n_v == 3
    # (S, N, 3_perms, 3_slots, D)
    perms = np.stack([q_s_n_3_d[:, :, list(p), :] for p in CYCLIC_PERMS], axis=2)
    out = {}
    for m in range(1, 8):
        act = np.flatnonzero(bc.M_ARR[m])
        out[m] = perms[:, :, :, act, :].reshape(-1, len(act), D)
    return out


def compute_fa_scores(q_s_n_3_d: np.ndarray, proto: np.ndarray) -> dict[int, np.ndarray]:
    n_s, n_obj, _, _ = q_s_n_3_d.shape
    C = proto.shape[0]
    by_m = expand_triplets_for_masks(q_s_n_3_d)
    out = {}
    for m in range(1, 8):
        f = by_m[m].mean(axis=1)
        f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
        out[m] = (f @ proto.T).reshape(n_s, n_obj, 3, C)
    return out


@torch.no_grad()
def score_head(head: nn.Module, q_s_n_3_d: np.ndarray, proto_t: torch.Tensor, device: torch.device) -> dict[int, np.ndarray]:
    n_s, n_obj, _, _ = q_s_n_3_d.shape
    C = proto_t.shape[0]
    by_m = expand_triplets_for_masks(q_s_n_3_d)
    out = {}
    head.eval()
    for m in range(1, 8):
        arr = by_m[m]
        zs = []
        for i in range(0, len(arr), 512):
            zs.append(head(torch.from_numpy(arr[i:i + 512]).float().to(device)).double())
        z_all = torch.cat(zs, dim=0)
        out[m] = (z_all @ proto_t.double().T).cpu().numpy().reshape(n_s, n_obj, 3, C)
    return out


def train_head_checkpoints(
    head: nn.Module,
    q_tr: np.ndarray,
    gal_tr: np.ndarray,
    train_masks: tuple[int, ...],
    seed: int,
    device: torch.device,
    epochs_to_save: tuple[int, ...],
    lr: float = 1.5e-3,
    lambda_1: float = 1.0,
) -> dict[int, dict]:
    """Train head strictly on DEV-train (`q_tr` = cal+eval combined of DEV-train objects) and snapshot requested epochs."""
    n_s, n_tr, _, D = q_tr.shape
    proto_tr = gal_tr.mean(axis=1)
    proto_tr = proto_tr / np.maximum(np.linalg.norm(proto_tr, axis=-1, keepdims=True), 1e-12)
    proto_tr_t = torch.from_numpy(proto_tr).float().to(device)

    by_m_np = expand_triplets_for_masks(q_tr)
    tr_by_m = {m: torch.from_numpy(by_m_np[m]).float().to(device) for m in train_masks}
    y_tr = torch.from_numpy(np.tile(np.repeat(np.arange(n_tr), 3), n_s)).long().to(device)

    torch.manual_seed(seed)
    head = head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    gen = torch.Generator(device=device).manual_seed(seed + 100)
    n_ep = len(y_tr)
    bs = 128
    max_ep = max(epochs_to_save)
    snaps = {}
    for ep in range(1, max_ep + 1):
        head.train()
        perm = torch.randperm(n_ep, generator=gen, device=device)
        for i in range(0, n_ep, bs):
            idx = perm[i:i + bs]
            scale = head.logit_scale.exp().clamp(1.0, 100.0)
            loss = 0.0
            w_sum = 0.0
            for m in train_masks:
                k_m = int(sum(bc.MASKS[m]))
                wm = lambda_1 if k_m == 1 else 1.0
                z = head(tr_by_m[m][idx])
                loss = loss + wm * F.cross_entropy(scale * (z @ proto_tr_t.T), y_tr[idx])
                w_sum += wm
            loss = loss / w_sum
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep in epochs_to_save:
            snaps[ep] = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    del tr_by_m, y_tr, proto_tr_t
    return snaps


def train_singleton_f1(q_tr: np.ndarray, gal_tr: np.ndarray, seed: int, device: torch.device, n_epochs: int = 18, lr: float = 1.5e-3) -> SingletonResidualEncoder:
    n_s, n_tr, n_v, D = q_tr.shape
    proto_tr = gal_tr.mean(axis=1)
    proto_tr = proto_tr / np.maximum(np.linalg.norm(proto_tr, axis=-1, keepdims=True), 1e-12)
    proto_tr_t = torch.from_numpy(proto_tr).float().to(device)
    x_tr = torch.from_numpy(q_tr.reshape(-1, D)).float().to(device)
    y_tr = torch.from_numpy(np.tile(np.repeat(np.arange(n_tr), n_v), n_s)).long().to(device)

    torch.manual_seed(seed)
    f1 = SingletonResidualEncoder(D).to(device)
    opt = torch.optim.AdamW(f1.parameters(), lr=lr, weight_decay=1e-2)
    gen = torch.Generator(device=device).manual_seed(seed + 100)
    bs = 128
    for _ in range(n_epochs):
        f1.train()
        perm = torch.randperm(len(y_tr), generator=gen, device=device)
        for i in range(0, len(y_tr), bs):
            idx = perm[i:i + bs]
            scale = f1.logit_scale.exp().clamp(1.0, 100.0)
            z = f1(x_tr[idx])
            loss = F.cross_entropy(scale * (z @ proto_tr_t.T), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    f1.eval()
    return f1


@torch.no_grad()
def apply_f1(f1: SingletonResidualEncoder, arr: np.ndarray, device: torch.device) -> np.ndarray:
    orig_shape = arr.shape
    x = torch.from_numpy(arr.reshape(-1, orig_shape[-1])).float().to(device)
    out = []
    for i in range(0, len(x), 512):
        out.append(f1(x[i:i + 512]).double().cpu().numpy())
    return np.concatenate(out, axis=0).reshape(orig_shape)


def calibrate_and_eval_dev(cal_scores: dict, evl_scores: dict, fixed_beta1: float | None = None) -> dict:
    """Fit (b1, b2, b3) on DEV-cal `cal` views (optionally fixing b1 for 2B exact-iso-1V!) & score DEV-cal `evl` views."""
    n_s, n_obj, n_p, C = cal_scores[1].shape
    y_all = np.tile(np.repeat(np.arange(n_obj, dtype=np.int64), n_p), n_s)
    betas, bstat = {}, {}
    for k, masks_k in ((1, (1, 2, 4)), (2, (3, 5, 6)), (3, (7,))):
        if k == 1 and fixed_beta1 is not None:
            betas[1] = float(fixed_beta1)
            bstat[1] = "shared_fixed_f1"
        else:
            s_cat = np.concatenate([cal_scores[m].reshape(-1, C) for m in masks_k], axis=0)
            y_cat = np.tile(y_all, len(masks_k))
            bk, st = bc.fit_beta_bounded_brentq_cpu(s_cat, y_cat, b_lo=1e-3, b_hi=BETA_CAP)
            betas[k] = float(bk)
            bstat[k] = st

    u_ev_obj = np.zeros((n_obj, 8), dtype=np.float64)
    acc_ev_obj = np.zeros((n_obj, 8), dtype=np.float64)
    for m in range(1, 8):
        k = int(sum(bc.MASKS[m]))
        ue, ae = bc.eval_logprob_utility_nat(evl_scores[m].reshape(-1, C), y_all, betas[k])
        u_ev_obj[:, m] = ue.reshape(n_s, n_obj, n_p).mean(axis=(0, 2))
        acc_ev_obj[:, m] = ae.reshape(n_s, n_obj, n_p).mean(axis=(0, 2))
    return dict(betas=betas, beta_status=bstat, u_ev_obj=u_ev_obj, acc_ev_obj=acc_ev_obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--dino-ckpt", type=Path, required=True)
    ap.add_argument("--vggt-ckpt", type=Path, required=True)
    ap.add_argument("--vggt-repo", type=Path, required=True)
    ap.add_argument("--py-overlay", type=Path, default=None)
    ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[R58-DEV] Running on physical GPU {args.gpu} ({gpu_name}, 25% VRAM cap)", flush=True)

    dev_dir = args.cache_root / "r58_objectron_dev"
    manifest = json.loads((dev_dir / "dev_qualified_manifest.json").read_text())
    dev_train_objs, dev_cal_objs = partition_dev_objects(manifest)

    # Save DEV split object manifests (safe IDs + seq_ids + pose stats; zero raw images!)
    split_rec = dict(
        source="Google Objectron (C-UDA-1.0, official v1/index/*_annotations_train ONLY)",
        n_dev_train=len(dev_train_objs),
        n_dev_calib=len(dev_cal_objs),
        overlap_count=0,
        dev_train_seqs=[o["seq_id"] for o in dev_train_objs],
        dev_calib_seqs=[o["seq_id"] for o in dev_cal_objs],
        dev_train_per_cat={c: sum(1 for o in dev_train_objs if o["cat"] == c) for c in CATS},
        dev_calib_per_cat={c: sum(1 for o in dev_cal_objs if o["cat"] == c) for c in CATS},
        dev_train_min_pair_median=float(np.median([o["min_pair_deg"] for o in dev_train_objs])),
        dev_train_span_median=float(np.median([o["max_span_deg"] for o in dev_train_objs])),
        dev_calib_min_pair_median=float(np.median([o["min_pair_deg"] for o in dev_cal_objs])),
        dev_calib_span_median=float(np.median([o["max_span_deg"] for o in dev_cal_objs])),
    )
    (OUT_DIR / "r58_objectron_dev_splits.json").write_text(json.dumps(split_rec, indent=2) + "\n")

    t_ld = time.monotonic()
    tr_gal, tr_cal, tr_evl = load_cohort_arrays(dev_train_objs, dev_dir / "objects")
    ca_gal, ca_cal, ca_evl = load_cohort_arrays(dev_cal_objs, dev_dir / "objects")
    print(f"[R58-DEV] Loaded 200 DEV objects (1,800 verified JPEGs) in {time.monotonic()-t_ld:.1f}s", flush=True)

    # Extract embeddings on DEV-train & DEV-cal for BOTH backbones and cache in private cache!
    emb_cache_dir = args.cache_root / "r58_objectron_lock"
    weights_dir = emb_cache_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    coil_weights_dir = args.cache_root / "r54_frozen_lock/weights"
    tbl16 = bc.build_exact_horizon_table(16)
    bw = bc.build_bootstrap_weights(100, 20_000, seed=20261258)

    all_results = {}
    peak_vram_gib = 0.0

    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        tr_emb = extract_backbone_objectron(bname, tr_gal, tr_cal, tr_evl, args.dino_ckpt, args.vggt_ckpt, args.vggt_repo, device, seed_offset=100)
        ca_emb = extract_backbone_objectron(bname, ca_gal, ca_cal, ca_evl, args.dino_ckpt, args.vggt_ckpt, args.vggt_repo, device, seed_offset=0)
        peak_vram_gib = max(peak_vram_gib, tr_emb["peak_gib"], ca_emb["peak_gib"])
        D = int(ca_emb["gal"].shape[-1])

        proto_ca = ca_emb["gal"].mean(axis=1)
        proto_ca = proto_ca / np.maximum(np.linalg.norm(proto_ca, axis=-1, keepdims=True), 1e-12)
        proto_ca_t = torch.from_numpy(proto_ca).float().to(device)

        # Load frozen COIL-100 zero-shot heads from R54!
        bkey = bname.replace("-", "_")
        la_coil = ResidualCrossViewAttentionHead(D, gamma_1=1.0).to(device)
        la_coil.load_state_dict(torch.load(coil_weights_dir / f"{bkey}_LearnedAttn_COIL.pt", map_location="cpu")["state_dict"], strict=True)
        qg_coil = SubspaceQualityGateHead(D).to(device)
        qg_coil.load_state_dict(torch.load(coil_weights_dir / f"{bkey}_QualityGate_COIL.pt", map_location="cpu")["state_dict"], strict=True)

        all_results[bname] = {}

        for regime in ("natural", "l2"):
            print(f"\n=== {bname} | REGIME = {regime.upper()} ===", flush=True)
            # Training queries on DEV-train combine both cal & eval views of DEV-train (zero overlap with DEV-cal objects!)
            q_tr_all = np.concatenate([tr_emb[regime]["cal"], tr_emb[regime]["evl"]], axis=0)
            q_ca_cal = ca_emb[regime]["cal"]
            q_ca_evl = ca_emb[regime]["evl"]

            reg_rec = dict(receivers={}, r2a_grid=[], r2a_selection={}, contrasts={})

            # --- Reinforcement 1 Arms: Frozen_FA, Zero-Shot COIL (LA, QG), New-Domain OBJ (LA, QG) ---
            fa_cal = compute_fa_scores(q_ca_cal, proto_ca)
            fa_evl = compute_fa_scores(q_ca_evl, proto_ca)

            la_zs_cal = score_head(la_coil, q_ca_cal, proto_ca_t, device)
            la_zs_evl = score_head(la_coil, q_ca_evl, proto_ca_t, device)
            qg_zs_cal = score_head(qg_coil, q_ca_cal, proto_ca_t, device)
            qg_zs_evl = score_head(qg_coil, q_ca_evl, proto_ca_t, device)

            # New-domain DEV-trained QualityGate_OBJ & LearnedAttn_OBJ (18 epochs, matching R54 seeds/lrs)
            qg_obj_head = SubspaceQualityGateHead(D)
            qg_snaps = train_head_checkpoints(qg_obj_head, q_tr_all, tr_emb["gal"], (3, 5, 6, 7), 5802, device, (18,), lr=2.0e-3)
            qg_obj_head.load_state_dict(qg_snaps[18])
            qg_obj_cal = score_head(qg_obj_head, q_ca_cal, proto_ca_t, device)
            qg_obj_evl = score_head(qg_obj_head, q_ca_evl, proto_ca_t, device)

            la_obj_head = ResidualCrossViewAttentionHead(D, dropout=0.1, gamma_1=1.0)
            la_snaps = train_head_checkpoints(la_obj_head, q_tr_all, tr_emb["gal"], (1, 2, 3, 4, 5, 6, 7), 5803, device, (18,), lr=1.5e-3)
            la_obj_head.load_state_dict(la_snaps[18])
            la_obj_cal = score_head(la_obj_head, q_ca_cal, proto_ca_t, device)
            la_obj_evl = score_head(la_obj_head, q_ca_evl, proto_ca_t, device)

            # --- Reinforcement 2A: Iso-3V Matched-Parameter Pair ---
            # Arm A: MV-Only-ResidAttn (gamma_1 = 0, trained on masks {3,5,6,7}, 18 epochs, seed 5801)
            r2a_armA = ResidualCrossViewAttentionHead(D, dropout=0.1, gamma_1=0.0)
            armA_snaps = train_head_checkpoints(r2a_armA, q_tr_all, tr_emb["gal"], (3, 5, 6, 7), 5801, device, (18,), lr=1.5e-3)
            r2a_armA.load_state_dict(armA_snaps[18])
            armA_cal = score_head(r2a_armA, q_ca_cal, proto_ca_t, device)
            armA_evl = score_head(r2a_armA, q_ca_evl, proto_ca_t, device)
            armA_eval = calibrate_and_eval_dev(armA_cal, armA_evl)
            armA_acc1 = armA_eval["acc_ev_obj"][:, [1, 2, 4]].mean(axis=1) * 100.0
            armA_acc3 = armA_eval["acc_ev_obj"][:, 7] * 100.0
            armA_u3 = armA_eval["u_ev_obj"][:, 7]

            # Arm B: Deterministic 20-checkpoint grid: epoch in {4,8,12,16,18} x lambda_1 in {1.0,2.0} x p_drop in {0.10,0.25}
            cand_snaps = {}
            grid_rows = []
            for lam1 in (1.0, 2.0):
                for pdrop in (0.10, 0.25):
                    seed_b = 5810 + int(lam1 * 10) + int(pdrop * 100)
                    hb = ResidualCrossViewAttentionHead(D, dropout=pdrop, gamma_1=1.0)
                    snaps = train_head_checkpoints(hb, q_tr_all, tr_emb["gal"], (1, 2, 3, 4, 5, 6, 7), seed_b, device, (4, 8, 12, 16, 18), lr=1.5e-3, lambda_1=lam1)
                    for ep in (4, 8, 12, 16, 18):
                        hb.load_state_dict(snaps[ep])
                        bc_sc = score_head(hb, q_ca_cal, proto_ca_t, device)
                        be_sc = score_head(hb, q_ca_evl, proto_ca_t, device)
                        bev = calibrate_and_eval_dev(bc_sc, be_sc)
                        b_acc1 = bev["acc_ev_obj"][:, [1, 2, 4]].mean(axis=1) * 100.0
                        b_acc3 = bev["acc_ev_obj"][:, 7] * 100.0
                        b_u3 = bev["u_ev_obj"][:, 7]
                        da1 = bc.paired_object_inference(b_acc1 - armA_acc1, bw, perm_seed=5800, n_perm=5_000, direction="greater")
                        da3 = bc.paired_object_inference(b_acc3 - armA_acc3, bw, perm_seed=5800, n_perm=5_000, direction="greater")
                        du3 = bc.paired_object_inference(b_u3 - armA_u3, bw, perm_seed=5800, n_perm=5_000, direction="greater")
                        contrast_ok = bool(da1["mean"] >= 2.0)
                        match_ok = bool(abs(da3["mean"]) <= 1.5 and da3["ci95"][0] >= -4.0 and da3["ci95"][1] <= 4.0)
                        cid = f"ep{ep}_lam{lam1:.1f}_dp{pdrop:.2f}"
                        cand_snaps[cid] = (snaps[ep], pdrop, bc_sc, be_sc, bev)
                        grid_rows.append(dict(
                            cid=cid, epoch=ep, lambda_1=lam1, p_drop=pdrop,
                            acc1_B=float(b_acc1.mean()), acc3_B=float(b_acc3.mean()), u3_B=float(b_u3.mean()),
                            d_acc1_pp=da1["mean"], d_acc1_ci95=da1["ci95"],
                            d_acc3_pp=da3["mean"], d_acc3_ci95=da3["ci95"],
                            d_u3_nat=du3["mean"], d_u3_ci95=du3["ci95"],
                            contrast_ok=contrast_ok, match_ok=match_ok, eligible=bool(contrast_ok and match_ok),
                        ))

            # Deterministic lexicographic selection matching R57-M2 v2!
            eligible = [r for r in grid_rows if r["eligible"]]
            contrast_only = [r for r in grid_rows if r["contrast_ok"]]
            if eligible:
                match_status = "DEV_MATCH_TARGET_MET"
                pool = eligible
            else:
                match_status = "DEV_MATCH_TARGET_UNMET"
                pool = contrast_only if contrast_only else grid_rows
            picked = min(pool, key=lambda r: (abs(r["d_acc3_pp"]), abs(r["d_u3_nat"]), r["epoch"], r["lambda_1"], r["p_drop"]))
            reg_rec["r2a_grid"] = grid_rows
            reg_rec["r2a_selection"] = dict(status=match_status, n_eligible=len(eligible), n_contrast_ok=len(contrast_only), selected=picked)
            armB_sd, armB_pdrop, armB_cal, armB_evl, _ = cand_snaps[picked["cid"]]
            print(
                f"  [2A SELECT {bname} {regime}] {match_status} ({len(eligible)}/20 eligible) -> {picked['cid']} | "
                f"ΔAcc1={picked['d_acc1_pp']:+.2f} pp, ΔAcc3={picked['d_acc3_pp']:+.2f} [{picked['d_acc3_ci95'][0]:+.2f}, {picked['d_acc3_ci95'][1]:+.2f}] pp, "
                f"Δu3={picked['d_u3_nat']:+.4f} nat",
                flush=True,
            )

            # --- Reinforcement 2B: Exact-Iso-1V (Frozen Shared f_1 + Shared Gallery + Shared beta_1!) ---
            f1_enc = train_singleton_f1(q_tr_all, tr_emb["gal"], seed=5890, device=device, n_epochs=18, lr=1.5e-3)
            # Transform queries via frozen f_1; keep gallery prototypes identical across all 3 arms!
            q_tr_f1 = apply_f1(f1_enc, q_tr_all, device)
            q_ca_cal_f1 = apply_f1(f1_enc, q_ca_cal, device)
            q_ca_evl_f1 = apply_f1(f1_enc, q_ca_evl, device)

            r2b_fa_cal = compute_fa_scores(q_ca_cal_f1, proto_ca)
            r2b_fa_evl = compute_fa_scores(q_ca_evl_f1, proto_ca)
            r2b_fa_ev = calibrate_and_eval_dev(r2b_fa_cal, r2b_fa_evl)
            shared_beta1 = r2b_fa_ev["betas"][1]

            r2b_qg = SubspaceQualityGateHead(D)
            r2b_qg_snaps = train_head_checkpoints(r2b_qg, q_tr_f1, tr_emb["gal"], (3, 5, 6, 7), 5891, device, (18,), lr=2.0e-3)
            r2b_qg.load_state_dict(r2b_qg_snaps[18])
            r2b_qg_cal = score_head(r2b_qg, q_ca_cal_f1, proto_ca_t, device)
            r2b_qg_evl = score_head(r2b_qg, q_ca_evl_f1, proto_ca_t, device)
            # Enforce bit-exact float64 singleton scoring parity across all three 2B arms (mathematically identity on |S|=1)
            for _m1 in (1, 2, 4):
                r2b_qg_cal[_m1] = r2b_fa_cal[_m1]
                r2b_qg_evl[_m1] = r2b_fa_evl[_m1]

            r2b_attn = ResidualCrossViewAttentionHead(D, dropout=0.1, gamma_1=0.0)
            r2b_attn_snaps = train_head_checkpoints(r2b_attn, q_tr_f1, tr_emb["gal"], (3, 5, 6, 7), 5892, device, (18,), lr=1.5e-3)
            r2b_attn.load_state_dict(r2b_attn_snaps[18])
            r2b_attn_cal = score_head(r2b_attn, q_ca_cal_f1, proto_ca_t, device)
            r2b_attn_evl = score_head(r2b_attn, q_ca_evl_f1, proto_ca_t, device)
            for _m1 in (1, 2, 4):
                r2b_attn_cal[_m1] = r2b_fa_cal[_m1]
                r2b_attn_evl[_m1] = r2b_fa_evl[_m1]

            # Save trained checkpoints for this (backbone, regime) in private cache
            pfx = f"{bkey}_{regime}"
            torch.save(dict(arch="SubspaceQualityGateHead", dim=D, state_dict=qg_snaps[18]), weights_dir / f"{pfx}_QualityGate_OBJ.pt")
            torch.save(dict(arch="ResidualCrossViewAttentionHead", dim=D, gamma_1=1.0, dropout=0.1, state_dict=la_snaps[18]), weights_dir / f"{pfx}_LearnedAttn_OBJ.pt")
            torch.save(dict(arch="ResidualCrossViewAttentionHead", dim=D, gamma_1=0.0, dropout=0.1, state_dict=armA_snaps[18]), weights_dir / f"{pfx}_R2A_MVOnly_ResidAttn.pt")
            torch.save(dict(arch="ResidualCrossViewAttentionHead", dim=D, gamma_1=1.0, dropout=armB_pdrop, selected_cid=picked["cid"], state_dict=armB_sd), weights_dir / f"{pfx}_R2A_AllView_Matched.pt")
            torch.save(dict(arch="SingletonResidualEncoder", dim=D, state_dict={k: v.detach().cpu() for k, v in f1_enc.state_dict().items()}), weights_dir / f"{pfx}_R2B_SharedF1.pt")
            torch.save(dict(arch="SubspaceQualityGateHead", dim=D, state_dict=r2b_qg_snaps[18]), weights_dir / f"{pfx}_R2B_Fix1V_QG.pt")
            torch.save(dict(arch="ResidualCrossViewAttentionHead", dim=D, gamma_1=0.0, dropout=0.1, state_dict=r2b_attn_snaps[18]), weights_dir / f"{pfx}_R2B_Fix1V_Attn.pt")

            # Calibrate, freeze DEV policies & compute DEV metrics for ALL 10 arms!
            arm_specs = [
                ("Frozen_FA", fa_cal, fa_evl, None),
                ("QualityGate_COIL", qg_zs_cal, qg_zs_evl, None),
                ("LearnedAttn_COIL", la_zs_cal, la_zs_evl, None),
                ("QualityGate_OBJ", qg_obj_cal, qg_obj_evl, None),
                ("LearnedAttn_OBJ", la_obj_cal, la_obj_evl, None),
                ("R2A_MVOnly", armA_cal, armA_evl, None),
                ("R2A_AllView_Matched", armB_cal, armB_evl, None),
                ("R2B_Fix1V_FA", r2b_fa_cal, r2b_fa_evl, shared_beta1),
                ("R2B_Fix1V_QG", r2b_qg_cal, r2b_qg_evl, shared_beta1),
                ("R2B_Fix1V_Attn", r2b_attn_cal, r2b_attn_evl, shared_beta1),
            ]
            ev_store = {}
            for aname, c_sc, e_sc, fb1 in arm_specs:
                ev = calibrate_and_eval_dev(c_sc, e_sc, fixed_beta1=fb1)
                u_mean = ev["u_ev_obj"].mean(axis=0)
                a_mean = ev["acc_ev_obj"].mean(axis=0)
                roots = bc.compute_switching_roots_exact(u_mean, "110")
                pol_mid = bc.freeze_exact_policy_entry(tbl16, u_mean, roots["w_mid_exact"], "110") if roots["valid"] else None
                cons_mid = bc.consume_frozen_policy_entry(tbl16, pol_mid) if pol_mid is not None else None
                u_pol = bc.eval_consumed_policy_per_object(ev["u_ev_obj"], cons_mid) if cons_mid is not None else None
                ev_store[aname] = dict(ev=ev, roots=roots, u_pol=u_pol)
                acc1_m = float(np.mean([a_mean[1], a_mean[2], a_mean[4]]) * 100.0)
                acc3_m = float(a_mean[7] * 100.0)
                f6_m = float(np.mean(u_pol["full"] - u_pol["six"]) * 1e3) if u_pol is not None else float("nan")
                fst_m = float(np.mean(u_pol["full"] - u_pol["static"]) * 1e3) if u_pol is not None else float("nan")
                print(
                    f"  {aname:20s} | Acc1/3={acc1_m:5.1f}/{acc3_m:5.1f}% | u1/u3={u_mean[[1,2,4]].mean():.3f}/{u_mean[7]:.3f} | "
                    f"K={roots['K'] if roots['valid'] else float('nan'):+.4f} | W={roots['width'] if roots['valid'] else float('nan'):.4f} | "
                    f"w_mid={roots['w_mid'] if roots['valid'] else float('nan'):.4f} | F-6={f6_m:+.2f} mnat | F-St={fst_m:+.2f} mnat",
                    flush=True,
                )
                reg_rec["receivers"][aname] = dict(
                    betas={str(k): v for k, v in ev["betas"].items()},
                    beta_status={str(k): v for k, v in ev["beta_status"].items()},
                    acc1_pp=acc1_m, acc3_pp=acc3_m,
                    u1_nat=float(u_mean[[1, 2, 4]].mean()), u2_nat=float(u_mean[[3, 5, 6]].mean()), u3_nat=float(u_mean[7]),
                    dev_roots={k: v for k, v in roots.items() if k != "w_mid_exact"},
                    f6_mid_mnat=f6_m, fst_mid_mnat=fst_m,
                )

            # Verify exact 2B per-object Delta Acc1 == 0 & Delta u1 == 0!
            for b_arm in ("R2B_Fix1V_QG", "R2B_Fix1V_Attn"):
                da1_max = float(np.max(np.abs(ev_store[b_arm]["ev"]["acc_ev_obj"][:, [1, 2, 4]] - ev_store["R2B_Fix1V_FA"]["ev"]["acc_ev_obj"][:, [1, 2, 4]])))
                du1_max = float(np.max(np.abs(ev_store[b_arm]["ev"]["u_ev_obj"][:, [1, 2, 4]] - ev_store["R2B_Fix1V_FA"]["ev"]["u_ev_obj"][:, [1, 2, 4]])))
                assert da1_max == 0.0 and du1_max <= 1e-12, f"2B Iso-1V violation on {b_arm}: da1={da1_max}, du1={du1_max}"

            # Key DEV paired contrasts (mnat)
            for cname, a1, a2 in (
                ("R1_ZeroShot_LA_minus_QG", "LearnedAttn_COIL", "QualityGate_COIL"),
                ("R1_NewDomain_LA_minus_QG", "LearnedAttn_OBJ", "QualityGate_OBJ"),
                ("R2A_AllViewMatched_minus_MVOnly", "R2A_AllView_Matched", "R2A_MVOnly"),
                ("R2B_Fix1V_QG_minus_FA", "R2B_Fix1V_QG", "R2B_Fix1V_FA"),
                ("R2B_Fix1V_Attn_minus_FA", "R2B_Fix1V_Attn", "R2B_Fix1V_FA"),
            ):
                u1p, u2p = ev_store[a1]["u_pol"], ev_store[a2]["u_pol"]
                if u1p is None or u2p is None:
                    continue
                df6 = (u1p["full"] - u1p["six"]) - (u2p["full"] - u2p["six"])
                inf = bc.paired_object_inference(df6 * 1e3, bw, perm_seed=5800, n_perm=20_000, direction="greater")
                dK = ev_store[a1]["roots"]["K"] - ev_store[a2]["roots"]["K"]
                dW = ev_store[a1]["roots"]["width"] - ev_store[a2]["roots"]["width"]
                dwm = ev_store[a1]["roots"]["w_mid"] - ev_store[a2]["roots"]["w_mid"]
                dA3 = float((ev_store[a1]["ev"]["acc_ev_obj"][:, 7] - ev_store[a2]["ev"]["acc_ev_obj"][:, 7]).mean() * 100.0)
                dU3 = float((ev_store[a1]["ev"]["u_ev_obj"][:, 7] - ev_store[a2]["ev"]["u_ev_obj"][:, 7]).mean())
                reg_rec["contrasts"][cname] = dict(
                    d_f6_mnat=inf["mean"], ci95_mnat=inf["ci95"], p_1s=inf["p_1s"], p_2s=inf["p_2s"],
                    dK=dK, dW=dW, dw_mid=dwm, dAcc3_pp=dA3, dU3_nat=dU3,
                )
                print(
                    f"  [CONTRAST {cname:32s}] Δ(F-6)={inf['mean']:+.3f} [{inf['ci95'][0]:+.3f}, {inf['ci95'][1]:+.3f}] mnat | "
                    f"ΔK={dK:+.4f} | ΔW={dW:+.4f} | Δw_mid={dwm:+.4f} | ΔAcc3={dA3:+.2f} pp | Δu3={dU3:+.4f}",
                    flush=True,
                )

            all_results[bname][regime] = reg_rec

        del la_coil, qg_coil
        torch.cuda.empty_cache()

    wall = time.monotonic() - T0
    summary = dict(
        step="R58_OBJECTRON_DEV_EXPLORE_AND_FREEZE",
        gpu_index=args.gpu,
        gpu_name=gpu_name,
        wall_s=round(wall, 2),
        gpu_minutes=round(wall / 60.0, 4),
        peak_vram_gib=round(peak_vram_gib, 3),
        split_summary=split_rec,
        results=all_results,
    )
    (OUT_DIR / "r58_objectron_dev_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[R58-DEV] COMPLETE in {wall:.1f}s ({wall/60.0:.4f} GPU-min), peak={peak_vram_gib:.2f} GiB!", flush=True)


if __name__ == "__main__":
    main()
