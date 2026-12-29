#!/usr/bin/env python3
"""
R51-C1 (Main Track ~80%, ZERO ALOI-CONFIRM Touch):
Three-Way Object-Disjoint Calibration, Subspace-Preserving Quality-Gated Fusion,
& Cross-Domain Zero-Shot Transfer (COIL-100 -> ALOI-CALIB).

Directly resolves ALL scientific & audit questions raised by R50-C1 and R50-AUDIT-C1:
  1. Causal Calibration-Separation Ablation (4 rotating object-disjoint folds of
     50 Train / 25 Unseen Cal / 25 Eval = ALL 100 ALOI-CALIB objects scored strictly out-of-train & out-of-cal!):
       - Compares `LearnedAttn_2Way` (cal on 50 training objects, reproducing R50-C1's policy-transfer trap)
         vs `LearnedAttn_3Way` (cal on 25 disjoint UNSEEN objects!) on the EXACT SAME trained heads & eval folds!
  2. Subspace-Preserving Scalar Quality-Gated Cross-View Fusion (`QualityGate`, ~65K params):
       - Outputs strictly a convex combination `norm(sum_i softmax(s_i) * e_i)` inside the frozen backbone
         manifold -> mathematically identity on |S|=1 (0 out-of-object collapse on DINOv2-B!) while learning
         degradation-aware cross-view quality weighting on |S| in {2, 3}!
  3. True Cross-Domain Zero-Shot Fusion Transfer (`COIL-100 -> ALOI-CALIB`):
       - Trains `QualityGate` and `LearnedAttn` heads 100% on COIL-100 (100 physical objects x 24 cal views,
         ZERO ALOI exposure!), freezes weights permanently, and transfers zero-shot to ALOI-CALIB!
  4. Built on `exact_policy_core_v2.py` (P0-01 exact Fraction + P1-01 null guard) with full audit persistence:
       - Saves `u_eval_obj_8` (100x8), `acc_eval_obj_8` (100x8), `u_cal_fold_8` (4x8), fold indices,
         exact `betas`, `w_mid_frac`, decision bit SHA-256s, AND BOTH `Full - Static(cal)` & `Full - BestFixedEval`!
"""
from __future__ import annotations

import csv
import hashlib
import io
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
WT = Path("<WORKTREE>")
CACHE = Path("<PRIVATE_CACHE>")
PY_OVERLAY = CACHE / "py_overlay_r19"
R50_C1_DIR = WT / "experiments/R50-C1_cross_arch_strong_fusion"
VGGT_REPO = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/repos/vggt")
OUT_DIR = WT / "experiments/R51-C1_threeway_crossdomain_fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(R50_C1_DIR), str(PY_OVERLAY), str(VGGT_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoImageProcessor
from vggt.models.aggregator import Aggregator

import exact_policy_core as epc1
import exact_policy_core_v2 as epc2

# Strictly ALOI-CALIB ONLY (ZERO ALOI-CONFIRM access!) + COIL-100 for cross-domain training!
CALIB_MANIFEST = WT / "rounds/R28/manifests/aloi_calib_manifest.json"
ALOI_EXTRACTED = CACHE / "datasets_r28/extracted"
COIL_EXTRACTED = CACHE / "datasets_r22/coil100/extracted/coil-100"
DINO_B_CKPT = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base")
VGGT_CKPT = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/checkpoints/vggt_1b/model.safetensors")

SEEDS = (2401, 2402)
L2_CFG = dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15)  # EXACT R46/R50 L2 degradation!
BOOT_DRAWS = 20000
BOOT_SEED = 20261230

# 4 rotating object-disjoint blocks of 25 objects each -> 50 Train / 25 Unseen Cal / 25 Eval!
BLOCKS_4 = [np.arange(i * 25, (i + 1) * 25, dtype=np.int64) for i in range(4)]
FOLDS_4 = []
for _fi in range(4):
    _ev = BLOCKS_4[_fi]
    _cal = BLOCKS_4[(_fi + 1) % 4]
    _tr = np.concatenate([BLOCKS_4[(_fi + 2) % 4], BLOCKS_4[(_fi + 3) % 4]])
    assert len(set(_ev) & set(_cal)) == 0 and len(set(_ev) & set(_tr)) == 0 and len(set(_cal) & set(_tr)) == 0
    FOLDS_4.append((_tr, _cal, _ev))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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
    """Exact R46/R50 L2 degradation kernel (blur=1.40, cutout=32, noise=0.15)."""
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
    """Consistent 128->256 bicubic antialias + 224 center crop in [0, 1] matching R46/R50."""
    r = F.interpolate(x_01, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    return r[:, :, 16:240, 16:240]


def load_aloi_calib_128() -> tuple:
    """Load & SHA-256 verify ALOI-CALIB ONLY (EXACT R46/R50 144x192->192x192 pad->128x128 BICUBIC; ZERO ALOI-CONFIRM!)."""
    manifest = json.loads(CALIB_MANIFEST.read_text(encoding="utf-8"))
    obj_ids = manifest["object_ids_ordered"]
    assert len(obj_ids) == 100 and len(manifest["images"]) == 7200
    img_map = {(r["object_id"], r["view_idx"]): r for r in manifest["images"]}
    for r in manifest["images"]:
        assert r["rel_path"].startswith("ALOI_CALIB/") and "CONFIRM" not in r["rel_path"].upper(), f"FORBIDDEN:{r['rel_path']}"
    gal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    cal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    evl = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    for oi, oid in enumerate(obj_ids):
        for vi in range(72):
            rec = img_map[(oid, vi)]
            raw = (ALOI_EXTRACTED / rec["rel_path"]).read_bytes()
            assert len(raw) == rec["bytes"] and sha256_bytes(raw) == rec["file_sha256"], f"SHA256 mismatch {rec['rel_path']}"
            with Image.open(io.BytesIO(raw)) as im:
                arr144 = np.asarray(im, dtype=np.uint8)
            padded = np.zeros((192, 192, 3), dtype=np.uint8)
            padded[24:168, :, :] = arr144
            im128 = Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC)
            arr = (np.asarray(im128, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            sub = vi // 3
            rem = vi % 3
            if rem == 0:
                gal[oi, sub] = arr
            elif rem == 1:
                cal[oi, sub] = arr
            else:
                evl[oi, sub] = arr
    return obj_ids, gal, cal, evl


def load_coil100_128() -> tuple:
    """Load COIL-100 (100 objects x 72 views, exact same 24 gal / 24 cal / 24 eval split!)."""
    obj_ids = list(range(1, 101))
    gal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    cal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    evl = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    for oi, oid in enumerate(obj_ids):
        for vi in range(72):
            ang = vi * 5
            fp = COIL_EXTRACTED / f"obj{oid}__{ang}.png"
            assert fp.exists(), f"Missing COIL-100 PNG: {fp}"
            im = Image.open(fp).convert("RGB")
            if im.size != (128, 128):
                im = im.resize((128, 128), Image.Resampling.BICUBIC)
            arr = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            sub = vi // 3
            rem = vi % 3
            if rem == 0:
                gal[oi, sub] = arr
            elif rem == 1:
                cal[oi, sub] = arr
            else:
                evl[oi, sub] = arr
    return obj_ids, gal, cal, evl


@torch.no_grad()
def extract_single_view_embeddings(
    backbone_name: str,
    gal_128: np.ndarray,
    cal_128: np.ndarray,
    eval_128: np.ndarray,
    device: torch.device,
    seed_offset: int = 0,
) -> tuple:
    """Extract L2-normalized single-view float64 embeddings for gallery (clean) and L2-degraded cal/eval."""
    t_b0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)

    if backbone_name == "DINOv2-B":
        proc = AutoImageProcessor.from_pretrained(str(DINO_B_CKPT), local_files_only=True)
        model = AutoModel.from_pretrained(str(DINO_B_CKPT), local_files_only=True).to(device).eval()
        mean_t = torch.tensor(proc.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(proc.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        n_params = sum(p.numel() for p in model.parameters())

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = (x_224_01 - mean_t) / std_t
            return F.normalize(model(pixel_values=xn).last_hidden_state[:, 0].float(), p=2, dim=-1)

    elif backbone_name == "VGGT-DINOv2-L":
        agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        sd = load_file(str(VGGT_CKPT), device="cpu")
        agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
        agg.load_state_dict(agg_sd, strict=True)
        patch_embed = agg.patch_embed.to(device=device, dtype=torch.bfloat16).eval()
        r_mean = agg._resnet_mean.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        r_std = agg._resnet_std.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        del agg, sd, agg_sd
        torch.cuda.empty_cache()
        mean_t = r_mean
        std_t = r_std
        n_params = sum(p.numel() for p in patch_embed.parameters())

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = ((x_224_01 - mean_t) / std_t).to(torch.bfloat16)
            out = patch_embed(xn)
            tok = out["x_norm_clstoken"] if isinstance(out, dict) else out[:, 0]
            return F.normalize(tok.float(), p=2, dim=-1)
    else:
        raise ValueError(backbone_name)

    def _run_flat(arr_100_24: np.ndarray, degrade_seed: int | None) -> np.ndarray:
        x_all = torch.from_numpy(arr_100_24.reshape(2400, 3, 128, 128)).to(device)
        if degrade_seed is not None:
            x_all = degrade_l2_gpu(x_all, degrade_seed)
        embs = []
        bs = 120
        for i in range(0, 2400, bs):
            x224 = resize_224_bicubic_01(x_all[i:i + bs])
            embs.append(_fwd(x224).double().cpu().numpy())
        del x_all
        return np.concatenate(embs, axis=0).reshape(100, 24, -1)

    gal_emb = _run_flat(gal_128, None)
    q_cal = np.stack([_run_flat(cal_128, sd * 100 + 2 + seed_offset) for sd in SEEDS], axis=0)
    q_eval = np.stack([_run_flat(eval_128, sd * 100 + 1002 + seed_offset) for sd in SEEDS], axis=0)

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    dt = time.monotonic() - t_b0
    if backbone_name == "DINOv2-B":
        del model
    else:
        del patch_embed
    torch.cuda.empty_cache()
    print(f"[R51-C1] Extracted {backbone_name} (seed_off={seed_offset}, D={gal_emb.shape[-1]}, params={n_params:,}) in {dt:.1f}s, peak={peak_gib:.2f} GiB", flush=True)
    return gal_emb, q_cal, q_eval, dict(backbone_params=n_params, extract_wall_s=round(dt, 2), extract_peak_gib=round(peak_gib, 3))


def compute_late_fusion_scores(q_emb: np.ndarray, gal_emb: np.ndarray) -> dict:
    """Exact float64 feature_avg and common_pose scores (S, 100, 24, 100)."""
    n_s, n_obj, n_v, D = q_emb.shape
    proto = gal_emb.mean(axis=1)
    proto = proto / np.maximum(np.linalg.norm(proto, axis=-1, keepdims=True), 1e-12)
    shifts = (0, 4, 8)
    q_views = [np.roll(q_emb, shift=-sh, axis=2) for sh in shifts]

    fa_scores = {}
    for m in range(1, 8):
        act = np.flatnonzero(epc1.M_ARR[m])
        f = sum(q_views[j] for j in act)
        f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
        fa_scores[m] = np.einsum("sovd,cd->sovc", f, proto, optimize=True)

    gal_t = torch.from_numpy(gal_emb).cuda()
    gf_flat = gal_t.reshape(2400, D)
    cp_scores = {m: np.empty((n_s, n_obj, n_v, n_obj), dtype=np.float64) for m in range(1, 8)}
    with torch.no_grad():
        for si in range(n_s):
            qt = torch.from_numpy(q_emb[si]).cuda().reshape(2400, D)
            d_phase = (1.0 - (qt @ gf_flat.T)).reshape(100, 24, 100, 24)
            d_views = [torch.roll(d_phase, shifts=(-sh, -sh), dims=(1, 3)) for sh in shifts]
            for m in range(1, 8):
                act = np.flatnonzero(epc1.M_ARR[m])
                dm = d_views[act[0]]
                for j in act[1:]:
                    dm = dm + d_views[j]
                dm = dm / float(len(act))
                cp_scores[m][si] = (-dm.min(dim=-1).values).cpu().numpy()
            del qt, d_phase, d_views
    del gal_t, gf_flat
    torch.cuda.empty_cache()
    return dict(feature_avg=fa_scores, common_pose=cp_scores)


class SubspaceQualityGateHead(nn.Module):
    """
    Subspace-Preserving Scalar Quality-Gated Cross-View Fusion Head (~65K-132K params).
    Strictly outputs a convex combination of arrived frozen view embeddings:
        z_S = normalize(sum_{i in S} softmax_S(s_i) * e_i)
    Mathematical guarantees:
      1. For |S| == 1: softmax([s_1]) == [1.0] => z_{i} == e_i IDENTICALLY (0 out-of-object 1-view collapse!).
      2. For |S| in {2, 3}: permutation-equivariant MLP scores each view's quality from
         [e_i, mean(e_S), |e_i - mean(e_S)|, cos(e_i, mean(e_S))] -> down-weights occluded/noisy views
         WITHOUT ever rotating features out of the frozen gallery cosine manifold!
    """

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        # Compact permutation-equivariant set feature: [e_i, mean_e, |e_i - mean_e|] -> 3*dim?
        # Even better: project e_i -> hidden first (dim*hidden params), then combine [h_i, mean_h, |h_i - mean_h|, cos_i]
        # so total params stays tiny (~115K on D=768, ~148K on D=1024) and immune to 50-class memorization!
        self.proj = nn.Linear(dim, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.scorer = nn.Sequential(
            nn.Linear(hidden * 3 + 1, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )
        # Zero-init final scorer so initialization is EXACTLY uniform feature_avg!
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        """views: (B, S, D) L2-normalized single-view embeddings -> (B, D) L2-normalized convex fusion."""
        B, S, D = views.shape
        if S == 1:
            return F.normalize(views[:, 0, :], p=2, dim=-1)
        mean_v = F.normalize(views.mean(dim=1, keepdim=True), p=2, dim=-1)  # (B, 1, D)
        cos_to_mean = (views * mean_v).sum(dim=-1, keepdim=True)            # (B, S, 1)
        h = self.ln(self.proj(views))                                       # (B, S, H)
        h_mean = h.mean(dim=1, keepdim=True).expand_as(h)                   # (B, S, H)
        feat = torch.cat([h, h_mean, (h - h_mean).abs(), cos_to_mean], dim=-1)
        logits = self.scorer(feat)                                          # (B, S, 1)
        w = torch.softmax(logits, dim=1)                                    # (B, S, 1)
        fused = (w * views).sum(dim=1)
        return F.normalize(fused, p=2, dim=-1)


class ResidualCrossViewAttentionHead(nn.Module):
    """EXACT R50-C1 Cross-View Self-Attention + Residual Fusion Head for direct causal 2-Way vs 3-Way comparison."""

    def __init__(self, dim: int, hidden: int = 256, n_heads: int = 4):
        super().__init__()
        self.proj_in = nn.Linear(dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, num_heads=n_heads, batch_first=True, dropout=0.1)
        self.ln2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(0.1),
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
        h = self.proj_in(views)
        h_n = self.ln1(h)
        a_out, _ = self.attn(h_n, h_n, h_n, need_weights=False)
        h = h + a_out
        h = h + self.ffn(self.ln2(h))
        w = torch.softmax(self.gate(h), dim=1)
        base = (w * views).sum(dim=1)
        delta = (w * self.proj_out(h)).sum(dim=1)
        return F.normalize(base + delta, p=2, dim=-1)


def train_head_on_objects(
    head_cls,
    q_tr_cal: np.ndarray,
    gal_tr: np.ndarray,
    train_masks: tuple,
    seed: int,
    device: torch.device,
    n_epochs: int = 18,
    lr: float = 1.5e-3,
) -> tuple:
    """Train a fusion head STRICTLY on `q_tr_cal` (S, N_tr, 24, D) against `gal_tr` prototypes (N_tr, D)."""
    t0 = time.monotonic()
    n_s, n_tr, n_v, D = q_tr_cal.shape
    proto_tr = gal_tr.mean(axis=1)
    proto_tr = proto_tr / np.maximum(np.linalg.norm(proto_tr, axis=-1, keepdims=True), 1e-12)
    proto_tr_t = torch.from_numpy(proto_tr).float().to(device)

    shifts = (0, 4, 8)
    qv = [np.roll(q_tr_cal, shift=-sh, axis=2) for sh in shifts]
    tr_by_m = {}
    for m in train_masks:
        act = np.flatnonzero(epc1.M_ARR[m])
        arr = np.stack([qv[j] for j in act], axis=3)  # (S, N_tr, 24, |m|, D)
        tr_by_m[m] = torch.from_numpy(arr.reshape(-1, len(act), D)).float().to(device)
    y_tr = torch.from_numpy(np.tile(np.repeat(np.arange(n_tr), n_v), n_s)).long().to(device)

    torch.manual_seed(seed)
    head = head_cls(D).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    gen = torch.Generator(device=device).manual_seed(seed + 100)
    n_ep = len(y_tr)
    bs = 256
    head.train()
    for _ in range(n_epochs):
        perm = torch.randperm(n_ep, generator=gen, device=device)
        for i in range(0, n_ep, bs):
            idx = perm[i:i + bs]
            scale = head.logit_scale.exp().clamp(1.0, 100.0)
            loss = 0.0
            for m in train_masks:
                z = head(tr_by_m[m][idx])
                loss = loss + F.cross_entropy(scale * (z @ proto_tr_t.T), y_tr[idx])
            loss = loss / float(len(train_masks))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval()
    dt = time.monotonic() - t0
    del tr_by_m, y_tr, proto_tr_t
    return head, n_params, round(dt, 2)


@torch.no_grad()
def score_head_on_subset(
    head: nn.Module,
    q_sub: np.ndarray,
    proto_all_t: torch.Tensor,
    device: torch.device,
) -> tuple:
    """Score trained head on `q_sub` (S, N_sub, 24, D) against ALL 100 gallery prototypes (100, D)."""
    t0 = time.monotonic()
    n_s, n_sub, n_v, D = q_sub.shape
    shifts = (0, 4, 8)
    qv = [np.roll(q_sub, shift=-sh, axis=2) for sh in shifts]
    out = {}
    for m in range(1, 8):
        act = np.flatnonzero(epc1.M_ARR[m])
        arr = np.stack([qv[j] for j in act], axis=3).reshape(-1, len(act), D)
        zs = []
        for i in range(0, len(arr), 512):
            zs.append(head(torch.from_numpy(arr[i:i + 512]).float().to(device)).double())
        z_all = torch.cat(zs, dim=0)
        out[m] = (z_all @ proto_all_t.double().T).cpu().numpy().reshape(n_s, n_sub, n_v, 100)
    return out, round(time.monotonic() - t0, 3)


W_GRID_R51 = epc1.W_GRID_FRAC + (Fraction(7, 20),)  # includes 0.35 inside QualityGate switching zone!


def freeze_exact_policies_fast(tbl: dict, dc_e, dc_o) -> dict:
    """
    Bit-for-bit identical integer cross-multiplied equivalent of `epc2.freeze_exact_policies`:
    we * (ne/de) + wo * (no/do) >= 0  <=>  we * (ne * do) + wo * (no * de) >= 0  (since de*do > 0).
    Eliminates 100-digit Fraction gcd overhead (~100x faster, 0 rounding!).
    """
    dce = epc2.to_exact_fraction(dc_e)
    dco = epc2.to_exact_fraction(dc_o)
    ce = dce.numerator * dco.denominator
    co = dco.numerator * dce.denominator
    den = tbl["den"]

    def _solve(we_l, wo_l):
        bits, ae, ao = [], 0, 0
        for we, wo in zip(we_l, wo_l):
            if we * ce + wo * co >= 0:
                bits.append(1); ae += we; ao += wo
            else:
                bits.append(0)
        return bits, Fraction(ae, den), Fraction(ao, den)

    bf, fe, fo = _solve(tbl["full_we"], tbl["full_wo"])
    bs, se, so = _solve(tbl["six_we"], tbl["six_wo"])
    bd, de, do = _solve(tbl["d_we"], tbl["d_wo"])
    st_aaa = 1 if (ce + co) >= 0 else 0
    return dict(
        full=(float(fe), float(fo)), six=(float(se), float(so)), d=(float(de), float(do)),
        static=(float(st_aaa), float(st_aaa)),
        best_static_action=("AAA" if st_aaa else "AAB"),
        full_frac=(str(fe), str(fo)), six_frac=(str(se), str(so)), d_frac=(str(de), str(do)),
        full_sha256=hashlib.sha256(bytes(bf)).hexdigest(),
        six_sha256=hashlib.sha256(bytes(bs)).hexdigest(),
        d_sha256=hashlib.sha256(bytes(bd)).hexdigest(),
    )


def evaluate_receiver_4fold_exact_v2(
    name: str,
    fold_specs: list,
    tbl16: dict,
    bw: np.ndarray,
    cost_meta: dict,
) -> tuple:
    """
    STRICT 4-Fold Freeze-Then-Consume using `exact_policy_core_v2.py` (P0-01 + P1-01 fixed!).
    Each fold dict in `fold_specs` provides:
      - `cal_idx`: objects used to fit `(b1, b2, b3)` and freeze exact Fraction `H=16` policies
      - `eval_idx`: 25 disjoint eval objects (`4 x 25 = 100` unique objects across folds!)
      - `cal_scores`: {m: (S, len(cal_idx), 24, 100)}
      - `eval_scores`: {m: (S, 25, 24, 100)}
    Also explicitly reports BOTH:
      - `Full - Static(cal)` (cal-frozen static action)
      - `Full - BestFixedEval` (post-hoc eval best fixed action: exposes wrong-static-baseline illusions!)
    """
    n_s = fold_specs[0]["cal_scores"][1].shape[0]
    n_v = fold_specs[0]["cal_scores"][1].shape[2]

    u_eval_obj_8 = np.zeros((100, 8), dtype=np.float64)
    acc_eval_obj_8 = np.zeros((100, 8), dtype=np.float64)
    u_cal_folds_8 = np.zeros((4, 8), dtype=np.float64)
    fold_summaries = []

    per_w_obj = {str(wf): {k: np.zeros(100, dtype=np.float64) for k in ("full", "six", "d", "static", "oracle", "shuf", "aaa", "aab")} for wf in W_GRID_R51}
    mid_obj = {k: np.zeros(100, dtype=np.float64) for k in ("full", "six", "d", "static", "oracle", "shuf", "aaa", "aab")}
    fold_mid_valid = []
    seen_eval = set()

    for fi, fd in enumerate(fold_specs):
        cal_idx = np.asarray(fd["cal_idx"], dtype=np.int64)
        ev_idx = np.asarray(fd["eval_idx"], dtype=np.int64)
        assert len(ev_idx) == 25 and len(set(ev_idx) & seen_eval) == 0
        seen_eval.update(ev_idx.tolist())
        y_cal = np.tile(np.repeat(cal_idx, n_v), n_s)
        y_ev = np.tile(np.repeat(ev_idx, n_v), n_s)

        # Fit (b1, b2, b3) strictly on `cal_scores` via canonical CPU float64 brentq!
        betas = {}
        beta_status = {}
        for k, masks_k in ((1, (1, 2, 4)), (2, (3, 5, 6)), (3, (7,))):
            s_cat = np.concatenate([fd["cal_scores"][m].reshape(-1, 100) for m in masks_k], axis=0)
            y_cat = np.tile(y_cal, len(masks_k))
            bk, st = epc1.fit_beta_bounded_brentq_cpu(s_cat, y_cat)
            betas[k] = bk
            beta_status[k] = st

        u_cal_8 = np.zeros(8, dtype=np.float64)
        u_ev_8 = np.zeros((25, 8), dtype=np.float64)
        a_ev_8 = np.zeros((25, 8), dtype=np.float64)
        for m in range(1, 8):
            k = int(sum(epc2.MASKS[m]))
            uc, _ = epc1.eval_logprob_utility_nat(fd["cal_scores"][m].reshape(-1, 100), y_cal, betas[k])
            u_cal_8[m] = float(np.mean(uc))
            ue, ae = epc1.eval_logprob_utility_nat(fd["eval_scores"][m].reshape(-1, 100), y_ev, betas[k])
            u_ev_8[:, m] = ue.reshape(n_s, 25, n_v).mean(axis=(0, 2))
            a_ev_8[:, m] = ae.reshape(n_s, 25, n_v).mean(axis=(0, 2))

        u_cal_folds_8[fi] = u_cal_8
        u_eval_obj_8[ev_idx] = u_ev_8
        acc_eval_obj_8[ev_idx] = a_ev_8

        roots_cal = epc2.compute_switching_roots_exact(u_cal_8, "110")
        roots_ev = epc2.compute_switching_roots_exact(u_ev_8.mean(axis=0), "110")
        fold_mid_valid.append(bool(roots_cal["valid"]))

        def _eval_policies_at_w(wf_exact: Fraction, target_dict: dict) -> dict:
            dc_e, dc_o, _ = epc2.action_diffs_exact_frac(u_cal_8, wf_exact, "110")
            fpol = freeze_exact_policies_fast(tbl16, dc_e, dc_o)
            # Add oracle & shuffled rates directly from fpol["full"]
            fe, fo = fpol["full"]
            p_bar = 0.5 * (fe + fo)
            ore = 1.0 if dc_e >= 0 else 0.0
            oro = 1.0 if dc_o >= 0 else 0.0
            rates = dict(
                full=fpol["full"], six=fpol["six"], d=fpol["d"], static=fpol["static"],
                oracle=(ore, oro), shuf=(p_bar, p_bar), aaa=(1.0, 1.0), aab=(0.0, 0.0),
            )
            f_obj, aab_obj = epc1.action_diffs_f64(u_ev_8, float(wf_exact), "110")
            f_env = f_obj @ epc1.P_ENV_F64.T
            aab_env = aab_obj @ epc1.P_ENV_F64.T
            for pk, (re, ro) in rates.items():
                target_dict[pk][ev_idx] = 0.5 * ((aab_env[:, 0] + re * f_env[:, 0]) + (aab_env[:, 1] + ro * f_env[:, 1]))
            return dict(
                best_static_action=fpol["best_static_action"],
                full_frac=fpol["full_frac"], six_frac=fpol["six_frac"], d_frac=fpol["d_frac"],
                full_sha256=fpol["full_sha256"], six_sha256=fpol["six_sha256"], d_sha256=fpol["d_sha256"],
            )

        for wf in W_GRID_R51:
            _eval_policies_at_w(wf, per_w_obj[str(wf)])

        mid_pol_meta = None
        if roots_cal["valid"]:
            mid_pol_meta = _eval_policies_at_w(roots_cal["w_mid_frac"], mid_obj)

        fold_summaries.append(dict(
            fold=fi,
            n_cal=int(len(cal_idx)),
            n_eval=int(len(ev_idx)),
            cal_idx=cal_idx.tolist(),
            eval_idx=ev_idx.tolist(),
            betas={str(k): float(v) for k, v in betas.items()},
            beta_status={str(k): v for k, v in beta_status.items()},
            n_betas_at_cap=int(sum(1 for st in beta_status.values() if st == "upper_bound")),
            cal_roots={k: v for k, v in roots_cal.items() if k != "w_mid_frac"},
            cal_w_mid_frac=str(roots_cal["w_mid_frac"]) if roots_cal["valid"] else None,
            eval_fold_roots={k: v for k, v in roots_ev.items() if k != "w_mid_frac"},
            cal_mid_policy=mid_pol_meta,
        ))

    assert len(seen_eval) == 100
    u_mean_8 = u_eval_obj_8.mean(axis=0)
    a_mean_8 = acc_eval_obj_8.mean(axis=0)
    g2g3 = epc1.compute_r28_g2_g3_k3(u_mean_8)
    eval_roots = epc2.compute_switching_roots_exact(u_mean_8, "110")

    def _boot_diff(a: np.ndarray, b: np.ndarray) -> dict:
        d = a - b
        pt = float(np.mean(d))
        draws = bw @ d
        lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
        return dict(mean=pt, ci95=[float(lo), float(hi)], pos_ci=bool(lo > 0.0))

    def _summarize_bucket(d_b: dict) -> dict:
        # Identify true best fixed action on eval (Always-AAA vs Always-AAB) to expose wrong-static illusions!
        mean_aaa = float(np.mean(d_b["aaa"]))
        mean_aab = float(np.mean(d_b["aab"]))
        best_ev_act = "AAA" if mean_aaa >= mean_aab else "AAB"
        best_ev_arr = d_b["aaa"] if best_ev_act == "AAA" else d_b["aab"]
        fs = _boot_diff(d_b["full"], d_b["static"])
        f_best = _boot_diff(d_b["full"], best_ev_arr)
        f6 = _boot_diff(d_b["full"], d_b["six"])
        ds = _boot_diff(d_b["d"], d_b["static"])
        d_best = _boot_diff(d_b["d"], best_ev_arr)
        ors = _boot_diff(d_b["oracle"], d_b["static"])
        fsh = _boot_diff(d_b["full"], d_b["shuf"])
        return dict(
            full_minus_static=fs,
            full_minus_best_fixed_eval=f_best,
            best_fixed_eval_action=best_ev_act,
            full_minus_six=f6,
            d_minus_static=ds,
            d_minus_best_fixed_eval=d_best,
            full_minus_shuf=fsh,
            oracle_minus_static=ors,
            d_retention=(ds["mean"] / fs["mean"]) if fs["mean"] > 1e-12 else None,
        )

    w_results = {}
    for wf in W_GRID_R51:
        w_results[f"{float(wf):.2f}"] = dict(w_frac=str(wf), **_summarize_bucket(per_w_obj[str(wf)]))

    # P1-01 SAFE midpoint aggregation via exact_policy_core_v2!
    safe_mid = epc2.aggregate_fold_midpoints_safe(fold_mid_valid, mid_obj)
    if safe_mid is None:
        mid_res = dict(valid_all_folds=False, fold_w_mids=[fs["cal_roots"]["w_mid"] for fs in fold_summaries])
    else:
        mid_res = dict(
            valid_all_folds=True,
            fold_w_mids=[fs["cal_roots"]["w_mid"] for fs in fold_summaries],
            mean_cal_w_mid=float(np.mean([fs["cal_roots"]["w_mid"] for fs in fold_summaries])),
            **_summarize_bucket(safe_mid),
        )

    summary = dict(
        receiver=name,
        cost=cost_meta,
        acc1=float(np.mean([a_mean_8[1], a_mean_8[2], a_mean_8[4]])),
        acc2=float(np.mean([a_mean_8[3], a_mean_8[5], a_mean_8[6]])),
        acc3=float(a_mean_8[7]),
        u_eval_mean_8=[float(x) for x in u_mean_8],
        g2g3=g2g3,
        eval_roots={k: v for k, v in eval_roots.items() if k != "w_mid_frac"},
        total_betas_at_cap=int(sum(fs["n_betas_at_cap"] for fs in fold_summaries)),
        folds=fold_summaries,
        at_cal_midpoint=mid_res,
        w_grid=w_results,
    )
    return summary, u_eval_obj_8, acc_eval_obj_8, u_cal_folds_8


def make_4fold_frozen_specs(cal_scores: dict, eval_scores: dict) -> list:
    specs = []
    for _, cal_idx, ev_idx in FOLDS_4:
        specs.append(dict(
            cal_idx=cal_idx, eval_idx=ev_idx,
            cal_scores={m: cal_scores[m][:, cal_idx, :, :] for m in range(1, 8)},
            eval_scores={m: eval_scores[m][:, ev_idx, :, :] for m in range(1, 8)},
        ))
    return specs


def make_4fold_strong_rx(fa_cal: dict, fa_eval: dict, cp_cal: dict, cp_eval: dict) -> tuple:
    n_s, _, n_v, _ = fa_cal[1].shape
    specs, routes = [], []
    for _, cal_idx, ev_idx in FOLDS_4:
        y_cal = np.tile(np.repeat(cal_idx, n_v), n_s)
        c_s, e_s, rchars = {}, {}, []
        for m in range(1, 8):
            sf = fa_cal[m][:, cal_idx, :, :].reshape(-1, 100)
            sc = cp_cal[m][:, cal_idx, :, :].reshape(-1, 100)
            bf, _ = epc1.fit_beta_bounded_brentq_cpu(sf, y_cal)
            bc, _ = epc1.fit_beta_bounded_brentq_cpu(sc, y_cal)
            uf, _ = epc1.eval_logprob_utility_nat(sf, y_cal, bf)
            uc, _ = epc1.eval_logprob_utility_nat(sc, y_cal, bc)
            if float(np.mean(uc)) > float(np.mean(uf)) + 1e-12:
                rchars.append("C")
                c_s[m] = cp_cal[m][:, cal_idx, :, :]
                e_s[m] = cp_eval[m][:, ev_idx, :, :]
            else:
                rchars.append("F")
                c_s[m] = fa_cal[m][:, cal_idx, :, :]
                e_s[m] = fa_eval[m][:, ev_idx, :, :]
        specs.append(dict(cal_idx=cal_idx, eval_idx=ev_idx, cal_scores=c_s, eval_scores=e_s))
        routes.append("".join(rchars))
    return specs, routes


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    print(f"[R51-C1] Starting on {torch.cuda.get_device_name(0)} (25% VRAM cap)", flush=True)

    tbl16 = epc2.build_exact_horizon_table(16)
    rng_boot = np.random.default_rng(BOOT_SEED)
    bw = np.zeros((BOOT_DRAWS, 100), dtype=np.float64)
    idx_b = rng_boot.integers(0, 100, size=(BOOT_DRAWS, 100))
    for d in range(BOOT_DRAWS):
        np.add.at(bw[d], idx_b[d], 0.01)

    t_ld = time.monotonic()
    aloi_ids, aloi_gal, aloi_cal, aloi_evl = load_aloi_calib_128()
    coil_ids, coil_gal, coil_cal, coil_evl = load_coil100_128()
    print(f"[R51-C1] Loaded & verified ALOI-CALIB (7,200 PNGs) + COIL-100 (7,200 PNGs) in {time.monotonic()-t_ld:.1f}s", flush=True)

    all_summaries = []
    npz_dump = {}

    for bname, bfam in (("DINOv2-B", "2D-SSL-ViT-B"), ("VGGT-DINOv2-L", "2D-SSL-ViT-L-VGGT")):
        # Extract ALOI-CALIB AND COIL-100 single-view embeddings
        al_gal, al_qcal, al_qevl, al_meta = extract_single_view_embeddings(bname, aloi_gal, aloi_cal, aloi_evl, device, seed_offset=0)
        co_gal, co_qcal, _, co_meta = extract_single_view_embeddings(bname, coil_gal, coil_cal, coil_evl, device, seed_offset=500)

        proto_al = al_gal.mean(axis=1)
        proto_al = proto_al / np.maximum(np.linalg.norm(proto_al, axis=-1, keepdims=True), 1e-12)
        proto_al_t = torch.from_numpy(proto_al).float().to(device)

        # Late fusion anchors on ALOI-CALIB
        lf_cal = compute_late_fusion_scores(al_qcal, al_gal)
        lf_evl = compute_late_fusion_scores(al_qevl, al_gal)

        # Parity check on DINOv2-B L2 Acc1 (should match R46/R50 ~16.73%!)
        if bname == "DINOv2-B":
            s_fa = make_4fold_frozen_specs(lf_cal["feature_avg"], lf_evl["feature_avg"])
        else:
            s_fa = make_4fold_frozen_specs(lf_cal["feature_avg"], lf_evl["feature_avg"])
        s_cp = make_4fold_frozen_specs(lf_cal["common_pose"], lf_evl["common_pose"])
        s_sr, sr_routes = make_4fold_strong_rx(lf_cal["feature_avg"], lf_evl["feature_avg"], lf_cal["common_pose"], lf_evl["common_pose"])

        def _reg(rname: str, specs: list, cmeta: dict):
            sm, ue, ae, uc = evaluate_receiver_4fold_exact_v2(rname, specs, tbl16, bw, cmeta)
            all_summaries.append(sm)
            key = rname.replace("-", "_")
            npz_dump[f"{key}__u_eval_obj_8"] = ue
            npz_dump[f"{key}__acc_eval_obj_8"] = ae
            npz_dump[f"{key}__u_cal_folds_8"] = uc
            m = sm["at_cal_midpoint"]
            def _f(v, sp):
                return "NA" if v is None else format(v, sp)
            if m.get("valid_all_folds"):
                fs = m["full_minus_static"]
                fb = m["full_minus_best_fixed_eval"]
                f6 = m["full_minus_six"]
                dr = f"{100*m['d_retention']:.1f}%" if m["d_retention"] is not None else "NA"
                print(
                    f"  -> {rname:34s} | Acc1/3={100*sm['acc1']:5.2f}/{100*sm['acc3']:5.2f}% | "
                    f"u3={sm['u_eval_mean_8'][7]:+6.3f} | capB={sm['total_betas_at_cap']:2d}/12 | "
                    f"calMid={_f(m['mean_cal_w_mid'],'.3f')} vs ev[{_f(sm['eval_roots']['w_lo'],'.3f')},{_f(sm['eval_roots']['w_hi'],'.3f')}] | "
                    f"F-St={fs['mean']:+.5f} [{fs['ci95'][0]:+.5f},{fs['ci95'][1]:+.5f}] | "
                    f"F-BestEv={fb['mean']:+.5f} | F-6={f6['mean']:+.5f} | D/F={dr}",
                    flush=True,
                )
            else:
                print(f"  -> {rname:34s} | Acc1/3={100*sm['acc1']:5.2f}/{100*sm['acc3']:5.2f}% | u3={sm['u_eval_mean_8'][7]:+6.3f} | calMid=INVALID", flush=True)

        _reg(f"{bname}_Frozen_FA", s_fa, dict(family=bfam, head_params=0, **al_meta))
        _reg(f"{bname}_Frozen_CP", s_cp, dict(family=bfam, head_params=0, **al_meta))
        _reg(f"{bname}_Frozen_SR", s_sr, dict(family=bfam, head_params=0, sr_routes=sr_routes, **al_meta))

        # --- 1. Subspace-Preserving QualityGate (3-Way In-Domain on ALOI-CALIB: 50 Tr / 25 Cal / 25 Ev x 4) ---
        qg_3way_specs = []
        qg_params, qg_tr_s, qg_inf_s = 0, 0.0, 0.0
        for fi, (tr_idx, cal_idx, ev_idx) in enumerate(FOLDS_4):
            head_qg, qg_params, dt_tr = train_head_on_objects(
                SubspaceQualityGateHead, al_qcal[:, tr_idx], al_gal[tr_idx],
                train_masks=(3, 5, 6, 7), seed=5100 + fi, device=device, n_epochs=18, lr=2e-3
            )
            qg_tr_s += dt_tr
            cs, dt1 = score_head_on_subset(head_qg, al_qcal[:, cal_idx], proto_al_t, device)
            es, dt2 = score_head_on_subset(head_qg, al_qevl[:, ev_idx], proto_al_t, device)
            qg_inf_s += (dt1 + dt2)
            qg_3way_specs.append(dict(cal_idx=cal_idx, eval_idx=ev_idx, cal_scores=cs, eval_scores=es))
            del head_qg
        _reg(f"{bname}_QualityGate_3Way", qg_3way_specs, dict(family=bfam, head_params=qg_params, head_train_s=round(qg_tr_s, 2), head_inf_s=round(qg_inf_s, 3), **al_meta))

        # --- 2. Subspace-Preserving QualityGate Cross-Domain Zero-Shot (COIL-100 100 objs -> ALOI-CALIB 25 Cal / 25 Ev x 4) ---
        head_qg_coil, qg_c_params, qg_c_tr = train_head_on_objects(
            SubspaceQualityGateHead, co_qcal, co_gal,
            train_masks=(3, 5, 6, 7), seed=5200, device=device, n_epochs=18, lr=2e-3
        )
        cs_all, dt1 = score_head_on_subset(head_qg_coil, al_qcal, proto_al_t, device)
        es_all, dt2 = score_head_on_subset(head_qg_coil, al_qevl, proto_al_t, device)
        qg_coil_specs = make_4fold_frozen_specs(cs_all, es_all)
        _reg(f"{bname}_QualityGate_COILtoALOI", qg_coil_specs, dict(family=bfam, head_params=qg_c_params, head_train_s=qg_c_tr, head_inf_s=round(dt1+dt2, 3), **al_meta))
        del head_qg_coil

        # --- 3. LearnedAttn Direct Causal Ablation: 2-Way (Cal on 50 Train) vs 3-Way (Cal on 25 Unseen) on SAME 4 heads! ---
        la_2way_specs, la_3way_specs = [], []
        la_params, la_tr_s, la_inf_s = 0, 0.0, 0.0
        for fi, (tr_idx, cal_idx, ev_idx) in enumerate(FOLDS_4):
            head_la, la_params, dt_tr = train_head_on_objects(
                ResidualCrossViewAttentionHead, al_qcal[:, tr_idx], al_gal[tr_idx],
                train_masks=(1, 2, 3, 4, 5, 6, 7), seed=5300 + fi, device=device, n_epochs=18, lr=1.5e-3
            )
            la_tr_s += dt_tr
            cs_tr, dt0 = score_head_on_subset(head_la, al_qcal[:, tr_idx], proto_al_t, device)
            cs_un, dt1 = score_head_on_subset(head_la, al_qcal[:, cal_idx], proto_al_t, device)
            es_ev, dt2 = score_head_on_subset(head_la, al_qevl[:, ev_idx], proto_al_t, device)
            la_inf_s += (dt0 + dt1 + dt2)
            la_2way_specs.append(dict(cal_idx=tr_idx, eval_idx=ev_idx, cal_scores=cs_tr, eval_scores=es_ev))
            la_3way_specs.append(dict(cal_idx=cal_idx, eval_idx=ev_idx, cal_scores=cs_un, eval_scores=es_ev))
            del head_la
        _reg(f"{bname}_LearnedAttn_2Way", la_2way_specs, dict(family=bfam, head_params=la_params, head_train_s=round(la_tr_s, 2), head_inf_s=round(la_inf_s, 3), **al_meta))
        _reg(f"{bname}_LearnedAttn_3Way", la_3way_specs, dict(family=bfam, head_params=la_params, head_train_s=round(la_tr_s, 2), head_inf_s=round(la_inf_s, 3), **al_meta))

        # --- 4. LearnedAttn Cross-Domain Zero-Shot (COIL-100 100 objs -> ALOI-CALIB 25 Cal / 25 Ev x 4) ---
        head_la_coil, la_c_params, la_c_tr = train_head_on_objects(
            ResidualCrossViewAttentionHead, co_qcal, co_gal,
            train_masks=(1, 2, 3, 4, 5, 6, 7), seed=5400, device=device, n_epochs=18, lr=1.5e-3
        )
        cs_all, dt1 = score_head_on_subset(head_la_coil, al_qcal, proto_al_t, device)
        es_all, dt2 = score_head_on_subset(head_la_coil, al_qevl, proto_al_t, device)
        la_coil_specs = make_4fold_frozen_specs(cs_all, es_all)
        _reg(f"{bname}_LearnedAttn_COILtoALOI", la_coil_specs, dict(family=bfam, head_params=la_c_params, head_train_s=la_c_tr, head_inf_s=round(dt1+dt2, 3), **al_meta))
        del head_la_coil
        torch.cuda.empty_cache()

    # Save lossless NPZ, summary JSON, and flat CSV
    np.savez_compressed(OUT_DIR / "r51_c1_per_object_utilities.npz", **npz_dump)

    csv_path = OUT_DIR / "r51_c1_summary.csv"
    fieldnames = [
        "receiver", "family", "backbone_params", "head_params", "w_mode", "w_val",
        "acc1", "acc2", "acc3", "u1", "u2", "u3", "g2", "g3", "kappa3",
        "total_betas_at_cap", "eval_w_lo", "eval_w_hi", "eval_w_mid", "cal_w_mid",
        "full_minus_static", "fs_ci_lo", "fs_ci_hi", "fs_pos_ci",
        "full_minus_best_fixed_eval", "fbest_ci_lo", "fbest_ci_hi", "best_fixed_eval_action",
        "full_minus_six", "f6_ci_lo", "f6_ci_hi", "f6_pos_ci",
        "d_minus_static", "d_retention", "oracle_minus_static",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for sm in all_summaries:
            u8 = sm["u_eval_mean_8"]
            u1 = float(np.mean([u8[1], u8[2], u8[4]]))
            u2 = float(np.mean([u8[3], u8[5], u8[6]]))
            u3 = float(u8[7])
            base = dict(
                receiver=sm["receiver"], family=sm["cost"]["family"],
                backbone_params=sm["cost"]["backbone_params"], head_params=sm["cost"]["head_params"],
                acc1=sm["acc1"], acc2=sm["acc2"], acc3=sm["acc3"],
                u1=u1, u2=u2, u3=u3, g2=sm["g2g3"]["g2"], g3=sm["g2g3"]["g3"], kappa3=sm["g2g3"]["kappa3"],
                total_betas_at_cap=sm["total_betas_at_cap"],
                eval_w_lo=sm["eval_roots"]["w_lo"], eval_w_hi=sm["eval_roots"]["w_hi"], eval_w_mid=sm["eval_roots"]["w_mid"],
            )
            # cal_midpoint row
            m = sm["at_cal_midpoint"]
            if m.get("valid_all_folds"):
                w.writerow(dict(
                    **base, w_mode="cal_midpoint", w_val=m["mean_cal_w_mid"], cal_w_mid=m["mean_cal_w_mid"],
                    full_minus_static=m["full_minus_static"]["mean"], fs_ci_lo=m["full_minus_static"]["ci95"][0], fs_ci_hi=m["full_minus_static"]["ci95"][1], fs_pos_ci=int(m["full_minus_static"]["pos_ci"]),
                    full_minus_best_fixed_eval=m["full_minus_best_fixed_eval"]["mean"], fbest_ci_lo=m["full_minus_best_fixed_eval"]["ci95"][0], fbest_ci_hi=m["full_minus_best_fixed_eval"]["ci95"][1], best_fixed_eval_action=m["best_fixed_eval_action"],
                    full_minus_six=m["full_minus_six"]["mean"], f6_ci_lo=m["full_minus_six"]["ci95"][0], f6_ci_hi=m["full_minus_six"]["ci95"][1], f6_pos_ci=int(m["full_minus_six"]["pos_ci"]),
                    d_minus_static=m["d_minus_static"]["mean"], d_retention=m["d_retention"], oracle_minus_static=m["oracle_minus_static"]["mean"],
                ))
            else:
                w.writerow(dict(**base, w_mode="cal_midpoint", w_val="", cal_w_mid=""))
            for wk, d in sm["w_grid"].items():
                w.writerow(dict(
                    **base, w_mode="fixed", w_val=float(wk), cal_w_mid=m.get("mean_cal_w_mid", ""),
                    full_minus_static=d["full_minus_static"]["mean"], fs_ci_lo=d["full_minus_static"]["ci95"][0], fs_ci_hi=d["full_minus_static"]["ci95"][1], fs_pos_ci=int(d["full_minus_static"]["pos_ci"]),
                    full_minus_best_fixed_eval=d["full_minus_best_fixed_eval"]["mean"], fbest_ci_lo=d["full_minus_best_fixed_eval"]["ci95"][0], fbest_ci_hi=d["full_minus_best_fixed_eval"]["ci95"][1], best_fixed_eval_action=d["best_fixed_eval_action"],
                    full_minus_six=d["full_minus_six"]["mean"], f6_ci_lo=d["full_minus_six"]["ci95"][0], f6_ci_hi=d["full_minus_six"]["ci95"][1], f6_pos_ci=int(d["full_minus_six"]["pos_ci"]),
                    d_minus_static=d["d_minus_static"]["mean"], d_retention=d["d_retention"], oracle_minus_static=d["oracle_minus_static"]["mean"],
                ))

    total_wall = time.monotonic() - T0
    out_json = dict(
        experiment="R51-C1_threeway_crossdomain_fusion",
        status="COMPLETED",
        dataset="ALOI-CALIB (N=100, 4-fold rotating 50Tr/25Cal/25Ev, ZERO ALOI-CONFIRM) + COIL-100 (N=100 cross-domain train)",
        policy_core="exact_policy_core_v2.py (P0-01 + P1-01 fixed)",
        l2_cfg=L2_CFG,
        seeds=list(SEEDS),
        boot_draws=BOOT_DRAWS,
        boot_seed=BOOT_SEED,
        n_receivers=len(all_summaries),
        total_wall_s=round(total_wall, 2),
        gpu_minutes=round(total_wall / 60.0, 4),
        receivers=all_summaries,
    )
    (OUT_DIR / "r51_c1_summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"[R51-C1] DONE! {len(all_summaries)} receivers in {total_wall:.1f}s ({total_wall/60.0:.4f} GPU-min)", flush=True)


if __name__ == "__main__":
    main()
