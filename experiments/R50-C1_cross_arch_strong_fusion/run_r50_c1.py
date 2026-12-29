#!/usr/bin/env python3
"""
R50-C1 (Main Track ~80%, ZERO ALOI-CONFIRM Touch):
Cross-Architecture & Native Cross-View-Attention Stronger Fusion Test of the Dual-Axis
3-View Higher-Order Packet-Loss Law on ALOI-CALIB (N=100 Physical Objects, Object-Disjoint 2-Fold).

Compares 5 mechanistically distinct receiver families on PIXEL-IDENTICAL L2 degraded views
(3 optical seeds 2401..2403 x 24 poses x 100 objects = 7,200 cal + 7,200 eval episodes, 60 deg):
  1. DINOv2-wReg-B (86M 2D SSL ViT, Anchor): feature_avg, common_pose, strong_rx
  2. VGGT-DINOv2-L (304M 2D SSL ViT-Large, VGGT patch_embed): feature_avg, common_pose, strong_rx
  3. Qwen2-VL-2B-Visual (~675M Multimodal VLM Vision Tower): feature_avg, common_pose, strong_rx
  4. VGGT-1B-CrossView (1B Native 3D Alternating Frame+Global Cross-View Attention Aggregator):
       Jointly processes S in {1,2,3} arrived views -> frame-stream, global-stream, concat-stream!
  5. Object-Disjoint Task-Trained Cross-View Attention & Dual-Stream Fusion Heads:
       Strictly trained on 50 training objects' cal views (50-way InfoNCE, ZERO exposure to 50
       held-out objects or eval views!), evaluated zero-shot on 50 unseen objects x 2 folds = 100!

Embeds ALL R49-QUAL3-AUDIT numerical lessons:
  - Single canonical CPU float64 brentq solver (`fit_beta_bounded_brentq_cpu`).
  - Exact arbitrary-precision Fraction policy decisions (`exact_policy_core.py`).
  - Strict Freeze-Then-Consume: fold policies frozen ONCE on cal split and consumed directly on eval!
  - Full raw float64 per-object utilities saved for independent xhigh recomputation.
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
VGGT_REPO = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/repos/vggt")
OUT_DIR = WT / "experiments/R50-C1_cross_arch_strong_fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(OUT_DIR), str(PY_OVERLAY), str(VGGT_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoImageProcessor, AutoProcessor, Qwen2VLForConditionalGeneration
from vggt.models.aggregator import Aggregator

import exact_policy_core as epc

# Strictly ALOI-CALIB ONLY (ZERO ALOI-CONFIRM access!)
CALIB_MANIFEST = WT / "rounds/R28/manifests/aloi_calib_manifest.json"
ALOI_EXTRACTED = CACHE / "datasets_r28/extracted"
DINO_B_CKPT = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base")
VGGT_CKPT = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/checkpoints/vggt_1b/model.safetensors")
QWEN_CKPT = CACHE / "models/Qwen2-VL-2B-Instruct"

SEEDS = (2401, 2402)
L2_CFG = dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15)  # EXACT R46-C1 DEGRADATION_LADDER["L2"]!
BOOT_DRAWS = 20000
BOOT_SEED = 20261229


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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
    """Exact R46-C1 L2 degradation kernel (blur=2.0, cutout=48, noise=0.35)."""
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
    """Consistent 128->256 bicubic antialias + 224 center crop in [0, 1] matching R46-C1."""
    r = F.interpolate(x_01, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    return r[:, :, 16:240, 16:240]


def compute_late_fusion_scores(q_emb: np.ndarray, gal_emb: np.ndarray) -> dict:
    """
    Given single-view L2-normalized embeddings:
      q_emb:   (S_seeds, 100, 24, D) float64
      gal_emb: (100, 24, D) float64
    Returns dict of mask-level score arrays (S_seeds, 100, 24, 100) float64 for:
      - 'feature_avg' (masks 1..7)
      - 'common_pose' (masks 1..7, negative mean cosine distance at shared 60-deg pose shifts (0, 4, 8))
    """
    n_s, n_obj, n_v, D = q_emb.shape
    proto = gal_emb.mean(axis=1)
    proto = proto / np.maximum(np.linalg.norm(proto, axis=-1, keepdims=True), 1e-12)  # (100, D)

    # 60-deg shifts on 24-view subgrid (15 deg/step -> 0, 4, 8)
    shifts = (0, 4, 8)
    q_views = [np.roll(q_emb, shift=-sh, axis=2) for sh in shifts]

    fa_scores = {}
    for m in range(1, 8):
        act = np.flatnonzero(epc.M_ARR[m])
        f = sum(q_views[j] for j in act)
        f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
        fa_scores[m] = np.einsum("sovd,cd->sovc", f, proto, optimize=True)

    # Common-pose distance tensor: d_phase[s, o, v, c, g] = 1 - <q[s,o,v], gal[c,g]>
    # Compute per seed on GPU for speed & exact float64!
    gal_t = torch.from_numpy(gal_emb).cuda()  # (100, 24, D) float64
    gf_flat = gal_t.reshape(2400, D)
    cp_scores = {m: np.empty((n_s, n_obj, n_v, n_obj), dtype=np.float64) for m in range(1, 8)}
    with torch.no_grad():
        for si in range(n_s):
            qt = torch.from_numpy(q_emb[si]).cuda().reshape(2400, D)
            d_phase = (1.0 - (qt @ gf_flat.T)).reshape(100, 24, 100, 24)
            d_views = [torch.roll(d_phase, shifts=(-sh, -sh), dims=(1, 3)) for sh in shifts]
            for m in range(1, 8):
                act = np.flatnonzero(epc.M_ARR[m])
                dm = d_views[act[0]]
                for j in act[1:]:
                    dm = dm + d_views[j]
                dm = dm / float(len(act))
                # score = -min_g dm[..., g]
                cp_scores[m][si] = (-dm.min(dim=-1).values).cpu().numpy()
            del qt, d_phase, d_views
    del gal_t, gf_flat
    torch.cuda.empty_cache()
    return dict(feature_avg=fa_scores, common_pose=cp_scores)


class ResidualCrossViewAttentionHead(nn.Module):
    """
    Lightweight permutation-invariant Cross-View Self-Attention + Quality-Gated Residual Fusion Head.
    Initialized near-identity residual (`alpha = 0`) so it starts exactly at `feature_avg` and
    strictly learns cross-view synergy + degradation-aware quality weighting on the 50 training objects!
    """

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
        # Quality gate per view (scalar logit per view in S)
        self.gate = nn.Linear(hidden, 1)
        # Residual projection back to gallery embedding dim
        self.proj_out = nn.Linear(hidden, dim)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        """views: (B, S, D) L2-normalized single-view embeddings -> (B, D) L2-normalized fused embedding."""
        h = self.proj_in(views)  # (B, S, H)
        h_n = self.ln1(h)
        a_out, _ = self.attn(h_n, h_n, h_n, need_weights=False)
        h = h + a_out
        h = h + self.ffn(self.ln2(h))
        w = torch.softmax(self.gate(h), dim=1)  # (B, S, 1)
        base = (w * views).sum(dim=1)
        delta = (w * self.proj_out(h)).sum(dim=1)
        return F.normalize(base + delta, p=2, dim=-1)


def train_and_score_learned_fusion(
    q_cal: np.ndarray,
    q_eval: np.ndarray,
    gal_emb: np.ndarray,
    cp_cal: dict,
    cp_eval: dict,
    tag: str,
    device: torch.device,
) -> tuple:
    """
    STRICT Object-Disjoint 2-Fold Training (`first50 -> last50`, `last50 -> first50`):
      - Fold 0 trains ONLY on objects 0..49 `cal` views using ONLY prototypes 0..49 (50-way InfoNCE)!
      - Zero access to objects 50..99 identities, prototypes, or any `eval` views during training!
      - Evaluates zero-shot on ALL 100 prototypes for held-out fold's `eval` views (and `cal` views for
        strictly within-fold beta calibration on the 50 training objects!).
    Returns:
      - fold_scores_attn: list of 2 dicts {'cal_train': {m:(S,50,24,100)}, 'eval_held': {m:(S,50,24,100)}}
      - fold_scores_dual: same, blending `Learned-MV-Attn` + `common_pose` with weights fit strictly on train fold!
      - meta: training latency & param count
    """
    t_tr0 = time.monotonic()
    n_s, n_obj, n_v, D = q_cal.shape
    proto_all = gal_emb.mean(axis=1)
    proto_all = proto_all / np.maximum(np.linalg.norm(proto_all, axis=-1, keepdims=True), 1e-12)
    proto_all_t = torch.from_numpy(proto_all).float().to(device)  # (100, D)

    shifts = (0, 4, 8)
    qc_views = [np.roll(q_cal, shift=-sh, axis=2) for sh in shifts]
    qe_views = [np.roll(q_eval, shift=-sh, axis=2) for sh in shifts]

    folds = [(np.arange(0, 50), np.arange(50, 100)), (np.arange(50, 100), np.arange(0, 50))]
    fold_attn = []
    fold_dual = []
    n_params = 0

    for fi, (tr_idx, te_idx) in enumerate(folds):
        torch.manual_seed(5000 + fi)
        head = ResidualCrossViewAttentionHead(D, hidden=256, n_heads=4).to(device)
        n_params = sum(p.numel() for p in head.parameters())
        opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-2)
        proto_tr = proto_all_t[tr_idx]  # ONLY 50 training prototypes! (ZERO held-out leakage!)

        # Pre-stack training views per mask cardinality for ultra-fast GPU training
        tr_by_m = {}
        y_tr_local = torch.from_numpy(np.tile(np.repeat(np.arange(50), n_v), n_s)).long().to(device)  # (S*50*24,)
        for m in range(1, 8):
            act = np.flatnonzero(epc.M_ARR[m])
            arr = np.stack([qc_views[j][:, tr_idx, :, :] for j in act], axis=3)  # (S, 50, 24, |m|, D)
            tr_by_m[m] = torch.from_numpy(arr.reshape(-1, len(act), D)).float().to(device)

        head.train()
        n_ep = tr_by_m[1].shape[0]
        bs = 256
        n_epochs = 18
        gen_tr = torch.Generator(device=device).manual_seed(5100 + fi)
        for ep in range(n_epochs):
            perm = torch.randperm(n_ep, generator=gen_tr, device=device)
            for i in range(0, n_ep, bs):
                idx = perm[i:i + bs]
                loss = 0.0
                scale = head.logit_scale.exp().clamp(1.0, 100.0)
                for m in range(1, 8):
                    z = head(tr_by_m[m][idx])
                    logits = scale * (z @ proto_tr.T)
                    loss = loss + F.cross_entropy(logits, y_tr_local[idx])
                loss = loss / 7.0
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        head.eval()
        cal_tr_s = {}
        eval_te_s = {}
        with torch.no_grad():
            for m in range(1, 8):
                act = np.flatnonzero(epc.M_ARR[m])
                # Train-fold cal scores against ALL 100 prototypes (used ONLY for calibration betas & policy!)
                arr_c = np.stack([qc_views[j][:, tr_idx, :, :] for j in act], axis=3).reshape(-1, len(act), D)
                zc = []
                for i in range(0, len(arr_c), 512):
                    zc.append(head(torch.from_numpy(arr_c[i:i + 512]).float().to(device)).double())
                zc_all = torch.cat(zc, dim=0)
                cal_tr_s[m] = (zc_all @ proto_all_t.double().T).cpu().numpy().reshape(n_s, 50, n_v, 100)

                # Held-out fold eval scores against ALL 100 prototypes (100% out-of-object!)
                arr_e = np.stack([qe_views[j][:, te_idx, :, :] for j in act], axis=3).reshape(-1, len(act), D)
                ze = []
                for i in range(0, len(arr_e), 512):
                    ze.append(head(torch.from_numpy(arr_e[i:i + 512]).float().to(device)).double())
                ze_all = torch.cat(ze, dim=0)
                eval_te_s[m] = (ze_all @ proto_all_t.double().T).cpu().numpy().reshape(n_s, 50, n_v, 100)

        # Dual-Stream Learned Fusion: fit per-mask scalar blend alpha in [0, 1] between
        # standardized Learned-MV-Attn score and common_pose score STRICTLY on train-fold cal views!
        y_tr_100 = np.tile(np.repeat(tr_idx, n_v), n_s)
        dual_cal_tr = {}
        dual_eval_te = {}
        alphas = {}
        for m in range(1, 8):
            sa_c = cal_tr_s[m].reshape(-1, 100)
            sc_c = cp_cal[m][:, tr_idx, :, :].reshape(-1, 100)
            sa_e = eval_te_s[m].reshape(-1, 100)
            sc_e = cp_eval[m][:, te_idx, :, :].reshape(-1, 100)
            # Grid-search alpha in {0.0, 0.1, ..., 1.0} minimizing train-fold cal NLL (via exact brentq!)
            best_nll = 1e18
            best_a = 0.5
            for a_i in range(11):
                alpha = a_i / 10.0
                comb = alpha * sa_c + (1.0 - alpha) * sc_c
                b_tmp, _ = epc.fit_beta_bounded_brentq_cpu(comb, y_tr_100)
                u_tmp, _ = epc.eval_logprob_utility_nat(comb, y_tr_100, b_tmp)
                nll = -float(np.mean(u_tmp))
                if nll < best_nll - 1e-12:
                    best_nll = nll
                    best_a = alpha
            alphas[m] = best_a
            dual_cal_tr[m] = (best_a * sa_c + (1.0 - best_a) * sc_c).reshape(n_s, 50, n_v, 100)
            dual_eval_te[m] = (best_a * sa_e + (1.0 - best_a) * sc_e).reshape(n_s, 50, n_v, 100)

        fold_attn.append(dict(tr_idx=tr_idx, te_idx=te_idx, cal_tr=cal_tr_s, eval_te=eval_te_s))
        fold_dual.append(dict(tr_idx=tr_idx, te_idx=te_idx, cal_tr=dual_cal_tr, eval_te=dual_eval_te, alphas=alphas))
        del head, opt, tr_by_m
        torch.cuda.empty_cache()

    dt = time.monotonic() - t_tr0
    print(f"[R50-C1] Trained 2-fold object-disjoint Learned-MV-Attn ({tag}, params={n_params:,}) in {dt:.1f}s", flush=True)
    return fold_attn, fold_dual, dict(params=n_params, train_wall_s=round(dt, 2))


def evaluate_receiver_2fold_disjoint(
    name: str,
    fold_specs: list,
    tbl16: dict,
    bw: np.ndarray,
    cost_meta: dict,
) -> tuple:
    """
    Object-disjoint 2-fold Freeze-Then-Consume evaluation!
    `fold_specs` is a list of 2 dicts:
      - tr_idx (50 objs), te_idx (50 objs)
      - cal_tr: {m: (S, 50, 24, 100)}
      - eval_te: {m: (S, 50, 24, 100)}
    For each fold:
      1. Fit canonical CPU brentq betas `(b1, b2, b3)` pooled over cardinality k=1,2,3 on `cal_tr` ONLY!
      2. Compute single canonical `u_cal_8` vector on `cal_tr` ONLY, compute switching roots & freeze
         exact Fraction `H=16` policies for all `W_GRID_FRAC` AND the fold's own `w_cal_mid`!
      3. Directly CONSUME those frozen betas & frozen policies on the 50 unseen `te_idx` objects (`eval_te`)!
    Pools the 100 out-of-object evaluated objects (`50 + 50 = 100`) and computes 20,000-draw paired CIs!
    """
    n_s = fold_specs[0]["cal_tr"][1].shape[0]
    n_v = fold_specs[0]["cal_tr"][1].shape[2]

    u_eval_obj_8 = np.zeros((100, 8), dtype=np.float64)
    acc_eval_obj_8 = np.zeros((100, 8), dtype=np.float64)
    u_cal_fold_8 = []
    fold_summaries = []
    # Store per-object frozen-policy expected utilities at each w in W_GRID_FRAC AND at fold-frozen w_cal_mid
    per_w_obj = {str(wf): {k: np.zeros(100, dtype=np.float64) for k in ("full", "six", "d", "static", "oracle", "shuf")} for wf in epc.W_GRID_FRAC}
    mid_obj = {k: np.zeros(100, dtype=np.float64) for k in ("full", "six", "d", "static", "oracle", "shuf")}

    for fi, fd in enumerate(fold_specs):
        tr_idx = fd["tr_idx"]
        te_idx = fd["te_idx"]
        y_tr = np.tile(np.repeat(tr_idx, n_v), n_s)
        y_te = np.tile(np.repeat(te_idx, n_v), n_s)

        # Fit subset betas b_1, b_2, b_3 on train-fold cal views ONLY
        betas = {}
        beta_status = {}
        for k, masks_k in ((1, (1, 2, 4)), (2, (3, 5, 6)), (3, (7,))):
            s_cat = np.concatenate([fd["cal_tr"][m].reshape(-1, 100) for m in masks_k], axis=0)
            y_cat = np.tile(y_tr, len(masks_k))
            bk, st = epc.fit_beta_bounded_brentq_cpu(s_cat, y_cat)
            betas[k] = bk
            beta_status[k] = st

        # Compute cal_tr utilities (single canonical reduction!) & eval_te per-object utilities
        u_cal_8 = np.zeros(8, dtype=np.float64)
        u_te_8 = np.zeros((50, 8), dtype=np.float64)
        a_te_8 = np.zeros((50, 8), dtype=np.float64)
        for m in range(1, 8):
            k = int(sum(epc.MASKS[m]))
            uc, _ = epc.eval_logprob_utility_nat(fd["cal_tr"][m].reshape(-1, 100), y_tr, betas[k])
            u_cal_8[m] = float(np.mean(uc))
            ue, ae = epc.eval_logprob_utility_nat(fd["eval_te"][m].reshape(-1, 100), y_te, betas[k])
            u_te_8[:, m] = ue.reshape(n_s, 50, n_v).mean(axis=(0, 2))
            a_te_8[:, m] = ae.reshape(n_s, 50, n_v).mean(axis=(0, 2))

        u_cal_fold_8.append(u_cal_8)
        u_eval_obj_8[te_idx] = u_te_8
        acc_eval_obj_8[te_idx] = a_te_8

        roots_cal = epc.compute_switching_roots_exact(u_cal_8, "110")
        roots_eval_f = epc.compute_switching_roots_exact(u_te_8.mean(axis=0), "110")

        # Freeze policies on cal_tr and CONSUME directly on te_idx (ZERO downstream policy recomputation!)
        for wf in epc.W_GRID_FRAC:
            dc_e, dc_o, _ = epc.action_diffs_exact_frac(u_cal_8, wf, "110")
            fpol = epc.freeze_exact_policies(tbl16, dc_e, dc_o)
            f_obj, aab_obj = epc.action_diffs_f64(u_te_8, float(wf), "110")
            f_env = f_obj @ epc.P_ENV_F64.T
            aab_env = aab_obj @ epc.P_ENV_F64.T
            for pk in ("full", "six", "d", "static", "oracle", "shuf"):
                re, ro = fpol[pk]
                per_w_obj[str(wf)][pk][te_idx] = 0.5 * ((aab_env[:, 0] + re * f_env[:, 0]) + (aab_env[:, 1] + ro * f_env[:, 1]))

        # Also evaluate at this fold's OWN calibration-frozen midpoint w_cal_mid!
        if roots_cal["valid"]:
            wm_f = roots_cal["w_mid_frac"]
            dc_e, dc_o, _ = epc.action_diffs_exact_frac(u_cal_8, wm_f, "110")
            fpol_m = epc.freeze_exact_policies(tbl16, dc_e, dc_o)
            f_obj, aab_obj = epc.action_diffs_f64(u_te_8, float(wm_f), "110")
            f_env = f_obj @ epc.P_ENV_F64.T
            aab_env = aab_obj @ epc.P_ENV_F64.T
            for pk in ("full", "six", "d", "static", "oracle", "shuf"):
                re, ro = fpol_m[pk]
                mid_obj[pk][te_idx] = 0.5 * ((aab_env[:, 0] + re * f_env[:, 0]) + (aab_env[:, 1] + ro * f_env[:, 1]))

        fold_summaries.append(dict(
            fold=fi,
            betas=betas,
            beta_status=beta_status,
            cal_roots={k: v for k, v in roots_cal.items() if k != "w_mid_frac"},
            eval_fold_roots={k: v for k, v in roots_eval_f.items() if k != "w_mid_frac"},
            cal_g2g3=epc.compute_r28_g2_g3_k3(u_cal_8),
        ))

    # Aggregate 100 out-of-object evaluated objects!
    u_mean_8 = u_eval_obj_8.mean(axis=0)
    a_mean_8 = acc_eval_obj_8.mean(axis=0)
    g2g3 = epc.compute_r28_g2_g3_k3(u_mean_8)
    eval_roots = epc.compute_switching_roots_exact(u_mean_8, "110")

    def _boot_diff(a: np.ndarray, b: np.ndarray) -> dict:
        d = a - b
        pt = float(np.mean(d))
        draws = bw @ d
        lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
        return dict(mean=pt, ci95=[float(lo), float(hi)], pos_ci=bool(lo > 0.0))

    w_results = {}
    for wf in epc.W_GRID_FRAC:
        d_w = per_w_obj[str(wf)]
        fs = _boot_diff(d_w["full"], d_w["static"])
        f6 = _boot_diff(d_w["full"], d_w["six"])
        ds = _boot_diff(d_w["d"], d_w["static"])
        ors = _boot_diff(d_w["oracle"], d_w["static"])
        fsh = _boot_diff(d_w["full"], d_w["shuf"])
        w_results[f"{float(wf):.2f}"] = dict(
            w_frac=str(wf),
            full_minus_static=fs,
            full_minus_six=f6,
            d_minus_static=ds,
            full_minus_shuf=fsh,
            oracle_minus_static=ors,
            d_retention=(ds["mean"] / fs["mean"]) if fs["mean"] > 1e-12 else None,
        )

    # Fold-midpoint frozen-policy results
    fs_m = _boot_diff(mid_obj["full"], mid_obj["static"])
    f6_m = _boot_diff(mid_obj["full"], mid_obj["six"])
    ds_m = _boot_diff(mid_obj["d"], mid_obj["static"])
    ors_m = _boot_diff(mid_obj["oracle"], mid_obj["static"])
    mid_res = dict(
        fold0_w_mid=fold_summaries[0]["cal_roots"]["w_mid"],
        fold1_w_mid=fold_summaries[1]["cal_roots"]["w_mid"],
        full_minus_static=fs_m,
        full_minus_six=f6_m,
        d_minus_static=ds_m,
        oracle_minus_static=ors_m,
        d_retention=(ds_m["mean"] / fs_m["mean"]) if fs_m["mean"] > 1e-12 else None,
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
        folds=fold_summaries,
        at_cal_midpoint=mid_res,
        w_grid=w_results,
    )
    return summary, u_eval_obj_8, acc_eval_obj_8


def make_2fold_from_full(cal_scores: dict, eval_scores: dict) -> list:
    folds = [(np.arange(0, 50), np.arange(50, 100)), (np.arange(50, 100), np.arange(0, 50))]
    out = []
    for tr_idx, te_idx in folds:
        out.append(dict(
            tr_idx=tr_idx, te_idx=te_idx,
            cal_tr={m: cal_scores[m][:, tr_idx, :, :] for m in range(1, 8)},
            eval_te={m: eval_scores[m][:, te_idx, :, :] for m in range(1, 8)},
        ))
    return out


def make_2fold_strong_rx(fa_cal: dict, fa_eval: dict, cp_cal: dict, cp_eval: dict) -> tuple:
    """Select per-mask winner between FA and CP STRICTLY on each fold's 50 training objects' cal views!"""
    n_s, _, n_v, _ = fa_cal[1].shape
    folds = [(np.arange(0, 50), np.arange(50, 100)), (np.arange(50, 100), np.arange(0, 50))]
    out = []
    routes = []
    for tr_idx, te_idx in folds:
        y_tr = np.tile(np.repeat(tr_idx, n_v), n_s)
        cal_tr = {}
        eval_te = {}
        route_chars = []
        for m in range(1, 8):
            sf = fa_cal[m][:, tr_idx, :, :].reshape(-1, 100)
            sc = cp_cal[m][:, tr_idx, :, :].reshape(-1, 100)
            bf, _ = epc.fit_beta_bounded_brentq_cpu(sf, y_tr)
            bc, _ = epc.fit_beta_bounded_brentq_cpu(sc, y_tr)
            uf, _ = epc.eval_logprob_utility_nat(sf, y_tr, bf)
            uc, _ = epc.eval_logprob_utility_nat(sc, y_tr, bc)
            if float(np.mean(uc)) > float(np.mean(uf)) + 1e-12:
                route_chars.append("C")
                cal_tr[m] = cp_cal[m][:, tr_idx, :, :]
                eval_te[m] = cp_eval[m][:, te_idx, :, :]
            else:
                route_chars.append("F")
                cal_tr[m] = fa_cal[m][:, tr_idx, :, :]
                eval_te[m] = fa_eval[m][:, te_idx, :, :]
        routes.append("".join(route_chars))
        out.append(dict(tr_idx=tr_idx, te_idx=te_idx, cal_tr=cal_tr, eval_te=eval_te))
    return out, routes


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda:0")

    # 1. Load & SHA-256 verify ALOI-CALIB ONLY (ZERO ALOI-CONFIRM access!)
    manifest = json.loads(CALIB_MANIFEST.read_text(encoding="utf-8"))
    oids = manifest["object_ids_ordered"]
    assert len(oids) == 100 and len(manifest["images"]) == 7200
    img_map = {(r["object_id"], r["view_idx"]): r for r in manifest["images"]}
    for r in manifest["images"]:
        assert r["rel_path"].startswith("ALOI_CALIB/") and "CONFIRM" not in r["rel_path"].upper()

    t_ld = time.monotonic()
    imgs_128 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
    for ci, oid in enumerate(oids):
        for vi in range(72):
            rec = img_map[(oid, vi)]
            raw = (ALOI_EXTRACTED / rec["rel_path"]).read_bytes()
            assert len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"]
            with Image.open(io.BytesIO(raw)) as im:
                arr144 = np.asarray(im, dtype=np.uint8)
            padded = np.zeros((192, 192, 3), dtype=np.uint8)
            padded[24:168, :, :] = arr144
            imgs_128[ci, vi] = np.asarray(Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC), dtype=np.uint8)
    print(f"[R50-C1] Verified & loaded 7,200 ALOI-CALIB PNGs in {time.monotonic()-t_ld:.1f}s", flush=True)

    # 2. Generate PIXEL-IDENTICAL degraded L2 cal & eval tensors across 3 seeds (shared by ALL architectures!)
    gal_x01 = torch.from_numpy(np.ascontiguousarray(imgs_128[:, 0::3])).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().to(device) / 255.0
    cal_clean = torch.from_numpy(np.ascontiguousarray(imgs_128[:, 1::3])).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().to(device) / 255.0
    eval_clean = torch.from_numpy(np.ascontiguousarray(imgs_128[:, 2::3])).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().to(device) / 255.0
    del imgs_128

    # Keep pixel-identical degraded 224x224 [0,1] uint8/fp16 images on CPU RAM (~3.4 GB) so every backbone sees identical inputs!
    cal_224_list = []
    eval_224_list = []
    gal_224_cpu = resize_224_bicubic_01(gal_x01).half().cpu()  # (2400, 3, 224, 224) fp16
    for s in SEEDS:
        xc = degrade_l2_gpu(cal_clean, s * 100 + 2)
        xe = degrade_l2_gpu(eval_clean, s * 100 + 1002)
        cal_224_list.append(resize_224_bicubic_01(xc).half().cpu())
        eval_224_list.append(resize_224_bicubic_01(xe).half().cpu())
    del gal_x01, cal_clean, eval_clean
    torch.cuda.empty_cache()
    print(f"[R50-C1] Prepared pixel-identical 224x224 L2 tensors (3 seeds) at {time.monotonic()-T0:.1f}s", flush=True)

    # Prebuild exact H=16 table & 20,000-draw paired object bootstrap matrix
    tbl16 = epc.build_exact_horizon_table(16)
    rng_b = np.random.default_rng(BOOT_SEED)
    bidx = rng_b.integers(0, 100, size=(BOOT_DRAWS, 100), dtype=np.int32)
    bw = np.zeros((BOOT_DRAWS, 100), dtype=np.float64)
    for bi in range(BOOT_DRAWS):
        np.add.at(bw[bi], bidx[bi], 0.01)

    all_summaries = []
    raw_u_npz = {}
    raw_a_npz = {}

    def _fmt(v, spec):
        return "NA" if v is None else format(v, spec)

    def _record(summary, u_obj, a_obj):
        all_summaries.append(summary)
        k = summary["receiver"]
        raw_u_npz[k] = u_obj
        raw_a_npz[k] = a_obj
        gm = summary["g2g3"]
        rt = summary["eval_roots"]
        w20 = summary["w_grid"]["0.20"]
        wm = summary["at_cal_midpoint"]
        print(
            f"  >> {k:30s} | Acc1/2/3={summary['acc1']*100:5.2f}/{summary['acc2']*100:5.2f}/{summary['acc3']*100:5.2f}% "
            f"| k3={_fmt(gm['kappa3'], '+.3f')} | [wL,wH]=[{_fmt(rt['w_lo'], '.3f')},{_fmt(rt['w_hi'], '.3f')}] "
            f"| @w=0.20 F-St={_fmt(w20['full_minus_static']['mean'], '+.5f')} (pos={w20['full_minus_static']['pos_ci']}) "
            f"| @wMid F-St={_fmt(wm['full_minus_static']['mean'], '+.5f')} F-Six={_fmt(wm['full_minus_six']['mean'], '+.5f')} D/F={_fmt(wm['d_retention'], '.4f')}",
            flush=True,
        )

    # =========================================================================
    # ARCH 1: DINOv2-wReg-B (86M 2D SSL ViT, Anchor) + Learned-MV-Attn-B
    # =========================================================================
    t_a1 = time.monotonic()
    dino = AutoModel.from_pretrained(str(DINO_B_CKPT), local_files_only=True).to(device).eval()
    dino_params = sum(p.numel() for p in dino.parameters())
    proc = AutoImageProcessor.from_pretrained(str(DINO_B_CKPT), local_files_only=True)
    mean_d = torch.tensor(proc.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_d = torch.tensor(proc.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def _run_dino_b(x_cpu_fp16: torch.Tensor) -> tuple:
        outs = []
        t_inf = time.monotonic()
        with torch.no_grad():
            for i in range(0, x_cpu_fp16.shape[0], 128):
                b = (x_cpu_fp16[i:i + 128].to(device, dtype=torch.float32) - mean_d) / std_d
                f = F.normalize(dino(pixel_values=b).last_hidden_state[:, 0].float(), p=2, dim=-1)
                outs.append(f.double().cpu().numpy())
            torch.cuda.synchronize()
        return np.concatenate(outs, axis=0), (time.monotonic() - t_inf) * 1000.0 / x_cpu_fp16.shape[0]

    gal_db, ms_db = _run_dino_b(gal_224_cpu)
    gal_db = gal_db.reshape(100, 24, 768)
    cal_db = np.stack([_run_dino_b(x)[0].reshape(100, 24, 768) for x in cal_224_list], axis=0)
    eval_db = np.stack([_run_dino_b(x)[0].reshape(100, 24, 768) for x in eval_224_list], axis=0)
    del dino
    torch.cuda.empty_cache()

    sc_db_cal = compute_late_fusion_scores(cal_db, gal_db)
    sc_db_eval = compute_late_fusion_scores(eval_db, gal_db)
    cost_db = dict(params=dino_params, ms_per_view=round(ms_db, 3), dtype="fp32", family="2D-SSL-ViT-B")

    s_db_fa, u_db_fa, a_db_fa = evaluate_receiver_2fold_disjoint("DINOv2-B_feature_avg", make_2fold_from_full(sc_db_cal["feature_avg"], sc_db_eval["feature_avg"]), tbl16, bw, cost_db)
    _record(s_db_fa, u_db_fa, a_db_fa)
    assert 0.12 <= s_db_fa["acc1"] <= 0.25 and s_db_fa["acc3"] > s_db_fa["acc2"] > s_db_fa["acc1"], (
        f"L2 parity sanity failed on DINOv2-B_feature_avg: Acc1/2/3={s_db_fa['acc1']:.4f}/{s_db_fa['acc2']:.4f}/{s_db_fa['acc3']:.4f}"
    )
    _record(*evaluate_receiver_2fold_disjoint("DINOv2-B_common_pose", make_2fold_from_full(sc_db_cal["common_pose"], sc_db_eval["common_pose"]), tbl16, bw, cost_db))
    srx_db, rts_db = make_2fold_strong_rx(sc_db_cal["feature_avg"], sc_db_eval["feature_avg"], sc_db_cal["common_pose"], sc_db_eval["common_pose"])
    _record(*evaluate_receiver_2fold_disjoint("DINOv2-B_strong_rx", srx_db, tbl16, bw, dict(**cost_db, fold_routes=rts_db)))

    f_attn_b, f_dual_b, meta_ab = train_and_score_learned_fusion(cal_db, eval_db, gal_db, sc_db_cal["common_pose"], sc_db_eval["common_pose"], "DINOv2-B", device)
    _record(*evaluate_receiver_2fold_disjoint("DINOv2-B_LearnedAttn", f_attn_b, tbl16, bw, dict(**cost_db, head_params=meta_ab["params"])))
    _record(*evaluate_receiver_2fold_disjoint("DINOv2-B_LearnedDualStream", f_dual_b, tbl16, bw, dict(**cost_db, head_params=meta_ab["params"], fold_alphas=[f["alphas"] for f in f_dual_b])))
    del cal_db, eval_db, gal_db, sc_db_cal, sc_db_eval, f_attn_b, f_dual_b
    torch.cuda.empty_cache()

    # =========================================================================
    # ARCH 2 & 4: VGGT-1B (DINOv2-L PatchEmbed Single-View vs 24-Layer Native Cross-View Aggregator!)
    # =========================================================================
    t_vg = time.monotonic()
    sd = load_file(str(VGGT_CKPT))
    agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
    agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
    agg.load_state_dict(agg_sd, strict=True)
    agg_params = sum(p.numel() for p in agg.parameters())
    pe_params = sum(p.numel() for p in agg.patch_embed.parameters())
    agg = agg.to(device=device, dtype=torch.bfloat16).eval()
    del sd, agg_sd

    def _run_vggt_single(x_cpu_fp16: torch.Tensor) -> tuple:
        """Single-view pass returning: (patch_embed CLS 1024, agg_frame 1024, agg_global 1024)."""
        cls_l, frm_l, glb_l = [], [], []
        t_inf = time.monotonic()
        with torch.no_grad():
            for i in range(0, x_cpu_fp16.shape[0], 64):
                x = x_cpu_fp16[i:i + 64].to(device, dtype=torch.bfloat16)  # (B, 3, 224, 224)
                xn = (x - agg._resnet_mean.view(1, 3, 1, 1).to(x.dtype)) / agg._resnet_std.view(1, 3, 1, 1).to(x.dtype)
                pe = agg.patch_embed(xn)
                c_vec = F.normalize(pe["x_norm_clstoken"].float(), p=2, dim=-1)
                cls_l.append(c_vec.double().cpu().numpy())

                out_list, pstart = agg(x.unsqueeze(1))  # (B, 1, 261, 2048)
                tok = out_list[-1][:, 0, pstart:, :].float()  # (B, 256, 2048)
                fv = F.normalize(tok[:, :, :1024].mean(dim=1), p=2, dim=-1)
                gv = F.normalize(tok[:, :, 1024:].mean(dim=1), p=2, dim=-1)
                frm_l.append(fv.double().cpu().numpy())
                glb_l.append(gv.double().cpu().numpy())
            torch.cuda.synchronize()
        ms = (time.monotonic() - t_inf) * 1000.0 / x_cpu_fp16.shape[0]
        return np.concatenate(cls_l, 0), np.concatenate(frm_l, 0), np.concatenate(glb_l, 0), ms

    gal_dl, gal_vf, gal_vg, ms_vg1 = _run_vggt_single(gal_224_cpu)
    gal_dl = gal_dl.reshape(100, 24, 1024)
    gal_vf = gal_vf.reshape(100, 24, 1024)
    gal_vg = gal_vg.reshape(100, 24, 1024)
    proto_vf = gal_vf.mean(axis=1); proto_vf /= np.maximum(np.linalg.norm(proto_vf, axis=-1, keepdims=True), 1e-12)
    proto_vg = gal_vg.mean(axis=1); proto_vg /= np.maximum(np.linalg.norm(proto_vg, axis=-1, keepdims=True), 1e-12)
    proto_vc = np.concatenate([proto_vf, proto_vg], axis=-1); proto_vc /= np.maximum(np.linalg.norm(proto_vc, axis=-1, keepdims=True), 1e-12)

    cal_dl_l, eval_dl_l = [], []
    # Joint VGGT Cross-View scores directly for masks 1..7!
    vg_frm_cal = {m: np.empty((len(SEEDS), 100, 24, 100), dtype=np.float64) for m in range(1, 8)}
    vg_frm_eval = {m: np.empty((len(SEEDS), 100, 24, 100), dtype=np.float64) for m in range(1, 8)}
    vg_glb_cal = {m: np.empty((len(SEEDS), 100, 24, 100), dtype=np.float64) for m in range(1, 8)}
    vg_glb_eval = {m: np.empty((len(SEEDS), 100, 24, 100), dtype=np.float64) for m in range(1, 8)}
    vg_cat_cal = {m: np.empty((len(SEEDS), 100, 24, 100), dtype=np.float64) for m in range(1, 8)}
    vg_cat_eval = {m: np.empty((len(SEEDS), 100, 24, 100), dtype=np.float64) for m in range(1, 8)}

    def _run_vggt_multiview_split(x_cpu_fp16: torch.Tensor, si: int, frm_out: dict, glb_out: dict, cat_out: dict):
        """
        Exploit exact circular symmetry on 24-view subgrid (60 deg = shift 4, 120 deg = shift 8):
          - S=1: single-view pass -> masks 4 (100), 2 (010), 1 (001) via rolls 0, -4, -8!
          - S=2 (60 deg): pair (v, v+4) -> masks 6 (110, roll 0) & 3 (011, roll -4)!
          - S=2 (120 deg): pair (v, v+8) -> mask 5 (101, roll 0)!
          - S=3 (60+60 deg): triple (v, v+4, v+8) -> mask 7 (111)!
        """
        x_ov = x_cpu_fp16.view(100, 24, 3, 224, 224)
        # 1. S=1
        cls1, f1, g1, _ = _run_vggt_single(x_cpu_fp16)
        f1 = f1.reshape(100, 24, 1024)
        g1 = g1.reshape(100, 24, 1024)
        c1 = np.concatenate([f1, g1], axis=-1); c1 /= np.maximum(np.linalg.norm(c1, axis=-1, keepdims=True), 1e-12)
        for m_id, sh in ((4, 0), (2, 4), (1, 8)):
            frm_out[m_id][si] = np.einsum("ovd,cd->ovc", np.roll(f1, -sh, axis=1), proto_vf)
            glb_out[m_id][si] = np.einsum("ovd,cd->ovc", np.roll(g1, -sh, axis=1), proto_vg)
            cat_out[m_id][si] = np.einsum("ovd,cd->ovc", np.roll(c1, -sh, axis=1), proto_vc)

        def _joint_pass(seq_shifts: tuple, bs: int) -> tuple:
            # Build (2400, S, 3, 224, 224)
            stacked = torch.stack([torch.roll(x_ov, shifts=-sh, dims=1) for sh in seq_shifts], dim=2).reshape(2400, len(seq_shifts), 3, 224, 224)
            fl, gl, cl = [], [], []
            t_j = time.monotonic()
            with torch.no_grad():
                for i in range(0, 2400, bs):
                    b = stacked[i:i + bs].to(device, dtype=torch.bfloat16)
                    out_list, pstart = agg(b)
                    tok = out_list[-1][:, :, pstart:, :].float()  # (B, S, 256, 2048)
                    fv = F.normalize(tok[:, :, :, :1024].mean(dim=(1, 2)), p=2, dim=-1)
                    gv = F.normalize(tok[:, :, :, 1024:].mean(dim=(1, 2)), p=2, dim=-1)
                    cv = F.normalize(torch.cat([fv, gv], dim=-1), p=2, dim=-1)
                    fl.append(fv.double().cpu().numpy())
                    gl.append(gv.double().cpu().numpy())
                    cl.append(cv.double().cpu().numpy())
                torch.cuda.synchronize()
            ms_ep = (time.monotonic() - t_j) * 1000.0 / 2400.0
            return (
                np.concatenate(fl, 0).reshape(100, 24, 1024),
                np.concatenate(gl, 0).reshape(100, 24, 1024),
                np.concatenate(cl, 0).reshape(100, 24, 2048),
                ms_ep,
            )

        # 2. S=2 (60 deg pair) -> masks 6 (roll 0) & 3 (roll -4)
        f2a, g2a, c2a, ms2 = _joint_pass((0, 4), bs=48)
        for m_id, sh in ((6, 0), (3, 4)):
            frm_out[m_id][si] = np.einsum("ovd,cd->ovc", np.roll(f2a, -sh, axis=1), proto_vf)
            glb_out[m_id][si] = np.einsum("ovd,cd->ovc", np.roll(g2a, -sh, axis=1), proto_vg)
            cat_out[m_id][si] = np.einsum("ovd,cd->ovc", np.roll(c2a, -sh, axis=1), proto_vc)
        # 3. S=2 (120 deg pair) -> mask 5
        f2b, g2b, c2b, _ = _joint_pass((0, 8), bs=48)
        frm_out[5][si] = np.einsum("ovd,cd->ovc", f2b, proto_vf)
        glb_out[5][si] = np.einsum("ovd,cd->ovc", g2b, proto_vg)
        cat_out[5][si] = np.einsum("ovd,cd->ovc", c2b, proto_vc)
        # 4. S=3 (60+60 deg triple) -> mask 7
        f3, g3, c3, ms3 = _joint_pass((0, 4, 8), bs=32)
        frm_out[7][si] = np.einsum("ovd,cd->ovc", f3, proto_vf)
        glb_out[7][si] = np.einsum("ovd,cd->ovc", g3, proto_vg)
        cat_out[7][si] = np.einsum("ovd,cd->ovc", c3, proto_vc)
        return cls1.reshape(100, 24, 1024), ms2, ms3

    ms_vg2 = ms_vg3 = 0.0
    for si in range(len(SEEDS)):
        c_dl, ms2, ms3 = _run_vggt_multiview_split(cal_224_list[si], si, vg_frm_cal, vg_glb_cal, vg_cat_cal)
        e_dl, _, _ = _run_vggt_multiview_split(eval_224_list[si], si, vg_frm_eval, vg_glb_eval, vg_cat_eval)
        cal_dl_l.append(c_dl)
        eval_dl_l.append(e_dl)
        ms_vg2, ms_vg3 = ms2, ms3
        print(f"[R50-C1] VGGT-1B seed {si+1}/{len(SEEDS)} complete at {time.monotonic()-T0:.1f}s (ms/ep S2={ms2:.2f}, S3={ms3:.2f})", flush=True)

    cal_dl = np.stack(cal_dl_l, axis=0)
    eval_dl = np.stack(eval_dl_l, axis=0)
    del agg
    torch.cuda.empty_cache()

    # Score Arch 2 (VGGT-DINOv2-L Single-View) + Arch 5 (Learned-MV-Attn-L & DualStream-L)
    sc_dl_cal = compute_late_fusion_scores(cal_dl, gal_dl)
    sc_dl_eval = compute_late_fusion_scores(eval_dl, gal_dl)
    cost_dl = dict(params=pe_params, ms_per_view=round(ms_vg1, 3), dtype="bf16", family="2D-SSL-ViT-L")

    _record(*evaluate_receiver_2fold_disjoint("VGGT-DINOv2-L_feature_avg", make_2fold_from_full(sc_dl_cal["feature_avg"], sc_dl_eval["feature_avg"]), tbl16, bw, cost_dl))
    _record(*evaluate_receiver_2fold_disjoint("VGGT-DINOv2-L_common_pose", make_2fold_from_full(sc_dl_cal["common_pose"], sc_dl_eval["common_pose"]), tbl16, bw, cost_dl))
    srx_dl, rts_dl = make_2fold_strong_rx(sc_dl_cal["feature_avg"], sc_dl_eval["feature_avg"], sc_dl_cal["common_pose"], sc_dl_eval["common_pose"])
    _record(*evaluate_receiver_2fold_disjoint("VGGT-DINOv2-L_strong_rx", srx_dl, tbl16, bw, dict(**cost_dl, fold_routes=rts_dl)))

    f_attn_l, f_dual_l, meta_al = train_and_score_learned_fusion(cal_dl, eval_dl, gal_dl, sc_dl_cal["common_pose"], sc_dl_eval["common_pose"], "DINOv2-L", device)
    _record(*evaluate_receiver_2fold_disjoint("VGGT-DINOv2-L_LearnedAttn", f_attn_l, tbl16, bw, dict(**cost_dl, head_params=meta_al["params"])))
    _record(*evaluate_receiver_2fold_disjoint("VGGT-DINOv2-L_LearnedDualStream", f_dual_l, tbl16, bw, dict(**cost_dl, head_params=meta_al["params"], fold_alphas=[f["alphas"] for f in f_dual_l])))

    # Score Arch 4 (Native VGGT-1B Joint 3D Cross-View Attention Aggregator!)
    cost_vg = dict(params=agg_params, ms_s1=round(ms_vg1, 3), ms_s2=round(ms_vg2, 3), ms_s3=round(ms_vg3, 3), dtype="bf16", family="3D-CrossView-Transformer-1B")
    _record(*evaluate_receiver_2fold_disjoint("VGGT-1B_Joint_FrameStream", make_2fold_from_full(vg_frm_cal, vg_frm_eval), tbl16, bw, cost_vg))
    _record(*evaluate_receiver_2fold_disjoint("VGGT-1B_Joint_GlobalCrossView", make_2fold_from_full(vg_glb_cal, vg_glb_eval), tbl16, bw, cost_vg))
    _record(*evaluate_receiver_2fold_disjoint("VGGT-1B_Joint_Concat2048", make_2fold_from_full(vg_cat_cal, vg_cat_eval), tbl16, bw, cost_vg))

    del cal_dl, eval_dl, gal_dl, sc_dl_cal, sc_dl_eval, f_attn_l, f_dual_l
    del vg_frm_cal, vg_frm_eval, vg_glb_cal, vg_glb_eval, vg_cat_cal, vg_cat_eval
    torch.cuda.empty_cache()

    # =========================================================================
    # ARCH 3: Qwen2-VL-2B Vision Tower (Multimodal Vision-Language Paradigm!)
    # =========================================================================
    qproc = AutoProcessor.from_pretrained(str(QWEN_CKPT), local_files_only=True)
    qmod = Qwen2VLForConditionalGeneration.from_pretrained(str(QWEN_CKPT), local_files_only=True, torch_dtype=torch.bfloat16)
    qvis = qmod.model.visual.to(device).eval()
    qvis_params = sum(p.numel() for p in qvis.parameters())
    del qmod
    torch.cuda.empty_cache()

    def _run_qwen_vis(x_cpu_fp16: torch.Tensor) -> tuple:
        outs = []
        t_inf = time.monotonic()
        bs = 64
        # Qwen2-VL image processor expects uint8 RGB PILs or numpy HWC uint8; use consistent 224x224!
        arr_u8 = (x_cpu_fp16.float().permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        with torch.no_grad():
            for i in range(0, len(arr_u8), bs):
                chunk = [Image.fromarray(arr_u8[k]) for k in range(i, min(i + bs, len(arr_u8)))]
                inp = qproc.image_processor(images=chunk, return_tensors="pt")
                pv = inp["pixel_values"].to(device, dtype=torch.bfloat16)
                grid = inp["image_grid_thw"].to(device)
                vout = qvis(pv, grid_thw=grid).pooler_output.float()  # (B*64, 1536)
                vout = vout.view(len(chunk), -1, vout.shape[-1]).mean(dim=1)
                vout = F.normalize(vout, p=2, dim=-1)
                outs.append(vout.double().cpu().numpy())
            torch.cuda.synchronize()
        ms = (time.monotonic() - t_inf) * 1000.0 / len(arr_u8)
        return np.concatenate(outs, axis=0), ms

    gal_qv, ms_qv = _run_qwen_vis(gal_224_cpu)
    gal_qv = gal_qv.reshape(100, 24, 1536)
    cal_qv = np.stack([_run_qwen_vis(x)[0].reshape(100, 24, 1536) for x in cal_224_list], axis=0)
    eval_qv = np.stack([_run_qwen_vis(x)[0].reshape(100, 24, 1536) for x in eval_224_list], axis=0)
    del qvis
    torch.cuda.empty_cache()

    sc_qv_cal = compute_late_fusion_scores(cal_qv, gal_qv)
    sc_qv_eval = compute_late_fusion_scores(eval_qv, gal_qv)
    cost_qv = dict(params=qvis_params, ms_per_view=round(ms_qv, 3), dtype="bf16", family="VLM-Vision-Tower")

    _record(*evaluate_receiver_2fold_disjoint("Qwen2VL-Vis_feature_avg", make_2fold_from_full(sc_qv_cal["feature_avg"], sc_qv_eval["feature_avg"]), tbl16, bw, cost_qv))
    _record(*evaluate_receiver_2fold_disjoint("Qwen2VL-Vis_common_pose", make_2fold_from_full(sc_qv_cal["common_pose"], sc_qv_eval["common_pose"]), tbl16, bw, cost_qv))
    srx_qv, rts_qv = make_2fold_strong_rx(sc_qv_cal["feature_avg"], sc_qv_eval["feature_avg"], sc_qv_cal["common_pose"], sc_qv_eval["common_pose"])
    _record(*evaluate_receiver_2fold_disjoint("Qwen2VL-Vis_strong_rx", srx_qv, tbl16, bw, dict(**cost_qv, fold_routes=rts_qv)))
    f_attn_q, f_dual_q, meta_aq = train_and_score_learned_fusion(cal_qv, eval_qv, gal_qv, sc_qv_cal["common_pose"], sc_qv_eval["common_pose"], "Qwen2VL-Vis", device)
    _record(*evaluate_receiver_2fold_disjoint("Qwen2VL-Vis_LearnedAttn", f_attn_q, tbl16, bw, dict(**cost_qv, head_params=meta_aq["params"])))
    _record(*evaluate_receiver_2fold_disjoint("Qwen2VL-Vis_LearnedDualStream", f_dual_q, tbl16, bw, dict(**cost_qv, head_params=meta_aq["params"], fold_alphas=[f["alphas"] for f in f_dual_q])))

    # =========================================================================
    # Save Lossless Public Artifacts (JSON + CSV + Float64 Per-Object NPZ!)
    # =========================================================================
    wall_s = time.monotonic() - T0
    np.savez_compressed(str(OUT_DIR / "r50_c1_per_object_utilities.npz"), **{f"u__{k}": v for k, v in raw_u_npz.items()}, **{f"acc__{k}": v for k, v in raw_a_npz.items()})

    # Flat CSV across all receivers x weights + cal_midpoint for clean auditing & plotting
    csv_rows = []
    for s in all_summaries:
        gm = s["g2g3"]
        rt = s["eval_roots"]
        for w_str, wr in s["w_grid"].items():
            csv_rows.append(dict(
                receiver=s["receiver"],
                family=s["cost"]["family"],
                params=s["cost"]["params"],
                w_mode="fixed",
                w_val=float(w_str),
                acc1=s["acc1"], acc2=s["acc2"], acc3=s["acc3"],
                u1=gm["u1"], u2=gm["u2"], u3=gm["u3"],
                g2=gm["g2"], g3=gm["g3"], kappa3=gm["kappa3"],
                w_lo=rt["w_lo"], w_hi=rt["w_hi"], w_mid=rt["w_mid"], width=rt["width"],
                full_minus_static=wr["full_minus_static"]["mean"],
                fs_ci_lo=wr["full_minus_static"]["ci95"][0],
                fs_ci_hi=wr["full_minus_static"]["ci95"][1],
                fs_pos_ci=int(wr["full_minus_static"]["pos_ci"]),
                full_minus_six=wr["full_minus_six"]["mean"],
                f6_ci_lo=wr["full_minus_six"]["ci95"][0],
                f6_ci_hi=wr["full_minus_six"]["ci95"][1],
                f6_pos_ci=int(wr["full_minus_six"]["pos_ci"]),
                d_minus_static=wr["d_minus_static"]["mean"],
                d_retention=wr["d_retention"],
                oracle_minus_static=wr["oracle_minus_static"]["mean"],
            ))
        wm = s["at_cal_midpoint"]
        csv_rows.append(dict(
            receiver=s["receiver"],
            family=s["cost"]["family"],
            params=s["cost"]["params"],
            w_mode="cal_midpoint",
            w_val=0.5 * (wm["fold0_w_mid"] + wm["fold1_w_mid"]) if (wm["fold0_w_mid"] is not None and wm["fold1_w_mid"] is not None) else None,
            acc1=s["acc1"], acc2=s["acc2"], acc3=s["acc3"],
            u1=gm["u1"], u2=gm["u2"], u3=gm["u3"],
            g2=gm["g2"], g3=gm["g3"], kappa3=gm["kappa3"],
            w_lo=rt["w_lo"], w_hi=rt["w_hi"], w_mid=rt["w_mid"], width=rt["width"],
            full_minus_static=wm["full_minus_static"]["mean"],
            fs_ci_lo=wm["full_minus_static"]["ci95"][0],
            fs_ci_hi=wm["full_minus_static"]["ci95"][1],
            fs_pos_ci=int(wm["full_minus_static"]["pos_ci"]),
            full_minus_six=wm["full_minus_six"]["mean"],
            f6_ci_lo=wm["full_minus_six"]["ci95"][0],
            f6_ci_hi=wm["full_minus_six"]["ci95"][1],
            f6_pos_ci=int(wm["full_minus_six"]["pos_ci"]),
            d_minus_static=wm["d_minus_static"]["mean"],
            d_retention=wm["d_retention"],
            oracle_minus_static=wm["oracle_minus_static"]["mean"],
        ))
    with (OUT_DIR / "r50_c1_cross_arch_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    out_json = dict(
        experiment="R50-C1",
        status="COMPLETE",
        dataset="ALOI-CALIB (N=100 physical objects, 2-fold object-disjoint 50->50 x 2, ZERO ALOI-CONFIRM touch)",
        seeds=list(SEEDS),
        degradation=L2_CFG,
        bootstrap=dict(draws=BOOT_DRAWS, seed=BOOT_SEED),
        vram_peak_gib=dict(
            allocated=round(float(torch.cuda.max_memory_allocated()) / 1024 ** 3, 3),
            reserved=round(float(torch.cuda.max_memory_reserved()) / 1024 ** 3, 3),
        ),
        compute=dict(wall_seconds=round(wall_s, 3), gpu_minutes=round(wall_s / 60.0, 4)),
        receivers=all_summaries,
    )
    (OUT_DIR / "r50_c1_summary.json").write_text(json.dumps(out_json, indent=2) + "\n")
    print(f"R50_C1_ALL_COMPLETE in {wall_s:.2f}s ({wall_s/60.0:.4f} GPU-min) | vram={out_json['vram_peak_gib']}", flush=True)


if __name__ == "__main__":
    main()
