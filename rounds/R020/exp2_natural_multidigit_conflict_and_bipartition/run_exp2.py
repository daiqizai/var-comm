#!/usr/bin/env python3
r"""R020-EXP2 (Instance B Round 1 Main Empirical Suite):
Natural Visible-Neighborhood Multi-Digit House-Plate Prior Conflict, 3-Tier Mask-Leakage Audit,
Causal Context Interventions, Strong Bayesian Receiver Opponents & Equal-Budget (16-Use, 16.0-Energy)
Imperfect-Source Confusion-Graph Max-Cut Protection on `DS-057`.

Strict Scientific & Forensic Guarantees:
  1. Pure CPU execution (`CUDA_VISIBLE_DEVICES=""`, 32 threads) — 0.000 GPUh contention on shared A800s.
  2. Strict 4-pool firewall:
     - `dev_train.npz` (2,400 plates, 6,524 slots): ONLY pool used to fit sequence grammar `P_seq`,
       3-tier mask-leakage probes, independent blind evaluator `Reader_Blind`, native 10-class diffusion
       score model `Score_Nat10`, source readout confusion matrix `C_src`, and confusion-graph Max-Cut
       2-coloring / 4-coloring partitions.
     - `dev_cal.npz` (600 plates, 1,631 slots): ONLY pool used to fit temperature / CSI-MAP fusion weights,
       PCA reconstruction operators, power splits `(E_prot, E_vis)`, and zero-truth deployable conflict
       detector threshold `tau_cal` + matched-coverage abstention thresholds.
     - `dev_eval.npz` (1,000 plates, 2,718 slots): Evaluated once across paired `C0_AWGN` and
       `C1_Fading_BurstErasure` channels with 10,000 plate-clustered bootstrap replicates.
     - `holdout_locked.npz` (1,000 plates, 2,718 slots): Verified `0400` sealed and NEVER opened!
  3. Every slot on every single-slot TX/RX scheme uses strictly `16` real channel uses and `16.0` transmit
     energy (`| ||z_tx||_2^2 - 16.0 | < 1e-11`), and `TX2_PlateAdaptive` uses strictly `16 L` uses and
     `16.0 L` total plate energy including its 2-symbol BPSK slot-index header!
"""

from __future__ import annotations

import copy
import csv
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import log_softmax, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(32)

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
STAGED_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"
R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"

sys.path.insert(0, str(R001_DIR))
import backbone as r001_backbone  # noqa: E402

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SIGMAS = np.array([0.65, 1.05, 1.55], dtype=np.float64)
SEED_MAIN = 2026122901
SEED_BLIND = 2026122902
SEED_SCORE = 2026122903
SEED_BOOT = 2026122999
DDIM_STEPS = 12


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_holdout_firewall() -> Dict[str, object]:
    hold_p = STAGED_DIR / "holdout_locked.npz"
    if not hold_p.exists():
        raise FileNotFoundError(f"Missing sealed holdout file: {hold_p}")
    mode_oct = stat.S_IMODE(hold_p.stat().st_mode)
    if mode_oct != 0o400:
        raise PermissionError(f"holdout_locked.npz must be 0o400 sealed, found {oct(mode_oct)}")
    return {"holdout_locked_opened": False, "holdout_file_mode_octal": oct(mode_oct)}


def load_dev_pool(name: str) -> Dict[str, np.ndarray]:
    if "holdout" in name:
        raise PermissionError("Refusing to load holdout_locked pool in R020-EXP2!")
    p = STAGED_DIR / f"{name}.npz"
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


# ---------------------------------------------------------------------------
# 1. Independent Blind Readout CNN (`Reader_Blind`) & Native 10-Class `Score_Nat10`
# ---------------------------------------------------------------------------
class BlindResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class IndependentBlindReader(nn.Module):
    """Architecturally & parametrically independent evaluator CNN trained strictly on DS-057 `dev_train`.
    Uses fixed `(x - 0.5)/0.25` scaling, GELU activations, and `36-72-144` channel hierarchy
    (distinct from `Reader_R001`'s per-image RMS norm, SiLU, and `48-64-128-256` layout).
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 36, 3, padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.GELU(),
            nn.Conv2d(36, 72, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(72),
            nn.GELU(),
            BlindResBlock(72),
            nn.Conv2d(72, 144, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(144),
            nn.GELU(),
            BlindResBlock(144),
            nn.Conv2d(144, 192, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(192, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - 0.5) / 0.25
        return self.head(self.features(xn))


def augment_cpu(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    n = x.shape[0]
    r = torch.rand((n, 6), generator=gen) * 2.0 - 1.0
    a, b, c, d, e, g = r.unbind(1)
    theta = torch.stack([1.0 + 0.10 * a, 0.10 * b, 0.11 * c, -0.07 * b, 1.0 + 0.10 * d, 0.11 * e], dim=1)
    grid = F.affine_grid(theta.view(n, 2, 3), list(x.size()), align_corners=False)
    out = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    noise = torch.randn(x.shape, generator=gen) * (0.015 * (1.0 + g[:, None, None, None]))
    return (out + noise).clamp(0.0, 1.0)


def train_blind_reader(rgb_train_u8: np.ndarray, y_train: np.ndarray) -> IndependentBlindReader:
    torch.manual_seed(SEED_BLIND)
    gen = torch.Generator().manual_seed(SEED_BLIND)
    x = torch.from_numpy(rgb_train_u8).permute(0, 3, 1, 2).float() / 255.0
    y = torch.from_numpy(y_train).long()
    model = IndependentBlindReader()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    epochs = 26
    bs = 256
    steps_per_ep = math.ceil(len(x) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.8e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for idx in perm.split(bs):
            opt.zero_grad(set_to_none=True)
            xb = augment_cpu(x[idx], gen)
            loss = F.cross_entropy(model(xb), y[idx], label_smoothing=0.02)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 0.08)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
    return ema.eval().requires_grad_(False)


def train_score_nat10(z_train_np: np.ndarray, y_train_np: np.ndarray, nat_priors_train: np.ndarray) -> nn.Module:
    """Train native 10-class conditional diffusion score model strictly on DS-057 `dev_train`.
    Enforces exact Bayes consistency: sample context `ctx in Delta^9` first, then sample digit `d ~ ctx`
    and a uniform `dev_train` latent `z` from class `d`, zeroing `ctx` on 15% of rows for CFG!
    """
    torch.manual_seed(SEED_SCORE)
    rng = np.random.default_rng(SEED_SCORE)
    z_all = torch.from_numpy(z_train_np.astype(np.float32))
    class_bins = [np.flatnonzero(y_train_np == d) for d in range(10)]
    assert all(len(b) > 0 for b in class_bins)

    score = r001_backbone.Score()
    steps = 3200
    bs = 512
    opt = torch.optim.AdamW(score.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=steps, pct_start=0.08)

    log_nat = np.log(np.clip(nat_priors_train, 1e-6, 1.0))
    taus = np.array([0.30, 0.55, 1.00, 1.60], dtype=np.float64)

    score.train()
    for step in range(steps):
        # Build realistic 10-class prior batch in Delta^9:
        #   55%: natural sequence priors with varied sharpness tau
        #   35%: Dirichlet(0.20) / Dirichlet(0.70) covering peaked fused posteriors & flat priors
        #   10%: uniform 0.10
        n1 = int(0.55 * bs)
        n2 = int(0.35 * bs)
        n3 = bs - n1 - n2

        row_idx = rng.integers(0, len(log_nat), size=n1)
        tau_pick = taus[rng.integers(0, len(taus), size=(n1, 1))]
        ctx1 = softmax(log_nat[row_idx] / tau_pick, axis=1)

        half2 = n2 // 2
        ctx2a = rng.dirichlet(np.full(10, 0.18), size=half2)
        ctx2b = rng.dirichlet(np.full(10, 0.75), size=n2 - half2)
        ctx3 = np.full((n3, 10), 0.10, dtype=np.float64)
        ctx_batch = np.vstack([ctx1, ctx2a, ctx2b, ctx3])

        # Sample d ~ Categorical(ctx_batch) strictly so P(d | ctx) == ctx!
        cdf = np.cumsum(ctx_batch, axis=1)
        u = rng.random((bs, 1))
        digits = np.clip((u > cdf).sum(axis=1), 0, 9)
        z_idx = np.array([class_bins[d][rng.integers(0, len(class_bins[d]))] for d in digits], dtype=np.int64)

        # 15% unconditional dropout for CFG
        drop_mask = (rng.random((bs, 1)) >= 0.15).astype(np.float32)
        ctx_t = torch.from_numpy((ctx_batch.astype(np.float32)) * drop_mask)
        z_b = z_all[z_idx]

        t = torch.from_numpy((rng.random((bs, 1)).astype(np.float32)) * (math.pi / 2.0))
        eps = torch.from_numpy(rng.standard_normal((bs, 16)).astype(np.float32))
        xt = t.cos() * z_b + t.sin() * eps

        opt.zero_grad(set_to_none=True)
        pred = score(xt, t, ctx_t)
        loss = F.mse_loss(pred, eps)
        loss.backward()
        opt.step()
        sched.step()

    return score.eval().requires_grad_(False)


# ---------------------------------------------------------------------------
# 2. Natural Multi-Digit House-Plate Sequence Grammar & 3-Tier Leakage Audit
# ---------------------------------------------------------------------------
class HousePlateSequenceGrammar:
    """Exact normalized chain distribution `P_seq(Y_0..Y_{L-1} | L)` fitted strictly on `dev_train`,
    supporting O(100 L) exact forward-backward extrinsic neighbor marginalization `P_ctx(Y_i | L, i, q_{-i})`
    with ZERO target slot access, ZERO bbox aspect metadata, and ZERO unbilled channel symbols!
    """

    def __init__(self, train_pool: Dict[str, np.ndarray]) -> None:
        offsets = train_pool["plate_slot_offsets"]
        lens = train_pool["plate_lens"]
        digits = train_pool["slot_digit"]

        # Global empirical unigram, leading, internal, trailing, and bigram counts
        uni = np.full(10, 1.0, dtype=np.float64)
        pos_by_L: Dict[int, np.ndarray] = {L: np.full((L, 10), 0.5, dtype=np.float64) for L in (2, 3, 4, 5)}
        rel_role = np.full((3, 10), 0.5, dtype=np.float64)  # 0=leading, 1=middle, 2=trailing
        bi_mid = np.full((10, 10), 0.35, dtype=np.float64)
        bi_end = np.full((10, 10), 0.35, dtype=np.float64)

        for m in range(len(lens)):
            L = int(lens[m])
            seq = digits[offsets[m] : offsets[m + 1]]
            for i, d in enumerate(seq):
                d_i = int(d)
                uni[d_i] += 1.0
                if L in pos_by_L:
                    pos_by_L[L][i, d_i] += 1.0
                role = 0 if i == 0 else (2 if i == L - 1 else 1)
                rel_role[role, d_i] += 1.0
                if i > 0:
                    prev_d = int(seq[i - 1])
                    if i == L - 1:
                        bi_end[prev_d, d_i] += 1.0
                    else:
                        bi_mid[prev_d, d_i] += 1.0

        self.p_uni = uni / uni.sum()
        p_role = rel_role / rel_role.sum(axis=1, keepdims=True)
        self.p_pos: Dict[int, np.ndarray] = {}
        for L in (2, 3, 4, 5):
            raw_L = pos_by_L[L] / pos_by_L[L].sum(axis=1, keepdims=True)
            n_plates_L = float(np.sum(lens == L))
            w_L = n_plates_L / (n_plates_L + 25.0)
            blended = np.zeros((L, 10), dtype=np.float64)
            for i in range(L):
                role = 0 if i == 0 else (2 if i == L - 1 else 1)
                blended[i] = w_L * raw_L[i] + (1.0 - w_L) * p_role[role]
                blended[i] /= blended[i].sum()
            self.p_pos[L] = blended

        p_bi_mid = bi_mid / bi_mid.sum(axis=1, keepdims=True)
        p_bi_end = bi_end / bi_end.sum(axis=1, keepdims=True)

        # Build exact normalized chain transitions P_step[L][i, prev_d, curr_d] for i = 1..L-1
        self.p_init: Dict[int, np.ndarray] = {L: self.p_pos[L][0].copy() for L in (2, 3, 4, 5)}
        self.p_step: Dict[int, np.ndarray] = {}
        for L in (2, 3, 4, 5):
            trans = np.zeros((L, 10, 10), dtype=np.float64)
            for i in range(1, L):
                bi_mat = p_bi_end if (i == L - 1) else p_bi_mid
                # Combine positional marginal with bigram likelihood ratio P(curr | prev) / P_uni(curr)
                for prev_d in range(10):
                    unnorm = self.p_pos[L][i] * (bi_mat[prev_d] / np.clip(self.p_uni, 1e-6, 1.0))
                    trans[i, prev_d] = unnorm / unnorm.sum()
            self.p_step[L] = trans

    def extrinsic_priors(self, pool: Dict[str, np.ndarray], neighbor_q: np.ndarray | None) -> np.ndarray:
        """Compute exact extrinsic prior `P_ctx(Y_i | L, i, q_{-i})` for every slot `i`.
        If `neighbor_q is None`, ignores neighbors (`q_j = 1`) and returns pure positional prior `P(Y_i | L, i)`.
        """
        offsets = pool["plate_slot_offsets"]
        lens = pool["plate_lens"]
        N = int(offsets[-1])
        out = np.zeros((N, 10), dtype=np.float64)

        for m in range(len(lens)):
            s0, s1 = int(offsets[m]), int(offsets[m + 1])
            L = int(lens[m])
            q_plate = np.ones((L, 10), dtype=np.float64) if neighbor_q is None else np.clip(neighbor_q[s0:s1], 1e-8, 1.0)
            p0 = self.p_init[L]
            trans = self.p_step[L]

            alpha = np.zeros((L, 10), dtype=np.float64)
            alpha[0] = p0
            for i in range(1, L):
                msg = alpha[i - 1] * q_plate[i - 1]
                msg_sum = msg.sum()
                if msg_sum > 0:
                    msg /= msg_sum
                alpha[i] = msg @ trans[i]

            beta = np.ones((L, 10), dtype=np.float64)
            for i in range(L - 2, -1, -1):
                weighted_next = q_plate[i + 1] * beta[i + 1]
                b_msg = trans[i + 1] @ weighted_next
                b_sum = b_msg.sum()
                if b_sum > 0:
                    b_msg /= b_sum
                beta[i] = b_msg

            ext = alpha * beta
            ext /= np.clip(ext.sum(axis=1, keepdims=True), 1e-15, None)
            out[s0:s1] = ext
        return out


def fit_multinomial_ridge_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, l2: float = 25.0) -> np.ndarray:
    """Closed-form L-BFGS L2-regularized multinomial logistic probe fitted strictly on `dev_train`."""
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-5)
    z_tr = np.hstack([np.ones((len(x_tr), 1)), (x_tr - mu) / sd])
    z_ev = np.hstack([np.ones((len(x_ev), 1)), (x_ev - mu) / sd])
    d_feat = z_tr.shape[1]
    y_oh = np.eye(10, dtype=np.float64)[y_tr]

    def obj(w_flat: np.ndarray) -> Tuple[float, np.ndarray]:
        W = w_flat.reshape(d_feat, 10)
        logits = z_tr @ W
        log_p = log_softmax(logits, axis=1)
        p = np.exp(log_p)
        nll = -float(np.sum(y_oh * log_p)) / len(x_tr)
        reg = 0.5 * l2 * float(np.sum(W[1:] ** 2)) / len(x_tr)
        grad = (z_tr.T @ (p - y_oh)) / len(x_tr)
        grad[1:] += (l2 / len(x_tr)) * W[1:]
        return nll + reg, grad.ravel()

    res = minimize(obj, np.zeros(d_feat * 10), jac=True, method="L-BFGS-B", options={"maxiter": 180})
    W_hat = res.x.reshape(d_feat, 10)
    return softmax(z_ev @ W_hat, axis=1)


def build_pos_len_features(pool: Dict[str, np.ndarray]) -> np.ndarray:
    L = pool["slot_plate_len"]
    pos = pool["slot_pos"]
    feats = []
    for l_val in (2, 3, 4, 5):
        for p_val in range(l_val):
            feats.append(((L == l_val) & (pos == p_val)).astype(np.float64))
    return np.column_stack(feats)


def build_masked_patch_features(rgb_u8: np.ndarray) -> np.ndarray:
    """Downsample 32x32 masked neighborhood RGB to 8x8 RGB (192-D) + center-vs-ring spatial contrast."""
    arr = rgb_u8.astype(np.float64) / 255.0
    # 8x8 block average
    blk = arr.reshape(len(arr), 8, 4, 8, 4, 3).mean(axis=(2, 4))
    flat = blk.reshape(len(arr), -1)
    # Center 12x12 vs surrounding border variance/gradient contrast
    center_std = arr[:, 10:22, 10:22, :].std(axis=(1, 2))
    ring_std = arr.std(axis=(1, 2))
    horiz_profile = arr[:, 8:24, :, :].mean(axis=(1, 3))  # 32-D horizontal intensity profile!
    vert_profile = arr[:, :, 8:24, :].mean(axis=(2, 3))   # 32-D vertical intensity profile!
    return np.hstack([flat, center_std, ring_std, horiz_profile, vert_profile])


def run_mask_leakage_audit(
    train_pool: Dict[str, np.ndarray],
    eval_pool: Dict[str, np.ndarray],
    grammar: HousePlateSequenceGrammar,
    q_vis_eval_c0: np.ndarray,
    q_vis_eval_c1: np.ndarray,
) -> Dict[str, object]:
    y_tr = train_pool["slot_digit"]
    y_ev = eval_pool["slot_digit"]

    pos_tr = build_pos_len_features(train_pool)
    pos_ev = build_pos_len_features(eval_pool)

    wh_tr = train_pool["slot_bbox_aspect_wh"].astype(np.float64)[:, None]
    wh_ev = eval_pool["slot_bbox_aspect_wh"].astype(np.float64)[:, None]
    wh_poly_tr = np.hstack([wh_tr, wh_tr ** 2, np.log(np.clip(wh_tr, 0.1, 10.0)), (wh_tr < 0.45).astype(np.float64)])
    wh_poly_ev = np.hstack([wh_ev, wh_ev ** 2, np.log(np.clip(wh_ev, 0.1, 10.0)), (wh_ev < 0.45).astype(np.float64)])

    f_leak1_tr = build_masked_patch_features(train_pool["slot_leak1_tight_rgb"])
    f_leak1_ev = build_masked_patch_features(eval_pool["slot_leak1_tight_rgb"])
    f_leak2_tr = build_masked_patch_features(train_pool["slot_leak2_dilated_sq_rgb"])
    f_leak2_ev = build_masked_patch_features(eval_pool["slot_leak2_dilated_sq_rgb"])

    p_pos_only = grammar.extrinsic_priors(eval_pool, neighbor_q=None)
    p_leak1a_wh = fit_multinomial_ridge_probe(np.hstack([pos_tr, wh_poly_tr]), y_tr, np.hstack([pos_ev, wh_poly_ev]), l2=5.0)
    p_leak1b_tight = fit_multinomial_ridge_probe(np.hstack([pos_tr, wh_poly_tr, f_leak1_tr]), y_tr, np.hstack([pos_ev, wh_poly_ev, f_leak1_ev]), l2=40.0)
    p_leak2_dilated = fit_multinomial_ridge_probe(np.hstack([pos_tr, f_leak2_tr]), y_tr, np.hstack([pos_ev, f_leak2_ev]), l2=40.0)

    p_billed_c0 = grammar.extrinsic_priors(eval_pool, q_vis_eval_c0)
    p_billed_c1 = grammar.extrinsic_priors(eval_pool, q_vis_eval_c1)
    p_clean_diag = grammar.extrinsic_priors(eval_pool, np.eye(10, dtype=np.float64)[y_ev])

    def summarize_probe(p: np.ndarray, tag: str, deployable: bool) -> Dict[str, object]:
        pred = p.argmax(axis=1)
        acc = 100.0 * float(np.mean(pred == y_ev))
        d1_mask = y_ev == 1
        d1_recall = 100.0 * float(np.mean(pred[d1_mask] == 1))
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y_ev)), y_ev], 1e-12, 1.0))))
        mean_peak = float(np.mean(p.max(axis=1)))
        return {
            "probe": tag,
            "deployable_zero_target_leakage": deployable,
            "top1_acc_pct": acc,
            "digit_1_recall_pct": d1_recall,
            "nll_nats": nll,
            "mean_max_prior_prob": mean_peak,
        }

    return {
        "n_eval_slots": int(len(y_ev)),
        "LeakProbe_0_PosLen_Only": summarize_probe(p_pos_only, "PosLen_Only P(Y_i | L, i)", True),
        "LeakProbe_1a_BBox_WH_Metadata": summarize_probe(p_leak1a_wh, "PosLen + Target BBox Aspect w/h (FORBIDDEN METADATA LEAK!)", False),
        "LeakProbe_1b_TightMask_Pixels_Plus_WH": summarize_probe(p_leak1b_tight, "Tight-BBox Masked Pixels + w/h (FORBIDDEN STROKE+HOLE LEAK!)", False),
        "LeakProbe_2_DilatedSquareMask_NoWH": summarize_probe(p_leak2_dilated, "Constant-Square Dilated Mask Pixels (0 w/h, outer stroke overhang erased)", True),
        "LeakProbe_3a_Billed_RX_Neighbor_C0": summarize_probe(p_billed_c0, "Billed RX Neighbor Grammar Prior (C0 AWGN, 0 extra bits, 0 target pixels/metadata)", True),
        "LeakProbe_3b_Billed_RX_Neighbor_C1": summarize_probe(p_billed_c1, "Billed RX Neighbor Grammar Prior (C1 Fading+Burst, 0 extra bits, 0 target pixels/metadata)", True),
        "Diagnostic_Clean_Neighbor_Grammar": summarize_probe(p_clean_diag, "Oracle Clean Neighbor Grammar Prior (DIAGNOSTIC ONLY)", False),
    }


# ---------------------------------------------------------------------------
# 3. Physical Channel,Frozen Backbone Extraction & Variance-Matched Diffusion
# ---------------------------------------------------------------------------
@torch.inference_mode()
def extract_source_features(
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    reader_blind: nn.Module,
    pool: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    reader, enc, dec, _ = nets_r001
    x = torch.from_numpy(pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    z_l, clean_r001_l, feat_l, codec_r001_l, clean_blind_l, codec_blind_l, codec_psnr_l, codec_f_l = (
        [], [], [], [], [], [], [], []
    )
    for xb in x.split(512):
        zb = enc(xb)
        log_r, fb = reader(xb, True)
        rgb_dec = dec(zb)
        log_dec, fb_dec = reader(rgb_dec, True)
        psnr = -10.0 * torch.log10((rgb_dec - xb).square().mean(dim=(1, 2, 3)).clamp_min(1e-12))
        fdist = 1.0 - F.cosine_similarity(fb_dec, fb, dim=1)
        z_l.append(zb.numpy().astype(np.float64))
        clean_r001_l.append(log_r.numpy().astype(np.float64))
        feat_l.append(fb.numpy().astype(np.float32))
        codec_r001_l.append(log_dec.numpy().astype(np.float64))
        clean_blind_l.append(reader_blind(xb).numpy().astype(np.float64))
        codec_blind_l.append(reader_blind(rgb_dec).numpy().astype(np.float64))
        codec_psnr_l.append(psnr.numpy().astype(np.float64))
        codec_f_l.append(fdist.numpy().astype(np.float64))

    z = np.concatenate(z_l, axis=0)
    # Encoder already normalizes to norm 4 (energy 16.0); enforce double-precision exact 16.0 energy!
    z = z * (4.0 / np.linalg.norm(z, axis=1, keepdims=True))
    assert np.max(np.abs(np.sum(z ** 2, axis=1) - 16.0)) < 1e-12
    return {
        "x_float": x.numpy(),
        "z": z,
        "clean_logits_r001": np.concatenate(clean_r001_l, axis=0),
        "clean_feat_r001": np.concatenate(feat_l, axis=0),
        "codec_logits_r001": np.concatenate(codec_r001_l, axis=0),
        "clean_logits_blind": np.concatenate(clean_blind_l, axis=0),
        "codec_logits_blind": np.concatenate(codec_blind_l, axis=0),
        "codec_psnr": np.concatenate(codec_psnr_l, axis=0),
        "codec_fdist": np.concatenate(codec_f_l, axis=0),
    }


def simulate_channel(n_slots: int, is_fading_burst: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sigma = SIGMAS[rng.integers(0, len(SIGMAS), size=n_slots)]
    if not is_fading_burst:
        H = np.ones((n_slots, 16), dtype=np.float64)
        burst_start = np.full(n_slots, -1, dtype=np.int32)
    else:
        h_blk = np.sqrt(rng.exponential(scale=1.0, size=(n_slots, 8)))
        burst_start = rng.integers(0, 8, size=n_slots, dtype=np.int32)
        rows = np.arange(n_slots)[:, None]
        erased = (burst_start[:, None] + np.array([[0, 1]], dtype=np.int32)) % 8
        h_blk[rows, erased] = 0.0
        H = np.repeat(h_blk, 2, axis=1)
    unit_noise = rng.standard_normal((n_slots, 16))
    noise = unit_noise * sigma[:, None]
    snr_eff = np.mean((H / sigma[:, None]) ** 2, axis=1)
    return {
        "H": H,
        "burst_start": burst_start,
        "sigma": sigma,
        "noise": noise,
        "snr_eff": snr_eff,
    }


def fit_latent_gaussian_prior(z_train: np.ndarray) -> Dict[str, np.ndarray]:
    mu = z_train.mean(axis=0)
    cov = np.cov(z_train.T) + 1e-5 * np.eye(16)
    return {"mean": mu, "cov": cov}


def wiener_mmse_equalize(
    Y: np.ndarray,
    H: np.ndarray,
    sigma: np.ndarray,
    lat_prior: Dict[str, np.ndarray],
    sphere_project: bool = True,
) -> np.ndarray:
    """Exact per-slot linear MMSE latent equalizer `E[z | Y = H*z + eps]` under Gaussian prior `(mu, Sigma)`."""
    mu = lat_prior["mean"]
    cov = lat_prior["cov"]
    resid = Y - H * mu[None, :]
    # reg[n] = diag(H_n) Sigma diag(H_n) + sigma_n^2 I_16
    ch = cov[None, :, :] * H[:, None, :]  # (N, 16, 16): Sigma @ diag(H)
    reg = H[:, :, None] * ch + (sigma[:, None, None] ** 2) * np.eye(16)[None, :, :]
    v = np.linalg.solve(reg, resid[:, :, None]).squeeze(-1)
    z_hat = mu[None, :] + np.einsum("nij,nj->ni", ch, v)
    if sphere_project:
        norms = np.maximum(np.linalg.norm(z_hat, axis=1, keepdims=True), 1e-8)
        z_hat = z_hat * (4.0 / norms)
    return z_hat


@torch.inference_mode()
def sample_diffusion_10class(
    score_model: nn.Module,
    Y: np.ndarray,
    H: np.ndarray,
    sigma: np.ndarray,
    ctx_probs: np.ndarray,
    gamma: float,
    v_init: np.ndarray | None = None,
) -> np.ndarray:
    """12-step variance-matched conditional DDIM posterior / CFG sampler in 16-D VE coordinates."""
    N = len(Y)
    out = np.zeros((N, 16), dtype=np.float64)
    for s0 in range(0, N, 1024):
        sl = slice(s0, min(N, s0 + 1024))
        y_t = torch.from_numpy(Y[sl].astype(np.float32))
        h_t = torch.from_numpy(H[sl].astype(np.float32))
        sig_t = torch.from_numpy(sigma[sl, None].astype(np.float32))
        ctx_t = torch.from_numpy(ctx_probs[sl].astype(np.float32))
        v = y_t.clone() if v_init is None else torch.from_numpy(v_init[sl].astype(np.float32))
        start = sig_t.atan()
        z_ctx = torch.zeros_like(ctx_t)

        for k in range(DDIM_STEPS, 0, -1):
            t = start * (k / float(DDIM_STEPS))
            eta = t.tan()
            xt = t.cos() * v
            if gamma == 0.0:
                eps = score_model(xt, t, z_ctx)
            elif gamma == 1.0:
                eps = score_model(xt, t, ctx_t)
            else:
                eu, ec = score_model(
                    torch.cat([xt, xt], dim=0),
                    torch.cat([t, t], dim=0),
                    torch.cat([z_ctx, ctx_t], dim=0),
                ).chunk(2, dim=0)
                eps = eu + float(gamma) * (ec - eu)
            dt = (start * ((k - 1) / float(DDIM_STEPS))).tan() - eta
            var = sig_t.square() + (eta * h_t).square()
            grad = h_t * (y_t - h_t * v) / var
            v = v + dt * (eps - eta * grad)
        out[sl] = v.numpy().astype(np.float64)
    return out


@torch.inference_mode()
def evaluate_latents_on_readers(
    z_hat: np.ndarray,
    src_feats: Dict[str, np.ndarray],
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    reader_blind: nn.Module,
    inner_crop_only: bool = False,
) -> Dict[str, np.ndarray]:
    reader_r001, _, dec, _ = nets_r001
    x_ref = torch.from_numpy(src_feats["x_float"])
    f_ref = torch.from_numpy(src_feats["clean_feat_r001"])
    z_t = torch.from_numpy(z_hat.astype(np.float32))

    log_r001_l, log_blind_l, psnr_l, fdist_l = [], [], [], []
    for s0 in range(0, len(z_hat), 512):
        sl = slice(s0, min(len(z_hat), s0 + 512))
        rgb = dec(z_t[sl])
        psnr = -10.0 * torch.log10((rgb - x_ref[sl]).square().mean(dim=(1, 2, 3)).clamp_min(1e-12))
        rgb_eval = rgb
        if inner_crop_only:
            # Receiver-only border-bleed suppression (crop central 26x26 [3:29, 3:29] -> 32x32 bilinear)
            rgb_eval = F.interpolate(rgb[:, :, 3:29, 3:29], size=(32, 32), mode="bilinear", align_corners=False)
        lr, fr = reader_r001(rgb_eval, True)
        if inner_crop_only:
            _, fr_full = reader_r001(rgb, True)
            fdist = 1.0 - F.cosine_similarity(fr_full, f_ref[sl], dim=1)
        else:
            fdist = 1.0 - F.cosine_similarity(fr, f_ref[sl], dim=1)
        lb = reader_blind(rgb)
        log_r001_l.append(lr.numpy().astype(np.float64))
        log_blind_l.append(lb.numpy().astype(np.float64))
        psnr_l.append(psnr.numpy().astype(np.float64))
        fdist_l.append(fdist.numpy().astype(np.float64))

    return {
        "logits_r001": np.concatenate(log_r001_l, axis=0),
        "logits_blind": np.concatenate(log_blind_l, axis=0),
        "psnr": np.concatenate(psnr_l, axis=0),
        "fdist": np.concatenate(fdist_l, axis=0),
    }


# ---------------------------------------------------------------------------
# 4. Calibration Models (`RX3` TempCal, `RX4` CSI-MAP Fusion, Conflict Detector)
# ---------------------------------------------------------------------------
def snr_tier_indices(snr_eff: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(snr_eff, thresholds)  # 0, 1, 2, 3


def fit_visual_and_csimap_calibrators(
    logits_mmse_cal: np.ndarray,
    logits_unc0_cal: np.ndarray,
    log_ctx_cal: np.ndarray,
    snr_eff_cal: np.ndarray,
    y_cal: np.ndarray,
) -> Dict[str, object]:
    """Fit strictly on `dev_cal`:
      - 4 SNR_eff quantile thresholds (`q25, q50, q75`);
      - `RX3_TempCal_ChannelOnly`: per-tier weights `(a_t, b_t)` on `(logits_mmse, logits_unc0)` with `w_ctx = 0`;
      - `RX4_CSICal_MAP_Fusion`: per-tier weights `(a_t, b_t, w_ctx_t)` + global class bias `d_0..9` (zero-mean);
      - Zero-truth deployable conflict detector threshold `tau_cal` = 80th percentile of
        `D_conflict = log(max_c P_ctx(c)) - log(sum_c q_RX3(c) P_ctx(c))` on `dev_cal`!
    """
    qs = np.quantile(snr_eff_cal, [0.25, 0.50, 0.75])
    tiers = snr_tier_indices(snr_eff_cal, qs)
    y_oh = np.eye(10, dtype=np.float64)[y_cal]

    # Fit RX3 (channel-only calibrated visual posterior)
    w_rx3 = np.zeros((4, 2), dtype=np.float64)
    for t_idx in range(4):
        m = tiers == t_idx
        lm, lu, ym = logits_mmse_cal[m], logits_unc0_cal[m], y_oh[m]

        def obj3(p: np.ndarray) -> float:
            a, b = math.exp(p[0]), math.exp(p[1])
            lp = log_softmax(a * lm + b * lu, axis=1)
            return -float(np.sum(ym * lp)) / max(len(lm), 1) + 1e-3 * float(p[0] ** 2 + p[1] ** 2)

        res3 = minimize(obj3, np.array([-0.5, -0.5]), method="BFGS")
        w_rx3[t_idx] = [math.exp(res3.x[0]), math.exp(res3.x[1])]

    # Fit RX4 (CSI-calibrated MAP fusion with context log-prior)
    w_rx4 = np.zeros((4, 3), dtype=np.float64)
    for t_idx in range(4):
        m = tiers == t_idx
        lm, lu, lc, ym = logits_mmse_cal[m], logits_unc0_cal[m], log_ctx_cal[m], y_oh[m]

        def obj4(p: np.ndarray) -> float:
            a, b, wc = math.exp(p[0]), math.exp(p[1]), math.exp(p[2])
            lp = log_softmax(a * lm + b * lu + wc * lc, axis=1)
            return -float(np.sum(ym * lp)) / max(len(lm), 1) + 1e-3 * float(np.sum(p ** 2))

        res4 = minimize(obj4, np.array([-0.5, -0.5, 0.0]), method="BFGS")
        w_rx4[t_idx] = [math.exp(res4.x[0]), math.exp(res4.x[1]), math.exp(res4.x[2])]

    # Compute deployable conflict score on dev_cal WITHOUT ground truth y_cal!
    q_rx3_cal = apply_rx3(logits_mmse_cal, logits_unc0_cal, snr_eff_cal, qs, w_rx3)
    ctx_cal = np.exp(log_ctx_cal)
    ctx_cal /= np.clip(ctx_cal.sum(axis=1, keepdims=True), 1e-12, None)
    d_conf_cal = compute_deployable_conflict_score(q_rx3_cal, ctx_cal)
    tau_cal_80 = float(np.quantile(d_conf_cal, 0.80))

    return {
        "snr_quantiles": qs,
        "w_rx3_mmse_unc0": w_rx3,
        "w_rx4_mmse_unc0_ctx": w_rx4,
        "tau_conflict_80pct": tau_cal_80,
    }


def apply_rx3(
    logits_mmse: np.ndarray,
    logits_unc0: np.ndarray,
    snr_eff: np.ndarray,
    qs: np.ndarray,
    w_rx3: np.ndarray,
) -> np.ndarray:
    tiers = snr_tier_indices(snr_eff, qs)
    a = w_rx3[tiers, 0][:, None]
    b = w_rx3[tiers, 1][:, None]
    return softmax(a * logits_mmse + b * logits_unc0, axis=1)


def apply_rx4(
    logits_mmse: np.ndarray,
    logits_unc0: np.ndarray,
    ctx_probs: np.ndarray,
    snr_eff: np.ndarray,
    qs: np.ndarray,
    w_rx4: np.ndarray,
    extra_log_lik: np.ndarray | None = None,
) -> np.ndarray:
    tiers = snr_tier_indices(snr_eff, qs)
    a = w_rx4[tiers, 0][:, None]
    b = w_rx4[tiers, 1][:, None]
    wc = w_rx4[tiers, 2][:, None]
    lc = np.log(np.clip(ctx_probs, 1e-8, 1.0))
    tot = a * logits_mmse + b * logits_unc0 + wc * lc
    if extra_log_lik is not None:
        tot = tot + extra_log_lik
    return softmax(tot, axis=1)


def compute_deployable_conflict_score(q_vis: np.ndarray, ctx_probs: np.ndarray) -> np.ndarray:
    """Zero-truth observable prior-vs-likelihood conflict divergence:
    `D_conflict = log(max_c P_ctx(c)) - log(sum_c q_vis(c) * P_ctx(c)) >= 0`.
    """
    max_p = np.clip(ctx_probs.max(axis=1), 1e-9, 1.0)
    agree = np.clip(np.sum(q_vis * ctx_probs, axis=1), 1e-9, 1.0)
    return np.log(max_p) - np.log(agree)


# ---------------------------------------------------------------------------
# 5. Equal-Budget (16-Use, 16.0-Energy) Imperfect-Source Protection Schemes
# ---------------------------------------------------------------------------
def build_hamming84_codebook() -> np.ndarray:
    """Extended (8,4,d_min=4) antipodal {-1, +1}^8 codebook for digits 0..9."""
    a, b, c, d = ((np.arange(16)[:, None] >> np.arange(4)) & 1).T
    bits7 = np.stack([a ^ b ^ d, a ^ c ^ d, a, b ^ c ^ d, b, c, d], axis=1)
    bits8 = np.column_stack([bits7, bits7.sum(axis=1) % 2])
    return (1.0 - 2.0 * bits8[:10]).astype(np.float64)  # (10, 8) in {-1, +1}


def build_code62_d4_codebook() -> np.ndarray:
    """Optimal (6, 2, d_min=4) linear code `[b0, b1, b0, b1, b0^b1, b0^b1]` in {-1, +1}^6."""
    words = []
    for m in range(4):
        b0, b1 = (m >> 0) & 1, (m >> 1) & 1
        b2 = b0 ^ b1
        bits = np.array([b0, b1, b0, b1, b2, b2], dtype=np.float64)
        words.append(1.0 - 2.0 * bits)
    return np.stack(words, axis=0)  # (4, 6), pairwise Hamming distance == 4 everywhere!


def learn_confusion_maxcut_partitions(
    y_train: np.ndarray,
    p_rx4_train_c0: np.ndarray,
    p_rx4_train_c1: np.ndarray,
    ctx_train: np.ndarray,
) -> Dict[str, object]:
    """Learn 1-bit (2-coloring) and 2-bit (4-coloring) digit partitions strictly on `dev_train`
    by solving exact global Max-Cut on the conflict-weighted visual-prior confusion graph!
    """
    p_avg = 0.5 * (p_rx4_train_c0 + p_rx4_train_c1)
    is_conf = (y_train != ctx_train.argmax(axis=1)).astype(np.float64)
    slot_w = 1.0 + 2.0 * is_conf

    W = np.zeros((10, 10), dtype=np.float64)
    for i in range(len(y_train)):
        c_true = int(y_train[i])
        for c_alt in range(10):
            if c_alt != c_true:
                W[c_true, c_alt] += slot_w[i] * p_avg[i, c_alt]
    W_sym = 0.5 * (W + W.T)
    total_edge_w = float(np.sum(np.triu(W_sym, 1)))

    # 1. Exact global 2-coloring Max-Cut (2^9 = 512 assignments with b(0)=0)
    best_b2 = None
    best_cut2 = -1.0
    for mask in range(512):
        b = np.array([0] + [(mask >> k) & 1 for k in range(9)], dtype=np.int32)
        # Require mildly balanced buckets (3..7 digits per bucket)
        if not (3 <= int(b.sum()) <= 7):
            continue
        diff = (b[:, None] != b[None, :]).astype(np.float64)
        cut = float(np.sum(np.triu(W_sym * diff, 1)))
        if cut > best_cut2:
            best_cut2 = cut
            best_b2 = b.copy()
    assert best_b2 is not None

    # 2. Exact global 4-coloring Max-4-Cut (g(0)=0, canonical prefix <= max+1 -> 34,105 assignments!)
    best_g4 = None
    best_cut4 = -1.0

    def _enum4(pos: int, cur: List[int], max_used: int) -> None:
        nonlocal best_cut4, best_g4
        if pos == 10:
            if max_used < 3:
                return
            counts = np.bincount(cur, minlength=4)
            if counts.min() < 2 or counts.max() > 3:
                return
            g = np.array(cur, dtype=np.int32)
            diff = (g[:, None] != g[None, :]).astype(np.float64)
            cut = float(np.sum(np.triu(W_sym * diff, 1)))
            if cut > best_cut4:
                best_cut4 = cut
                best_g4 = g.copy()
            return
        for c_val in range(min(4, max_used + 2)):
            cur.append(c_val)
            _enum4(pos + 1, cur, max(max_used, c_val))
            cur.pop()

    _enum4(1, [0], 0)
    assert best_g4 is not None

    # Top-5 frequent classes in dev_train for Part-B PriorFreqSplit
    counts_tr = np.bincount(y_train, minlength=10)
    top5 = set(np.argsort(-counts_tr)[:5].tolist())
    part_b_freq = np.array([1 if d in top5 else 0 for d in range(10)], dtype=np.int32)
    part_a_parity = np.array([d % 2 for d in range(10)], dtype=np.int32)
    part_a_mod4 = np.array([d % 4 for d in range(10)], dtype=np.int32)

    def cut_frac(part: np.ndarray) -> float:
        diff = (part[:, None] != part[None, :]).astype(np.float64)
        return float(np.sum(np.triu(W_sym * diff, 1))) / max(total_edge_w, 1e-12)

    # Top confused digit pairs for interpretability
    pairs_ranked = sorted(
        [(float(W_sym[i, j]), i, j) for i in range(10) for j in range(i + 1, 10)],
        reverse=True,
    )[:8]

    return {
        "confusion_matrix_sym": W_sym,
        "top_confused_digit_pairs": [{"pair": [i, j], "weight": w} for w, i, j in pairs_ranked],
        "part_1bit_A_parity": part_a_parity,
        "part_1bit_B_prior_freq": part_b_freq,
        "part_1bit_C_maxcut_2color": best_b2,
        "part_2bit_A_mod4": part_a_mod4,
        "part_2bit_C_maxcut_4color": best_g4,
        "cut_fraction_1bit_A_parity": cut_frac(part_a_parity),
        "cut_fraction_1bit_B_prior_freq": cut_frac(part_b_freq),
        "cut_fraction_1bit_C_maxcut": cut_frac(best_b2),
        "cut_fraction_2bit_A_mod4": cut_frac(part_a_mod4),
        "cut_fraction_2bit_C_maxcut": cut_frac(best_g4),
    }


def fit_pca_subspace(z_train: np.ndarray, d_vis: int, e_vis: float) -> Dict[str, np.ndarray]:
    center = z_train.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(z_train.T))
    axes = eigvecs[:, ::-1][:, :d_vis]  # (16, d_vis)
    proj = (z_train - center) @ axes
    u = proj * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8))
    joint = np.cov(np.column_stack([z_train, u]).T)
    return {
        "d_vis": np.array(d_vis),
        "e_vis": np.array(e_vis),
        "center": center,
        "axes": axes,
        "u_mean": u.mean(axis=0),
        "cross": joint[:16, 16:],
        "u_cov": joint[16:, 16:] + 1e-5 * np.eye(d_vis),
    }


def fit_imperfect_source_transition(
    clean_logits_train: np.ndarray,
    y_train: np.ndarray,
    partition_map: np.ndarray,
    n_parts: int,
) -> np.ndarray:
    """Empirical imperfect-source partition transition `T[c, m] = P(m_tx = m | Y_true = c)` on `dev_train`.
    Sender ONLY sees `q_src = softmax(clean_logits / 1.2)` (zero ground-truth access!).
    """
    q_src = softmax(clean_logits_train / 1.2, axis=1)
    bucket_mass = np.zeros((len(q_src), n_parts), dtype=np.float64)
    for m in range(n_parts):
        bucket_mass[:, m] = q_src[:, partition_map == m].sum(axis=1)
    m_tx = bucket_mass.argmax(axis=1)

    T = np.full((10, n_parts), 0.003, dtype=np.float64)  # Laplace smoothing
    for c in range(10):
        idx = y_train == c
        if np.any(idx):
            counts = np.bincount(m_tx[idx], minlength=n_parts).astype(np.float64)
            T[c] += counts
        T[c] /= T[c].sum()
    return T


def run_hybrid_partition_scheme(
    src_feats: Dict[str, np.ndarray],
    ch: Dict[str, np.ndarray],
    partition_map: np.ndarray,
    codebook_pm1: np.ndarray,  # (M_parts, d_prot) in {-1, +1}
    prot_coords: List[int],
    e_prot: float,
    pca_par: Dict[str, np.ndarray],
    T_src: np.ndarray,  # (10, M_parts)
    prot_scale_cal: float,
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    reader_blind: nn.Module,
    score_nat10: nn.Module,
    ctx_probs: np.ndarray,
    cal_par: Dict[str, object],
    pool: Dict[str, np.ndarray],
    grammar: HousePlateSequenceGrammar,
    render_posterior_images: bool = True,
) -> Dict[str, np.ndarray]:
    """Run equal-budget (`16` uses, `16.0` energy) imperfect-source hybrid protection + fair Bayesian RX."""
    z = src_feats["z"]
    N = len(z)
    n_parts, d_prot = codebook_pm1.shape
    d_vis = 16 - d_prot
    e_vis = 16.0 - e_prot
    assert abs((e_prot + e_vis) - 16.0) < 1e-12
    vis_coords = [j for j in range(16) if j not in set(prot_coords)]
    assert len(vis_coords) == d_vis

    # 1. Sender (`0` ground-truth access! Uses ONLY `clean_logits_r001(x)` and `z = Enc(x)`)
    q_src = softmax(src_feats["clean_logits_r001"] / 1.2, axis=1)
    bucket_mass = np.zeros((N, n_parts), dtype=np.float64)
    for m in range(n_parts):
        bucket_mass[:, m] = q_src[:, partition_map == m].sum(axis=1)
    m_tx = bucket_mass.argmax(axis=1)

    amp = math.sqrt(e_prot / float(d_prot))
    scaled_codebook = codebook_pm1 * amp  # each codeword has squared norm d_prot * (e_prot/d_prot) == e_prot!
    s_tx = scaled_codebook[m_tx]

    proj = (z - pca_par["center"]) @ pca_par["axes"]
    u_tx = proj * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8))

    tx = np.zeros((N, 16), dtype=np.float64)
    tx[:, prot_coords] = s_tx
    tx[:, vis_coords] = u_tx
    max_energy_err = float(np.max(np.abs(np.sum(tx ** 2, axis=1) - 16.0)))
    assert max_energy_err < 1e-11, f"Slot energy violation: {max_energy_err}"

    # 2. Physical Channel (exact same H and noise realization!)
    H = ch["H"]
    sigma = ch["sigma"]
    Y = H * tx + ch["noise"]

    # 3. Receiver Step A: Imperfect-source Bayesian log-likelihood from protected coordinates
    Yp = Y[:, prot_coords]   # (N, d_prot)
    Hp = H[:, prot_coords]   # (N, d_prot)
    # log P(Yp | m, Hp, sigma) = -||Yp - Hp * s_m||^2 / (2 sigma^2)
    diff_m = Yp[:, None, :] - Hp[:, None, :] * scaled_codebook[None, :, :]  # (N, M, d_prot)
    log_ch_m = -np.sum(diff_m ** 2, axis=2) / (2.0 * (sigma[:, None] ** 2))
    log_ch_m -= log_ch_m.max(axis=1, keepdims=True)
    # Marginalize over imperfect sender decision m using `T_src[c, m] = P(m_tx = m | Y = c)`:
    p_ch_m = np.exp(log_ch_m)
    lik_c = p_ch_m @ T_src.T  # (N, 10)
    log_lik_prot = prot_scale_cal * np.log(np.clip(lik_c, 1e-15, None))

    # 4. Receiver Step B: Linear MMSE latent reconstruction from `d_vis` PCA coordinates + unconditional Score_Nat10(gamma=0)
    Yv = Y[:, vis_coords]
    Hv = H[:, vis_coords]
    u_cov = pca_par["u_cov"]
    cross = pca_par["cross"]
    resid_v = Yv - Hv * pca_par["u_mean"][None, :]
    ch_v = u_cov[None, :, :] * Hv[:, None, :]
    reg_v = Hv[:, :, None] * ch_v + (sigma[:, None, None] ** 2) * np.eye(d_vis)[None, :, :]
    sol_v = np.linalg.solve(reg_v, resid_v[:, :, None]).squeeze(-1)
    z_mmse = pca_par["center"][None, :] + np.einsum("ij,nj->ni", cross, Hv * sol_v)
    # Note: E[z | Yv] = center + cross @ diag(Hv) @ (diag(Hv) u_cov diag(Hv) + sig^2 I)^{-1} (Yv - Hv u_mean). Exact!
    z_mmse_sph = z_mmse * (4.0 / np.maximum(np.linalg.norm(z_mmse, axis=1, keepdims=True), 1e-8))

    # Virtual isotropic/effective H for 16-D denoising refinement around z_mmse_sph
    snr_vis = np.mean((Hv / sigma[:, None]) ** 2, axis=1)
    sig_eff = 1.0 / np.sqrt(np.maximum(snr_vis * (d_vis / 16.0), 0.16))
    sig_eff = np.clip(sig_eff, 0.35, 1.55)
    H_ones = np.ones((N, 16), dtype=np.float64)
    z_unc0 = sample_diffusion_10class(score_nat10, z_mmse_sph, H_ones, sig_eff, np.zeros((N, 10)), gamma=0.0, v_init=z_mmse_sph)

    ev_mmse = evaluate_latents_on_readers(z_mmse_sph, src_feats, nets_r001, reader_blind)
    ev_unc0 = evaluate_latents_on_readers(z_unc0, src_feats, nets_r001, reader_blind)

    # First-pass slot posterior with initial ctx_probs, then 1-step plate neighbor belief propagation refinement!
    q_slot_no_ctx = softmax(
        apply_rx4_raw_logits(ev_mmse["logits_r001"], ev_unc0["logits_r001"], None, ch["snr_eff"], cal_par) + log_lik_prot,
        axis=1,
    )
    ctx_refined = grammar.extrinsic_priors(pool, q_slot_no_ctx)
    p_fused = apply_rx4(
        ev_mmse["logits_r001"],
        ev_unc0["logits_r001"],
        ctx_refined,
        ch["snr_eff"],
        cal_par["snr_quantiles"],  # type: ignore[arg-type]
        cal_par["w_rx4_mmse_unc0_ctx"],  # type: ignore[arg-type]
        extra_log_lik=log_lik_prot,
    )

    if render_posterior_images:
        z_gen = sample_diffusion_10class(score_nat10, z_mmse_sph, H_ones, sig_eff, p_fused, gamma=1.0, v_init=z_mmse_sph)
        ev_gen = evaluate_latents_on_readers(z_gen, src_feats, nets_r001, reader_blind)
    else:
        ev_gen = ev_unc0

    return {
        "probs": p_fused,
        "logits_blind": ev_gen["logits_blind"],
        "psnr": ev_gen["psnr"],
        "fdist": ev_gen["fdist"],
        "max_energy_err": np.array(max_energy_err),
    }


def apply_rx4_raw_logits(
    logits_mmse: np.ndarray,
    logits_unc0: np.ndarray,
    ctx_probs: np.ndarray | None,
    snr_eff: np.ndarray,
    cal_par: Dict[str, object],
) -> np.ndarray:
    qs = cal_par["snr_quantiles"]  # type: ignore[assignment]
    w_rx4 = cal_par["w_rx4_mmse_unc0_ctx"]  # type: ignore[assignment]
    tiers = snr_tier_indices(snr_eff, qs)
    a = w_rx4[tiers, 0][:, None]
    b = w_rx4[tiers, 1][:, None]
    tot = a * logits_mmse + b * logits_unc0
    if ctx_probs is not None:
        wc = w_rx4[tiers, 2][:, None]
        tot = tot + wc * np.log(np.clip(ctx_probs, 1e-8, 1.0))
    return tot


def run_plate_adaptive_power_scheme(
    src_feats: Dict[str, np.ndarray],
    ch: Dict[str, np.ndarray],
    pool: Dict[str, np.ndarray],
    pca14_slot0: Dict[str, np.ndarray],
    lat_prior: Dict[str, np.ndarray],
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    reader_blind: nn.Module,
    score_nat10: nn.Module,
    cal_par: Dict[str, object],
    grammar: HousePlateSequenceGrammar,
) -> Dict[str, np.ndarray]:
    """`TX2_PlateAdaptive_PowerAlloc_16L` (MOSAIC-style continuous importance power allocation):
    Strictly `16 L` uses and `16.0 L` total plate energy!
    Slot 0 spends `2` BPSK symbols (`energy 2.0`, leaving `14` PCA dims of `energy 14.0` on slot 0)
    to signal which slot `i* in {0..min(L-1, 3)}` on the plate had highest source visual entropy `H(q_src)`,
    boosting slot `i*`'s transmit energy by `+36%` (`+5.76` energy units) funded equally by the remaining `L-1` slots!
    """
    z = src_feats["z"]
    offsets = pool["plate_slot_offsets"]
    lens = pool["plate_lens"]
    N = len(z)
    q_src = softmax(src_feats["clean_logits_r001"] / 1.2, axis=1)
    ent_src = -np.sum(q_src * np.log(np.clip(q_src, 1e-12, 1.0)), axis=1)

    header_coords = [0, 8]
    vis14_coords = [j for j in range(16) if j not in (0, 8)]
    hdr_code = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)  # norm^2 == 2.0!

    tx = np.zeros((N, 16), dtype=np.float64)
    slot_scales = np.ones(N, dtype=np.float64)

    # Sender builds plate-level signal (`0` ground-truth access!)
    for m in range(len(lens)):
        s0, s1 = int(offsets[m]), int(offsets[m + 1])
        L = int(lens[m])
        i_star = int(np.argmax(ent_src[s0 : min(s1, s0 + 4)]))  # 2-bit index in 0..3
        # Energy allocation across slots 0..L-1 summing strictly to 16.0 * L:
        boost = 5.60
        e_slots = np.full(L, 16.0 - boost / float(L - 1), dtype=np.float64)
        e_slots[i_star] = 16.0 + boost
        assert abs(float(e_slots.sum()) - 16.0 * L) < 1e-11

        # Slot 0 carries 2.0-energy 2-bit BPSK header + (e_slots[0] - 2.0)-energy 14-D PCA latent!
        e0_vis = float(e_slots[0]) - 2.0
        assert e0_vis > 4.0
        proj0 = (z[s0] - pca14_slot0["center"]) @ pca14_slot0["axes"]
        u0 = proj0 * (math.sqrt(e0_vis) / max(float(np.linalg.norm(proj0)), 1e-8))
        tx[s0, header_coords] = hdr_code[i_star]
        tx[s0, vis14_coords] = u0

        for pos in range(1, L):
            scale_p = math.sqrt(float(e_slots[pos]) / 16.0)
            tx[s0 + pos] = z[s0 + pos] * scale_p
            slot_scales[s0 + pos] = scale_p

    # Verify exact plate-level energy == 16.0 * L across all plates!
    max_plate_e_err = 0.0
    for m in range(len(lens)):
        s0, s1 = int(offsets[m]), int(offsets[m + 1])
        L = int(lens[m])
        max_plate_e_err = max(max_plate_e_err, abs(float(np.sum(tx[s0:s1] ** 2)) - 16.0 * L))
    assert max_plate_e_err < 1e-10, f"Plate energy error: {max_plate_e_err}"

    # Channel transmission
    H = ch["H"]
    sigma = ch["sigma"]
    Y = H * tx + ch["noise"]

    # Receiver decodes 2-bit header on slot 0 from noisy `Y[s0, header_coords]` (NO magic unbilled knowledge of i*!)
    H_eff = H.copy()
    z_mmse_all = np.zeros((N, 16), dtype=np.float64)
    u_cov = pca14_slot0["u_cov"]
    cross = pca14_slot0["cross"]
    # Note: pca14_slot0 was fitted at e_vis=14.0; rescale gain by sqrt(e0_vis_rx / 14.0)
    for m in range(len(lens)):
        s0, s1 = int(offsets[m]), int(offsets[m + 1])
        L = int(lens[m])
        yh = Y[s0, header_coords]
        hh = H[s0, header_coords]
        valid_k = min(L, 4)
        d2 = np.sum((yh[None, :] - hh[None, :] * hdr_code[:valid_k]) ** 2, axis=1)
        i_hat = int(np.argmin(d2))

        boost = 5.60
        e_hat = np.full(L, 16.0 - boost / float(L - 1), dtype=np.float64)
        e_hat[i_hat] = 16.0 + boost

        # Reconstruct slot 0 from its 14 PCA dims
        g0 = math.sqrt((float(e_hat[0]) - 2.0) / 14.0)
        hv0 = H[s0, vis14_coords] * g0
        yv0 = Y[s0, vis14_coords]
        res0 = yv0 - hv0 * pca14_slot0["u_mean"]
        reg0 = (hv0[:, None] * u_cov * hv0[None, :]) + (sigma[s0] ** 2) * np.eye(14)
        sol0 = np.linalg.solve(reg0, res0)
        z0 = pca14_slot0["center"] + cross @ (hv0 * sol0)
        z_mmse_all[s0] = z0 * (4.0 / max(float(np.linalg.norm(z0)), 1e-8))
        H_eff[s0, header_coords] = 0.0
        H_eff[s0, vis14_coords] = H[s0, vis14_coords] * g0

        for pos in range(1, L):
            g_p = math.sqrt(float(e_hat[pos]) / 16.0)
            H_eff[s0 + pos] = H[s0 + pos] * g_p

    # Equalize slots pos >= 1 via Wiener MMSE with decoded effective gain H_eff
    pos_gt0 = pool["slot_pos"] > 0
    z_mmse_all[pos_gt0] = wiener_mmse_equalize(Y[pos_gt0], H_eff[pos_gt0], sigma[pos_gt0], lat_prior, sphere_project=True)

    snr_eff_tx2 = np.mean((H_eff / sigma[:, None]) ** 2, axis=1)
    sig_eff = np.clip(1.0 / np.sqrt(np.maximum(snr_eff_tx2, 0.16)), 0.35, 1.55)
    z_unc0 = sample_diffusion_10class(score_nat10, z_mmse_all, np.ones((N, 16)), sig_eff, np.zeros((N, 10)), gamma=0.0, v_init=z_mmse_all)

    ev_mmse = evaluate_latents_on_readers(z_mmse_all, src_feats, nets_r001, reader_blind)
    ev_unc0 = evaluate_latents_on_readers(z_unc0, src_feats, nets_r001, reader_blind)
    q_rx3_tx2 = apply_rx3(
        ev_mmse["logits_r001"],
        ev_unc0["logits_r001"],
        snr_eff_tx2,
        cal_par["snr_quantiles"],  # type: ignore[arg-type]
        cal_par["w_rx3_mmse_unc0"],  # type: ignore[arg-type]
    )
    ctx_tx2 = grammar.extrinsic_priors(pool, q_rx3_tx2)
    p_tx2 = apply_rx4(
        ev_mmse["logits_r001"],
        ev_unc0["logits_r001"],
        ctx_tx2,
        snr_eff_tx2,
        cal_par["snr_quantiles"],  # type: ignore[arg-type]
        cal_par["w_rx4_mmse_unc0_ctx"],  # type: ignore[arg-type]
    )
    z_gen = sample_diffusion_10class(score_nat10, z_mmse_all, np.ones((N, 16)), sig_eff, p_tx2, gamma=1.0, v_init=z_mmse_all)
    ev_gen = evaluate_latents_on_readers(z_gen, src_feats, nets_r001, reader_blind)
    return {
        "probs": p_tx2,
        "logits_blind": ev_gen["logits_blind"],
        "psnr": ev_gen["psnr"],
        "fdist": ev_gen["fdist"],
        "max_plate_energy_err": np.array(max_plate_e_err),
    }


# ---------------------------------------------------------------------------
# 6. Metrics, ECE, Plate-Clustered 10,000-Bootstrap & Empirical LP Ceiling
# ---------------------------------------------------------------------------
def compute_ece10(probs: np.ndarray, y_true: np.ndarray) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        if b == 0:
            m = (conf >= bins[b]) & (conf <= bins[b + 1])
        else:
            m = (conf > bins[b]) & (conf <= bins[b + 1])
        if np.any(m):
            ece += (np.sum(m) / float(len(y_true))) * abs(float(np.mean(correct[m]) - np.mean(conf[m])))
    return 100.0 * float(ece)


def build_plate_bootstrap_weights(n_plates: int, n_boot: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(SEED_BOOT)
    w = np.zeros((n_boot, n_plates), dtype=np.float64)
    draws = rng.integers(0, n_plates, size=(n_boot, n_plates), dtype=np.int32)
    for b in range(n_boot):
        w[b] = np.bincount(draws[b], minlength=n_plates)
    return w


def plate_cluster_ratio_ci(
    slot_num: np.ndarray,
    slot_den: np.ndarray,
    slot_plate_idx: np.ndarray,
    w_boot: np.ndarray,
    scale: float = 100.0,
) -> Tuple[float, float, float]:
    n_plates = w_boot.shape[1]
    p_num = np.bincount(slot_plate_idx, weights=slot_num, minlength=n_plates)
    p_den = np.bincount(slot_plate_idx, weights=slot_den, minlength=n_plates)
    est = scale * float(p_num.sum() / max(p_den.sum(), 1.0))
    b_vals = scale * (w_boot @ p_num) / np.maximum(w_boot @ p_den, 1.0)
    lo, hi = np.quantile(b_vals, [0.025, 0.975])
    return est, float(lo), float(hi)


def plate_cluster_paired_diff_ci(
    slot_corr_a: np.ndarray,
    slot_corr_b: np.ndarray,
    slot_mask: np.ndarray,
    slot_plate_idx: np.ndarray,
    w_boot: np.ndarray,
    scale: float = 100.0,
) -> Tuple[float, float, float]:
    n_plates = w_boot.shape[1]
    m_f = slot_mask.astype(np.float64)
    p_diff = np.bincount(slot_plate_idx, weights=(slot_corr_a - slot_corr_b) * m_f, minlength=n_plates)
    p_den = np.bincount(slot_plate_idx, weights=m_f, minlength=n_plates)
    est = scale * float(p_diff.sum() / max(p_den.sum(), 1.0))
    b_vals = scale * (w_boot @ p_diff) / np.maximum(w_boot @ p_den, 1.0)
    lo, hi = np.quantile(b_vals, [0.025, 0.975])
    return est, float(lo), float(hi)


def estimate_empirical_rx0_lp_bound(
    q_rx3_cal: np.ndarray,
    ctx_cal: np.ndarray,
    y_cal: np.ndarray,
    cal_conf_mask: np.ndarray,
    q_rx3_ev: np.ndarray,
    ctx_ev: np.ndarray,
    y_ev: np.ndarray,
    ev_conf_mask: np.ndarray,
) -> Dict[str, float]:
    """Apply `R020-Theorem-I` finite-class linear program on `DS-057`:
    Given observable receiver features `(q_RX3, P_ctx^rx)`, consider the 2-action / convex-randomized
    decision family interpolating between calibrated channel argmax `c_vis`, MAP argmax `c_map`, and second
    MAP rival `c_map2` across discretized `(D_conflict bin x visual confidence bin)` states (`4 x 4 = 16` states).
    Solve the LP maximizing conflict accuracy subject to normal-stratum loss <= 1.0 pp (both `dev_cal`-fitted
    deployable policy AND oracle-eval finite-state upper bound!).
    """
    def state_ids(q_vis: np.ndarray, ctx_p: np.ndarray, d_bins: np.ndarray, v_bins: np.ndarray) -> np.ndarray:
        dc = compute_deployable_conflict_score(q_vis, ctx_p)
        vc = q_vis.max(axis=1)
        b1 = np.clip(np.digitize(dc, d_bins), 0, 3)
        b2 = np.clip(np.digitize(vc, v_bins), 0, 3)
        return b1 * 4 + b2  # 0..15

    dc_cal = compute_deployable_conflict_score(q_rx3_cal, ctx_cal)
    vc_cal = q_rx3_cal.max(axis=1)
    d_bins = np.quantile(dc_cal, [0.25, 0.50, 0.75])
    v_bins = np.quantile(vc_cal, [0.25, 0.50, 0.75])

    def action_correct_matrix(q_vis: np.ndarray, ctx_p: np.ndarray, p_map: np.ndarray, y: np.ndarray) -> np.ndarray:
        # 3 basis actions per state: A0 = MAP argmax, A1 = pure visual argmax, A2 = top non-prior-mode visual digit
        c_map = p_map.argmax(axis=1)
        c_vis = q_vis.argmax(axis=1)
        q_masked = q_vis.copy()
        q_masked[np.arange(len(q_vis)), ctx_p.argmax(axis=1)] = -1.0
        c_anti = q_masked.argmax(axis=1)
        return np.column_stack([c_map == y, c_vis == y, c_anti == y]).astype(np.float64)

    p_map_cal = softmax(np.log(np.clip(q_rx3_cal, 1e-9, 1.0)) + np.log(np.clip(ctx_cal, 1e-9, 1.0)), axis=1)
    p_map_ev = softmax(np.log(np.clip(q_rx3_ev, 1e-9, 1.0)) + np.log(np.clip(ctx_ev, 1e-9, 1.0)), axis=1)

    s_cal = state_ids(q_rx3_cal, ctx_cal, d_bins, v_bins)
    s_ev = state_ids(q_rx3_ev, ctx_ev, d_bins, v_bins)
    A_cal = action_correct_matrix(q_rx3_cal, ctx_cal, p_map_cal, y_cal)
    A_ev = action_correct_matrix(q_rx3_ev, ctx_ev, p_map_ev, y_ev)

    def solve_lp_on(s_arr: np.ndarray, A_mat: np.ndarray, conf_m: np.ndarray, loss_cap_pp: float = 1.0) -> np.ndarray:
        # Variables: pi[s, a] for s=0..15, a=0..2 (48 vars)
        norm_m = ~conf_m
        n_conf = max(float(np.sum(conf_m)), 1.0)
        n_norm = max(float(np.sum(norm_m)), 1.0)
        base_norm_acc = float(np.mean(A_mat[norm_m, 0]))

        c_obj = np.zeros(48, dtype=np.float64)
        a_norm = np.zeros(48, dtype=np.float64)
        A_eq = np.zeros((16, 48), dtype=np.float64)
        b_eq = np.ones(16, dtype=np.float64)
        for s in range(16):
            A_eq[s, 3 * s : 3 * s + 3] = 1.0
            mc = (s_arr == s) & conf_m
            mn = (s_arr == s) & norm_m
            if np.any(mc):
                c_obj[3 * s : 3 * s + 3] = -A_mat[mc].sum(axis=0) / n_conf
            if np.any(mn):
                a_norm[3 * s : 3 * s + 3] = -A_mat[mn].sum(axis=0) / n_norm

        b_ub = np.array([-(base_norm_acc - loss_cap_pp / 100.0)], dtype=np.float64)
        res = linprog(c_obj, A_ub=a_norm[None, :], b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0.0, 1.0)] * 48, method="highs")
        assert res.success
        return res.x.reshape(16, 3)

    pi_cal = solve_lp_on(s_cal, A_cal, cal_conf_mask, 1.0)
    pi_oracle_ev = solve_lp_on(s_ev, A_ev, ev_conf_mask, 1.0)

    ev_scores_cal_policy = np.sum(pi_cal[s_ev] * A_ev, axis=1)
    ev_scores_oracle = np.sum(pi_oracle_ev[s_ev] * A_ev, axis=1)
    return {
        "cal_fitted_16state_LP_eval_conflict_acc_pct": 100.0 * float(np.mean(ev_scores_cal_policy[ev_conf_mask])),
        "cal_fitted_16state_LP_eval_normal_acc_pct": 100.0 * float(np.mean(ev_scores_cal_policy[~ev_conf_mask])),
        "oracle_eval_16state_LP_ceiling_conflict_acc_pct": 100.0 * float(np.mean(ev_scores_oracle[ev_conf_mask])),
        "oracle_eval_16state_LP_ceiling_normal_acc_pct": 100.0 * float(np.mean(ev_scores_oracle[~ev_conf_mask])),
    }


def main() -> None:
    t_start = time.time()
    firewall_cert = verify_holdout_firewall()
    cert_meta = json.loads((ROUND_DIR / "splits_exp2_cert.json").read_text(encoding="utf-8"))
    low_freq_3classes = set(int(c) for c in cert_meta["natural_low_frequency_3classes_locked_from_dev_train"])

    assert sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256
    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    nets_r001 = (
        r001_backbone.Reader().eval().requires_grad_(False),
        r001_backbone.Encoder().eval().requires_grad_(False),
        r001_backbone.Decoder().eval().requires_grad_(False),
        r001_backbone.Score().eval().requires_grad_(False),
    )
    for m, w in zip(nets_r001, ckpt["models"], strict=True):
        m.load_state_dict(w)

    train_pool = load_dev_pool("dev_train")
    cal_pool = load_dev_pool("dev_cal")
    eval_pool = load_dev_pool("dev_eval")
    print(
        f"[R020-EXP2] Loaded dev pools (holdout 0400 untouched): "
        f"train={len(train_pool['slot_digit'])} slots, cal={len(cal_pool['slot_digit'])} slots, eval={len(eval_pool['slot_digit'])} slots",
        flush=True,
    )

    # Step 1: Train independent `Reader_Blind` strictly on `dev_train`
    print("[R020-EXP2] Training independent blind readout CNN `Reader_Blind` on dev_train...", flush=True)
    reader_blind = train_blind_reader(train_pool["slot_rgb_std"], train_pool["slot_digit"])

    # Step 2: Extract frozen R001 source latents/readouts + blind clean readouts
    src_train = extract_source_features(nets_r001, reader_blind, train_pool)
    src_cal = extract_source_features(nets_r001, reader_blind, cal_pool)
    src_eval = extract_source_features(nets_r001, reader_blind, eval_pool)

    # Step 3: Fit `HousePlateSequenceGrammar` & train native 10-class `Score_Nat10` strictly on `dev_train`
    grammar = HousePlateSequenceGrammar(train_pool)
    nat_priors_train_clean = grammar.extrinsic_priors(train_pool, np.eye(10, dtype=np.float64)[train_pool["slot_digit"]])
    print("[R020-EXP2] Training native 10-class conditional diffusion `Score_Nat10` on dev_train latents...", flush=True)
    score_nat10 = train_score_nat10(src_train["z"], train_pool["slot_digit"], nat_priors_train_clean)
    lat_prior = fit_latent_gaussian_prior(src_train["z"])
    pca14_slot0 = fit_pca_subspace(src_train["z"], d_vis=14, e_vis=14.0)

    clean_r001_ev_acc = 100.0 * float(np.mean(src_eval["clean_logits_r001"].argmax(1) == eval_pool["slot_digit"]))
    clean_blind_ev_acc = 100.0 * float(np.mean(src_eval["clean_logits_blind"].argmax(1) == eval_pool["slot_digit"]))
    codec_r001_ev_acc = 100.0 * float(np.mean(src_eval["codec_logits_r001"].argmax(1) == eval_pool["slot_digit"]))
    codec_blind_ev_acc = 100.0 * float(np.mean(src_eval["codec_logits_blind"].argmax(1) == eval_pool["slot_digit"]))
    print(
        f"[R020-EXP2 Health] dev_eval Clean Reader_R001={clean_r001_ev_acc:.2f}% | Clean Reader_Blind={clean_blind_ev_acc:.2f}% | "
        f"Noiseless 16D Codec R001={codec_r001_ev_acc:.2f}% | Blind={codec_blind_ev_acc:.2f}%",
        flush=True,
    )

    # Step 4: Simulate paired C0 (AWGN) & C1 (Fading + 2-block Burst Erasure) across train, cal, eval
    channels_cfg = [("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)]
    ch_train, ch_cal, ch_eval = {}, {}, {}
    cal_par_by_ch: Dict[str, Dict[str, object]] = {}
    cal_inner_par_by_ch: Dict[str, Dict[str, object]] = {}
    q_rx3_eval_by_ch: Dict[str, np.ndarray] = {}
    p_rx4_train_by_ch: Dict[str, np.ndarray] = {}
    ctx_train_by_ch: Dict[str, np.ndarray] = {}

    # Pre-run base TX0 channel pass on train & cal for calibration and confusion-graph learning
    base_eval_cache: Dict[str, Dict[str, object]] = {}
    for ch_name, is_fb, off in channels_cfg:
        ch_tr = simulate_channel(len(train_pool["slot_digit"]), is_fb, SEED_MAIN + off + 1)
        ch_ca = simulate_channel(len(cal_pool["slot_digit"]), is_fb, SEED_MAIN + off + 2)
        ch_ev = simulate_channel(len(eval_pool["slot_digit"]), is_fb, SEED_MAIN + off + 3)
        ch_train[ch_name], ch_cal[ch_name], ch_eval[ch_name] = ch_tr, ch_ca, ch_ev

        # Fit RX3 & RX4 on dev_cal!
        Y_ca = ch_ca["H"] * src_cal["z"] + ch_ca["noise"]
        z_mmse_ca = wiener_mmse_equalize(Y_ca, ch_ca["H"], ch_ca["sigma"], lat_prior)
        z_unc0_ca = sample_diffusion_10class(score_nat10, Y_ca, ch_ca["H"], ch_ca["sigma"], np.zeros((len(Y_ca), 10)), gamma=0.0)
        ev_mmse_ca = evaluate_latents_on_readers(z_mmse_ca, src_cal, nets_r001, reader_blind)
        ev_unc0_ca = evaluate_latents_on_readers(z_unc0_ca, src_cal, nets_r001, reader_blind)

        # First pass neighbor likelihoods from softmax(0.5*(mmse+unc0)/2.0) -> fit RX3 -> refine billed ctx_ca -> fit RX4!
        q_init_ca = softmax(0.25 * (ev_mmse_ca["logits_r001"] + ev_unc0_ca["logits_r001"]), axis=1)
        ctx_ca_init = grammar.extrinsic_priors(cal_pool, q_init_ca)
        cpar0 = fit_visual_and_csimap_calibrators(
            ev_mmse_ca["logits_r001"],
            ev_unc0_ca["logits_r001"],
            np.log(np.clip(ctx_ca_init, 1e-8, 1.0)),
            ch_ca["snr_eff"],
            cal_pool["slot_digit"],
        )
        q_rx3_ca = apply_rx3(
            ev_mmse_ca["logits_r001"],
            ev_unc0_ca["logits_r001"],
            ch_ca["snr_eff"],
            cpar0["snr_quantiles"],  # type: ignore[arg-type]
            cpar0["w_rx3_mmse_unc0"],  # type: ignore[arg-type]
        )
        ctx_ca = grammar.extrinsic_priors(cal_pool, q_rx3_ca)
        cpar = fit_visual_and_csimap_calibrators(
            ev_mmse_ca["logits_r001"],
            ev_unc0_ca["logits_r001"],
            np.log(np.clip(ctx_ca, 1e-8, 1.0)),
            ch_ca["snr_eff"],
            cal_pool["slot_digit"],
        )
        cal_par_by_ch[ch_name] = cpar

        # Inner-crop receiver-only calibrator (`RX5_LocalInnerCrop_CSIMAP`) on dev_cal
        ev_mmse_ca_in = evaluate_latents_on_readers(z_mmse_ca, src_cal, nets_r001, reader_blind, inner_crop_only=True)
        ev_unc0_ca_in = evaluate_latents_on_readers(z_unc0_ca, src_cal, nets_r001, reader_blind, inner_crop_only=True)
        cal_inner_par_by_ch[ch_name] = fit_visual_and_csimap_calibrators(
            ev_mmse_ca_in["logits_r001"],
            ev_unc0_ca_in["logits_r001"],
            np.log(np.clip(ctx_ca, 1e-8, 1.0)),
            ch_ca["snr_eff"],
            cal_pool["slot_digit"],
        )

        # Evaluate dev_train RX4 posteriors strictly on dev_train to build confusion graph W_{c,c'}!
        Y_tr = ch_tr["H"] * src_train["z"] + ch_tr["noise"]
        z_mmse_tr = wiener_mmse_equalize(Y_tr, ch_tr["H"], ch_tr["sigma"], lat_prior)
        z_unc0_tr = sample_diffusion_10class(score_nat10, Y_tr, ch_tr["H"], ch_tr["sigma"], np.zeros((len(Y_tr), 10)), gamma=0.0)
        ev_mmse_tr = evaluate_latents_on_readers(z_mmse_tr, src_train, nets_r001, reader_blind)
        ev_unc0_tr = evaluate_latents_on_readers(z_unc0_tr, src_train, nets_r001, reader_blind)
        q_tr_vis = softmax(0.30 * (ev_mmse_tr["logits_r001"] + ev_unc0_tr["logits_r001"]), axis=1)
        ctx_tr = grammar.extrinsic_priors(train_pool, q_tr_vis)
        p_tr_map = softmax(0.30 * (ev_mmse_tr["logits_r001"] + ev_unc0_tr["logits_r001"]) + np.log(np.clip(ctx_tr, 1e-8, 1.0)), axis=1)
        p_rx4_train_by_ch[ch_name] = p_tr_map
        ctx_train_by_ch[ch_name] = ctx_tr

        # Precompute base TX0 evaluations on dev_eval
        Y_ev = ch_ev["H"] * src_eval["z"] + ch_ev["noise"]
        z_mmse_ev = wiener_mmse_equalize(Y_ev, ch_ev["H"], ch_ev["sigma"], lat_prior)
        z_unc0_ev = sample_diffusion_10class(score_nat10, Y_ev, ch_ev["H"], ch_ev["sigma"], np.zeros((len(Y_ev), 10)), gamma=0.0)
        ev_raw_ev = evaluate_latents_on_readers(Y_ev, src_eval, nets_r001, reader_blind)
        ev_mmse_ev = evaluate_latents_on_readers(z_mmse_ev, src_eval, nets_r001, reader_blind)
        ev_unc0_ev = evaluate_latents_on_readers(z_unc0_ev, src_eval, nets_r001, reader_blind)
        q_rx3_ev = apply_rx3(
            ev_mmse_ev["logits_r001"],
            ev_unc0_ev["logits_r001"],
            ch_ev["snr_eff"],
            cpar["snr_quantiles"],  # type: ignore[arg-type]
            cpar["w_rx3_mmse_unc0"],  # type: ignore[arg-type]
        )
        ctx_ev = grammar.extrinsic_priors(eval_pool, q_rx3_ev)
        q_rx3_eval_by_ch[ch_name] = q_rx3_ev
        base_eval_cache[ch_name] = {
            "Y_ca": Y_ca,
            "q_rx3_ca": q_rx3_ca,
            "ctx_ca": ctx_ca,
            "Y_ev": Y_ev,
            "z_mmse_ev": z_mmse_ev,
            "z_unc0_ev": z_unc0_ev,
            "ev_raw_ev": ev_raw_ev,
            "ev_mmse_ev": ev_mmse_ev,
            "ev_unc0_ev": ev_unc0_ev,
            "q_rx3_ev": q_rx3_ev,
            "ctx_ev": ctx_ev,
        }

    # Step 5 (Part A): 3-Tier Mask-Leakage Audit
    print("[R020-EXP2] Running Part A 3-tier mask & metadata leakage audit...", flush=True)
    leakage_audit = run_mask_leakage_audit(
        train_pool,
        eval_pool,
        grammar,
        q_rx3_eval_by_ch["C0_AWGN"],
        q_rx3_eval_by_ch["C1_Fading_BurstErasure"],
    )

    # Step 6: Learn Confusion-Graph Max-Cut 2-Coloring & 4-Coloring strictly on `dev_train`
    part_info = learn_confusion_maxcut_partitions(
        train_pool["slot_digit"],
        p_rx4_train_by_ch["C0_AWGN"],
        p_rx4_train_by_ch["C1_Fading_BurstErasure"],
        0.5 * (ctx_train_by_ch["C0_AWGN"] + ctx_train_by_ch["C1_Fading_BurstErasure"]),
    )
    print(
        f"[R020-EXP2] Learned dev_train Confusion Max-Cut partitions: "
        f"1-bit MaxCut={part_info['part_1bit_C_maxcut_2color'].tolist()} (cut={100*part_info['cut_fraction_1bit_C_maxcut']:.1f}% vs "
        f"Parity={100*part_info['cut_fraction_1bit_A_parity']:.1f}%, PriorFreq={100*part_info['cut_fraction_1bit_B_prior_freq']:.1f}%) | "
        f"2-bit MaxCut={part_info['part_2bit_C_maxcut_4color'].tolist()} (cut={100*part_info['cut_fraction_2bit_C_maxcut']:.1f}% vs "
        f"Mod4={100*part_info['cut_fraction_2bit_A_mod4']:.1f}%)",
        flush=True,
    )

    # Pre-fit imperfect-source transitions on dev_train + select power splits & prot_scale strictly on dev_cal!
    code_1bit = np.array([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]], dtype=np.float64)  # (2, 4) d_min=4
    coords_1bit = [0, 4, 8, 12]  # 1 symbol in each of 4 non-adjacent sub-blocks (survives ANY 2-block burst with >=3 symbols!)
    code_2bit = build_code62_d4_codebook()  # (4, 6) d_min=4
    coords_2bit = [0, 2, 4, 8, 10, 12]  # 1 symbol across 6 sub-blocks (survives ANY 2-block burst with >=4 symbols!)
    code_4bit = build_hamming84_codebook()  # (10, 8) d_min=4
    coords_4bit_interleaved = [0, 2, 4, 6, 8, 10, 12, 14]  # 1 symbol in each of all 8 sub-blocks!

    T_1a = fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], part_info["part_1bit_A_parity"], 2)
    T_1b = fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], part_info["part_1bit_B_prior_freq"], 2)
    T_1c = fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], part_info["part_1bit_C_maxcut_2color"], 2)
    T_2a = fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], part_info["part_2bit_A_mod4"], 4)
    T_2c = fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], part_info["part_2bit_C_maxcut_4color"], 4)
    T_4f = fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], np.arange(10, dtype=np.int32), 10)

    # Calibrate `(e_prot, prot_scale)` strictly on `dev_cal` (pooled across C0+C1 dev_cal utility = overall_acc + 0.5*conflict_acc - 0.5*fdist)!
    def select_hybrid_hyperparams_on_cal(
        part_map: np.ndarray,
        codebook: np.ndarray,
        p_coords: List[int],
        T_mat: np.ndarray,
        e_grid: List[float],
    ) -> Tuple[float, float, Dict[str, np.ndarray]]:
        d_vis = 16 - codebook.shape[1]
        best_score = -1e9
        best_tuple = (e_grid[0], 1.0, fit_pca_subspace(src_train["z"], d_vis, 16.0 - e_grid[0]))
        for ep in e_grid:
            pca_p = fit_pca_subspace(src_train["z"], d_vis, 16.0 - ep)
            for p_scale in (0.65, 1.00, 1.35):
                util = 0.0
                for ch_name, _, _ in channels_cfg:
                    cpar = cal_par_by_ch[ch_name]
                    bca = base_eval_cache[ch_name]
                    out_ca = run_hybrid_partition_scheme(
                        src_cal,
                        ch_cal[ch_name],
                        part_map,
                        codebook,
                        p_coords,
                        ep,
                        pca_p,
                        T_mat,
                        p_scale,
                        nets_r001,
                        reader_blind,
                        score_nat10,
                        bca["ctx_ca"],  # type: ignore[arg-type]
                        cpar,
                        cal_pool,
                        grammar,
                        render_posterior_images=False,
                    )
                    pred = out_ca["probs"].argmax(axis=1)
                    y_ca = cal_pool["slot_digit"]
                    dc_ca = compute_deployable_conflict_score(bca["q_rx3_ca"], bca["ctx_ca"])  # type: ignore[arg-type]
                    conf_ca = dc_ca >= float(cpar["tau_conflict_80pct"])
                    acc_all = float(np.mean(pred == y_ca))
                    acc_conf = float(np.mean(pred[conf_ca] == y_ca[conf_ca]))
                    util += acc_all + 0.35 * acc_conf - 0.35 * float(np.mean(out_ca["fdist"]))
                if util > best_score:
                    best_score = util
                    best_tuple = (ep, p_scale, pca_p)
        return best_tuple

    print("[R020-EXP2] Selecting protection power splits (E_prot, E_vis) strictly on dev_cal...", flush=True)
    ep_1b, ps_1b, pca_1b = select_hybrid_hyperparams_on_cal(part_info["part_1bit_C_maxcut_2color"], code_1bit, coords_1bit, T_1c, [2.0, 3.2, 4.4])
    ep_2b, ps_2b, pca_2b = select_hybrid_hyperparams_on_cal(part_info["part_2bit_C_maxcut_4color"], code_2bit, coords_2bit, T_2c, [3.6, 4.8, 6.0])
    ep_4b, ps_4b, pca_4b = select_hybrid_hyperparams_on_cal(np.arange(10, dtype=np.int32), code_4bit, coords_4bit_interleaved, T_4f, [5.5, 7.0, 8.0])
    pca_8_legacy = fit_pca_subspace(src_train["z"], 8, 8.0)

    # Step 7: Full Paired Evaluation on `dev_eval` (`1,000` plates, `2,718` slots) across C0 & C1!
    w_boot = build_plate_bootstrap_weights(len(eval_pool["plate_lens"]), n_boot=10000)
    y_ev = eval_pool["slot_digit"]
    p_idx_ev = eval_pool["slot_plate_idx"]
    offsets_ev = eval_pool["plate_slot_offsets"]
    n_plates_ev = len(eval_pool["plate_lens"])
    lowfreq_mask_ev = np.isin(y_ev, list(low_freq_3classes))

    ctx_clean_diag_ev = grammar.extrinsic_priors(eval_pool, np.eye(10, dtype=np.float64)[y_ev])
    ctx_neutral_ev = np.full((len(y_ev), 10), 0.10, dtype=np.float64)

    all_arm_rows: List[Dict[str, object]] = []
    all_ctx_rows: List[Dict[str, object]] = []
    pareto_rows: List[Dict[str, object]] = []
    plate_csv_rows: List[Dict[str, object]] = []
    channel_summaries: Dict[str, Dict[str, object]] = {}

    for ch_name, is_fb, off in channels_cfg:
        print(f"[R020-EXP2] Running full Part B & Part C evaluation on {ch_name}...", flush=True)
        ch_ev = ch_eval[ch_name]
        cpar = cal_par_by_ch[ch_name]
        cpar_in = cal_inner_par_by_ch[ch_name]
        bev = base_eval_cache[ch_name]

        Y_ev = bev["Y_ev"]  # type: ignore[assignment]
        z_mmse_ev = bev["z_mmse_ev"]  # type: ignore[assignment]
        z_unc0_ev = bev["z_unc0_ev"]  # type: ignore[assignment]
        ev_raw_ev = bev["ev_raw_ev"]  # type: ignore[assignment]
        ev_mmse_ev = bev["ev_mmse_ev"]  # type: ignore[assignment]
        ev_unc0_ev = bev["ev_unc0_ev"]  # type: ignore[assignment]
        q_rx3_ev = bev["q_rx3_ev"]  # type: ignore[assignment]
        ctx_ev = bev["ctx_ev"]  # type: ignore[assignment]

        # Define the 4 strata masks on dev_eval:
        d_conf_ev = compute_deployable_conflict_score(q_rx3_ev, ctx_ev)
        tau_cal = float(cpar["tau_conflict_80pct"])
        cal_conf_mask = d_conf_ev >= tau_cal
        # Post-hoc true conflict diagnostic stratum: ground truth != prior mode AND prior assigns < 0.10 to true digit
        true_conf_mask = (y_ev != ctx_ev.argmax(axis=1)) & (ctx_ev[np.arange(len(y_ev)), y_ev] < 0.10)

        # ---- Part B: Paired Context Interventions at Fixed `(x, H, sigma, noise)` ----
        rng_ctx = np.random.default_rng(SEED_MAIN + off + 77)
        shuf_perm = rng_ctx.permutation(len(y_ev))
        ctx_shuffled_ev = ctx_ev[shuf_perm]

        # Controlled misleading context: move each slot's natural sorted prior weights so max weight lands on strongest wrong digit!
        ctx_misleading_ev = ctx_ev.copy()
        for i in range(len(y_ev)):
            yt = int(y_ev[i])
            best_pos = int(np.argmax(ctx_misleading_ev[i]))
            if best_pos == yt:
                # Swap prior mass of yt with the highest-prior non-truth rival digit
                tmp = ctx_misleading_ev[i].copy()
                tmp[yt] = -1.0
                rival = int(np.argmax(tmp))
                ctx_misleading_ev[i, yt], ctx_misleading_ev[i, rival] = ctx_misleading_ev[i, rival], ctx_misleading_ev[i, yt]

        ctx_variants = [
            ("Ctx_Neutral_Uniform10", ctx_neutral_ev),
            ("Ctx_Natural_Billed_RX", ctx_ev),
            ("Ctx_Natural_CleanDiag", ctx_clean_diag_ev),
            ("Ctx_Shuffled_CrossPlate", ctx_shuffled_ev),
            ("Ctx_Misleading_Controlled", ctx_misleading_ev),
        ]

        # Baseline reference for Right->Wrong / Wrong->Right overwrites: unconditional `Score_Nat10 (gamma=0)` (`z_unc0_ev`)!
        base_unc_corr = ev_unc0_ev["logits_r001"].argmax(axis=1) == y_ev
        base_mmse_corr = ev_mmse_ev["logits_r001"].argmax(axis=1) == y_ev

        ctx_intervention_summary: List[Dict[str, object]] = []
        gen_nat10_billed_cache: Dict[float, Dict[str, np.ndarray]] = {}

        for model_tag, s_net, g_val in [
            ("Score_Nat10_CFG2", score_nat10, 2.0),
            ("Score_Nat10_Post1", score_nat10, 1.0),
            ("Score_R001_CFG2", nets_r001[3], 2.0),
        ]:
            for ctx_tag, c_mat in ctx_variants:
                z_g = sample_diffusion_10class(s_net, Y_ev, ch_ev["H"], ch_ev["sigma"], c_mat, gamma=g_val)
                ev_g = evaluate_latents_on_readers(z_g, src_eval, nets_r001, reader_blind)
                if s_net is score_nat10 and ctx_tag == "Ctx_Natural_Billed_RX":
                    gen_nat10_billed_cache[g_val] = ev_g

                probs_g = softmax(ev_g["logits_r001"], axis=1)
                corr_g = probs_g.argmax(axis=1) == y_ev
                corr_blind = ev_g["logits_blind"].argmax(axis=1) == y_ev
                agree_msg_pix = probs_g.argmax(axis=1) == ev_g["logits_blind"].argmax(axis=1)

                row_c: Dict[str, object] = {
                    "channel": ch_name,
                    "generator": model_tag,
                    "guidance_gamma": g_val,
                    "context_mode": ctx_tag,
                    "overall_top1_pct": 100.0 * float(np.mean(corr_g)),
                    "overall_blind_pixel_top1_pct": 100.0 * float(np.mean(corr_blind)),
                    "msg_pixel_consistency_pct": 100.0 * float(np.mean(agree_msg_pix)),
                    "psnr_db": float(np.mean(ev_g["psnr"])),
                    "feature_distance_F": float(np.mean(ev_g["fdist"])),
                }
                for g_label, g_mask in [
                    ("overall", np.ones(len(y_ev), dtype=bool)),
                    ("cal_conflict", cal_conf_mask),
                    ("true_conflict_diag", true_conf_mask),
                    ("natural_lowfreq_class", lowfreq_mask_ev),
                ]:
                    denom = int(np.sum(g_mask))
                    r2w_unc = int(np.sum(base_unc_corr[g_mask] & (~corr_g[g_mask])))
                    w2r_unc = int(np.sum((~base_unc_corr[g_mask]) & corr_g[g_mask]))
                    r2w_mmse = int(np.sum(base_mmse_corr[g_mask] & (~corr_g[g_mask])))
                    w2r_mmse = int(np.sum((~base_mmse_corr[g_mask]) & corr_g[g_mask]))
                    row_c[f"{g_label}_denom"] = denom
                    row_c[f"{g_label}_top1_pct"] = 100.0 * float(np.mean(corr_g[g_mask]))
                    row_c[f"{g_label}_blind_top1_pct"] = 100.0 * float(np.mean(corr_blind[g_mask]))
                    row_c[f"{g_label}_vs_gamma0_r2w_count"] = r2w_unc
                    row_c[f"{g_label}_vs_gamma0_w2r_count"] = w2r_unc
                    row_c[f"{g_label}_vs_gamma0_net_pp"] = 100.0 * float(w2r_unc - r2w_unc) / max(denom, 1)
                    row_c[f"{g_label}_vs_mmse_r2w_count"] = r2w_mmse
                    row_c[f"{g_label}_vs_mmse_w2r_count"] = w2r_mmse
                    row_c[f"{g_label}_vs_mmse_net_pp"] = 100.0 * float(w2r_mmse - r2w_mmse) / max(denom, 1)

                ctx_intervention_summary.append(row_c)
                all_ctx_rows.append(row_c)

        # Also run gamma=0.5 and gamma=1.5 for Score_Nat10 billed context (4-stage sweep)
        for g_extra in (0.5, 1.5):
            z_ge = sample_diffusion_10class(score_nat10, Y_ev, ch_ev["H"], ch_ev["sigma"], ctx_ev, gamma=g_extra)
            gen_nat10_billed_cache[g_extra] = evaluate_latents_on_readers(z_ge, src_eval, nets_r001, reader_blind)

        # 2x3x3 Causal Interaction Table: Prior Sharpness (Low/High median split) x SNR_eff (3 terciles) x Gamma {0, 1, 2}
        prior_peak = ctx_ev.max(axis=1)
        med_peak = float(np.median(prior_peak))
        uniq_snr = np.sort(np.unique(ch_ev["snr_eff"]))
        if len(uniq_snr) == 3:
            snr_masks = [
                ("low_SNR", ch_ev["snr_eff"] == uniq_snr[0]),
                ("mid_SNR", ch_ev["snr_eff"] == uniq_snr[1]),
                ("high_SNR", ch_ev["snr_eff"] == uniq_snr[2]),
            ]
        else:
            snr_t33, snr_t67 = np.quantile(ch_ev["snr_eff"], [1.0 / 3.0, 2.0 / 3.0])
            snr_masks = [
                ("low_SNR", ch_ev["snr_eff"] <= snr_t33),
                ("mid_SNR", (ch_ev["snr_eff"] > snr_t33) & (ch_ev["snr_eff"] <= snr_t67)),
                ("high_SNR", ch_ev["snr_eff"] > snr_t67),
            ]
        interaction_cells = []
        for p_lbl, p_m in [("low_prior_sharpness", prior_peak <= med_peak), ("high_prior_sharpness", prior_peak > med_peak)]:
            for s_lbl, s_m in snr_masks:
                cell_m = p_m & s_m
                c0_acc = 100.0 * float(np.mean(base_unc_corr[cell_m]))
                c1_acc = 100.0 * float(np.mean((gen_nat10_billed_cache[1.0]["logits_r001"].argmax(1) == y_ev)[cell_m]))
                c2_acc = 100.0 * float(np.mean((gen_nat10_billed_cache[2.0]["logits_r001"].argmax(1) == y_ev)[cell_m]))
                cell_conf = cell_m & cal_conf_mask
                interaction_cells.append({
                    "prior_bin": p_lbl,
                    "snr_bin": s_lbl,
                    "n_slots": int(np.sum(cell_m)),
                    "n_cal_conflict": int(np.sum(cell_conf)),
                    "gamma0_top1_pct": c0_acc,
                    "gamma1_top1_pct": c1_acc,
                    "gamma2_top1_pct": c2_acc,
                    "cal_conflict_gamma0_pct": 100.0 * float(np.mean(base_unc_corr[cell_conf])) if np.any(cell_conf) else None,
                    "cal_conflict_gamma2_pct": 100.0 * float(np.mean((gen_nat10_billed_cache[2.0]["logits_r001"].argmax(1) == y_ev)[cell_conf])) if np.any(cell_conf) else None,
                })

        # ---- Part C: Strong Receiver Opponents vs Equal-Budget (16-Use, 16.0-Energy) Ambiguity Protection ----
        # 1. Zero-TX-Change (`TX0`) Strong Receiver Opponents
        z_r001_g2 = sample_diffusion_10class(nets_r001[3], Y_ev, ch_ev["H"], ch_ev["sigma"], ctx_ev, gamma=2.0)
        ev_r001_g2 = evaluate_latents_on_readers(z_r001_g2, src_eval, nets_r001, reader_blind)

        # RX4_CSICal_MAP_Fusion (+ 1-step joint plate belief refinement + posterior-conditioned image rendering!)
        p_rx4_init = apply_rx4(
            ev_mmse_ev["logits_r001"],
            ev_unc0_ev["logits_r001"],
            ctx_ev,
            ch_ev["snr_eff"],
            cpar["snr_quantiles"],  # type: ignore[arg-type]
            cpar["w_rx4_mmse_unc0_ctx"],  # type: ignore[arg-type]
        )
        ctx_ev_refined = grammar.extrinsic_priors(eval_pool, q_rx3_ev)
        p_rx4 = apply_rx4(
            ev_mmse_ev["logits_r001"],
            ev_unc0_ev["logits_r001"],
            ctx_ev_refined,
            ch_ev["snr_eff"],
            cpar["snr_quantiles"],  # type: ignore[arg-type]
            cpar["w_rx4_mmse_unc0_ctx"],  # type: ignore[arg-type]
        )
        z_rx4_img = sample_diffusion_10class(score_nat10, Y_ev, ch_ev["H"], ch_ev["sigma"], p_rx4, gamma=1.0)
        ev_rx4_img = evaluate_latents_on_readers(z_rx4_img, src_eval, nets_r001, reader_blind)

        # RX5_LocalInnerCrop_CSIMAP (receiver-only border-bleed crop + CSI-MAP)
        ev_mmse_in = evaluate_latents_on_readers(z_mmse_ev, src_eval, nets_r001, reader_blind, inner_crop_only=True)
        ev_unc0_in = evaluate_latents_on_readers(z_unc0_ev, src_eval, nets_r001, reader_blind, inner_crop_only=True)
        q_rx5_vis = apply_rx3(
            ev_mmse_in["logits_r001"],
            ev_unc0_in["logits_r001"],
            ch_ev["snr_eff"],
            cpar_in["snr_quantiles"],  # type: ignore[arg-type]
            cpar_in["w_rx3_mmse_unc0"],  # type: ignore[arg-type]
        )
        ctx_rx5 = grammar.extrinsic_priors(eval_pool, q_rx5_vis)
        p_rx5 = apply_rx4(
            ev_mmse_in["logits_r001"],
            ev_unc0_in["logits_r001"],
            ctx_rx5,
            ch_ev["snr_eff"],
            cpar_in["snr_quantiles"],  # type: ignore[arg-type]
            cpar_in["w_rx4_mmse_unc0_ctx"],  # type: ignore[arg-type]
        )
        z_rx5_img = sample_diffusion_10class(score_nat10, Y_ev, ch_ev["H"], ch_ev["sigma"], p_rx5, gamma=1.0)
        ev_rx5_img = evaluate_latents_on_readers(z_rx5_img, src_eval, nets_r001, reader_blind)

        # RX6_Deployable_PriorGating_Gen (gates prior weight to 0 on cal-frozen conflict slots `cal_conf_mask`!)
        p_rx6 = np.where(cal_conf_mask[:, None], q_rx3_ev, p_rx4)
        ctx_rx6_gen = np.where(cal_conf_mask[:, None], 0.0, p_rx4)
        # On gated slots ctx_rx6_gen==0 so gamma=1.0 reduces identically to unconditional Score_Nat10(gamma=0)!
        z_rx6_img = np.where(cal_conf_mask[:, None], z_unc0_ev, z_rx4_img)
        ev_rx6_img = evaluate_latents_on_readers(z_rx6_img, src_eval, nets_r001, reader_blind)

        # Empirical Finite-Class LP Ceiling on TX0 (`R020-Theorem-I` empirical verification)
        dc_ca_here = compute_deployable_conflict_score(bev["q_rx3_ca"], bev["ctx_ca"])  # type: ignore[arg-type]
        lp_emp = estimate_empirical_rx0_lp_bound(
            bev["q_rx3_ca"],  # type: ignore[arg-type]
            bev["ctx_ca"],  # type: ignore[arg-type]
            cal_pool["slot_digit"],
            dc_ca_here >= tau_cal,
            q_rx3_ev,
            ctx_ev,
            y_ev,
            cal_conf_mask,
        )

        # 2. Matched-Budget (`16` Uses, `16.0` Energy) Imperfect-Source Sender + Fair Bayesian Receiver Schemes
        out_tx2 = run_plate_adaptive_power_scheme(
            src_eval, ch_ev, eval_pool, pca14_slot0, lat_prior, nets_r001, reader_blind, score_nat10, cpar, grammar
        )
        out_tx3_a = run_hybrid_partition_scheme(
            src_eval, ch_ev, part_info["part_1bit_A_parity"], code_1bit, coords_1bit, ep_1b, pca_1b, T_1a, ps_1b,
            nets_r001, reader_blind, score_nat10, ctx_ev, cpar, eval_pool, grammar, render_posterior_images=True
        )
        out_tx3_b = run_hybrid_partition_scheme(
            src_eval, ch_ev, part_info["part_1bit_B_prior_freq"], code_1bit, coords_1bit, ep_1b, pca_1b, T_1b, ps_1b,
            nets_r001, reader_blind, score_nat10, ctx_ev, cpar, eval_pool, grammar, render_posterior_images=True
        )
        out_tx3_c = run_hybrid_partition_scheme(
            src_eval, ch_ev, part_info["part_1bit_C_maxcut_2color"], code_1bit, coords_1bit, ep_1b, pca_1b, T_1c, ps_1b,
            nets_r001, reader_blind, score_nat10, ctx_ev, cpar, eval_pool, grammar, render_posterior_images=True
        )
        out_tx4_a = run_hybrid_partition_scheme(
            src_eval, ch_ev, part_info["part_2bit_A_mod4"], code_2bit, coords_2bit, ep_2b, pca_2b, T_2a, ps_2b,
            nets_r001, reader_blind, score_nat10, ctx_ev, cpar, eval_pool, grammar, render_posterior_images=True
        )
        out_tx4_c = run_hybrid_partition_scheme(
            src_eval, ch_ev, part_info["part_2bit_C_maxcut_4color"], code_2bit, coords_2bit, ep_2b, pca_2b, T_2c, ps_2b,
            nets_r001, reader_blind, score_nat10, ctx_ev, cpar, eval_pool, grammar, render_posterior_images=True
        )
        out_tx1_fair = run_hybrid_partition_scheme(
            src_eval, ch_ev, np.arange(10, dtype=np.int32), code_4bit, coords_4bit_interleaved, ep_4b, pca_4b, T_4f, ps_4b,
            nets_r001, reader_blind, score_nat10, ctx_ev, cpar, eval_pool, grammar, render_posterior_images=True
        )

        # Legacy R004-style `TX1_Legacy_Uninterleaved_Blind8_PCA8` (contiguous 0..7 Hamming, 8.0+8.0 energy, ignores ctx & C_src)
        sender_hard = src_eval["clean_logits_r001"].argmax(axis=1)
        proj8_leg = (src_eval["z"] - pca_8_legacy["center"]) @ pca_8_legacy["axes"]
        u8_leg = proj8_leg * (math.sqrt(8.0) / np.maximum(np.linalg.norm(proj8_leg, axis=1, keepdims=True), 1e-8))
        tx_leg = np.column_stack([code_4bit[sender_hard], u8_leg])
        assert np.max(np.abs(np.sum(tx_leg ** 2, axis=1) - 16.0)) < 1e-11
        y_leg = ch_ev["H"] * tx_leg + ch_ev["noise"]
        scores_leg = (y_leg[:, :8] * ch_ev["H"][:, :8]) @ code_4bit.T / (ch_ev["sigma"][:, None] ** 2)
        probs_leg = softmax(scores_leg, axis=1)
        hv_leg = ch_ev["H"][:, 8:]
        res_leg = y_leg[:, 8:] - hv_leg * pca_8_legacy["u_mean"][None, :]
        ch_v_leg = pca_8_legacy["u_cov"][None, :, :] * hv_leg[:, None, :]
        reg_leg = hv_leg[:, :, None] * ch_v_leg + (ch_ev["sigma"][:, None, None] ** 2) * np.eye(8)[None, :, :]
        sol_leg = np.linalg.solve(reg_leg, res_leg[:, :, None]).squeeze(-1)
        z_leg = pca_8_legacy["center"][None, :] + np.einsum("ij,nj->ni", pca_8_legacy["cross"], hv_leg * sol_leg)
        ev_leg = evaluate_latents_on_readers(z_leg, src_eval, nets_r001, reader_blind)

        # Assemble unified 19-arm evaluation table for this channel!
        arms_spec = [
            ("RX0_ContextOnly_0Use", 0, 0, 0.0, ctx_ev, ev_raw_ev["logits_blind"], ev_raw_ev["psnr"], ev_raw_ev["fdist"]),
            ("RX1_Direct_Raw_TX0", 0, 16, 16.0, softmax(ev_raw_ev["logits_r001"], axis=1), ev_raw_ev["logits_blind"], ev_raw_ev["psnr"], ev_raw_ev["fdist"]),
            ("RX1b_Wiener_MMSE_0NFE_TX0", 0, 16, 16.0, softmax(ev_mmse_ev["logits_r001"], axis=1), ev_mmse_ev["logits_blind"], ev_mmse_ev["psnr"], ev_mmse_ev["fdist"]),
            ("RX2a_Gen_R001_CFG2_TX0", 0, 16, 16.0, softmax(ev_r001_g2["logits_r001"], axis=1), ev_r001_g2["logits_blind"], ev_r001_g2["psnr"], ev_r001_g2["fdist"]),
            ("RX2b_Gen_Nat10_CFG2_TX0", 0, 16, 16.0, softmax(gen_nat10_billed_cache[2.0]["logits_r001"], axis=1), gen_nat10_billed_cache[2.0]["logits_blind"], gen_nat10_billed_cache[2.0]["psnr"], gen_nat10_billed_cache[2.0]["fdist"]),
            ("RX2c_Gen_Nat10_Post1_TX0", 0, 16, 16.0, softmax(gen_nat10_billed_cache[1.0]["logits_r001"], axis=1), gen_nat10_billed_cache[1.0]["logits_blind"], gen_nat10_billed_cache[1.0]["psnr"], gen_nat10_billed_cache[1.0]["fdist"]),
            ("RX2d_Gen_Nat10_Unc0_TX0", 0, 16, 16.0, softmax(ev_unc0_ev["logits_r001"], axis=1), ev_unc0_ev["logits_blind"], ev_unc0_ev["psnr"], ev_unc0_ev["fdist"]),
            ("RX3_TempCal_ChannelOnly_TX0", 0, 16, 16.0, q_rx3_ev, ev_unc0_ev["logits_blind"], ev_unc0_ev["psnr"], ev_unc0_ev["fdist"]),
            ("RX4_CSICal_MAP_Fusion_TX0", 0, 16, 16.0, p_rx4, ev_rx4_img["logits_blind"], ev_rx4_img["psnr"], ev_rx4_img["fdist"]),
            ("RX5_LocalInnerCrop_CSIMAP_TX0", 0, 16, 16.0, p_rx5, ev_rx5_img["logits_blind"], ev_rx5_img["psnr"], ev_rx5_img["fdist"]),
            ("RX6_Deployable_PriorGating_TX0", 0, 16, 16.0, p_rx6, ev_rx6_img["logits_blind"], ev_rx6_img["psnr"], ev_rx6_img["fdist"]),
            ("TX2_PlateAdaptive_Power_16L", 0, 16, 16.0, out_tx2["probs"], out_tx2["logits_blind"], out_tx2["psnr"], out_tx2["fdist"]),
            ("TX3_1Bit_PartA_Parity_4p12", 1, 16, 16.0, out_tx3_a["probs"], out_tx3_a["logits_blind"], out_tx3_a["psnr"], out_tx3_a["fdist"]),
            ("TX3_1Bit_PartB_PriorFreq_4p12", 1, 16, 16.0, out_tx3_b["probs"], out_tx3_b["logits_blind"], out_tx3_b["psnr"], out_tx3_b["fdist"]),
            ("TX3_1Bit_PartC_MaxCut2_4p12", 1, 16, 16.0, out_tx3_c["probs"], out_tx3_c["logits_blind"], out_tx3_c["psnr"], out_tx3_c["fdist"]),
            ("TX4_2Bit_PartA_Mod4_6p10", 2, 16, 16.0, out_tx4_a["probs"], out_tx4_a["logits_blind"], out_tx4_a["psnr"], out_tx4_a["fdist"]),
            ("TX4_2Bit_PartC_MaxCut4_6p10", 2, 16, 16.0, out_tx4_c["probs"], out_tx4_c["logits_blind"], out_tx4_c["psnr"], out_tx4_c["fdist"]),
            ("TX1_4Bit_FullLabel_FairMAP_8p8", 4, 16, 16.0, out_tx1_fair["probs"], out_tx1_fair["logits_blind"], out_tx1_fair["psnr"], out_tx1_fair["fdist"]),
            ("TX1_Legacy_Uninterleaved_NoCtx_8p8", 4, 16, 16.0, probs_leg, ev_leg["logits_blind"], ev_leg["psnr"], ev_leg["fdist"]),
        ]

        ref_cfg2_corr = (softmax(gen_nat10_billed_cache[2.0]["logits_r001"], axis=1).argmax(1) == y_ev).astype(np.float64)
        ref_rx4_corr = (p_rx4.argmax(1) == y_ev).astype(np.float64)
        ref_rx4_blind_corr = (ev_rx4_img["logits_blind"].argmax(1) == y_ev).astype(np.float64)

        # Diagnostic 2-choice rival: top non-truth rival under `ctx_ev` (no oracle shortlist fed to any decoder!)
        ctx_no_true = ctx_ev.copy()
        ctx_no_true[np.arange(len(y_ev)), y_ev] = -1.0
        top_prior_rival = ctx_no_true.argmax(axis=1)

        ch_arm_dict: Dict[str, Dict[str, object]] = {}
        per_arm_slot_corr: Dict[str, np.ndarray] = {}

        for arm_name, prot_bits, ch_uses, energy_u, probs, log_blind, psnr_arr, fdist_arr in arms_spec:
            pred = probs.argmax(axis=1)
            corr = (pred == y_ev).astype(np.float64)
            per_arm_slot_corr[arm_name] = corr
            pred_blind = log_blind.argmax(axis=1)
            corr_blind = (pred_blind == y_ev).astype(np.float64)
            msg_pix_agree = (pred == pred_blind).astype(np.float64)

            # Plate exact-match
            plate_exact = np.array([
                1.0 if np.all(pred[offsets_ev[m] : offsets_ev[m + 1]] == y_ev[offsets_ev[m] : offsets_ev[m + 1]]) else 0.0
                for m in range(n_plates_ev)
            ])
            # Diagnostic 2-choice accuracy against natural context rival (post-hoc diagnostic only)
            corr_2way_diag = (probs[np.arange(len(y_ev)), y_ev] >= probs[np.arange(len(y_ev)), top_prior_rival]).astype(np.float64)

            all_mask = np.ones(len(y_ev), dtype=np.float64)
            ov_est, ov_lo, ov_hi = plate_cluster_ratio_ci(corr, all_mask, p_idx_ev, w_boot)
            cc_est, cc_lo, cc_hi = plate_cluster_ratio_ci(corr * cal_conf_mask, cal_conf_mask.astype(np.float64), p_idx_ev, w_boot)
            nm_mask = (~cal_conf_mask).astype(np.float64)
            nm_est, nm_lo, nm_hi = plate_cluster_ratio_ci(corr * nm_mask, nm_mask, p_idx_ev, w_boot)
            tc_est, tc_lo, tc_hi = plate_cluster_ratio_ci(corr * true_conf_mask, true_conf_mask.astype(np.float64), p_idx_ev, w_boot)
            lf_est, lf_lo, lf_hi = plate_cluster_ratio_ci(corr * lowfreq_mask_ev, lowfreq_mask_ev.astype(np.float64), p_idx_ev, w_boot)

            bl_ov_est, _, _ = plate_cluster_ratio_ci(corr_blind, all_mask, p_idx_ev, w_boot)
            bl_cc_est, bl_cc_lo, bl_cc_hi = plate_cluster_ratio_ci(corr_blind * cal_conf_mask, cal_conf_mask.astype(np.float64), p_idx_ev, w_boot)

            d_cfg2_cc, d_cfg2_cc_lo, d_cfg2_cc_hi = plate_cluster_paired_diff_ci(corr, ref_cfg2_corr, cal_conf_mask, p_idx_ev, w_boot)
            d_rx4_cc, d_rx4_cc_lo, d_rx4_cc_hi = plate_cluster_paired_diff_ci(corr, ref_rx4_corr, cal_conf_mask, p_idx_ev, w_boot)
            d_rx4_ov, d_rx4_ov_lo, d_rx4_ov_hi = plate_cluster_paired_diff_ci(corr, ref_rx4_corr, np.ones(len(y_ev), dtype=bool), p_idx_ev, w_boot)
            d_rx4_bl_cc, d_rx4_bl_lo, d_rx4_bl_hi = plate_cluster_paired_diff_ci(corr_blind, ref_rx4_blind_corr, cal_conf_mask, p_idx_ev, w_boot)

            nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(y_ev)), y_ev], 1e-12, 1.0))))
            ece = compute_ece10(probs, y_ev)

            # Matched-coverage selective accuracy (`RX7` evaluation at 95%, 90%, 80% coverage)
            conf_sc = probs.max(axis=1)
            cov_accs = {}
            for cov_pct in (95, 90, 80):
                thr = float(np.quantile(conf_sc, 1.0 - cov_pct / 100.0))
                keep = conf_sc >= thr
                cov_accs[f"selective_top1_at_{cov_pct}pct_cov"] = 100.0 * float(np.mean(corr[keep]))

            rec_arm = {
                "channel": ch_name,
                "arm": arm_name,
                "protected_info_bits": prot_bits,
                "channel_uses_per_slot": ch_uses,
                "energy_per_slot": energy_u,
                "n_plates": n_plates_ev,
                "n_slots_overall": int(len(y_ev)),
                "n_slots_cal_conflict": int(np.sum(cal_conf_mask)),
                "n_slots_cal_normal": int(np.sum(~cal_conf_mask)),
                "n_slots_true_conflict_diag": int(np.sum(true_conf_mask)),
                "n_slots_natural_lowfreq_class": int(np.sum(lowfreq_mask_ev)),
                "correct_overall": int(np.sum(corr)),
                "correct_cal_conflict": int(np.sum(corr[cal_conf_mask])),
                "correct_cal_normal": int(np.sum(corr[~cal_conf_mask])),
                "correct_true_conflict_diag": int(np.sum(corr[true_conf_mask])),
                "correct_natural_lowfreq_class": int(np.sum(corr[lowfreq_mask_ev])),
                "correct_blind_pixel_overall": int(np.sum(corr_blind)),
                "correct_blind_pixel_cal_conflict": int(np.sum(corr_blind[cal_conf_mask])),
                "overall_top1_pct": ov_est,
                "overall_top1_ci95_lo": ov_lo,
                "overall_top1_ci95_hi": ov_hi,
                "cal_conflict_top1_pct": cc_est,
                "cal_conflict_top1_ci95_lo": cc_lo,
                "cal_conflict_top1_ci95_hi": cc_hi,
                "cal_normal_top1_pct": nm_est,
                "cal_normal_top1_ci95_lo": nm_lo,
                "cal_normal_top1_ci95_hi": nm_hi,
                "true_conflict_diag_top1_pct": tc_est,
                "true_conflict_diag_ci95_lo": tc_lo,
                "true_conflict_diag_ci95_hi": tc_hi,
                "natural_lowfreq_class_top1_pct": lf_est,
                "natural_lowfreq_class_ci95_lo": lf_lo,
                "natural_lowfreq_class_ci95_hi": lf_hi,
                "plate_exact_match_pct": 100.0 * float(np.mean(plate_exact)),
                "diag_2choice_vs_prior_rival_pct": 100.0 * float(np.mean(corr_2way_diag)),
                "blind_pixel_overall_top1_pct": bl_ov_est,
                "blind_pixel_cal_conflict_top1_pct": bl_cc_est,
                "blind_pixel_cal_conflict_ci95_lo": bl_cc_lo,
                "blind_pixel_cal_conflict_ci95_hi": bl_cc_hi,
                "msg_pixel_consistency_pct": 100.0 * float(np.mean(msg_pix_agree)),
                "delta_cal_conflict_vs_Nat10_CFG2_pp": d_cfg2_cc,
                "delta_cal_conflict_vs_Nat10_CFG2_ci95_lo": d_cfg2_cc_lo,
                "delta_cal_conflict_vs_Nat10_CFG2_ci95_hi": d_cfg2_cc_hi,
                "delta_cal_conflict_vs_RX4_CSIMAP_pp": d_rx4_cc,
                "delta_cal_conflict_vs_RX4_CSIMAP_ci95_lo": d_rx4_cc_lo,
                "delta_cal_conflict_vs_RX4_CSIMAP_ci95_hi": d_rx4_cc_hi,
                "delta_overall_vs_RX4_CSIMAP_pp": d_rx4_ov,
                "delta_overall_vs_RX4_CSIMAP_ci95_lo": d_rx4_ov_lo,
                "delta_overall_vs_RX4_CSIMAP_ci95_hi": d_rx4_ov_hi,
                "delta_blind_conflict_vs_RX4_CSIMAP_pp": d_rx4_bl_cc,
                "delta_blind_conflict_vs_RX4_CSIMAP_ci95_lo": d_rx4_bl_lo,
                "delta_blind_conflict_vs_RX4_CSIMAP_ci95_hi": d_rx4_bl_hi,
                "nll_10class_nats": nll,
                "ece_10bin_pct": ece,
                "psnr_db": float(np.mean(psnr_arr)),
                "feature_distance_F": float(np.mean(fdist_arr)),
                **cov_accs,
            }
            all_arm_rows.append(rec_arm)
            ch_arm_dict[arm_name] = rec_arm

        # Build Pareto cost curve rows (`0 -> 1 -> 2 -> 4` protected info bits)
        for p_arm in [
            "RX2b_Gen_Nat10_CFG2_TX0",
            "RX4_CSICal_MAP_Fusion_TX0",
            "RX6_Deployable_PriorGating_TX0",
            "TX3_1Bit_PartA_Parity_4p12",
            "TX3_1Bit_PartB_PriorFreq_4p12",
            "TX3_1Bit_PartC_MaxCut2_4p12",
            "TX4_2Bit_PartA_Mod4_6p10",
            "TX4_2Bit_PartC_MaxCut4_6p10",
            "TX1_4Bit_FullLabel_FairMAP_8p8",
        ]:
            r = ch_arm_dict[p_arm]
            pareto_rows.append({
                "channel": ch_name,
                "arm": p_arm,
                "protected_info_bits": r["protected_info_bits"],
                "overall_top1_pct": r["overall_top1_pct"],
                "cal_conflict_top1_pct": r["cal_conflict_top1_pct"],
                "cal_normal_top1_pct": r["cal_normal_top1_pct"],
                "true_conflict_diag_top1_pct": r["true_conflict_diag_top1_pct"],
                "natural_lowfreq_class_top1_pct": r["natural_lowfreq_class_top1_pct"],
                "blind_pixel_cal_conflict_top1_pct": r["blind_pixel_cal_conflict_top1_pct"],
                "feature_distance_F": r["feature_distance_F"],
                "psnr_db": r["psnr_db"],
                "delta_cal_conflict_vs_RX4_CSIMAP_pp": r["delta_cal_conflict_vs_RX4_CSIMAP_pp"],
                "delta_overall_vs_RX4_CSIMAP_pp": r["delta_overall_vs_RX4_CSIMAP_pp"],
            })

        # Export anonymized per-plate counts so independent Stage-5 auditor can recompute every ratio & CI from CSV!
        key_plate_arms = [
            ("Nat10_Unc0", "RX2d_Gen_Nat10_Unc0_TX0"),
            ("Nat10_CFG2", "RX2b_Gen_Nat10_CFG2_TX0"),
            ("RX4_CSIMAP", "RX4_CSICal_MAP_Fusion_TX0"),
            ("RX6_PriorGate", "RX6_Deployable_PriorGating_TX0"),
            ("TX3_1Bit_MaxCut", "TX3_1Bit_PartC_MaxCut2_4p12"),
            ("TX4_2Bit_MaxCut", "TX4_2Bit_PartC_MaxCut4_6p10"),
            ("TX1_4Bit_FairMAP", "TX1_4Bit_FullLabel_FairMAP_8p8"),
        ]
        for m in range(n_plates_ev):
            s0, s1 = int(offsets_ev[m]), int(offsets_ev[m + 1])
            cm_m = cal_conf_mask[s0:s1]
            tm_m = true_conf_mask[s0:s1]
            lm_m = lowfreq_mask_ev[s0:s1]
            prow: Dict[str, object] = {
                "channel": ch_name,
                "eval_plate_rank": m,
                "plate_sha256_prefix12": str(eval_pool["plate_sha256"][m])[:12],
                "plate_len": int(eval_pool["plate_lens"][m]),
                "n_cal_conflict": int(np.sum(cm_m)),
                "n_true_conflict_diag": int(np.sum(tm_m)),
                "n_lowfreq_class": int(np.sum(lm_m)),
            }
            for short_k, full_k in key_plate_arms:
                c_arr = per_arm_slot_corr[full_k][s0:s1]
                prow[f"corr_all_{short_k}"] = int(np.sum(c_arr))
                prow[f"corr_cal_conf_{short_k}"] = int(np.sum(c_arr[cm_m]))
                prow[f"corr_true_conf_{short_k}"] = int(np.sum(c_arr[tm_m]))
                prow[f"corr_lowfreq_{short_k}"] = int(np.sum(c_arr[lm_m]))
            plate_csv_rows.append(prow)

        channel_summaries[ch_name] = {
            "tau_conflict_cal_80pct": tau_cal,
            "empirical_TX0_16state_LP_impossibility_bound": lp_emp,
            "causal_2x3x3_prior_snr_gamma_interaction": interaction_cells,
            "context_interventions": ctx_intervention_summary,
            "arms": ch_arm_dict,
        }

    # Evaluate pre-registered hypotheses H1, H2, H3 explicitly on C0 and C1!
    gates_by_ch: Dict[str, Dict[str, object]] = {}
    for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
        arms = channel_summaries[ch_name]["arms"]  # type: ignore[assignment]
        unc0 = arms["RX2d_Gen_Nat10_Unc0_TX0"]
        cfg2 = arms["RX2b_Gen_Nat10_CFG2_TX0"]
        rx4 = arms["RX4_CSICal_MAP_Fusion_TX0"]
        rx6 = arms["RX6_Deployable_PriorGating_TX0"]
        tx3c = arms["TX3_1Bit_PartC_MaxCut2_4p12"]
        tx4c = arms["TX4_2Bit_PartC_MaxCut4_6p10"]
        f_tx0_base = float(rx4["feature_distance_F"])

        h1_drop_pp = float(unc0["cal_conflict_top1_pct"]) - float(cfg2["cal_conflict_top1_pct"])
        h2_rx4_gain_pp = float(rx4["delta_cal_conflict_vs_Nat10_CFG2_pp"])
        h2_rx4_ov_delta_pp = float(rx4["overall_top1_pct"]) - float(cfg2["overall_top1_pct"])

        def check_h3(cand: Dict[str, object]) -> Dict[str, object]:
            conf_gain = float(cand["delta_cal_conflict_vs_RX4_CSIMAP_pp"])
            conf_lo = float(cand["delta_cal_conflict_vs_RX4_CSIMAP_ci95_lo"])
            ov_delta = float(cand["delta_overall_vs_RX4_CSIMAP_pp"])
            f_deg = float(cand["feature_distance_F"]) - f_tx0_base
            bl_gain = float(cand["delta_blind_conflict_vs_RX4_CSIMAP_pp"])
            passed = (conf_gain >= 3.0) and (conf_lo > 0.0) and (ov_delta >= -1.0) and (f_deg <= 0.035) and (bl_gain >= 3.0)
            return {
                "passed_all_H3_criteria": bool(passed),
                "delta_cal_conflict_vs_RX4_pp": conf_gain,
                "delta_cal_conflict_ci95_lo": conf_lo,
                "delta_overall_vs_RX4_pp": ov_delta,
                "feature_distance_F_degradation_vs_RX4": f_deg,
                "delta_blind_pixel_conflict_vs_RX4_pp": bl_gain,
            }

        gates_by_ch[ch_name] = {
            "H1_natural_prior_overwrite_drop_vs_gamma0_pp": h1_drop_pp,
            "H1_passed_ge_5pp": bool(h1_drop_pp >= 5.0),
            "H2_RX4_CSIMAP_conflict_gain_over_CFG2_pp": h2_rx4_gain_pp,
            "H2_RX4_CSIMAP_overall_delta_over_CFG2_pp": h2_rx4_ov_delta_pp,
            "H2_RX6_PriorGating_conflict_gain_over_CFG2_pp": float(rx6["delta_cal_conflict_vs_Nat10_CFG2_pp"]),
            "H2_strong_receiver_absorbs_ge_3pp": bool(h2_rx4_gain_pp >= 3.0 and h2_rx4_ov_delta_pp >= -1.0),
            "H3_TX3_1Bit_MaxCut_vs_RX4": check_h3(tx3c),
            "H3_TX4_2Bit_MaxCut_vs_RX4": check_h3(tx4c),
        }

    # Re-verify holdout_locked.npz remained 0400 untouched at the end of execution!
    firewall_end = verify_holdout_firewall()

    out_dir = ROUND_DIR / "exp2_natural_multidigit_conflict_and_bipartition" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
        fields = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.16e}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    write_csv(out_dir / "dev_eval_arms_ledger.csv", all_arm_rows)
    write_csv(out_dir / "context_intervention_ledger.csv", all_ctx_rows)
    write_csv(out_dir / "pareto_cost_curve.csv", pareto_rows)
    write_csv(out_dir / "plate_level_eval.csv", plate_csv_rows)

    elapsed_s = time.time() - t_start
    summary = {
        "round": "R020",
        "experiment_id": "R020-EXP2-NATURAL-MULTIDIGIT-CONFLICT-AND-BIPARTITION",
        "dataset_id": "DS-057",
        "compute_device": "CPU_32threads_0GPUh",
        "elapsed_wall_seconds": elapsed_s,
        "gpu_hours_used": 0.0,
        "holdout_firewall": {**firewall_cert, "verified_at_exit": firewall_end["holdout_file_mode_octal"]},
        "four_stage_pipeline_health_dev_eval": {
            "n_plates": n_plates_ev,
            "n_digit_slots": int(len(y_ev)),
            "Stage1_Clean_Original_Reader_R001_top1_pct": clean_r001_ev_acc,
            "Stage1_Clean_Original_Reader_Blind_top1_pct": clean_blind_ev_acc,
            "Stage2_Noiseless_16D_Codec_Reader_R001_top1_pct": codec_r001_ev_acc,
            "Stage2_Noiseless_16D_Codec_Reader_Blind_top1_pct": codec_blind_ev_acc,
            "Stage2_Noiseless_16D_Codec_mean_PSNR_dB": float(np.mean(src_eval["codec_psnr"])),
            "Stage2_Noiseless_16D_Codec_mean_feature_distance_F": float(np.mean(src_eval["codec_fdist"])),
            "Stage3_Noisy_Wiener_MMSE_C0_top1_pct": float(channel_summaries["C0_AWGN"]["arms"]["RX1b_Wiener_MMSE_0NFE_TX0"]["overall_top1_pct"]),  # type: ignore[index]
            "Stage3_Noisy_Wiener_MMSE_C1_top1_pct": float(channel_summaries["C1_Fading_BurstErasure"]["arms"]["RX1b_Wiener_MMSE_0NFE_TX0"]["overall_top1_pct"]),  # type: ignore[index]
            "Stage4_Gen_Nat10_Unc0_C0_top1_pct": float(channel_summaries["C0_AWGN"]["arms"]["RX2d_Gen_Nat10_Unc0_TX0"]["overall_top1_pct"]),  # type: ignore[index]
            "Stage4_Gen_Nat10_Unc0_C1_top1_pct": float(channel_summaries["C1_Fading_BurstErasure"]["arms"]["RX2d_Gen_Nat10_Unc0_TX0"]["overall_top1_pct"]),  # type: ignore[index]
            "Stage4_Gen_Nat10_CFG2_C0_top1_pct": float(channel_summaries["C0_AWGN"]["arms"]["RX2b_Gen_Nat10_CFG2_TX0"]["overall_top1_pct"]),  # type: ignore[index]
            "Stage4_Gen_Nat10_CFG2_C1_top1_pct": float(channel_summaries["C1_Fading_BurstErasure"]["arms"]["RX2b_Gen_Nat10_CFG2_TX0"]["overall_top1_pct"]),  # type: ignore[index]
        },
        "part_A_mask_and_metadata_leakage_audit": leakage_audit,
        "dev_train_learned_confusion_partitions": {
            "natural_low_frequency_3classes": sorted(list(low_freq_3classes)),
            "top_confused_digit_pairs": part_info["top_confused_digit_pairs"],
            "part_1bit_A_parity": part_info["part_1bit_A_parity"].tolist(),
            "part_1bit_B_prior_freq": part_info["part_1bit_B_prior_freq"].tolist(),
            "part_1bit_C_maxcut_2color": part_info["part_1bit_C_maxcut_2color"].tolist(),
            "part_2bit_A_mod4": part_info["part_2bit_A_mod4"].tolist(),
            "part_2bit_C_maxcut_4color": part_info["part_2bit_C_maxcut_4color"].tolist(),
            "cut_fraction_1bit_A_parity": part_info["cut_fraction_1bit_A_parity"],
            "cut_fraction_1bit_B_prior_freq": part_info["cut_fraction_1bit_B_prior_freq"],
            "cut_fraction_1bit_C_maxcut": part_info["cut_fraction_1bit_C_maxcut"],
            "cut_fraction_2bit_A_mod4": part_info["cut_fraction_2bit_A_mod4"],
            "cut_fraction_2bit_C_maxcut": part_info["cut_fraction_2bit_C_maxcut"],
            "dev_cal_selected_power_splits": {
                "TX3_1Bit_E_prot_of_16": ep_1b,
                "TX3_1Bit_prot_loglik_scale": ps_1b,
                "TX4_2Bit_E_prot_of_16": ep_2b,
                "TX4_2Bit_prot_loglik_scale": ps_2b,
                "TX1_4Bit_E_prot_of_16": ep_4b,
                "TX1_4Bit_prot_loglik_scale": ps_4b,
            },
        },
        "preregistered_hypothesis_gates": gates_by_ch,
        "channels": channel_summaries,
    }

    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R020-EXP2 COMPLETE] Elapsed={elapsed_s:.1f}s -> saved dev_summary.json and 4 CSV ledgers.", flush=True)
    for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
        g = gates_by_ch[ch_name]
        print(
            f"  [{ch_name}] H1 drop(Unc0->CFG2)={g['H1_natural_prior_overwrite_drop_vs_gamma0_pp']:+.2f} pp | "
            f"H2 RX4 gain over CFG2={g['H2_RX4_CSIMAP_conflict_gain_over_CFG2_pp']:+.2f} pp | "
            f"H3 TX3_1Bit_MaxCut vs RX4: conf={g['H3_TX3_1Bit_MaxCut_vs_RX4']['delta_cal_conflict_vs_RX4_pp']:+.2f} pp, "
            f"ov={g['H3_TX3_1Bit_MaxCut_vs_RX4']['delta_overall_vs_RX4_pp']:+.2f} pp, "
            f"pass={g['H3_TX3_1Bit_MaxCut_vs_RX4']['passed_all_H3_criteria']} | "
            f"TX4_2Bit_MaxCut vs RX4: conf={g['H3_TX4_2Bit_MaxCut_vs_RX4']['delta_cal_conflict_vs_RX4_pp']:+.2f} pp, "
            f"ov={g['H3_TX4_2Bit_MaxCut_vs_RX4']['delta_overall_vs_RX4_pp']:+.2f} pp, "
            f"pass={g['H3_TX4_2Bit_MaxCut_vs_RX4']['passed_all_H3_criteria']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
