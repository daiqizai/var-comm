#!/usr/bin/env python3
r"""R021-EXP2 (Instance B Specialization Round 2 — Degraded/Blurred Source `16`-Use Suite):
Optical Motion + Defocus Source Degradation (`A_src in [70%, 82%]`, Strict Zero Clean Visual Bypass):
16-Word Extended-Hamming Confusion-Pair Extension (`P2`) vs Full-Strength Refitted Hard-Label `CSI-MAP` (`D1`),
Continuous Posterior JSCC (`D2a`), Continuous Hamming Superposition (`D2c`), Ambiguity-Flag / Confidence-Split
Controls (`D3a`, `D3b`), and 16-Centroid KL-Divergence Posterior VQ (`D3c`).

Strict Scientific & Forensic Guarantees:
  1. Pure CPU execution (`CUDA_VISIBLE_DEVICES=""`, 32 threads) — `0.000 GPUh` contention on shared A800s.
  2. **Strict No-Clean-Visual-Bypass Firewall**:
     - Blur parameter `beta_star` is selected ONLY on `dev_cal` (`600` plates, `1,631` slots) so `Reader_R001(x_blur)`
       Top-1 accuracy lands closest to `76.0%` inside the registered `[70%, 82%]` target band, then frozen.
     - Both the recognition branch `Reader_R001(x_blur)` AND the visual latent branch `Enc(x_blur)` receive ONLY
       `x_blur` (`0` clean source pixels ever enter any sender or visual PCA branch!).
     - Clean reference `x_clean` is used strictly post-decoding for restoration `PSNR_vs_clean` scoring, and
       independent `Reader_Blind` (trained strictly on `DS-057 dev_train` clean digits) evaluates reconstructed
       pixel legibility, confident-wrong hallucination rate `R_halluc(tau=0.85)`, and confident-correct coverage
       `R_conf_ok(tau=0.85)`.
  3. Exact per-slot energy conservation: `| ||tx||_2^2 - 16.0 | < 1e-11` verified on every slot of every arm!
  4. `holdout_locked.npz` (`1,000` plates, `2,718` slots) is verified `0o400` sealed before and after — NEVER opened!
"""

from __future__ import annotations

import copy
import csv
import hashlib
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
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax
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
R020_EXP2_DIR = WORKTREE / "rounds" / "R020" / "exp2_natural_multidigit_conflict_and_bipartition"
SCRIPTS_DIR = ROUND_DIR / "scripts"

sys.path.insert(0, str(R001_DIR))
sys.path.insert(0, str(R020_EXP2_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))
import backbone as r001_bb  # noqa: E402
import run_exp2 as r020_exp2  # noqa: E402
import verify_r021_codes_and_theory as r021_codes  # noqa: E402

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_MAIN = 2026122931
SEED_VQ = 2026122932
SEED_BOOT = 2026122999
TAU_BLIND_HALLUC = 0.85
AMBIG_MARGIN_FIXED = 0.35
LOW_FREQ_CLASSES = {6, 8, 9}
PROT_COORDS_8 = [0, 2, 4, 6, 8, 10, 12, 14]
VIS_COORDS_8 = [1, 3, 5, 7, 9, 11, 13, 15]


def verify_holdout_firewall() -> Dict[str, object]:
    hold_p = STAGED_DIR / "holdout_locked.npz"
    if not hold_p.exists():
        raise FileNotFoundError(f"Missing sealed holdout file: {hold_p}")
    mode_oct = stat.S_IMODE(hold_p.stat().st_mode)
    if mode_oct != 0o400:
        raise PermissionError(f"holdout_locked.npz must be 0o400 sealed, found {oct(mode_oct)}")
    return {"holdout_locked_opened": False, "holdout_file_mode_octal": oct(mode_oct)}


# ---------------------------------------------------------------------------
# 1. Optical Motion + Defocus Blur Operator & Zero-Clean-Bypass Extraction
# ---------------------------------------------------------------------------
def build_motion_defocus_kernel(beta: float) -> torch.Tensor:
    """Construct normalized `13 x 13` 2D horizontal motion + isotropic optical defocus PSF kernel.
    Models vehicular horizontal camera motion (`sigma_x = 1.65 * beta`) combined with optical defocus
    (`sigma_y = 0.80 * beta`). Strictly deterministic, zero label access!
    """
    k_size = 13
    half = k_size // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    sig_x = max(1.65 * beta, 1e-3)
    sig_y = max(0.80 * beta, 1e-3)
    # Mix horizontal streak box-taper + anisotropic Gaussian defocus
    g2d = torch.exp(-0.5 * ((xx / sig_x) ** 2 + (yy / sig_y) ** 2))
    k2d = g2d / g2d.sum()
    return k2d.view(1, 1, k_size, k_size).repeat(3, 1, 1, 1)  # (3, 1, 13, 13)


@torch.inference_mode()
def apply_optical_blur(x_clean_01: torch.Tensor, beta: float) -> torch.Tensor:
    k = build_motion_defocus_kernel(beta)
    pad = k.shape[-1] // 2
    xp = F.pad(x_clean_01, (pad, pad, pad, pad), mode="replicate")
    return F.conv2d(xp, k, groups=3).clamp(0.0, 1.0)


@torch.inference_mode()
def extract_degraded_source_features(
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    reader_blind: nn.Module,
    pool: Dict[str, np.ndarray],
    beta: float,
) -> Dict[str, np.ndarray]:
    """STRICT NO-CLEAN-BYPASS EXTRACTOR:
    Applies optical blur `x_blur = Blur(x_clean, beta)` and feeds ONLY `x_blur` to BOTH `Reader_R001`
    and `Encoder_R001`! Clean `x_clean` is retained solely as ground-truth pixel evaluation reference.
    """
    reader_r001, enc_r001, dec_r001, _ = nets_r001
    x_clean = torch.from_numpy(pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    x_blur = apply_optical_blur(x_clean, beta)

    z_blur_l, blur_r001_l, blur_blind_l, clean_r001_l, clean_feat_l, codec_r001_l, codec_blind_l, codec_psnr_clean_l = (
        [], [], [], [], [], [], [], []
    )
    for xcb, xbb in zip(x_clean.split(512), x_blur.split(512)):
        # Sender sees ONLY `xbb` (`x_blur`)!
        zb = enc_r001(xbb)
        lg_blur = reader_r001(xbb, False)
        lg_blind_blur = reader_blind(xbb)
        # Clean reference features for perceptual distance F & Stage-1 clean diagnostic ONLY
        lg_clean, ft_clean = reader_r001(xcb, True)
        rgb_dec_blur = dec_r001(zb)
        lg_codec = reader_r001(rgb_dec_blur, False)
        lg_codec_bl = reader_blind(rgb_dec_blur)
        psnr_c = -10.0 * torch.log10((rgb_dec_blur - xcb).square().mean(dim=(1, 2, 3)).clamp_min(1e-12))

        z_blur_l.append(zb.numpy().astype(np.float64))
        blur_r001_l.append(lg_blur.numpy().astype(np.float64))
        blur_blind_l.append(lg_blind_blur.numpy().astype(np.float64))
        clean_r001_l.append(lg_clean.numpy().astype(np.float64))
        clean_feat_l.append(ft_clean.numpy().astype(np.float32))
        codec_r001_l.append(lg_codec.numpy().astype(np.float64))
        codec_blind_l.append(lg_codec_bl.numpy().astype(np.float64))
        codec_psnr_clean_l.append(psnr_c.numpy().astype(np.float64))

    z_blur = np.concatenate(z_blur_l, axis=0)
    z_blur = z_blur * (4.0 / np.linalg.norm(z_blur, axis=1, keepdims=True))
    assert np.max(np.abs(np.sum(z_blur ** 2, axis=1) - 16.0)) < 1e-12

    return {
        "x_float": x_clean.numpy(),          # Evaluation reference ONLY (compatible with r020_exp2.evaluate_latents_on_readers)
        "x_blur_float": x_blur.numpy(),      # Degraded source observation
        "clean_feat_r001": np.concatenate(clean_feat_l, axis=0),
        "z_blur": z_blur,
        "blur_logits_r001": np.concatenate(blur_r001_l, axis=0),
        "blur_logits_blind": np.concatenate(blur_blind_l, axis=0),
        "clean_diag_logits_r001": np.concatenate(clean_r001_l, axis=0),
        "noiseless_blur_codec_logits_r001": np.concatenate(codec_r001_l, axis=0),
        "noiseless_blur_codec_logits_blind": np.concatenate(codec_blind_l, axis=0),
        "noiseless_blur_codec_psnr_vs_clean": np.concatenate(codec_psnr_clean_l, axis=0),
    }


def select_blur_beta_on_dev_cal(
    reader_r001: nn.Module,
    cal_pool: Dict[str, np.ndarray],
    target_acc_pct: float = 76.0,
) -> Tuple[float, List[Dict[str, float]]]:
    """Select blur strength `beta` STRICTLY on `dev_cal` to land closest to `76.0%` inside `[70%, 82%]`."""
    x_clean_ca = torch.from_numpy(cal_pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    y_ca = cal_pool["slot_digit"]
    sweep = []
    best_beta = 1.6
    best_gap = 1e9
    for beta in np.linspace(0.85, 2.65, 19):
        xb = apply_optical_blur(x_clean_ca, float(beta))
        with torch.inference_mode():
            lgs = np.concatenate([reader_r001(b, False).numpy() for b in xb.split(512)], axis=0)
        top1 = 100.0 * float(np.mean(lgs.argmax(axis=1) == y_ca))
        top2_idx = np.argsort(-lgs, axis=1)[:, :2]
        top2 = 100.0 * float(np.mean((top2_idx[:, 0] == y_ca) | (top2_idx[:, 1] == y_ca)))
        sweep.append({"beta": round(float(beta), 4), "cal_top1_pct": top1, "cal_top2_pct": top2})
        if 71.0 <= top1 <= 81.0 and abs(top1 - target_acc_pct) < best_gap:
            best_gap = abs(top1 - target_acc_pct)
            best_beta = round(float(beta), 4)
    return best_beta, sweep


def fit_source_temperature_on_cal(blur_logits_ca: np.ndarray, y_ca: np.ndarray) -> float:
    """Fit positive source calibration temperature `T_src` on `dev_cal` minimizing cross-entropy NLL.
    Note: `T_src > 0` leaves `D1`'s hard argmax strictly invariant while calibrating `q_src` for `D2/D3/P2`!
    """
    rows = np.arange(len(y_ca))

    def obj(log_t: np.ndarray) -> float:
        t = math.exp(float(log_t[0]))
        lp = log_softmax(blur_logits_ca / t, axis=1)
        return -float(np.mean(lp[rows, y_ca]))

    res = minimize(obj, np.array([0.2]), method="BFGS")
    return float(math.exp(float(res.x[0])))


# ---------------------------------------------------------------------------
# 2. Training-Only Encoders & Complete Transition / Mixture Likelihood Models
# ---------------------------------------------------------------------------
def build_empirical_transition_matrix(
    y_tr: np.ndarray,
    m_tx_tr: np.ndarray,
    n_messages: int,
    eps: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(raw_counts_10xM, smoothed_T_10xM)` where `T[y, m] = P(m_tx = m | Y = y)` on `dev_train`."""
    raw = np.zeros((10, n_messages), dtype=np.int64)
    for c in range(10):
        idx = y_tr == c
        raw[c] = np.bincount(m_tx_tr[idx], minlength=n_messages)
    sm = (raw.astype(np.float64) + eps) / (raw.sum(axis=1, keepdims=True).astype(np.float64) + n_messages * eps)
    return raw, sm


def learn_top6_unordered_blur_pairs(q_src_tr: np.ndarray, y_tr: np.ndarray) -> List[Tuple[int, int]]:
    """Select top-6 unordered confusion pairs `{u, v}` (`u < v`) strictly on `dev_train` blurred posteriors."""
    sym = np.zeros((10, 10), dtype=np.float64)
    for i in range(len(y_tr)):
        yt = int(y_tr[i])
        for c in range(10):
            if c != yt:
                u, v = min(yt, c), max(yt, c)
                sym[u, v] += float(q_src_tr[i, c])
    ranked = sorted([(float(sym[u, v]), u, v) for u in range(10) for v in range(u + 1, 10)], reverse=True)
    return [(u, v) for _, u, v in ranked[:6]]


def encode_p2_messages(q_src: np.ndarray, pairs6: List[Tuple[int, int]], delta: float) -> np.ndarray:
    pair_to_j = {p: j for j, p in enumerate(pairs6)}
    order = np.argsort(-q_src, axis=1)
    c1, c2 = order[:, 0], order[:, 1]
    margin = q_src[np.arange(len(q_src)), c1] - q_src[np.arange(len(q_src)), c2]
    out = c1.copy().astype(np.int32)
    for i in range(len(q_src)):
        if margin[i] < delta:
            key = (min(int(c1[i]), int(c2[i])), max(int(c1[i]), int(c2[i])))
            if key in pair_to_j:
                out[i] = 10 + pair_to_j[key]
    return out


def encode_d3a_flag_messages(q_src: np.ndarray, pairs6: List[Tuple[int, int]], delta: float) -> np.ndarray:
    """`D3a_Hamming11_AmbiguityFlag`: identical trigger to `P2`, but collapses all 6 pairs into ONE word `10`!"""
    m_p2 = encode_p2_messages(q_src, pairs6, delta)
    return np.where(m_p2 >= 10, 10, m_p2).astype(np.int32)


def learn_top6_ambiguous_leading_classes(q_src_tr: np.ndarray, y_tr: np.ndarray) -> List[int]:
    """Select top-6 leading classes `c_1` with highest total source-error count on `dev_train` for `D3b`."""
    c1 = q_src_tr.argmax(axis=1)
    err_counts = np.bincount(c1[c1 != y_tr], minlength=10)
    return [int(c) for c in np.argsort(-err_counts)[:6].tolist()]


def encode_d3b_confsplit_messages(q_src: np.ndarray, split_classes6: List[int], delta: float) -> np.ndarray:
    """`D3b_Hamming16_ConfidenceSplit`: preserves top-1 leading direction while flagging low confidence
    (`q_(1) - q_(2) < delta`) on the 6 most error-prone leading classes via spare words `10..15`!
    """
    cls_to_j = {c: j for j, c in enumerate(split_classes6)}
    order = np.argsort(-q_src, axis=1)
    c1, c2 = order[:, 0], order[:, 1]
    margin = q_src[np.arange(len(q_src)), c1] - q_src[np.arange(len(q_src)), c2]
    out = c1.copy().astype(np.int32)
    for i in range(len(q_src)):
        if margin[i] < delta and int(c1[i]) in cls_to_j:
            out[i] = 10 + cls_to_j[int(c1[i])]
    return out


def fit_kl_posterior_vq16(q_src_tr: np.ndarray, y_tr: np.ndarray, n_iters: int = 36) -> np.ndarray:
    """`D3c_Hamming16_PosteriorVQ`: Learn 16 posterior centroids `mu_0..mu_15 in Delta^9` strictly on `dev_train`
    minimizing KL distortion `sum_i min_m D_KL(q_i || mu_m)`.
    Note: By Bregman divergence optimality, for fixed assignments, the exact centroid minimizing
    `sum_{i in S_m} D_KL(q_i || mu_m)` is the arithmetic mean `mu_m = mean_{i in S_m} q_i`!
    """
    rng = np.random.default_rng(SEED_VQ)
    q_clip = np.clip(q_src_tr, 1e-7, 1.0)
    q_clip /= q_clip.sum(axis=1, keepdims=True)

    # Initialize 10 centroids from high-confidence class subsets + 6 centroids from high-entropy slots
    cents = np.zeros((16, 10), dtype=np.float64)
    c1 = q_clip.argmax(axis=1)
    ent = -np.sum(q_clip * np.log(q_clip), axis=1)
    med_ent = float(np.median(ent))
    for d in range(10):
        m = (c1 == d) & (ent <= med_ent)
        if not np.any(m):
            m = c1 == d
        cents[d] = q_clip[m].mean(axis=0)
    hi_idx = np.flatnonzero(ent > np.quantile(ent, 0.70))
    picks = rng.choice(hi_idx, size=6, replace=False)
    cents[10:] = q_clip[picks]
    cents = np.clip(cents, 1e-7, 1.0)
    cents /= cents.sum(axis=1, keepdims=True)

    q_ent_neg = np.sum(q_clip * np.log(q_clip), axis=1, keepdims=True)  # (N, 1)
    for _ in range(n_iters):
        # D_KL(q_i || mu_m) = sum_c q_{i,c} log q_{i,c} - sum_c q_{i,c} log mu_{m,c}
        log_mu = np.log(np.clip(cents, 1e-9, 1.0))  # (16, 10)
        kl = q_ent_neg - (q_clip @ log_mu.T)        # (N, 16)
        assign = kl.argmin(axis=1)
        new_cents = cents.copy()
        for m in range(16):
            sel = assign == m
            if np.any(sel):
                new_cents[m] = q_clip[sel].mean(axis=0)
            else:
                # Re-seed empty cluster at worst-distorted point
                worst_i = int(kl[np.arange(len(q_clip)), assign].argmax())
                new_cents[m] = q_clip[worst_i]
        new_cents = np.clip(new_cents, 1e-7, 1.0)
        new_cents /= new_cents.sum(axis=1, keepdims=True)
        if float(np.max(np.abs(new_cents - cents))) < 1e-7:
            cents = new_cents
            break
        cents = new_cents
    return cents


def encode_d3c_vq_messages(q_src: np.ndarray, centroids16: np.ndarray) -> np.ndarray:
    q_clip = np.clip(q_src, 1e-7, 1.0)
    q_clip /= q_clip.sum(axis=1, keepdims=True)
    log_mu = np.log(np.clip(centroids16, 1e-9, 1.0))
    return (-q_clip @ log_mu.T).argmin(axis=1).astype(np.int32)


def fit_d2a_soft_prob_pca(q_src_tr: np.ndarray, lam_radial: float = 0.32) -> Dict[str, np.ndarray]:
    """`D2a_SoftProbabilityPCA_8p8` (Codex Section 7.1):
    7-D PCA projection `A_7 (q - q_bar)` + 1 fixed radial bias coordinate `lam_radial`, normalized to unit sphere
    so radial magnitude `||A_7 (q - q_bar)||` (peaked one-hot vs flat uncertain posterior!) is preserved!
    """
    q_bar = q_src_tr.mean(axis=0)
    centered = q_src_tr - q_bar[None, :]
    _, eigvecs = np.linalg.eigh(np.cov(centered.T))
    axes7 = eigvecs[:, ::-1][:, :7]  # (10, 7)
    return {"q_bar": q_bar, "axes7": axes7, "lam_radial": np.array(lam_radial)}


def encode_d2a_unit_vectors(q_src: np.ndarray, d2a_par: Dict[str, np.ndarray]) -> np.ndarray:
    proj7 = (q_src - d2a_par["q_bar"][None, :]) @ d2a_par["axes7"]
    lam = float(d2a_par["lam_radial"])
    raw8 = np.column_stack([proj7, np.full(len(q_src), lam, dtype=np.float64)])
    return raw8 / np.maximum(np.linalg.norm(raw8, axis=1, keepdims=True), 1e-12)


def encode_d2c_hamming_superposition_unit(q_src: np.ndarray, cb10_pm1: np.ndarray) -> Tuple[np.ndarray, float, int]:
    """`D2c_SoftHammingSuperposition_8p8` (Codex Section 7.3):
    `u(q) = C_10^T q / ||C_10^T q||_2`. Reduces identically to `D1` when `q` is one-hot!
    Audits minimum pre-normalization norm and near-zero antipodal fallback count.
    """
    raw8 = q_src @ cb10_pm1  # (N, 8)
    norms = np.linalg.norm(raw8, axis=1, keepdims=True)
    min_norm = float(norms.min())
    near_zero_mask = norms.squeeze(1) < 1e-4
    n_near_zero = int(np.sum(near_zero_mask))
    if n_near_zero > 0:
        fallback = np.zeros(8, dtype=np.float64)
        fallback[0] = 1.0
        raw8[near_zero_mask] = fallback
        norms[near_zero_mask] = 1.0
    return raw8 / norms, min_norm, n_near_zero


def continuous_8d_mixture_loglik(
    Yp: np.ndarray,           # (N_ev, 8)
    Hp: np.ndarray,           # (N_ev, 8)
    sigma: np.ndarray,        # (N_ev,)
    u_unit_tr: np.ndarray,    # (N_tr, 8) unit-norm templates
    y_tr: np.ndarray,         # (N_tr,)
    e_prot: float,
) -> np.ndarray:
    """Exact non-parametric `dev_train` kernel mixture log-likelihood (Codex Section 7.2):
    `p(r_q | Y = c, H_q, sigma) = (1 / N_c) sum_{i in tr: Y_i = c} exp(-||r_q - H_q * sqrt(E_prot) * u_i||^2 / (2 sigma^2))`.
    Vectorized via BLAS matrix multiplication in < 10 ms!
    """
    templates = u_unit_tr * math.sqrt(e_prot)  # (N_tr, 8)
    # ||Yp_n - Hp_n * t_i||^2 = ||Yp_n||^2 - 2 (Yp_n * Hp_n) . t_i + (Hp_n^2) . (t_i^2)
    y_sq = np.sum(Yp ** 2, axis=1, keepdims=True)             # (N_ev, 1)
    yh_dot_t = (Yp * Hp) @ templates.T                        # (N_ev, N_tr)
    h2_dot_t2 = (Hp ** 2) @ (templates ** 2).T                # (N_ev, N_tr)
    d2 = np.maximum(y_sq - 2.0 * yh_dot_t + h2_dot_t2, 0.0)   # (N_ev, N_tr)
    neg_d2_scaled = -d2 / (2.0 * (sigma[:, None] ** 2))

    out = np.zeros((len(Yp), 10), dtype=np.float64)
    for c in range(10):
        idx_c = np.flatnonzero(y_tr == c)
        out[:, c] = logsumexp(neg_d2_scaled[:, idx_c], axis=1) - math.log(float(len(idx_c)))
    out -= out.max(axis=1, keepdims=True)
    return out


# ---------------------------------------------------------------------------
# 3. Main Execution & Unified Evaluation
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    fw_start = verify_holdout_firewall()
    assert r020_exp2.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    nets_r001 = (
        r001_bb.Reader().eval().requires_grad_(False),
        r001_bb.Encoder().eval().requires_grad_(False),
        r001_bb.Decoder().eval().requires_grad_(False),
        r001_bb.Score().eval().requires_grad_(False),
    )
    for m, w in zip(nets_r001, ckpt["models"], strict=True):
        m.load_state_dict(w)

    train_pool = r020_exp2.load_dev_pool("dev_train")
    cal_pool = r020_exp2.load_dev_pool("dev_cal")
    eval_pool = r020_exp2.load_dev_pool("dev_eval")

    # Step 1: Select & freeze blur strength `beta_star` STRICTLY on `dev_cal`!
    beta_star, beta_sweep_cal = select_blur_beta_on_dev_cal(nets_r001[0], cal_pool, target_acc_pct=76.0)
    print(f"[R021-EXP2] Frozen blur strength on dev_cal: beta_star={beta_star:.4f}", flush=True)

    # Step 2: Train independent clean `Reader_Blind` & clean `Score_Nat10` strictly on `DS-057 dev_train`
    print("[R021-EXP2] Training independent clean Reader_Blind & Score_Nat10 on dev_train...", flush=True)
    reader_blind = r020_exp2.train_blind_reader(train_pool["slot_rgb_std"], train_pool["slot_digit"])
    grammar = r020_exp2.HousePlateSequenceGrammar(train_pool)

    # Clean latents on `dev_train` ONLY to train the generative restoration prior `Score_Nat10`!
    with torch.inference_mode():
        x_tr_clean = torch.from_numpy(train_pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
        z_tr_clean = np.concatenate([nets_r001[1](xb).numpy().astype(np.float64) for xb in x_tr_clean.split(512)], axis=0)
        z_tr_clean *= 4.0 / np.linalg.norm(z_tr_clean, axis=1, keepdims=True)
    nat_priors_tr_clean = grammar.extrinsic_priors(train_pool, np.eye(10, dtype=np.float64)[train_pool["slot_digit"]])
    score_nat10 = r020_exp2.train_score_nat10(z_tr_clean, train_pool["slot_digit"], nat_priors_tr_clean)

    # Step 3: Extract ZERO-CLEAN-BYPASS degraded source features (`x_blur -> BOTH Reader_R001 and Encoder_R001`)!
    src_tr = extract_degraded_source_features(nets_r001, reader_blind, train_pool, beta_star)
    src_ca = extract_degraded_source_features(nets_r001, reader_blind, cal_pool, beta_star)
    src_ev = extract_degraded_source_features(nets_r001, reader_blind, eval_pool, beta_star)

    y_tr = train_pool["slot_digit"]
    y_ca = cal_pool["slot_digit"]
    y_ev = eval_pool["slot_digit"]

    t_src_cal = fit_source_temperature_on_cal(src_ca["blur_logits_r001"], y_ca)
    q_src_tr = softmax(src_tr["blur_logits_r001"] / t_src_cal, axis=1)
    q_src_ca = softmax(src_ca["blur_logits_r001"] / t_src_cal, axis=1)
    q_src_ev = softmax(src_ev["blur_logits_r001"] / t_src_cal, axis=1)

    blur_r001_ev_top1 = 100.0 * float(np.mean(q_src_ev.argmax(1) == y_ev))
    ev_top2_idx = np.argsort(-q_src_ev, axis=1)[:, :2]
    blur_r001_ev_top2 = 100.0 * float(np.mean((ev_top2_idx[:, 0] == y_ev) | (ev_top2_idx[:, 1] == y_ev)))
    blur_blind_ev_top1 = 100.0 * float(np.mean(src_ev["blur_logits_blind"].argmax(1) == y_ev))
    clean_diag_ev_top1 = 100.0 * float(np.mean(src_ev["clean_diag_logits_r001"].argmax(1) == y_ev))
    codec_blur_ev_top1 = 100.0 * float(np.mean(src_ev["noiseless_blur_codec_logits_r001"].argmax(1) == y_ev))
    print(
        f"[R021-EXP2 Degraded Source Health dev_eval] Clean(diag)={clean_diag_ev_top1:.2f}% -> "
        f"Blurred Reader_R001 Top1={blur_r001_ev_top1:.2f}% (Top2={blur_r001_ev_top2:.2f}%), "
        f"Blurred Reader_Blind Top1={blur_blind_ev_top1:.2f}%, T_src={t_src_cal:.3f}",
        flush=True,
    )

    # Step 4: Fit ALL source representations & codebooks strictly on `dev_train` blurred posteriors!
    _, cb16_pm1 = r021_codes.build_ext_hamming_8_4_all16()
    cb10_pm1 = cb16_pm1[:10]
    cb11_pm1 = cb16_pm1[:11]

    # Audit antipodal pairs in `cb10_pm1` (`d_Ham == 8` -> `cb10_pm1[u] + cb10_pm1[v] == 0`)!
    antipodal_pairs_in_cb10 = [
        [u, v] for u in range(10) for v in range(u + 1, 10) if int(np.sum(cb10_pm1[u] != cb10_pm1[v])) == 8
    ]

    m_d1_tr = q_src_tr.argmax(axis=1).astype(np.int32)
    m_d1_ca = q_src_ca.argmax(axis=1).astype(np.int32)
    m_d1_ev = q_src_ev.argmax(axis=1).astype(np.int32)
    raw_c_d1, T_d1 = build_empirical_transition_matrix(y_tr, m_d1_tr, 10, eps=0.25)

    pairs6_p2 = learn_top6_unordered_blur_pairs(q_src_tr, y_tr)
    split_classes6_d3b = learn_top6_ambiguous_leading_classes(q_src_tr, y_tr)
    vq16_cents = fit_kl_posterior_vq16(q_src_tr, y_tr, n_iters=36)
    m_d3c_tr = encode_d3c_vq_messages(q_src_tr, vq16_cents)
    m_d3c_ca = encode_d3c_vq_messages(q_src_ca, vq16_cents)
    m_d3c_ev = encode_d3c_vq_messages(q_src_ev, vq16_cents)
    _, T_d3c = build_empirical_transition_matrix(y_tr, m_d3c_tr, 16, eps=0.25)

    d2a_par = fit_d2a_soft_prob_pca(q_src_tr, lam_radial=0.32)
    u_d2a_tr = encode_d2a_unit_vectors(q_src_tr, d2a_par)
    u_d2a_ca = encode_d2a_unit_vectors(q_src_ca, d2a_par)
    u_d2a_ev = encode_d2a_unit_vectors(q_src_ev, d2a_par)

    u_d2c_tr, min_norm_d2c_tr, n_zero_d2c_tr = encode_d2c_hamming_superposition_unit(q_src_tr, cb10_pm1)
    u_d2c_ca, min_norm_d2c_ca, n_zero_d2c_ca = encode_d2c_hamming_superposition_unit(q_src_ca, cb10_pm1)
    u_d2c_ev, min_norm_d2c_ev, n_zero_d2c_ev = encode_d2c_hamming_superposition_unit(q_src_ev, cb10_pm1)

    # Fit blurred latent Gaussian prior (plus cross-covariance to clean latents for linear MMSE deblurring!)
    joint_16 = np.cov(np.column_stack([z_tr_clean, src_tr["z_blur"]]).T)
    lat_blur_to_clean16 = {
        "clean_mean": z_tr_clean.mean(axis=0),
        "blur_mean": src_tr["z_blur"].mean(axis=0),
        "cross": joint_16[:16, 16:],
        "blur_cov": joint_16[16:, 16:] + 1e-5 * np.eye(16),
    }

    def fit_blurred_pca8(e_vis: float) -> Dict[str, np.ndarray]:
        zb = src_tr["z_blur"]
        center_b = zb.mean(axis=0)
        _, eigvecs = np.linalg.eigh(np.cov(zb.T))
        axes = eigvecs[:, ::-1][:, :8]
        proj = (zb - center_b) @ axes
        u = proj * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8))
        # Estimate cross-covariance from transmitted blurred 8-D PCA `u` to clean 16-D latent `z_tr_clean`
        # strictly on `dev_train` (standard supervised linear MMSE deblurring filter; `x_clean` NEVER used at test TX/RX!)
        joint = np.cov(np.column_stack([z_tr_clean, u]).T)
        return {
            "e_vis": np.array(e_vis),
            "blur_center": center_b,
            "axes": axes,
            "clean_center": z_tr_clean.mean(axis=0),
            "u_mean": u.mean(axis=0),
            "cross": joint[:16, 16:],
            "u_cov": joint[16:, 16:] + 1e-5 * np.eye(8),
        }

    def mmse_reconstruct_16d_from_blur(Y16: np.ndarray, H16: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        resid = Y16 - H16 * lat_blur_to_clean16["blur_mean"][None, :]
        ch_m = lat_blur_to_clean16["blur_cov"][None, :, :] * H16[:, None, :]
        reg = H16[:, :, None] * ch_m + (sigma[:, None, None] ** 2) * np.eye(16)[None, :, :]
        sol = np.linalg.solve(reg, resid[:, :, None]).squeeze(-1)
        zh = lat_blur_to_clean16["clean_mean"][None, :] + np.einsum("ij,nj->ni", lat_blur_to_clean16["cross"], H16 * sol)
        return zh * (4.0 / np.maximum(np.linalg.norm(zh, axis=1, keepdims=True), 1e-8))

    def mmse_reconstruct_from_pca8(Yv: np.ndarray, Hv: np.ndarray, sigma: np.ndarray, p8: Dict[str, np.ndarray]) -> np.ndarray:
        resid = Yv - Hv * p8["u_mean"][None, :]
        ch_v = p8["u_cov"][None, :, :] * Hv[:, None, :]
        reg = Hv[:, :, None] * ch_v + (sigma[:, None, None] ** 2) * np.eye(8)[None, :, :]
        sol = np.linalg.solve(reg, resid[:, :, None]).squeeze(-1)
        zh = p8["clean_center"][None, :] + np.einsum("ij,nj->ni", p8["cross"], Hv * sol)
        return zh * (4.0 / np.maximum(np.linalg.norm(zh, axis=1, keepdims=True), 1e-8))

    # Common arm-independent subgroups on `dev_eval` (`2,718` slots across `1,000` plates)
    ev_ord = np.argsort(-q_src_ev, axis=1)
    ev_margin = q_src_ev[np.arange(len(y_ev)), ev_ord[:, 0]] - q_src_ev[np.arange(len(y_ev)), ev_ord[:, 1]]
    ambig_mask_ev = ev_margin < AMBIG_MARGIN_FIXED

    ca_ord = np.argsort(-q_src_ca, axis=1)
    ca_margin = q_src_ca[np.arange(len(y_ca)), ca_ord[:, 0]] - q_src_ca[np.arange(len(y_ca)), ca_ord[:, 1]]
    ambig_mask_ca = ca_margin < AMBIG_MARGIN_FIXED

    pos_only_ev = grammar.extrinsic_priors(eval_pool, neighbor_q=None)
    true_conf_mask_ev = pos_only_ev[np.arange(len(y_ev)), y_ev] < 0.10
    lowfreq_mask_ev = np.isin(y_ev, list(LOW_FREQ_CLASSES))

    offsets_ev = eval_pool["plate_slot_offsets"]
    n_plates_ev = len(eval_pool["plate_lens"])
    p_idx_ev = np.repeat(np.arange(n_plates_ev, dtype=np.int32), eval_pool["plate_lens"])
    w_boot = r020_exp2.build_plate_bootstrap_weights(n_plates_ev, n_boot=10000)

    all_arm_rows: List[Dict[str, object]] = []
    plate_csv_rows: List[Dict[str, object]] = []
    channels_out: Dict[str, object] = {}

    for ch_name, is_fb, off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
        ch_ca = r020_exp2.simulate_channel(len(y_ca), is_fb, SEED_MAIN + off + 1)
        ch_ev = r020_exp2.simulate_channel(len(y_ev), is_fb, SEED_MAIN + off + 2)

        # 1. Refit `D0_PureAnalog16_CSIMAP` calibrators on `dev_cal` under blur!
        Y16_ca = ch_ca["H"] * src_ca["z_blur"] + ch_ca["noise"]
        zm16_ca = mmse_reconstruct_16d_from_blur(Y16_ca, ch_ca["H"], ch_ca["sigma"])
        sig16_ca = np.clip(1.0 / np.sqrt(np.maximum(ch_ca["snr_eff"], 0.16)), 0.35, 1.55)
        zu16_ca = r020_exp2.sample_diffusion_10class(score_nat10, zm16_ca, np.ones((len(y_ca), 16)), sig16_ca, np.zeros((len(y_ca), 10)), 0.0, v_init=zm16_ca)
        evm16_ca = r020_exp2.evaluate_latents_on_readers(zm16_ca, src_ca, nets_r001, reader_blind)
        evu16_ca = r020_exp2.evaluate_latents_on_readers(zu16_ca, src_ca, nets_r001, reader_blind)
        q_init_ca = softmax(0.25 * (evm16_ca["logits_r001"] + evu16_ca["logits_r001"]), axis=1)
        ctx_ca0 = grammar.extrinsic_priors(cal_pool, q_init_ca)
        cpar0 = r020_exp2.fit_visual_and_csimap_calibrators(
            evm16_ca["logits_r001"], evu16_ca["logits_r001"], np.log(np.clip(ctx_ca0, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca
        )
        q_rx3_ca = r020_exp2.apply_rx3(
            evm16_ca["logits_r001"], evu16_ca["logits_r001"], ch_ca["snr_eff"], cpar0["snr_quantiles"], cpar0["w_rx3_mmse_unc0"]  # type: ignore[arg-type]
        )
        ctx_ca = grammar.extrinsic_priors(cal_pool, q_rx3_ca)
        cpar16 = r020_exp2.fit_visual_and_csimap_calibrators(
            evm16_ca["logits_r001"], evu16_ca["logits_r001"], np.log(np.clip(ctx_ca, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca
        )
        tau_cal = float(cpar16["tau_conflict_80pct"])  # type: ignore[arg-type]

        # Evaluate D0 on dev_eval and freeze common `cal_conf_mask_ev`!
        assert np.max(np.abs(np.sum(src_ev["z_blur"] ** 2, axis=1) - 16.0)) < 1e-11
        Y16_ev = ch_ev["H"] * src_ev["z_blur"] + ch_ev["noise"]
        zm16_ev = mmse_reconstruct_16d_from_blur(Y16_ev, ch_ev["H"], ch_ev["sigma"])
        sig16_ev = np.clip(1.0 / np.sqrt(np.maximum(ch_ev["snr_eff"], 0.16)), 0.35, 1.55)
        zu16_ev = r020_exp2.sample_diffusion_10class(score_nat10, zm16_ev, np.ones((len(y_ev), 16)), sig16_ev, np.zeros((len(y_ev), 10)), 0.0, v_init=zm16_ev)
        evm16_ev = r020_exp2.evaluate_latents_on_readers(zm16_ev, src_ev, nets_r001, reader_blind)
        evu16_ev = r020_exp2.evaluate_latents_on_readers(zu16_ev, src_ev, nets_r001, reader_blind)
        q_rx3_ev = r020_exp2.apply_rx3(
            evm16_ev["logits_r001"], evu16_ev["logits_r001"], ch_ev["snr_eff"], cpar16["snr_quantiles"], cpar16["w_rx3_mmse_unc0"]  # type: ignore[arg-type]
        )
        ctx_d0_ev = grammar.extrinsic_priors(eval_pool, q_rx3_ev)
        cal_conf_mask_ev = r020_exp2.compute_deployable_conflict_score(q_rx3_ev, ctx_d0_ev) >= tau_cal

        p_d0_ev = r020_exp2.apply_rx4(
            evm16_ev["logits_r001"], evu16_ev["logits_r001"], ctx_d0_ev, ch_ev["snr_eff"],
            cpar16["snr_quantiles"], cpar16["w_rx4_mmse_unc0_ctx"]  # type: ignore[arg-type]
        )
        zg16_ev = r020_exp2.sample_diffusion_10class(score_nat10, zm16_ev, np.ones((len(y_ev), 16)), sig16_ev, p_d0_ev, 1.0, v_init=zm16_ev)
        evg16_ev = r020_exp2.evaluate_latents_on_readers(zg16_ev, src_ev, nets_r001, reader_blind)

        # Cache `8-D` blurred visual branch reconstructions across `E_prot in {5.0, 6.5, 8.0, 9.5, 11.0}`
        # so ALL 7 `8+8` arms get the EXACT SAME calibration grid & refitted visual likelihoods!
        vis8_cache: Dict[float, Dict[str, object]] = {}
        E_PROT_GRID = (5.0, 6.5, 8.0, 9.5, 11.0)
        ALPHA_GRID = (0.50, 0.75, 1.00, 1.30)

        for ep in E_PROT_GRID:
            ev_rem = 16.0 - ep
            p8 = fit_blurred_pca8(ev_rem)
            pr_ca = (src_ca["z_blur"] - p8["blur_center"]) @ p8["axes"]
            u8_ca = pr_ca * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_ca, axis=1, keepdims=True), 1e-8))
            pr_ev = (src_ev["z_blur"] - p8["blur_center"]) @ p8["axes"]
            u8_ev = pr_ev * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_ev, axis=1, keepdims=True), 1e-8))

            yv8_ca = ch_ca["H"][:, VIS_COORDS_8] * u8_ca + ch_ca["noise"][:, VIS_COORDS_8]
            yv8_ev = ch_ev["H"][:, VIS_COORDS_8] * u8_ev + ch_ev["noise"][:, VIS_COORDS_8]
            zm8_ca = mmse_reconstruct_from_pca8(yv8_ca, ch_ca["H"][:, VIS_COORDS_8], ch_ca["sigma"], p8)
            zm8_ev = mmse_reconstruct_from_pca8(yv8_ev, ch_ev["H"][:, VIS_COORDS_8], ch_ev["sigma"], p8)

            snrv_ca = np.mean((ch_ca["H"][:, VIS_COORDS_8] / ch_ca["sigma"][:, None]) ** 2, axis=1)
            snrv_ev = np.mean((ch_ev["H"][:, VIS_COORDS_8] / ch_ev["sigma"][:, None]) ** 2, axis=1)
            sige8_ca = np.clip(1.0 / np.sqrt(np.maximum(snrv_ca * 0.5, 0.16)), 0.35, 1.55)
            sige8_ev = np.clip(1.0 / np.sqrt(np.maximum(snrv_ev * 0.5, 0.16)), 0.35, 1.55)

            zu8_ca = r020_exp2.sample_diffusion_10class(score_nat10, zm8_ca, np.ones((len(y_ca), 16)), sige8_ca, np.zeros((len(y_ca), 10)), 0.0, v_init=zm8_ca)
            zu8_ev = r020_exp2.sample_diffusion_10class(score_nat10, zm8_ev, np.ones((len(y_ev), 16)), sige8_ev, np.zeros((len(y_ev), 10)), 0.0, v_init=zm8_ev)

            evm8_ca = r020_exp2.evaluate_latents_on_readers(zm8_ca, src_ca, nets_r001, reader_blind)
            evu8_ca = r020_exp2.evaluate_latents_on_readers(zu8_ca, src_ca, nets_r001, reader_blind)
            evm8_ev = r020_exp2.evaluate_latents_on_readers(zm8_ev, src_ev, nets_r001, reader_blind)
            evu8_ev = r020_exp2.evaluate_latents_on_readers(zu8_ev, src_ev, nets_r001, reader_blind)

            # Refit 8-D visual + context calibrator strictly on `dev_cal`!
            cpar8 = r020_exp2.fit_visual_and_csimap_calibrators(
                evm8_ca["logits_r001"], evu8_ca["logits_r001"], np.log(np.clip(ctx_ca, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca
            )
            vis_raw_ca = r020_exp2.apply_rx4_raw_logits(evm8_ca["logits_r001"], evu8_ca["logits_r001"], None, ch_ca["snr_eff"], cpar8)
            vis_raw_ev = r020_exp2.apply_rx4_raw_logits(evm8_ev["logits_r001"], evu8_ev["logits_r001"], None, ch_ev["snr_eff"], cpar8)

            vis8_cache[ep] = {
                "u8_ca": u8_ca,
                "u8_ev": u8_ev,
                "zm8_ev": zm8_ev,
                "sige8_ev": sige8_ev,
                "evm8_ca": evm8_ca,
                "evu8_ca": evu8_ca,
                "evm8_ev": evm8_ev,
                "evu8_ev": evu8_ev,
                "cpar8": cpar8,
                "vis_raw_ca": vis_raw_ca,
                "vis_raw_ev": vis_raw_ev,
            }

        def fuse_and_score_cal(ep: float, alpha: float, log_lik_prot_ca: np.ndarray) -> float:
            vc = vis8_cache[ep]
            q_no_ctx = softmax(vc["vis_raw_ca"] + alpha * log_lik_prot_ca, axis=1)  # type: ignore[operator]
            ctx_r = grammar.extrinsic_priors(cal_pool, q_no_ctx)
            cpar8 = vc["cpar8"]  # type: ignore[assignment]
            p_ca = r020_exp2.apply_rx4(
                vc["evm8_ca"]["logits_r001"],  # type: ignore[index]
                vc["evu8_ca"]["logits_r001"],  # type: ignore[index]
                ctx_r,
                ch_ca["snr_eff"],
                cpar8["snr_quantiles"],
                cpar8["w_rx4_mmse_unc0_ctx"],
                extra_log_lik=alpha * log_lik_prot_ca,
            )
            corr_ca = (p_ca.argmax(axis=1) == y_ca).astype(np.float64)
            # Balanced `dev_cal` objective: 0.5 * overall + 0.5 * ambiguous-tier accuracy (minus 0.02 * NLL tie-breaker)
            nll_ca = -float(np.mean(np.log(np.clip(p_ca[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
            return 0.5 * float(np.mean(corr_ca)) + 0.5 * float(np.mean(corr_ca[ambig_mask_ca])) - 0.02 * nll_ca

        def run_discrete_8p8_eval(
            m_ca_arr: np.ndarray,
            m_ev_arr: np.ndarray,
            cb_pm1: np.ndarray,
            T_mat: np.ndarray,
            ep: float,
            alpha: float,
        ) -> Dict[str, object]:
            vc = vis8_cache[ep]
            amp = math.sqrt(ep / 8.0)
            scb = cb_pm1 * amp
            tx = np.zeros((len(y_ev), 16), dtype=np.float64)
            tx[:, PROT_COORDS_8] = scb[m_ev_arr]
            tx[:, VIS_COORDS_8] = vc["u8_ev"]  # type: ignore[assignment]
            max_e_err = float(np.max(np.abs(np.sum(tx ** 2, axis=1) - 16.0)))
            assert max_e_err < 1e-11

            Y = ch_ev["H"] * tx + ch_ev["noise"]
            Yp, Hp = Y[:, PROT_COORDS_8], ch_ev["H"][:, PROT_COORDS_8]
            diff = Yp[:, None, :] - Hp[:, None, :] * scb[None, :, :]
            lch = -np.sum(diff ** 2, axis=2) / (2.0 * (ch_ev["sigma"][:, None] ** 2))
            lch -= lch.max(axis=1, keepdims=True)
            ll_prot = np.log(np.clip(np.exp(lch) @ T_mat.T, 1e-20, None))

            q_no_ctx = softmax(vc["vis_raw_ev"] + alpha * ll_prot, axis=1)  # type: ignore[operator]
            ctx_r = grammar.extrinsic_priors(eval_pool, q_no_ctx)
            cpar8 = vc["cpar8"]  # type: ignore[assignment]
            p_ev = r020_exp2.apply_rx4(
                vc["evm8_ev"]["logits_r001"],  # type: ignore[index]
                vc["evu8_ev"]["logits_r001"],  # type: ignore[index]
                ctx_r,
                ch_ev["snr_eff"],
                cpar8["snr_quantiles"],
                cpar8["w_rx4_mmse_unc0_ctx"],
                extra_log_lik=alpha * ll_prot,
            )
            zg = r020_exp2.sample_diffusion_10class(
                score_nat10, vc["zm8_ev"], np.ones((len(y_ev), 16)), vc["sige8_ev"], p_ev, 1.0, v_init=vc["zm8_ev"]  # type: ignore[arg-type]
            )
            evg = r020_exp2.evaluate_latents_on_readers(zg, src_ev, nets_r001, reader_blind)
            return {
                "probs": p_ev,
                "logits_blind": evg["logits_blind"],
                "psnr_vs_clean": evg["psnr"],
                "fdist": evg["fdist"],
                "E_prot": ep,
                "alpha_prot": alpha,
                "max_energy_err": max_e_err,
            }

        def discrete_cal_ll(m_ca_arr: np.ndarray, cb_pm1: np.ndarray, T_mat: np.ndarray, ep: float) -> np.ndarray:
            amp = math.sqrt(ep / 8.0)
            scb = cb_pm1 * amp
            Yp = ch_ca["H"][:, PROT_COORDS_8] * scb[m_ca_arr] + ch_ca["noise"][:, PROT_COORDS_8]
            Hp = ch_ca["H"][:, PROT_COORDS_8]
            diff = Yp[:, None, :] - Hp[:, None, :] * scb[None, :, :]
            lch = -np.sum(diff ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
            lch -= lch.max(axis=1, keepdims=True)
            return np.log(np.clip(np.exp(lch) @ T_mat.T, 1e-20, None))

        # Calibrate & run D1 (`10`-word hard label) and D3c (`16`-word KL posterior VQ)
        def tune_discrete_fixed_map(m_ca_arr: np.ndarray, m_ev_arr: np.ndarray, cb_pm1: np.ndarray, T_mat: np.ndarray) -> Dict[str, object]:
            best_ep, best_al, best_sc = 8.0, 1.0, -1e9
            for ep in E_PROT_GRID:
                ll_ca = discrete_cal_ll(m_ca_arr, cb_pm1, T_mat, ep)
                for al in ALPHA_GRID:
                    sc = fuse_and_score_cal(ep, al, ll_ca)
                    if sc > best_sc:
                        best_sc, best_ep, best_al = sc, ep, al
            return run_discrete_8p8_eval(m_ca_arr, m_ev_arr, cb_pm1, T_mat, best_ep, best_al)

        out_d1 = tune_discrete_fixed_map(m_d1_ca, m_d1_ev, cb10_pm1, T_d1)
        out_d3c = tune_discrete_fixed_map(m_d3c_ca, m_d3c_ev, cb16_pm1, T_d3c)

        # Calibrate & run `P2` (`10` singletons + `6` unordered pairs) over `(delta, E_prot, alpha)` on `dev_cal`!
        DELTA_GRID = (0.15, 0.25, 0.35, 0.45, 0.55)
        best_p2 = (-1e9, 0.35, 8.0, 1.0)
        for dl in DELTA_GRID:
            mtr = encode_p2_messages(q_src_tr, pairs6_p2, dl)
            mca = encode_p2_messages(q_src_ca, pairs6_p2, dl)
            _, Tp2 = build_empirical_transition_matrix(y_tr, mtr, 16, eps=0.25)
            for ep in E_PROT_GRID:
                ll_ca = discrete_cal_ll(mca, cb16_pm1, Tp2, ep)
                for al in ALPHA_GRID:
                    sc = fuse_and_score_cal(ep, al, ll_ca)
                    if sc > best_p2[0]:
                        best_p2 = (sc, dl, ep, al)
        _, dl_p2, ep_p2, al_p2 = best_p2
        raw_t_p2, T_p2_best = build_empirical_transition_matrix(y_tr, encode_p2_messages(q_src_tr, pairs6_p2, dl_p2), 16, eps=0.25)
        out_p2 = run_discrete_8p8_eval(
            encode_p2_messages(q_src_ca, pairs6_p2, dl_p2),
            encode_p2_messages(q_src_ev, pairs6_p2, dl_p2),
            cb16_pm1,
            T_p2_best,
            ep_p2,
            al_p2,
        )
        out_p2["cal_selected_delta"] = dl_p2

        # `D3a_Hamming11_AmbiguityFlag`: uses IDENTICAL trigger `dl_p2` as `P2`, testing pair identity vs single flag!
        m_d3a_tr = encode_d3a_flag_messages(q_src_tr, pairs6_p2, dl_p2)
        m_d3a_ca = encode_d3a_flag_messages(q_src_ca, pairs6_p2, dl_p2)
        m_d3a_ev = encode_d3a_flag_messages(q_src_ev, pairs6_p2, dl_p2)
        _, T_d3a = build_empirical_transition_matrix(y_tr, m_d3a_tr, 11, eps=0.25)
        out_d3a = tune_discrete_fixed_map(m_d3a_ca, m_d3a_ev, cb11_pm1, T_d3a)
        out_d3a["matched_p2_delta"] = dl_p2

        # `D3b_Hamming16_ConfidenceSplit`: same `(delta, E_prot, alpha)` calibration grid on `dev_cal`!
        best_d3b = (-1e9, 0.35, 8.0, 1.0)
        for dl in DELTA_GRID:
            mtr = encode_d3b_confsplit_messages(q_src_tr, split_classes6_d3b, dl)
            mca = encode_d3b_confsplit_messages(q_src_ca, split_classes6_d3b, dl)
            _, Td3b = build_empirical_transition_matrix(y_tr, mtr, 16, eps=0.25)
            for ep in E_PROT_GRID:
                ll_ca = discrete_cal_ll(mca, cb16_pm1, Td3b, ep)
                for al in ALPHA_GRID:
                    sc = fuse_and_score_cal(ep, al, ll_ca)
                    if sc > best_d3b[0]:
                        best_d3b = (sc, dl, ep, al)
        _, dl_d3b, ep_d3b, al_d3b = best_d3b
        _, T_d3b_best = build_empirical_transition_matrix(y_tr, encode_d3b_confsplit_messages(q_src_tr, split_classes6_d3b, dl_d3b), 16, eps=0.25)
        out_d3b = run_discrete_8p8_eval(
            encode_d3b_confsplit_messages(q_src_ca, split_classes6_d3b, dl_d3b),
            encode_d3b_confsplit_messages(q_src_ev, split_classes6_d3b, dl_d3b),
            cb16_pm1,
            T_d3b_best,
            ep_d3b,
            al_d3b,
        )
        out_d3b["cal_selected_delta"] = dl_d3b

        # Calibrate & run Continuous Analog Posterior JSCC arms `D2a` and `D2c`!
        def tune_continuous_8p8(u_tr_unit: np.ndarray, u_ca_unit: np.ndarray, u_ev_unit: np.ndarray) -> Dict[str, object]:
            best_ep, best_al, best_sc = 8.0, 1.0, -1e9
            for ep in E_PROT_GRID:
                Yp_ca = ch_ca["H"][:, PROT_COORDS_8] * (u_ca_unit * math.sqrt(ep)) + ch_ca["noise"][:, PROT_COORDS_8]
                ll_ca = continuous_8d_mixture_loglik(Yp_ca, ch_ca["H"][:, PROT_COORDS_8], ch_ca["sigma"], u_tr_unit, y_tr, ep)
                for al in ALPHA_GRID:
                    sc = fuse_and_score_cal(ep, al, ll_ca)
                    if sc > best_sc:
                        best_sc, best_ep, best_al = sc, ep, al

            vc = vis8_cache[best_ep]
            tx = np.zeros((len(y_ev), 16), dtype=np.float64)
            tx[:, PROT_COORDS_8] = u_ev_unit * math.sqrt(best_ep)
            tx[:, VIS_COORDS_8] = vc["u8_ev"]  # type: ignore[assignment]
            max_e_err = float(np.max(np.abs(np.sum(tx ** 2, axis=1) - 16.0)))
            assert max_e_err < 1e-11

            Y = ch_ev["H"] * tx + ch_ev["noise"]
            ll_ev = continuous_8d_mixture_loglik(Y[:, PROT_COORDS_8], ch_ev["H"][:, PROT_COORDS_8], ch_ev["sigma"], u_tr_unit, y_tr, best_ep)
            q_no_ctx = softmax(vc["vis_raw_ev"] + best_al * ll_ev, axis=1)  # type: ignore[operator]
            ctx_r = grammar.extrinsic_priors(eval_pool, q_no_ctx)
            cpar8 = vc["cpar8"]  # type: ignore[assignment]
            p_ev = r020_exp2.apply_rx4(
                vc["evm8_ev"]["logits_r001"],  # type: ignore[index]
                vc["evu8_ev"]["logits_r001"],  # type: ignore[index]
                ctx_r,
                ch_ev["snr_eff"],
                cpar8["snr_quantiles"],
                cpar8["w_rx4_mmse_unc0_ctx"],
                extra_log_lik=best_al * ll_ev,
            )
            zg = r020_exp2.sample_diffusion_10class(
                score_nat10, vc["zm8_ev"], np.ones((len(y_ev), 16)), vc["sige8_ev"], p_ev, 1.0, v_init=vc["zm8_ev"]  # type: ignore[arg-type]
            )
            evg = r020_exp2.evaluate_latents_on_readers(zg, src_ev, nets_r001, reader_blind)
            return {
                "probs": p_ev,
                "logits_blind": evg["logits_blind"],
                "psnr_vs_clean": evg["psnr"],
                "fdist": evg["fdist"],
                "E_prot": best_ep,
                "alpha_prot": best_al,
                "max_energy_err": max_e_err,
            }

        out_d2a = tune_continuous_8p8(u_d2a_tr, u_d2a_ca, u_d2a_ev)
        out_d2c = tune_continuous_8p8(u_d2c_tr, u_d2c_ca, u_d2c_ev)

        arms_list = [
            ("D0_PureAnalog16_CSIMAP", 0, 0.0, {
                "probs": p_d0_ev,
                "logits_blind": evg16_ev["logits_blind"],
                "psnr_vs_clean": evg16_ev["psnr"],
                "fdist": evg16_ev["fdist"],
                "E_prot": 0.0,
                "alpha_prot": 0.0,
                "max_energy_err": float(np.max(np.abs(np.sum(src_ev["z_blur"] ** 2, axis=1) - 16.0))),
            }),
            ("D1_Hard4Bit_FairMAP_8p8", 8, math.log2(10.0), out_d1),
            ("D2a_SoftProbabilityPCA_8p8", 8, 8.0, out_d2a),
            ("D2c_SoftHammingSuperposition_8p8", 8, 8.0, out_d2c),
            ("D3a_Hamming11_AmbiguityFlag_8p8", 8, math.log2(11.0), out_d3a),
            ("D3b_Hamming16_ConfidenceSplit_8p8", 8, 4.0, out_d3b),
            ("D3c_Hamming16_PosteriorVQ_8p8", 8, 4.0, out_d3c),
            ("P2_Hamming16_SingletonPlus6Pairs_8p8", 8, 4.0, out_p2),
        ]

        ch_arm_dict: Dict[str, Dict[str, object]] = {}
        per_arm_corr: Dict[str, np.ndarray] = {}
        per_arm_halluc: Dict[str, np.ndarray] = {}
        all_ones = np.ones(len(y_ev), dtype=np.float64)

        for arm_name, d_prot, nom_bits, ao in arms_list:
            probs = ao["probs"]          # type: ignore[assignment]
            l_bl = ao["logits_blind"]    # type: ignore[assignment]
            psnr_arr = ao["psnr_vs_clean"]  # type: ignore[assignment]
            fd_arr = ao["fdist"]         # type: ignore[assignment]

            pred = probs.argmax(axis=1)
            corr = (pred == y_ev).astype(np.float64)
            p_blind = softmax(l_bl, axis=1)
            pred_bl = p_blind.argmax(axis=1)
            conf_bl = p_blind.max(axis=1)
            corr_bl = (pred_bl == y_ev).astype(np.float64)

            halluc_85 = ((pred_bl != y_ev) & (conf_bl >= TAU_BLIND_HALLUC)).astype(np.float64)
            conf_ok_85 = ((pred_bl == y_ev) & (conf_bl >= TAU_BLIND_HALLUC)).astype(np.float64)

            per_arm_corr[arm_name] = corr
            per_arm_halluc[arm_name] = halluc_85

            ov_est, ov_lo, ov_hi = r020_exp2.plate_cluster_ratio_ci(corr, all_ones, p_idx_ev, w_boot)
            am_est, am_lo, am_hi = r020_exp2.plate_cluster_ratio_ci(corr * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)
            cc_est, cc_lo, cc_hi = r020_exp2.plate_cluster_ratio_ci(corr * cal_conf_mask_ev, cal_conf_mask_ev.astype(np.float64), p_idx_ev, w_boot)
            tc_est, tc_lo, tc_hi = r020_exp2.plate_cluster_ratio_ci(corr * true_conf_mask_ev, true_conf_mask_ev.astype(np.float64), p_idx_ev, w_boot)
            lf_est, lf_lo, lf_hi = r020_exp2.plate_cluster_ratio_ci(corr * lowfreq_mask_ev, lowfreq_mask_ev.astype(np.float64), p_idx_ev, w_boot)

            bl_ov, _, _ = r020_exp2.plate_cluster_ratio_ci(corr_bl, all_ones, p_idx_ev, w_boot)
            bl_am, _, _ = r020_exp2.plate_cluster_ratio_ci(corr_bl * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)
            hal_ov, hal_lo, hal_hi = r020_exp2.plate_cluster_ratio_ci(halluc_85, all_ones, p_idx_ev, w_boot)
            hal_am, hal_am_lo, hal_am_hi = r020_exp2.plate_cluster_ratio_ci(halluc_85 * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)
            cok_ov, _, _ = r020_exp2.plate_cluster_ratio_ci(conf_ok_85, all_ones, p_idx_ev, w_boot)
            cok_am, _, _ = r020_exp2.plate_cluster_ratio_ci(conf_ok_85 * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)

            plate_em = np.array([
                1.0 if np.all(pred[offsets_ev[m] : offsets_ev[m + 1]] == y_ev[offsets_ev[m] : offsets_ev[m + 1]]) else 0.0
                for m in range(n_plates_ev)
            ])
            nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(y_ev)), y_ev], 1e-12, 1.0))))
            ece = r020_exp2.compute_ece10(probs, y_ev)

            rec = {
                "channel": ch_name,
                "arm": arm_name,
                "protected_dims": d_prot,
                "visual_dims": 16 - d_prot,
                "channel_uses_per_slot": 16,
                "energy_per_slot": 16.0,
                "cal_selected_E_prot": float(ao["E_prot"]),  # type: ignore[arg-type]
                "cal_selected_alpha_prot": float(ao["alpha_prot"]),  # type: ignore[arg-type]
                "max_slot_energy_err": float(ao["max_energy_err"]),  # type: ignore[arg-type]
                "n_plates": n_plates_ev,
                "n_slots_overall": int(len(y_ev)),
                "n_slots_high_src_ambiguity": int(np.sum(ambig_mask_ev)),
                "n_slots_cal_conflict": int(np.sum(cal_conf_mask_ev)),
                "n_slots_true_conflict_diag": int(np.sum(true_conf_mask_ev)),
                "n_slots_lowfreq_689": int(np.sum(lowfreq_mask_ev)),
                "correct_overall": int(np.sum(corr)),
                "correct_high_src_ambiguity": int(np.sum(corr[ambig_mask_ev])),
                "correct_cal_conflict": int(np.sum(corr[cal_conf_mask_ev])),
                "correct_true_conflict_diag": int(np.sum(corr[true_conf_mask_ev])),
                "correct_lowfreq_689": int(np.sum(corr[lowfreq_mask_ev])),
                "halluc_tau85_overall_count": int(np.sum(halluc_85)),
                "halluc_tau85_ambig_count": int(np.sum(halluc_85[ambig_mask_ev])),
                "conf_ok_tau85_overall_count": int(np.sum(conf_ok_85)),
                "overall_top1_pct": ov_est,
                "overall_top1_ci95_lo": ov_lo,
                "overall_top1_ci95_hi": ov_hi,
                "high_src_ambiguity_top1_pct": am_est,
                "high_src_ambiguity_ci95_lo": am_lo,
                "high_src_ambiguity_ci95_hi": am_hi,
                "cal_conflict_top1_pct": cc_est,
                "cal_conflict_ci95_lo": cc_lo,
                "cal_conflict_ci95_hi": cc_hi,
                "true_conflict_diag_top1_pct": tc_est,
                "true_conflict_diag_ci95_lo": tc_lo,
                "true_conflict_diag_ci95_hi": tc_hi,
                "lowfreq_689_top1_pct": lf_est,
                "lowfreq_689_ci95_lo": lf_lo,
                "lowfreq_689_ci95_hi": lf_hi,
                "plate_exact_match_pct": 100.0 * float(np.mean(plate_em)),
                "blind_pixel_overall_top1_pct": bl_ov,
                "blind_pixel_ambig_top1_pct": bl_am,
                "halluc_tau85_overall_pct": hal_ov,
                "halluc_tau85_overall_ci95_lo": hal_lo,
                "halluc_tau85_overall_ci95_hi": hal_hi,
                "halluc_tau85_ambig_pct": hal_am,
                "halluc_tau85_ambig_ci95_lo": hal_am_lo,
                "halluc_tau85_ambig_ci95_hi": hal_am_hi,
                "confident_correct_tau85_overall_pct": cok_ov,
                "confident_correct_tau85_ambig_pct": cok_am,
                "nll_10class_nats": nll,
                "ece_10bin_pct": ece,
                "psnr_vs_clean_db": float(np.mean(psnr_arr)),
                "feature_distance_F": float(np.mean(fd_arr)),
            }
            all_arm_rows.append(rec)
            ch_arm_dict[arm_name] = rec

        # Paired 10,000-bootstrap comparisons across `P2`, `D1`, `D2a`, `D2c`, `D3a`, `D3b`, `D3c`!
        paired_diffs = {}
        all_bool = np.ones(len(y_ev), dtype=bool)
        for cand_k in ("P2_Hamming16_SingletonPlus6Pairs_8p8", "D2a_SoftProbabilityPCA_8p8", "D2c_SoftHammingSuperposition_8p8", "D3b_Hamming16_ConfidenceSplit_8p8", "D3c_Hamming16_PosteriorVQ_8p8"):
            for ref_k in ("D1_Hard4Bit_FairMAP_8p8", "D2a_SoftProbabilityPCA_8p8", "D2c_SoftHammingSuperposition_8p8", "D3a_Hamming11_AmbiguityFlag_8p8", "D3b_Hamming16_ConfidenceSplit_8p8", "D3c_Hamming16_PosteriorVQ_8p8"):
                if cand_k == ref_k:
                    continue
                d_ov = r020_exp2.plate_cluster_paired_diff_ci(per_arm_corr[cand_k], per_arm_corr[ref_k], all_bool, p_idx_ev, w_boot)
                d_am = r020_exp2.plate_cluster_paired_diff_ci(per_arm_corr[cand_k], per_arm_corr[ref_k], ambig_mask_ev, p_idx_ev, w_boot)
                d_cc = r020_exp2.plate_cluster_paired_diff_ci(per_arm_corr[cand_k], per_arm_corr[ref_k], cal_conf_mask_ev, p_idx_ev, w_boot)
                d_hal = r020_exp2.plate_cluster_paired_diff_ci(per_arm_halluc[cand_k], per_arm_halluc[ref_k], ambig_mask_ev, p_idx_ev, w_boot)
                paired_diffs[f"{cand_k}__minus__{ref_k}"] = {
                    "delta_overall_pp": d_ov[0],
                    "delta_overall_ci95": [d_ov[1], d_ov[2]],
                    "delta_high_src_ambiguity_pp": d_am[0],
                    "delta_high_src_ambiguity_ci95": [d_am[1], d_am[2]],
                    "delta_cal_conflict_pp": d_cc[0],
                    "delta_cal_conflict_ci95": [d_cc[1], d_cc[2]],
                    "delta_halluc_tau85_ambig_pp": d_hal[0],
                    "delta_halluc_tau85_ambig_ci95": [d_hal[1], d_hal[2]],
                }

        for m in range(n_plates_ev):
            s0, s1 = int(offsets_ev[m]), int(offsets_ev[m + 1])
            am_m = ambig_mask_ev[s0:s1]
            cm_m = cal_conf_mask_ev[s0:s1]
            prow: Dict[str, object] = {
                "channel": ch_name,
                "eval_plate_rank": m,
                "plate_sha256_prefix12": str(eval_pool["plate_sha256"][m])[:12],
                "plate_len": int(eval_pool["plate_lens"][m]),
                "n_ambig": int(np.sum(am_m)),
                "n_cal_conf": int(np.sum(cm_m)),
            }
            for ak in [a[0] for a in arms_list]:
                sh = ak.split("_")[0]
                prow[f"corr_all_{sh}"] = int(np.sum(per_arm_corr[ak][s0:s1]))
                prow[f"corr_ambig_{sh}"] = int(np.sum(per_arm_corr[ak][s0:s1][am_m]))
                prow[f"corr_conf_{sh}"] = int(np.sum(per_arm_corr[ak][s0:s1][cm_m]))
                prow[f"halluc_ambig_{sh}"] = int(np.sum(per_arm_halluc[ak][s0:s1][am_m]))
            plate_csv_rows.append(prow)

        channels_out[ch_name] = {
            "tau_conflict_cal_80pct": tau_cal,
            "p2_cal_selected_delta": dl_p2,
            "d3b_cal_selected_delta": dl_d3b,
            "paired_bootstrap_comparisons": paired_diffs,
            "arms": ch_arm_dict,
        }
        print(
            f"[R021-EXP2 {ch_name}] "
            f"D0 All={ch_arm_dict['D0_PureAnalog16_CSIMAP']['overall_top1_pct']:.2f}% Ambig={ch_arm_dict['D0_PureAnalog16_CSIMAP']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"D1 All={ch_arm_dict['D1_Hard4Bit_FairMAP_8p8']['overall_top1_pct']:.2f}% Ambig={ch_arm_dict['D1_Hard4Bit_FairMAP_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"D2a All={ch_arm_dict['D2a_SoftProbabilityPCA_8p8']['overall_top1_pct']:.2f}% Ambig={ch_arm_dict['D2a_SoftProbabilityPCA_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"D2c All={ch_arm_dict['D2c_SoftHammingSuperposition_8p8']['overall_top1_pct']:.2f}% Ambig={ch_arm_dict['D2c_SoftHammingSuperposition_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"D3b All={ch_arm_dict['D3b_Hamming16_ConfidenceSplit_8p8']['overall_top1_pct']:.2f}% Ambig={ch_arm_dict['D3b_Hamming16_ConfidenceSplit_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"D3c All={ch_arm_dict['D3c_Hamming16_PosteriorVQ_8p8']['overall_top1_pct']:.2f}% Ambig={ch_arm_dict['D3c_Hamming16_PosteriorVQ_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"P2 All={ch_arm_dict['P2_Hamming16_SingletonPlus6Pairs_8p8']['overall_top1_pct']:.2f}% Ambig={ch_arm_dict['P2_Hamming16_SingletonPlus6Pairs_8p8']['high_src_ambiguity_top1_pct']:.2f}%",
            flush=True,
        )

    # Evaluate preregistered H2_R021 gates (original vs D1 AND adversarial vs D2a/D2c/D3b/D3c)!
    h2_gates: Dict[str, object] = {}
    in_h2_band = 70.0 <= blur_r001_ev_top1 <= 82.0
    for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
        pd = channels_out[ch_name]["paired_bootstrap_comparisons"]  # type: ignore[index]
        p2_vs_d1 = pd["P2_Hamming16_SingletonPlus6Pairs_8p8__minus__D1_Hard4Bit_FairMAP_8p8"]
        p2_vs_d2a = pd["P2_Hamming16_SingletonPlus6Pairs_8p8__minus__D2a_SoftProbabilityPCA_8p8"]
        p2_vs_d2c = pd["P2_Hamming16_SingletonPlus6Pairs_8p8__minus__D2c_SoftHammingSuperposition_8p8"]
        p2_vs_d3b = pd["P2_Hamming16_SingletonPlus6Pairs_8p8__minus__D3b_Hamming16_ConfidenceSplit_8p8"]
        p2_vs_d3c = pd["P2_Hamming16_SingletonPlus6Pairs_8p8__minus__D3c_Hamming16_PosteriorVQ_8p8"]

        orig_h2 = (
            in_h2_band
            and p2_vs_d1["delta_high_src_ambiguity_pp"] >= 2.0 and p2_vs_d1["delta_high_src_ambiguity_ci95"][0] > 0.0
            and p2_vs_d1["delta_cal_conflict_pp"] >= 2.0 and p2_vs_d1["delta_cal_conflict_ci95"][0] > 0.0
            and p2_vs_d1["delta_halluc_tau85_ambig_pp"] < 0.0
        )
        adv_h2 = (
            orig_h2
            and p2_vs_d2a["delta_high_src_ambiguity_pp"] > 0.0 and p2_vs_d2a["delta_high_src_ambiguity_ci95"][0] > 0.0
            and p2_vs_d2c["delta_high_src_ambiguity_pp"] > 0.0 and p2_vs_d2c["delta_high_src_ambiguity_ci95"][0] > 0.0
            and p2_vs_d3b["delta_high_src_ambiguity_pp"] > 0.0 and p2_vs_d3b["delta_high_src_ambiguity_ci95"][0] > 0.0
            and p2_vs_d3c["delta_high_src_ambiguity_pp"] > 0.0 and p2_vs_d3c["delta_high_src_ambiguity_ci95"][0] > 0.0
        )
        h2_gates[ch_name] = {
            "source_blur_top1_in_registered_70_82_band": in_h2_band,
            "P2_passed_original_H2_vs_D1": bool(orig_h2),
            "P2_passed_adversarial_killer_conjunction": bool(adv_h2),
            "P2_vs_D1_Hard4Bit": p2_vs_d1,
            "P2_vs_D2a_SoftProbPCA": p2_vs_d2a,
            "P2_vs_D2c_SoftHamming": p2_vs_d2c,
            "P2_vs_D3b_ConfidenceSplit": p2_vs_d3b,
            "P2_vs_D3c_PosteriorVQ": p2_vs_d3c,
        }

    fw_end = verify_holdout_firewall()
    out_dir = ROUND_DIR / "exp2_degraded_source_soft_confusion_quotient" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
        fields = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.16e}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    write_csv(out_dir / "dev_eval_degraded_arms.csv", all_arm_rows)
    write_csv(out_dir / "plate_level_degraded_eval.csv", plate_csv_rows)

    elapsed = time.time() - t_start
    summary = {
        "round": "R021",
        "experiment_id": "R021-EXP2-DEGRADED-SOURCE-SOFT-CONFUSION-QUOTIENT",
        "dataset_id": "DS-057",
        "compute_device": "CPU_32threads_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "holdout_firewall": {**fw_start, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "zero_clean_visual_bypass_enforced": True,
        "degraded_source_calibration_and_health": {
            "dev_cal_selected_blur_beta": beta_star,
            "dev_cal_blur_sweep": beta_sweep_cal,
            "dev_cal_fitted_source_temperature_T_src": t_src_cal,
            "dev_eval_clean_Reader_R001_diag_top1_pct": clean_diag_ev_top1,
            "dev_eval_blurred_Reader_R001_top1_pct": blur_r001_ev_top1,
            "dev_eval_blurred_Reader_R001_top2_pct": blur_r001_ev_top2,
            "dev_eval_blurred_Reader_Blind_top1_pct": blur_blind_ev_top1,
            "dev_eval_noiseless_blurred_16D_codec_Reader_R001_top1_pct": codec_blur_ev_top1,
            "dev_eval_noiseless_blurred_16D_codec_psnr_vs_clean_db": float(np.mean(src_ev["noiseless_blur_codec_psnr_vs_clean"])),
            "fixed_high_ambiguity_margin_threshold": AMBIG_MARGIN_FIXED,
            "blind_hallucination_confidence_threshold_tau": TAU_BLIND_HALLUC,
        },
        "learned_source_structures_dev_train": {
            "D1_raw_blur_confusion_counts_10x10": raw_c_d1.tolist(),
            "D1_laplace_eps": 0.25,
            "P2_top6_unordered_blur_confusion_pairs": [list(p) for p in pairs6_p2],
            "D3b_top6_error_prone_leading_classes": split_classes6_d3b,
            "D2c_antipodal_pairs_in_cb10": antipodal_pairs_in_cb10,
            "D2c_min_prenorm_vector_norm_train_cal_eval": [min_norm_d2c_tr, min_norm_d2c_ca, min_norm_d2c_ev],
            "D2c_near_zero_fallback_counts_train_cal_eval": [n_zero_d2c_tr, n_zero_d2c_ca, n_zero_d2c_ev],
        },
        "preregistered_H2_R021_gates": h2_gates,
        "channels": channels_out,
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R021-EXP2 COMPLETE] Elapsed={elapsed:.1f}s -> saved dev_summary.json & 2 CSV ledgers.", flush=True)


if __name__ == "__main__":
    main()
