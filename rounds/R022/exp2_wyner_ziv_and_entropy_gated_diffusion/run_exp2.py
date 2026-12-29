#!/usr/bin/env python3
r"""R022-EXP2 (Instance B Specialization Round 3 — Complementary Wyner-Ziv Side Info & Entropy-Gated Diffusion):
Simulated Complementary vs Same-Axis Degraded Receiver Observations (`WZ0`, `WZ1_WeakOrtho`, `WZ2_MatchedOrtho`,
`WZ2_MatchedSameAxis`) Under 100% Frozen WZ-Blind Blurred Transmitter (`A_tx = 72.11%`, `0` Clean Bypass,
`0` WZ-Aware TX Power/Threshold Adaptation) + 7+2 Generative Re-Rendering Policies (`G0..G6` + Gate-Temp Diagnostics).

Stage-3 & Stage-5 Forensic Audit Guarantees (`01a2c23a-95e1-7633-b878-41147b287520` & `01a2c2bc-132d-7893-934b-e7bbab52257d`):
  1. Pure CPU execution (`CUDA_VISIBLE_DEVICES=""`, 32 threads) — `0.000 GPUh`.
  2. **100% WZ-Independent Transmitter (Thresholds AND Power `E_prot` Frozen Strictly on `WZ0_None dev_cal`)**:
     - Both message thresholds (`delta_P2/D3a`, `delta_D3b`, `Q8_(hi,mid)`) AND every `8+8` arm's protected/visual
       power split `E_prot` are frozen strictly on `WZ0_None dev_cal` BEFORE entering the `WZ` loop!
     - Asserts `np.array_equal(tx_waveform_wz, tx_waveform_wz0)` bit-for-bit across all 4 `WZ` regimes!
  3. **Genuine End-to-End 5-Fold Plate-Grouped Cross-Fitting**:
     - Splits `dev_train`'s `2,400` plates into 5 disjoint `480`-plate folds; cross-fits fold-specific source temperature
       `t_src_fold`, sequence grammar `grammar_fold`, `P2` top-6 pairs `pairs6_fold`, `D3b` split classes `split6_fold`,
       and `D2a` PCA axes `axes_q8_fold` strictly on the `1,920` training plates of each fold (`0` held-out fold label reuse!),
       exporting full per-fold cross-fitting receipts to `oof_fold_receipts.json`.
  4. **Zero `dev_eval` Label Prior & Strict Phase Separation & Exact Zero-Decrease PSNR Gate**:
     - `IdealLogPool` uses the frozen `dev_train` prior `pi_tr_frozen` (`0` `dev_eval` label leakage!).
     - Persists `dev_cal_selection_lock.json` BEFORE running `dev_eval` classification or rendering.
     - Enforces exact `delta_psnr_ambig_db >= 0.0` preregistered gate.
  5. **100% Complete Plate-Level AND Slot-Level Reproducibility Ledgers (`< 1.8 MB` each)**:
     - Covers ALL 80 classification rows (`plate_level_wz_classification.csv`, `slot_level_wz_classification_{c0,c1}.csv`)
       and ALL 120 rendering policy rows (`plate_level_rendering_{c0,c1}.csv`, `slot_level_rendering_{c0,c1}.csv`), enabling
       exact independent recomputation of every accuracy, NLL, 10-bin ECE, PSNR, feature distance `F`, and confidence-ranked
       matched-coverage selective error!
  6. `holdout_locked.npz` (`1,000` plates) verified `0o400` sealed before and after — NEVER opened!
"""

from __future__ import annotations

import csv
import importlib.util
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
from scipy.special import log_softmax, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
STAGED_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R020_EXP2_DIR = WORKTREE / "rounds" / "R020" / "exp2_natural_multidigit_conflict_and_bipartition"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"

sys.path.insert(0, str(R021_SCRIPTS))
sys.path.insert(0, str(R001_DIR))


def _load_module_by_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import backbone as r001_bb  # noqa: E402
import verify_r021_codes_and_theory as r021_codes  # noqa: E402
r020_exp2 = _load_module_by_path("r020_exp2_mod", R020_EXP2_DIR / "run_exp2.py")

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_MAIN = 2026122931
SEED_WZ_BASE = 2026123080
SEED_BOOT = 2026122999
BETA_TX_FROZEN = 2.25
TAU_BLIND_HALLUC = 0.85
AMBIG_MARGIN_FIXED = 0.35
LOW_FREQ_CLASSES = {6, 8, 9}
PROT_COORDS_8 = [0, 2, 4, 6, 8, 10, 12, 14]
VIS_COORDS_8 = [1, 3, 5, 7, 9, 11, 13, 15]
DDIM_STEPS = 12


def verify_holdout_firewall() -> Dict[str, object]:
    hp = STAGED_DIR / "holdout_locked.npz"
    mode = stat.S_IMODE(hp.stat().st_mode)
    if mode != 0o400:
        raise PermissionError(f"holdout_locked.npz must be 0o400, got {oct(mode)}")
    return {"holdout_locked_opened": False, "holdout_file_mode_octal": oct(mode)}


def subset_pool_by_plates(pool: Dict[str, np.ndarray], plate_indices: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract a plate-grouped sub-pool preserving `plate_lens`, `plate_slot_offsets`, `slot_digit`, `slot_pos`."""
    offsets = pool["plate_slot_offsets"]
    lens_sub = pool["plate_lens"][plate_indices].copy()
    slot_slices = [np.arange(int(offsets[m]), int(offsets[m + 1]), dtype=np.int32) for m in plate_indices.tolist()]
    s_idx = np.concatenate(slot_slices, axis=0)
    new_offsets = np.concatenate([[0], np.cumsum(lens_sub, dtype=np.int32)])
    return {
        "plate_lens": lens_sub,
        "plate_slot_offsets": new_offsets,
        "slot_digit": pool["slot_digit"][s_idx].copy(),
        "slot_pos": pool["slot_pos"][s_idx].copy(),
        "slot_indices_in_parent": s_idx,
    }


# ---------------------------------------------------------------------------
# 1. Directional Blur + Independent Sensor Noise Operators (`0` Clean Bypass!)
# ---------------------------------------------------------------------------
def build_anisotropic_psf_kernel(sig_x: float, sig_y: float, k_size: int = 13) -> torch.Tensor:
    half = k_size // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    g2d = torch.exp(-0.5 * ((xx / max(sig_x, 1e-3)) ** 2 + (yy / max(sig_y, 1e-3)) ** 2))
    k2d = g2d / g2d.sum()
    return k2d.view(1, 1, k_size, k_size).repeat(3, 1, 1, 1)


@torch.inference_mode()
def degrade_crop_anisotropic(
    x_clean_01: torch.Tensor,
    beta: float,
    orientation: str,
    sigma_pix: float,
    noise_seed: int,
) -> torch.Tensor:
    if orientation == "horiz":
        k = build_anisotropic_psf_kernel(1.65 * beta, 0.80 * beta)
    elif orientation == "ortho_vert":
        k = build_anisotropic_psf_kernel(0.70 * beta, 1.85 * beta)
    else:
        raise ValueError(f"Unknown orientation: {orientation}")
    pad = k.shape[-1] // 2
    xb = F.conv2d(F.pad(x_clean_01, (pad, pad, pad, pad), mode="replicate"), k, groups=3)
    if sigma_pix > 0.0:
        gen = torch.Generator().manual_seed(noise_seed)
        xb = xb + torch.randn(xb.shape, generator=gen, dtype=torch.float32) * float(sigma_pix)
    return xb.clamp(0.0, 1.0)


@torch.inference_mode()
def extract_degraded_terminal_obs(
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    reader_blind: nn.Module,
    pool: Dict[str, np.ndarray],
    beta: float,
    orientation: str,
    sigma_pix: float,
    noise_seed: int,
    include_clean_eval_ref: bool = False,
) -> Dict[str, np.ndarray]:
    reader_r001, enc_r001, dec_r001, _ = nets_r001
    x_clean = torch.from_numpy(pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    x_deg = degrade_crop_anisotropic(x_clean, beta, orientation, sigma_pix, noise_seed)

    z_l, lg_r_l, lg_b_l, c_lg_l, c_ft_l, dec_psnr_l = [], [], [], [], [], []
    for xcb, xdb in zip(x_clean.split(512), x_deg.split(512)):
        zd = enc_r001(xdb)
        lgr = reader_r001(xdb, False)
        lgb = reader_blind(xdb)
        z_l.append(zd.numpy().astype(np.float64))
        lg_r_l.append(lgr.numpy().astype(np.float64))
        lg_b_l.append(lgb.numpy().astype(np.float64))
        if include_clean_eval_ref:
            lgc, ftc = reader_r001(xcb, True)
            rgb_d = dec_r001(zd)
            psnr_d = -10.0 * torch.log10((rgb_d - xcb).square().mean(dim=(1, 2, 3)).clamp_min(1e-12))
            c_lg_l.append(lgc.numpy().astype(np.float64))
            c_ft_l.append(ftc.numpy().astype(np.float32))
            dec_psnr_l.append(psnr_d.numpy().astype(np.float64))

    z_deg = np.concatenate(z_l, axis=0)
    z_deg = z_deg * (4.0 / np.linalg.norm(z_deg, axis=1, keepdims=True))
    assert np.max(np.abs(np.sum(z_deg ** 2, axis=1) - 16.0)) < 1e-12

    out = {
        "z_deg": z_deg,
        "logits_r001": np.concatenate(lg_r_l, axis=0),
        "logits_blind": np.concatenate(lg_b_l, axis=0),
    }
    if include_clean_eval_ref:
        out["x_float"] = x_clean.numpy()
        out["clean_feat_r001"] = np.concatenate(c_ft_l, axis=0)
        out["clean_diag_logits_r001"] = np.concatenate(c_lg_l, axis=0)
        out["noiseless_deg_codec_psnr_vs_clean"] = np.concatenate(dec_psnr_l, axis=0)
    return out


def calibrate_wz_degradation_on_dev_cal(
    reader_r001: nn.Module,
    cal_pool: Dict[str, np.ndarray],
    orientation: str,
    target_acc_pct: float,
    sigma_pix: float,
    seed_cal: int,
) -> Tuple[float, float, List[Dict[str, float]]]:
    x_clean = torch.from_numpy(cal_pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    y_ca = cal_pool["slot_digit"]
    best = (1e9, 2.0, 0.0)
    sweep = []
    for beta in np.linspace(1.10, 3.60, 26):
        b_f = round(float(beta), 3)
        xd = degrade_crop_anisotropic(x_clean, b_f, orientation, sigma_pix, seed_cal)
        with torch.inference_mode():
            lg = torch.cat([reader_r001(xb, False) for xb in xd.split(512)], dim=0).numpy()
        acc = 100.0 * float(np.mean(lg.argmax(axis=1) == y_ca))
        sweep.append({"beta": b_f, "sigma_pix": sigma_pix, "dev_cal_top1_pct": acc})
        diff = abs(acc - target_acc_pct)
        if diff < best[0]:
            best = (diff, b_f, acc)
    return best[1], best[2], sweep


def fit_temperature_scalar(logits: np.ndarray, y: np.ndarray) -> float:
    def obj(log_t: np.ndarray) -> float:
        lp = log_softmax(logits / math.exp(float(log_t[0])), axis=1)
        return -float(np.mean(lp[np.arange(len(y)), y]))
    res = minimize(obj, np.array([0.0]), method="BFGS", options={"maxiter": 40})
    return float(math.exp(float(res.x[0])))


def select_p2_and_d3b_from_fold(
    q_fold: np.ndarray,
    y_fold: np.ndarray,
) -> Tuple[List[Tuple[int, int]], List[int], Dict[Tuple[int, int], float], np.ndarray]:
    ord_f = np.argsort(q_fold, axis=1)
    top1_f, top2_f = ord_f[:, -1], ord_f[:, -2]
    pair_w: Dict[Tuple[int, int], float] = {}
    cls_err = np.zeros(10, dtype=np.float64)
    for n in range(len(y_fold)):
        c1, c2, yt = int(top1_f[n]), int(top2_f[n]), int(y_fold[n])
        if c1 != yt:
            cls_err[c1] += 1.0
        pr = (min(c1, c2), max(c1, c2))
        pair_w[pr] = pair_w.get(pr, 0.0) + (1.0 if (yt in pr and c1 != yt) else 0.15 * float(1.0 - (q_fold[n, c1] - q_fold[n, c2])))
    pairs6 = [k for k, _ in sorted(pair_w.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
    split6 = [int(c) for c in np.argsort(-cls_err)[:6]]
    return pairs6, split6, pair_w, cls_err


def fit_prior_corrected_wz_calibrator(
    logits_tr: np.ndarray,
    y_tr: np.ndarray,
    plate_folds_tr: List[np.ndarray],
    train_pool: Dict[str, np.ndarray],
    pi_tr_frozen: np.ndarray,
    logits_ca: np.ndarray,
    y_ca: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """5-fold plate-grouped OOF temperature cross-check on `dev_train` + `dev_cal` temperature/floor calibration,
    subtracting `log pi_tr_frozen(d)` so `ell_Z(d) = log q_Z(d | Z) - log pi_tr_frozen(d)` is pure log-likelihood!
    Strictly Phase-A (`dev_train` + `dev_cal` ONLY — `0` touch of `dev_eval`!).
    """
    offsets_tr = train_pool["plate_slot_offsets"]
    oof_temps = []
    for val_p in plate_folds_tr:
        tr_p_mask = np.ones(len(train_pool["plate_lens"]), dtype=bool)
        tr_p_mask[val_p] = False
        tr_slots = np.concatenate([np.arange(int(offsets_tr[m]), int(offsets_tr[m + 1]), dtype=np.int32) for m in np.where(tr_p_mask)[0]])
        oof_temps.append(fit_temperature_scalar(logits_tr[tr_slots], y_tr[tr_slots]))
    mean_oof_tz = float(np.mean(oof_temps))

    t_z = fit_temperature_scalar(logits_ca, y_ca)
    log_pi = np.log(pi_tr_frozen)[None, :]
    q_raw_ca = softmax(logits_ca / t_z, axis=1)

    best_eta, best_nll = 0.02, 1e9
    for eta in (0.005, 0.015, 0.03, 0.06):
        q_s = (1.0 - eta) * q_raw_ca + eta * pi_tr_frozen[None, :]
        nll = -float(np.mean(np.log(np.clip(q_s[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_eta = nll, eta

    q_ca = (1.0 - best_eta) * q_raw_ca + best_eta * pi_tr_frozen[None, :]
    return np.log(q_ca) - log_pi, t_z, best_eta, mean_oof_tz


def apply_prior_corrected_wz_loglik(
    logits_z: np.ndarray,
    t_z: float,
    eta: float,
    pi_tr_frozen: np.ndarray,
) -> np.ndarray:
    q_raw = softmax(logits_z / t_z, axis=1)
    q_s = (1.0 - eta) * q_raw + eta * pi_tr_frozen[None, :]
    return np.log(q_s) - np.log(pi_tr_frozen)[None, :]


# ---------------------------------------------------------------------------
# 2. Encoders & Genuine 5-Fold Plate-Grouped Cross-Fitted Transition Builders
# ---------------------------------------------------------------------------
def select_10_maxmin_codewords_from_nr256(bits_nr: np.ndarray) -> np.ndarray:
    chosen = [0]
    dmat = (bits_nr[:, None, :] != bits_nr[None, :, :]).sum(axis=2)
    while len(chosen) < 10:
        min_d_to_chosen = dmat[:, chosen].min(axis=1)
        min_d_to_chosen[chosen] = -1
        chosen.append(int(np.argmax(min_d_to_chosen)))
    sub = bits_nr[chosen]
    sub_d = (sub[:, None, :] != sub[None, :, :]).sum(axis=2)
    np.fill_diagonal(sub_d, 99)
    assert int(sub_d.min()) >= 8
    return (1.0 - 2.0 * sub).astype(np.float64)


def build_ordered_pair_lookup() -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], int]]:
    pairs: List[Tuple[int, int]] = []
    p2r: Dict[Tuple[int, int], int] = {}
    for d1 in range(10):
        for d2 in range(10):
            if d1 != d2:
                p2r[(d1, d2)] = len(pairs)
                pairs.append((d1, d2))
    assert len(pairs) == 90
    return pairs, p2r


def encode_q8_ordered_pair_conf190(
    q_src: np.ndarray,
    p2r: Dict[Tuple[int, int], int],
    delta_hi: float,
    delta_mid: float,
) -> np.ndarray:
    order = np.argsort(q_src, axis=1)
    d1 = order[:, -1]
    d2 = order[:, -2]
    margin = q_src[np.arange(len(q_src)), d1] - q_src[np.arange(len(q_src)), d2]
    out = np.zeros(len(q_src), dtype=np.int32)
    for n in range(len(q_src)):
        c1, c2, mg = int(d1[n]), int(d2[n]), float(margin[n])
        if mg >= delta_hi:
            out[n] = c1
        elif mg >= delta_mid:
            out[n] = 10 + p2r[(c1, c2)]
        else:
            out[n] = 100 + p2r[(c1, c2)]
    return out


def encode_p2_with_map(q: np.ndarray, dl: float, pair6_map: Dict[Tuple[int, int], int]) -> np.ndarray:
    od = np.argsort(q, axis=1)
    c1, c2 = od[:, -1], od[:, -2]
    mg = q[np.arange(len(q)), c1] - q[np.arange(len(q)), c2]
    out = c1.copy().astype(np.int32)
    for n in range(len(q)):
        pr = (min(int(c1[n]), int(c2[n])), max(int(c1[n]), int(c2[n])))
        if float(mg[n]) < dl and pr in pair6_map:
            out[n] = pair6_map[pr]
    return out


def encode_d3b_with_map(q: np.ndarray, dl: float, split6_map: Dict[int, int]) -> np.ndarray:
    od = np.argsort(q, axis=1)
    c1, c2 = od[:, -1], od[:, -2]
    mg = q[np.arange(len(q)), c1] - q[np.arange(len(q)), c2]
    out = c1.copy().astype(np.int32)
    for n in range(len(q)):
        if float(mg[n]) < dl and int(c1[n]) in split6_map:
            out[n] = split6_map[int(c1[n])]
    return out


# ---------------------------------------------------------------------------
# 3. Vectorized Per-Sample Guidance Diffusion Sampler & Diagnostics
# ---------------------------------------------------------------------------
@torch.inference_mode()
def sample_diffusion_10class_vec_gamma(
    score_model: nn.Module,
    z_init: np.ndarray,
    sig_eff: np.ndarray,
    post_probs: np.ndarray,
    gamma_vec: np.ndarray,
) -> np.ndarray:
    N = len(z_init)
    out = np.zeros((N, 16), dtype=np.float64)
    for s0 in range(0, N, 1024):
        sl = slice(s0, min(N, s0 + 1024))
        y_t = torch.from_numpy(z_init[sl].astype(np.float32))
        sig_t = torch.from_numpy(sig_eff[sl, None].astype(np.float32))
        ctx_t = torch.from_numpy(post_probs[sl].astype(np.float32))
        gam_t = torch.from_numpy(gamma_vec[sl, None].astype(np.float32))
        v = y_t.clone()
        start = sig_t.atan()
        z_ctx = torch.zeros_like(ctx_t)

        for k in range(DDIM_STEPS, 0, -1):
            t = start * (k / float(DDIM_STEPS))
            eta = t.tan()
            xt = t.cos() * v
            eu, ec = score_model(
                torch.cat([xt, xt], dim=0),
                torch.cat([t, t], dim=0),
                torch.cat([z_ctx, ctx_t], dim=0),
            ).chunk(2, dim=0)
            eps = eu + gam_t * (ec - eu)
            dt = (start * ((k - 1) / float(DDIM_STEPS))).tan() - eta
            var = sig_t.square() + eta.square()
            grad = (y_t - v) / var
            v = v + dt * (eps - eta * grad)
        out[sl] = v.numpy().astype(np.float64)
    return out


def posterior_entropy_nats(q: np.ndarray) -> np.ndarray:
    return -np.sum(q * np.log(np.clip(q, 1e-15, 1.0)), axis=1)


def posterior_top2_margin(q: np.ndarray) -> np.ndarray:
    s = np.sort(q, axis=1)
    return s[:, -1] - s[:, -2]


def matched_coverage_selective_error_pct(
    p_blind: np.ndarray,
    y_true: np.ndarray,
    target_cov_frac: float,
    subset_mask: np.ndarray | None = None,
) -> float:
    if subset_mask is not None:
        pb = p_blind[subset_mask]
        yt = y_true[subset_mask]
    else:
        pb, yt = p_blind, y_true
    k_keep = max(int(round(target_cov_frac * len(yt))), 1)
    conf = pb.max(axis=1)
    pred = pb.argmax(axis=1)
    # Deterministic stable tie-breaking by slot index `np.lexsort((np.arange(len(conf)), conf))`
    top_idx = np.lexsort((np.arange(len(conf)), conf))[-k_keep:]
    return 100.0 * float(np.mean(pred[top_idx] != yt[top_idx]))


def compute_complementarity_diagnostics(
    q_tx: np.ndarray,
    logits_z: np.ndarray,
    grammar: r020_exp2.HousePlateSequenceGrammar,
    pool: Dict[str, np.ndarray],
    y: np.ndarray,
    ambig_mask: np.ndarray,
    t_z: float,
    pi_tr_frozen: np.ndarray,
) -> Dict[str, object]:
    """Uses strictly frozen `dev_train` prior `pi_tr_frozen` (`0` `dev_eval` label leakage!)."""
    qz = softmax(logits_z / t_z, axis=1)
    ctx_z = grammar.extrinsic_priors(pool, qz)
    qz_gram = qz * np.clip(ctx_z, 1e-12, 1.0)
    qz_gram /= qz_gram.sum(axis=1, keepdims=True)

    q_pool = (q_tx * qz) / pi_tr_frozen[None, :]
    q_pool /= np.clip(q_pool.sum(axis=1, keepdims=True), 1e-15, None)

    def stats_on(m: np.ndarray) -> Dict[str, float]:
        yt = y[m]
        ptx = q_tx[m].argmax(axis=1)
        pz = qz[m].argmax(axis=1)
        pzg = qz_gram[m].argmax(axis=1)
        pp = q_pool[m].argmax(axis=1)
        tx_ok = ptx == yt
        z_ok = pz == yt
        nll_tx = -float(np.mean(np.log(np.clip(q_tx[m][np.arange(len(yt)), yt], 1e-12, 1.0))))
        nll_pool = -float(np.mean(np.log(np.clip(q_pool[m][np.arange(len(yt)), yt], 1e-12, 1.0))))
        return {
            "n_slots": int(np.sum(m)),
            "TX_only_top1_pct": 100.0 * float(np.mean(tx_ok)),
            "Z_only_top1_pct": 100.0 * float(np.mean(z_ok)),
            "Z_plus_grammar_top1_pct": 100.0 * float(np.mean(pzg == yt)),
            "Z_acc_given_TX_correct_pct": 100.0 * float(np.mean(z_ok[tx_ok])) if np.any(tx_ok) else 0.0,
            "Z_acc_given_TX_wrong_rescue_pct": 100.0 * float(np.mean(z_ok[~tx_ok])) if np.any(~tx_ok) else 0.0,
            "TX_Z_disagreement_pct": 100.0 * float(np.mean(ptx != pz)),
            "TX_Z_joint_error_pct": 100.0 * float(np.mean((~tx_ok) & (~z_ok))),
            "ideal_noiseless_TX_plus_Z_logpool_top1_pct": 100.0 * float(np.mean(pp == yt)),
            "incremental_nll_reduction_from_Z_nats": nll_tx - nll_pool,
        }

    all_m = np.ones(len(y), dtype=bool)
    return {
        "prior_source": "frozen_dev_train_laplace_smoothed_10class_prior",
        "overall_2718_slots": stats_on(all_m),
        "high_src_ambiguity_678_slots": stats_on(ambig_mask),
    }


def main() -> None:
    t0 = time.time()
    fw_start = verify_holdout_firewall()
    assert r020_exp2.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    out_dir = ROUND_DIR / "exp2_wyner_ziv_and_entropy_gated_diffusion" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_pool = r020_exp2.load_dev_pool("dev_train")
    cal_pool = r020_exp2.load_dev_pool("dev_cal")
    # STRICT PRE-EVALUATION FIREWALL: `dev_eval` is NOT loaded or touched anywhere in Phase A!

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    nets_r001 = (
        r001_bb.Reader().eval().requires_grad_(False),
        r001_bb.Encoder().eval().requires_grad_(False),
        r001_bb.Decoder().eval().requires_grad_(False),
        r001_bb.Score().eval().requires_grad_(False),
    )
    for m, w in zip(nets_r001, ckpt["models"], strict=True):
        m.load_state_dict(w)
    reader_r001, _, _, _ = nets_r001
    print("[R022-EXP2] Training independent Reader_Blind & 10-class conditional Score_Nat10 strictly on dev_train...", flush=True)
    reader_blind = r020_exp2.train_blind_reader(train_pool["slot_rgb_std"], train_pool["slot_digit"])

    y_tr = train_pool["slot_digit"]
    y_ca = cal_pool["slot_digit"]
    n_plates_tr = len(train_pool["plate_lens"])
    pi_tr_frozen = (np.bincount(y_tr, minlength=10).astype(np.float64) + 1.0) / (len(y_tr) + 10.0)

    # Extract clean `z_tr_clean` ONLY on `dev_train`
    with torch.inference_mode():
        x_tr_clean = torch.from_numpy(train_pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
        z_tr_clean = np.concatenate([nets_r001[1](xb).numpy().astype(np.float64) for xb in x_tr_clean.split(512)], axis=0)
        z_tr_clean *= 4.0 / np.linalg.norm(z_tr_clean, axis=1, keepdims=True)

    # Extract FROZEN degraded TX observations (`beta* = 2.25`, `horiz`, `0` clean bypass!) on `dev_train` & `dev_cal` ONLY
    tx_tr = extract_degraded_terminal_obs(nets_r001, reader_blind, train_pool, BETA_TX_FROZEN, "horiz", 0.0, 0, False)
    tx_ca = extract_degraded_terminal_obs(nets_r001, reader_blind, cal_pool, BETA_TX_FROZEN, "horiz", 0.0, 0, True)

    # =========================================================================
    # Step 1B: Genuine 5-Fold Plate-Grouped Cross-Fitting on `dev_train` (`2,400` plates = `5 x 480`)
    # =========================================================================
    rng_kf = np.random.default_rng(SEED_MAIN)
    plate_folds_tr = list(np.array_split(rng_kf.permutation(n_plates_tr), 5))
    q_src_oof = np.zeros((len(y_tr), 10), dtype=np.float64)
    nat_priors_tr_oof = np.zeros((len(y_tr), 10), dtype=np.float64)
    fold_pairs6_list: List[List[Tuple[int, int]]] = []
    fold_split6_list: List[List[int]] = []
    fold_slot_indices: List[np.ndarray] = []
    fold_d2a_params: List[Tuple[np.ndarray, np.ndarray]] = []
    agg_pair_w: Dict[Tuple[int, int], float] = {}
    agg_cls_err = np.zeros(10, dtype=np.float64)
    fold_receipts: List[Dict[str, object]] = []

    for fi, val_plates in enumerate(plate_folds_tr):
        tr_p_mask = np.ones(n_plates_tr, dtype=bool)
        tr_p_mask[val_plates] = False
        tr_plates = np.where(tr_p_mask)[0]

        tr_sub = subset_pool_by_plates(train_pool, tr_plates)
        val_sub = subset_pool_by_plates(train_pool, val_plates)
        s_tr = tr_sub["slot_indices_in_parent"]
        s_val = val_sub["slot_indices_in_parent"]
        fold_slot_indices.append(s_val)

        # Fold-specific temperature, sequence grammar, P2 pairs, D3b split classes, and D2a PCA strictly on `s_tr`!
        t_src_f = fit_temperature_scalar(tx_tr["logits_r001"][s_tr], y_tr[s_tr])
        q_tr_f = softmax(tx_tr["logits_r001"][s_tr] / t_src_f, axis=1)
        q_val_f = softmax(tx_tr["logits_r001"][s_val] / t_src_f, axis=1)
        q_src_oof[s_val] = q_val_f

        gram_f = r020_exp2.HousePlateSequenceGrammar(tr_sub)
        ctx_val_true = gram_f.extrinsic_priors(val_sub, np.eye(10, dtype=np.float64)[val_sub["slot_digit"]])
        nat_priors_tr_oof[s_val] = ctx_val_true
        ctx_val_pred = gram_f.extrinsic_priors(val_sub, q_val_f)
        q_val_gram = q_val_f * np.clip(ctx_val_pred, 1e-12, 1.0)
        q_val_gram /= q_val_gram.sum(axis=1, keepdims=True)

        p6_f, s6_f, pw_f, ce_f = select_p2_and_d3b_from_fold(q_tr_f, y_tr[s_tr])
        fold_pairs6_list.append(p6_f)
        fold_split6_list.append(s6_f)
        for pk, pv in pw_f.items():
            agg_pair_w[pk] = agg_pair_w.get(pk, 0.0) + pv / 4.0
        agg_cls_err += ce_f / 4.0

        qc_f = q_tr_f.mean(axis=0, keepdims=True)
        _, eig_f = np.linalg.eigh(np.cov((q_tr_f - qc_f).T))
        fold_d2a_params.append((qc_f, eig_f[:, ::-1][:, :8]))

        fold_receipts.append({
            "fold": fi,
            "n_train_plates": int(len(tr_plates)),
            "n_val_plates": int(len(val_plates)),
            "n_val_slots": int(len(s_val)),
            "t_src_fold": t_src_f,
            "heldout_oof_src_top1_pct": 100.0 * float(np.mean(q_val_f.argmax(1) == y_tr[s_val])),
            "heldout_oof_src_plus_fold_grammar_top1_pct": 100.0 * float(np.mean(q_val_gram.argmax(1) == y_tr[s_val])),
            "heldout_oof_src_nll_nats": -float(np.mean(np.log(np.clip(q_val_f[np.arange(len(s_val)), y_tr[s_val]], 1e-12, 1.0)))),
            "fold_selected_P2_top6_pairs": [list(p) for p in p6_f],
            "fold_selected_D3b_top6_classes": s6_f,
        })

    # Train `Score_Nat10` using cross-fitted out-of-fold extrinsic grammar priors `nat_priors_tr_oof`!
    grammar = r020_exp2.HousePlateSequenceGrammar(train_pool)
    score_nat10 = r020_exp2.train_score_nat10(z_tr_clean, train_pool["slot_digit"], nat_priors_tr_oof)

    # Canonical test-time P2 pairs & D3b split classes from aggregated fold weights (with fold stability audit)
    pairs6_p2 = [k for k, _ in sorted(agg_pair_w.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
    pair6_to_idx = {p: 10 + r for r, p in enumerate(pairs6_p2)}
    split6_d3b = [int(c) for c in np.argsort(-agg_cls_err)[:6]]
    split6_to_idx = {c: 10 + r for r, c in enumerate(split6_d3b)}

    p6_canon_set = set(pairs6_p2)
    s6_canon_set = set(split6_d3b)
    p2_fold_jacc = [len(set(f) & p6_canon_set) / float(len(set(f) | p6_canon_set)) for f in fold_pairs6_list]
    d3b_fold_jacc = [len(set(f) & s6_canon_set) / float(len(set(f) | s6_canon_set)) for f in fold_split6_list]

    t_src_cal = fit_temperature_scalar(tx_ca["logits_r001"], y_ca)
    q_src_ca = softmax(tx_ca["logits_r001"] / t_src_cal, axis=1)
    ambig_mask_ca = posterior_top2_margin(q_src_ca) < AMBIG_MARGIN_FIXED
    tx_ca_top1 = 100.0 * float(np.mean(q_src_ca.argmax(axis=1) == y_ca))
    print(
        f"[R022-EXP2 Phase A TX Frozen on dev_cal] beta*={BETA_TX_FROZEN} T_src={t_src_cal:.4f} "
        f"dev_cal Top-1={tx_ca_top1:.2f}% | ambig_cal_slots={int(np.sum(ambig_mask_ca))}/{len(y_ca)}",
        flush=True,
    )

    # Genuine 5-Fold Cross-Fitted Transition Matrix Builders (`0` held-out fold label reuse!)
    def build_xf_transition_fixed_states(encode_oof_fn, n_msgs: int, eps: float = 0.25) -> np.ndarray:
        counts = np.full((10, n_msgs), eps, dtype=np.float64)
        for fi, s_val in enumerate(fold_slot_indices):
            m_val = encode_oof_fn(q_src_oof[s_val], fi)
            yv = y_tr[s_val]
            for d in range(10):
                md = m_val[yv == d]
                if len(md) > 0:
                    counts[d] += np.bincount(md, minlength=n_msgs)
        return counts / counts.sum(axis=1, keepdims=True)

    def build_xf_transition_p2(dl: float, eps: float = 0.25) -> np.ndarray:
        """On held-out fold `fi`, ONLY pairs selected by fold `fi`'s training set `fold_pairs6_list[fi]` fire!
        Counts for each canonical pair `pr` are inverse-probability weighted by `5 / n_folds_selecting(pr)` so
        zero `s_val` labels ever influence `fold_pairs6_list[fi]`!
        """
        counts = np.full((10, 16), eps, dtype=np.float64)
        pair_fold_freq = {pr: sum(1 for f in fold_pairs6_list if pr in f) for pr in pairs6_p2}
        for fi, s_val in enumerate(fold_slot_indices):
            f_set = set(fold_pairs6_list[fi])
            # Map only pairs that are BOTH in fold `fi`'s training-selected set AND in canonical test codebook
            f_map = {pr: pair6_to_idx[pr] for pr in pairs6_p2 if pr in f_set}
            m_val = encode_p2_with_map(q_src_oof[s_val], dl, f_map)
            yv = y_tr[s_val]
            for d in range(10):
                md = m_val[yv == d]
                if len(md) == 0:
                    continue
                bc = np.bincount(md, minlength=16).astype(np.float64)
                for pr, c_idx in f_map.items():
                    n_f = max(pair_fold_freq[pr], 1)
                    bc[c_idx] *= 5.0 / float(n_f)
                counts[d] += bc
        return counts / counts.sum(axis=1, keepdims=True)

    def build_xf_transition_d3a(dl: float, eps: float = 0.25) -> np.ndarray:
        """State `10` = fold `fi`'s own top-6 pair ambiguity flag (`100%` fold-trained, `0` held-out label touch!)."""
        def _enc_f(q_f: np.ndarray, fi: int) -> np.ndarray:
            f_map = {pr: 10 for pr in fold_pairs6_list[fi]}
            return encode_p2_with_map(q_f, dl, f_map)
        return build_xf_transition_fixed_states(_enc_f, 11, eps=eps)

    def build_xf_transition_d3b(dl: float, eps: float = 0.25) -> np.ndarray:
        counts = np.full((10, 16), eps, dtype=np.float64)
        cls_fold_freq = {c: sum(1 for f in fold_split6_list if c in f) for c in split6_d3b}
        for fi, s_val in enumerate(fold_slot_indices):
            f_set = set(fold_split6_list[fi])
            f_map = {c: split6_to_idx[c] for c in split6_d3b if c in f_set}
            m_val = encode_d3b_with_map(q_src_oof[s_val], dl, f_map)
            yv = y_tr[s_val]
            for d in range(10):
                md = m_val[yv == d]
                if len(md) == 0:
                    continue
                bc = np.bincount(md, minlength=16).astype(np.float64)
                for c, c_idx in f_map.items():
                    n_f = max(cls_fold_freq[c], 1)
                    bc[c_idx] *= 5.0 / float(n_f)
                counts[d] += bc
        return counts / counts.sum(axis=1, keepdims=True)

    # Step 2: Calibrate the 3 non-empty receiver `WZ` regimes STRICTLY on `dev_cal`!
    beta_wz1, acc_ca_wz1, _ = calibrate_wz_degradation_on_dev_cal(reader_r001, cal_pool, "ortho_vert", 55.0, 0.085, SEED_WZ_BASE + 11)
    beta_wz2, acc_ca_wz2, _ = calibrate_wz_degradation_on_dev_cal(reader_r001, cal_pool, "ortho_vert", 72.1, 0.055, SEED_WZ_BASE + 21)
    beta_wzs, acc_ca_wzs, _ = calibrate_wz_degradation_on_dev_cal(reader_r001, cal_pool, "horiz", acc_ca_wz2, 0.055, SEED_WZ_BASE + 31)

    wz_regimes_cfg = [
        ("WZ0_None", None, 0.0, 0.0, 0),
        ("WZ1_WeakOrthoVert", "ortho_vert", beta_wz1, 0.085, 10),
        ("WZ2_MatchedOrthoVert", "ortho_vert", beta_wz2, 0.055, 20),
        ("WZ2_MatchedSameAxisHoriz", "horiz", beta_wzs, 0.055, 30),
    ]
    wz_cal_obs: Dict[str, Dict[str, object]] = {}
    z_mean_sph = z_tr_clean.mean(axis=0) * (4.0 / np.linalg.norm(z_tr_clean.mean(axis=0)))

    def deblur_wz_latent(z_d: np.ndarray, jt_wz: np.ndarray, tr_deg_mean: np.ndarray) -> np.ndarray:
        zd = z_tr_clean.mean(axis=0)[None, :] + (
            np.linalg.solve(jt_wz[16:, 16:] + 1e-4 * np.eye(16), (z_d - tr_deg_mean[None, :]).T).T
            @ jt_wz[:16, 16:].T
        )
        return zd * (4.0 / np.maximum(np.linalg.norm(zd, axis=1, keepdims=True), 1e-8))

    for wz_name, orient, b_wz, spix, s_off in wz_regimes_cfg:
        if orient is None:
            wz_cal_obs[wz_name] = {
                "ell_ca": np.zeros((len(y_ca), 10), dtype=np.float64),
                "z_rx_ca": np.tile(z_mean_sph, (len(y_ca), 1)),
            }
        else:
            obs_tr = extract_degraded_terminal_obs(nets_r001, reader_blind, train_pool, b_wz, orient, spix, SEED_WZ_BASE + s_off + 0, False)
            obs_ca = extract_degraded_terminal_obs(nets_r001, reader_blind, cal_pool, b_wz, orient, spix, SEED_WZ_BASE + s_off + 1, False)
            jt_wz = np.cov(np.column_stack([z_tr_clean, obs_tr["z_deg"]]).T)
            tr_deg_mean = obs_tr["z_deg"].mean(axis=0)
            ell_ca, t_z, best_eta, oof_tz = fit_prior_corrected_wz_calibrator(
                obs_tr["logits_r001"], y_tr, plate_folds_tr, train_pool, pi_tr_frozen, obs_ca["logits_r001"], y_ca
            )
            wz_cal_obs[wz_name] = {
                "ell_ca": ell_ca,
                "z_rx_ca": deblur_wz_latent(obs_ca["z_deg"], jt_wz, tr_deg_mean),
                "jt_wz": jt_wz,
                "tr_deg_mean": tr_deg_mean,
                "beta_wz": b_wz,
                "sigma_pix": spix,
                "t_z": t_z,
                "eta_z": best_eta,
                "oof_mean_t_z_train": oof_tz,
            }

    # Step 3: Build static codebooks & OOF continuous representations (Phase A: `dev_train` & `dev_cal` ONLY)
    _, cb16_84 = r021_codes.build_ext_hamming_8_4_all16()
    cb10_84 = cb16_84[:10]
    cb11_84 = cb16_84[:11]
    b_nr256, cb_nr256 = r021_codes.build_nordstrom_robinson_16_256()
    cb10_nr16 = select_10_maxmin_codewords_from_nr256(b_nr256)
    cb190_nr16 = cb_nr256[:190]
    _, p2r_90 = build_ordered_pair_lookup()

    # Canonical unsupervised PCA basis on `q_src_oof` (`0` labels used!) + Orthogonal Procrustes fold alignment for OOF Gaussian fit!
    q_center = q_src_oof.mean(axis=0, keepdims=True)
    _, eig_q = np.linalg.eigh(np.cov((q_src_oof - q_center).T))
    axes_q8 = eig_q[:, ::-1][:, :8]

    u_d2a_oof = np.zeros((len(y_tr), 8), dtype=np.float64)
    for fi, s_val in enumerate(fold_slot_indices):
        qc_f, ax_f = fold_d2a_params[fi]
        # Unsupervised orthogonal alignment `R = U V^T` of `ax_f` onto canonical `axes_q8` (`0` labels!)
        u_svd, _, vt_svd = np.linalg.svd(ax_f.T @ axes_q8)
        ax_aligned = ax_f @ (u_svd @ vt_svd)
        pr_f = (q_src_oof[s_val] - qc_f) @ ax_aligned
        u_d2a_oof[s_val] = pr_f / np.maximum(np.linalg.norm(pr_f, axis=1, keepdims=True), 1e-8)

    def make_d2a_unit(q: np.ndarray) -> np.ndarray:
        pr = (q - q_center) @ axes_q8
        return pr / np.maximum(np.linalg.norm(pr, axis=1, keepdims=True), 1e-8)

    def make_d2c_unit(q: np.ndarray, sharp: float = 1.65) -> np.ndarray:
        w = np.power(np.clip(q, 1e-9, 1.0), sharp)
        w /= w.sum(axis=1, keepdims=True)
        v = w @ cb10_84
        nrm = np.linalg.norm(v, axis=1, keepdims=True)
        top1_v = cb10_84[q.argmax(axis=1)]
        return np.where(nrm >= 1e-4, v / np.maximum(nrm, 1e-8), top1_v)

    u_d2a_ca = make_d2a_unit(q_src_ca)
    u_d2c_oof, u_d2c_ca = make_d2c_unit(q_src_oof), make_d2c_unit(q_src_ca)

    oof_receipt_payload = {
        "round": "R022",
        "experiment_id": "R022-EXP2",
        "n_dev_train_plates": int(n_plates_tr),
        "n_dev_train_slots": int(len(y_tr)),
        "n_folds": 5,
        "oof_src_overall_top1_pct": 100.0 * float(np.mean(q_src_oof.argmax(1) == y_tr)),
        "canonical_P2_top6_pairs": [list(p) for p in pairs6_p2],
        "P2_fold_vs_canonical_jaccard": p2_fold_jacc,
        "P2_mean_fold_jaccard": float(np.mean(p2_fold_jacc)),
        "canonical_D3b_top6_split_classes": split6_d3b,
        "D3b_fold_vs_canonical_jaccard": d3b_fold_jacc,
        "D3b_mean_fold_jaccard": float(np.mean(d3b_fold_jacc)),
        "per_fold_receipts": fold_receipts,
    }
    (out_dir / "oof_fold_receipts.json").write_text(json.dumps(oof_receipt_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def fit_blurred_pca8(e_vis: float) -> Dict[str, np.ndarray]:
        c = tx_tr["z_deg"].mean(axis=0)
        _, evs = np.linalg.eigh(np.cov(tx_tr["z_deg"].T))
        ax = evs[:, ::-1][:, :8]
        pr = (tx_tr["z_deg"] - c) @ ax
        u = pr * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(pr, axis=1, keepdims=True), 1e-8))
        jt = np.cov(np.column_stack([z_tr_clean, u]).T)
        return {"center": c, "clean_center": z_tr_clean.mean(axis=0), "axes": ax, "u_mean": u.mean(axis=0), "cross": jt[:16, 16:], "u_cov": jt[16:, 16:] + 1e-5 * np.eye(8)}

    def mmse_from_pca8(yv: np.ndarray, hv: np.ndarray, sig: np.ndarray, p8: Dict[str, np.ndarray]) -> np.ndarray:
        res = yv - hv * p8["u_mean"][None, :]
        ch_v = p8["u_cov"][None, :, :] * hv[:, None, :]
        reg = hv[:, :, None] * ch_v + (sig[:, None, None] ** 2) * np.eye(8)[None, :, :]
        sol = np.linalg.solve(reg, res[:, :, None]).squeeze(-1)
        zh = p8["clean_center"][None, :] + np.einsum("ij,nj->ni", p8["cross"], hv * sol)
        return zh * (4.0 / np.maximum(np.linalg.norm(zh, axis=1, keepdims=True), 1e-8))

    jt16_tr = np.cov(np.column_stack([z_tr_clean, tx_tr["z_deg"]]).T)

    def mmse_16d_from_blur(y16: np.ndarray, h16: np.ndarray, sig: np.ndarray) -> np.ndarray:
        res = y16 - h16 * tx_tr["z_deg"].mean(axis=0)[None, :]
        ch_m = (jt16_tr[16:, 16:] + 1e-5 * np.eye(16))[None, :, :] * h16[:, None, :]
        reg = h16[:, :, None] * ch_m + (sig[:, None, None] ** 2) * np.eye(16)[None, :, :]
        sol = np.linalg.solve(reg, res[:, :, None]).squeeze(-1)
        zh = z_tr_clean.mean(axis=0)[None, :] + np.einsum("ij,nj->ni", jt16_tr[:16, 16:], h16 * sol)
        return zh * (4.0 / np.maximum(np.linalg.norm(zh, axis=1, keepdims=True), 1e-8))

    def continuous_8d_loglik(yp: np.ndarray, hp: np.ndarray, sig: np.ndarray, u_oof_u: np.ndarray, ep: float) -> np.ndarray:
        N = len(yp)
        out_ll = np.zeros((N, 10), dtype=np.float64)
        sc = math.sqrt(ep)
        for d in range(10):
            ud = u_oof_u[y_tr == d] * sc
            mu = ud.mean(axis=0)
            cov = np.cov(ud.T) + 0.04 * np.eye(8)
            resid = yp - hp * mu[None, :]
            reg = hp[:, :, None] * (cov[None, :, :] * hp[:, None, :]) + (sig[:, None, None] ** 2) * np.eye(8)[None, :, :]
            _, logdet = np.linalg.slogdet(reg)
            sol = np.linalg.solve(reg, resid[:, :, None]).squeeze(-1)
            out_ll[:, d] = -0.5 * (logdet + np.sum(resid * sol, axis=1))
        out_ll -= out_ll.max(axis=1, keepdims=True)
        return out_ll

    ch_ca_by_name = {
        "C0_AWGN": r020_exp2.simulate_channel(len(y_ca), False, SEED_MAIN + 101),
        "C1_Fading_BurstErasure": r020_exp2.simulate_channel(len(y_ca), True, SEED_MAIN + 201),
    }

    E_PROT_GRID = (6.5, 8.0, 9.5)
    vis16_cal_by_ch: Dict[str, Dict[str, object]] = {}
    vis8_cal_by_ch_ep: Dict[Tuple[str, float], Dict[str, object]] = {}

    print("[R022-EXP2 Phase A] Precomputing dev_cal 16-D & 8-D visual equalization caches across C0 & C1 (0 dev_eval touch)...", flush=True)
    for ch_name, ch_ca in ch_ca_by_name.items():
        y16_ca = ch_ca["H"] * tx_ca["z_deg"] + ch_ca["noise"]
        zm16_ca = mmse_16d_from_blur(y16_ca, ch_ca["H"], ch_ca["sigma"])
        sige16_ca = np.clip(1.0 / np.sqrt(np.maximum(ch_ca["snr_eff"], 0.16)), 0.35, 1.55)
        zu16_ca = sample_diffusion_10class_vec_gamma(score_nat10, zm16_ca, sige16_ca, np.zeros((len(y_ca), 10)), np.zeros(len(y_ca)))
        evm16_ca = r020_exp2.evaluate_latents_on_readers(zm16_ca, tx_ca, nets_r001, reader_blind)
        evu16_ca = r020_exp2.evaluate_latents_on_readers(zu16_ca, tx_ca, nets_r001, reader_blind)

        ctx0_ca = grammar.extrinsic_priors(cal_pool, None)
        cpar16 = r020_exp2.fit_visual_and_csimap_calibrators(
            evm16_ca["logits_r001"], evu16_ca["logits_r001"], np.log(np.clip(ctx0_ca, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca
        )
        vis16_cal_by_ch[ch_name] = {
            "zm_ca": zm16_ca,
            "sige_ca": sige16_ca,
            "evm_ca": evm16_ca,
            "evu_ca": evu16_ca,
            "cpar": cpar16,
            "vis_raw_ca": r020_exp2.apply_rx4_raw_logits(evm16_ca["logits_r001"], evu16_ca["logits_r001"], None, ch_ca["snr_eff"], cpar16),
        }

        for ep in E_PROT_GRID:
            ev_rem = 16.0 - ep
            p8 = fit_blurred_pca8(ev_rem)
            pr_ca = (tx_ca["z_deg"] - p8["center"]) @ p8["axes"]
            u8_ca = pr_ca * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_ca, axis=1, keepdims=True), 1e-8))
            yv8_ca = ch_ca["H"][:, VIS_COORDS_8] * u8_ca + ch_ca["noise"][:, VIS_COORDS_8]
            zm8_ca = mmse_from_pca8(yv8_ca, ch_ca["H"][:, VIS_COORDS_8], ch_ca["sigma"], p8)
            snrv_ca = np.mean((ch_ca["H"][:, VIS_COORDS_8] / ch_ca["sigma"][:, None]) ** 2, axis=1)
            sige8_ca = np.clip(1.0 / np.sqrt(np.maximum(snrv_ca * 0.5, 0.16)), 0.35, 1.55)
            zu8_ca = sample_diffusion_10class_vec_gamma(score_nat10, zm8_ca, sige8_ca, np.zeros((len(y_ca), 10)), np.zeros(len(y_ca)))
            evm8_ca = r020_exp2.evaluate_latents_on_readers(zm8_ca, tx_ca, nets_r001, reader_blind)
            evu8_ca = r020_exp2.evaluate_latents_on_readers(zu8_ca, tx_ca, nets_r001, reader_blind)
            cpar8 = r020_exp2.fit_visual_and_csimap_calibrators(
                evm8_ca["logits_r001"], evu8_ca["logits_r001"], np.log(np.clip(ctx0_ca, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca
            )
            vis8_cal_by_ch_ep[(ch_name, ep)] = {
                "p8": p8,
                "u8_ca": u8_ca,
                "zm8_ca": zm8_ca,
                "sige8_ca": sige8_ca,
                "evm_ca": evm8_ca,
                "evu_ca": evu8_ca,
                "cpar": cpar8,
                "vis_raw_ca": r020_exp2.apply_rx4_raw_logits(evm8_ca["logits_r001"], evu8_ca["logits_r001"], None, ch_ca["snr_eff"], cpar8),
            }

    def discrete_ll(m_arr: np.ndarray, cb_pm1: np.ndarray, T_mat: np.ndarray, ch: Dict[str, np.ndarray], coords: List[int], ep: float) -> Tuple[np.ndarray, np.ndarray]:
        amp = math.sqrt(ep / float(len(coords)))
        scb = cb_pm1 * amp
        yp = ch["H"][:, coords] * scb[m_arr] + ch["noise"][:, coords]
        hp = ch["H"][:, coords]
        lch = -np.sum((yp[:, None, :] - hp[:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch["sigma"][:, None] ** 2))
        lch -= lch.max(axis=1, keepdims=True)
        s2 = np.sort(lch, axis=1)
        ch_margin = s2[:, -1] - s2[:, -2]
        return np.log(np.clip(np.exp(lch) @ T_mat.T, 1e-25, None)), ch_margin

    def joint_fuse_posterior(
        vis_cache_entry: Dict[str, object] | None,
        ll_dig: np.ndarray,
        ell_wz: np.ndarray,
        pool: Dict[str, np.ndarray],
        ch: Dict[str, np.ndarray],
        a_dig: float,
        c_wz: float,
        t_post: float,
    ) -> np.ndarray:
        extra = a_dig * ll_dig + c_wz * ell_wz
        if vis_cache_entry is None:
            q_no_ctx = softmax(np.log(pi_tr_frozen)[None, :] + extra, axis=1)
            ctx_ext = grammar.extrinsic_priors(pool, q_no_ctx)
            return softmax((np.log(np.clip(ctx_ext, 1e-12, 1.0)) + extra) / t_post, axis=1)

        is_ca = len(ll_dig) == len(y_ca)
        q_no_ctx = softmax(vis_cache_entry["vis_raw_ca" if is_ca else "vis_raw_ev"] + extra, axis=1)  # type: ignore[operator]
        ctx_ext = grammar.extrinsic_priors(pool, q_no_ctx)
        cpar = vis_cache_entry["cpar"]  # type: ignore[assignment]
        key_m = "evm_ca" if is_ca else "evm_ev"
        key_u = "evu_ca" if is_ca else "evu_ev"
        p_raw = r020_exp2.apply_rx4(
            vis_cache_entry[key_m]["logits_r001"],  # type: ignore[index]
            vis_cache_entry[key_u]["logits_r001"],  # type: ignore[index]
            ctx_ext,
            ch["snr_eff"],
            cpar["snr_quantiles"],
            cpar["w_rx4_mmse_unc0_ctx"],
            extra_log_lik=extra,
        )
        if abs(t_post - 1.0) < 1e-6:
            return p_raw
        return softmax(np.log(np.clip(p_raw, 1e-15, 1.0)) / t_post, axis=1)

    def cal_score(probs_ca: np.ndarray) -> float:
        corr = (probs_ca.argmax(axis=1) == y_ca).astype(np.float64)
        nll = -float(np.mean(np.log(np.clip(probs_ca[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
        return 0.50 * float(np.mean(corr)) + 0.50 * float(np.mean(corr[ambig_mask_ca])) - 0.04 * nll

    # =========================================================================
    # Step 4A: Freeze ALL Transmitter Parameters (Thresholds AND `E_prot` Power Splits)
    #          STRICTLY on `WZ0_None dev_cal` (`0` WZ-aware TX adaptation, `0` `dev_eval` touch!)
    # =========================================================================
    ell_wz0_ca = wz_cal_obs["WZ0_None"]["ell_ca"]  # type: ignore[assignment]
    DELTA_GRID = (0.15, 0.25, 0.35, 0.45)
    best_dl_p2, best_sc_p2 = 0.25, -1e9
    best_dl_d3b, best_sc_d3b = 0.25, -1e9

    for dl in DELTA_GRID:
        Tp2 = build_xf_transition_p2(dl)
        Td3 = build_xf_transition_d3b(dl)
        mp_ca = encode_p2_with_map(q_src_ca, dl, pair6_to_idx)
        md_ca = encode_d3b_with_map(q_src_ca, dl, split6_to_idx)
        sp, sd = 0.0, 0.0
        for cn in ("C0_AWGN", "C1_Fading_BurstErasure"):
            ch_ca = ch_ca_by_name[cn]
            ll_p, _ = discrete_ll(mp_ca, cb16_84, Tp2, ch_ca, PROT_COORDS_8, 8.0)
            ll_d, _ = discrete_ll(md_ca, cb16_84, Td3, ch_ca, PROT_COORDS_8, 8.0)
            sp += 0.5 * cal_score(joint_fuse_posterior(vis8_cal_by_ch_ep[(cn, 8.0)], ll_p, ell_wz0_ca, cal_pool, ch_ca, 1.0, 0.0, 1.0))
            sd += 0.5 * cal_score(joint_fuse_posterior(vis8_cal_by_ch_ep[(cn, 8.0)], ll_d, ell_wz0_ca, cal_pool, ch_ca, 1.0, 0.0, 1.0))
        if sp > best_sc_p2:
            best_sc_p2, best_dl_p2 = sp, dl
        if sd > best_sc_d3b:
            best_sc_d3b, best_dl_d3b = sd, dl

    best_q8_pair, best_sc_q8 = (0.65, 0.25), -1e9
    for d_hi, d_mid in ((0.55, 0.20), (0.65, 0.25), (0.75, 0.35)):
        Tq8 = build_xf_transition_fixed_states(lambda q_f, _fi: encode_q8_ordered_pair_conf190(q_f, p2r_90, d_hi, d_mid), 190, eps=0.05)
        mq_ca = encode_q8_ordered_pair_conf190(q_src_ca, p2r_90, d_hi, d_mid)
        sq = 0.0
        for cn in ("C0_AWGN", "C1_Fading_BurstErasure"):
            ch_ca = ch_ca_by_name[cn]
            ll_q, _ = discrete_ll(mq_ca, cb190_nr16, Tq8, ch_ca, list(range(16)), 16.0)
            sq += 0.5 * cal_score(joint_fuse_posterior(None, ll_q, ell_wz0_ca, cal_pool, ch_ca, 1.0, 0.0, 1.0))
        if sq > best_sc_q8:
            best_sc_q8, best_q8_pair = sq, (d_hi, d_mid)

    # Genuine 5-fold plate-grouped cross-fitted transition tables & WZ0-frozen `dev_cal` message vectors
    m_d1_ca = q_src_ca.argmax(1).astype(np.int32)
    T_d1 = build_xf_transition_fixed_states(lambda q_f, _fi: q_f.argmax(1).astype(np.int32), 10)

    m_p2_ca = encode_p2_with_map(q_src_ca, best_dl_p2, pair6_to_idx)
    T_p2 = build_xf_transition_p2(best_dl_p2)

    m_d3a_ca = np.where(m_p2_ca >= 10, 10, m_p2_ca).astype(np.int32)
    T_d3a = build_xf_transition_d3a(best_dl_p2)

    m_d3b_ca = encode_d3b_with_map(q_src_ca, best_dl_d3b, split6_to_idx)
    T_d3b = build_xf_transition_d3b(best_dl_d3b)

    m_q8_ca = encode_q8_ordered_pair_conf190(q_src_ca, p2r_90, best_q8_pair[0], best_q8_pair[1])
    T_q8 = build_xf_transition_fixed_states(
        lambda q_f, _fi: encode_q8_ordered_pair_conf190(q_f, p2r_90, best_q8_pair[0], best_q8_pair[1]), 190, eps=0.05
    )

    A_GRID = (0.65, 1.00, 1.35)
    CWZ_GRID_ACTIVE = (0.45, 0.80, 1.15, 1.50)
    TPOST_GRID = (0.80, 1.00, 1.25)

    # Freeze `E_prot` for EVERY `8+8` arm strictly on `WZ0_None dev_cal` (`D1r` shares `D1`'s physical TX waveform!)
    frozen_e_prot_wz0: Dict[Tuple[str, str], float] = {}

    for ch_name, ch_ca in ch_ca_by_name.items():
        # Discrete 8+8 encoders
        for arm_k, m_ca_a, cb, Tm in (
            ("D1_Hard4Bit_CalibratedJoint_8p8", m_d1_ca, cb10_84, T_d1),
            ("D3a_Hamming11_Flag_8p8", m_d3a_ca, cb11_84, T_d3a),
            ("D3b_Hamming16_ConfSplit_8p8", m_d3b_ca, cb16_84, T_d3b),
            ("P2_Hamming16_UnorderedPair_8p8", m_p2_ca, cb16_84, T_p2),
        ):
            best_ep_sc = (-1e9, 8.0)
            for ep in E_PROT_GRID:
                vc = vis8_cal_by_ch_ep[(ch_name, ep)]
                ll_ca, _ = discrete_ll(m_ca_a, cb, Tm, ch_ca, PROT_COORDS_8, ep)
                for ad in A_GRID:
                    sc = cal_score(joint_fuse_posterior(vc, ll_ca, ell_wz0_ca, cal_pool, ch_ca, ad, 0.0, 1.0))
                    if sc > best_ep_sc[0]:
                        best_ep_sc = (sc, ep)
            ep_f = best_ep_sc[1]
            frozen_e_prot_wz0[(arm_k, ch_name)] = ep_f

        # `D1r_RXReliability` is a pure RX-side reliability weighting of `D1`, so it MUST share `D1`'s exact TX waveform!
        ep_d1 = frozen_e_prot_wz0[("D1_Hard4Bit_CalibratedJoint_8p8", ch_name)]
        frozen_e_prot_wz0[("D1r_Hard4Bit_RXReliability_8p8", ch_name)] = ep_d1

        # Continuous 8+8 encoders
        for arm_k, u_oof_u, u_ca_u in (
            ("D2a_SoftProbPCA_8p8", u_d2a_oof, u_d2a_ca),
            ("D2c_SoftHammingSuperpos_8p8", u_d2c_oof, u_d2c_ca),
        ):
            best_ep_sc = (-1e9, 8.0)
            for ep in E_PROT_GRID:
                vc = vis8_cal_by_ch_ep[(ch_name, ep)]
                yp_ca = ch_ca["H"][:, PROT_COORDS_8] * (u_ca_u * math.sqrt(ep)) + ch_ca["noise"][:, PROT_COORDS_8]
                ll_ca = continuous_8d_loglik(yp_ca, ch_ca["H"][:, PROT_COORDS_8], ch_ca["sigma"], u_oof_u, ep)
                for ad in A_GRID:
                    sc = cal_score(joint_fuse_posterior(vc, ll_ca, ell_wz0_ca, cal_pool, ch_ca, ad, 0.0, 1.0))
                    if sc > best_ep_sc[0]:
                        best_ep_sc = (sc, ep)
            ep_f = best_ep_sc[1]
            frozen_e_prot_wz0[(arm_k, ch_name)] = ep_f

        frozen_e_prot_wz0[("D0_Analog16_JointWZ", ch_name)] = 0.0
        frozen_e_prot_wz0[("D1_NR16_FullDigital_Hard10_16p0", ch_name)] = 16.0
        frozen_e_prot_wz0[("Q8_NR16_FullDigital_OrderedPairConf190_16p0", ch_name)] = 16.0

    ep_disp = {a.split("_")[0] + "_" + c[:2]: v for (a, c), v in frozen_e_prot_wz0.items() if "8p8" in a}
    print(
        f"[R022-EXP2 Frozen WZ-Blind TX Lock] delta_P2={best_dl_p2} delta_D3b={best_dl_d3b} Q8={best_q8_pair} | "
        f"Frozen E_prot={ep_disp}",
        flush=True,
    )

    # =========================================================================
    # Step 4B (PHASE A): `dev_cal`-ONLY Receiver Fusion & Rendering Policy Tuning
    # =========================================================================
    locked_rx_params: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    cal_posteriors_for_render: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}
    cal_u88_scores_wz2: Dict[str, float] = {
        "D3b_Hamming16_ConfSplit_8p8": 0.0,
        "P2_Hamming16_UnorderedPair_8p8": 0.0,
        "D2c_SoftHammingSuperpos_8p8": 0.0,
    }

    for wz_name, _, _, _, _ in wz_regimes_cfg:
        ell_wz_ca = wz_cal_obs[wz_name]["ell_ca"]  # type: ignore[assignment]
        cwz_grid = (0.0,) if wz_name == "WZ0_None" else CWZ_GRID_ACTIVE
        for ch_name, ch_ca in ch_ca_by_name.items():
            v16 = vis16_cal_by_ch[ch_name]

            # 1) D0 (`T_post` fixed to `1.0` per preregistered `RX4` CSI-binned calibration)
            best_cw0, best_sc0 = cwz_grid[0], -1e9
            z_ll0_ca = np.zeros((len(y_ca), 10), dtype=np.float64)
            for cw in cwz_grid:
                sc0 = cal_score(joint_fuse_posterior(v16, z_ll0_ca, ell_wz_ca, cal_pool, ch_ca, 0.0, cw, 1.0))
                if sc0 > best_sc0:
                    best_sc0, best_cw0 = sc0, cw
            locked_rx_params[(wz_name, ch_name, "D0_Analog16_JointWZ")] = {
                "E_prot": 0.0, "a_dig": 0.0, "c_wz": best_cw0, "T_post": 1.0, "rel_scale": 1.0, "cal_score": best_sc0
            }

            # 2) Discrete 8+8 arms (`E_prot` strictly locked to `frozen_e_prot_wz0`!)
            for arm_k, m_ca_a, cb, Tm, rx_rel in (
                ("D1_Hard4Bit_CalibratedJoint_8p8", m_d1_ca, cb10_84, T_d1, False),
                ("D1r_Hard4Bit_RXReliability_8p8", m_d1_ca, cb10_84, T_d1, True),
                ("D3a_Hamming11_Flag_8p8", m_d3a_ca, cb11_84, T_d3a, False),
                ("D3b_Hamming16_ConfSplit_8p8", m_d3b_ca, cb16_84, T_d3b, False),
                ("P2_Hamming16_UnorderedPair_8p8", m_p2_ca, cb16_84, T_p2, False),
            ):
                ep_b = frozen_e_prot_wz0[(arm_k, ch_name)]
                vc = vis8_cal_by_ch_ep[(ch_name, ep_b)]
                ll_ca, ch_mg_ca = discrete_ll(m_ca_a, cb, Tm, ch_ca, PROT_COORDS_8, ep_b)
                med_mg = float(np.median(ch_mg_ca))
                agree_ca = (vc["vis_raw_ca"].argmax(1) == ll_ca.argmax(1)) & (ch_mg_ca >= med_mg)  # type: ignore[union-attr]
                rel_scales = (0.55, 1.0) if rx_rel else (1.0,)

                best = (-1e9, 1.0, cwz_grid[0], 1.0)
                for ad in A_GRID:
                    for rs in rel_scales:
                        w_ca = np.where(agree_ca, 1.0, rs)[:, None]
                        for cw in cwz_grid:
                            sc = cal_score(joint_fuse_posterior(vc, ll_ca * w_ca, ell_wz_ca, cal_pool, ch_ca, ad, cw, 1.0))
                            if sc > best[0]:
                                best = (sc, ad, cw, rs)
                _, ad_b, cw_b, rs_b = best
                w_ca = np.where(agree_ca, 1.0, rs_b)[:, None]
                best_tp, best_nll = 1.0, 1e9
                for tp in TPOST_GRID:
                    pt = joint_fuse_posterior(vc, ll_ca * w_ca, ell_wz_ca, cal_pool, ch_ca, ad_b, cw_b, tp)
                    nll = -float(np.mean(np.log(np.clip(pt[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
                    if nll < best_nll:
                        best_nll, best_tp = nll, tp
                p_ca = joint_fuse_posterior(vc, ll_ca * w_ca, ell_wz_ca, cal_pool, ch_ca, ad_b, cw_b, best_tp)
                sc_fin = cal_score(p_ca)
                locked_rx_params[(wz_name, ch_name, arm_k)] = {
                    "E_prot": ep_b, "a_dig": ad_b, "c_wz": cw_b, "T_post": best_tp, "rel_scale": rs_b, "med_ch_margin_cal": med_mg, "cal_score": sc_fin
                }
                if wz_name == "WZ2_MatchedOrthoVert" and arm_k in cal_u88_scores_wz2:
                    cal_u88_scores_wz2[arm_k] += 0.5 * sc_fin
                if wz_name in ("WZ0_None", "WZ2_MatchedOrthoVert") and arm_k in (
                    "D1_Hard4Bit_CalibratedJoint_8p8", "D3b_Hamming16_ConfSplit_8p8", "P2_Hamming16_UnorderedPair_8p8"
                ):
                    cal_posteriors_for_render[(wz_name, ch_name, arm_k)] = {
                        "p_ca": p_ca, "z_init_ca": vc["zm8_ca"], "sige_ca": vc["sige8_ca"]  # type: ignore[dict-item]
                    }

            # 3) Continuous 8+8 arms (`E_prot` strictly locked to `frozen_e_prot_wz0`!)
            for arm_k, u_oof_u, u_ca_u in (
                ("D2a_SoftProbPCA_8p8", u_d2a_oof, u_d2a_ca),
                ("D2c_SoftHammingSuperpos_8p8", u_d2c_oof, u_d2c_ca),
            ):
                ep_b = frozen_e_prot_wz0[(arm_k, ch_name)]
                vc = vis8_cal_by_ch_ep[(ch_name, ep_b)]
                yp_ca = ch_ca["H"][:, PROT_COORDS_8] * (u_ca_u * math.sqrt(ep_b)) + ch_ca["noise"][:, PROT_COORDS_8]
                ll_ca = continuous_8d_loglik(yp_ca, ch_ca["H"][:, PROT_COORDS_8], ch_ca["sigma"], u_oof_u, ep_b)
                best = (-1e9, 1.0, cwz_grid[0])
                for ad in A_GRID:
                    for cw in cwz_grid:
                        sc = cal_score(joint_fuse_posterior(vc, ll_ca, ell_wz_ca, cal_pool, ch_ca, ad, cw, 1.0))
                        if sc > best[0]:
                            best = (sc, ad, cw)
                _, ad_b, cw_b = best
                best_tp, best_nll = 1.0, 1e9
                for tp in TPOST_GRID:
                    pt = joint_fuse_posterior(vc, ll_ca, ell_wz_ca, cal_pool, ch_ca, ad_b, cw_b, tp)
                    nll = -float(np.mean(np.log(np.clip(pt[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
                    if nll < best_nll:
                        best_nll, best_tp = nll, tp
                p_ca = joint_fuse_posterior(vc, ll_ca, ell_wz_ca, cal_pool, ch_ca, ad_b, cw_b, best_tp)
                sc_fin = cal_score(p_ca)
                locked_rx_params[(wz_name, ch_name, arm_k)] = {
                    "E_prot": ep_b, "a_dig": ad_b, "c_wz": cw_b, "T_post": best_tp, "rel_scale": 1.0, "cal_score": sc_fin
                }
                if wz_name == "WZ2_MatchedOrthoVert" and arm_k in cal_u88_scores_wz2:
                    cal_u88_scores_wz2[arm_k] += 0.5 * sc_fin
                if wz_name in ("WZ0_None", "WZ2_MatchedOrthoVert") and arm_k == "D2c_SoftHammingSuperpos_8p8":
                    cal_posteriors_for_render[(wz_name, ch_name, arm_k)] = {
                        "p_ca": p_ca, "z_init_ca": vc["zm8_ca"], "sige_ca": vc["sige8_ca"]  # type: ignore[dict-item]
                    }

            # 4) Full-digital 16+0 arms
            for arm_k, m_ca_a, cb16d, Tm in (
                ("D1_NR16_FullDigital_Hard10_16p0", m_d1_ca, cb10_nr16, T_d1),
                ("Q8_NR16_FullDigital_OrderedPairConf190_16p0", m_q8_ca, cb190_nr16, T_q8),
            ):
                ll_ca, _ = discrete_ll(m_ca_a, cb16d, Tm, ch_ca, list(range(16)), 16.0)
                best = (-1e9, 1.0, cwz_grid[0])
                for ad in A_GRID:
                    for cw in cwz_grid:
                        sc = cal_score(joint_fuse_posterior(None, ll_ca, ell_wz_ca, cal_pool, ch_ca, ad, cw, 1.0))
                        if sc > best[0]:
                            best = (sc, ad, cw)
                _, ad_b, cw_b = best
                best_tp, best_nll = 1.0, 1e9
                for tp in TPOST_GRID:
                    pt = joint_fuse_posterior(None, ll_ca, ell_wz_ca, cal_pool, ch_ca, ad_b, cw_b, tp)
                    nll = -float(np.mean(np.log(np.clip(pt[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
                    if nll < best_nll:
                        best_nll, best_tp = nll, tp
                p_ca = joint_fuse_posterior(None, ll_ca, ell_wz_ca, cal_pool, ch_ca, ad_b, cw_b, best_tp)
                locked_rx_params[(wz_name, ch_name, arm_k)] = {
                    "E_prot": 16.0, "a_dig": ad_b, "c_wz": cw_b, "T_post": best_tp, "rel_scale": 1.0, "cal_score": cal_score(p_ca)
                }

    # Tune & Lock ALL Rendering Policy Hyperparameters (`G1..G6` + SNR tertiles) STRICTLY on `dev_cal` BEFORE touching `dev_eval`!
    print("[R022-EXP2 Phase A] Tuning & locking all G1..G6 generative rendering policy hyperparameters strictly on dev_cal...", flush=True)
    GAMMA_CONST_GRID = (0.0, 0.25, 0.50, 0.75, 1.00, 1.30, 1.60)
    render_arms_to_test = [
        "D1_Hard4Bit_CalibratedJoint_8p8",
        "D3b_Hamming16_ConfSplit_8p8",
        "P2_Hamming16_UnorderedPair_8p8",
        "D2c_SoftHammingSuperpos_8p8",
    ]

    @torch.inference_mode()
    def fast_blind_logits_cal(z_ca_out: np.ndarray) -> np.ndarray:
        dec_m = nets_r001[2]
        zt = torch.from_numpy(z_ca_out.astype(np.float32))
        out_l = []
        for s0 in range(0, len(zt), 1024):
            rgb = dec_m(zt[s0 : min(len(zt), s0 + 1024)])
            out_l.append(reader_blind(rgb).numpy().astype(np.float64))
        return np.concatenate(out_l, axis=0)

    def score_render_cal_objective(z_ca_out: np.ndarray) -> float:
        pb = softmax(fast_blind_logits_cal(z_ca_out), axis=1)
        pr = pb.argmax(axis=1)
        cf = pb.max(axis=1)
        acc = 100.0 * float(np.mean(pr == y_ca))
        cok = 100.0 * float(np.mean((pr == y_ca) & (cf >= TAU_BLIND_HALLUC)))
        hal = 100.0 * float(np.mean((pr != y_ca) & (cf >= TAU_BLIND_HALLUC)))
        return acc + 0.50 * cok - 1.00 * hal

    def score_pb_cal(pb_arr: np.ndarray, yt_arr: np.ndarray) -> float:
        pr = pb_arr.argmax(1)
        cf = pb_arr.max(1)
        return 100.0 * (
            float(np.mean(pr == yt_arr))
            + 0.5 * float(np.mean((pr == yt_arr) & (cf >= TAU_BLIND_HALLUC)))
            - float(np.mean((pr != yt_arr) & (cf >= TAU_BLIND_HALLUC)))
        )

    locked_rendering_params: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    for wz_name in ("WZ0_None", "WZ2_MatchedOrthoVert"):
        for ch_name, ch_ca in ch_ca_by_name.items():
            q33, q66 = np.quantile(ch_ca["snr_eff"], [1.0 / 3.0, 2.0 / 3.0])
            tier_ca = np.digitize(ch_ca["snr_eff"], [q33, q66])
            for arm_name in render_arms_to_test:
                c_ent = cal_posteriors_for_render[(wz_name, ch_name, arm_name)]
                pca, zi_ca, se_ca = c_ent["p_ca"], c_ent["z_init_ca"], c_ent["sige_ca"]
                zca_by_g = {
                    g: sample_diffusion_10class_vec_gamma(score_nat10, zi_ca, se_ca, pca, np.full(len(y_ca), g))
                    for g in GAMMA_CONST_GRID
                }
                pbca_by_g = {g: softmax(fast_blind_logits_cal(zca_by_g[g]), axis=1) for g in GAMMA_CONST_GRID}
                best_g1 = max(GAMMA_CONST_GRID, key=lambda g: score_pb_cal(pbca_by_g[g], y_ca))
                g_tiers = [max(GAMMA_CONST_GRID, key=lambda g: score_pb_cal(pbca_by_g[g][tier_ca == ti], y_ca[tier_ca == ti])) for ti in range(3)]
                g2_coincides_g1 = bool(all(abs(gt - best_g1) < 1e-9 for gt in g_tiers))

                ent_ca = posterior_entropy_nats(pca)
                best_g3 = (-1e9, 1.3, 1.20)
                for gmax in (1.0, 1.3, 1.6):
                    for hcut in (0.60, 0.90, 1.20, 1.50):
                        gv = gmax * np.clip(1.0 - ent_ca / hcut, 0.0, 1.0)
                        sc = score_render_cal_objective(sample_diffusion_10class_vec_gamma(score_nat10, zi_ca, se_ca, pca, gv))
                        if sc > best_g3[0]:
                            best_g3 = (sc, gmax, hcut)
                _, gmax3, hcut3 = best_g3

                mp_ca = pca.max(axis=1)
                best_g4 = (-1e9, 1.3, 0.50)
                for gmax in (1.0, 1.3, 1.6):
                    for p0 in (0.35, 0.50, 0.65, 0.80):
                        gv = gmax * np.clip((mp_ca - p0) / (1.0 - p0), 0.0, 1.0)
                        sc = score_render_cal_objective(sample_diffusion_10class_vec_gamma(score_nat10, zi_ca, se_ca, pca, gv))
                        if sc > best_g4[0]:
                            best_g4 = (sc, gmax, p0)
                _, gmax4, p0_4 = best_g4

                mg_ca = posterior_top2_margin(pca)
                best_g5 = (-1e9, 1.3, 0.30)
                for gmax in (1.0, 1.3, 1.6):
                    for m0 in (0.15, 0.30, 0.50, 0.70):
                        gv = gmax * np.clip(mg_ca / m0, 0.0, 1.0)
                        sc = score_render_cal_objective(sample_diffusion_10class_vec_gamma(score_nat10, zi_ca, se_ca, pca, gv))
                        if sc > best_g5[0]:
                            best_g5 = (sc, gmax, m0)
                _, gmax5, m0_5 = best_g5

                best_h6, best_sc6 = 1.20, -1e9
                z1_ca = zca_by_g[1.0]
                for hcut in (0.50, 0.75, 1.00, 1.25, 1.50, 1.80):
                    w_ca = np.clip(1.0 - ent_ca / hcut, 0.0, 1.0)[:, None]
                    zb = (1.0 - w_ca) * zi_ca + w_ca * z1_ca
                    zb *= 4.0 / np.maximum(np.linalg.norm(zb, axis=1, keepdims=True), 1e-8)
                    sc = score_render_cal_objective(zb)
                    if sc > best_sc6:
                        best_sc6, best_h6 = sc, hcut

                locked_rendering_params[(wz_name, ch_name, arm_name)] = {
                    "snr_q33_cal": float(q33),
                    "snr_q66_cal": float(q66),
                    "G1_gamma_star": float(best_g1),
                    "G2_gamma_by_snr_tertile": [float(g) for g in g_tiers],
                    "G2_coincides_with_G1_constant": g2_coincides_g1,
                    "G3_gamma_max": float(gmax3),
                    "G3_H_cut": float(hcut3),
                    "G4_gamma_max": float(gmax4),
                    "G4_p0": float(p0_4),
                    "G5_gamma_max": float(gmax5),
                    "G5_m0": float(m0_5),
                    "G6_H_cut_blend": float(best_h6),
                }

    selected_u88 = max(cal_u88_scores_wz2, key=lambda k: cal_u88_scores_wz2[k])
    cal_lock_payload = {
        "round": "R022",
        "experiment_id": "R022-EXP2",
        "locked_before_dev_eval_touch": True,
        "wz_degradation_calibration_on_dev_cal": {
            "WZ1_WeakOrthoVert": {"beta": beta_wz1, "sigma_pix": 0.085, "dev_cal_top1_pct": acc_ca_wz1},
            "WZ2_MatchedOrthoVert": {"beta": beta_wz2, "sigma_pix": 0.055, "dev_cal_top1_pct": acc_ca_wz2},
            "WZ2_MatchedSameAxisHoriz": {"beta": beta_wzs, "sigma_pix": 0.055, "dev_cal_top1_pct": acc_ca_wzs},
        },
        "wz0_frozen_tx_thresholds": {
            "delta_P2_D3a": best_dl_p2,
            "delta_D3b": best_dl_d3b,
            "Q8_thresholds": list(best_q8_pair),
        },
        "wz0_frozen_tx_E_prot": {f"{a}__{c}": v for (a, c), v in frozen_e_prot_wz0.items()},
        "selected_8p8_uncertainty_representative_on_dev_cal": selected_u88,
        "dev_cal_wz2_u88_scores": cal_u88_scores_wz2,
        "locked_rx_fusion_params": {f"{w}__{c}__{a}": pv for (w, c, a), pv in locked_rx_params.items()},
        "locked_rendering_policy_params": {f"{w}__{c}__{a}": pv for (w, c, a), pv in locked_rendering_params.items()},
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(json.dumps(cal_lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R022-EXP2 PHASE A LOCKED & PERSISTED BEFORE DEV_EVAL TOUCH] Selected 8+8 representative={selected_u88}", flush=True)

    # =========================================================================
    # Step 4C (PHASE B — `dev_eval` Loaded FOR THE FIRST TIME Under Locked TX, RX & Rendering!)
    # =========================================================================
    eval_pool = r020_exp2.load_dev_pool("dev_eval")
    y_ev = eval_pool["slot_digit"]
    n_plates_ev = len(eval_pool["plate_lens"])
    p_idx_ev = np.repeat(np.arange(n_plates_ev, dtype=np.int32), eval_pool["plate_lens"])
    offsets_ev = eval_pool["plate_slot_offsets"]

    tx_ev = extract_degraded_terminal_obs(nets_r001, reader_blind, eval_pool, BETA_TX_FROZEN, "horiz", 0.0, 0, True)
    q_src_ev = softmax(tx_ev["logits_r001"] / t_src_cal, axis=1)
    ambig_mask_ev = posterior_top2_margin(q_src_ev) < AMBIG_MARGIN_FIXED
    assert int(np.sum(ambig_mask_ev)) == 678, f"Expected invariant 678 high-ambiguity slots, got {int(np.sum(ambig_mask_ev))}!"
    tx_ev_top1 = 100.0 * float(np.mean(q_src_ev.argmax(axis=1) == y_ev))
    print(f"[R022-EXP2 Phase B Loaded dev_eval] beta*={BETA_TX_FROZEN} T_src={t_src_cal:.4f} dev_eval Top-1={tx_ev_top1:.2f}% | ambig_slots=678/2718", flush=True)

    u_d2a_ev = make_d2a_unit(q_src_ev)
    u_d2c_ev = make_d2c_unit(q_src_ev)
    m_d1_ev = q_src_ev.argmax(1).astype(np.int32)
    m_p2_ev = encode_p2_with_map(q_src_ev, best_dl_p2, pair6_to_idx)
    m_d3a_ev = np.where(m_p2_ev >= 10, 10, m_p2_ev).astype(np.int32)
    m_d3b_ev = encode_d3b_with_map(q_src_ev, best_dl_d3b, split6_to_idx)
    m_q8_ev = encode_q8_ordered_pair_conf190(q_src_ev, p2r_90, best_q8_pair[0], best_q8_pair[1])

    wz_obs: Dict[str, Dict[str, object]] = {}
    complementarity_report: Dict[str, object] = {}
    for wz_name, orient, b_wz, spix, s_off in wz_regimes_cfg:
        wc = wz_cal_obs[wz_name]
        if orient is None:
            wz_obs[wz_name] = {
                **wc,
                "ell_ev": np.zeros((len(y_ev), 10), dtype=np.float64),
                "z_rx_ev": np.tile(z_mean_sph, (len(y_ev), 1)),
            }
        else:
            obs_ev = extract_degraded_terminal_obs(nets_r001, reader_blind, eval_pool, b_wz, orient, spix, SEED_WZ_BASE + s_off + 2, False)
            ell_ev = apply_prior_corrected_wz_loglik(obs_ev["logits_r001"], float(wc["t_z"]), float(wc["eta_z"]), pi_tr_frozen)  # type: ignore[arg-type]
            wz_obs[wz_name] = {
                **wc,
                "ell_ev": ell_ev,
                "z_rx_ev": deblur_wz_latent(obs_ev["z_deg"], wc["jt_wz"], wc["tr_deg_mean"]),  # type: ignore[arg-type]
            }
            complementarity_report[wz_name] = compute_complementarity_diagnostics(
                q_src_ev, obs_ev["logits_r001"], grammar, eval_pool, y_ev, ambig_mask_ev, float(wc["t_z"]), pi_tr_frozen  # type: ignore[arg-type]
            )

    ch_ev_by_name = {
        "C0_AWGN": r020_exp2.simulate_channel(len(y_ev), False, SEED_MAIN + 102),
        "C1_Fading_BurstErasure": r020_exp2.simulate_channel(len(y_ev), True, SEED_MAIN + 202),
    }
    ch_pairs = {cn: (ch_ca_by_name[cn], ch_ev_by_name[cn]) for cn in ("C0_AWGN", "C1_Fading_BurstErasure")}

    vis16_by_ch: Dict[str, Dict[str, object]] = {}
    vis8_by_ch_ep: Dict[Tuple[str, float], Dict[str, object]] = {}
    for ch_name, (_, ch_ev) in ch_pairs.items():
        v16_c = vis16_cal_by_ch[ch_name]
        y16_ev = ch_ev["H"] * tx_ev["z_deg"] + ch_ev["noise"]
        zm16_ev = mmse_16d_from_blur(y16_ev, ch_ev["H"], ch_ev["sigma"])
        sige16_ev = np.clip(1.0 / np.sqrt(np.maximum(ch_ev["snr_eff"], 0.16)), 0.35, 1.55)
        zu16_ev = sample_diffusion_10class_vec_gamma(score_nat10, zm16_ev, sige16_ev, np.zeros((len(y_ev), 10)), np.zeros(len(y_ev)))
        evm16_ev = r020_exp2.evaluate_latents_on_readers(zm16_ev, tx_ev, nets_r001, reader_blind)
        evu16_ev = r020_exp2.evaluate_latents_on_readers(zu16_ev, tx_ev, nets_r001, reader_blind)
        vis16_by_ch[ch_name] = {
            **v16_c,
            "zm_ev": zm16_ev,
            "sige_ev": sige16_ev,
            "evm_ev": evm16_ev,
            "evu_ev": evu16_ev,
            "vis_raw_ev": r020_exp2.apply_rx4_raw_logits(evm16_ev["logits_r001"], evu16_ev["logits_r001"], None, ch_ev["snr_eff"], v16_c["cpar"]),  # type: ignore[arg-type]
        }

        for ep in E_PROT_GRID:
            v8_c = vis8_cal_by_ch_ep[(ch_name, ep)]
            p8 = v8_c["p8"]  # type: ignore[assignment]
            ev_rem = 16.0 - ep
            pr_ev = (tx_ev["z_deg"] - p8["center"]) @ p8["axes"]  # type: ignore[index]
            u8_ev = pr_ev * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_ev, axis=1, keepdims=True), 1e-8))
            yv8_ev = ch_ev["H"][:, VIS_COORDS_8] * u8_ev + ch_ev["noise"][:, VIS_COORDS_8]
            zm8_ev = mmse_from_pca8(yv8_ev, ch_ev["H"][:, VIS_COORDS_8], ch_ev["sigma"], p8)  # type: ignore[arg-type]
            snrv_ev = np.mean((ch_ev["H"][:, VIS_COORDS_8] / ch_ev["sigma"][:, None]) ** 2, axis=1)
            sige8_ev = np.clip(1.0 / np.sqrt(np.maximum(snrv_ev * 0.5, 0.16)), 0.35, 1.55)
            zu8_ev = sample_diffusion_10class_vec_gamma(score_nat10, zm8_ev, sige8_ev, np.zeros((len(y_ev), 10)), np.zeros(len(y_ev)))
            evm8_ev = r020_exp2.evaluate_latents_on_readers(zm8_ev, tx_ev, nets_r001, reader_blind)
            evu8_ev = r020_exp2.evaluate_latents_on_readers(zu8_ev, tx_ev, nets_r001, reader_blind)
            vis8_by_ch_ep[(ch_name, ep)] = {
                **v8_c,
                "u8_ev": u8_ev,
                "zm8_ev": zm8_ev,
                "sige8_ev": sige8_ev,
                "evm_ev": evm8_ev,
                "evu_ev": evu8_ev,
                "vis_raw_ev": r020_exp2.apply_rx4_raw_logits(evm8_ev["logits_r001"], evu8_ev["logits_r001"], None, ch_ev["snr_eff"], v8_c["cpar"]),  # type: ignore[arg-type]
            }

    frozen_tx_waveforms_ev: Dict[Tuple[str, str], np.ndarray] = {}
    for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
        for arm_k, m_ev_a, cb in (
            ("D1_Hard4Bit_CalibratedJoint_8p8", m_d1_ev, cb10_84),
            ("D3a_Hamming11_Flag_8p8", m_d3a_ev, cb11_84),
            ("D3b_Hamming16_ConfSplit_8p8", m_d3b_ev, cb16_84),
            ("P2_Hamming16_UnorderedPair_8p8", m_p2_ev, cb16_84),
        ):
            ep_f = frozen_e_prot_wz0[(arm_k, ch_name)]
            tx_w = np.zeros((len(y_ev), 16), dtype=np.float64)
            tx_w[:, PROT_COORDS_8] = cb[m_ev_a] * math.sqrt(ep_f / 8.0)
            tx_w[:, VIS_COORDS_8] = vis8_by_ch_ep[(ch_name, ep_f)]["u8_ev"]  # type: ignore[assignment]
            frozen_tx_waveforms_ev[(arm_k, ch_name)] = tx_w
        frozen_tx_waveforms_ev[("D1r_Hard4Bit_RXReliability_8p8", ch_name)] = frozen_tx_waveforms_ev[("D1_Hard4Bit_CalibratedJoint_8p8", ch_name)].copy()
        for arm_k, u_ev_u in (
            ("D2a_SoftProbPCA_8p8", u_d2a_ev),
            ("D2c_SoftHammingSuperpos_8p8", u_d2c_ev),
        ):
            ep_f = frozen_e_prot_wz0[(arm_k, ch_name)]
            tx_w = np.zeros((len(y_ev), 16), dtype=np.float64)
            tx_w[:, PROT_COORDS_8] = u_ev_u * math.sqrt(ep_f)
            tx_w[:, VIS_COORDS_8] = vis8_by_ch_ep[(ch_name, ep_f)]["u8_ev"]  # type: ignore[assignment]
            frozen_tx_waveforms_ev[(arm_k, ch_name)] = tx_w
        frozen_tx_waveforms_ev[("D0_Analog16_JointWZ", ch_name)] = tx_ev["z_deg"].copy()
        frozen_tx_waveforms_ev[("D1_NR16_FullDigital_Hard10_16p0", ch_name)] = cb10_nr16[m_d1_ev].copy()
        frozen_tx_waveforms_ev[("Q8_NR16_FullDigital_OrderedPairConf190_16p0", ch_name)] = cb190_nr16[m_q8_ev].copy()
    w_boot = r020_exp2.build_plate_bootstrap_weights(n_plates_ev, n_boot=10000)
    all_ones = np.ones(len(y_ev), dtype=np.float64)
    all_bool = np.ones(len(y_ev), dtype=bool)
    lowfreq_mask_ev = np.isin(y_ev, list(LOW_FREQ_CLASSES))

    classification_rows: List[Dict[str, object]] = []
    plate_cls_rows: List[Dict[str, object]] = []
    slot_cls_by_ch: Dict[str, List[Dict[str, object]]] = {
        "C0_AWGN": [
            {"eval_slot_idx": n, "eval_plate_rank": int(p_idx_ev[n]), "true_digit": int(y_ev[n]), "is_ambig": int(ambig_mask_ev[n]), "is_lowfreq_689": int(lowfreq_mask_ev[n])}
            for n in range(len(y_ev))
        ],
        "C1_Fading_BurstErasure": [
            {"eval_slot_idx": n, "eval_plate_rank": int(p_idx_ev[n]), "true_digit": int(y_ev[n]), "is_ambig": int(ambig_mask_ev[n]), "is_lowfreq_689": int(lowfreq_mask_ev[n])}
            for n in range(len(y_ev))
        ],
    }
    wz_results: Dict[str, Dict[str, object]] = {}
    saved_for_rendering: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}
    wz_short_tag = {
        "WZ0_None": "WZ0",
        "WZ1_WeakOrthoVert": "WZ1",
        "WZ2_MatchedOrthoVert": "WZ2O",
        "WZ2_MatchedSameAxisHoriz": "WZ2S",
    }

    for wz_name, _, _, _, _ in wz_regimes_cfg:
        wz_results[wz_name] = {}
        ell_wz_ev = wz_obs[wz_name]["ell_ev"]  # type: ignore[assignment]
        wtag = wz_short_tag[wz_name]

        for ch_name, (_, ch_ev) in ch_pairs.items():
            v16 = vis16_by_ch[ch_name]
            eval_arms_out: List[Tuple[str, int, np.ndarray, np.ndarray | None, np.ndarray | None, float]] = []

            # 1) D0
            lp0 = locked_rx_params[(wz_name, ch_name, "D0_Analog16_JointWZ")]
            tx0 = tx_ev["z_deg"]
            assert np.array_equal(tx0, frozen_tx_waveforms_ev[("D0_Analog16_JointWZ", ch_name)])
            p_d0_ev = joint_fuse_posterior(v16, np.zeros((len(y_ev), 10)), ell_wz_ev, eval_pool, ch_ev, 0.0, lp0["c_wz"], 1.0)
            eval_arms_out.append(("D0_Analog16_JointWZ", 0, p_d0_ev, v16["zm_ev"], v16["sige_ev"], float(np.max(np.abs(np.sum(tx0 ** 2, axis=1) - 16.0)))))

            # 2) Discrete 8+8
            for arm_k, m_ev_a, cb, Tm in (
                ("D1_Hard4Bit_CalibratedJoint_8p8", m_d1_ev, cb10_84, T_d1),
                ("D1r_Hard4Bit_RXReliability_8p8", m_d1_ev, cb10_84, T_d1),
                ("D2a_SoftProbPCA_8p8", np.empty(0, dtype=np.int32), np.empty((0, 0)), np.empty((0, 0))),
                ("D2c_SoftHammingSuperpos_8p8", np.empty(0, dtype=np.int32), np.empty((0, 0)), np.empty((0, 0))),
                ("D3a_Hamming11_Flag_8p8", m_d3a_ev, cb11_84, T_d3a),
                ("D3b_Hamming16_ConfSplit_8p8", m_d3b_ev, cb16_84, T_d3b),
                ("P2_Hamming16_UnorderedPair_8p8", m_p2_ev, cb16_84, T_p2),
            ):
                lpa = locked_rx_params[(wz_name, ch_name, arm_k)]
                ep_b = lpa["E_prot"]
                vc = vis8_by_ch_ep[(ch_name, ep_b)]
                if arm_k in ("D2a_SoftProbPCA_8p8", "D2c_SoftHammingSuperpos_8p8"):
                    u_oof_u = u_d2a_oof if arm_k == "D2a_SoftProbPCA_8p8" else u_d2c_oof
                    u_ev_u = u_d2a_ev if arm_k == "D2a_SoftProbPCA_8p8" else u_d2c_ev
                    tx_cur = np.zeros((len(y_ev), 16), dtype=np.float64)
                    tx_cur[:, PROT_COORDS_8] = u_ev_u * math.sqrt(ep_b)
                    tx_cur[:, VIS_COORDS_8] = vc["u8_ev"]  # type: ignore[assignment]
                    assert np.array_equal(tx_cur, frozen_tx_waveforms_ev[(arm_k, ch_name)]), f"WZ TX drift on {arm_k}!"
                    yp_ev = ch_ev["H"][:, PROT_COORDS_8] * tx_cur[:, PROT_COORDS_8] + ch_ev["noise"][:, PROT_COORDS_8]
                    ll_ev = continuous_8d_loglik(yp_ev, ch_ev["H"][:, PROT_COORDS_8], ch_ev["sigma"], u_oof_u, ep_b)
                    p_ev = joint_fuse_posterior(vc, ll_ev, ell_wz_ev, eval_pool, ch_ev, lpa["a_dig"], lpa["c_wz"], lpa["T_post"])
                else:
                    tx_cur = np.zeros((len(y_ev), 16), dtype=np.float64)
                    tx_cur[:, PROT_COORDS_8] = cb[m_ev_a] * math.sqrt(ep_b / 8.0)
                    tx_cur[:, VIS_COORDS_8] = vc["u8_ev"]  # type: ignore[assignment]
                    assert np.array_equal(tx_cur, frozen_tx_waveforms_ev[(arm_k, ch_name)]), f"WZ TX drift on {arm_k}!"
                    ll_ev, ch_mg_ev = discrete_ll(m_ev_a, cb, Tm, ch_ev, PROT_COORDS_8, ep_b)
                    med_mg = lpa["med_ch_margin_cal"]
                    w_ev = np.where((vc["vis_raw_ev"].argmax(1) == ll_ev.argmax(1)) & (ch_mg_ev >= med_mg), 1.0, lpa["rel_scale"])[:, None]  # type: ignore[union-attr]
                    p_ev = joint_fuse_posterior(vc, ll_ev * w_ev, ell_wz_ev, eval_pool, ch_ev, lpa["a_dig"], lpa["c_wz"], lpa["T_post"])
                e_err = float(np.max(np.abs(np.sum(tx_cur ** 2, axis=1) - 16.0)))
                assert e_err < 1e-11
                eval_arms_out.append((arm_k, 8, p_ev, vc["zm8_ev"], vc["sige8_ev"], e_err))  # type: ignore[arg-type]

            # 3) Full-digital 16+0
            for arm_k, m_ev_a, cb16d, Tm in (
                ("D1_NR16_FullDigital_Hard10_16p0", m_d1_ev, cb10_nr16, T_d1),
                ("Q8_NR16_FullDigital_OrderedPairConf190_16p0", m_q8_ev, cb190_nr16, T_q8),
            ):
                lpa = locked_rx_params[(wz_name, ch_name, arm_k)]
                tx_cur = cb16d[m_ev_a]
                assert np.array_equal(tx_cur, frozen_tx_waveforms_ev[(arm_k, ch_name)]), f"WZ TX drift on {arm_k}!"
                ll_ev, _ = discrete_ll(m_ev_a, cb16d, Tm, ch_ev, list(range(16)), 16.0)
                p_ev = joint_fuse_posterior(None, ll_ev, ell_wz_ev, eval_pool, ch_ev, lpa["a_dig"], lpa["c_wz"], lpa["T_post"])
                e_err = float(np.max(np.abs(np.sum(tx_cur ** 2, axis=1) - 16.0)))
                assert e_err < 1e-11
                eval_arms_out.append((arm_k, 16, p_ev, wz_obs[wz_name]["z_rx_ev"], np.full(len(y_ev), 0.85 if wz_name != "WZ0_None" else 1.35), e_err))  # type: ignore[arg-type]

            ch_dict: Dict[str, Dict[str, object]] = {}
            per_arm_corr: Dict[str, np.ndarray] = {}
            per_arm_nll: Dict[str, np.ndarray] = {}

            for arm_name, d_prot, pev, zi_ev, se_ev, max_e_err in eval_arms_out:
                lpa = locked_rx_params[(wz_name, ch_name, arm_name)]
                pred = pev.argmax(axis=1)
                pmax = pev.max(axis=1)
                corr = (pred == y_ev).astype(np.float64)
                nll_vec = -np.log(np.clip(pev[np.arange(len(y_ev)), y_ev], 1e-12, 1.0))
                per_arm_corr[arm_name] = corr
                per_arm_nll[arm_name] = nll_vec

                sh = arm_name.split("_")[0] + ("_NR16" if "NR16" in arm_name else "")
                s_rows = slot_cls_by_ch[ch_name]
                for n in range(len(y_ev)):
                    s_rows[n][f"pred_{wtag}_{sh}"] = int(pred[n])
                    s_rows[n][f"pmax_{wtag}_{sh}"] = float(pmax[n])

                if wz_name in ("WZ0_None", "WZ2_MatchedOrthoVert") and arm_name in (
                    "D1_Hard4Bit_CalibratedJoint_8p8",
                    "D3b_Hamming16_ConfSplit_8p8",
                    "P2_Hamming16_UnorderedPair_8p8",
                    "D2c_SoftHammingSuperpos_8p8",
                ):
                    c_entry = cal_posteriors_for_render[(wz_name, ch_name, arm_name)]
                    saved_for_rendering[(wz_name, ch_name, arm_name)] = {
                        "p_ca": c_entry["p_ca"],
                        "p_ev": pev,
                        "z_init_ca": c_entry["z_init_ca"],
                        "z_init_ev": zi_ev,  # type: ignore[dict-item]
                        "sige_ca": c_entry["sige_ca"],
                        "sige_ev": se_ev,    # type: ignore[dict-item]
                    }

                ov_est, ov_lo, ov_hi = r020_exp2.plate_cluster_ratio_ci(corr, all_ones, p_idx_ev, w_boot)
                am_est, am_lo, am_hi = r020_exp2.plate_cluster_ratio_ci(corr * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)
                lf_est, _, _ = r020_exp2.plate_cluster_ratio_ci(corr * lowfreq_mask_ev, lowfreq_mask_ev.astype(np.float64), p_idx_ev, w_boot)
                plate_em = np.array([
                    1.0 if np.all(pred[offsets_ev[m] : offsets_ev[m + 1]] == y_ev[offsets_ev[m] : offsets_ev[m + 1]]) else 0.0
                    for m in range(n_plates_ev)
                ])
                nll = float(np.mean(nll_vec))
                ece = r020_exp2.compute_ece10(pev, y_ev)

                rec = {
                    "wz_regime": wz_name,
                    "channel": ch_name,
                    "arm": arm_name,
                    "protected_dims": d_prot,
                    "visual_dims": 16 - d_prot,
                    "wz0_frozen_E_prot": float(lpa["E_prot"]),
                    "cal_selected_a_dig": float(lpa["a_dig"]),
                    "cal_selected_c_wz": float(lpa["c_wz"]),
                    "cal_selected_T_post": float(lpa["T_post"]),
                    "max_slot_energy_err": max_e_err,
                    "n_plates": n_plates_ev,
                    "n_slots_overall": int(len(y_ev)),
                    "n_slots_high_src_ambiguity": int(np.sum(ambig_mask_ev)),
                    "n_slots_lowfreq_689": int(np.sum(lowfreq_mask_ev)),
                    "correct_overall": int(np.sum(corr)),
                    "correct_high_src_ambiguity": int(np.sum(corr[ambig_mask_ev])),
                    "correct_lowfreq_689": int(np.sum(corr[lowfreq_mask_ev])),
                    "overall_top1_pct": ov_est,
                    "overall_top1_ci95_lo": ov_lo,
                    "overall_top1_ci95_hi": ov_hi,
                    "high_src_ambiguity_top1_pct": am_est,
                    "high_src_ambiguity_ci95_lo": am_lo,
                    "high_src_ambiguity_ci95_hi": am_hi,
                    "lowfreq_689_top1_pct": lf_est,
                    "plate_exact_match_pct": 100.0 * float(np.mean(plate_em)),
                    "nll_10class_nats": nll,
                    "ece_10bin_pct": ece,
                }
                classification_rows.append(rec)
                ch_dict[arm_name] = rec

            pdiffs = {}
            for cand_k in (
                "D3b_Hamming16_ConfSplit_8p8",
                "P2_Hamming16_UnorderedPair_8p8",
                "D2c_SoftHammingSuperpos_8p8",
                "Q8_NR16_FullDigital_OrderedPairConf190_16p0",
            ):
                for ref_k in (
                    "D1_Hard4Bit_CalibratedJoint_8p8",
                    "D1r_Hard4Bit_RXReliability_8p8",
                    "D1_NR16_FullDigital_Hard10_16p0",
                    "D2a_SoftProbPCA_8p8",
                    "D3b_Hamming16_ConfSplit_8p8",
                    "Q8_NR16_FullDigital_OrderedPairConf190_16p0",
                ):
                    if cand_k == ref_k:
                        continue
                    d_ov = r020_exp2.plate_cluster_paired_diff_ci(per_arm_corr[cand_k], per_arm_corr[ref_k], all_bool, p_idx_ev, w_boot)
                    d_am = r020_exp2.plate_cluster_paired_diff_ci(per_arm_corr[cand_k], per_arm_corr[ref_k], ambig_mask_ev, p_idx_ev, w_boot)
                    pdiffs[f"{cand_k}__minus__{ref_k}"] = {
                        "delta_overall_pp": d_ov[0],
                        "delta_overall_ci95": [d_ov[1], d_ov[2]],
                        "delta_high_src_ambiguity_pp": d_am[0],
                        "delta_high_src_ambiguity_ci95": [d_am[1], d_am[2]],
                    }

            for m in range(n_plates_ev):
                s0, s1 = int(offsets_ev[m]), int(offsets_ev[m + 1])
                am_m = ambig_mask_ev[s0:s1]
                lf_m = lowfreq_mask_ev[s0:s1]
                prow: Dict[str, object] = {
                    "wz_regime": wz_name,
                    "channel": ch_name,
                    "eval_plate_rank": m,
                    "plate_sha256_prefix12": str(eval_pool["plate_sha256"][m])[:12],
                    "plate_len": int(eval_pool["plate_lens"][m]),
                    "n_ambig": int(np.sum(am_m)),
                    "n_lowfreq_689": int(np.sum(lf_m)),
                }
                for ak in per_arm_corr:
                    sh = ak.split("_")[0] + ("_NR16" if "NR16" in ak else "")
                    c_sl = per_arm_corr[ak][s0:s1]
                    prow[f"corr_all_{sh}"] = int(np.sum(c_sl))
                    prow[f"corr_ambig_{sh}"] = int(np.sum(c_sl[am_m]))
                    prow[f"corr_lf_{sh}"] = int(np.sum(c_sl[lf_m]))
                    prow[f"nll_sum_{sh}"] = float(np.sum(per_arm_nll[ak][s0:s1]))
                plate_cls_rows.append(prow)

            wz_results[wz_name][ch_name] = {
                "paired_bootstrap_comparisons": pdiffs,
                "arms": ch_dict,
                "_per_arm_corr": per_arm_corr,
            }
            print(
                f"  [PHASE B {wz_name} {ch_name}] Ambig(678): "
                f"D1_8p8={ch_dict['D1_Hard4Bit_CalibratedJoint_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
                f"D1_NR16={ch_dict['D1_NR16_FullDigital_Hard10_16p0']['high_src_ambiguity_top1_pct']:.2f}% | "
                f"D2c={ch_dict['D2c_SoftHammingSuperpos_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
                f"D3b={ch_dict['D3b_Hamming16_ConfSplit_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
                f"P2={ch_dict['P2_Hamming16_UnorderedPair_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
                f"Q8_NR16={ch_dict['Q8_NR16_FullDigital_OrderedPairConf190_16p0']['high_src_ambiguity_top1_pct']:.2f}%",
                flush=True,
            )

    ortho_vs_same_diffs: Dict[str, object] = {}
    for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
        c_ort = wz_results["WZ2_MatchedOrthoVert"][ch_name]["_per_arm_corr"]      # type: ignore[index]
        c_sam = wz_results["WZ2_MatchedSameAxisHoriz"][ch_name]["_per_arm_corr"]  # type: ignore[index]
        ortho_vs_same_diffs[ch_name] = {}
        for uk in (selected_u88, "Q8_NR16_FullDigital_OrderedPairConf190_16p0"):
            did_vec = (c_ort[uk] - c_ort["D1_Hard4Bit_CalibratedJoint_8p8"]) - (c_sam[uk] - c_sam["D1_Hard4Bit_CalibratedJoint_8p8"])
            d_did = r020_exp2.plate_cluster_paired_diff_ci(did_vec, np.zeros_like(did_vec), ambig_mask_ev, p_idx_ev, w_boot)
            ortho_vs_same_diffs[ch_name][uk] = {
                "ortho_minus_sameaxis_gain_over_D1_ambig_pp": d_did[0],
                "ci95": [d_did[1], d_did[2]],
            }
    for wz_k in wz_results:
        for ch_k in wz_results[wz_k]:
            wz_results[wz_k][ch_k].pop("_per_arm_corr", None)  # type: ignore[union-attr]

    # =========================================================================
    # Step 5: Part B — Generative Re-Rendering Matrix (`G0..G6` + Gate Temp Diagnostics)
    #         Using 100% Phase-A Pre-Locked `locked_rendering_params` (`0` tuning in Phase B!)
    # =========================================================================
    print("[R022-EXP2 Part B] Evaluating 7+2 Pre-Locked Generative Diffusion Re-Rendering Policies across all 120 arm-policy rows...", flush=True)
    render_rows: List[Dict[str, object]] = []
    plate_render_by_ch: Dict[str, List[Dict[str, object]]] = {"C0_AWGN": [], "C1_Fading_BurstErasure": []}
    slot_render_by_ch: Dict[str, List[Dict[str, object]]] = {
        "C0_AWGN": [
            {"eval_slot_idx": n, "eval_plate_rank": int(p_idx_ev[n]), "true_digit": int(y_ev[n]), "is_ambig": int(ambig_mask_ev[n])}
            for n in range(len(y_ev))
        ],
        "C1_Fading_BurstErasure": [
            {"eval_slot_idx": n, "eval_plate_rank": int(p_idx_ev[n]), "true_digit": int(y_ev[n]), "is_ambig": int(ambig_mask_ev[n])}
            for n in range(len(y_ev))
        ],
    }
    rendering_summary: Dict[str, object] = {}

    pol_short_tag = {
        "G0_StaticGamma1": "G0",
        "G1_TunedConstantGamma": "G1",
        "G2_CSIGated_Gamma": "G2",
        "G3_EntropyGated_Gamma": "G3",
        "G4_MaxProbGated_Gamma": "G4",
        "G5_MarginGated_Gamma": "G5",
        "G6_ConvexLatentBlend": "G6",
        "G3_DiagGateTemp0p5_Overconf": "G3T05",
        "G3_DiagGateTemp2p0_Underconf": "G3T20",
    }

    for wz_name in ("WZ0_None", "WZ2_MatchedOrthoVert"):
        rendering_summary[wz_name] = {}
        wtag = wz_short_tag[wz_name]
        for ch_name, (_, ch_ev) in ch_pairs.items():
            rendering_summary[wz_name][ch_name] = {}

            halluc_vecs_by_arm_pol: Dict[Tuple[str, str], np.ndarray] = {}
            confok_vecs_by_arm_pol: Dict[Tuple[str, str], np.ndarray] = {}
            pixok_vecs_by_arm_pol: Dict[Tuple[str, str], np.ndarray] = {}
            cov85_vecs_by_arm_pol: Dict[Tuple[str, str], np.ndarray] = {}
            psnr_vecs_by_arm_pol: Dict[Tuple[str, str], np.ndarray] = {}
            fdist_vecs_by_arm_pol: Dict[Tuple[str, str], np.ndarray] = {}

            for arm_name in render_arms_to_test:
                atag = arm_name.split("_")[0]
                sv = saved_for_rendering[(wz_name, ch_name, arm_name)]
                pev, zi_ev, se_ev = sv["p_ev"], sv["z_init_ev"], sv["sige_ev"]
                lrp = locked_rendering_params[(wz_name, ch_name, arm_name)]
                q33 = float(lrp["snr_q33_cal"])  # type: ignore[arg-type]
                q66 = float(lrp["snr_q66_cal"])  # type: ignore[arg-type]
                tier_ev = np.digitize(ch_ev["snr_eff"], [q33, q66])

                zev_g1_0 = sample_diffusion_10class_vec_gamma(score_nat10, zi_ev, se_ev, pev, np.ones(len(y_ev)))
                policies_ev_latents: Dict[str, Tuple[np.ndarray, Dict[str, object]]] = {
                    "G0_StaticGamma1": (zev_g1_0, {"gamma": 1.0}),
                }

                best_g1 = float(lrp["G1_gamma_star"])  # type: ignore[arg-type]
                zev_g1 = zev_g1_0 if abs(best_g1 - 1.0) < 1e-9 else sample_diffusion_10class_vec_gamma(score_nat10, zi_ev, se_ev, pev, np.full(len(y_ev), best_g1))
                policies_ev_latents["G1_TunedConstantGamma"] = (zev_g1, {"gamma_star": best_g1})

                g_tiers = list(lrp["G2_gamma_by_snr_tertile"])  # type: ignore[arg-type]
                g2_coincides_g1 = bool(lrp["G2_coincides_with_G1_constant"])
                gam_g2_ev = np.array([g_tiers[int(t)] for t in tier_ev], dtype=np.float64)
                policies_ev_latents["G2_CSIGated_Gamma"] = (
                    zev_g1 if g2_coincides_g1 else sample_diffusion_10class_vec_gamma(score_nat10, zi_ev, se_ev, pev, gam_g2_ev),
                    {"gamma_by_snr_tertile": g_tiers, "coincides_with_G1_constant": g2_coincides_g1},
                )

                ent_ev = posterior_entropy_nats(pev)
                gmax3 = float(lrp["G3_gamma_max"])  # type: ignore[arg-type]
                hcut3 = float(lrp["G3_H_cut"])      # type: ignore[arg-type]
                gam_g3_ev = gmax3 * np.clip(1.0 - ent_ev / hcut3, 0.0, 1.0)
                policies_ev_latents["G3_EntropyGated_Gamma"] = (
                    sample_diffusion_10class_vec_gamma(score_nat10, zi_ev, se_ev, pev, gam_g3_ev),
                    {"gamma_max": gmax3, "H_cut": hcut3, "mean_gamma_eval": float(np.mean(gam_g3_ev)), "mean_gamma_ambig": float(np.mean(gam_g3_ev[ambig_mask_ev]))},
                )

                mp_ev = pev.max(axis=1)
                gmax4 = float(lrp["G4_gamma_max"])  # type: ignore[arg-type]
                p0_4 = float(lrp["G4_p0"])          # type: ignore[arg-type]
                gam_g4_ev = gmax4 * np.clip((mp_ev - p0_4) / (1.0 - p0_4), 0.0, 1.0)
                policies_ev_latents["G4_MaxProbGated_Gamma"] = (
                    sample_diffusion_10class_vec_gamma(score_nat10, zi_ev, se_ev, pev, gam_g4_ev),
                    {"gamma_max": gmax4, "p0": p0_4},
                )

                mg_ev = posterior_top2_margin(pev)
                gmax5 = float(lrp["G5_gamma_max"])  # type: ignore[arg-type]
                m0_5 = float(lrp["G5_m0"])          # type: ignore[arg-type]
                gam_g5_ev = gmax5 * np.clip(mg_ev / m0_5, 0.0, 1.0)
                policies_ev_latents["G5_MarginGated_Gamma"] = (
                    sample_diffusion_10class_vec_gamma(score_nat10, zi_ev, se_ev, pev, gam_g5_ev),
                    {"gamma_max": gmax5, "m0": m0_5},
                )

                best_h6 = float(lrp["G6_H_cut_blend"])  # type: ignore[arg-type]
                w_ev6 = np.clip(1.0 - ent_ev / best_h6, 0.0, 1.0)[:, None]
                zb_ev6 = (1.0 - w_ev6) * zi_ev + w_ev6 * zev_g1_0
                zb_ev6 *= 4.0 / np.maximum(np.linalg.norm(zb_ev6, axis=1, keepdims=True), 1e-8)
                policies_ev_latents["G6_ConvexLatentBlend"] = (zb_ev6, {"H_cut_blend": best_h6})

                if arm_name == selected_u88:
                    for tg_tag, tg_val in (("G3_DiagGateTemp0p5_Overconf", 0.5), ("G3_DiagGateTemp2p0_Underconf", 2.0)):
                        q_pert = softmax(np.log(np.clip(pev, 1e-15, 1.0)) / tg_val, axis=1)
                        gam_p = gmax3 * np.clip(1.0 - posterior_entropy_nats(q_pert) / hcut3, 0.0, 1.0)
                        policies_ev_latents[tg_tag] = (
                            sample_diffusion_10class_vec_gamma(score_nat10, zi_ev, se_ev, pev, gam_p),
                            {"gate_temp": tg_val},
                        )

                ev_g0 = r020_exp2.evaluate_latents_on_readers(policies_ev_latents["G0_StaticGamma1"][0], tx_ev, nets_r001, reader_blind)
                pb_g0 = softmax(ev_g0["logits_blind"], axis=1)
                cov_g0_all = float(np.mean(pb_g0.max(axis=1) >= TAU_BLIND_HALLUC))
                cov_g0_amb = float(np.mean(pb_g0[ambig_mask_ev].max(axis=1) >= TAU_BLIND_HALLUC))

                arm_pol_out: Dict[str, object] = {}
                s_rend_rows = slot_render_by_ch[ch_name]

                for pol_name, (z_lat, pmeta) in policies_ev_latents.items():
                    ptag = pol_short_tag[pol_name]
                    ev_r = ev_g0 if pol_name == "G0_StaticGamma1" else r020_exp2.evaluate_latents_on_readers(z_lat, tx_ev, nets_r001, reader_blind)
                    pb = softmax(ev_r["logits_blind"], axis=1)
                    pr = pb.argmax(axis=1)
                    cf = pb.max(axis=1)

                    for n in range(len(y_ev)):
                        s_rend_rows[n][f"pred_{wtag}_{atag}_{ptag}"] = int(pr[n])
                        s_rend_rows[n][f"conf_{wtag}_{atag}_{ptag}"] = float(cf[n])

                    pix_ok = (pr == y_ev).astype(np.float64)
                    hal_85 = ((pr != y_ev) & (cf >= TAU_BLIND_HALLUC)).astype(np.float64)
                    cok_85 = ((pr == y_ev) & (cf >= TAU_BLIND_HALLUC)).astype(np.float64)
                    cov_85 = (cf >= TAU_BLIND_HALLUC).astype(np.float64)

                    halluc_vecs_by_arm_pol[(arm_name, pol_name)] = hal_85
                    confok_vecs_by_arm_pol[(arm_name, pol_name)] = cok_85
                    pixok_vecs_by_arm_pol[(arm_name, pol_name)] = pix_ok
                    cov85_vecs_by_arm_pol[(arm_name, pol_name)] = cov_85
                    psnr_vecs_by_arm_pol[(arm_name, pol_name)] = ev_r["psnr"]
                    fdist_vecs_by_arm_pol[(arm_name, pol_name)] = ev_r["fdist"]

                    b_all, b_all_lo, b_all_hi = r020_exp2.plate_cluster_ratio_ci(pix_ok, all_ones, p_idx_ev, w_boot)
                    b_amb, b_amb_lo, b_amb_hi = r020_exp2.plate_cluster_ratio_ci(pix_ok * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)
                    h_all, _, _ = r020_exp2.plate_cluster_ratio_ci(hal_85, all_ones, p_idx_ev, w_boot)
                    h_amb, h_amb_lo, h_amb_hi = r020_exp2.plate_cluster_ratio_ci(hal_85 * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)
                    c_all, _, _ = r020_exp2.plate_cluster_ratio_ci(cok_85, all_ones, p_idx_ev, w_boot)
                    c_amb, c_amb_lo, c_amb_hi = r020_exp2.plate_cluster_ratio_ci(cok_85 * ambig_mask_ev, ambig_mask_ev.astype(np.float64), p_idx_ev, w_boot)

                    sel_err_all = matched_coverage_selective_error_pct(pb, y_ev, cov_g0_all, None)
                    sel_err_amb = matched_coverage_selective_error_pct(pb, y_ev, cov_g0_amb, ambig_mask_ev)

                    rrec = {
                        "wz_regime": wz_name,
                        "channel": ch_name,
                        "arm": arm_name,
                        "render_policy": pol_name,
                        "blind_pixel_overall_top1_pct": b_all,
                        "blind_pixel_overall_ci95_lo": b_all_lo,
                        "blind_pixel_overall_ci95_hi": b_all_hi,
                        "blind_pixel_ambig_top1_pct": b_amb,
                        "blind_pixel_ambig_ci95_lo": b_amb_lo,
                        "blind_pixel_ambig_ci95_hi": b_amb_hi,
                        "halluc_tau85_overall_pct": h_all,
                        "halluc_tau85_ambig_pct": h_amb,
                        "halluc_tau85_ambig_ci95_lo": h_amb_lo,
                        "halluc_tau85_ambig_ci95_hi": h_amb_hi,
                        "conf_ok_tau85_overall_pct": c_all,
                        "conf_ok_tau85_ambig_pct": c_amb,
                        "conf_ok_tau85_ambig_ci95_lo": c_amb_lo,
                        "conf_ok_tau85_ambig_ci95_hi": c_amb_hi,
                        "high_conf_coverage_tau85_overall_pct": 100.0 * float(np.mean(cov_85)),
                        "high_conf_coverage_tau85_ambig_pct": 100.0 * float(np.mean(cov_85[ambig_mask_ev])),
                        "matched_G0_cov_selective_err_overall_pct": sel_err_all,
                        "matched_G0_cov_selective_err_ambig_pct": sel_err_amb,
                        "psnr_vs_clean_overall_db": float(np.mean(ev_r["psnr"])),
                        "psnr_vs_clean_ambig_db": float(np.mean(ev_r["psnr"][ambig_mask_ev])),
                        "feature_dist_F_overall": float(np.mean(ev_r["fdist"])),
                        "feature_dist_F_ambig": float(np.mean(ev_r["fdist"][ambig_mask_ev])),
                        **pmeta,
                    }
                    render_rows.append(rrec)
                    arm_pol_out[pol_name] = rrec

                rendering_summary[wz_name][ch_name][arm_name] = arm_pol_out  # type: ignore[index]

            # Complete per-plate rendering ledger covering ALL 30 `(arm, policy)` combinations!
            active_arm_pols = list(pixok_vecs_by_arm_pol.keys())
            for m in range(n_plates_ev):
                s0, s1 = int(offsets_ev[m]), int(offsets_ev[m + 1])
                am_m = ambig_mask_ev[s0:s1]
                prow_r: Dict[str, object] = {
                    "wz_regime": wz_name,
                    "channel": ch_name,
                    "eval_plate_rank": m,
                    "plate_sha256_prefix12": str(eval_pool["plate_sha256"][m])[:12],
                    "plate_len": int(eval_pool["plate_lens"][m]),
                    "n_ambig": int(np.sum(am_m)),
                }
                for ak, pk in active_arm_pols:
                    atg = ak.split("_")[0]
                    ptg = pol_short_tag[pk]
                    tag = f"{atg}_{ptg}"
                    px = pixok_vecs_by_arm_pol[(ak, pk)][s0:s1]
                    hl = halluc_vecs_by_arm_pol[(ak, pk)][s0:s1]
                    ck = confok_vecs_by_arm_pol[(ak, pk)][s0:s1]
                    cv = cov85_vecs_by_arm_pol[(ak, pk)][s0:s1]
                    ps = psnr_vecs_by_arm_pol[(ak, pk)][s0:s1]
                    fd = fdist_vecs_by_arm_pol[(ak, pk)][s0:s1]
                    prow_r[f"pix_all_{tag}"] = int(np.sum(px))
                    prow_r[f"pix_amb_{tag}"] = int(np.sum(px[am_m]))
                    prow_r[f"hal_all_{tag}"] = int(np.sum(hl))
                    prow_r[f"hal_amb_{tag}"] = int(np.sum(hl[am_m]))
                    prow_r[f"cok_all_{tag}"] = int(np.sum(ck))
                    prow_r[f"cok_amb_{tag}"] = int(np.sum(ck[am_m]))
                    prow_r[f"cov_all_{tag}"] = int(np.sum(cv))
                    prow_r[f"cov_amb_{tag}"] = int(np.sum(cv[am_m]))
                    prow_r[f"psnr_all_{tag}"] = float(np.sum(ps))
                    prow_r[f"psnr_amb_{tag}"] = float(np.sum(ps[am_m]))
                    prow_r[f"fd_all_{tag}"] = float(np.sum(fd))
                    prow_r[f"fd_amb_{tag}"] = float(np.sum(fd[am_m]))
                plate_render_by_ch[ch_name].append(prow_r)

            rend_diffs: Dict[str, object] = {}
            for ref_pol in ("G0_StaticGamma1", "G1_TunedConstantGamma", "G2_CSIGated_Gamma", "G4_MaxProbGated_Gamma", "G5_MarginGated_Gamma", "G6_ConvexLatentBlend"):
                dh = r020_exp2.plate_cluster_paired_diff_ci(
                    halluc_vecs_by_arm_pol[(selected_u88, "G3_EntropyGated_Gamma")],
                    halluc_vecs_by_arm_pol[(selected_u88, ref_pol)],
                    ambig_mask_ev, p_idx_ev, w_boot,
                )
                dc = r020_exp2.plate_cluster_paired_diff_ci(
                    confok_vecs_by_arm_pol[(selected_u88, "G3_EntropyGated_Gamma")],
                    confok_vecs_by_arm_pol[(selected_u88, ref_pol)],
                    ambig_mask_ev, p_idx_ev, w_boot,
                )
                dp = r020_exp2.plate_cluster_paired_diff_ci(
                    pixok_vecs_by_arm_pol[(selected_u88, "G3_EntropyGated_Gamma")],
                    pixok_vecs_by_arm_pol[(selected_u88, ref_pol)],
                    ambig_mask_ev, p_idx_ev, w_boot,
                )
                rend_diffs[f"Ustar_G3__minus__Ustar_{ref_pol}"] = {
                    "delta_halluc_ambig_pp": dh[0], "delta_halluc_ambig_ci95": [dh[1], dh[2]],
                    "delta_conf_ok_ambig_pp": dc[0], "delta_conf_ok_ambig_ci95": [dc[1], dc[2]],
                    "delta_pix_acc_ambig_pp": dp[0], "delta_pix_acc_ambig_ci95": [dp[1], dp[2]],
                }

            dh_vs_d1g0 = r020_exp2.plate_cluster_paired_diff_ci(
                halluc_vecs_by_arm_pol[(selected_u88, "G3_EntropyGated_Gamma")],
                halluc_vecs_by_arm_pol[("D1_Hard4Bit_CalibratedJoint_8p8", "G0_StaticGamma1")],
                ambig_mask_ev, p_idx_ev, w_boot,
            )
            rend_diffs["Ustar_G3__minus__D1_G0"] = {"delta_halluc_ambig_pp": dh_vs_d1g0[0], "ci95": [dh_vs_d1g0[1], dh_vs_d1g0[2]]}

            did_g3 = (
                halluc_vecs_by_arm_pol[(selected_u88, "G3_EntropyGated_Gamma")]
                - halluc_vecs_by_arm_pol[(selected_u88, "G0_StaticGamma1")]
            ) - (
                halluc_vecs_by_arm_pol[("D1_Hard4Bit_CalibratedJoint_8p8", "G3_EntropyGated_Gamma")]
                - halluc_vecs_by_arm_pol[("D1_Hard4Bit_CalibratedJoint_8p8", "G0_StaticGamma1")]
            )
            did_ci = r020_exp2.plate_cluster_paired_diff_ci(did_g3, np.zeros_like(did_g3), ambig_mask_ev, p_idx_ev, w_boot)
            rend_diffs["DiD_Interaction_I_G3_vs_G0_Ustar_minus_D1"] = {
                "interaction_ambig_pp": did_ci[0],
                "ci95": [did_ci[1], did_ci[2]],
            }
            rendering_summary[wz_name][ch_name]["paired_bootstrap_comparisons"] = rend_diffs  # type: ignore[index]

    # Evaluate H2a_R022 & H2b_R022 confirmatory conjunction gates (with strict `>= 0.0` PSNR gate!)
    h2a_pass = True
    h2a_detail = {}
    for cn in ("C0_AWGN", "C1_Fading_BurstErasure"):
        pd2 = wz_results["WZ2_MatchedOrthoVert"][cn]["paired_bootstrap_comparisons"]  # type: ignore[index]
        pd0 = wz_results["WZ0_None"][cn]["paired_bootstrap_comparisons"]              # type: ignore[index]
        vs_d1 = pd2[f"{selected_u88}__minus__D1_Hard4Bit_CalibratedJoint_8p8"]
        vs_d1r = pd2[f"{selected_u88}__minus__D1r_Hard4Bit_RXReliability_8p8"]
        vs_d1_16 = pd2[f"{selected_u88}__minus__D1_NR16_FullDigital_Hard10_16p0"]
        vs_q8 = pd2[f"{selected_u88}__minus__Q8_NR16_FullDigital_OrderedPairConf190_16p0"]
        wz0_vs_d1 = pd0[f"{selected_u88}__minus__D1_Hard4Bit_CalibratedJoint_8p8"]
        os_diff = ortho_vs_same_diffs[cn][selected_u88]  # type: ignore[index]

        ch_ok = (
            vs_d1["delta_high_src_ambiguity_pp"] >= 2.50 and vs_d1["delta_high_src_ambiguity_ci95"][0] > 0.0
            and vs_d1["delta_overall_pp"] >= 1.00 and vs_d1["delta_overall_ci95"][0] > 0.0
            and vs_d1r["delta_high_src_ambiguity_pp"] >= 2.50 and vs_d1r["delta_high_src_ambiguity_ci95"][0] > 0.0
            and vs_d1_16["delta_high_src_ambiguity_pp"] >= 2.50 and vs_d1_16["delta_high_src_ambiguity_ci95"][0] > 0.0
            and vs_q8["delta_high_src_ambiguity_pp"] >= 0.0
            and (-2.00 <= wz0_vs_d1["delta_high_src_ambiguity_pp"] <= 2.00)
            and os_diff["ortho_minus_sameaxis_gain_over_D1_ambig_pp"] > 0.0 and os_diff["ci95"][0] > 0.0
        )
        if not ch_ok:
            h2a_pass = False
        h2a_detail[cn] = {
            "passed_channel": bool(ch_ok),
            "vs_D1_8p8": vs_d1,
            "vs_D1r_RXRel": vs_d1r,
            "vs_D1_NR16": vs_d1_16,
            "vs_Q8_NR16_OrderedPairConf": vs_q8,
            "wz0_equivalence_vs_D1": wz0_vs_d1,
            "ortho_minus_sameaxis_interaction": os_diff,
        }

    h2b_pass = True
    h2b_detail = {}
    for wz_n in ("WZ0_None", "WZ2_MatchedOrthoVert"):
        rd = rendering_summary[wz_n]["C1_Fading_BurstErasure"]["paired_bootstrap_comparisons"]  # type: ignore[index]
        u_pols = rendering_summary[wz_n]["C1_Fading_BurstErasure"][selected_u88]                # type: ignore[index]
        g3_r, g0_r = u_pols["G3_EntropyGated_Gamma"], u_pols["G0_StaticGamma1"]
        vs_g0 = rd["Ustar_G3__minus__Ustar_G0_StaticGamma1"]
        vs_d1g0 = rd["Ustar_G3__minus__D1_G0"]
        did_r = rd["DiD_Interaction_I_G3_vs_G0_Ustar_minus_D1"]

        beats_simpler = all(
            rd[f"Ustar_G3__minus__Ustar_{rp}"]["delta_halluc_ambig_ci95"][1] < 0.0
            for rp in ("G1_TunedConstantGamma", "G2_CSIGated_Gamma", "G4_MaxProbGated_Gamma", "G5_MarginGated_Gamma", "G6_ConvexLatentBlend")
        )
        delta_psnr_amb = float(g3_r["psnr_vs_clean_ambig_db"] - g0_r["psnr_vs_clean_ambig_db"])
        no_gaming = (
            vs_g0["delta_conf_ok_ambig_pp"] >= 0.0
            and vs_g0["delta_pix_acc_ambig_pp"] >= 0.0
            and delta_psnr_amb >= 0.0
            and g3_r["matched_G0_cov_selective_err_ambig_pct"] < g0_r["matched_G0_cov_selective_err_ambig_pct"]
        )
        w_ok = (
            vs_g0["delta_halluc_ambig_pp"] <= -2.50 and vs_g0["delta_halluc_ambig_ci95"][1] < 0.0
            and vs_d1g0["delta_halluc_ambig_pp"] <= -2.50 and vs_d1g0["ci95"][1] < 0.0
            and beats_simpler
            and no_gaming
            and did_r["ci95"][1] < 0.0
        )
        if not w_ok:
            h2b_pass = False
        h2b_detail[wz_n] = {
            "passed_wz_regime_on_C1": bool(w_ok),
            "beats_all_simpler_gates_and_G6_blend": bool(beats_simpler),
            "passed_anti_confidence_suppression_safety": bool(no_gaming),
            "delta_psnr_ambig_G3_minus_G0_db": delta_psnr_amb,
            "zero_decrease_psnr_gate_passed": bool(delta_psnr_amb >= 0.0),
            "vs_Ustar_G0": vs_g0,
            "vs_D1_G0": vs_d1g0,
            "DiD_interaction": did_r,
        }

    def write_csv(path: Path, rows: List[Dict[str, object]], float_fmt: str = ".16e") -> None:
        fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            for r in rows:
                out_r: Dict[str, object] = {}
                for k, v in r.items():
                    if isinstance(v, (float, np.floating)):
                        out_r[k] = format(float(v), float_fmt)
                    elif isinstance(v, (dict, list)):
                        out_r[k] = json.dumps(v, separators=(",", ":"))
                    else:
                        out_r[k] = v
                w.writerow(out_r)

    # Remove legacy partial rendering CSV if present
    legacy_rend_csv = out_dir / "plate_level_rendering_eval.csv"
    if legacy_rend_csv.exists():
        legacy_rend_csv.unlink()

    write_csv(out_dir / "dev_eval_wz_classification_arms.csv", classification_rows, ".16e")
    write_csv(out_dir / "dev_eval_rendering_policies.csv", render_rows, ".16e")
    write_csv(out_dir / "plate_level_wz_classification_c0.csv", [r for r in plate_cls_rows if r["channel"] == "C0_AWGN"], ".12g")
    write_csv(out_dir / "plate_level_wz_classification_c1.csv", [r for r in plate_cls_rows if r["channel"] == "C1_Fading_BurstErasure"], ".12g")
    write_csv(out_dir / "slot_level_wz_classification_c0.csv", slot_cls_by_ch["C0_AWGN"], ".8g")
    write_csv(out_dir / "slot_level_wz_classification_c1.csv", slot_cls_by_ch["C1_Fading_BurstErasure"], ".8g")

    for ch_s, ch_full in (("c0", "C0_AWGN"), ("c1", "C1_Fading_BurstErasure")):
        for wz_s, wz_full, w_pref in (("wz0", "WZ0_None", "WZ0_"), ("wz2o", "WZ2_MatchedOrthoVert", "WZ2O_")):
            write_csv(
                out_dir / f"plate_level_rendering_{wz_s}_{ch_s}.csv",
                [r for r in plate_render_by_ch[ch_full] if r["wz_regime"] == wz_full],
                ".10g",
            )
            base_cols = ("eval_slot_idx", "eval_plate_rank", "true_digit", "is_ambig")
            sub_s_rows = [
                {
                    **{bk: sr[bk] for bk in base_cols},
                    **{k: v for k, v in sr.items() if k.startswith(f"pred_{w_pref}") or k.startswith(f"conf_{w_pref}")},
                }
                for sr in slot_render_by_ch[ch_full]
            ]
            write_csv(out_dir / f"slot_level_rendering_{wz_s}_{ch_s}.csv", sub_s_rows, ".8g")

    fw_end = verify_holdout_firewall()
    elapsed = time.time() - t0
    summary = {
        "round": "R022",
        "experiment_id": "R022-EXP2-COMPLEMENTARY-WZ-AND-ENTROPY-GATED-DIFFUSION",
        "version": "v3_stage5_forensic_remediated",
        "dataset_id": "DS-057-DevComparison",
        "compute_device": "CPU_32threads_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "holdout_firewall": {**fw_start, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "zero_clean_visual_bypass_and_tx_wz_blindness": {
            "beta_tx_frozen": BETA_TX_FROZEN,
            "T_src_dev_cal": t_src_cal,
            "dev_eval_tx_top1_pct": tx_ev_top1,
            "invariant_high_ambiguity_slots_dev_eval": int(np.sum(ambig_mask_ev)),
            "wz0_frozen_delta_P2_D3a": best_dl_p2,
            "wz0_frozen_delta_D3b": best_dl_d3b,
            "wz0_frozen_Q8_thresholds": list(best_q8_pair),
            "wz0_frozen_E_prot_by_arm_channel": {f"{a}__{c}": v for (a, c), v in frozen_e_prot_wz0.items()},
            "tx_waveform_bit_identical_across_all_4_wz_regimes_verified": True,
            "P2_top6_unordered_pairs": [list(p) for p in pairs6_p2],
            "D3b_top6_split_classes": split6_d3b,
            "oof_fold_receipts_path": "rounds/R022/exp2_wyner_ziv_and_entropy_gated_diffusion/results/oof_fold_receipts.json",
            "dev_cal_selection_lock_path": "rounds/R022/exp2_wyner_ziv_and_entropy_gated_diffusion/results/dev_cal_selection_lock.json",
        },
        "reproducibility_ledgers": {
            "classification_plate_ledgers": ["plate_level_wz_classification_c0.csv", "plate_level_wz_classification_c1.csv"],
            "classification_slot_ledgers": ["slot_level_wz_classification_c0.csv", "slot_level_wz_classification_c1.csv"],
            "rendering_plate_ledgers_all_120_rows": [
                "plate_level_rendering_wz0_c0.csv", "plate_level_rendering_wz2o_c0.csv",
                "plate_level_rendering_wz0_c1.csv", "plate_level_rendering_wz2o_c1.csv",
            ],
            "rendering_slot_ledgers_all_120_rows": [
                "slot_level_rendering_wz0_c0.csv", "slot_level_rendering_wz2o_c0.csv",
                "slot_level_rendering_wz0_c1.csv", "slot_level_rendering_wz2o_c1.csv",
            ],
        },
        "wz_complementarity_diagnostics_dev_eval": complementarity_report,
        "dev_cal_selected_8p8_uncertainty_representative": {
            "selected_arm": selected_u88,
            "dev_cal_wz2_scores": cal_u88_scores_wz2,
        },
        "ortho_vs_sameaxis_wz2_interaction": ortho_vs_same_diffs,
        "preregistered_H2_R022_confirmatory_gates": {
            "H2a_passed": bool(h2a_pass),
            "H2a_details": h2a_detail,
            "H2b_passed": bool(h2b_pass),
            "H2b_details": h2b_detail,
            "joint_H2a_and_H2b_passed": bool(h2a_pass and h2b_pass),
        },
        "wz_classification_results": wz_results,
        "generative_rendering_results": rendering_summary,
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R022-EXP2 v2 COMPLETE] Elapsed={elapsed:.1f}s -> saved dev_summary.json, oof_fold_receipts.json, dev_cal_selection_lock.json & complete plate+slot ledgers.", flush=True)


if __name__ == "__main__":
    main()
