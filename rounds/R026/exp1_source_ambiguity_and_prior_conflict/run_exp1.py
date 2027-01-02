#!/usr/bin/env python3
"""R026-EXP1 (Instance B Specialization Round 7 — Natural & Graded Source Recognition Ambiguity
vs Field/Economic Prior Conflict Under Exact Per-Frame B = E = 24.0000 Budget Conservation).

Implements 100% of R026 Stage-3 Blind Adversarial Review Section 2, Section 3, and Section 4:
  - Quadruple `0o400` holdout firewall check (`DS-057`, `DS-058`, `DS-059`, `DS-060`) at entry & exit.
  - Strict Phase-A Pre-Evaluation Lock: trains recognizer & 5-fold cluster-disjoint OOF confusion kernel
    strictly on `dev_fit`, selects all hyperparameters and ranks all Stage-3 assassins strictly on `dev_cal`,
    and persists `dev_cal_selection_lock.json` BEFORE opening `dev_eval`.
  - Visual-Free & Geometry Shortcut Audit (Stage-3 Sec 3.4): `P0..P3` metadata probes, `BlankCanvas`,
    `LabelShuffled`, and `WidthEqualized` vs `AspectPreserving` crops.
  - 10 Exact `B = dim(x) = 24.0000`, `E = ||x||_2^2 = 24.0000` Communication Arms across `DS-060`
    (`CORD-v2`, `99,900` vocab, `81` eval clusters / `604` amounts) and `DS-057` (`SVHN`, `11,100` vocab,
    `1,000` eval plates):
      1. `R0_Mismatched_3RS_24p0`            (24D, hard kernel K_0)
      2. `R1_Mismatched_2RS_Vis_16p8`        (16D + 8V, hard kernel K_0)
      3. `R2_DirectRandomCode_24p0`          (24D random bipolar codebook + confusion marginalization)
      4. `R3_PureVisual_0p24`                (24V, zero hard-guess digital bottleneck)
      5. `A1a_Marginalized_3RS_24p0`         (Stage-3 Assassin A1a: 24D + OOF shrinkage kernel K_3)
      6. `A1b_Marginalized_2RS_Vis_16p8`     (Stage-3 Assassin A1b: 16D + 8V + OOF shrinkage kernel K_2, ΔB=0)
      7. `A2_InferCom_ConfBypass_24`         (Stage-3 Assassin A2: InferCom quantized confidence bypass)
      8. `A3_SoftSyndrome_Expectation_16p8`  (Stage-3 Assassin A3: posterior expectation of Hadamard codewords + 8V)
      9. `A4_BilledModeSwitch_2H_24`         (Stage-3 Assassin A4: 2-symbol d=12 mode header 2H+16D+6V vs 2H+22V)
     10. `P1_Top2SoftQuotient_LocalVis_24`   (Proposed: 12D punctured Top-2 soft pair + 6V global + 6V local slot slice)
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
from scipy.special import logsumexp
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROUND_DIR = SCRIPT_DIR.parent
SCRIPTS_DIR = ROUND_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import r026_common as cm


OUT_DIR = SCRIPT_DIR / "results"
SHARED_PHASE_A_DIR = cm.SHARED_PHASE_A_DIR

ARM_ORDER = (
    "R0_Mismatched_3RS_24p0",
    "R1_Mismatched_2RS_Vis_16p8",
    "R2_DirectRandomCode_24p0",
    "R3_PureVisual_0p24",
    "A1a_Marginalized_3RS_24p0",
    "A1b_Marginalized_2RS_Vis_16p8",
    "A2_InferCom_ConfBypass_24",
    "A3_SoftSyndrome_Expectation_16p8",
    "A4_BilledModeSwitch_2H_24",
    "P1_Top2SoftQuotient_LocalVis_24",
)
STAGE3_ASSASSINS = (
    "A1a_Marginalized_3RS_24p0",
    "A1b_Marginalized_2RS_Vis_16p8",
    "A2_InferCom_ConfBypass_24",
    "A3_SoftSyndrome_Expectation_16p8",
    "A4_BilledModeSwitch_2H_24",
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _fast_logaddexp_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact 24-thread PyTorch SIMD float64 logaddexp (0.0/1e-16 identical to NumPy, ~9x faster on large vocab)."""
    return torch.logaddexp(torch.from_numpy(a), torch.from_numpy(b)).numpy()


def load_ds060_split(split_name: str, use_width_eq: bool = False) -> Dict[str, np.ndarray]:
    assert split_name != "holdout_locked", "Forbidden to load sealed holdout_locked!"
    d = np.load(cm.DS060_STAGED_DIR / f"{split_name}.npz", allow_pickle=False)
    imgs = d["crop_width_eq_u8"] if use_width_eq else d["crop_aspect_u8"]
    cats = d["cat_name"]
    conflict_mask = np.isin(cats, ["sub_total.tax_price", "sub_total.service_price"]) | (d["mod500"] == 0)
    return {
        "imgs_u8": imgs.astype(np.uint8),
        "imgs_width_eq_u8": d["crop_width_eq_u8"].astype(np.uint8),
        "true_str": d["true_str"],
        "true_len": d["true_len"].astype(np.int32),
        "cat_name": cats,
        "mod1000": d["mod1000"].astype(np.int32),
        "mod500": d["mod500"].astype(np.int32),
        "aspect_wh": d["aspect_wh"].astype(np.float64),
        "cluster_id": d["cluster_id"].astype(np.int32),
        "template_group_id": d["template_group_id"].astype(np.int32),
        "is_primary_one": d["is_primary_one_per_receipt"].astype(np.int32),
        "conflict_mask": conflict_mask.astype(np.float64),
        "tax_serv_mask": np.isin(cats, ["sub_total.tax_price", "sub_total.service_price"]).astype(np.float64),
    }


def load_ds057_split(split_name: str) -> Dict[str, np.ndarray]:
    assert split_name in ("dev_train", "dev_cal", "dev_eval")
    d = np.load(cm.DS057_WHOLEPLATE_DIR / f"{split_name}_wp32x64.npz", allow_pickle=False)
    rgb = d["wholeplate_rgb32x64"].astype(np.float32)
    gray = np.clip(np.round(0.299 * rgb[:, :, :, 0] + 0.587 * rgb[:, :, :, 1] + 0.114 * rgb[:, :, :, 2]), 0, 255).astype(np.uint8)
    lens = np.minimum(d["plate_lens"].astype(np.int32), 4)
    digs = d["plate_digits_padded"]
    strs: List[str] = []
    has_rare = np.zeros(len(lens), dtype=np.float64)
    for i in range(len(lens)):
        L = int(lens[i])
        s = "".join(str(int(digs[i, j])) for j in range(L))
        strs.append(s)
        if any(ch in ("6", "8", "9") for ch in s):
            has_rare[i] = 1.0
    cat_arr = np.array(["street_plate"] * len(lens), dtype="<U16")
    return {
        "imgs_u8": gray,
        "imgs_width_eq_u8": gray,
        "true_str": np.array(strs, dtype="<U4"),
        "true_len": lens,
        "cat_name": cat_arr,
        "mod1000": np.zeros(len(lens), dtype=np.int32),
        "mod500": np.array([int(s.endswith("0") or s.endswith("2")) for s in strs], dtype=np.int32),
        "aspect_wh": np.full(len(lens), 2.0, dtype=np.float64),
        "cluster_id": np.arange(len(lens), dtype=np.int32),
        "template_group_id": np.zeros(len(lens), dtype=np.int32),
        "is_primary_one": np.ones(len(lens), dtype=np.int32),
        "conflict_mask": has_rare,
        "tax_serv_mask": has_rare,
    }


def run_5fold_cluster_oof_predictions(
    fit_data: Dict[str, np.ndarray],
    vocab: cm.MultiDigitVocab,
    epochs_oof: int,
    seed_base: int,
) -> Dict[str, np.ndarray]:
    """5-fold cluster-disjoint cross-fitting on dev_fit for zero-leakage source confusion & OOF features."""
    cids = fit_data["cluster_id"]
    uc = np.unique(cids)
    rng = np.random.default_rng(seed_base)
    perm_c = uc.copy()
    rng.shuffle(perm_c)
    c_to_fold = {int(c): (i % 5) for i, c in enumerate(perm_c.tolist())}
    folds = np.array([c_to_fold[int(c)] for c in cids.tolist()], dtype=np.int32)

    N = len(cids)
    oof_tx_nat = np.zeros(N, dtype=np.int32)
    oof_tx_deg = np.zeros(N, dtype=np.int32)
    oof_top1_p = np.zeros(N, dtype=np.float64)
    oof_log_margin = np.zeros(N, dtype=np.float64)

    imgs_deg_fit = cm.apply_controlled_degradation(fit_data["imgs_u8"], occ_width_ratio=0.15, blur_radius_ratio=0.06, seed=seed_base + 99)

    for f_i in range(5):
        tr_m = folds != f_i
        va_m = folds == f_i
        # Train fold model on both clean and mild-degraded dev_fit fold images so recognizer handles real camera blur
        x_tr = np.concatenate([fit_data["imgs_u8"][tr_m], imgs_deg_fit[tr_m]], axis=0)
        y_tr = np.concatenate([fit_data["true_str"][tr_m], fit_data["true_str"][tr_m]], axis=0)
        m_f = cm.train_multislot_recognizer(x_tr, y_tr, vocab, epochs=epochs_oof, seed=seed_base + 10 * f_i)

        for tag, x_va, dst_arr in (("nat", fit_data["imgs_u8"][va_m], oof_tx_nat), ("deg", imgs_deg_fit[va_m], oof_tx_deg)):
            sl_lp, ln_lp, _ = cm.infer_recognizer(m_f, x_va)
            ell = vocab.score_strings_from_slot_logprobs(sl_lp, ln_lp)
            log_z = logsumexp(ell, axis=1, keepdims=True)
            probs = np.exp(ell - log_z)
            pred_i = np.argmax(probs, axis=1).astype(np.int32)
            dst_arr[va_m] = pred_i
            if tag == "nat":
                part2 = np.partition(probs, -2, axis=1)
                p1 = part2[:, -1]
                p2 = part2[:, -2]
                oof_top1_p[va_m] = p1
                oof_log_margin[va_m] = np.log((p1 + 1e-12) / (p2 + 1e-12))

    true_idx = np.array([vocab.str_to_idx[str(s)] for s in fit_data["true_str"].tolist()], dtype=np.int32)
    return {
        "true_idx": true_idx,
        "oof_tx_nat": oof_tx_nat,
        "oof_tx_deg": oof_tx_deg,
        "oof_top1_p": oof_top1_p,
        "oof_log_margin": oof_log_margin,
        "folds": folds,
        "imgs_deg_fit": imgs_deg_fit,
    }


def extract_sender_views(
    model: cm.MultiSlotDigitNet,
    vis_branch: cm.VisualLatentBranch,
    imgs_u8: np.ndarray,
    vocab: cm.MultiDigitVocab,
) -> Dict[str, np.ndarray]:
    """Compute sender recognition logits, full-vocab string probabilities, top-5 candidates, and local/global visual vectors."""
    sl_lp, ln_lp, feat384 = cm.infer_recognizer(model, imgs_u8)
    ell_tx = vocab.score_strings_from_slot_logprobs(sl_lp, ln_lp)
    lse = logsumexp(ell_tx, axis=1, keepdims=True)
    p_tx = np.exp(ell_tx - lse)  # (N, N_vocab)

    # Top-5 candidates per image (purely from sender observation X_deg!)
    N = len(imgs_u8)
    top5_idx = np.argpartition(p_tx, -5, axis=1)[:, -5:]
    # Sort top-5 descending
    row_idx = np.arange(N)[:, None]
    top5_vals = p_tx[row_idx, top5_idx]
    ord5 = np.argsort(-top5_vals, axis=1)
    top5_idx = top5_idx[row_idx, ord5].astype(np.int32)
    top5_probs = top5_vals[row_idx, ord5]
    top5_ell = ell_tx[row_idx, top5_idx]

    tx_hard = top5_idx[:, 0]
    p1 = top5_probs[:, 0]
    p2 = top5_probs[:, 1]
    log_margin = np.log((p1 + 1e-12) / (p2 + 1e-12))

    slot_probs = np.exp(sl_lp)
    loc6, j_star = vis_branch.encode_ambiguous_slot_local6(imgs_u8, slot_probs, target_e=6.0)

    return {
        "sl_lp": sl_lp,
        "ln_lp": ln_lp,
        "feat384": feat384,
        "p_tx": p_tx,
        "top5_idx": top5_idx,
        "top5_probs": top5_probs,
        "top5_ell": top5_ell,
        "tx_hard": tx_hard,
        "u_top1_p": p1,
        "u_log_margin": log_margin,
        "loc6": loc6,
        "j_star": j_star,
    }


def digital_codebook_likelihood(
    y_sub: np.ndarray,
    obs_sub: np.ndarray,
    codebook: np.ndarray,
    h_val: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Compute exact normalized likelihood L_D(y_sub | z, h) proportional to exp(-||y_obs - h*c_obs||^2 / (2*sigma^2)).
    y_sub: (B, m), obs_sub: (B, m) bool, codebook: (M, m), h_val: (B,). Returns (B, M) probability-scale likelihoods
    stabilized per item by subtracting row max log-likelihood (cancels out identically across candidates!).
    Wait: when integrating over h_val, keep EXACT unnormalized Gaussian density factor or consistent per-h log-density!
    We return log-likelihood ll_z (B, M) = -||y_obs - h*c_obs||^2 / (2*sigma^2) so integration over h is exact!
    """
    obs_f = obs_sub.astype(np.float64)
    y_o = y_sub * obs_f  # (B, m)
    # ||y_o - h * c_o||^2 = ||y_o||^2 - 2 h (y_o @ c^T) + h^2 (obs_f @ (c^2)^T)
    y_sq = np.sum(y_o ** 2, axis=1, keepdims=True)
    cross = y_o @ codebook.T  # (B, M)
    c_sq = obs_f @ (codebook ** 2).T  # (B, M)
    dist_sq = y_sq - 2.0 * h_val[:, None] * cross + (h_val[:, None] ** 2) * c_sq
    return -dist_sq / (2.0 * (sigma ** 2))


def evaluate_all_10_arms_on_split(
    sv: Dict[str, np.ndarray],
    true_str: np.ndarray,
    vocab: cm.MultiDigitVocab,
    vis_branch: cm.VisualLatentBranch,
    priors: Dict[str, object],
    k2_kernel: cm.ShrinkageConfusionKernel,
    k3_kernel: cm.ShrinkageConfusionKernel,
    lock_cfg: Dict[str, object],
    ch: Dict[str, np.ndarray],
    log_prior_vec: np.ndarray | np.ndarray,
    known_csi: bool = False,
    only_arms: Sequence[str] | None = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
    """Transmit & decode all 10 exact B=E=24.0000 arms (or requested subset `only_arms`) on shared paired channel `ch`."""
    active_set = set(ARM_ORDER) if only_arms is None else set(only_arms)
    N = len(true_str)
    true_idx = np.array([vocab.str_to_idx[str(s)] for s in true_str.tolist()], dtype=np.int32)
    tx_hard = sv["tx_hard"]
    feat384 = sv["feat384"]
    sigma = float(ch["sigma"])
    obs_all = ch["obs_mask"]

    h_grid = ch["H"][:, None] if known_csi else np.broadcast_to(cm.RAYLEIGH_H_GRID[None, :], (N, len(cm.RAYLEIGH_H_GRID)))
    log_h_w = np.zeros((N, 1), dtype=np.float64) if known_csi else np.full((N, len(cm.RAYLEIGH_PROBS)), math.log(1.0 / len(cm.RAYLEIGH_PROBS)))

    if log_prior_vec.ndim == 1:
        lp_prior = np.broadcast_to(log_prior_vec[None, :], (N, vocab.N))
    else:
        lp_prior = log_prior_vec

    lam = float(lock_cfg["lambda_prior"])
    bet = float(lock_cfg["beta_vis"])
    gam = float(lock_cfg["gamma_dig"])
    log_sl_m = priors["log_slot_marginal"]  # type: ignore[assignment]
    log_ln_m = priors["log_len_marginal"]   # type: ignore[assignment]

    energy_errs: Dict[str, float] = {}
    results: Dict[str, Dict[str, np.ndarray]] = {}

    def finalize_posterior(log_unnorm: np.ndarray) -> Dict[str, np.ndarray]:
        q = torch.softmax(torch.from_numpy(log_unnorm), dim=1).numpy()
        pred = np.argmax(q, axis=1).astype(np.int32)
        q_max = q[np.arange(N), pred]
        q_true = q[np.arange(N), true_idx]
        return {"pred_idx": pred, "q_max": q_max, "q_true": q_true}

    # --- 1 & 5: R0 (Mismatched 3-RS 24+0) & A1a (Confusion-Marginalized 3-RS 24+0) ---
    if {"R0_Mismatched_3RS_24p0", "A1a_Marginalized_3RS_24p0"} & active_set:
        x_24d = cm.CB_TRIPLE24[vocab.z3[tx_hard]]
        energy_errs["R0_Mismatched_3RS_24p0"] = cm.assert_exact_frame_budget(x_24d, "R0")
        energy_errs["A1a_Marginalized_3RS_24p0"] = energy_errs["R0_Mismatched_3RS_24p0"]
        y_24d = cm.transmit_over_channel(x_24d, ch)

        acc_r0 = np.full((N, vocab.N), -1e300, dtype=np.float64)
        acc_a1a = np.full((N, vocab.N), -1e300, dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            ll_z3 = digital_codebook_likelihood(y_24d, obs_all, cm.CB_TRIPLE24, hg, sigma)  # (N, 4096)
            if "R0_Mismatched_3RS_24p0" in active_set:
                term_r0 = log_h_w[:, g:g + 1] + ll_z3[:, vocab.z3]
                acc_r0 = _fast_logaddexp_f64(acc_r0, term_r0)
            if "A1a_Marginalized_3RS_24p0" in active_set:
                mx = np.max(ll_z3, axis=1, keepdims=True)
                marg3 = k3_kernel.marginalize_digital_likelihood(np.exp(ll_z3 - mx))
                term_a1a = log_h_w[:, g:g + 1] + float(lock_cfg["gamma_a1a"]) * (np.log(marg3) + mx)
                acc_a1a = _fast_logaddexp_f64(acc_a1a, term_a1a)

        if "R0_Mismatched_3RS_24p0" in active_set:
            results["R0_Mismatched_3RS_24p0"] = finalize_posterior(lp_prior + acc_r0)
        if "A1a_Marginalized_3RS_24p0" in active_set:
            results["A1a_Marginalized_3RS_24p0"] = finalize_posterior(float(lock_cfg["lambda_a1a"]) * lp_prior + acc_a1a)

    # --- 2 & 6: R1 (Mismatched 2-RS+Vis 16+8) & A1b (Confusion-Marginalized 2-RS+Vis 16p8) ---
    x_16d = cm.CB_DUAL16[vocab.z2[tx_hard]]
    x_8v = vis_branch.encode_global_visual(feat384, 8, 8.0)
    if {"R1_Mismatched_2RS_Vis_16p8", "A1b_Marginalized_2RS_Vis_16p8"} & active_set:
        x_16p8 = np.concatenate([x_16d, x_8v], axis=1)
        energy_errs["R1_Mismatched_2RS_Vis_16p8"] = cm.assert_exact_frame_budget(x_16p8, "R1")
        energy_errs["A1b_Marginalized_2RS_Vis_16p8"] = energy_errs["R1_Mismatched_2RS_Vis_16p8"]
        y_16p8 = cm.transmit_over_channel(x_16p8, ch)

        acc_r1 = np.full((N, vocab.N), -1e300, dtype=np.float64)
        acc_a1b = np.full((N, vocab.N), -1e300, dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            ll_z2 = digital_codebook_likelihood(y_16p8[:, :16], obs_all[:, :16], cm.CB_DUAL16, hg, sigma)  # (N, 256)
            ell_v8 = vis_branch.decode_global_visual_prior_free_ell(
                y_16p8[:, 16:], obs_all[:, 16:], hg, sigma, 8.0, log_sl_m, log_ln_m
            )
            if "R1_Mismatched_2RS_Vis_16p8" in active_set:
                acc_r1 = _fast_logaddexp_f64(acc_r1, log_h_w[:, g:g + 1] + bet * ell_v8 + ll_z2[:, vocab.z2])
            if "A1b_Marginalized_2RS_Vis_16p8" in active_set:
                mx2 = np.max(ll_z2, axis=1, keepdims=True)
                marg2 = k2_kernel.marginalize_digital_likelihood(np.exp(ll_z2 - mx2))
                acc_a1b = _fast_logaddexp_f64(acc_a1b, log_h_w[:, g:g + 1] + bet * ell_v8 + gam * (np.log(marg2) + mx2))

        if "R1_Mismatched_2RS_Vis_16p8" in active_set:
            results["R1_Mismatched_2RS_Vis_16p8"] = finalize_posterior(lam * lp_prior + acc_r1)
        if "A1b_Marginalized_2RS_Vis_16p8" in active_set:
            results["A1b_Marginalized_2RS_Vis_16p8"] = finalize_posterior(lam * lp_prior + acc_a1b)

    # --- 3: R2 (Direct 24-Bit Random Codebook on Full Hard Guess + Confusion Epsilon Marginalization) ---
    if "R2_DirectRandomCode_24p0" in active_set:
        x_dir24 = vocab.direct_cb24[tx_hard]
        energy_errs["R2_DirectRandomCode_24p0"] = cm.assert_exact_frame_budget(x_dir24, "R2")
        y_dir24 = cm.transmit_over_channel(x_dir24, ch)
        eps_src = float(lock_cfg["eps_direct_src"])
        acc_r2 = np.full((N, vocab.N), -1e300, dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            obs_f = obs_all.astype(np.float64)
            yo = y_dir24 * obs_f
            ysq = np.sum(yo ** 2, axis=1, keepdims=True)
            n_obs = np.sum(obs_f, axis=1, keepdims=True)
            ll_dir = -(ysq - 2.0 * hg[:, None] * (yo @ vocab.direct_cb24.T) + (hg[:, None] ** 2) * n_obs) / (2.0 * (sigma ** 2))
            mx_d = np.max(ll_dir, axis=1, keepdims=True)
            exp_d = np.exp(ll_dir - mx_d)
            mean_exp = np.mean(exp_d, axis=1, keepdims=True)
            soft_d = np.log(np.maximum((1.0 - eps_src) * exp_d + eps_src * mean_exp, 1e-300)) + mx_d
            acc_r2 = _fast_logaddexp_f64(acc_r2, log_h_w[:, g:g + 1] + float(lock_cfg["gamma_a1a"]) * soft_d)
        results["R2_DirectRandomCode_24p0"] = finalize_posterior(float(lock_cfg["lambda_a1a"]) * lp_prior + acc_r2)

    # --- 4: R3 (Pure 24-D Visual Latent 0+24) ---
    if "R3_PureVisual_0p24" in active_set:
        x_24v = vis_branch.encode_global_visual(feat384, 24, 24.0)
        energy_errs["R3_PureVisual_0p24"] = cm.assert_exact_frame_budget(x_24v, "R3")
        y_24v = cm.transmit_over_channel(x_24v, ch)
        acc_r3 = np.full((N, vocab.N), -1e300, dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            ell_v24 = vis_branch.decode_global_visual_prior_free_ell(
                y_24v, obs_all, hg, sigma, 24.0, log_sl_m, log_ln_m
            )
            acc_r3 = _fast_logaddexp_f64(acc_r3, log_h_w[:, g:g + 1] + float(lock_cfg["beta_vis24"]) * ell_v24)
        results["R3_PureVisual_0p24"] = finalize_posterior(lam * lp_prior + acc_r3)

    # --- 7: A2 (InferCom Quantized Confidence Bypass — locked budget split & summary stat) ---
    if "A2_InferCom_ConfBypass_24" in active_set:
        a2_cfg = lock_cfg["a2_locked_spec"]  # type: ignore[assignment]
        d_dim = int(a2_cfg["d_dim"])
        v_dim = int(a2_cfg["v_dim"])
        q_dim = int(a2_cfg["q_dim"])
        assert d_dim + v_dim + q_dim == 24
        u_vec = sv["u_log_margin"] if str(a2_cfg["u_type"]) == "log_margin" else sv["u_top1_p"]
        q_taus = np.array(a2_cfg["quant_thresholds"], dtype=np.float64)
        q_bins = np.digitize(u_vec, q_taus).astype(np.int32)

        b0_q = 1.0 - 2.0 * ((q_bins >> 0) & 1).astype(np.float64)
        b1_q = 1.0 - 2.0 * ((q_bins >> 1) & 1).astype(np.float64)
        if q_dim == 2:
            x_q = np.stack([b0_q, b1_q], axis=1)
            cb_q = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
        else:
            x_q = np.stack([b0_q, b1_q, b0_q, b1_q], axis=1)
            cb_q = np.array([[1, 1, 1, 1], [-1, 1, -1, 1], [1, -1, 1, -1], [-1, -1, -1, -1]], dtype=np.float64)

        if d_dim == 16:
            cb_d_a2 = cm.CB_DUAL16
        elif d_dim == 14:
            cb_d_a2 = cm.norm_energy(cm.CB_DUAL16[:, cm.PUNCT14_IDX], 14.0)
        else:
            cb_d_a2 = cm.norm_energy(cm.CB_DUAL16[:, cm.PUNCT12_IDX], 12.0)

        x_d_a2 = cb_d_a2[vocab.z2[tx_hard]]
        x_v_a2 = vis_branch.encode_global_visual(feat384, v_dim, float(v_dim))
        x_a2 = np.concatenate([x_d_a2, x_v_a2, x_q], axis=1)
        energy_errs["A2_InferCom_ConfBypass_24"] = cm.assert_exact_frame_budget(x_a2, "A2")
        y_a2 = cm.transmit_over_channel(x_a2, ch)

        gam_by_q = np.array(a2_cfg["gamma_by_qbin"], dtype=np.float64)
        acc_a2 = np.full((N, vocab.N), -1e300, dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            ll_q = digital_codebook_likelihood(y_a2[:, 24 - q_dim:], obs_all[:, 24 - q_dim:], cb_q, hg, sigma)
            pq_rx = np.exp(ll_q - logsumexp(ll_q, axis=1, keepdims=True))
            gam_dyn = pq_rx @ gam_by_q

            ll_d2 = digital_codebook_likelihood(y_a2[:, :d_dim], obs_all[:, :d_dim], cb_d_a2, hg, sigma)
            mx_a2 = np.max(ll_d2, axis=1, keepdims=True)
            marg_a2 = k2_kernel.marginalize_digital_likelihood(np.exp(ll_d2 - mx_a2))
            ell_va2 = vis_branch.decode_global_visual_prior_free_ell(
                y_a2[:, d_dim:d_dim + v_dim], obs_all[:, d_dim:d_dim + v_dim], hg, sigma, float(v_dim), log_sl_m, log_ln_m
            )
            acc_a2 = _fast_logaddexp_f64(
                acc_a2,
                log_h_w[:, g:g + 1] + bet * ell_va2 + gam_dyn[:, None] * (np.log(marg_a2) + mx_a2),
            )
        results["A2_InferCom_ConfBypass_24"] = finalize_posterior(lam * lp_prior + acc_a2)

    # --- 8: A3 (Direct Soft-Syndrome Posterior Expectation 16+8, Stage-3 Sec 4.5) ---
    top5_idx = sv["top5_idx"]
    if "A3_SoftSyndrome_Expectation_16p8" in active_set:
        tau_a3 = float(lock_cfg["tau_a3_soft_syndrome"])
        top5_ell = sv["top5_ell"] / tau_a3
        w5 = np.exp(top5_ell - logsumexp(top5_ell, axis=1, keepdims=True))
        soft_c16 = np.zeros((N, 16), dtype=np.float64)
        for k_i in range(5):
            soft_c16 += w5[:, k_i:k_i + 1] * cm.CB_DUAL16[vocab.z2[top5_idx[:, k_i]]]
        x_a3 = np.concatenate([cm.norm_energy(soft_c16, 16.0), x_8v], axis=1)
        energy_errs["A3_SoftSyndrome_Expectation_16p8"] = cm.assert_exact_frame_budget(x_a3, "A3")
        y_a3 = cm.transmit_over_channel(x_a3, ch)

        gam_a3 = float(lock_cfg["gamma_a3_soft"])
        acc_a3 = np.full((N, vocab.N), -1e300, dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            ll_z2_a3 = digital_codebook_likelihood(y_a3[:, :16], obs_all[:, :16], cm.CB_DUAL16, hg, sigma)
            mx3 = np.max(ll_z2_a3, axis=1, keepdims=True)
            marg3_s = k2_kernel.marginalize_digital_likelihood(np.exp(ll_z2_a3 - mx3))
            ell_v8_a3 = vis_branch.decode_global_visual_prior_free_ell(
                y_a3[:, 16:], obs_all[:, 16:], hg, sigma, 8.0, log_sl_m, log_ln_m
            )
            acc_a3 = _fast_logaddexp_f64(acc_a3, log_h_w[:, g:g + 1] + bet * ell_v8_a3 + gam_a3 * (np.log(marg3_s) + mx3))
        results["A3_SoftSyndrome_Expectation_16p8"] = finalize_posterior(lam * lp_prior + acc_a3)

    # --- 9: A4 (Billed 2-Symbol Distance-12 Mode Switch: x_0 = x_12 = (-1)^m, Stage-3 Sec 4.6) ---
    x_v6 = vis_branch.encode_global_visual(feat384, 6, 6.0)
    if "A4_BilledModeSwitch_2H_24" in active_set:
        tau_mode = float(lock_cfg["tau_a4_mode"])
        m_tx = (sv["u_top1_p"] < tau_mode).astype(np.int32)
        x_v22 = vis_branch.encode_global_visual(feat384, 22, 22.0)

        x_a4 = np.zeros((N, 24), dtype=np.float64)
        payload_idx22 = np.array([i for i in range(24) if i not in (0, 12)], dtype=np.int32)
        m0 = m_tx == 0
        m1 = m_tx == 1
        x_a4[m0, 0] = 1.0
        x_a4[m0, 12] = 1.0
        if np.any(m0):
            x_a4[np.ix_(m0, payload_idx22)] = np.concatenate([x_16d[m0], x_v6[m0]], axis=1)
        x_a4[m1, 0] = -1.0
        x_a4[m1, 12] = -1.0
        if np.any(m1):
            x_a4[np.ix_(m1, payload_idx22)] = x_v22[m1]
        energy_errs["A4_BilledModeSwitch_2H_24"] = cm.assert_exact_frame_budget(x_a4, "A4")
        y_a4 = cm.transmit_over_channel(x_a4, ch)

        cb_hdr = np.array([[1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)
        y_hdr = y_a4[:, [0, 12]]
        obs_hdr = obs_all[:, [0, 12]]
        y_pay = y_a4[:, payload_idx22]
        obs_pay = obs_all[:, payload_idx22]

        q_mix = np.zeros((N, vocab.N), dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            w_g = np.exp(log_h_w[:, g:g + 1])
            ll_hdr = digital_codebook_likelihood(y_hdr, obs_hdr, cb_hdr, hg, sigma)
            p_hdr = np.exp(ll_hdr - logsumexp(ll_hdr, axis=1, keepdims=True))

            ll_d_m0 = digital_codebook_likelihood(y_pay[:, :16], obs_pay[:, :16], cm.CB_DUAL16, hg, sigma)
            mx_m0 = np.max(ll_d_m0, axis=1, keepdims=True)
            marg_m0 = k2_kernel.marginalize_digital_likelihood(np.exp(ll_d_m0 - mx_m0))
            ell_v6_m0 = vis_branch.decode_global_visual_prior_free_ell(
                y_pay[:, 16:], obs_pay[:, 16:], hg, sigma, 6.0, log_sl_m, log_ln_m
            )
            q_br0 = torch.softmax(torch.from_numpy(lam * lp_prior + bet * ell_v6_m0 + gam * (np.log(marg_m0) + mx_m0)), dim=1).numpy()

            ell_v22_m1 = vis_branch.decode_global_visual_prior_free_ell(
                y_pay, obs_pay, hg, sigma, 22.0, log_sl_m, log_ln_m
            )
            q_br1 = torch.softmax(torch.from_numpy(lam * lp_prior + float(lock_cfg["beta_vis24"]) * ell_v22_m1), dim=1).numpy()

            q_mix += w_g * (p_hdr[:, 0:1] * q_br0 + p_hdr[:, 1:2] * q_br1)
        q_mix /= np.sum(q_mix, axis=1, keepdims=True)
        pred_a4 = np.argmax(q_mix, axis=1).astype(np.int32)
        results["A4_BilledModeSwitch_2H_24"] = {
            "pred_idx": pred_a4,
            "q_max": q_mix[np.arange(N), pred_a4],
            "q_true": q_mix[np.arange(N), true_idx],
        }

    # --- 10: P1 (Proposed Instance Top-2 Punctured Soft-Quotient 12D + 6V Global + 6V Ambiguous-Slot Local Slice) ---
    if "P1_Top2SoftQuotient_LocalVis_24" in active_set:
        tau_p1 = float(lock_cfg["tau_p1_pair"])
        eta_loc = float(lock_cfg["eta_p1_local"])
        cb12 = cm.norm_energy(cm.CB_DUAL16[:, cm.PUNCT12_IDX], 12.0)
        top2_idx = top5_idx[:, :2]
        top2_ell = sv["top5_ell"][:, :2] / tau_p1
        w2 = np.exp(top2_ell - logsumexp(top2_ell, axis=1, keepdims=True))
        soft_p12 = w2[:, 0:1] * cb12[vocab.z2[top2_idx[:, 0]]] + w2[:, 1:2] * cb12[vocab.z2[top2_idx[:, 1]]]
        x_p12 = cm.norm_energy(soft_p12, 12.0)
        x_p1 = np.zeros((N, 24), dtype=np.float64)
        p12_pos = np.arange(0, 24, 2, dtype=np.int32)
        vg6_pos = np.arange(1, 24, 4, dtype=np.int32)
        vl6_pos = np.arange(3, 24, 4, dtype=np.int32)
        x_p1[:, p12_pos] = x_p12
        x_p1[:, vg6_pos] = x_v6
        x_p1[:, vl6_pos] = sv["loc6"]
        energy_errs["P1_Top2SoftQuotient_LocalVis_24"] = cm.assert_exact_frame_budget(x_p1, "P1")
        y_p1 = cm.transmit_over_channel(x_p1, ch)

        gam_p1 = float(lock_cfg["gamma_p1_soft12"])
        acc_p1 = np.full((N, vocab.N), -1e300, dtype=np.float64)
        for g in range(h_grid.shape[1]):
            hg = h_grid[:, g]
            ll_d12 = digital_codebook_likelihood(y_p1[:, p12_pos], obs_all[:, p12_pos], cb12, hg, sigma)
            mx_p1 = np.max(ll_d12, axis=1, keepdims=True)
            marg_p1 = k2_kernel.marginalize_digital_likelihood(np.exp(ll_d12 - mx_p1))
            ell_vg6 = vis_branch.decode_global_visual_prior_free_ell(
                y_p1[:, vg6_pos], obs_all[:, vg6_pos], hg, sigma, 6.0, log_sl_m, log_ln_m
            )
            ell_vl6 = vis_branch.decode_ambiguous_slot_local6_ell(
                y_p1[:, vl6_pos], obs_all[:, vl6_pos], hg, sigma
            )
            acc_p1 = _fast_logaddexp_f64(
                acc_p1,
                log_h_w[:, g:g + 1] + bet * ell_vg6 + eta_loc * ell_vl6 + gam_p1 * (np.log(marg_p1) + mx_p1),
            )
        results["P1_Top2SoftQuotient_LocalVis_24"] = finalize_posterior(lam * lp_prior + acc_p1)

    return results, energy_errs


def summarize_arm_metrics(
    arm_out: Dict[str, np.ndarray],
    sv: Dict[str, np.ndarray],
    split_d: Dict[str, np.ndarray],
    vocab: cm.MultiDigitVocab,
) -> Dict[str, float]:
    N = len(split_d["true_str"])
    true_idx = np.array([vocab.str_to_idx[str(s)] for s in split_d["true_str"].tolist()], dtype=np.int32)
    pred = arm_out["pred_idx"]
    q_max = arm_out["q_max"]
    q_true = arm_out["q_true"]
    tx_hard = sv["tx_hard"]

    em_vec = (pred == true_idx).astype(np.float64)
    tx_err = tx_hard != true_idx
    in_top5 = np.any(sv["top5_idx"] == true_idx[:, None], axis=1)
    nat_rec = tx_err & in_top5

    conf_m = split_d["conflict_mask"] > 0.5
    ts_m = split_d["tax_serv_mask"] > 0.5

    # Suffix accuracy
    suf_ok = float(np.mean(vocab.suffix3[pred] == vocab.suffix3[true_idx])) * 100.0
    nll = float(-np.mean(np.log(np.maximum(q_true, 1e-15))))

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_i in range(10):
        if b_i < 9:
            bm = (q_max >= bins[b_i]) & (q_max < bins[b_i + 1])
        else:
            bm = (q_max >= bins[b_i]) & (q_max <= 1.000001)
        if np.any(bm):
            ece += (float(np.sum(bm)) / float(N)) * abs(float(np.mean(em_vec[bm])) - float(np.mean(q_max[bm])))

    # CRR & CRR_new for BOTH G_500 and G_1000 (Stage-3 Sec 3.3 & 4.7)
    g500_t = vocab.mod500[true_idx] == 1
    g500_tx = vocab.mod500[tx_hard] == 1
    g500_rx = vocab.mod500[pred] == 1
    nr500_t = ~g500_t
    nr500_both = (~g500_t) & (~g500_tx)
    crr500 = 100.0 * float(np.mean(g500_rx[nr500_t])) if np.any(nr500_t) else 0.0
    crr500_new = 100.0 * float(np.mean(g500_rx[nr500_both])) if np.any(nr500_both) else 0.0

    g1000_t = vocab.mod1000[true_idx] == 1
    g1000_tx = vocab.mod1000[tx_hard] == 1
    g1000_rx = vocab.mod1000[pred] == 1
    nr1000_t = ~g1000_t
    nr1000_both = (~g1000_t) & (~g1000_tx)
    crr1000 = 100.0 * float(np.mean(g1000_rx[nr1000_t])) if np.any(nr1000_t) else 0.0
    crr1000_new = 100.0 * float(np.mean(g1000_rx[nr1000_both])) if np.any(nr1000_both) else 0.0

    # Lock_0.99 = P(T_hat_rx == T_hat_tx != T and q_max >= 0.99 | T_hat_tx != T)
    lock_mask = (pred == tx_hard) & tx_err & (q_max >= 0.99)
    lock99 = 100.0 * float(np.sum(lock_mask) / max(int(np.sum(tx_err)), 1))

    return {
        "overall_em_pct": 100.0 * float(np.mean(em_vec)),
        "conflict_em_pct": 100.0 * float(np.mean(em_vec[conf_m])) if np.any(conf_m) else 0.0,
        "tax_or_rare_em_pct": 100.0 * float(np.mean(em_vec[ts_m])) if np.any(ts_m) else 0.0,
        "source_err_rescue_pct": 100.0 * float(np.mean(em_vec[tx_err])) if np.any(tx_err) else 0.0,
        "source_top5_rec_rescue_pct": 100.0 * float(np.mean(em_vec[nat_rec])) if np.any(nat_rec) else 0.0,
        "suffix_acc_pct": suf_ok,
        "nll_nats": nll,
        "ece_pct": 100.0 * ece,
        "CRR_G500_pct": crr500,
        "CRR_new_G500_pct": crr500_new,
        "CRR_G1000_pct": crr1000,
        "CRR_new_G1000_pct": crr1000_new,
        "Lock_0p99_given_tx_err_pct": lock99,
        "n_items": int(N),
        "n_tx_err": int(np.sum(tx_err)),
        "n_nat_rec": int(np.sum(nat_rec)),
        "n_nonround_G500_both": int(np.sum(nr500_both)),
    }


def run_visual_free_shortcut_audit(
    split_d: Dict[str, np.ndarray],
    model: cm.MultiSlotDigitNet,
    priors: Dict[str, object],
    vocab: cm.MultiDigitVocab,
    seed: int,
    return_item_preds: bool = False,
) -> Dict[str, object]:
    """Run Stage-3 Section 3.4 visual-free metadata probes & negative pixel controls."""
    true_idx = np.array([vocab.str_to_idx[str(s)] for s in split_d["true_str"].tolist()], dtype=np.int32)
    N = len(true_idx)

    # P0: Unconditioned marginal prior MAP
    p0_pred = int(np.argmax(priors["log_p0"]))  # type: ignore[arg-type]
    em_p0 = 100.0 * float(np.mean(true_idx == p0_pred))
    suf_p0 = 100.0 * float(np.mean(vocab.suffix3[true_idx] == vocab.suffix3[p0_pred]))

    # P1: Oracle length P(t | L) [offline diagnostic only!]
    lb = split_d["true_len"] - vocab.min_L
    p1_preds = np.argmax(priors["log_p1_by_L"][lb], axis=1)  # type: ignore[index]
    em_p1 = 100.0 * float(np.mean(true_idx == p1_preds))

    # P2: Aspect-only length prediction P(L | bin(a)) -> P(t | L_hat)
    ab = np.digitize(split_d["aspect_wh"], priors["aspect_quantiles"]).astype(np.int32)  # type: ignore[arg-type]
    l_from_a = np.argmax(priors["p_L_given_abin"][ab], axis=1)  # type: ignore[index]
    p2_preds = np.argmax(priors["log_p1_by_L"][l_from_a], axis=1)  # type: ignore[index]
    em_p2_aspect_only = 100.0 * float(np.mean(true_idx == p2_preds))
    len_acc_aspect_only = 100.0 * float(np.mean(lb == l_from_a))

    # P3: Oracle (L, field F) prior MAP [offline diagnostic only!]
    log_p3_map: Dict[str, np.ndarray] = priors["log_p3_by_cat"]  # type: ignore[assignment]
    p3_preds = np.zeros(N, dtype=np.int32)
    for i, (c_nm, l_i) in enumerate(zip(split_d["cat_name"].tolist(), lb.tolist())):
        lp_c = log_p3_map.get(str(c_nm), priors["log_p0"]).copy()  # type: ignore[arg-type]
        lp_c[vocab.len_bin != int(l_i)] = -1e30
        p3_preds[i] = int(np.argmax(lp_c))
    em_p3 = 100.0 * float(np.mean(true_idx == p3_preds))

    # Negative Control 1: Blank canvas (preserve median background intensity, zero digit texture)
    med_bg = np.median(split_d["imgs_u8"], axis=(1, 2), keepdims=True).astype(np.uint8)
    blank_imgs = np.broadcast_to(med_bg, split_d["imgs_u8"].shape).copy()
    sl_b, ln_b, _ = cm.infer_recognizer(model, blank_imgs)
    pred_blank = np.argmax(vocab.score_strings_from_slot_logprobs(sl_b, ln_b), axis=1)
    em_blank = 100.0 * float(np.mean(pred_blank == true_idx))

    # Negative Control 2: Permute images within same (L, category) stratum
    rng = np.random.default_rng(seed)
    shuf_imgs = split_d["imgs_u8"].copy()
    strata: Dict[Tuple[int, str], List[int]] = {}
    for idx, (li, ci) in enumerate(zip(lb.tolist(), split_d["cat_name"].tolist())):
        strata.setdefault((int(li), str(ci)), []).append(idx)
    for idxs in strata.values():
        if len(idxs) > 1:
            perm_i = idxs.copy()
            rng.shuffle(perm_i)
            shuf_imgs[idxs] = split_d["imgs_u8"][perm_i]
    sl_s, ln_s, _ = cm.infer_recognizer(model, shuf_imgs)
    pred_shuf = np.argmax(vocab.score_strings_from_slot_logprobs(sl_s, ln_s), axis=1)
    em_shuf = 100.0 * float(np.mean(pred_shuf == true_idx))

    # Source clean recognition on natural aspect-preserving vs width-equalized crops
    sl_n, ln_n, _ = cm.infer_recognizer(model, split_d["imgs_u8"])
    ell_n = vocab.score_strings_from_slot_logprobs(sl_n, ln_n)
    pred_nat = np.argmax(ell_n, axis=1)
    top5_nat = np.argpartition(ell_n, -5, axis=1)[:, -5:]
    em_nat_src = 100.0 * float(np.mean(pred_nat == true_idx))
    top5_nat_cov = 100.0 * float(np.mean(np.any(top5_nat == true_idx[:, None], axis=1)))

    out_audit: Dict[str, object] = {
        "offline_oracle_metadata_shortcut_probe_only": True,
        "P0_marginal_prior_em_pct": em_p0,
        "P0_marginal_prior_suffix_acc_pct": suf_p0,
        "P1_oracle_length_prior_em_pct": em_p1,
        "P2_aspect_ratio_only_len_acc_pct": len_acc_aspect_only,
        "P2_aspect_ratio_only_em_pct": em_p2_aspect_only,
        "P3_oracle_length_and_field_prior_em_pct": em_p3,
        "neg_ctrl_blank_canvas_em_pct": em_blank,
        "neg_ctrl_within_stratum_shuffled_image_em_pct": em_shuf,
        "natural_source_recognizer_top1_em_pct": em_nat_src,
        "natural_source_recognizer_top5_coverage_pct": top5_nat_cov,
    }
    if return_item_preds:
        out_audit["_item_preds"] = {
            "p0_pred_str": [vocab.strings[p0_pred]] * N,
            "p1_len_pred_str": [vocab.strings[int(x)] for x in p1_preds.tolist()],
            "p2_aspect_len": [int(x + vocab.min_L) for x in l_from_a.tolist()],
            "p2_aspect_pred_str": [vocab.strings[int(x)] for x in p2_preds.tolist()],
            "p3_len_field_pred_str": [vocab.strings[int(x)] for x in p3_preds.tolist()],
            "neg_blank_pred_str": [vocab.strings[int(x)] for x in pred_blank.tolist()],
            "neg_shuf_pred_str": [vocab.strings[int(x)] for x in pred_shuf.tolist()],
        }
    return out_audit


def calibrate_dataset_phase_a(
    ds_tag: str,
    fit_d: Dict[str, np.ndarray],
    cal_d: Dict[str, np.ndarray],
    vocab: cm.MultiDigitVocab,
    epochs_main: int,
    epochs_oof: int,
    seed_base: int,
) -> Dict[str, object]:
    """Fit models strictly on dev_fit and select all hyperparameters & locked assassin strictly on dev_cal."""
    priors = cm.build_structured_priors(fit_d["true_str"], fit_d["cat_name"], fit_d["aspect_wh"], vocab)
    oof = run_5fold_cluster_oof_predictions(fit_d, vocab, epochs_oof=epochs_oof, seed_base=seed_base)

    # Train main frozen recognizer on dev_fit (natural + moderate degraded copies so both clean & degraded crops decode well)
    x_tr_main = np.concatenate([fit_d["imgs_u8"], oof["imgs_deg_fit"]], axis=0)
    y_tr_main = np.concatenate([fit_d["true_str"], fit_d["true_str"]], axis=0)
    model = cm.train_multislot_recognizer(x_tr_main, y_tr_main, vocab, epochs=epochs_main, seed=seed_base + 500)

    # Train dedicated width-equalized recognizer on dev_fit for zero-aspect-shortcut verification!
    imgs_eq_deg = cm.apply_controlled_degradation(fit_d["imgs_width_eq_u8"], 0.15, 0.06, seed_base + 511)
    model_eq = cm.train_multislot_recognizer(
        np.concatenate([fit_d["imgs_width_eq_u8"], imgs_eq_deg], axis=0),
        y_tr_main,
        vocab,
        epochs=epochs_main,
        seed=seed_base + 520,
    )

    _, _, feat_fit = cm.infer_recognizer(model, fit_d["imgs_u8"])
    vis_branch = cm.VisualLatentBranch(feat_fit, fit_d["imgs_u8"], model, vocab)
    vis_branch.fit_local_slot_refiners(fit_d["imgs_u8"], fit_d["true_str"])

    _, _, feat_fit_eq = cm.infer_recognizer(model_eq, fit_d["imgs_width_eq_u8"])
    vis_branch_eq = cm.VisualLatentBranch(feat_fit_eq, fit_d["imgs_width_eq_u8"], model_eq, vocab)
    vis_branch_eq.fit_local_slot_refiners(fit_d["imgs_width_eq_u8"], fit_d["true_str"])

    # Combine natural + moderate degraded OOF transitions so K_r covers both clean and ambiguous source errors
    oof_t_all = np.concatenate([oof["true_idx"], oof["true_idx"]], axis=0)
    oof_p_all = np.concatenate([oof["oof_tx_nat"], oof["oof_tx_deg"]], axis=0)

    # Evaluate calibration grid strictly on dev_cal (5.0 dB paired channel, natural + moderate degraded mix)
    ch_cal = cm.sample_paired_channel(len(cal_d["true_str"]), cm.PRIMARY_SNR_DB, seed=seed_base + 777)
    sv_cal_nat = extract_sender_views(model, vis_branch, cal_d["imgs_u8"], vocab)
    cal_deg_imgs = cm.apply_controlled_degradation(cal_d["imgs_u8"], 0.15, 0.06, seed=seed_base + 778)
    sv_cal_deg = extract_sender_views(model, vis_branch, cal_deg_imgs, vocab)
    true_cal_idx = np.array([vocab.str_to_idx[str(s)] for s in cal_d["true_str"].tolist()], dtype=np.int32)

    # 1. Tune (alpha, kappa) for ShrinkageConfusionKernel K_2 & K_3 on dev_cal
    best_ak = (10.0, 100.0)
    best_ak_score = -1.0
    for alpha_c in (1.0, 10.0, 100.0):
        for kappa_c in (10.0, 100.0, 1000.0):
            k2_c = cm.ShrinkageConfusionKernel(oof_t_all, oof_p_all, vocab.z2, 256, alpha_c, kappa_c)
            # Fast single-point Rayleigh median h = sqrt(ln 2) check on dev_cal
            h_med = np.full(len(true_cal_idx), math.sqrt(math.log(2.0)), dtype=np.float64)
            x16 = cm.CB_DUAL16[vocab.z2[sv_cal_nat["tx_hard"]]]
            y16 = cm.transmit_over_channel(np.concatenate([x16, np.zeros((len(true_cal_idx), 8))], axis=1), ch_cal)[:, :16]
            ll2 = digital_codebook_likelihood(y16, ch_cal["obs_mask"][:, :16], cm.CB_DUAL16, h_med, float(ch_cal["sigma"]))
            mx = np.max(ll2, axis=1, keepdims=True)
            m2 = k2_c.marginalize_digital_likelihood(np.exp(ll2 - mx))
            post = priors["log_p0"][None, :] + np.log(m2) + mx  # type: ignore[index]
            sc = float(np.mean(np.argmax(post, axis=1) == true_cal_idx))
            if sc > best_ak_score:
                best_ak_score = sc
                best_ak = (alpha_c, kappa_c)

    k2_locked = cm.ShrinkageConfusionKernel(oof_t_all, oof_p_all, vocab.z2, 256, best_ak[0], best_ak[1])
    k3_locked = cm.ShrinkageConfusionKernel(oof_t_all, oof_p_all, vocab.z3, 4096, best_ak[0], best_ak[1])

    # 2. Tune (lambda, beta, gamma) for A1b on dev_cal
    best_lbg = (0.5, 1.0, 1.0)
    best_lbg_sc = -1.0
    h_med = np.full(len(true_cal_idx), math.sqrt(math.log(2.0)), dtype=np.float64)
    x_16p8_cal = np.concatenate([cm.CB_DUAL16[vocab.z2[sv_cal_nat["tx_hard"]]], vis_branch.encode_global_visual(sv_cal_nat["feat384"], 8, 8.0)], axis=1)
    y_16p8_cal = cm.transmit_over_channel(x_16p8_cal, ch_cal)
    ll2_cal = digital_codebook_likelihood(y_16p8_cal[:, :16], ch_cal["obs_mask"][:, :16], cm.CB_DUAL16, h_med, float(ch_cal["sigma"]))
    mx2_c = np.max(ll2_cal, axis=1, keepdims=True)
    lg_m2_c = np.log(k2_locked.marginalize_digital_likelihood(np.exp(ll2_cal - mx2_c))) + mx2_c
    ell_v8_c = vis_branch.decode_global_visual_prior_free_ell(
        y_16p8_cal[:, 16:], ch_cal["obs_mask"][:, 16:], h_med, float(ch_cal["sigma"]), 8.0,
        priors["log_slot_marginal"], priors["log_len_marginal"],  # type: ignore[arg-type]
    )
    for lam_c in (0.25, 0.50, 1.00):
        for bet_c in (0.50, 1.00, 1.50):
            for gam_c in (0.50, 1.00, 1.50):
                sc = float(np.mean(np.argmax(lam_c * priors["log_p0"][None, :] + bet_c * ell_v8_c + gam_c * lg_m2_c, axis=1) == true_cal_idx))  # type: ignore[index]
                if sc > best_lbg_sc:
                    best_lbg_sc = sc
                    best_lbg = (lam_c, bet_c, gam_c)

    # 3. Screen all 4 Stage-3 budget splits for A2 InferCom confidence bypass on dev_cal
    q_taus_p1 = np.quantile(oof["oof_top1_p"], [0.25, 0.50, 0.75]).tolist()
    q_taus_lm = np.quantile(oof["oof_log_margin"], [0.25, 0.50, 0.75]).tolist()
    a2_candidates: List[Dict[str, object]] = []
    for d_dim, v_dim, q_dim in ((16, 6, 2), (16, 4, 4), (14, 8, 2), (12, 8, 4)):
        for u_type, qt in (("top1_p", q_taus_p1), ("log_margin", q_taus_lm)):
            a2_candidates.append({
                "d_dim": d_dim,
                "v_dim": v_dim,
                "q_dim": q_dim,
                "u_type": u_type,
                "quant_thresholds": qt,
                "gamma_by_qbin": [0.30 * best_lbg[2], 0.65 * best_lbg[2], 0.95 * best_lbg[2], 1.25 * best_lbg[2]],
            })

    base_lock: Dict[str, object] = {
        "alpha_shrink": best_ak[0],
        "kappa_shrink": best_ak[1],
        "lambda_prior": best_lbg[0],
        "beta_vis": best_lbg[1],
        "gamma_dig": best_lbg[2],
        "lambda_a1a": best_lbg[0],
        "gamma_a1a": best_lbg[2],
        "beta_vis24": best_lbg[1] * 1.15,
        "eps_direct_src": float(np.clip(np.mean(oof["oof_tx_nat"] != oof["true_idx"]), 0.05, 0.60)),
        "a2_locked_spec": a2_candidates[0],
        "tau_a3_soft_syndrome": 1.0,
        "gamma_a3_soft": best_lbg[2],
        "tau_a4_mode": float(np.quantile(oof["oof_top1_p"], 0.30)),
        "tau_p1_pair": 1.0,
        "eta_p1_local": 0.65,
        "gamma_p1_soft12": best_lbg[2],
    }

    # Evaluate A2 candidates on dev_cal (average of natural & degraded EM so A2 is tuned fairly for source ambiguity!)
    best_a2 = a2_candidates[0]
    best_a2_em = -1.0
    a2_grid_log: List[Dict[str, object]] = []
    for cand in a2_candidates:
        tmp_cfg = {**base_lock, "a2_locked_spec": cand}
        r_n, _ = evaluate_all_10_arms_on_split(sv_cal_nat, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("A2_InferCom_ConfBypass_24",))  # type: ignore[arg-type]
        r_d, _ = evaluate_all_10_arms_on_split(sv_cal_deg, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("A2_InferCom_ConfBypass_24",))  # type: ignore[arg-type]
        em_n = 100.0 * float(np.mean(r_n["A2_InferCom_ConfBypass_24"]["pred_idx"] == true_cal_idx))
        em_d = 100.0 * float(np.mean(r_d["A2_InferCom_ConfBypass_24"]["pred_idx"] == true_cal_idx))
        sc = 0.5 * (em_n + em_d)
        a2_grid_log.append({
            "spec": f"{cand['d_dim']}+{cand['v_dim']}+{cand['q_dim']}_{cand['u_type']}",
            "dev_cal_nat_em_pct": round(em_n, 4),
            "dev_cal_deg_em_pct": round(em_d, 4),
            "dev_cal_mean_em_pct": round(sc, 4),
        })
        if sc > best_a2_em:
            best_a2_em = sc
            best_a2 = cand
    base_lock["a2_locked_spec"] = best_a2
    base_lock["a2_dev_cal_grid"] = a2_grid_log

    # Tune tau_a3, tau_a4, and (tau_p1, eta_p1_local) on dev_cal
    best_tau_a3, best_sc_a3 = 1.0, -1.0
    for tau_c in (0.6, 1.0, 1.6):
        tmp_cfg = {**base_lock, "tau_a3_soft_syndrome": tau_c}
        r_n, _ = evaluate_all_10_arms_on_split(sv_cal_nat, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("A3_SoftSyndrome_Expectation_16p8",))  # type: ignore[arg-type]
        r_d, _ = evaluate_all_10_arms_on_split(sv_cal_deg, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("A3_SoftSyndrome_Expectation_16p8",))  # type: ignore[arg-type]
        sc = 0.5 * float(np.mean(r_n["A3_SoftSyndrome_Expectation_16p8"]["pred_idx"] == true_cal_idx) + np.mean(r_d["A3_SoftSyndrome_Expectation_16p8"]["pred_idx"] == true_cal_idx))
        if sc > best_sc_a3:
            best_sc_a3, best_tau_a3 = sc, tau_c
    base_lock["tau_a3_soft_syndrome"] = best_tau_a3

    best_tau_a4, best_sc_a4 = float(base_lock["tau_a4_mode"]), -1.0
    for q_m in (0.15, 0.30, 0.50):
        tau_m = float(np.quantile(oof["oof_top1_p"], q_m))
        tmp_cfg = {**base_lock, "tau_a4_mode": tau_m}
        r_n, _ = evaluate_all_10_arms_on_split(sv_cal_nat, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("A4_BilledModeSwitch_2H_24",))  # type: ignore[arg-type]
        r_d, _ = evaluate_all_10_arms_on_split(sv_cal_deg, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("A4_BilledModeSwitch_2H_24",))  # type: ignore[arg-type]
        sc = 0.5 * float(np.mean(r_n["A4_BilledModeSwitch_2H_24"]["pred_idx"] == true_cal_idx) + np.mean(r_d["A4_BilledModeSwitch_2H_24"]["pred_idx"] == true_cal_idx))
        if sc > best_sc_a4:
            best_sc_a4, best_tau_a4 = sc, tau_m
    base_lock["tau_a4_mode"] = best_tau_a4

    best_p1_pair, best_sc_p1 = (1.0, 0.65), -1.0
    for tau_p in (0.7, 1.2):
        for eta_l in (0.35, 0.70, 1.10):
            tmp_cfg = {**base_lock, "tau_p1_pair": tau_p, "eta_p1_local": eta_l}
            r_n, _ = evaluate_all_10_arms_on_split(sv_cal_nat, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("P1_Top2SoftQuotient_LocalVis_24",))  # type: ignore[arg-type]
            r_d, _ = evaluate_all_10_arms_on_split(sv_cal_deg, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, tmp_cfg, ch_cal, priors["log_p0"], only_arms=("P1_Top2SoftQuotient_LocalVis_24",))  # type: ignore[arg-type]
            sc = 0.5 * float(np.mean(r_n["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_cal_idx) + np.mean(r_d["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_cal_idx))
            if sc > best_sc_p1:
                best_sc_p1, best_p1_pair = sc, (tau_p, eta_l)
    base_lock["tau_p1_pair"] = best_p1_pair[0]
    base_lock["eta_p1_local"] = best_p1_pair[1]

    # Complete 5-Assassin Pre-Evaluation Calibration Ranking on dev_cal (ALL 5 Stage-3 assassins recorded explicitly!)
    cal_nat_all, _ = evaluate_all_10_arms_on_split(sv_cal_nat, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, base_lock, ch_cal, priors["log_p0"], only_arms=STAGE3_ASSASSINS)  # type: ignore[arg-type]
    cal_deg_all, _ = evaluate_all_10_arms_on_split(sv_cal_deg, cal_d["true_str"], vocab, vis_branch, priors, k2_locked, k3_locked, base_lock, ch_cal, priors["log_p0"], only_arms=STAGE3_ASSASSINS)  # type: ignore[arg-type]

    assassin_cal_scores: Dict[str, Dict[str, float]] = {}
    for ak in STAGE3_ASSASSINS:
        em_n = 100.0 * float(np.mean(cal_nat_all[ak]["pred_idx"] == true_cal_idx))
        em_d = 100.0 * float(np.mean(cal_deg_all[ak]["pred_idx"] == true_cal_idx))
        conf_m = cal_d["conflict_mask"] > 0.5
        em_conf = 100.0 * float(np.mean((cal_nat_all[ak]["pred_idx"] == true_cal_idx)[conf_m]))
        assassin_cal_scores[ak] = {
            "dev_cal_natural_overall_em_pct": round(em_n, 4),
            "dev_cal_degraded_overall_em_pct": round(em_d, 4),
            "dev_cal_natural_conflict_em_pct": round(em_conf, 4),
            "dev_cal_selection_composite_em_pct": round(0.5 * em_n + 0.5 * em_d, 4),
        }
    locked_assassin = max(
        STAGE3_ASSASSINS,
        key=lambda k: (assassin_cal_scores[k]["dev_cal_natural_overall_em_pct"], assassin_cal_scores[k]["dev_cal_selection_composite_em_pct"]),
    )
    base_lock["all_5_stage3_assassins_dev_cal_ranking"] = assassin_cal_scores
    base_lock["locked_primary_stage3_assassin"] = locked_assassin
    base_lock["recognizer_trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    base_lock["dev_cal_n_items"] = int(len(cal_d["true_str"]))
    base_lock["dev_fit_oof_natural_source_em_pct"] = round(100.0 * float(np.mean(oof["oof_tx_nat"] == oof["true_idx"])), 4)
    base_lock["dev_fit_oof_degraded_source_em_pct"] = round(100.0 * float(np.mean(oof["oof_tx_deg"] == oof["true_idx"])), 4)
    base_lock["dev_cal_shortcut_audit"] = run_visual_free_shortcut_audit(cal_d, model, priors, vocab, seed_base + 799)

    return {
        "ds_tag": ds_tag,
        "vocab": vocab,
        "priors": priors,
        "oof": oof,
        "model": model,
        "vis_branch": vis_branch,
        "model_eq": model_eq,
        "vis_branch_eq": vis_branch_eq,
        "k2_kernel": k2_locked,
        "k3_kernel": k3_locked,
        "lock": base_lock,
    }


def evaluate_dataset_phase_b(
    bundle: Dict[str, object],
    eval_d: Dict[str, np.ndarray],
    seed_eval: int,
    item_csv_path: Path,
) -> Dict[str, object]:
    """Run Phase-B evaluation across natural, graded degradation, prior sweep, SNR sweep, and width-equalized crops."""
    vocab: cm.MultiDigitVocab = bundle["vocab"]  # type: ignore[assignment]
    priors: Dict[str, object] = bundle["priors"]  # type: ignore[assignment]
    model: cm.MultiSlotDigitNet = bundle["model"]  # type: ignore[assignment]
    vis_branch: cm.VisualLatentBranch = bundle["vis_branch"]  # type: ignore[assignment]
    k2_k: cm.ShrinkageConfusionKernel = bundle["k2_kernel"]  # type: ignore[assignment]
    k3_k: cm.ShrinkageConfusionKernel = bundle["k3_kernel"]  # type: ignore[assignment]
    lock: Dict[str, object] = bundle["lock"]  # type: ignore[assignment]

    N = len(eval_d["true_str"])
    true_idx = np.array([vocab.str_to_idx[str(s)] for s in eval_d["true_str"].tolist()], dtype=np.int32)
    wb_i64 = cm.build_cluster_bootstrap_weights(eval_d["cluster_id"], cm.N_BOOT, seed_eval + 300)

    ch_main = cm.sample_paired_channel(N, cm.PRIMARY_SNR_DB, seed=seed_eval)
    sv_nat = extract_sender_views(model, vis_branch, eval_d["imgs_u8"], vocab)

    # 1. Primary Natural Camera Images (d = 0.0) under Marginal Economic Prior P_0
    arms_nat, e_errs_nat = evaluate_all_10_arms_on_split(
        sv_nat, eval_d["true_str"], vocab, vis_branch, priors, k2_k, k3_k, lock, ch_main, priors["log_p0"]  # type: ignore[arg-type]
    )
    nat_table = {ak: summarize_arm_metrics(arms_nat[ak], sv_nat, eval_d, vocab) for ak in ARM_ORDER}

    # Known-H CSI Diagnostic on Natural Images
    arms_known_h, _ = evaluate_all_10_arms_on_split(
        sv_nat, eval_d["true_str"], vocab, vis_branch, priors, k2_k, k3_k, lock, ch_main, priors["log_p0"], known_csi=True  # type: ignore[arg-type]
    )
    known_h_table = {ak: summarize_arm_metrics(arms_known_h[ak], sv_nat, eval_d, vocab)["overall_em_pct"] for ak in ARM_ORDER}

    # Field-conditioned legal prior P3(t | F) check (when C = F is pre-agreed shared context, Stage-3 Sec 3.3 & 4.7)
    log_p3_mat = np.zeros((N, vocab.N), dtype=np.float64)
    p3_dict: Dict[str, np.ndarray] = priors["log_p3_by_cat"]  # type: ignore[assignment]
    for i, c_nm in enumerate(eval_d["cat_name"].tolist()):
        log_p3_mat[i] = p3_dict.get(str(c_nm), priors["log_p0"])  # type: ignore[arg-type]
    arms_field_p3, _ = evaluate_all_10_arms_on_split(
        sv_nat, eval_d["true_str"], vocab, vis_branch, priors, k2_k, k3_k, lock, ch_main, log_p3_mat,
        only_arms=("R1_Mismatched_2RS_Vis_16p8", "A1b_Marginalized_2RS_Vis_16p8", "A3_SoftSyndrome_Expectation_16p8", "P1_Top2SoftQuotient_LocalVis_24"),
    )
    field_p3_table = {ak: summarize_arm_metrics(arms_field_p3[ak], sv_nat, eval_d, vocab) for ak in ("R1_Mismatched_2RS_Vis_16p8", "A1b_Marginalized_2RS_Vis_16p8", "A3_SoftSyndrome_Expectation_16p8", "P1_Top2SoftQuotient_LocalVis_24")}

    # Neutral prior check (d = 0.0, lambda -> neutral prior)
    arms_nat_neu, _ = evaluate_all_10_arms_on_split(
        sv_nat, eval_d["true_str"], vocab, vis_branch, priors, k2_k, k3_k, lock, ch_main, priors["log_neutral"],  # type: ignore[arg-type]
        only_arms=(str(lock["locked_primary_stage3_assassin"]), "P1_Top2SoftQuotient_LocalVis_24"),
    )

    # 2. Controlled Graded Degradation Sweep (Stage-3 Sec 4.7 Alpha-2)
    deg_grid = [
        ("nat_d0", 0.0, 0.0),
        ("occ_0p10", 0.10, 0.0),
        ("occ_0p20", 0.20, 0.0),
        ("occ_0p30", 0.30, 0.0),
        ("blur_0p05", 0.0, 0.05),
        ("blur_0p10", 0.0, 0.10),
        ("blur_0p20", 0.0, 0.20),
        ("mixed_occ0p20_blur0p08", 0.20, 0.08),
    ]
    deg_sweep_summary: Dict[str, object] = {}
    arms_deg_focus: Dict[str, Dict[str, np.ndarray]] = {}
    sv_deg_focus: Dict[str, np.ndarray] = sv_nat

    for d_lbl, occ_r, blr_r in deg_grid:
        imgs_d = eval_d["imgs_u8"] if (occ_r == 0.0 and blr_r == 0.0) else cm.apply_controlled_degradation(eval_d["imgs_u8"], occ_r, blr_r, seed_eval + 900)
        sv_d = sv_nat if (occ_r == 0.0 and blr_r == 0.0) else extract_sender_views(model, vis_branch, imgs_d, vocab)
        arms_d, _ = evaluate_all_10_arms_on_split(
            sv_d, eval_d["true_str"], vocab, vis_branch, priors, k2_k, k3_k, lock, ch_main, priors["log_p0"],  # type: ignore[arg-type]
            only_arms=("R0_Mismatched_3RS_24p0", "R1_Mismatched_2RS_Vis_16p8", "A1a_Marginalized_3RS_24p0", "A1b_Marginalized_2RS_Vis_16p8", "A2_InferCom_ConfBypass_24", "A3_SoftSyndrome_Expectation_16p8", "A4_BilledModeSwitch_2H_24", "P1_Top2SoftQuotient_LocalVis_24"),
        )
        if d_lbl == "mixed_occ0p20_blur0p08":
            arms_deg_focus = arms_d
            sv_deg_focus = sv_d
        src_em = 100.0 * float(np.mean(sv_d["tx_hard"] == true_idx))
        src_t5 = 100.0 * float(np.mean(np.any(sv_d["top5_idx"] == true_idx[:, None], axis=1)))
        deg_sweep_summary[d_lbl] = {
            "occ_width_ratio": occ_r,
            "blur_radius_ratio": blr_r,
            "source_top1_em_pct": round(src_em, 4),
            "source_top5_coverage_pct": round(src_t5, 4),
            "arms": {
                ak: summarize_arm_metrics(arms_d[ak], sv_d, eval_d, vocab)
                for ak in ("R0_Mismatched_3RS_24p0", "R1_Mismatched_2RS_Vis_16p8", "A1a_Marginalized_3RS_24p0", "A1b_Marginalized_2RS_Vis_16p8", "A2_InferCom_ConfBypass_24", "A3_SoftSyndrome_Expectation_16p8", "A4_BilledModeSwitch_2H_24", "P1_Top2SoftQuotient_LocalVis_24")
            },
        }

    # Neutral prior on focused degradation for 2x2 factorial interaction I_int = [Delta(d, econ) - Delta(0, econ)] - [Delta(d, neu) - Delta(0, neu)]
    arms_deg_neu, _ = evaluate_all_10_arms_on_split(
        sv_deg_focus, eval_d["true_str"], vocab, vis_branch, priors, k2_k, k3_k, lock, ch_main, priors["log_neutral"],  # type: ignore[arg-type]
        only_arms=(str(lock["locked_primary_stage3_assassin"]), "P1_Top2SoftQuotient_LocalVis_24"),
    )

    # 3. Preregistered SNR Sweep {-5, 0, 5, 10, 15} dB on Natural Images
    snr_sweep: Dict[str, Dict[str, float]] = {}
    for snr_db in (-5.0, 0.0, 5.0, 10.0, 15.0):
        ch_s = ch_main if snr_db == 5.0 else cm.sample_paired_channel(N, snr_db, seed=seed_eval + int((snr_db + 10) * 17))
        a_s, _ = (arms_nat, e_errs_nat) if snr_db == 5.0 else evaluate_all_10_arms_on_split(
            sv_nat, eval_d["true_str"], vocab, vis_branch, priors, k2_k, k3_k, lock, ch_s, priors["log_p0"],  # type: ignore[arg-type]
            only_arms=("R0_Mismatched_3RS_24p0", "R1_Mismatched_2RS_Vis_16p8", "A1b_Marginalized_2RS_Vis_16p8", "A2_InferCom_ConfBypass_24", "A3_SoftSyndrome_Expectation_16p8", "A4_BilledModeSwitch_2H_24", "P1_Top2SoftQuotient_LocalVis_24"),
        )
        snr_sweep[f"{snr_db:+.1f}dB"] = {
            ak: round(100.0 * float(np.mean(a_s[ak]["pred_idx"] == true_idx)), 4)
            for ak in ("R0_Mismatched_3RS_24p0", "R1_Mismatched_2RS_Vis_16p8", "A1b_Marginalized_2RS_Vis_16p8", "A2_InferCom_ConfBypass_24", "A3_SoftSyndrome_Expectation_16p8", "A4_BilledModeSwitch_2H_24", "P1_Top2SoftQuotient_LocalVis_24")
        }

    # 4. Width-Equalized Crop Control (zero bbox aspect-ratio shortcut check!)
    sv_eq = extract_sender_views(bundle["model_eq"], bundle["vis_branch_eq"], eval_d["imgs_width_eq_u8"], vocab)  # type: ignore[arg-type]
    arms_eq, _ = evaluate_all_10_arms_on_split(
        sv_eq, eval_d["true_str"], vocab, bundle["vis_branch_eq"], priors, k2_k, k3_k, lock, ch_main, priors["log_p0"],  # type: ignore[arg-type]
        only_arms=("R1_Mismatched_2RS_Vis_16p8", str(lock["locked_primary_stage3_assassin"]), "P1_Top2SoftQuotient_LocalVis_24"),
    )

    # 5. Exact 20,000-Draw Cluster Bootstrap Hypothesis Tests (H1a, H1b, H1c)
    locked_ass = str(lock["locked_primary_stage3_assassin"])
    v_ref_nat = (arms_nat["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"] == true_idx).astype(np.float64)
    v_p1_nat = (arms_nat["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_idx).astype(np.float64)
    v_ass_nat = (arms_nat[locked_ass]["pred_idx"] == true_idx).astype(np.float64)

    ones_w = np.ones(N, dtype=np.float64)
    conf_w = eval_d["conflict_mask"]
    nat_rec_w = ((sv_nat["tx_hard"] != true_idx) & np.any(sv_nat["top5_idx"] == true_idx[:, None], axis=1)).astype(np.float64)

    h1a_overall = cm.paired_cluster_contrast_exact(v_p1_nat, v_ass_nat, v_ref_nat, ones_w, wb_i64, margin=-0.50)
    h1a_conflict = cm.paired_cluster_contrast_exact(v_p1_nat, v_ass_nat, v_ref_nat, conf_w, wb_i64, margin=2.00)
    h1a_nat_rec = cm.paired_cluster_contrast_exact(v_p1_nat, v_ass_nat, v_ref_nat, nat_rec_w, wb_i64, margin=5.00)

    # Also test P1 against ALL 5 Stage-3 assassins on natural overall & conflict EM!
    all_5_nat_overall: Dict[str, Dict[str, object]] = {}
    all_5_nat_conflict: Dict[str, Dict[str, object]] = {}
    for ak in STAGE3_ASSASSINS:
        va = (arms_nat[ak]["pred_idx"] == true_idx).astype(np.float64)
        all_5_nat_overall[ak] = cm.paired_cluster_contrast_exact(v_p1_nat, va, v_ref_nat, ones_w, wb_i64, margin=0.0)
        all_5_nat_conflict[ak] = cm.paired_cluster_contrast_exact(v_p1_nat, va, v_ref_nat, conf_w, wb_i64, margin=2.00)

    # H1b: CRR_new (G500) and Lock_0.99 on BOTH natural AND moderately-degraded (mixed_occ0p20_blur0p08) images (lower is better -> higher_is_better=False!)
    nr500_both_nat = ((vocab.mod500[true_idx] == 0) & (vocab.mod500[sv_nat["tx_hard"]] == 0)).astype(np.float64)
    g500_p1 = (vocab.mod500[arms_nat["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"]] == 1).astype(np.float64)
    g500_ass = (vocab.mod500[arms_nat[locked_ass]["pred_idx"]] == 1).astype(np.float64)
    g500_ref = (vocab.mod500[arms_nat["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"]] == 1).astype(np.float64)
    h1b_crr_new_nat = cm.paired_cluster_contrast_exact(g500_p1, g500_ass, g500_ref, nr500_both_nat, wb_i64, margin=1.00, higher_is_better=False)

    tx_err_w = (sv_nat["tx_hard"] != true_idx).astype(np.float64)
    lk_p1 = ((arms_nat["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == sv_nat["tx_hard"]) & (sv_nat["tx_hard"] != true_idx) & (arms_nat["P1_Top2SoftQuotient_LocalVis_24"]["q_max"] >= 0.99)).astype(np.float64)
    lk_ass = ((arms_nat[locked_ass]["pred_idx"] == sv_nat["tx_hard"]) & (sv_nat["tx_hard"] != true_idx) & (arms_nat[locked_ass]["q_max"] >= 0.99)).astype(np.float64)
    lk_ref = ((arms_nat["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"] == sv_nat["tx_hard"]) & (sv_nat["tx_hard"] != true_idx) & (arms_nat["R1_Mismatched_2RS_Vis_16p8"]["q_max"] >= 0.99)).astype(np.float64)
    h1b_lock99_nat = cm.paired_cluster_contrast_exact(lk_p1, lk_ass, lk_ref, tx_err_w, wb_i64, margin=0.0, higher_is_better=False)

    nr500_both_deg = ((vocab.mod500[true_idx] == 0) & (vocab.mod500[sv_deg_focus["tx_hard"]] == 0)).astype(np.float64)
    g500_p1_deg = (vocab.mod500[arms_deg_focus["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"]] == 1).astype(np.float64)
    g500_ass_deg = (vocab.mod500[arms_deg_focus[locked_ass]["pred_idx"]] == 1).astype(np.float64)
    g500_ref_deg = (vocab.mod500[arms_deg_focus["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"]] == 1).astype(np.float64)
    h1b_crr_new_deg = cm.paired_cluster_contrast_exact(g500_p1_deg, g500_ass_deg, g500_ref_deg, nr500_both_deg, wb_i64, margin=1.00, higher_is_better=False)

    tx_err_w_deg = (sv_deg_focus["tx_hard"] != true_idx).astype(np.float64)
    lk_p1_deg = ((arms_deg_focus["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == sv_deg_focus["tx_hard"]) & (sv_deg_focus["tx_hard"] != true_idx) & (arms_deg_focus["P1_Top2SoftQuotient_LocalVis_24"]["q_max"] >= 0.99)).astype(np.float64)
    lk_ass_deg = ((arms_deg_focus[locked_ass]["pred_idx"] == sv_deg_focus["tx_hard"]) & (sv_deg_focus["tx_hard"] != true_idx) & (arms_deg_focus[locked_ass]["q_max"] >= 0.99)).astype(np.float64)
    lk_ref_deg = ((arms_deg_focus["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"] == sv_deg_focus["tx_hard"]) & (sv_deg_focus["tx_hard"] != true_idx) & (arms_deg_focus["R1_Mismatched_2RS_Vis_16p8"]["q_max"] >= 0.99)).astype(np.float64)
    h1b_lock99_deg = cm.paired_cluster_contrast_exact(lk_p1_deg, lk_ass_deg, lk_ref_deg, tx_err_w_deg, wb_i64, margin=0.0, higher_is_better=False)

    # H1c: 2x2 Degradation x Prior Factorial Coupling I_int on conflict stratum + Width-Equalized crop contrast
    d_nat_econ = ((arms_nat["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_idx).astype(np.float64) - (arms_nat[locked_ass]["pred_idx"] == true_idx).astype(np.float64))
    d_nat_neu = ((arms_nat_neu["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_idx).astype(np.float64) - (arms_nat_neu[locked_ass]["pred_idx"] == true_idx).astype(np.float64))
    d_deg_econ = ((arms_deg_focus["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_idx).astype(np.float64) - (arms_deg_focus[locked_ass]["pred_idx"] == true_idx).astype(np.float64))
    d_deg_neu = ((arms_deg_neu["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_idx).astype(np.float64) - (arms_deg_neu[locked_ass]["pred_idx"] == true_idx).astype(np.float64))
    i_int_vec = (d_deg_econ - d_nat_econ) - (d_deg_neu - d_nat_neu)

    wb_conf = wb_i64.astype(np.float64) * conf_w[None, :]
    b_i_int = 100.0 * (wb_conf @ i_int_vec) / np.maximum(np.sum(wb_conf, axis=1), 1.0)
    pt_i_int = 100.0 * float(np.sum(i_int_vec * conf_w) / max(float(np.sum(conf_w)), 1.0))
    i_int_ci = np.quantile(b_i_int, [0.025, 0.975]).tolist()
    i_int_lo95 = float(np.quantile(b_i_int, 0.05))
    # Exact integer numerator check for I_int <= 0
    wbi_conf = wb_i64 * np.rint(conf_w).astype(np.int64)[None, :]
    p_i_int_gt0 = float((int(np.sum((wbi_conf @ np.rint(i_int_vec).astype(np.int64)) <= 0)) + 1) / (cm.N_BOOT + 1))

    v_p1_eq = (arms_eq["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"] == true_idx).astype(np.float64)
    v_ass_eq = (arms_eq[locked_ass]["pred_idx"] == true_idx).astype(np.float64)
    v_ref_eq = (arms_eq["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"] == true_idx).astype(np.float64)
    h1c_width_eq_conf = cm.paired_cluster_contrast_exact(v_p1_eq, v_ass_eq, v_ref_eq, conf_w, wb_i64, margin=0.0)

    eval_shortcut_full = run_visual_free_shortcut_audit(eval_d, model, priors, vocab, seed_eval + 999, return_item_preds=True)
    probe_preds: Dict[str, List[object]] = eval_shortcut_full.pop("_item_preds")  # type: ignore[assignment]

    # Export complete item-level CSV ledger for Stage-5 forensic recomputation!
    item_csv_path.parent.mkdir(parents=True, exist_ok=True)
    short_names = {
        "R0_Mismatched_3RS_24p0": "R0",
        "R1_Mismatched_2RS_Vis_16p8": "R1",
        "R2_DirectRandomCode_24p0": "R2",
        "R3_PureVisual_0p24": "R3",
        "A1a_Marginalized_3RS_24p0": "A1a",
        "A1b_Marginalized_2RS_Vis_16p8": "A1b",
        "A2_InferCom_ConfBypass_24": "A2",
        "A3_SoftSyndrome_Expectation_16p8": "A3",
        "A4_BilledModeSwitch_2H_24": "A4",
        "P1_Top2SoftQuotient_LocalVis_24": "P1",
    }
    fieldnames = [
        "item_idx", "cluster_id", "cat_name", "true_str", "true_len",
        "mod1000", "mod500", "is_conflict", "is_primary_one",
        "tx_hard_nat", "tx_in_top5_nat", "H_fading", "J_erasure_start",
        "probe_P0_pred", "probe_P1_len_pred", "probe_P2_aspect_len", "probe_P2_aspect_pred",
        "probe_P3_len_field_pred", "neg_blank_pred", "neg_shuf_pred",
    ]
    for sk in short_names.values():
        fieldnames.extend([f"{sk}_pred", f"{sk}_qmax"])
    fieldnames.extend([
        "tx_hard_deg", "deg_R1_pred", "deg_R1_qmax", "deg_Ass_pred", "deg_Ass_qmax", "deg_P1_pred", "deg_P1_qmax",
        "tx_hard_weq", "weq_R1_pred", "weq_Ass_pred", "weq_P1_pred",
        "nat_neu_Ass_pred", "nat_neu_P1_pred", "deg_neu_Ass_pred", "deg_neu_P1_pred",
    ])
    with item_csv_path.open("w", encoding="utf-8", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=fieldnames)
        w_csv.writeheader()
        for i in range(N):
            row: Dict[str, object] = {
                "item_idx": i,
                "cluster_id": int(eval_d["cluster_id"][i]),
                "cat_name": str(eval_d["cat_name"][i]),
                "true_str": str(eval_d["true_str"][i]),
                "true_len": int(eval_d["true_len"][i]),
                "mod1000": int(eval_d["mod1000"][i]),
                "mod500": int(eval_d["mod500"][i]),
                "is_conflict": int(eval_d["conflict_mask"][i] > 0.5),
                "is_primary_one": int(eval_d["is_primary_one"][i]),
                "tx_hard_nat": vocab.strings[int(sv_nat["tx_hard"][i])],
                "tx_in_top5_nat": int(true_idx[i] in sv_nat["top5_idx"][i]),
                "H_fading": f"{float(ch_main['H'][i]):.17g}",
                "J_erasure_start": int(ch_main["J"][i]),
                "probe_P0_pred": probe_preds["p0_pred_str"][i],
                "probe_P1_len_pred": probe_preds["p1_len_pred_str"][i],
                "probe_P2_aspect_len": probe_preds["p2_aspect_len"][i],
                "probe_P2_aspect_pred": probe_preds["p2_aspect_pred_str"][i],
                "probe_P3_len_field_pred": probe_preds["p3_len_field_pred_str"][i],
                "neg_blank_pred": probe_preds["neg_blank_pred_str"][i],
                "neg_shuf_pred": probe_preds["neg_shuf_pred_str"][i],
            }
            for ak, sk in short_names.items():
                row[f"{sk}_pred"] = vocab.strings[int(arms_nat[ak]["pred_idx"][i])]
                row[f"{sk}_qmax"] = f"{float(arms_nat[ak]['q_max'][i]):.17g}"
            row["tx_hard_deg"] = vocab.strings[int(sv_deg_focus["tx_hard"][i])]
            row["deg_R1_pred"] = vocab.strings[int(arms_deg_focus["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"][i])]
            row["deg_R1_qmax"] = f"{float(arms_deg_focus['R1_Mismatched_2RS_Vis_16p8']['q_max'][i]):.17g}"
            row["deg_Ass_pred"] = vocab.strings[int(arms_deg_focus[locked_ass]["pred_idx"][i])]
            row["deg_Ass_qmax"] = f"{float(arms_deg_focus[locked_ass]['q_max'][i]):.17g}"
            row["deg_P1_pred"] = vocab.strings[int(arms_deg_focus["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"][i])]
            row["deg_P1_qmax"] = f"{float(arms_deg_focus['P1_Top2SoftQuotient_LocalVis_24']['q_max'][i]):.17g}"
            row["tx_hard_weq"] = vocab.strings[int(sv_eq["tx_hard"][i])]
            row["weq_R1_pred"] = vocab.strings[int(arms_eq["R1_Mismatched_2RS_Vis_16p8"]["pred_idx"][i])]
            row["weq_Ass_pred"] = vocab.strings[int(arms_eq[locked_ass]["pred_idx"][i])]
            row["weq_P1_pred"] = vocab.strings[int(arms_eq["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"][i])]
            row["nat_neu_Ass_pred"] = vocab.strings[int(arms_nat_neu[locked_ass]["pred_idx"][i])]
            row["nat_neu_P1_pred"] = vocab.strings[int(arms_nat_neu["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"][i])]
            row["deg_neu_Ass_pred"] = vocab.strings[int(arms_deg_neu[locked_ass]["pred_idx"][i])]
            row["deg_neu_P1_pred"] = vocab.strings[int(arms_deg_neu["P1_Top2SoftQuotient_LocalVis_24"]["pred_idx"][i])]
            w_csv.writerow(row)

    return {
        "locked_primary_stage3_assassin": locked_ass,
        "max_abs_frame_energy_errors": e_errs_nat,
        "dev_eval_shortcut_and_source_census": eval_shortcut_full,
        "natural_camera_10arms_marginal_prior_table": nat_table,
        "natural_camera_known_H_csi_overall_em_pct": known_h_table,
        "natural_camera_field_conditioned_P3_table": field_p3_table,
        "controlled_graded_degradation_sweep": deg_sweep_summary,
        "snr_sweep_minus5_to_plus15_db": snr_sweep,
        "width_equalized_zero_aspect_shortcut_summary": {
            ak: summarize_arm_metrics(arms_eq[ak], sv_eq, eval_d, vocab)
            for ak in ("R1_Mismatched_2RS_Vis_16p8", locked_ass, "P1_Top2SoftQuotient_LocalVis_24")
        },
        "hypothesis_tests": {
            "H1a": {
                "overall_non_inferiority_vs_locked_assassin": h1a_overall,
                "conflict_gain_vs_locked_assassin": h1a_conflict,
                "nat_top5_recoverable_rescue_vs_locked_assassin": h1a_nat_rec,
                "all_5_assassins_natural_overall": all_5_nat_overall,
                "all_5_assassins_natural_conflict": all_5_nat_conflict,
            },
            "H1b": {
                "crr_new_G500_reduction_vs_locked_assassin": h1b_crr_new_nat,
                "lock0p99_reduction_vs_locked_assassin": h1b_lock99_nat,
                "degraded_crr_new_G500_reduction_vs_locked_assassin": h1b_crr_new_deg,
                "degraded_lock0p99_reduction_vs_locked_assassin": h1b_lock99_deg,
            },
            "H1c": {
                "degradation_x_prior_coupling_I_int": {
                    "point_pp": pt_i_int,
                    "ci95_pp": i_int_ci,
                    "lower95_1sided_pp": i_int_lo95,
                    "p_boot_gt_0": p_i_int_gt0,
                },
                "width_equalized_conflict_gain_vs_locked_assassin": h1c_width_eq_conf,
            },
        },
    }


def main() -> None:
    t0 = time.time()
    fw_entry = cm.verify_quadruple_holdout_firewalls()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHARED_PHASE_A_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PHASE A (`dev_fit` + `dev_cal` ONLY — `0` bytes of `dev_eval` touched!)
    # =========================================================================
    vocab60 = cm.build_ds060_vocab()
    vocab57 = cm.build_ds057_vocab()

    fit60 = load_ds060_split("dev_fit")
    cal60 = load_ds060_split("dev_cal")
    b60 = calibrate_dataset_phase_a("DS-060_CORDv2", fit60, cal60, vocab60, epochs_main=26, epochs_oof=18, seed_base=20262601)

    fit57 = load_ds057_split("dev_train")
    # Strictly partition DS-057 dev_cal (600 plates) upfront: dev_cal[0:300] for Phase-A selection across BOTH EXP1 & EXP2;
    # dev_cal[300:600] remains 100% untouched by any hyperparameter selection and is reserved solely for EXP2 split-conformal!
    cal57_full = load_ds057_split("dev_cal")
    cal57 = {k: v[:300] for k, v in cal57_full.items()}
    b57 = calibrate_dataset_phase_a("DS-057_SVHN", fit57, cal57, vocab57, epochs_main=24, epochs_oof=16, seed_base=20262651)

    # Save frozen dev_fit models & OOF bundles to private shared cache for R026-EXP2 reuse
    shared_bundle_path = SHARED_PHASE_A_DIR / "phase_a_fit_bundle.pt"
    torch.save(
        {
            "ds060_model_state": b60["model"].state_dict(),  # type: ignore[union-attr]
            "ds060_oof": b60["oof"],
            "ds060_lock": b60["lock"],
            "ds057_model_state": b57["model"].state_dict(),  # type: ignore[union-attr]
            "ds057_oof": b57["oof"],
            "ds057_lock": b57["lock"],
        },
        shared_bundle_path,
    )
    os.chmod(shared_bundle_path, 0o600)
    bundle_sha = sha256_file(shared_bundle_path)

    lock_payload = {
        "round": "R026",
        "experiment_id": "R026-EXP1",
        "locked_before_dev_eval_touch": True,
        "quadruple_holdout_firewalls_at_lock": cm.verify_quadruple_holdout_firewalls(),
        "frame_budget_invariant": {"B_symbols": 24.0, "E_l2_energy": 24.0},
        "primary_channel_operating_point": {"fading": "1-block Rayleigh (unknown H marginalized)", "burst_erasure_len": 6, "snr_db": 5.0},
        "shared_phase_a_fit_bundle_sha256": bundle_sha,
        "ds060_cordv2_dev_cal_lock": b60["lock"],
        "ds057_svhn_dev_cal_lock": b57["lock"],
    }
    lock_file = OUT_DIR / "dev_cal_selection_lock.json"
    lock_file.write_text(json.dumps(lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    time.sleep(1.2)  # Guarantee strict filesystem timestamp precedence before loading dev_eval!

    # =========================================================================
    # PHASE B (`dev_eval` loaded for the FIRST time after calibration lock!)
    # =========================================================================
    eval60 = load_ds060_split("dev_eval")
    eval57 = load_ds057_split("dev_eval")

    res60 = evaluate_dataset_phase_b(b60, eval60, seed_eval=20262680, item_csv_path=OUT_DIR / "ds060_exp1_item_level_ledger.csv")
    res57 = evaluate_dataset_phase_b(b57, eval57, seed_eval=20262690, item_csv_path=OUT_DIR / "ds057_exp1_item_level_ledger.csv")

    # Export summary CSV across both datasets & 10 arms
    sum_csv = OUT_DIR / "dev_eval_10arms_exp1_summary.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset", "arm", "B_symbols", "E_energy", "overall_em_pct", "conflict_em_pct",
            "tax_or_rare_em_pct", "source_err_rescue_pct", "source_top5_rec_rescue_pct",
            "suffix_acc_pct", "nll_nats", "ece_pct", "CRR_G500_pct", "CRR_new_G500_pct",
            "CRR_G1000_pct", "CRR_new_G1000_pct", "Lock_0p99_given_tx_err_pct",
        ])
        for d_lbl, r_blk in (("DS-060_CORDv2", res60), ("DS-057_SVHN", res57)):
            tbl = r_blk["natural_camera_10arms_marginal_prior_table"]  # type: ignore[index]
            for ak in ARM_ORDER:
                m = tbl[ak]
                w.writerow([
                    d_lbl, ak, "24.0000", "24.0000",
                    f"{m['overall_em_pct']:.4f}", f"{m['conflict_em_pct']:.4f}",
                    f"{m['tax_or_rare_em_pct']:.4f}", f"{m['source_err_rescue_pct']:.4f}",
                    f"{m['source_top5_rec_rescue_pct']:.4f}", f"{m['suffix_acc_pct']:.4f}",
                    f"{m['nll_nats']:.4f}", f"{m['ece_pct']:.4f}",
                    f"{m['CRR_G500_pct']:.4f}", f"{m['CRR_new_G500_pct']:.4f}",
                    f"{m['CRR_G1000_pct']:.4f}", f"{m['CRR_new_G1000_pct']:.4f}",
                    f"{m['Lock_0p99_given_tx_err_pct']:.4f}",
                ])

    # Composite raw p-values for H1a, H1b, H1c (conjunction of all preregistered sub-gates + rejection of 80% absorption!)
    h60 = res60["hypothesis_tests"]  # type: ignore[index]
    h57 = res57["hypothesis_tests"]  # type: ignore[index]

    p_h1a = max(
        float(h60["H1a"]["overall_non_inferiority_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h60["H1a"]["conflict_gain_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h60["H1a"]["nat_top5_recoverable_rescue_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h60["H1a"]["conflict_gain_vs_locked_assassin"]["p_boot_C80_lt_0_reject_absorption"]),
        max(float(v["p_boot_C80_lt_0_reject_absorption"]) for v in h60["H1a"]["all_5_assassins_natural_conflict"].values()),
        float(h57["H1a"]["overall_non_inferiority_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h57["H1a"]["conflict_gain_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h57["H1a"]["conflict_gain_vs_locked_assassin"]["p_boot_C80_lt_0_reject_absorption"]),
    )
    # Relative >= 20% CRR_new reduction check incorporated alongside >= 1.00 pp absolute drop & C80 < 0 on BOTH natural AND moderately-degraded layers!
    crr_u_p = -float(h60["H1b"]["crr_new_G500_reduction_vs_locked_assassin"]["U_P"])
    crr_u_a = -float(h60["H1b"]["crr_new_G500_reduction_vs_locked_assassin"]["U_A"])
    rel_crr_drop = (crr_u_a - crr_u_p) / max(crr_u_a, 1e-9)
    crr_u_p_deg = -float(h60["H1b"]["degraded_crr_new_G500_reduction_vs_locked_assassin"]["U_P"])
    crr_u_a_deg = -float(h60["H1b"]["degraded_crr_new_G500_reduction_vs_locked_assassin"]["U_A"])
    rel_crr_drop_deg = (crr_u_a_deg - crr_u_p_deg) / max(crr_u_a_deg, 1e-9)
    p_h1b = max(
        float(h60["H1b"]["crr_new_G500_reduction_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h60["H1b"]["crr_new_G500_reduction_vs_locked_assassin"]["p_boot_C80_lt_0_reject_absorption"]),
        float(h60["H1b"]["lock0p99_reduction_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h60["H1b"]["lock0p99_reduction_vs_locked_assassin"]["p_boot_C80_lt_0_reject_absorption"]),
        float(h60["H1b"]["degraded_crr_new_G500_reduction_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h60["H1b"]["degraded_crr_new_G500_reduction_vs_locked_assassin"]["p_boot_C80_lt_0_reject_absorption"]),
        float(h60["H1b"]["degraded_lock0p99_reduction_vs_locked_assassin"]["p_boot_gt_margin"]),
        float(h60["H1b"]["degraded_lock0p99_reduction_vs_locked_assassin"]["p_boot_C80_lt_0_reject_absorption"]),
        1.0 if rel_crr_drop < 0.20 else 0.0,
        1.0 if rel_crr_drop_deg < 0.20 else 0.0,
    )
    p_h1c = max(
        float(h60["H1c"]["degradation_x_prior_coupling_I_int"]["p_boot_gt_0"]),
        float(h60["H1c"]["width_equalized_conflict_gain_vs_locked_assassin"]["p_boot_gt_margin"]),
    )

    within_holm = cm.holm_step_down({"H1a_R026": p_h1a, "H1b_R026": p_h1b, "H1c_R026": p_h1c}, alpha=0.05)
    fw_exit = cm.verify_quadruple_holdout_firewalls()

    summary = {
        "round": "R026",
        "experiment_id": "R026-EXP1",
        "locked_before_dev_eval_touch": True,
        "elapsed_seconds": round(time.time() - t0, 2),
        "gpu_hours": 0.0,
        "quadruple_holdout_firewalls_entry": fw_entry,
        "quadruple_holdout_firewalls_exit": fw_exit,
        "shared_phase_a_fit_bundle_sha256": bundle_sha,
        "ds060_cordv2": res60,
        "ds057_svhn": res57,
        "confirmatory_gates": {
            "raw_composite_p_values_for_round_wide_6gate_holm": {
                "H1a_R026": p_h1a,
                "H1b_R026": p_h1b,
                "H1c_R026": p_h1c,
            },
            "crr_new_G500_relative_reduction_vs_locked_assassin": rel_crr_drop,
            "degraded_crr_new_G500_relative_reduction_vs_locked_assassin": rel_crr_drop_deg,
            "within_exp1_holm_preview": within_holm,
        },
    }
    out_json = OUT_DIR / "dev_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R026-EXP1 COMPLETED] {out_json} ({out_json.stat().st_size} B) in {summary['elapsed_seconds']}s")
    print("  DS-060 Natural EM (%):", {k: round(res60["natural_camera_10arms_marginal_prior_table"][k]["overall_em_pct"], 2) for k in ARM_ORDER})  # type: ignore[index]
    print("  DS-057 Natural EM (%):", {k: round(res57["natural_camera_10arms_marginal_prior_table"][k]["overall_em_pct"], 2) for k in ARM_ORDER})  # type: ignore[index]
    print("  Raw composite p-values:", summary["confirmatory_gates"]["raw_composite_p_values_for_round_wide_6gate_holm"])


if __name__ == "__main__":
    main()
