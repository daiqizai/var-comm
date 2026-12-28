#!/usr/bin/env python3
"""EXP-R10-02: Co-Occurrence-Aware Set-Valued FWER Selective Field Display
on Structured Commercial Invoices (UCI Online Retail #352) & Human Spoken E-Set Tri-Bit Commands (UCI ISOLET #54).

Implements Round 10 Stage 4 pre-registered protocol Section 3 (R10_adversarial_review.md Section 5.6)
with 100% proactive closure of R9-F01..F08 via `experiments/r10_exact_stats.py`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.special import betaincinv, expit
from scipy.stats import binom

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r10_exact_stats import (
    build_separated_uncertainty_ledger_r10,
    enforce_r10_pre_holdout_gate,
    exact_rational_argmin_r10,
    exact_weighted_signflip_test_r10,
    holm_bonferroni_family_r10,
    paired_bootstrap_r10,
    sha256_file,
    subgroup_and_mixture_cvar_safety_audit_r10,
    validate_frozen_schema_r10,
    verify_manifest_descriptor_r10,
    verify_seed_ledger_r10,
    write_lossless_csv_r10,
)

CERT_REL_PATH = "rounds/round10/audits/R10_split_verification_report.json"
OUT_DIR = REPO_ROOT / "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display"
MANIFEST_DIR = REPO_ROOT / "rounds/round10/manifests"

PAIRS_2OF3: list[tuple[int, int]] = [(0, 1), (0, 2), (1, 2)]
PAIR_LABELS: list[str] = ["(0,1)", "(0,2)", "(1,2)"]

REGISTERED_SEEDS_R10_02 = {
    "retail352_channel_fading_fit": 1020101,
    "retail352_channel_fading_cal": 1020102,
    "retail352_channel_fading_val": 1020103,
    "retail352_channel_fading_confirm_holdout": 1020104,
    "retail352_boot_f7_vs_baselines": 20261233,
    "isolet54_channel_fading_fit": 1020201,
    "isolet54_channel_fading_cal": 1020202,
    "isolet54_channel_fading_val": 1020203,
    "isolet54_channel_fading_confirm_holdout": 1020204,
    "isolet54_boot_f7_vs_baselines": 20261234,
}

EXPECTED_RETAIL_DESCRIPTOR = {
    "dataset_id": "DS-EXT-UCI-ONLINE-RETAIL-352",
    "unit_of_independence": "unique_customer_id_canonical_first_invoice",
    "three_fields": ["quantity_str", "unit_price_str", "line_total_str"],
    "template_bit_rule": "invoice_valid_line_count_ge_fit_median",
    "holdout_reserve_seed_pcg64": 1020352,
    "dev_split_seed_pcg64": 20261229,
    "n_fit": 1388,
    "n_cal": 694,
    "n_val": 1388,
}

EXPECTED_ISOLET_DESCRIPTOR = {
    "dataset_id": "DS-EXT-UCI-ISOLET-54",
    "unit_of_independence": "unique_human_speaker_id",
    "eset_letters": ["B", "C", "D", "E", "G", "P", "T", "V"],
    "eset_classes_1based": [2, 3, 4, 5, 7, 16, 20, 22],
    "utterance_selection_rule": "1_canonical_first_pass_utterance_per_speaker_at_slot_speaker_idx_mod_8",
    "template_bit_rule": "first_308_feature_energy_gt_remaining_309_feature_energy",
    "dev_split_seed_pcg64": 20261229,
    "isolet34_mutual_nn_offset60_pairs_verified": 60,
    "n_fit": 48,
    "n_cal": 24,
    "n_val": 48,
}

POLICY_TRACK_SCHEMA = {
    "type": "dict",
    "required": {
        "cont_feat_mean_6": {"type": "array", "shape": (6,)},
        "cont_feat_std_6": {"type": "array", "shape": (6,), "min_val": 1e-9},
        "f1_global_marginal_pair_id": {"type": "int", "int_range": (0, 2)},
        "f2_template_marginal_pair_ids": {"type": "array", "shape": (2,), "dtype": "int", "int_range": (0, 2)},
        "f3_marginal_logreg_weights_3x7": {"type": "array", "shape": (3, 7)},
        "f3_marginal_logreg_intercepts_3": {"type": "array", "shape": (3,)},
        "f5_best_fixed_pair_id": {"type": "int", "int_range": (0, 2)},
        "f6_template_joint_pair_ids": {"type": "array", "shape": (2,), "dtype": "int", "int_range": (0, 2)},
        "f7_joint_logreg_weights_3x7": {"type": "array", "shape": (3, 7)},
        "f7_joint_logreg_intercepts_3": {"type": "array", "shape": (3,)},
        "fit_marginal_error_rates_3": {"type": "array", "shape": (3,), "min_val": 0.0, "max_val": 1.0},
        "fit_pair_joint_fwer_3": {"type": "array", "shape": (3,), "min_val": 0.0, "max_val": 1.0},
    },
}

FROZEN_SCHEMA_R10_02 = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "allowed": ["EXP-R10-02"]},
        "retail_fit_median_line_count": {"type": "number", "min_val": 1.0, "max_val": 1000.0},
        "retail_channel_params": {
            "type": "dict",
            "required": {
                "n_char_slots": {"type": "int", "int_range": (10, 10)},
                "sigma_good": {"type": "number", "min_val": 0.05, "max_val": 2.0},
                "sigma_bad": {"type": "number", "min_val": 0.05, "max_val": 2.0},
                "ocr_softmax_beta": {"type": "number", "min_val": 0.1, "max_val": 20.0},
            },
        },
        "isolet_frontend_params": {
            "type": "dict",
            "required": {
                "feat_mean_617": {"type": "array", "shape": (617,)},
                "feat_std_617": {"type": "array", "shape": (617,), "min_val": 1e-9},
                "class_centroids_8x617": {"type": "array", "shape": (8, 617)},
                "sigma_speech": {"type": "number", "min_val": 0.05, "max_val": 5.0},
                "softmax_tau": {"type": "number", "min_val": 0.5, "max_val": 500.0},
            },
        },
        "policy_models": {
            "type": "dict",
            "exact_keys": ["retail352_fwer", "isolet54_fwer"],
            "dict_of": POLICY_TRACK_SCHEMA,
        },
    },
}

REQUIRED_GATES_R10_02 = [
    "g1_frechet_hoeffding_fwer_supremum_exact",
    "g2_f7_cal_clopper_pearson_fwer_certified_le_012",
    "g3_f7_beats_all_five_baselines_point",
    "g4_trinomial_holm_simultaneous_lcb_ge_1pp",
    "g5_both_templates_nonnegative_no_single_template_artifact",
    "g6_companion_isolet54_directional_consistency",
]

# Crisp fixed 5x7 ASCII glyph font for {'0'..'9', '.', ' '} (35 pixels per character)
GLYPH_FONT_5X7: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}
GLYPH_CHARS = list(GLYPH_FONT_5X7.keys())
CHAR_TO_IDX = {ch: idx for idx, ch in enumerate(GLYPH_CHARS)}
GLYPH_TEMPLATES_12X35 = np.array(
    [[round(15.0 * float(px)) / 15.0 for row in GLYPH_FONT_5X7[ch] for px in row] for ch in GLYPH_CHARS],
    dtype=np.float64,
)


def verify_frechet_hoeffding_fwer_supremum() -> dict[str, Any]:
    """Section 5.1-5.3 exact closed-form (m, k) FWER supremum vs 2^m LP verification."""
    def closed_form_delta(marginals_sorted: list[float], k: int, subset_s: tuple[int, ...]) -> float:
        t_set = set(range(k))
        s_set = set(subset_s)
        q = max(marginals_sorted[i] for i in s_set)
        b1 = 1.0 - q
        b2 = sum(marginals_sorted[i] for i in (t_set - s_set))
        b3 = sum(marginals_sorted[i] for i in range(k)) - q
        return float(min(b1, b2, b3))

    def lp_exact_delta(marginals_sorted: list[float], k: int, subset_s: tuple[int, ...]) -> float:
        m = len(marginals_sorted)
        states = list(itertools.product((0, 1), repeat=m))
        n_st = len(states)
        t_idx = tuple(range(k))
        c_obj = np.zeros(n_st, dtype=np.float64)
        a_eq = np.zeros((1 + m, n_st), dtype=np.float64)
        a_eq[0, :] = 1.0
        for si, e_tup in enumerate(states):
            err_t = 1.0 if any(e_tup[i] == 1 for i in t_idx) else 0.0
            err_s = 1.0 if any(e_tup[i] == 1 for i in subset_s) else 0.0
            c_obj[si] = -(err_t - err_s)  # linprog minimizes
            for j in range(m):
                a_eq[1 + j, si] = float(e_tup[j])
        b_eq = np.array([1.0] + list(marginals_sorted), dtype=np.float64)
        res = linprog(c_obj, A_eq=a_eq, b_eq=b_eq, bounds=[(0.0, 1.0)] * n_st, method="highs")
        if not res.success:
            raise RuntimeError(f"FWER supremum LP failed: {res.message}")
        return float(-res.fun)

    max_err = 0.0
    case_006 = closed_form_delta([0.06, 0.08, 0.09], 2, (1, 2))
    lp_006 = lp_exact_delta([0.06, 0.08, 0.09], 2, (1, 2))
    max_err = max(max_err, abs(case_006 - lp_006), abs(case_006 - 0.05))

    case_012 = closed_form_delta([0.12, 0.15, 0.15], 2, (1, 2))
    lp_012 = lp_exact_delta([0.12, 0.15, 0.15], 2, (1, 2))
    max_err = max(max_err, abs(case_012 - lp_012), abs(case_012 - 0.12))

    m5 = [0.05, 0.07, 0.08, 0.10, 0.11]
    for s_sub in itertools.combinations(range(5), 3):
        if s_sub == (0, 1, 2):
            continue
        cf = closed_form_delta(m5, 3, s_sub)
        lp = lp_exact_delta(m5, 3, s_sub)
        max_err = max(max_err, abs(cf - lp))

    # Section 5.1 two-template adaptive check: t in {0, 0.03} equiprobable -> fixed min 0.125 vs adaptive 0.110 (+1.50 pp)
    fixed_min_2t = min(0.5 * (0.14 + 0.11), 0.5 * (0.15 + 0.15), 0.5 * (0.11 + 0.14))
    adapt_2t = 0.5 * (0.11 + 0.11)
    gain_2t = fixed_min_2t - adapt_2t
    max_err = max(max_err, abs(gain_2t - 0.015))

    return {
        "exact_ok": bool(max_err <= 1e-11),
        "max_closed_form_vs_lp_abs_err": max_err,
        "marginal_006_008_009_supremum_pp": case_006 * 100.0,
        "marginal_012_015_015_supremum_pp": case_012 * 100.0,
        "two_template_adaptive_gain_pp": gain_2t * 100.0,
    }


def _parse_int_strict(raw_s: str) -> tuple[bool, int]:
    s = raw_s.replace(" ", "")
    if not s or not s.isdigit():
        return False, -1
    return True, int(s)


def _parse_2dp_strict(raw_s: str) -> tuple[bool, float]:
    s = raw_s.replace(" ", "")
    if not s or s.count(".") > 1:
        return False, -1.0
    stripped = s.replace(".", "")
    if not stripped or not stripped.isdigit():
        return False, -1.0
    return True, round(float(s), 2)


def simulate_retail_glyph_ocr_split(
    records: list[dict[str, Any]],
    *,
    fit_median_lines: float,
    n_slots: int,
    sigma_good: float,
    sigma_bad: float,
    ocr_beta: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Fixed 4-bit 5x7 glyph bitmap rendering + 2-state invoice scan fading + fixed template OCR."""
    n = len(records)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    # Pre-encode all (n, 3, n_slots) character indices
    slot_idx = np.empty((n, 3, n_slots), dtype=np.int64)
    z_bits = np.empty(n, dtype=np.int64)
    for i, r in enumerate(records):
        z_bits[i] = 1 if float(r["invoice_valid_line_count"]) >= float(fit_median_lines) else 0
        for j, key in enumerate(("quantity_str", "unit_price_str", "line_total_str")):
            s = str(r[key])
            if len(s) > n_slots:
                raise ValueError(f"Field string {s!r} exceeds n_slots={n_slots}")
            padded = s.rjust(n_slots)
            slot_idx[i, j] = [CHAR_TO_IDX[ch] for ch in padded]

    clean_patches = GLYPH_TEMPLATES_12X35[slot_idx]  # (n, 3, n_slots, 35) in {0..15}/15
    # Invoice-level 2-state scan/channel fading (equiprobable good vs degraded scan shared across the invoice line)
    is_bad_scan = rng.integers(0, 2, size=n)
    sigmas = np.where(is_bad_scan == 1, float(sigma_bad), float(sigma_good))
    noise = rng.normal(0.0, 1.0, size=clean_patches.shape) * sigmas[:, None, None, None]
    rx_patches = clean_patches + noise  # (n, 3, n_slots, 35)

    # Squared Euclidean distance to all 12 clean 5x7 templates: ||y - g||^2 = ||y||^2 + ||g||^2 - 2 y @ g^T
    y_sq = np.sum(rx_patches * rx_patches, axis=-1, keepdims=True)  # (n, 3, n_slots, 1)
    g_sq = np.sum(GLYPH_TEMPLATES_12X35 * GLYPH_TEMPLATES_12X35, axis=-1)[None, None, None, :]  # (1,1,1,12)
    dots = np.tensordot(rx_patches, GLYPH_TEMPLATES_12X35, axes=([-1], [-1]))  # (n, 3, n_slots, 12)
    d2 = np.maximum(0.0, y_sq + g_sq - 2.0 * dots)
    logits = -float(ocr_beta) * d2
    logits -= np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)  # (n, 3, n_slots, 12)

    pred_char_idx = np.argmax(probs, axis=-1)  # (n, 3, n_slots)
    top_slot_prob = np.take_along_axis(probs, pred_char_idx[..., None], axis=-1)[..., 0]
    confs = np.prod(top_slot_prob, axis=-1)  # (n, 3) in (0, 1]

    errs = np.zeros((n, 3), dtype=np.int64)
    for i, r in enumerate(records):
        s0 = "".join(GLYPH_CHARS[int(c)] for c in pred_char_idx[i, 0])
        s1 = "".join(GLYPH_CHARS[int(c)] for c in pred_char_idx[i, 1])
        s2 = "".join(GLYPH_CHARS[int(c)] for c in pred_char_idx[i, 2])
        ok0, v0 = _parse_int_strict(s0)
        ok1, v1 = _parse_2dp_strict(s1)
        ok2, v2 = _parse_2dp_strict(s2)
        errs[i, 0] = 0 if (ok0 and v0 == int(r["quantity_int"])) else 1
        errs[i, 1] = 0 if (ok1 and abs(v1 - float(r["unit_price_2dp"])) <= 1e-6) else 1
        errs[i, 2] = 0 if (ok2 and abs(v2 - float(r["line_total_2dp"])) <= 1e-6) else 1

    return {"z": z_bits, "confs": confs, "errs": errs, "is_bad_scan": is_bad_scan}


def fit_isolet_frontend(fit_records: list[dict[str, Any]]) -> dict[str, Any]:
    x = np.array([r["features_617"] for r in fit_records], dtype=np.float64)
    slots = np.array([int(r["eset_slot"]) for r in fit_records], dtype=np.int64)
    mu = x.mean(axis=0)
    sd = np.maximum(1e-6, x.std(axis=0))
    xz = (x - mu[None, :]) / sd[None, :]
    cents = np.zeros((8, 617), dtype=np.float64)
    for c in range(8):
        mask = slots == c
        if not np.any(mask):
            raise RuntimeError(f"Missing E-set class {c} in ISOLET fit split")
        cents[c] = xz[mask].mean(axis=0)
    return {
        "feat_mean_617": mu.tolist(),
        "feat_std_617": sd.tolist(),
        "class_centroids_8x617": cents.tolist(),
        "sigma_speech": 0.85,
        "softmax_tau": 25.0,
    }


def simulate_isolet_tribit_split(
    records: list[dict[str, Any]],
    frontend: dict[str, Any],
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    n = len(records)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    mu = np.asarray(frontend["feat_mean_617"], dtype=np.float64)
    sd = np.asarray(frontend["feat_std_617"], dtype=np.float64)
    cents = np.asarray(frontend["class_centroids_8x617"], dtype=np.float64)
    sigma_sp = float(frontend["sigma_speech"])
    tau_sp = float(frontend["softmax_tau"])

    x = np.array([r["features_617"] for r in records], dtype=np.float64)
    z_bits = np.array([int(r["template_bit_z"]) for r in records], dtype=np.int64)
    true_bits = np.array([r["bits_3"] for r in records], dtype=np.int64)  # (n, 3)

    xz = (x - mu[None, :]) / sd[None, :]
    rx = xz + rng.normal(0.0, sigma_sp, size=xz.shape)

    # Squared distance to 8 class centroids
    d2 = np.sum((rx[:, None, :] - cents[None, :, :]) ** 2, axis=-1)  # (n, 8)
    logits = -0.5 * d2 / tau_sp
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    cls_probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)  # (n, 8)

    bit_masks = np.array([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)], dtype=np.float64)  # (8, 3)
    p_bit1 = cls_probs @ bit_masks  # (n, 3)
    pred_bits = (p_bit1 >= 0.5).astype(np.int64)
    confs = np.maximum(p_bit1, 1.0 - p_bit1)
    errs = (pred_bits != true_bits).astype(np.int64)
    return {"z": z_bits, "confs": confs, "errs": errs}


def build_raw_7features(z: np.ndarray, confs: np.ndarray) -> np.ndarray:
    c1, c2, c3 = confs[:, 0], confs[:, 1], confs[:, 2]
    return np.column_stack((z.astype(np.float64), c1, c2, c3, c1 * c2, c1 * c3, c2 * c3))


def standardize_7features(raw7: np.ndarray, mean6: np.ndarray, std6: np.ndarray) -> np.ndarray:
    out = np.empty_like(raw7)
    out[:, 0] = raw7[:, 0]  # binary template bit Z
    out[:, 1:] = (raw7[:, 1:] - mean6[None, :]) / std6[None, :]
    return out


def fit_l2_logreg(x_mat: np.ndarray, y_bin: np.ndarray, l2_reg: float = 1e-2) -> tuple[np.ndarray, float]:
    """Section 5.6C exact L2-penalized binary logistic regression: mean CE + 0.5 * l2_reg * ||beta||_2^2 (intercept unpenalized)."""
    n, d = x_mat.shape
    y = y_bin.astype(np.float64)
    p_bar = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    init = np.zeros(d + 1, dtype=np.float64)
    init[d] = math.log(p_bar / (1.0 - p_bar))

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta = theta[:d]
        b0 = float(theta[d])
        eta = x_mat @ beta + b0
        # Numerically stable softplus: log(1 + exp(eta)) - y * eta
        loss_vec = np.logaddexp(0.0, eta) - y * eta
        val = float(np.mean(loss_vec) + 0.5 * float(l2_reg) * float(np.dot(beta, beta)))
        p = expit(eta)
        diff = (p - y) / float(n)
        g_beta = (x_mat.T @ diff) + float(l2_reg) * beta
        g_b0 = float(np.sum(diff))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = g_beta
        grad[d] = g_b0
        return val, grad

    res = minimize(obj_and_grad, init, method="L-BFGS-B", jac=True, options={"gtol": 1e-12, "ftol": 1e-14, "maxiter": 1000})
    theta_opt = res.x
    return theta_opt[:d].copy(), float(theta_opt[d])


def top2_fields_to_pair_id(scores_3: Sequence[float | Fraction]) -> int:
    """Pick 2 fields with lowest risk (ties broken by smaller field index) and return canonical PAIRS_2OF3 index."""
    ordered_fields = sorted(range(3), key=lambda j: (scores_3[j], j))
    chosen = tuple(sorted(ordered_fields[:2]))
    return PAIRS_2OF3.index(chosen)


def fit_f1_to_f7_policies(z_fit: np.ndarray, confs_fit: np.ndarray, errs_fit: np.ndarray) -> dict[str, Any]:
    n = len(z_fit)
    raw7 = build_raw_7features(z_fit, confs_fit)
    mean6 = raw7[:, 1:].mean(axis=0)
    std6 = np.maximum(1e-8, raw7[:, 1:].std(axis=0))
    x_std = standardize_7features(raw7, mean6, std6)

    # Exact rational counts on fit
    marg_counts = [int(errs_fit[:, j].sum()) for j in range(3)]
    f1_pid = top2_fields_to_pair_id([Fraction(marg_counts[j], n) for j in range(3)])

    f2_pids = [f1_pid, f1_pid]
    for zv in (0, 1):
        mask = z_fit == zv
        nz = int(mask.sum())
        if nz > 0:
            mc_z = [Fraction(int(errs_fit[mask, j].sum()), nz) for j in range(3)]
            f2_pids[zv] = top2_fields_to_pair_id(mc_z)

    # F3: Marginal L2 logistic regression for each field j in {0, 1, 2}
    f3_w = np.zeros((3, 7), dtype=np.float64)
    f3_b = np.zeros(3, dtype=np.float64)
    for j in range(3):
        f3_w[j], f3_b[j] = fit_l2_logreg(x_std, errs_fit[:, j], l2_reg=1e-2)

    # Pair joint error targets E_{ij} = 1{E_i or E_j}
    pair_errs = np.column_stack([((errs_fit[:, i] + errs_fit[:, j]) > 0).astype(np.int64) for (i, j) in PAIRS_2OF3])
    pair_counts = [int(pair_errs[:, pid].sum()) for pid in range(3)]
    f5_pid, _ = exact_rational_argmin_r10([0, 1, 2], lambda pid: Fraction(pair_counts[pid], n), lambda pid: (pid,))

    f6_pids = [f5_pid, f5_pid]
    for zv in (0, 1):
        mask = z_fit == zv
        nz = int(mask.sum())
        if nz > 0:
            pc_z = [int(pair_errs[mask, pid].sum()) for pid in range(3)]
            f6_pids[zv], _ = exact_rational_argmin_r10([0, 1, 2], lambda pid: Fraction(pc_z[pid], nz), lambda pid: (pid,))

    # F7: Joint error L2 logistic regression on the exact same 7 standardized features
    f7_w = np.zeros((3, 7), dtype=np.float64)
    f7_b = np.zeros(3, dtype=np.float64)
    for pid in range(3):
        f7_w[pid], f7_b[pid] = fit_l2_logreg(x_std, pair_errs[:, pid], l2_reg=1e-2)

    return {
        "cont_feat_mean_6": mean6.tolist(),
        "cont_feat_std_6": std6.tolist(),
        "f1_global_marginal_pair_id": int(f1_pid),
        "f2_template_marginal_pair_ids": [int(v) for v in f2_pids],
        "f3_marginal_logreg_weights_3x7": f3_w.tolist(),
        "f3_marginal_logreg_intercepts_3": f3_b.tolist(),
        "f5_best_fixed_pair_id": int(f5_pid),
        "f6_template_joint_pair_ids": [int(v) for v in f6_pids],
        "f7_joint_logreg_weights_3x7": f7_w.tolist(),
        "f7_joint_logreg_intercepts_3": f7_b.tolist(),
        "fit_marginal_error_rates_3": [float(c) / float(n) for c in marg_counts],
        "fit_pair_joint_fwer_3": [float(c) / float(n) for c in pair_counts],
    }


def apply_f1_to_f7_policies(
    z: np.ndarray,
    confs: np.ndarray,
    errs: np.ndarray,
    model: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    n = len(z)
    mean6 = np.asarray(model["cont_feat_mean_6"], dtype=np.float64)
    std6 = np.asarray(model["cont_feat_std_6"], dtype=np.float64)
    x_std = standardize_7features(build_raw_7features(z, confs), mean6, std6)

    f3_w = np.asarray(model["f3_marginal_logreg_weights_3x7"], dtype=np.float64)
    f3_b = np.asarray(model["f3_marginal_logreg_intercepts_3"], dtype=np.float64)
    p_marg = expit(x_std @ f3_w.T + f3_b[None, :])  # (n, 3)

    f7_w = np.asarray(model["f7_joint_logreg_weights_3x7"], dtype=np.float64)
    f7_b = np.asarray(model["f7_joint_logreg_intercepts_3"], dtype=np.float64)
    p_joint_f7 = expit(x_std @ f7_w.T + f7_b[None, :])  # (n, 3)

    # Conditional independence scores 1 - (1 - p_i)(1 - p_j)
    p_ind_f4 = np.column_stack([1.0 - (1.0 - p_marg[:, i]) * (1.0 - p_marg[:, j]) for (i, j) in PAIRS_2OF3])

    f1_pid = int(model["f1_global_marginal_pair_id"])
    f2_map = np.asarray(model["f2_template_marginal_pair_ids"], dtype=np.int64)
    f5_pid = int(model["f5_best_fixed_pair_id"])
    f6_map = np.asarray(model["f6_template_joint_pair_ids"], dtype=np.int64)

    act_f1 = np.full(n, f1_pid, dtype=np.int64)
    act_f2 = f2_map[z]
    act_f3 = np.array([top2_fields_to_pair_id(p_marg[i]) for i in range(n)], dtype=np.int64)
    act_f4 = np.argmin(p_ind_f4, axis=1).astype(np.int64)
    act_f5 = np.full(n, f5_pid, dtype=np.int64)
    act_f6 = f6_map[z]
    act_f7 = np.argmin(p_joint_f7, axis=1).astype(np.int64)

    pair_errs = np.column_stack([((errs[:, i] + errs[:, j]) > 0).astype(np.int64) for (i, j) in PAIRS_2OF3])
    idx_n = np.arange(n)

    actions = {
        "F1_Global_Marginal_Top2": act_f1,
        "F2_Template_Conditional_Marginal_Top2": act_f2,
        "F3_Sample_Calibrated_Marginal_Top2": act_f3,
        "F4_Sample_Conditional_Independence_Top2": act_f4,
        "F5_Best_Fixed_Field_Pair": act_f5,
        "F6_Template_Joint_Error_Lookup_Table": act_f6,
        "F7_Joint_Error_Logistic_Regression": act_f7,
    }
    fwer_losses = {k: pair_errs[idx_n, act].astype(np.float64) for k, act in actions.items()}
    return actions, fwer_losses, pair_errs


def clopper_pearson_one_sided_ucb(k: int, n: int, eta: float) -> float:
    if k >= n:
        return 1.0
    return float(betaincinv(k + 1, n - k, 1.0 - float(eta)))


def exact_trinomial_supremum_pvalue(n_pos: int, n_neg: int, n_tot: int, delta: float) -> float:
    """Section 5.6E exact supremum p-value over H_0: p_+ - p_- <= delta for T = (N_+ - N_- - delta*N)/sqrt(N_+ + N_- + 1)."""
    m_obs = n_pos + n_neg
    t_obs = (float(n_pos - n_neg) - float(delta) * float(n_tot)) / math.sqrt(float(m_obs) + 1.0)

    m_arr = np.arange(n_tot + 1, dtype=np.float64)
    # Within fixed M = m, T >= t_obs <=> 2*N_+ - m - delta*N >= t_obs*sqrt(m+1)
    raw_k = 0.5 * (t_obs * np.sqrt(m_arr + 1.0) + m_arr + float(delta) * float(n_tot))
    k_min = np.ceil(raw_k - 1e-12).astype(np.int64)

    valid_m = k_min <= m_arr.astype(np.int64)
    if not np.any(valid_m):
        return 0.0
    if np.all(k_min <= 0):
        return 1.0

    m_idx = np.arange(n_tot + 1, dtype=np.int64)[valid_m]
    k_sub = np.maximum(0, k_min[valid_m])

    def tail_prob_at_pair(p_plus: float, p_minus: float) -> float:
        s = p_plus + p_minus
        if s <= 0.0:
            return 1.0 if k_min[0] <= 0 else 0.0
        if s >= 1.0:
            s = 1.0
        q = min(1.0, max(0.0, p_plus / s))
        pmf_m = binom.pmf(m_idx, n_tot, s)
        # P(Binom(m, q) >= k) = binom.sf(k - 1, m, q) when k >= 1 else 1.0
        cond_tail = np.where(k_sub <= 0, 1.0, binom.sf(k_sub - 1, m_idx, q))
        return float(min(1.0, max(0.0, float(np.dot(pmf_m, cond_tail)))))

    best_p = 0.0
    # 1. Check boundary p_+ - p_- = delta => s in [max(|delta|, 0), 1], p_+ = (s + delta)/2, p_- = (s - delta)/2 >= 0
    s_min = abs(float(delta))
    if s_min <= 1.0:
        grid_s = np.linspace(max(1e-9, s_min), 1.0, 1001)
        vals = [tail_prob_at_pair(0.5 * (float(s) + float(delta)), 0.5 * (float(s) - float(delta))) for s in grid_s]
        idx_max = int(np.argmax(vals))
        best_p = max(best_p, vals[idx_max])
        lo_s = float(grid_s[max(0, idx_max - 2)])
        hi_s = float(grid_s[min(len(grid_s) - 1, idx_max + 2)])
        if hi_s > lo_s + 1e-12:
            opt = minimize_scalar(
                lambda s: -tail_prob_at_pair(0.5 * (float(s) + float(delta)), 0.5 * (float(s) - float(delta))),
                bounds=(lo_s, hi_s),
                method="bounded",
            )
            best_p = max(best_p, float(-opt.fun))
    if s_min == 0.0:
        best_p = max(best_p, tail_prob_at_pair(0.0, 0.0))

    # 2. When delta > 0, check segment p_- = 0, p_+ in [0, delta]
    if delta > 0.0:
        for pp in np.linspace(0.0, min(1.0, float(delta)), 101):
            best_p = max(best_p, tail_prob_at_pair(float(pp), 0.0))

    return float(min(1.0, max(0.0, best_p)))


def invert_trinomial_lcb(n_pos: int, n_neg: int, n_tot: int, alpha_target: float) -> float:
    lo, hi = -0.50, 0.50
    if exact_trinomial_supremum_pvalue(n_pos, n_neg, n_tot, lo) >= alpha_target:
        return lo
    for _ in range(38):
        mid = 0.5 * (lo + hi)
        pv = exact_trinomial_supremum_pvalue(n_pos, n_neg, n_tot, mid)
        if pv < alpha_target:
            lo = mid
        else:
            hi = mid
    return lo


def evaluate_fwer_split(
    *,
    track_label: str,
    records: list[dict[str, Any]],
    sim_data: dict[str, np.ndarray],
    policy_model: dict[str, Any],
    boot_seed: int,
    fwer_alpha_budget: float = 0.12,
    is_cal_certification: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    z = sim_data["z"]
    confs = sim_data["confs"]
    errs = sim_data["errs"]
    n = len(records)

    actions, fwer_losses, pair_errs = apply_f1_to_f7_policies(z, confs, errs, policy_model)

    eta_bonf = 0.025 / 7.0
    per_policy: dict[str, dict[str, Any]] = {}
    for pname, loss_vec in fwer_losses.items():
        k_err = int(np.round(loss_vec.sum()))
        ucb_bonf = clopper_pearson_one_sided_ucb(k_err, n, eta_bonf)
        ucb_unadj = clopper_pearson_one_sided_ucb(k_err, n, 0.025)
        per_policy[pname] = {
            "n_units": n,
            "k_fwer_errors": k_err,
            "empirical_fwer": float(k_err) / float(n),
            "clopper_pearson_ucb975_unadjusted": ucb_unadj,
            "clopper_pearson_ucb_bonferroni_7policies": ucb_bonf,
            "certified_le_012_bonferroni": bool(ucb_bonf <= float(fwer_alpha_budget)),
            "action_pair_counts": [int(np.sum(actions[pname] == pid)) for pid in range(3)],
        }

    if is_cal_certification:
        return {
            "track_label": track_label,
            "n_units": n,
            "bonferroni_eta_per_policy": eta_bonf,
            "fwer_threshold": fwer_alpha_budget,
            "marginal_field_error_rates": [float(errs[:, j].mean()) for j in range(3)],
            "pair_joint_fwer_rates": [float(pair_errs[:, pid].mean()) for pid in range(3)],
            "policies": per_policy,
        }, []

    # Full paired evaluation of F7 against all 5 marginal/fixed baselines F1..F5 (and F6 diagnostic)
    f7_loss = fwer_losses["F7_Joint_Error_Logistic_Regression"]
    baselines_5 = [
        "F1_Global_Marginal_Top2",
        "F2_Template_Conditional_Marginal_Top2",
        "F3_Sample_Calibrated_Marginal_Top2",
        "F4_Sample_Conditional_Independence_Top2",
        "F5_Best_Fixed_Field_Pair",
    ]
    comparisons: dict[str, Any] = {}
    p_at_1pp_for_holm: dict[str, float] = {}
    p_at_0pp_for_holm: dict[str, float] = {}

    for idx_b, bname in enumerate(baselines_5 + ["F6_Template_Joint_Error_Lookup_Table"]):
        b_loss = fwer_losses[bname]
        diff = b_loss - f7_loss  # in {-1, 0, +1}
        n_pos = int(np.sum(diff > 0.5))
        n_neg = int(np.sum(diff < -0.5))
        n_zero = n - n_pos - n_neg
        p_sup_1pp = exact_trinomial_supremum_pvalue(n_pos, n_neg, n, 0.01)
        p_sup_0pp = exact_trinomial_supremum_pvalue(n_pos, n_neg, n, 0.00)
        lcb95_ind = invert_trinomial_lcb(n_pos, n_neg, n, 0.025)
        lcb95_sim5 = invert_trinomial_lcb(n_pos, n_neg, n, 0.025 / 5.0)
        boot_b = paired_bootstrap_r10(diff, seed=int(boot_seed) + idx_b * 100, num_boot=10000)
        sf_b = exact_weighted_signflip_test_r10(diff, delta=0.0, scale_factor=1000, cap=1000)

        # Template-stratified paired difference
        by_template = {}
        for zv in (0, 1):
            mz = z == zv
            by_template[f"Z={zv}"] = {
                "n": int(mz.sum()),
                "baseline_fwer": float(b_loss[mz].mean()) if np.any(mz) else 0.0,
                "f7_fwer": float(f7_loss[mz].mean()) if np.any(mz) else 0.0,
                "paired_gain": float(diff[mz].mean()) if np.any(mz) else 0.0,
            }

        comparisons[bname] = {
            "n_pos_f7_better": n_pos,
            "n_neg_baseline_better": n_neg,
            "n_zero_tied": n_zero,
            "discordant_fraction": float(n_pos + n_neg) / float(n),
            "paired_fwer_reduction": float(diff.mean()),
            "paired_fwer_reduction_pp": float(diff.mean() * 100.0),
            "trinomial_supremum_p_gt_1pp": p_sup_1pp,
            "trinomial_supremum_p_gt_0pp": p_sup_0pp,
            "trinomial_lcb_one_sided_0025": lcb95_ind,
            "trinomial_simultaneous_5baseline_lcb_0005": lcb95_sim5,
            "bootstrap": boot_b,
            "signflip_gt_0": sf_b,
            "by_template": by_template,
        }
        if bname in baselines_5:
            p_at_1pp_for_holm[bname] = p_sup_1pp
            p_at_0pp_for_holm[bname] = p_sup_0pp

    holm_1pp = holm_bonferroni_family_r10(p_at_1pp_for_holm, alpha_one_sided=0.025)
    holm_0pp = holm_bonferroni_family_r10(p_at_0pp_for_holm, alpha_one_sided=0.025)

    # Subgroup & Mixture-CVaR safety audit (Z=1 minority/majority split)
    safety_audit = None
    if int(np.sum(z == 1)) > 0 and int(np.sum(z == 0)) > 0:
        is_min = (z == 1) if int(np.sum(z == 1)) <= int(np.sum(z == 0)) else (z == 0)
        safety_audit = subgroup_and_mixture_cvar_safety_audit_r10(
            static_protocols={
                "F1_Global_Marginal_Top2": fwer_losses["F1_Global_Marginal_Top2"],
                "F5_Best_Fixed_Field_Pair": fwer_losses["F5_Best_Fixed_Field_Pair"],
            },
            real_adaptive_protocols={
                "F2_Template_Conditional_Marginal_Top2": fwer_losses["F2_Template_Conditional_Marginal_Top2"],
                "F3_Sample_Calibrated_Marginal_Top2": fwer_losses["F3_Sample_Calibrated_Marginal_Top2"],
                "F4_Sample_Conditional_Independence_Top2": fwer_losses["F4_Sample_Conditional_Independence_Top2"],
                "F6_Template_Joint_Error_Lookup_Table": fwer_losses["F6_Template_Joint_Error_Lookup_Table"],
                "F7_Joint_Error_Logistic_Regression": fwer_losses["F7_Joint_Error_Logistic_Regression"],
            },
            is_minority=is_min,
            proposed_name="F7_Joint_Error_Logistic_Regression",
            reference_static_name="F1_Global_Marginal_Top2",
        )

    csv_rows: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        csv_rows.append(
            {
                "source_id": r["source_id"],
                "split_role": r["split_role"],
                "template_z": int(z[i]),
                "conf_1": float(confs[i, 0]),
                "conf_2": float(confs[i, 1]),
                "conf_3": float(confs[i, 2]),
                "err_field_1": int(errs[i, 0]),
                "err_field_2": int(errs[i, 1]),
                "err_field_3": int(errs[i, 2]),
                "act_F1": int(actions["F1_Global_Marginal_Top2"][i]),
                "act_F2": int(actions["F2_Template_Conditional_Marginal_Top2"][i]),
                "act_F3": int(actions["F3_Sample_Calibrated_Marginal_Top2"][i]),
                "act_F4": int(actions["F4_Sample_Conditional_Independence_Top2"][i]),
                "act_F5": int(actions["F5_Best_Fixed_Field_Pair"][i]),
                "act_F6": int(actions["F6_Template_Joint_Error_Lookup_Table"][i]),
                "act_F7": int(actions["F7_Joint_Error_Logistic_Regression"][i]),
                "fwer_F1": int(round(fwer_losses["F1_Global_Marginal_Top2"][i])),
                "fwer_F2": int(round(fwer_losses["F2_Template_Conditional_Marginal_Top2"][i])),
                "fwer_F3": int(round(fwer_losses["F3_Sample_Calibrated_Marginal_Top2"][i])),
                "fwer_F4": int(round(fwer_losses["F4_Sample_Conditional_Independence_Top2"][i])),
                "fwer_F5": int(round(fwer_losses["F5_Best_Fixed_Field_Pair"][i])),
                "fwer_F6": int(round(fwer_losses["F6_Template_Joint_Error_Lookup_Table"][i])),
                "fwer_F7": int(round(fwer_losses["F7_Joint_Error_Logistic_Regression"][i])),
            }
        )

    return {
        "track_label": track_label,
        "n_units": n,
        "marginal_field_error_rates": [float(errs[:, j].mean()) for j in range(3)],
        "pair_joint_fwer_rates": [float(pair_errs[:, pid].mean()) for pid in range(3)],
        "policies": per_policy,
        "f7_vs_baselines": comparisons,
        "holm_5baselines_gt_1pp": holm_1pp,
        "holm_5baselines_gt_0pp": holm_0pp,
        "subgroup_and_mixture_cvar_safety_audit": safety_audit,
    }, csv_rows


def run_dev() -> dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ret_dev_path = MANIFEST_DIR / "retail352_fwer_dev.json"
    iso_dev_path = MANIFEST_DIR / "isolet54_fwer_dev.json"
    cert_path = REPO_ROOT / CERT_REL_PATH

    ret_dev = json.loads(ret_dev_path.read_text(encoding="utf-8"))
    iso_dev = json.loads(iso_dev_path.read_text(encoding="utf-8"))
    cert = json.loads(cert_path.read_text(encoding="utf-8"))

    verify_manifest_descriptor_r10(ret_dev, EXPECTED_RETAIL_DESCRIPTOR, dataset_label="retail352_fwer_dev")
    verify_manifest_descriptor_r10(iso_dev, EXPECTED_ISOLET_DESCRIPTOR, dataset_label="isolet54_fwer_dev")
    verify_manifest_descriptor_r10(
        cert["descriptors"]["retail352_fwer"], EXPECTED_RETAIL_DESCRIPTOR, dataset_label="cert.retail352_fwer"
    )
    verify_manifest_descriptor_r10(
        cert["descriptors"]["isolet54_fwer"], EXPECTED_ISOLET_DESCRIPTOR, dataset_label="cert.isolet54_fwer"
    )

    used_seeds = dict(REGISTERED_SEEDS_R10_02)
    seed_ledger = verify_seed_ledger_r10(REGISTERED_SEEDS_R10_02, used_seeds)

    fh_check = verify_frechet_hoeffding_fwer_supremum()

    fit_median_lines = float(np.median([float(r["invoice_valid_line_count"]) for r in ret_dev["fit"]]))
    retail_ch = {
        "n_char_slots": 10,
        "sigma_good": 0.30,
        "sigma_bad": 0.56,
        "ocr_softmax_beta": 1.35,
    }
    ret_sim_fit = simulate_retail_glyph_ocr_split(
        ret_dev["fit"],
        fit_median_lines=fit_median_lines,
        n_slots=retail_ch["n_char_slots"],
        sigma_good=retail_ch["sigma_good"],
        sigma_bad=retail_ch["sigma_bad"],
        ocr_beta=retail_ch["ocr_softmax_beta"],
        seed=seed_ledger["retail352_channel_fading_fit"],
    )
    ret_sim_cal = simulate_retail_glyph_ocr_split(
        ret_dev["cal"],
        fit_median_lines=fit_median_lines,
        n_slots=retail_ch["n_char_slots"],
        sigma_good=retail_ch["sigma_good"],
        sigma_bad=retail_ch["sigma_bad"],
        ocr_beta=retail_ch["ocr_softmax_beta"],
        seed=seed_ledger["retail352_channel_fading_cal"],
    )
    ret_sim_val = simulate_retail_glyph_ocr_split(
        ret_dev["val"],
        fit_median_lines=fit_median_lines,
        n_slots=retail_ch["n_char_slots"],
        sigma_good=retail_ch["sigma_good"],
        sigma_bad=retail_ch["sigma_bad"],
        ocr_beta=retail_ch["ocr_softmax_beta"],
        seed=seed_ledger["retail352_channel_fading_val"],
    )

    iso_front = fit_isolet_frontend(iso_dev["fit"])
    iso_sim_fit = simulate_isolet_tribit_split(iso_dev["fit"], iso_front, seed=seed_ledger["isolet54_channel_fading_fit"])
    iso_sim_cal = simulate_isolet_tribit_split(iso_dev["cal"], iso_front, seed=seed_ledger["isolet54_channel_fading_cal"])
    iso_sim_val = simulate_isolet_tribit_split(iso_dev["val"], iso_front, seed=seed_ledger["isolet54_channel_fading_val"])

    ret_policy = fit_f1_to_f7_policies(ret_sim_fit["z"], ret_sim_fit["confs"], ret_sim_fit["errs"])
    iso_policy = fit_f1_to_f7_policies(iso_sim_fit["z"], iso_sim_fit["confs"], iso_sim_fit["errs"])

    frozen_obj = {
        "experiment_id": "EXP-R10-02",
        "retail_fit_median_line_count": fit_median_lines,
        "retail_channel_params": retail_ch,
        "isolet_frontend_params": iso_front,
        "policy_models": {
            "retail352_fwer": ret_policy,
            "isolet54_fwer": iso_policy,
        },
    }
    validate_frozen_schema_r10(frozen_obj, FROZEN_SCHEMA_R10_02)
    frozen_path = OUT_DIR / "frozen_dev_params.json"
    frozen_path.write_text(json.dumps(frozen_obj, indent=2) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)

    ret_cal_cert, _ = evaluate_fwer_split(
        track_label="retail352_fwer_cal_certification",
        records=ret_dev["cal"],
        sim_data=ret_sim_cal,
        policy_model=ret_policy,
        boot_seed=seed_ledger["retail352_boot_f7_vs_baselines"],
        is_cal_certification=True,
    )
    ret_val_sum, ret_val_rows = evaluate_fwer_split(
        track_label="retail352_fwer_val_primary",
        records=ret_dev["val"],
        sim_data=ret_sim_val,
        policy_model=ret_policy,
        boot_seed=seed_ledger["retail352_boot_f7_vs_baselines"],
        is_cal_certification=False,
    )

    iso_cal_cert, _ = evaluate_fwer_split(
        track_label="isolet54_fwer_cal_diagnostic",
        records=iso_dev["cal"],
        sim_data=iso_sim_cal,
        policy_model=iso_policy,
        boot_seed=seed_ledger["isolet54_boot_f7_vs_baselines"],
        is_cal_certification=True,
    )
    iso_val_sum, iso_val_rows = evaluate_fwer_split(
        track_label="isolet54_fwer_val_companion",
        records=iso_dev["val"],
        sim_data=iso_sim_val,
        policy_model=iso_policy,
        boot_seed=seed_ledger["isolet54_boot_f7_vs_baselines"],
        is_cal_certification=False,
    )

    ret_csv_sha = write_lossless_csv_r10(OUT_DIR / "per_source_metrics_retail352_fwer_dev.csv", ret_val_rows)
    iso_csv_sha = write_lossless_csv_r10(OUT_DIR / "per_source_metrics_isolet54_fwer_dev.csv", iso_val_rows)

    # Separated uncertainty ledger on F3 (calibrated marginal) vs F7 (joint)
    _, ret_fit_losses, _ = apply_f1_to_f7_policies(
        ret_sim_fit["z"], ret_sim_fit["confs"], ret_sim_fit["errs"], ret_policy
    )
    fit_f3_r = float(ret_fit_losses["F3_Sample_Calibrated_Marginal_Top2"].mean())
    fit_f7_r = float(ret_fit_losses["F7_Joint_Error_Logistic_Regression"].mean())
    c_f3 = ret_val_sum["f7_vs_baselines"]["F3_Sample_Calibrated_Marginal_Top2"]
    separated_ledger = build_separated_uncertainty_ledger_r10(
        train_best_static_dual_primal_bounds=(fit_f3_r, fit_f3_r),
        train_proposed_dual_primal_bounds=(fit_f7_r, fit_f7_r),
        val_frozen_delta_mean=c_f3["paired_fwer_reduction"],
        val_bootstrap_ci95=(c_f3["bootstrap"]["ci95_low"], c_f3["bootstrap"]["ci95_high"]),
        scale_to_pp=True,
    )

    baselines_5 = [
        "F1_Global_Marginal_Top2",
        "F2_Template_Conditional_Marginal_Top2",
        "F3_Sample_Calibrated_Marginal_Top2",
        "F4_Sample_Conditional_Independence_Top2",
        "F5_Best_Fixed_Field_Pair",
    ]
    f7_cal_ok = bool(ret_cal_cert["policies"]["F7_Joint_Error_Logistic_Regression"]["certified_le_012_bonferroni"])
    beats_all_5_pt = all(ret_val_sum["f7_vs_baselines"][b]["paired_fwer_reduction"] > 0.0 for b in baselines_5)
    all_5_holm_1pp = all(ret_val_sum["holm_5baselines_gt_1pp"][b]["holm_rejected"] for b in baselines_5)
    c_f1_tpl = ret_val_sum["f7_vs_baselines"]["F1_Global_Marginal_Top2"]["by_template"]
    tpl_nonneg = bool(c_f1_tpl["Z=0"]["paired_gain"] >= -1e-12 and c_f1_tpl["Z=1"]["paired_gain"] >= -1e-12)
    iso_f6_f7_best = min(
        iso_val_sum["policies"]["F6_Template_Joint_Error_Lookup_Table"]["empirical_fwer"],
        iso_val_sum["policies"]["F7_Joint_Error_Logistic_Regression"]["empirical_fwer"],
    )
    iso_dir_ok = bool(iso_f6_f7_best <= iso_val_sum["policies"]["F1_Global_Marginal_Top2"]["empirical_fwer"] + 1e-12)

    gates = {
        "g1_frechet_hoeffding_fwer_supremum_exact": bool(fh_check["exact_ok"]),
        "g2_f7_cal_clopper_pearson_fwer_certified_le_012": f7_cal_ok,
        "g3_f7_beats_all_five_baselines_point": beats_all_5_pt,
        "g4_trinomial_holm_simultaneous_lcb_ge_1pp": all_5_holm_1pp,
        "g5_both_templates_nonnegative_no_single_template_artifact": tpl_nonneg,
        "g6_companion_isolet54_directional_consistency": iso_dir_ok,
    }
    holdout_eligible = all(gates[k] for k in REQUIRED_GATES_R10_02)

    # Worst adjusted p across the 5 mandatory baselines for Round 10 family Holm check
    family_p_one_sided = max(float(ret_val_sum["holm_5baselines_gt_1pp"][b]["holm_adjusted_p"]) for b in baselines_5)

    summary = {
        "experiment_id": "EXP-R10-02",
        "split": "dev",
        "runtime_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "seed_ledger": seed_ledger,
        "frechet_hoeffding_supremum_verification": fh_check,
        "retail352_cal_certification": ret_cal_cert,
        "retail352_val_primary": ret_val_sum,
        "isolet54_cal_diagnostic": iso_cal_cert,
        "isolet54_val_companion": iso_val_sum,
        "separated_uncertainty_ledger_f3_vs_f7_pp": separated_ledger,
        "gates": gates,
        "holdout_eligible": holdout_eligible,
        "family_primary_p_one_sided": family_p_one_sided,
        "holm_single_preview": holm_bonferroni_family_r10({"EXP-R10-02": family_p_one_sided}, alpha_one_sided=0.025),
        "provenance": {
            "frozen_params_sha256": frozen_sha,
            "retail352_fwer_dev_manifest_sha256": sha256_file(ret_dev_path),
            "isolet54_fwer_dev_manifest_sha256": sha256_file(iso_dev_path),
            "retail352_fwer_val_csv_sha256": ret_csv_sha,
            "isolet54_fwer_val_csv_sha256": iso_csv_sha,
        },
    }
    (OUT_DIR / "summary_dev.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment_id": "EXP-R10-02",
                "split": "dev",
                "gates": gates,
                "holdout_eligible": holdout_eligible,
                "retail_cal_f7_ucb": ret_cal_cert["policies"]["F7_Joint_Error_Logistic_Regression"][
                    "clopper_pearson_ucb_bonferroni_7policies"
                ],
                "retail_val_fwer_by_policy": {
                    k: round(v["empirical_fwer"] * 100.0, 3) for k, v in ret_val_sum["policies"].items()
                },
                "f7_vs_f3_gain_pp": c_f3["paired_fwer_reduction_pp"],
            },
            indent=2,
        )
    )
    return summary


def run_confirm_holdout(
    *,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_retail_holdout_sha256: str | None,
    expected_isolet_holdout_sha256: str | None,
) -> dict[str, Any]:
    t0 = time.time()
    frozen_path = OUT_DIR / "frozen_dev_params.json"
    dev_sum_path = OUT_DIR / "summary_dev.json"
    peer_r10_01_sum = (
        REPO_ROOT / "rounds/round10/experiments/exp_r10_01_channel_noise_generative_kernel/summary_dev.json"
    )
    peers = {"EXP-R10-01": peer_r10_01_sum} if peer_r10_01_sum.is_file() else None

    gate_ret = enforce_r10_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split="confirm_holdout",
        experiment_id="EXP-R10-02",
        cert_rel_path=CERT_REL_PATH,
        dev_summary_path=dev_sum_path,
        required_gate_keys=REQUIRED_GATES_R10_02,
        frozen_params_path=frozen_path,
        frozen_schema=FROZEN_SCHEMA_R10_02,
        dev_provenance_files={
            "retail352_fwer_dev_manifest_sha256": MANIFEST_DIR / "retail352_fwer_dev.json",
            "isolet54_fwer_dev_manifest_sha256": MANIFEST_DIR / "isolet54_fwer_dev.json",
            "retail352_fwer_val_csv_sha256": OUT_DIR / "per_source_metrics_retail352_fwer_dev.csv",
            "isolet54_fwer_val_csv_sha256": OUT_DIR / "per_source_metrics_isolet54_fwer_dev.csv",
        },
        dev_manifest_cert_keys={
            "retail352_fwer_dev_manifest_sha256": "retail352_fwer_dev",
            "isolet54_fwer_dev_manifest_sha256": "isolet54_fwer_dev",
        },
        consumption_lock_path=OUT_DIR / ".confirm_holdout_retail352_fwer_consumed.lock",
        shared_dataset_lock_path=MANIFEST_DIR / ".retail352_fwer_confirm_holdout_consumed.lock",
        holdout_manifest_path=MANIFEST_DIR / "retail352_fwer_confirm_holdout.json",
        anchor_key_in_cert="retail352_fwer_confirm_holdout",
        watched_rel_paths=[
            "rounds/round10/protocols/R10_S4_PREREGISTERED_PROTOCOL.md",
            "experiments/exp_r10_02_fwer_selective_field_display/run_exp_r10_02.py",
            "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/summary_dev.json",
            "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/frozen_dev_params.json",
            "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/per_source_metrics_retail352_fwer_dev.csv",
            "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/per_source_metrics_isolet54_fwer_dev.csv",
        ],
        expected_git_commit=expected_git_commit,
        expected_frozen_sha256=expected_frozen_sha256,
        expected_holdout_manifest_sha256=expected_retail_holdout_sha256,
        family_p_extractor=lambda s: float(s["family_primary_p_one_sided"]),
        family_peer_dev_summaries=peers,
        alpha_one_sided=0.025,
    )

    gate_iso = enforce_r10_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split="confirm_holdout",
        experiment_id="EXP-R10-02",
        cert_rel_path=CERT_REL_PATH,
        dev_summary_path=dev_sum_path,
        required_gate_keys=REQUIRED_GATES_R10_02,
        frozen_params_path=frozen_path,
        frozen_schema=FROZEN_SCHEMA_R10_02,
        dev_provenance_files={
            "retail352_fwer_dev_manifest_sha256": MANIFEST_DIR / "retail352_fwer_dev.json",
            "isolet54_fwer_dev_manifest_sha256": MANIFEST_DIR / "isolet54_fwer_dev.json",
            "retail352_fwer_val_csv_sha256": OUT_DIR / "per_source_metrics_retail352_fwer_dev.csv",
            "isolet54_fwer_val_csv_sha256": OUT_DIR / "per_source_metrics_isolet54_fwer_dev.csv",
        },
        dev_manifest_cert_keys={
            "retail352_fwer_dev_manifest_sha256": "retail352_fwer_dev",
            "isolet54_fwer_dev_manifest_sha256": "isolet54_fwer_dev",
        },
        consumption_lock_path=OUT_DIR / ".confirm_holdout_isolet54_fwer_consumed.lock",
        shared_dataset_lock_path=MANIFEST_DIR / ".isolet54_fwer_confirm_holdout_consumed.lock",
        holdout_manifest_path=MANIFEST_DIR / "isolet54_fwer_confirm_holdout.json",
        anchor_key_in_cert="isolet54_fwer_confirm_holdout",
        watched_rel_paths=[
            "rounds/round10/protocols/R10_S4_PREREGISTERED_PROTOCOL.md",
            "experiments/exp_r10_02_fwer_selective_field_display/run_exp_r10_02.py",
            "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/summary_dev.json",
            "rounds/round10/experiments/exp_r10_02_fwer_selective_field_display/frozen_dev_params.json",
        ],
        expected_git_commit=expected_git_commit,
        expected_frozen_sha256=expected_frozen_sha256,
        expected_holdout_manifest_sha256=expected_isolet_holdout_sha256,
        family_p_extractor=lambda s: float(s["family_primary_p_one_sided"]),
        family_peer_dev_summaries=peers,
        alpha_one_sided=0.025,
    )

    frozen_obj = json.loads(frozen_path.read_text(encoding="utf-8"))
    ret_hold = json.loads((MANIFEST_DIR / "retail352_fwer_confirm_holdout.json").read_text(encoding="utf-8"))
    iso_hold = json.loads((MANIFEST_DIR / "isolet54_fwer_confirm_holdout.json").read_text(encoding="utf-8"))

    ch = frozen_obj["retail_channel_params"]
    ret_sim_hold = simulate_retail_glyph_ocr_split(
        ret_hold["confirm_holdout"],
        fit_median_lines=float(frozen_obj["retail_fit_median_line_count"]),
        n_slots=int(ch["n_char_slots"]),
        sigma_good=float(ch["sigma_good"]),
        sigma_bad=float(ch["sigma_bad"]),
        ocr_beta=float(ch["ocr_softmax_beta"]),
        seed=REGISTERED_SEEDS_R10_02["retail352_channel_fading_confirm_holdout"],
    )
    iso_sim_hold = simulate_isolet_tribit_split(
        iso_hold["confirm_holdout"],
        frozen_obj["isolet_frontend_params"],
        seed=REGISTERED_SEEDS_R10_02["isolet54_channel_fading_confirm_holdout"],
    )

    ret_hold_sum, ret_hold_rows = evaluate_fwer_split(
        track_label="retail352_fwer_confirm_holdout",
        records=ret_hold["confirm_holdout"],
        sim_data=ret_sim_hold,
        policy_model=frozen_obj["policy_models"]["retail352_fwer"],
        boot_seed=REGISTERED_SEEDS_R10_02["retail352_boot_f7_vs_baselines"],
        is_cal_certification=False,
    )
    iso_hold_sum, iso_hold_rows = evaluate_fwer_split(
        track_label="isolet54_fwer_confirm_holdout",
        records=iso_hold["confirm_holdout"],
        sim_data=iso_sim_hold,
        policy_model=frozen_obj["policy_models"]["isolet54_fwer"],
        boot_seed=REGISTERED_SEEDS_R10_02["isolet54_boot_f7_vs_baselines"],
        is_cal_certification=False,
    )

    ret_csv_sha = write_lossless_csv_r10(OUT_DIR / "per_source_metrics_retail352_fwer_confirm_holdout.csv", ret_hold_rows)
    iso_csv_sha = write_lossless_csv_r10(OUT_DIR / "per_source_metrics_isolet54_fwer_confirm_holdout.csv", iso_hold_rows)

    out = {
        "experiment_id": "EXP-R10-02",
        "split": "confirm_holdout",
        "runtime_seconds": round(time.time() - t0, 3),
        "gate_receipts": {"retail352_fwer": gate_ret, "isolet54_fwer": gate_iso},
        "retail352_fwer_confirm_holdout": ret_hold_sum,
        "isolet54_fwer_confirm_holdout": iso_hold_sum,
        "provenance": {
            "retail352_fwer_confirm_csv_sha256": ret_csv_sha,
            "isolet54_fwer_confirm_csv_sha256": iso_csv_sha,
        },
    }
    (OUT_DIR / "summary_confirm_holdout.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment_id": "EXP-R10-02", "split": "confirm_holdout", "done": True}, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=None)
    parser.add_argument("--expected-companion-holdout-manifest-sha256", default=None)
    args = parser.parse_args()

    if args.mode == "dev":
        run_dev()
    else:
        run_confirm_holdout(
            expected_git_commit=args.expected_git_commit,
            expected_frozen_sha256=args.expected_frozen_sha256,
            expected_retail_holdout_sha256=args.expected_holdout_manifest_sha256,
            expected_isolet_holdout_sha256=args.expected_companion_holdout_manifest_sha256,
        )


if __name__ == "__main__":
    main()
