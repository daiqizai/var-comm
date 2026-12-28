"""All 8 pre-registered 27 B fusion rules (M1..M8), pairwise MaxEnt IPF, and third-order moment diagnostics."""

from __future__ import annotations

import math
import numpy as np
from scipy.special import expit

from features_models import fit_l2_logistic
from wire import dequantize_logodds_u8, MODE_HARD_1BIT, MODE_SOFT_8BIT, unpack_witness_packet_no_slot


FUSION_METHODS = (
    "M1_BestSingleWitness_Chow",
    "M2_FixedPair_Minimax",
    "M3_RandomPair_Symmetric",
    "M4_Hard_Majority_UnanimityFirst",
    "M5_Hard_NaiveBayes_Indep",
    "M6_Hard_PairwiseMaxEnt",
    "M7_Hard_8State_EmpBayes",
    "M8_Soft8bit_LogOdds_Fusion",
)


def compute_third_order_error_anatomy(hard_votes_n3: np.ndarray, y_true: np.ndarray) -> dict:
    """Exact empirical 1st/2nd/3rd-order error moments, Frechet bounds [t_min, t_max], t_rev, r_U, and r_S."""
    errs = (hard_votes_n3 != y_true[:, None]).astype(np.float64)  # (N, 3)
    p1, p2, p3 = [float(np.mean(errs[:, k])) for k in range(3)]
    p12 = float(np.mean(errs[:, 0] * errs[:, 1]))
    p13 = float(np.mean(errs[:, 0] * errs[:, 2]))
    p23 = float(np.mean(errs[:, 1] * errs[:, 2]))
    t_emp = float(np.mean(errs[:, 0] * errs[:, 1] * errs[:, 2]))

    s1 = p1 + p2 + p3
    s2 = p12 + p13 + p23
    u_const = 1.0 - s1 + s2

    t_min = max(0.0, p12 + p13 - p1, p12 + p23 - p2, p13 + p23 - p3)
    t_max = min(p12, p13, p23, u_const)
    t_rev = (u_const * s2) / (1.0 + 2.0 * u_const) if (1.0 + 2.0 * u_const) > 1e-12 else 1.0

    err_sum = np.sum(errs, axis=1)
    unan_mask = (err_sum == 0.0) | (err_sum == 3.0)
    split_mask = ~unan_mask
    maj_err = (err_sum >= 2.0).astype(np.float64)

    p_unan = float(np.mean(unan_mask))
    p_split = float(np.mean(split_mask))
    r_u = float(np.mean(maj_err[unan_mask])) if np.any(unan_mask) else 0.0
    r_s = float(np.mean(maj_err[split_mask])) if np.any(split_mask) else 0.0

    # Pairwise Pearson correlations
    def _corr(a: int, b: int) -> float:
        va = max(p1 if a == 0 else (p2 if a == 1 else p3), 1e-12)
        vb = max(p1 if b == 0 else (p2 if b == 1 else p3), 1e-12)
        pab = p12 if (a, b) == (0, 1) else (p13 if (a, b) == (0, 2) else p23)
        pa = [p1, p2, p3][a]
        pb = [p1, p2, p3][b]
        denom = math.sqrt(max(pa * (1.0 - pa) * pb * (1.0 - pb), 1e-18))
        return (pab - pa * pb) / denom

    return {
        "n_patients": int(len(y_true)),
        "p_single_errors": [round(p1, 6), round(p2, 6), round(p3, 6)],
        "p_pairwise_errors": {"p12": round(p12, 6), "p13": round(p13, 6), "p23": round(p23, 6)},
        "pairwise_error_correlations": {
            "rho12": round(_corr(0, 1), 6),
            "rho13": round(_corr(0, 2), 6),
            "rho23": round(_corr(1, 2), 6),
        },
        "s1": round(s1, 6),
        "s2": round(s2, 6),
        "U_unanimity_prob": round(u_const, 6),
        "split_prob_1_minus_U": round(p_split, 6),
        "frechet_t_min": round(t_min, 6),
        "frechet_t_max": round(t_max, 6),
        "t_rev_threshold": round(t_rev, 6),
        "t_emp_observed": round(t_emp, 6),
        "reversal_mathematically_feasible_given_1st_2nd_moments": bool(t_max > t_rev + 1e-12),
        "natural_reversal_observed_t_emp_gt_t_rev": bool(t_emp > t_rev + 1e-12),
        "r_U_unanimity_error_rate": round(r_u, 6),
        "r_S_split_error_rate": round(r_s, 6),
        "delta_dissent_rU_minus_rS": round(r_u - r_s, 6),
        "full_majority_error_rate_no_abstention": round(float(np.mean(maj_err)), 6),
    }


def _fit_pairwise_maxent_joint16(hard_cal: np.ndarray, y_cal: np.ndarray, n_iters: int = 250) -> np.ndarray:
    """Iterative Proportional Fitting (IPF) on 16-state (Y, Y1, Y2, Y3) matching all 2-way marginals (zero 3-way/4-way interaction!)."""
    # Empirical 16-cell table with tiny 0.05 smoothing for strict positivity (Csiszar I-projection guarantee)
    emp = np.full((2, 2, 2, 2), 0.05, dtype=np.float64)
    for y, (b1, b2, b3) in zip(y_cal.tolist(), hard_cal.tolist()):
        emp[int(y), int(b1), int(b2), int(b3)] += 1.0
    emp /= float(np.sum(emp))

    q = np.full((2, 2, 2, 2), 1.0 / 16.0, dtype=np.float64)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    all_axes = {0, 1, 2, 3}

    for _ in range(n_iters):
        max_chg = 0.0
        for ax_a, ax_b in pairs:
            sum_axes = tuple(sorted(all_axes - {ax_a, ax_b}))
            target_2d = np.sum(emp, axis=sum_axes, keepdims=True)
            cur_2d = np.maximum(np.sum(q, axis=sum_axes, keepdims=True), 1e-18)
            ratio = target_2d / cur_2d
            q_new = q * ratio
            max_chg = max(max_chg, float(np.max(np.abs(q_new - q))))
            q = q_new
        if max_chg < 1e-13:
            break
    q /= float(np.sum(q))
    return q


def fit_fusion_parameters_on_dev_cal(
    hard_pkts_cal: list[tuple[bytes, bytes, bytes]],
    soft_pkts_cal: list[tuple[bytes, bytes, bytes]],
    y_cal: np.ndarray,
) -> dict:
    """Fit all fusion tables & combiners strictly from decoded dev_cal 9 B packets."""
    n_cal = len(y_cal)
    hard_cal = np.empty((n_cal, 3), dtype=np.int32)
    soft_cal = np.empty((n_cal, 3), dtype=np.float64)

    for i in range(n_cal):
        for k in range(3):
            wid_h, mode_h, pay_h = unpack_witness_packet_no_slot(hard_pkts_cal[i][k])
            wid_s, mode_s, pay_s = unpack_witness_packet_no_slot(soft_pkts_cal[i][k])
            assert wid_h == k + 1 and mode_h == MODE_HARD_1BIT
            assert wid_s == k + 1 and mode_s == MODE_SOFT_8BIT
            hard_cal[i, k] = pay_h
            soft_cal[i, k] = dequantize_logodds_u8(pay_s)

    # 1. Single-witness hard posteriors P(Y=1 | Y_k = b)
    single_post = np.zeros((3, 2), dtype=np.float64)
    for k in range(3):
        for b in (0, 1):
            m = hard_cal[:, k] == b
            single_post[k, b] = (float(np.sum(y_cal[m])) + 0.25) / (float(np.sum(m)) + 0.5)

    # 2. Pairwise unanimity posteriors for M2_FixedPair_Minimax
    pairs = ((0, 1), (0, 2), (1, 2))
    pair_unan_err = {}
    for j, k in pairs:
        agree = hard_cal[:, j] == hard_cal[:, k]
        err_on_agree = float(np.sum((hard_cal[agree, j] != y_cal[agree]))) + 0.25
        tot_agree = float(np.sum(agree)) + 0.5
        pair_unan_err[(j, k)] = {
            "agree_frac": float(np.mean(agree)),
            "cond_err_given_agree": err_on_agree / tot_agree,
        }

    # 3. Monotone shell error rates for M4_Hard_Majority_UnanimityFirst
    vote_sum = np.sum(hard_cal, axis=1)
    maj_vote = (vote_sum >= 2).astype(int)
    unan_m = (vote_sum == 0) | (vote_sum == 3)
    split_m = ~unan_m
    r_u_cal = (float(np.sum(maj_vote[unan_m] != y_cal[unan_m])) + 0.25) / (float(np.sum(unan_m)) + 0.5)
    r_s_cal = (float(np.sum(maj_vote[split_m] != y_cal[split_m])) + 0.25) / (float(np.sum(split_m)) + 0.5)

    # 4. Naive Bayes class-conditional likelihoods P(Y_k = 1 | Y = y) for M5
    prior_y1 = (float(np.sum(y_cal == 1)) + 0.5) / (float(n_cal) + 1.0)
    nb_p1_given_y = np.zeros((2, 3), dtype=np.float64)
    for yv in (0, 1):
        my = y_cal == yv
        for k in range(3):
            nb_p1_given_y[yv, k] = (float(np.sum(hard_cal[my, k] == 1)) + 0.5) / (float(np.sum(my)) + 1.0)

    # 5. Pairwise MaxEnt 16-state joint table for M6 (pure 1st + 2nd order interactions, zero 3-way term!)
    q_maxent16 = _fit_pairwise_maxent_joint16(hard_cal, y_cal)
    post_maxent8 = np.zeros((2, 2, 2), dtype=np.float64)
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                p0 = q_maxent16[0, b1, b2, b3]
                p1 = q_maxent16[1, b1, b2, b3]
                post_maxent8[b1, b2, b3] = p1 / max(p0 + p1, 1e-18)

    # 6. Full 8-state Empirical Bayes lookup table for M7
    post_emp8 = np.zeros((2, 2, 2), dtype=np.float64)
    counts_emp8 = {}
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                m = (hard_cal[:, 0] == b1) & (hard_cal[:, 1] == b2) & (hard_cal[:, 2] == b3)
                n_m = int(np.sum(m))
                n_y1 = int(np.sum(y_cal[m] == 1))
                post_emp8[b1, b2, b3] = (float(n_y1) + 0.25) / (float(n_m) + 0.5)
                counts_emp8[f"{b1}{b2}{b3}"] = {"n": n_m, "y1": n_y1, "post_y1": round(float(post_emp8[b1, b2, b3]), 6)}

    # 7. Soft 8-bit log-odds combiner for M8_Soft8bit_LogOdds_Fusion (fit on dev_cal quantized 8-bit payloads!)
    w_soft, b_soft = fit_l2_logistic(soft_cal, y_cal, l2_reg=0.5)

    return {
        "single_post": single_post,
        "pair_unan_err": pair_unan_err,
        "r_u_cal": r_u_cal,
        "r_s_cal": r_s_cal,
        "prior_y1": prior_y1,
        "nb_p1_given_y": nb_p1_given_y,
        "post_maxent8": post_maxent8,
        "post_emp8": post_emp8,
        "counts_emp8_dev_cal": counts_emp8,
        "w_soft": w_soft,
        "b_soft": b_soft,
        "hard_cal": hard_cal,
        "soft_cal": soft_cal,
    }


def select_cost_specific_choices_on_dev_cal(fusion_fit: dict, y_cal: np.ndarray, c_cost: float) -> dict:
    """Select best single witness (M1), best fixed pair (M2), and best monotone threshold (M4) strictly on dev_cal."""
    hard_cal = fusion_fit["hard_cal"]

    # M1: best single witness k* in {0, 1, 2}
    best_k = 0
    best_k_risk = 1e30
    for k in range(3):
        q = fusion_fit["single_post"][k, hard_cal[:, k]]
        err_cond = np.minimum(q, 1.0 - q)
        acc = err_cond <= c_cost
        yhat = (q >= 0.5).astype(int)
        loss = np.where(acc, (yhat != y_cal).astype(np.float64), c_cost)
        rk = float(np.mean(loss))
        if rk < best_k_risk:
            best_k_risk = rk
            best_k = k

    # M2: best fixed witness pair (j*, k*)
    best_pair = (0, 1)
    best_pair_risk = 1e30
    for j, k in ((0, 1), (0, 2), (1, 2)):
        agree = hard_cal[:, j] == hard_cal[:, k]
        accept_agree = fusion_fit["pair_unan_err"][(j, k)]["cond_err_given_agree"] <= c_cost
        acc = agree & accept_agree
        loss = np.where(acc, (hard_cal[:, j] != y_cal).astype(np.float64), c_cost)
        rp = float(np.mean(loss))
        if rp < best_pair_risk:
            best_pair_risk = rp
            best_pair = (j, k)

    # M4: monotone shell threshold tau in {0: abstain_all, 1: accept_unanimity_only, 2: accept_all_majority}
    vote_sum = np.sum(hard_cal, axis=1)
    maj = (vote_sum >= 2).astype(int)
    unan = (vote_sum == 0) | (vote_sum == 3)
    best_m4_mode = 0
    best_m4_risk = 1e30
    for m4_mode in (0, 1, 2):
        if m4_mode == 0:
            acc = np.zeros(len(y_cal), dtype=bool)
        elif m4_mode == 1:
            acc = unan
        else:
            acc = np.ones(len(y_cal), dtype=bool)
        loss = np.where(acc, (maj != y_cal).astype(np.float64), c_cost)
        rm = float(np.mean(loss))
        if rm < best_m4_risk:
            best_m4_risk = rm
            best_m4_mode = m4_mode

    return {
        "m1_best_witness_idx": best_k,
        "m2_best_pair": best_pair,
        "m2_accept_when_agree": bool(fusion_fit["pair_unan_err"][best_pair]["cond_err_given_agree"] <= c_cost),
        "m4_monotone_mode": best_m4_mode,
    }


def decode_and_fuse_patient_packets(
    hard_pkt_triplet: tuple[bytes, bytes, bytes],
    soft_pkt_triplet: tuple[bytes, bytes, bytes],
    method_name: str,
    c_cost: float,
    fusion_fit: dict,
    cost_choices: dict,
) -> tuple[float, float, float]:
    """Pure-bytes fusion receiver returning (accept_prob, pred_prob_or_vote, expected_loss_without_true_y_needs_y_later).

    Returns (accept_weight in [0,1], hard_pred in {0,1}, posterior_q in [0,1]).
    """
    b = [0, 0, 0]
    for k in range(3):
        wid, mode, pay = unpack_witness_packet_no_slot(hard_pkt_triplet[k])
        assert wid == k + 1 and mode == MODE_HARD_1BIT
        b[k] = pay

    if method_name == "M1_BestSingleWitness_Chow":
        k = cost_choices["m1_best_witness_idx"]
        q = float(fusion_fit["single_post"][k, b[k]])
        acc = 1.0 if min(q, 1.0 - q) <= c_cost else 0.0
        return acc, (1 if q >= 0.5 else 0), q

    if method_name == "M2_FixedPair_Minimax":
        j, k = cost_choices["m2_best_pair"]
        if b[j] == b[k] and cost_choices["m2_accept_when_agree"]:
            return 1.0, b[j], (0.95 if b[j] == 1 else 0.05)
        return 0.0, b[j], 0.5

    if method_name == "M3_RandomPair_Symmetric":
        maj = 1 if (b[0] + b[1] + b[2]) >= 2 else 0
        if b[0] == b[1] == b[2]:
            return 1.0, maj, (0.95 if maj == 1 else 0.05)
        return (1.0 / 3.0), maj, (2.0 / 3.0 if maj == 1 else 1.0 / 3.0)

    if method_name == "M4_Hard_Majority_UnanimityFirst":
        maj = 1 if (b[0] + b[1] + b[2]) >= 2 else 0
        is_unan = b[0] == b[1] == b[2]
        mode4 = cost_choices["m4_monotone_mode"]
        acc = 1.0 if (mode4 == 2 or (mode4 == 1 and is_unan)) else 0.0
        return acc, maj, (0.9 if maj == 1 else 0.1)

    if method_name == "M5_Hard_NaiveBayes_Indep":
        pi1 = fusion_fit["prior_y1"]
        nb = fusion_fit["nb_p1_given_y"]
        l0 = 1.0 - pi1
        l1 = pi1
        for k in range(3):
            l0 *= nb[0, k] if b[k] == 1 else (1.0 - nb[0, k])
            l1 *= nb[1, k] if b[k] == 1 else (1.0 - nb[1, k])
        q = l1 / max(l0 + l1, 1e-18)
        acc = 1.0 if min(q, 1.0 - q) <= c_cost else 0.0
        return acc, (1 if q >= 0.5 else 0), q

    if method_name == "M6_Hard_PairwiseMaxEnt":
        q = float(fusion_fit["post_maxent8"][b[0], b[1], b[2]])
        acc = 1.0 if min(q, 1.0 - q) <= c_cost else 0.0
        return acc, (1 if q >= 0.5 else 0), q

    if method_name == "M7_Hard_8State_EmpBayes":
        q = float(fusion_fit["post_emp8"][b[0], b[1], b[2]])
        acc = 1.0 if min(q, 1.0 - q) <= c_cost else 0.0
        return acc, (1 if q >= 0.5 else 0), q

    if method_name == "M8_Soft8bit_LogOdds_Fusion":
        ells = np.empty(3, dtype=np.float64)
        for k in range(3):
            wid, mode, pay = unpack_witness_packet_no_slot(soft_pkt_triplet[k])
            assert wid == k + 1 and mode == MODE_SOFT_8BIT
            ells[k] = dequantize_logodds_u8(pay)
        z = float(np.dot(ells, fusion_fit["w_soft"]) + fusion_fit["b_soft"])
        q = float(expit(z))
        acc = 1.0 if min(q, 1.0 - q) <= c_cost else 0.0
        return acc, (1 if q >= 0.5 else 0), q

    raise ValueError(f"Unknown fusion method {method_name}")
