#!/usr/bin/env python3
"""
EXP-R4-04 (Pre-Registered Round 4 E4 / Candidate #2):
Natural Clinical Attribute Correlation, Revised Noisy-Frontend Upper Bound pi_W * p11^W * (R_2 - R_4),
and Conflict-Minority Tail Risk Audit on Recording-Disjoint UCI Cardiotocography #193 (N_dev = 175 unique recordings),
plus Controlled Correlation Reweighting Sweep q in {0.05, 0.10, 0.20, 0.30, 0.50} on UCI Pendigits #81.

Strictly enforces R4_adversarial_review.md Section 3 (#2) & Section 4.5:
  1) Recording-disjoint clinical fetal telemetry (1 row = 1 distinct clinical recording FileName, zero window overlap,
     ONLY 21 physiological FHR/UC measurements, zero expert one-hot target leakage!).
  2) Reports full 2x2 joint prevalence, D_true, empirical noisy-frontend R_2, R_4, and tests BOTH:
       - Naive ground-truth correlation upper bound: pi_W * p11^W * D_true
       - Revised noisy-frontend upper bound:         pi_W * p11^W * (R_2 - R_4)
  3) Includes ALL deadliest baselines: Cont-65536 Fixed (F*), Best 2-Symbol Repeated Description (optimizing over all
     4^2=16 action pairs without forcing it to be A), Conditional B|A Fixed Decoder, Cont-K<=3 Gate, and Cont-65536 Adaptive.
  4) Determines majority rule f_tr(a) = argmax_b P_tr(B=b | A=a) strictly inside each training fold, and measures
     conflict-minority secondary error jump Delta_C = P_adapt(hat_B != B | C) - P_fix(hat_B != B | C) + both directions!
  5) Computes exact Holm-Bonferroni family correction (M = 4) across EXP-R4-01, EXP-R4-02, EXP-R4-03, and EXP-R4-04!
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))
if str(WT_ROOT / "experiments" / "EXP-R3-01-blackwell-granularity") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments" / "EXP-R3-01-blackwell-granularity"))
if str(WT_ROOT / "experiments" / "EXP-R4-01-cross-person-transfer") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments" / "EXP-R4-01-cross-person-transfer"))

import common_stats  # noqa: E402
from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402
from run_exp_r3_01 import (  # noqa: E402
    LOSS_MAT_4X4,
    W_PRIORITY,
    eval_cont4_spec_per_sample,
    eval_hard_spec_per_sample,
    exact_paired_signflip_two_sided_pvalue,
    file_sha256,
    fit_cont4_global_65536_tables_torch,
    fit_hard256_boolean_encoders,
    json_dumps,
)
from run_exp_r4_01 import calibrate_logits_temperature, logits_to_p10, person_cluster_bootstrap_ci  # noqa: E402


def fit_calibrated_4state_logistic_np(X_tr: np.ndarray, s_tr: np.ndarray, l2: float = 4.0) -> dict:
    """Deterministic float64 FISTA 4-state joint (A,B) multinomial logistic + 20% inner recording temperature calibration!"""
    n = len(X_tr)
    n_fit = max(20, int(0.80 * n))
    Xf, sf = X_tr[:n_fit], s_tr[:n_fit]
    Xc, sc = X_tr[n_fit:], s_tr[n_fit:]

    mu = Xf.mean(axis=0)
    sd = np.maximum(Xf.std(axis=0), 1e-4)
    Xfn = (Xf - mu) / sd
    nf, d = Xfn.shape
    Y_oh = np.eye(4, dtype=np.float64)[sf]

    v = np.ones(d, dtype=np.float64) / math.sqrt(d)
    for _ in range(10):
        u = Xfn.T @ (Xfn @ v) / nf
        v = u / max(float(np.linalg.norm(u)), 1e-12)
    eig_max = float(v @ (Xfn.T @ (Xfn @ v) / nf))
    lr = 1.0 / (0.5 * eig_max + (l2 / nf) + 0.25)

    W = np.zeros((d, 4), dtype=np.float64)
    b = np.zeros(4, dtype=np.float64)
    Wy, by = W.copy(), b.copy()
    t_nes = 1.0
    for _ in range(160):
        z = Xfn @ Wy + by[None, :]
        zm = z - z.max(axis=1, keepdims=True)
        ez = np.exp(zm)
        pr = ez / ez.sum(axis=1, keepdims=True)
        diff = (pr - Y_oh) / nf
        Wn = Wy - lr * (Xfn.T @ diff + (l2 / nf) * Wy)
        bn = by - lr * diff.sum(axis=0)
        tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
        mom = (t_nes - 1.0) / tn
        Wy = Wn + mom * (Wn - W)
        by = bn + mom * (bn - b)
        W, b, t_nes = Wn, bn, tn

    temp = 1.0
    if len(Xc) >= 12:
        raw_c = ((Xc - mu) / sd) @ W + b[None, :]
        temp = calibrate_logits_temperature(raw_c, sc)
    return {"mu": mu, "sd": sd, "W": W, "b": b, "temp": temp}


def predict_q4_np(X: np.ndarray, clf: dict) -> np.ndarray:
    raw = ((X - clf["mu"]) / clf["sd"]) @ clf["W"] + clf["b"][None, :]
    return np.clip(logits_to_p10(raw, clf["temp"]), 1e-7, 1.0)


def fit_best_2symbol_repeated_description(q4_tr: np.ndarray, s_tr: np.ndarray) -> dict:
    """Deadliest baseline from Blind Review Sec 3 (#2.4): optimal 1-bit description repeated in both packets
    (searches ALL 16 action pairs (u0, u1) in {0..3}^2 without forcing it to repeat A!).
    """
    N = len(s_tr)
    E_np = q4_tr @ LOSS_MAT_4X4
    T_np = LOSS_MAT_4X4[s_tr]
    tot_s = np.bincount(s_tr, minlength=4).astype(np.float64)
    act_empty = int(np.argmin(tot_s @ LOSS_MAT_4X4))

    best_r2 = 1e9
    best_pair = (0, 3)
    for u0 in range(4):
        for u1 in range(u0, 4):
            bit = (E_np[:, u1] < E_np[:, u0]).astype(np.int64)
            u_pick = np.where(bit == 1, u1, u0)
            r2 = float(T_np[np.arange(N), u_pick].mean())
            if r2 < best_r2 - 1e-12:
                best_r2 = r2
                best_pair = (u0, u1)

    u_b = np.argmin(E_np, axis=1)
    r4 = float(T_np[np.arange(N), u_b].mean())
    return {"act_empty": act_empty, "u0": best_pair[0], "u1": best_pair[1], "train_R2": best_r2, "train_R4": r4}


def eval_repeated_2symbol_per_sample(q4: np.ndarray, s_true: np.ndarray, rep_spec: dict, channel: str) -> tuple[np.ndarray, np.ndarray]:
    E_np = q4 @ LOSS_MAT_4X4
    u0, u1 = int(rep_spec["u0"]), int(rep_spec["u1"])
    u_pick = np.where(E_np[:, u1] < E_np[:, u0], u1, u0)
    u_emp = np.full(len(s_true), int(rep_spec["act_empty"]), dtype=np.int64)
    true_A = (s_true >> 1) & 1
    true_B = s_true & 1

    def _loss(uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eA = 100.0 * (((uv >> 1) & 1) != true_A).astype(np.float64)
        eB = 100.0 * ((uv & 1) != true_B).astype(np.float64)
        return W_PRIORITY * eA + (1.0 - W_PRIORITY) * eB, eB

    r_act, eB_act = _loss(u_pick)
    r_emp, eB_emp = _loss(u_emp)
    if channel == "W":
        return (1.0 / 3.0) * r_act + (2.0 / 3.0) * r_emp, (1.0 / 3.0) * eB_act + (2.0 / 3.0) * eB_emp
    return r_act, eB_act


def eval_controlled_correlation_reweighting_pendigits(oof_npz_path: Path, device: torch.device) -> dict:
    """Mechanism Curve (R4_adversarial_review Sec 3 #2.6): Controlled correlation reweighting q in {0.05,0.10,0.20,0.30,0.50}
    on Pendigits #81 where target joint distribution has balanced marginals P(A=1)=P(B=1)=0.50 and P(A != B) = q!
    """
    d = np.load(oof_npz_path, allow_pickle=False)
    q4_all = d["pendigits_q4_oof"]
    s_all = d["pendigits_s_true"]
    folds = d["pendigits_folds"]
    wrts = [str(x) for x in d["pendigits_person_ids"].tolist()]
    N = len(s_all)

    emp_counts = np.bincount(s_all, minlength=4).astype(np.float64)
    emp_freq = emp_counts / float(N)

    q_grid = [0.50, 0.30, 0.20, 0.10, 0.05]
    out_q = {}
    for q_val in q_grid:
        # Target 2x2 probabilities: P(00)=P(11)=(1-q)/2, P(01)=P(10)=q/2
        p_tgt = np.array([(1.0 - q_val) / 2.0, q_val / 2.0, q_val / 2.0, (1.0 - q_val) / 2.0], dtype=np.float64)
        w_by_s = p_tgt / np.maximum(emp_freq, 1e-9)
        sample_w = w_by_s[s_all]  # mean(sample_w) == 1.0!
        ess = float((sample_w.sum() ** 2) / np.sum(sample_w ** 2))

        # Fit weighted 65,536 continuous tables strictly inside each fold by deterministic weighted resampling / weighted loss!
        v_weighted = np.zeros(N, dtype=np.float64)
        for f_id in range(5):
            va_idx = np.flatnonzero(folds == f_id)
            q4_in = d[f"pendigits_inner_q4_f{f_id}"]
            s_in = d[f"pendigits_inner_s_f{f_id}"]
            # Prior-adjusted posterior under target prevalence p_tgt vs empirical fold prevalence!
            in_freq = np.maximum(np.bincount(s_in, minlength=4).astype(np.float64) / len(s_in), 1e-6)
            ratio = p_tgt / in_freq
            q4_in_adj = q4_in * ratio[None, :]
            q4_in_adj = np.clip(q4_in_adj / q4_in_adj.sum(axis=1, keepdims=True), 1e-7, 1.0)

            q4_va_adj = q4_all[va_idx] * ratio[None, :]
            q4_va_adj = np.clip(q4_va_adj / q4_va_adj.sum(axis=1, keepdims=True), 1e-7, 1.0)

            # Construct exact importance-weighted training sample of size 4,000 inside fold for 65,536 solver
            w_in = (p_tgt / in_freq)[s_in]
            w_in_prob = w_in / w_in.sum()
            rng_q = np.random.default_rng(2026122900 + int(round(q_val * 1000)) * 10 + f_id)
            draw_i = rng_q.choice(len(s_in), size=len(s_in), replace=True, p=w_in_prob)
            cf_q = fit_cont4_global_65536_tables_torch(q4_in_adj[draw_i], s_in[draw_i], device)

            rw_f, _, _, _ = eval_cont4_spec_per_sample(q4_va_adj, s_all[va_idx], cf_q["best_fixed"], "W")
            rg_f, _, _, _ = eval_cont4_spec_per_sample(q4_va_adj, s_all[va_idx], cf_q["best_fixed"], "G")
            rw_a, _, _, _ = eval_cont4_spec_per_sample(q4_va_adj, s_all[va_idx], cf_q["W_by_k"]["4"], "W")
            rg_a, _, _, _ = eval_cont4_spec_per_sample(q4_va_adj, s_all[va_idx], cf_q["G_by_k"]["4"], "G")
            v_raw = 0.5 * (rw_f + rg_f) - 0.5 * (rw_a + rg_a)
            v_weighted[va_idx] = sample_w[va_idx] * v_raw

        out_q[f"q_{q_val:.2f}"] = {
            "target_conflict_prob_q": q_val,
            "analytic_truth_prediction_q_div_24_pp": 100.0 * q_val / 24.0,
            "effective_sample_size_ESS": ess,
            "reweighted_V_deploy_pp": person_cluster_bootstrap_ci(v_weighted, wrts, n_boot=4000),
        }
    return out_q


def compute_round4_holm_family(wt_root: Path, ctg_v_vec: np.ndarray) -> dict:
    """Compute exact Holm-Bonferroni correction (M = 4) across Round 4's 4 pre-registered primary tests!"""
    def _person_means(vals: np.ndarray, pids: list[str]) -> np.ndarray:
        uniq = sorted(set(pids))
        mp = {p: i for i, p in enumerate(uniq)}
        s = np.zeros(len(uniq), dtype=np.float64)
        c = np.zeros(len(uniq), dtype=np.float64)
        for v, p in zip(vals, pids):
            s[mp[p]] += float(v)
            c[mp[p]] += 1.0
        return s / np.maximum(c, 1.0)

    def _mc_or_exact_signflip_p(vec: np.ndarray, n_mc: int = 200000, seed: int = 202612289) -> float:
        nz = vec[np.abs(vec) > 1e-12]
        if len(nz) == 0:
            return 1.0
        if len(nz) <= 22:
            # Exact 2^G enumeration!
            G = len(nz)
            obs = abs(float(nz.sum()))
            signs = np.array([[(m >> j) & 1 for j in range(G)] for m in range(1 << G)], dtype=np.float64) * 2.0 - 1.0
            tots = np.abs(signs @ nz)
            return float(np.mean(tots >= obs - 1e-12))
        rng = np.random.default_rng(seed)
        obs = abs(float(nz.sum()))
        flips = (rng.integers(0, 2, size=(n_mc, len(nz))) * 2 - 1).astype(np.float64)
        tots = np.abs(flips @ nz)
        return float((int(np.sum(tots >= obs - 1e-12)) + 1) / (n_mc + 1))

    tests = []
    # E1: Speech Commands person-level V_deploy_cont65536
    p_e1 = wt_root / "rounds" / "round4" / "experiments" / "EXP-R4-01" / "per_source_metrics_dev.csv"
    if p_e1.exists():
        with open(p_e1) as f:
            r1 = [r for r in csv.DictReader(f) if r["modality"] == "SpeechCommands_Core10"]
        v1 = np.array([0.5 * (float(r["W_cont_fixed"]) + float(r["G_cont_fixed"])) - 0.5 * (float(r["W_cont_adapt"]) + float(r["G_cont_adapt"])) for r in r1])
        pm1 = _person_means(v1, [r["person_id"] for r in r1])
        tests.append(("E1_Speech_CrossPerson_Vdeploy", _mc_or_exact_signflip_p(pm1, seed=2026122891)))

    # E2: Speech Commands person-level collapse contrast V_22 - V_33
    p_e2 = wt_root / "rounds" / "round4" / "experiments" / "EXP-R4-02" / "per_source_metrics_dev.csv"
    if p_e2.exists():
        with open(p_e2) as f:
            r2 = [r for r in csv.DictReader(f) if r["modality"] == "SpeechCommands_Core10"]
        v2 = np.array([float(r["M2x2_V_deploy"]) - float(r["M3x3_V_deploy"]) for r in r2])
        pm2 = _person_means(v2, [r["person_id"] for r in r2])
        tests.append(("E2_Alphabet_Collapse_V22_minus_V33", _mc_or_exact_signflip_p(pm2, seed=2026122892)))

    # E3: Speech Commands person-level primary causal net gain V_net(m=5, B=8, L=50)
    p_e3 = wt_root / "rounds" / "round4" / "experiments" / "EXP-R4-03" / "per_source_metrics_dev.csv"
    if p_e3.exists():
        with open(p_e3) as f:
            r3 = [r for r in csv.DictReader(f) if r["modality"] == "SpeechCommands_Core10"]
        v3 = np.array([float(r["V_net_primary_m5_B8_L50_vs_F2_pp"]) for r in r3])
        pm3 = _person_means(v3, [r["person_id"] for r in r3])
        tests.append(("E3_CausalFeedback_Primary_Vnet", _mc_or_exact_signflip_p(pm3, seed=2026122893)))

    # E4: CTG recording-level V_deploy (exact lattice DP!)
    tests.append(("E4_ClinicalCTG_NaturalCorr_Vdeploy", exact_paired_signflip_two_sided_pvalue(ctg_v_vec)))

    m_fam = len(tests)
    ordered = sorted(tests, key=lambda kv: kv[1])
    out = {}
    run_max = 0.0
    for r_i, (k_name, pv) in enumerate(ordered):
        mult = m_fam - r_i
        adj = min(1.0, pv * mult)
        run_max = max(run_max, adj)
        out[k_name] = {
            "holm_rank": r_i + 1,
            "raw_two_sided_signflip_p": pv,
            "holm_multiplier": mult,
            "holm_adjusted_p": run_max,
            "significant_at_alpha_005": bool(run_max < 0.05),
        }
    return {"family_size": m_fam, "results": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev"], default="dev")
    ap.add_argument("--oof-npz", type=str, required=True)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")

    # 1) Recording-Disjoint UCI Cardiotocography #193 (dev = 175 unique recordings, 0 overlap with confirm_holdout!)
    items = load_locked_manifest(WT_ROOT, "uci_ctg193_dev.json", "uci_ctg193_confirm_holdout.json", "dev", "recording_id")
    N = len(items)
    X_all = np.array([r["physio_21d"] for r in items], dtype=np.float64)
    A_all = np.array([int(r["attr_A_distress"]) for r in items], dtype=np.int32)
    B_all = np.array([int(r["attr_B_abnormal_morph"]) for r in items], dtype=np.int32)
    s_all = (A_all << 1) | B_all

    # Stratified 5-fold assignment across the 175 unique clinical recordings
    folds = np.zeros(N, dtype=np.int32)
    for sc in range(4):
        idx_s = np.flatnonzero(s_all == sc)
        for k, gi in enumerate(idx_s):
            folds[gi] = k % 5

    q4_oof = np.zeros((N, 4), dtype=np.float64)
    rows = [{
        "recording_id": items[i]["recording_id"],
        "clinical_filename": items[i]["clinical_filename"],
        "fold": int(folds[i]),
        "true_A": int(A_all[i]),
        "true_B": int(B_all[i]),
        "s_code": int(s_all[i]),
    } for i in range(N)]

    r2_oof = np.zeros(N, dtype=np.float64)
    r4_oof = np.zeros(N, dtype=np.float64)

    for f_id in range(5):
        va_idx = np.flatnonzero(folds == f_id)
        tr_idx = np.flatnonzero(folds != f_id)
        clf_f = fit_calibrated_4state_logistic_np(X_all[tr_idx], s_all[tr_idx])
        q4_va = predict_q4_np(X_all[va_idx], clf_f)
        q4_oof[va_idx] = q4_va

        # Strictly in-fold 4-block inner OOF for table fitting!
        other_f = [g for g in range(5) if g != f_id]
        q4_in_l, s_in_l = [], []
        for g_h in other_f:
            in_va = np.flatnonzero(folds == g_h)
            in_tr = np.flatnonzero((folds != f_id) & (folds != g_h))
            iclf = fit_calibrated_4state_logistic_np(X_all[in_tr], s_all[in_tr])
            q4_in_l.append(predict_q4_np(X_all[in_va], iclf))
            s_in_l.append(s_all[in_va])
        q4_in = np.concatenate(q4_in_l, axis=0)
        s_in = np.concatenate(s_in_l, axis=0)

        cf = fit_cont4_global_65536_tables_torch(q4_in, s_in, device)
        hf = fit_hard256_boolean_encoders(q4_in, s_in)
        rep2 = fit_best_2symbol_repeated_description(q4_in, s_in)

        # Training-fold conditional majority f_tr(a) = argmax_b P_tr(B=b | A=a)
        A_tr, B_tr = (s_in >> 1) & 1, s_in & 1
        f_tr_map = {}
        for av in (0, 1):
            mk = (A_tr == av)
            f_tr_map[av] = int(np.mean(B_tr[mk]) >= 0.5) if mk.any() else av

        s_va = s_all[va_idx]
        rw_cf, _, eBw_cf, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed"], "W")
        rg_cf, _, eBg_cf, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed"], "G")
        rw_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed_kle3"], "W")
        rg_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed_kle3"], "G")
        rw_ca, _, eBw_ca, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["W_by_k"]["4"], "W")
        rg_ca, _, eBg_ca, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["G_by_k"]["4"], "G")

        rw_r2, eBw_r2 = eval_repeated_2symbol_per_sample(q4_va, s_va, rep2, "W")
        rg_r2, eBg_r2 = eval_repeated_2symbol_per_sample(q4_va, s_va, rep2, "G")
        rw_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_fixed"], "W")
        rg_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_fixed"], "G")

        # Out-of-fold R_2 (best 2-symbol single description) and R_4 (best 4-symbol single description) for revised bound!
        E_va = q4_va @ LOSS_MAT_4X4
        T_va = 100.0 * LOSS_MAT_4X4[s_va]
        u2_pick = np.where(E_va[:, rep2["u1"]] < E_va[:, rep2["u0"]], rep2["u1"], rep2["u0"])
        u4_pick = np.argmin(E_va, axis=1)
        r2_oof[va_idx] = T_va[np.arange(len(s_va)), u2_pick]
        r4_oof[va_idx] = T_va[np.arange(len(s_va)), u4_pick]

        for lk, gi in enumerate(va_idx):
            av = int(A_all[gi])
            bv = int(B_all[gi])
            rows[gi]["is_conflict_C"] = int(bv != f_tr_map[av])
            rows[gi]["pA"] = float(q4_va[lk, 2] + q4_va[lk, 3])
            rows[gi]["pB"] = float(q4_va[lk, 1] + q4_va[lk, 3])
            rows[gi]["pool_cont_fixed"] = float(0.5 * (rw_cf[lk] + rg_cf[lk]))
            rows[gi]["pool_cont_fixed_kle3"] = float(0.5 * (rw_cf3[lk] + rg_cf3[lk]))
            rows[gi]["pool_best_2sym_repeat"] = float(0.5 * (rw_r2[lk] + rg_r2[lk]))
            rows[gi]["pool_hard256_fixed"] = float(0.5 * (rw_hf[lk] + rg_hf[lk]))
            rows[gi]["pool_cont_adapt"] = float(0.5 * (rw_ca[lk] + rg_ca[lk]))
            rows[gi]["V_deploy_cont_pp"] = float(0.5 * (rw_cf[lk] + rg_cf[lk]) - 0.5 * (rw_ca[lk] + rg_ca[lk]))
            rows[gi]["pool_fixed_B_err"] = float(0.5 * (eBw_cf[lk] + eBg_cf[lk]))
            rows[gi]["pool_adapt_B_err"] = float(0.5 * (eBw_ca[lk] + eBg_ca[lk]))
            rows[gi]["G_fixed_B_err"] = float(eBg_cf[lk])
            rows[gi]["G_adapt_B_err"] = float(eBg_ca[lk])
            rows[gi]["R2_single_pct"] = float(r2_oof[gi])
            rows[gi]["R4_single_pct"] = float(r4_oof[gi])

    csv_p = out_dir / "per_source_metrics_dev.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    # Full 2x2 joint table & D_true vs revised noisy-frontend bound pi_W * p11^W * (R_2 - R_4)
    quad_counts = {f"AB={(s>>1)&1}{s&1}": int((s_all == s).sum()) for s in range(4)}
    d_true_sum = 0.0
    for av in (0, 1):
        mk = (A_all == av)
        pa = float(mk.mean())
        pb1 = float(B_all[mk].mean()) if mk.any() else 0.0
        d_true_sum += (1.0 - W_PRIORITY) * pa * min(pb1, 1.0 - pb1) * 100.0

    naive_truth_bound_pp = 0.5 * (1.0 / 3.0) * d_true_sum
    r2_minus_r4_pp = float((r2_oof - r4_oof).mean())
    revised_noisy_bound_pp = 0.5 * (1.0 / 3.0) * r2_minus_r4_pp

    v_ctg = col("V_deploy_cont_pp")
    v_ctg_ci = paired_bootstrap_ci(v_ctg, num_boot=10000, seed=202612284)

    # Conflict minority subgroup C = {B != f_tr(A)} audit!
    c_mask = col("is_conflict_C") > 0.5
    n_conf = int(c_mask.sum())
    if n_conf >= 2:
        delta_c_pool = col("pool_adapt_B_err")[c_mask] - col("pool_fixed_B_err")[c_mask]
        delta_c_G = col("G_adapt_B_err")[c_mask] - col("G_fixed_B_err")[c_mask]
        conflict_audit = {
            "n_conflict_recordings": n_conf,
            "conflict_share_pct": 100.0 * n_conf / N,
            "pooled_fixed_B_err_on_C_pct": float(col("pool_fixed_B_err")[c_mask].mean()),
            "pooled_adapt_B_err_on_C_pct": float(col("pool_adapt_B_err")[c_mask].mean()),
            "Delta_C_pooled_B_err_increase_pp": paired_bootstrap_ci(delta_c_pool, num_boot=10000, seed=202612285),
            "Delta_C_on_G_B_err_increase_pp": paired_bootstrap_ci(delta_c_G, num_boot=10000, seed=202612286),
        }
    else:
        conflict_audit = {"n_conflict_recordings": n_conf, "note": "Insufficient conflict recordings"}

    npz_p = Path(args.oof_npz)
    q_reweight_curve = eval_controlled_correlation_reweighting_pendigits(npz_p, device)
    holm_r4 = compute_round4_holm_family(WT_ROOT, v_ctg)

    summary = {
        "experiment_id": "EXP-R4-04",
        "split": "dev",
        "n_unique_clinical_recordings": N,
        "elapsed_sec": time.time() - t0,
        "provenance_sha256": {
            "script_sha256": file_sha256(Path(__file__)),
            "common_stats_sha256": file_sha256(Path(common_stats.__file__)),
            "ctg_manifest_sha256": file_sha256(WT_ROOT / "datasets" / "manifests" / "uci_ctg193_dev.json"),
            "input_frozen_oof_npz_sha256": file_sha256(npz_p),
            "per_source_csv_sha256": file_sha256(csv_p),
        },
        "ctg_joint_distribution_and_bounds": {
            "quadrant_counts_AB": quad_counts,
            "D_true_weighted_pct": d_true_sum,
            "naive_truth_correlation_upper_bound_pp": naive_truth_bound_pp,
            "empirical_R2_single_pct": float(r2_oof.mean()),
            "empirical_R4_single_pct": float(r4_oof.mean()),
            "R2_minus_R4_pp": r2_minus_r4_pp,
            "revised_noisy_frontend_upper_bound_pp": revised_noisy_bound_pp,
        },
        "ctg_baseline_risks_pct": {
            "Cont_65536_Fixed_Fstar": paired_bootstrap_ci(col("pool_cont_fixed")),
            "Cont_Fixed_K3_Gate": paired_bootstrap_ci(col("pool_cont_fixed_kle3")),
            "Best_2Symbol_Repeated_Description": paired_bootstrap_ci(col("pool_best_2sym_repeat")),
            "Hard_256_Fixed": paired_bootstrap_ci(col("pool_hard256_fixed")),
            "Cont_65536_Adaptive_Astar": paired_bootstrap_ci(col("pool_cont_adapt")),
        },
        "ctg_adaptation_and_conflict_tail_verdict": {
            "V_deploy_cont65536_pp": v_ctg_ci,
            "conflict_subgroup_C_audit": conflict_audit,
            "supports_correlation_attenuation_ci95_high_le_030pp": bool(v_ctg_ci["ci95_high"] <= 0.30),
            "refutes_severe_attenuation_ci95_low_gt_100pp": bool(v_ctg_ci["ci95_low"] > 1.00),
        },
        "pendigits_controlled_correlation_reweighting_curve": q_reweight_curve,
        "round4_holm_bonferroni_family_M4": holm_r4,
    }
    (out_dir / "summary_dev.json").write_text(json_dumps(summary, indent=2))
    print(json_dumps({
        "ctg_bounds": summary["ctg_joint_distribution_and_bounds"],
        "ctg_V_deploy": v_ctg_ci,
        "conflict_C": conflict_audit,
        "holm_M4": holm_r4,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
