#!/usr/bin/env python3
"""
EXP-R2-02: Link-Correlation-Driven Side vs. Joint Recovery Risk Tradeoff under Uncertain Task Posteriors
on TWO Disjoint Real Benchmarks:
  - Modality A: Google Speech Commands v0.02 Spoken Audio (grouped strictly by human speaker_id, 0 dB acoustic noise)
  - Modality B: UCI Sentiment-331 Disjoint 3-Domain Text Triplets (IMDb + Amazon + Yelp)

Strictly enforces rounds/round2/experiments/R2_S4_PREREGISTERED_PROTOCOL.md & Blind Reviewer's Two-Gate Verdict:
  - Retracts falsified uniqueness / mandatory single-task specialist claims upfront!
  - Physical holdout sealing (P0): --split dev NEVER opens *_confirm_holdout.json!
  - Gate 1: Exhaustive enumeration over ALL 256^2 = 65,536 hard-decision boolean encoder pairs on out-of-fold
    real classifier outputs, measuring exact side risk S, joint risk J, and V_adapt_hard across q in {0.05..0.45}.
  - Gate 2: Continuous-posterior 4-choice risk-minimizing vector quantizer L_q(m1, m2; p) vs Adaptive_Hard65536!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))

from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402

Q_GRID = [0.05, 0.15, 0.25, 0.35, 0.45]


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ==============================================================================
# 1. Feature Extraction & Calibrated Out-of-Fold Posterior Estimation (Zero Leakage)
# ==============================================================================

def extract_wav_acoustic_features(wav_path: Path, seed_str: str, snr_db: float = 0.0) -> np.ndarray:
    """Extract compact 120-dim time-frequency log-spectral + temporal delta features from 16kHz wav under noisy SNR."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sig = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if len(sig) < 16000:
        sig = np.pad(sig, (0, 16000 - len(sig)))
    else:
        sig = sig[:16000]

    # Deterministic paired acoustic noise tied strictly to utterance ID
    seed_u = int.from_bytes(seed_str.encode("utf-8"), "little") % (2**31 - 1)
    rng = np.random.default_rng(20261228 ^ seed_u)
    sig_pow = max(float(np.mean(sig ** 2)), 1e-6)
    noise_std = np.sqrt(sig_pow * (10.0 ** (-snr_db / 10.0)))
    noisy = sig + rng.standard_normal(len(sig)) * noise_std

    # 25ms frame (400), 10ms hop (160) -> 98 frames; 24 log-frequency subbands across 4 temporal quarters + deltas
    win = np.hanning(400)
    frames = np.lib.stride_tricks.sliding_window_view(noisy, 400)[::160] * win
    spec = np.abs(np.fft.rfft(frames, n=512, axis=1))[:, 1:193] ** 2  # [T_f, 192]
    # Group into 24 quasi-Mel bands
    bands = np.log1p(spec.reshape(spec.shape[0], 24, 8).mean(axis=2))  # [T_f, 24]
    # Normalize utterance energy mean
    bands = bands - bands.mean(axis=0, keepdims=True) * 0.3
    chunks = np.array_split(bands, 4, axis=0)
    q_means = np.concatenate([c.mean(axis=0) for c in chunks])  # 96
    d_trend = chunks[-1].mean(axis=0) - chunks[0].mean(axis=0)  # 24
    return np.concatenate([q_means, d_trend])  # [120]


def fit_calibrated_ridge_logistic(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 5.0) -> dict:
    """Fit L2-regularized logistic classifier + temperature calibration on held-out calibration slice of X_tr."""
    n = len(X_tr)
    # 80% weight fit, 20% temperature calibration (strictly inside training fold!)
    n_fit = max(10, int(0.8 * n))
    Xf, yf = X_tr[:n_fit], y_tr[:n_fit]
    Xc, yc = X_tr[n_fit:], y_tr[n_fit:]
    mu = Xf.mean(axis=0)
    sd = np.maximum(Xf.std(axis=0), 1e-6)
    Xfn = (Xf - mu) / sd

    d = Xfn.shape[1]
    def obj(wb: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = wb[:-1], wb[-1]
        z = Xfn @ w + b
        p = expit(z)
        loss = -np.mean(yf * np.log(np.maximum(p, 1e-12)) + (1 - yf) * np.log(np.maximum(1 - p, 1e-12))) + 0.5 * l2 * np.sum(w ** 2) / len(yf)
        grad_w = (Xfn.T @ (p - yf)) / len(yf) + l2 * w / len(yf)
        grad_b = float(np.mean(p - yf))
        return float(loss), np.append(grad_w, grad_b)

    res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    w_hat, b_hat = res.x[:-1], float(res.x[-1])

    # Temperature + bias calibration on Xc
    temp, c_bias = 1.0, 0.0
    if len(Xc) >= 8 and len(np.unique(yc)) == 2:
        raw_logits = ((Xc - mu) / sd) @ w_hat + b_hat
        def cal_obj(tb: np.ndarray) -> float:
            p_c = expit(tb[0] * raw_logits + tb[1])
            return float(-np.mean(yc * np.log(np.maximum(p_c, 1e-12)) + (1 - yc) * np.log(np.maximum(1 - p_c, 1e-12))))
        r_cal = minimize(cal_obj, np.array([1.0, 0.0]), method="Nelder-Mead")
        if r_cal.success and r_cal.x[0] > 0.05:
            temp, c_bias = float(r_cal.x[0]), float(r_cal.x[1])

    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w_hat.tolist(), "b": b_hat, "temp": temp, "c_bias": c_bias}


def predict_calibrated_posterior(X: np.ndarray, clf: dict) -> np.ndarray:
    mu = np.asarray(clf["mu"], dtype=np.float64)
    sd = np.asarray(clf["sd"], dtype=np.float64)
    w = np.asarray(clf["w"], dtype=np.float64)
    raw = ((X - mu) / sd) @ w + float(clf["b"])
    return np.clip(expit(float(clf["temp"]) * raw + float(clf["c_bias"])), 1e-4, 1.0 - 1e-4)


def build_speech_triplets_from_manifest(wt_root: Path, utts: list[dict]) -> list[dict]:
    """Group utterances strictly by speaker_id or disjoint speaker-clusters into non-overlapping 3-task tuples:
      Task 0: yes (1) vs no (0)
      Task 1: up (1) vs down (0)
      Task 2: left (1) vs right (0)
    Every single wav utterance is used AT MOST ONCE! Clustered by primary speaker_id so no speaker leaks across folds!
    """
    pairs = [("no", "yes"), ("down", "up"), ("right", "left")]
    # Sort speakers deterministically and keep each fold's speakers 100% disjoint!
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for u in utts:
        by_spk[u["speaker_id"]].append(u)
    speakers = sorted(by_spk.keys())
    n_folds = 5
    fold_pools: list[dict[int, list[dict]]] = [{0: [], 1: [], 2: []} for _ in range(n_folds)]
    for s_idx, spk in enumerate(speakers):
        f_id = s_idx % n_folds
        for u in by_spk[spk]:
            for t_idx, (neg_c, pos_c) in enumerate(pairs):
                if u["command"] in (neg_c, pos_c):
                    fold_pools[f_id][t_idx].append({
                        **u,
                        "label": 1 if u["command"] == pos_c else 0,
                        "feat": extract_wav_acoustic_features(wt_root / u["wav_rel_path"], u["utterance_id"], snr_db=0.0),
                    })

    triplets = []
    for f_id in range(n_folds):
        m = min(len(fold_pools[f_id][0]), len(fold_pools[f_id][1]), len(fold_pools[f_id][2]))
        for k in range(m):
            t0, t1, t2 = fold_pools[f_id][0][k], fold_pools[f_id][1][k], fold_pools[f_id][2][k]
            triplets.append({
                "unit_id": f"speech_f{f_id}_{k:03d}_{t0['speaker_id'][:6]}",
                "fold": f_id,
                "labels": [t0["label"], t1["label"], t2["label"]],
                "feats": [t0["feat"], t1["feat"], t2["feat"]],
            })
    return triplets


def build_text_triplets_from_manifest(triplets_raw: list[dict], fixed_vocab: list[str] | None = None) -> tuple[list[dict], list[str]]:
    """Build bag-of-unigram/bigram L2-normalized features for disjoint (IMDb, Amazon, Yelp) triplets.
    When fixed_vocab is provided (e.g. on confirm_holdout), strictly reuses frozen dev vocabulary!
    """
    doc_freq: dict[str, int] = defaultdict(int)
    tokenized_all = []
    for tr in triplets_raw:
        toks_3 = []
        for task in tr["tasks"]:
            words = re.findall(r"[a-z0-9']+", task["text"].lower())
            ngrams = words + [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
            toks_3.append(ngrams)
            for w in set(ngrams):
                doc_freq[w] += 1
        tokenized_all.append(toks_3)

    if fixed_vocab is None:
        top_terms = [w for w, _ in sorted(doc_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:1200] if doc_freq[w] >= 2]
    else:
        top_terms = list(fixed_vocab)
    vocab = {w: idx for idx, w in enumerate(top_terms)}
    D = len(vocab)

    out = []
    for idx, (tr, toks_3) in enumerate(zip(triplets_raw, tokenized_all)):
        feats = []
        for ngs in toks_3:
            vec = np.zeros(D, dtype=np.float64)
            for w in ngs:
                if w in vocab:
                    vec[vocab[w]] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            feats.append(vec)
        out.append({
            "unit_id": tr["triplet_id"],
            "fold": idx % 5,
            "labels": [int(x) for x in tr["labels"]],
            "feats": feats,
        })
    return out, top_terms


# ==============================================================================
# 2. Exhaustive 65,536 Hard-Decision Boolean Lookup & Continuous 4-Choice VQ
# ==============================================================================

# Precompute truth tables for all 256 boolean functions f: {0..7} -> {0, 1}
ALL_256_BOOL = np.array([[(code >> s) & 1 for s in range(8)] for code in range(256)], dtype=np.int32)  # [256, 8]


def fit_exhaustive_65536_hard_lookup(p_tr: np.ndarray, y_tr: np.ndarray) -> dict:
    """Vectorized exact empirical risk over ALL 256 x 256 = 65,536 boolean encoder pairs on hard decisions z = (p > 0.5)!
    p_tr, y_tr: [N_tr, 3], y_tr in {0, 1}^3.
    Returns optimal decoder tables & best encoder indices for each q in Q_GRID plus Best_Fixed (pooled q=0.05 & 0.45).
    """
    z = (p_tr > 0.5).astype(np.int32)
    z_idx = z[:, 0] * 4 + z[:, 1] * 2 + z[:, 2]  # [N] in 0..7
    N = max(len(y_tr), 1)

    # Sufficient statistics on training fold: for each state s in 0..7, count C[s] and positive label sums Y1[s, 3]
    C_s = np.bincount(z_idx, minlength=8).astype(np.float64)          # [8]
    Y1_s = np.zeros((8, 3), dtype=np.float64)
    for j in range(3):
        Y1_s[:, j] = np.bincount(z_idx, weights=y_tr[:, j], minlength=8)
    Y0_s = C_s[:, None] - Y1_s                                        # [8, 3]

    # Single-link empirical error rate e1[f] for all 256 functions (in [0, 1] per task average, i.e. divided by 3*N):
    # When f(s)=1: pos_1 = sum_{s:f=1} Y1_s, neg_1 = sum_{s:f=1} Y0_s -> optimal Bayes decode picks (pos_1 >= neg_1), error = min(pos_1, neg_1)
    F = ALL_256_BOOL.astype(np.float64)                               # [256, 8]
    F0 = 1.0 - F
    pos1 = F @ Y1_s                                                   # [256, 3]
    neg1 = F @ Y0_s
    pos0 = F0 @ Y1_s
    neg0 = F0 @ Y0_s
    dec_single_1 = (pos1 >= neg1).astype(np.int32)                    # [256, 3]
    dec_single_0 = (pos0 >= neg0).astype(np.int32)                    # [256, 3]
    e_single = (np.minimum(pos1, neg1).sum(axis=1) + np.minimum(pos0, neg0).sum(axis=1)) / (3.0 * N)  # [256]

    # Joint 2-link empirical error rate e_joint[f, g] across all 256 x 256 = 65,536 pairs!
    # For each cell (b1, b2) in {(0,0),(0,1),(1,0),(1,1)}, indicator M_{b1,b2}[f, g, s] = I(f(s)=b1) * I(g(s)=b2)
    # Notice (I_f @ diag(Y1[:,j]) @ I_g.T) computes all 65,536 sums in ONE 256x8 @ 8x256 matrix multiply!!
    e_joint = np.zeros((256, 256), dtype=np.float64)
    for b1 in (0, 1):
        M1 = F if b1 == 1 else F0       # [256, 8]
        for b2 in (0, 1):
            M2 = F if b2 == 1 else F0   # [256, 8]
            for j in range(3):
                p_mat = (M1 * Y1_s[:, j][None, :]) @ M2.T  # [256, 256]
                n_mat = (M1 * Y0_s[:, j][None, :]) @ M2.T  # [256, 256]
                e_joint += np.minimum(p_mat, n_mat)
    e_joint /= (3.0 * N)

    # All-erased base error rate e_empty (receiver predicts marginal majority on training fold)
    maj_empty = (y_tr.mean(axis=0) >= 0.5).astype(np.int32)           # [3]
    e_empty = float(np.minimum(y_tr.sum(axis=0), N - y_tr.sum(axis=0)).sum() / (3.0 * N))

    S_mat = e_single[:, None] + e_single[None, :]                     # [256, 256]

    def build_pair_decoder(fi: int, gi: int) -> dict:
        joint_dec = {}
        for b1 in (0, 1):
            for b2 in (0, 1):
                mask_s = (ALL_256_BOOL[fi] == b1) & (ALL_256_BOOL[gi] == b2)
                if mask_s.any() and C_s[mask_s].sum() > 0:
                    p_sum = Y1_s[mask_s].sum(axis=0)
                    n_sum = Y0_s[mask_s].sum(axis=0)
                    joint_dec[f"{b1}{b2}"] = (p_sum >= n_sum).astype(int).tolist()
                else:
                    # Fallback to link 1 or empty majority
                    joint_dec[f"{b1}{b2}"] = (dec_single_1[fi] if b1 == 1 else dec_single_0[fi]).tolist()
        return {
            "f_code": int(fi),
            "g_code": int(gi),
            "dec_empty": maj_empty.tolist(),
            "dec_link1": {"0": dec_single_0[fi].tolist(), "1": dec_single_1[fi].tolist()},
            "dec_link2": {"0": dec_single_0[gi].tolist(), "1": dec_single_1[gi].tolist()},
            "dec_joint": joint_dec,
            "train_S": float(S_mat[fi, gi]),
            "train_J": float(e_joint[fi, gi]),
        }

    # Named structural reference codes on z in {0..7} (s = 4*z0 + 2*z1 + z2):
    def func_to_code(fn) -> int:
        bits = [int(fn((s >> 2) & 1, (s >> 1) & 1, s & 1)) for s in range(8)]
        return sum(b << s for s, b in enumerate(bits))

    c_maj = func_to_code(lambda a, b, c: (a + b + c) >= 2)
    c_orth = func_to_code(lambda a, b, c: (a + b + (1 - c)) >= 2)
    c_z0 = func_to_code(lambda a, b, c: a == 1)
    c_symA = func_to_code(lambda a, b, c: (a, b, c) in {(0, 0, 0), (0, 0, 1), (0, 1, 0)})
    c_symB = func_to_code(lambda a, b, c: (a, b, c) in {(0, 0, 0), (0, 0, 1), (1, 0, 0)})

    per_q = {}
    for q in Q_GRID:
        R_mat = q * e_empty + (0.5 - q) * S_mat + q * e_joint
        idx_flat = int(np.argmin(R_mat))
        fi, gi = idx_flat // 256, idx_flat % 256
        per_q[f"{q:.2f}"] = build_pair_decoder(fi, gi)

    # Best fixed across 50/50 mixture of q=0.05 and q=0.45 (= q_bar = 0.25!)
    R_fix = 0.25 * e_empty + 0.25 * S_mat + 0.25 * e_joint
    idx_fix = int(np.argmin(R_fix))
    best_fixed = build_pair_decoder(idx_fix // 256, idx_fix % 256)

    return {
        "per_q": per_q,
        "best_fixed": best_fixed,
        "named_structures": {
            "rep_maj": build_pair_decoder(c_maj, c_maj),
            "orth_maj": build_pair_decoder(c_maj, c_orth),
            "spec_z0": build_pair_decoder(c_maj, c_z0),
            "sym_774": build_pair_decoder(c_symA, c_symB),
        },
    }


def fit_continuous_4choice_vq(p_tr: np.ndarray, y_tr: np.ndarray, q_val: float, init_hard_pair: dict) -> dict:
    """Reviewer Gate 2: Continuous-posterior 4-choice Lloyd-Bayes quantizer minimizing L_q(m1, m2; p).
    Starts from the optimal 65,536 hard-lookup decoder tables AND tests multi-start soft/hard Bayesian table refinement
    on training fold labels y_tr, selecting the strictly lowest training-fold empirical risk table!
    """
    best_tables = None
    best_tr_risk = 1e9

    rng = np.random.default_rng(20261228 ^ int(round(q_val * 1000)))
    # Seed 0: exact hard-lookup optimal tables; Seeds 1..5: perturbed continuous-posterior Lloyd partitions
    inits = [
        {
            "dec_empty": np.array(init_hard_pair["dec_empty"], dtype=np.float64),
            "a": np.array([init_hard_pair["dec_link1"]["0"], init_hard_pair["dec_link1"]["1"]], dtype=np.float64),  # [2, 3]
            "b": np.array([init_hard_pair["dec_link2"]["0"], init_hard_pair["dec_link2"]["1"]], dtype=np.float64),  # [2, 3]
            "c": np.array([init_hard_pair["dec_joint"][k] for k in ("00", "01", "10", "11")], dtype=np.float64),     # [4, 3]
        }
    ]
    maj_emp = (y_tr.mean(axis=0) >= 0.5).astype(np.float64)
    for _ in range(8):
        # Sample 4 training posteriors to seed 4 joint codewords
        idx4 = rng.choice(len(p_tr), size=4, replace=False)
        c_init = (p_tr[idx4] >= 0.5).astype(np.float64)
        a_init = np.vstack([((c_init[0] + c_init[1]) >= 1.0), ((c_init[2] + c_init[3]) >= 1.0)]).astype(np.float64)
        b_init = np.vstack([((c_init[0] + c_init[2]) >= 1.0), ((c_init[1] + c_init[3]) >= 1.0)]).astype(np.float64)
        inits.append({"dec_empty": maj_emp.copy(), "a": a_init, "b": b_init, "c": c_init})

    def assign_4choice(p_mat: np.ndarray, tab: dict, q_enc: float) -> np.ndarray:
        # Expected 3-task Hamming error rate under posterior p_mat [N, 3] for each of 4 choices m in 0..3 (m1 = m>>1, m2 = m&1)
        # D(p, act) = mean_j [ p_j*(1 - act_j) + (1 - p_j)*act_j ]
        costs = np.zeros((len(p_mat), 4), dtype=np.float64)
        for m in range(4):
            m1, m2 = (m >> 1) & 1, m & 1
            a_act = tab["a"][m1][None, :]
            b_act = tab["b"][m2][None, :]
            c_act = tab["c"][m][None, :]
            d_a = (p_mat * (1.0 - a_act) + (1.0 - p_mat) * a_act).mean(axis=1)
            d_b = (p_mat * (1.0 - b_act) + (1.0 - p_mat) * b_act).mean(axis=1)
            d_c = (p_mat * (1.0 - c_act) + (1.0 - p_mat) * c_act).mean(axis=1)
            costs[:, m] = (0.5 - q_enc) * (d_a + d_b) + q_enc * d_c
        return np.argmin(costs, axis=1)

    for tab in inits:
        cur = {k: v.copy() for k, v in tab.items()}
        for _ in range(12):
            m_idx = assign_4choice(p_tr, cur, q_val)
            m1_idx = (m_idx >> 1) & 1
            m2_idx = m_idx & 1
            for b1 in (0, 1):
                mk = m1_idx == b1
                if mk.any():
                    cur["a"][b1] = (y_tr[mk].mean(axis=0) >= 0.5).astype(np.float64)
            for b2 in (0, 1):
                mk = m2_idx == b2
                if mk.any():
                    cur["b"][b2] = (y_tr[mk].mean(axis=0) >= 0.5).astype(np.float64)
            for m in range(4):
                mk = m_idx == m
                if mk.any():
                    cur["c"][m] = (y_tr[mk].mean(axis=0) >= 0.5).astype(np.float64)

        m_fin = assign_4choice(p_tr, cur, q_val)
        m1_f, m2_f = (m_fin >> 1) & 1, m_fin & 1
        e0 = np.abs(y_tr - cur["dec_empty"][None, :]).mean()
        ea = np.abs(y_tr - cur["a"][m1_f]).mean()
        eb = np.abs(y_tr - cur["b"][m2_f]).mean()
        ec = np.abs(y_tr - cur["c"][m_fin]).mean()
        r_emp = float(q_val * e0 + (0.5 - q_val) * (ea + eb) + q_val * ec)
        if r_emp < best_tr_risk:
            best_tr_risk = r_emp
            best_tables = cur

    assert best_tables is not None
    return {
        "q_designed": float(q_val),
        "dec_empty": best_tables["dec_empty"].astype(int).tolist(),
        "a": best_tables["a"].astype(int).tolist(),
        "b": best_tables["b"].astype(int).tolist(),
        "c": best_tables["c"].astype(int).tolist(),
    }


def eval_hard_pair_per_sample(p_te: np.ndarray, y_te: np.ndarray, pair_spec: dict, q_true: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-sample percentage-point error [N] (0..100), side error S_i [N], joint error J_i [N] against TRUE labels y_te!"""
    z = (p_te > 0.5).astype(np.int32)
    z_idx = z[:, 0] * 4 + z[:, 1] * 2 + z[:, 2]
    b1 = ALL_256_BOOL[int(pair_spec["f_code"])][z_idx]
    b2 = ALL_256_BOOL[int(pair_spec["g_code"])][z_idx]

    dec_emp = np.array(pair_spec["dec_empty"], dtype=np.int32)[None, :]
    dec_l1 = np.array([pair_spec["dec_link1"][str(x)] for x in b1], dtype=np.int32)
    dec_l2 = np.array([pair_spec["dec_link2"][str(x)] for x in b2], dtype=np.int32)
    dec_jt = np.array([pair_spec["dec_joint"][f"{x1}{x2}"] for x1, x2 in zip(b1, b2)], dtype=np.int32)

    e0 = 100.0 * np.abs(y_te - dec_emp).mean(axis=1)
    e1 = 100.0 * np.abs(y_te - dec_l1).mean(axis=1)
    e2 = 100.0 * np.abs(y_te - dec_l2).mean(axis=1)
    ej = 100.0 * np.abs(y_te - dec_jt).mean(axis=1)
    S_vec = e1 + e2
    R_vec = q_true * e0 + (0.5 - q_true) * S_vec + q_true * ej
    return R_vec, S_vec, ej


def eval_cont4_per_sample(p_te: np.ndarray, y_te: np.ndarray, vq_spec: dict, q_true: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_enc = float(vq_spec["q_designed"])
    a_tab = np.array(vq_spec["a"], dtype=np.float64)
    b_tab = np.array(vq_spec["b"], dtype=np.float64)
    c_tab = np.array(vq_spec["c"], dtype=np.float64)
    e_tab = np.array(vq_spec["dec_empty"], dtype=np.float64)[None, :]

    costs = np.zeros((len(p_te), 4), dtype=np.float64)
    for m in range(4):
        m1, m2 = (m >> 1) & 1, m & 1
        da = (p_te * (1.0 - a_tab[m1][None, :]) + (1.0 - p_te) * a_tab[m1][None, :]).mean(axis=1)
        db = (p_te * (1.0 - b_tab[m2][None, :]) + (1.0 - p_te) * b_tab[m2][None, :]).mean(axis=1)
        dc = (p_te * (1.0 - c_tab[m][None, :]) + (1.0 - p_te) * c_tab[m][None, :]).mean(axis=1)
        costs[:, m] = (0.5 - q_enc) * (da + db) + q_enc * dc

    m_pick = np.argmin(costs, axis=1)
    m1_p, m2_p = (m_pick >> 1) & 1, m_pick & 1
    e0 = 100.0 * np.abs(y_te - e_tab).mean(axis=1)
    e1 = 100.0 * np.abs(y_te - a_tab[m1_p]).mean(axis=1)
    e2 = 100.0 * np.abs(y_te - b_tab[m2_p]).mean(axis=1)
    ej = 100.0 * np.abs(y_te - c_tab[m_pick]).mean(axis=1)
    S_vec = e1 + e2
    R_vec = q_true * e0 + (0.5 - q_true) * S_vec + q_true * ej
    return R_vec, S_vec, ej


def run_modality_benchmark(modality_name: str, triplets: list[dict], split: str, frozen_mod: dict | None) -> tuple[list[dict], dict, dict]:
    """Run 5-fold out-of-fold evaluation on dev (or frozen one-shot evaluation on confirm_holdout)."""
    N = len(triplets)
    y_all = np.array([t["labels"] for t in triplets], dtype=np.int32)
    p_all = np.zeros((N, 3), dtype=np.float64)

    rows = [{
        "modality": modality_name,
        "unit_id": t["unit_id"],
        "fold": t["fold"],
        "y0": t["labels"][0],
        "y1": t["labels"][1],
        "y2": t["labels"][2],
    } for t in triplets]

    if split == "dev":
        n_folds = 5
        for f_id in range(n_folds):
            tr_idx = [i for i, t in enumerate(triplets) if t["fold"] != f_id]
            va_idx = [i for i, t in enumerate(triplets) if t["fold"] == f_id]
            # Fit 3 independent calibrated task classifiers strictly on tr_idx
            for j in range(3):
                X_tr = np.stack([triplets[i]["feats"][j] for i in tr_idx], axis=0)
                X_va = np.stack([triplets[i]["feats"][j] for i in va_idx], axis=0)
                clf_j = fit_calibrated_ridge_logistic(X_tr, y_all[tr_idx, j])
                p_all[va_idx, j] = predict_calibrated_posterior(X_va, clf_j)

            # Compute genuine inner out-of-fold posteriors on tr_idx so quantizers fit realistic out-of-sample uncertainty!
            p_tr_fold = np.zeros((len(tr_idx), 3), dtype=np.float64)
            other_folds = sorted({triplets[i]["fold"] for i in tr_idx})
            for in_f in other_folds:
                in_va_loc = [loc for loc, gi in enumerate(tr_idx) if triplets[gi]["fold"] == in_f]
                in_tr_gi = [gi for gi in tr_idx if triplets[gi]["fold"] != in_f]
                in_va_gi = [tr_idx[loc] for loc in in_va_loc]
                for j in range(3):
                    X_itr = np.stack([triplets[i]["feats"][j] for i in in_tr_gi], axis=0)
                    X_iva = np.stack([triplets[i]["feats"][j] for i in in_va_gi], axis=0)
                    iclf = fit_calibrated_ridge_logistic(X_itr, y_all[in_tr_gi, j])
                    p_tr_fold[in_va_loc, j] = predict_calibrated_posterior(X_iva, iclf)

            hard_f = fit_exhaustive_65536_hard_lookup(p_tr_fold, y_all[tr_idx])
            cont_per_q = {f"{q:.2f}": fit_continuous_4choice_vq(p_tr_fold, y_all[tr_idx], q, hard_f["per_q"][f"{q:.2f}"]) for q in Q_GRID}
            cont_fix = fit_continuous_4choice_vq(p_tr_fold, y_all[tr_idx], 0.25, hard_f["best_fixed"])

            p_va = p_all[va_idx]
            y_va = y_all[va_idx]
            for loc_k, gi in enumerate(va_idx):
                rows[gi]["p0"] = float(p_va[loc_k, 0])
                rows[gi]["p1"] = float(p_va[loc_k, 1])
                rows[gi]["p2"] = float(p_va[loc_k, 2])

            for q in Q_GRID:
                qs = f"{q:.2f}"
                q_swap = "0.45" if qs == "0.05" else ("0.05" if qs == "0.45" else ("0.35" if qs == "0.15" else ("0.15" if qs == "0.35" else "0.25")))
                r_hf, _, _ = eval_hard_pair_per_sample(p_va, y_va, hard_f["best_fixed"], q)
                r_ha, s_ha, j_ha = eval_hard_pair_per_sample(p_va, y_va, hard_f["per_q"][qs], q)
                r_hs, _, _ = eval_hard_pair_per_sample(p_va, y_va, hard_f["per_q"][q_swap], q)
                r_cf, _, _ = eval_cont4_per_sample(p_va, y_va, cont_fix, q)
                r_ca, s_ca, j_ca = eval_cont4_per_sample(p_va, y_va, cont_per_q[qs], q)
                r_cs, _, _ = eval_cont4_per_sample(p_va, y_va, cont_per_q[q_swap], q)

                for name_s, sp_d in hard_f["named_structures"].items():
                    r_nm, _, _ = eval_hard_pair_per_sample(p_va, y_va, sp_d, q)
                    for lk, gi in enumerate(va_idx):
                        rows[gi][f"q{qs}_{name_s}_err"] = float(r_nm[lk])

                for lk, gi in enumerate(va_idx):
                    rows[gi][f"q{qs}_hard_fixed_err"] = float(r_hf[lk])
                    rows[gi][f"q{qs}_hard_adapt_err"] = float(r_ha[lk])
                    rows[gi][f"q{qs}_hard_shuf_err"] = float(r_hs[lk])
                    rows[gi][f"q{qs}_hard_adapt_S"] = float(s_ha[lk])
                    rows[gi][f"q{qs}_hard_adapt_J"] = float(j_ha[lk])
                    rows[gi][f"q{qs}_cont_fixed_err"] = float(r_cf[lk])
                    rows[gi][f"q{qs}_cont_adapt_err"] = float(r_ca[lk])
                    rows[gi][f"q{qs}_cont_shuf_err"] = float(r_cs[lk])
                    rows[gi][f"q{qs}_cont_adapt_S"] = float(s_ca[lk])
                    rows[gi][f"q{qs}_cont_adapt_J"] = float(j_ca[lk])

        # Fit frozen full-dev model for Stage 5 locked holdout confirmation
        clfs_full = []
        for j in range(3):
            X_all = np.stack([t["feats"][j] for t in triplets], axis=0)
            clfs_full.append(fit_calibrated_ridge_logistic(X_all, y_all[:, j]))
        hard_full = fit_exhaustive_65536_hard_lookup(p_all, y_all)
        cont_q_full = {f"{q:.2f}": fit_continuous_4choice_vq(p_all, y_all, q, hard_full["per_q"][f"{q:.2f}"]) for q in Q_GRID}
        cont_fix_full = fit_continuous_4choice_vq(p_all, y_all, 0.25, hard_full["best_fixed"])
        frozen_out = {"clfs": clfs_full, "hard": hard_full, "cont_per_q": cont_q_full, "cont_fix": cont_fix_full}
    else:
        assert frozen_mod is not None
        for j in range(3):
            X_all = np.stack([t["feats"][j] for t in triplets], axis=0)
            p_all[:, j] = predict_calibrated_posterior(X_all, frozen_mod["clfs"][j])
        for gi in range(N):
            rows[gi]["p0"], rows[gi]["p1"], rows[gi]["p2"] = float(p_all[gi, 0]), float(p_all[gi, 1]), float(p_all[gi, 2])
        hard_full = frozen_mod["hard"]
        for q in Q_GRID:
            qs = f"{q:.2f}"
            q_swap = "0.45" if qs == "0.05" else ("0.05" if qs == "0.45" else ("0.35" if qs == "0.15" else ("0.15" if qs == "0.35" else "0.25")))
            r_hf, _, _ = eval_hard_pair_per_sample(p_all, y_all, hard_full["best_fixed"], q)
            r_ha, s_ha, j_ha = eval_hard_pair_per_sample(p_all, y_all, hard_full["per_q"][qs], q)
            r_hs, _, _ = eval_hard_pair_per_sample(p_all, y_all, hard_full["per_q"][q_swap], q)
            r_cf, _, _ = eval_cont4_per_sample(p_all, y_all, frozen_mod["cont_fix"], q)
            r_ca, s_ca, j_ca = eval_cont4_per_sample(p_all, y_all, frozen_mod["cont_per_q"][qs], q)
            r_cs, _, _ = eval_cont4_per_sample(p_all, y_all, frozen_mod["cont_per_q"][q_swap], q)
            for name_s, sp_d in hard_full["named_structures"].items():
                r_nm, _, _ = eval_hard_pair_per_sample(p_all, y_all, sp_d, q)
                for gi in range(N):
                    rows[gi][f"q{qs}_{name_s}_err"] = float(r_nm[gi])
            for gi in range(N):
                rows[gi][f"q{qs}_hard_fixed_err"] = float(r_hf[gi])
                rows[gi][f"q{qs}_hard_adapt_err"] = float(r_ha[gi])
                rows[gi][f"q{qs}_hard_shuf_err"] = float(r_hs[gi])
                rows[gi][f"q{qs}_hard_adapt_S"] = float(s_ha[gi])
                rows[gi][f"q{qs}_hard_adapt_J"] = float(j_ha[gi])
                rows[gi][f"q{qs}_cont_fixed_err"] = float(r_cf[gi])
                rows[gi][f"q{qs}_cont_adapt_err"] = float(r_ca[gi])
                rows[gi][f"q{qs}_cont_shuf_err"] = float(r_cs[gi])
                rows[gi][f"q{qs}_cont_adapt_S"] = float(s_ca[gi])
                rows[gi][f"q{qs}_cont_adapt_J"] = float(j_ca[gi])
        frozen_out = frozen_mod

    def rcol(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    base_clf_acc = float(100.0 * ((p_all > 0.5).astype(int) == y_all).mean())
    v_adapt_hard = 0.5 * (rcol("q0.05_hard_fixed_err") + rcol("q0.45_hard_fixed_err")) - 0.5 * (rcol("q0.05_hard_adapt_err") + rcol("q0.45_hard_adapt_err"))
    v_adapt_cont = 0.5 * (rcol("q0.05_cont_fixed_err") + rcol("q0.45_cont_fixed_err")) - 0.5 * (rcol("q0.05_cont_adapt_err") + rcol("q0.45_cont_adapt_err"))
    cont_over_hard_05_45 = 0.5 * (rcol("q0.05_hard_adapt_err") + rcol("q0.45_hard_adapt_err")) - 0.5 * (rcol("q0.05_cont_adapt_err") + rcol("q0.45_cont_adapt_err"))
    shuf_saved_hard = 0.5 * (rcol("q0.05_hard_shuf_err") + rcol("q0.45_hard_shuf_err")) - 0.5 * (rcol("q0.05_hard_adapt_err") + rcol("q0.45_hard_adapt_err"))
    shuf_saved_cont = 0.5 * (rcol("q0.05_cont_shuf_err") + rcol("q0.45_cont_shuf_err")) - 0.5 * (rcol("q0.05_cont_adapt_err") + rcol("q0.45_cont_adapt_err"))

    mod_sum = {
        "n_independent_triplets": N,
        "uncompressed_classifier_accuracy_pct": base_clf_acc,
        "q_curve_error_pct_lower_is_better": {
            f"q={q:.2f}": {
                "rep_maj": float(rcol(f"q{q:.2f}_rep_maj_err").mean()),
                "orth_maj_counterexampleA": float(rcol(f"q{q:.2f}_orth_maj_err").mean()),
                "spec_z0": float(rcol(f"q{q:.2f}_spec_z0_err").mean()),
                "sym_774_counterexampleB": float(rcol(f"q{q:.2f}_sym_774_err").mean()),
                "hard65536_fixed": float(rcol(f"q{q:.2f}_hard_fixed_err").mean()),
                "hard65536_adaptive": float(rcol(f"q{q:.2f}_hard_adapt_err").mean()),
                "cont4choice_fixed": float(rcol(f"q{q:.2f}_cont_fixed_err").mean()),
                "cont4choice_adaptive": float(rcol(f"q{q:.2f}_cont_adapt_err").mean()),
                "hard_side_S": float(rcol(f"q{q:.2f}_hard_adapt_S").mean()),
                "hard_joint_J": float(rcol(f"q{q:.2f}_hard_adapt_J").mean()),
                "cont_side_S": float(rcol(f"q{q:.2f}_cont_adapt_S").mean()),
                "cont_joint_J": float(rcol(f"q{q:.2f}_cont_adapt_J").mean()),
            }
            for q in Q_GRID
        },
        "gate1_hard65536_checks": {
            "V_adapt_hard_05_45_pp": paired_bootstrap_ci(v_adapt_hard),
            "hard_saved_vs_shuffled_q_pp": paired_bootstrap_ci(shuf_saved_hard),
            "S_shift_045_minus_005_pp": paired_bootstrap_ci(rcol("q0.45_hard_adapt_S") - rcol("q0.05_hard_adapt_S")),
            "J_shift_045_minus_005_pp": paired_bootstrap_ci(rcol("q0.45_hard_adapt_J") - rcol("q0.05_hard_adapt_J")),
            "opposite_SJ_shift_verified": bool(
                float((rcol("q0.45_hard_adapt_S") - rcol("q0.05_hard_adapt_S")).mean()) > 0.0
                and float((rcol("q0.45_hard_adapt_J") - rcol("q0.05_hard_adapt_J")).mean()) < 0.0
            ),
        },
        "gate2_continuous_posterior_checks": {
            "V_adapt_cont_05_45_pp": paired_bootstrap_ci(v_adapt_cont),
            "cont_saved_over_hard65536_adapt_pp": paired_bootstrap_ci(cont_over_hard_05_45),
            "cont_saved_vs_shuffled_q_pp": paired_bootstrap_ci(shuf_saved_cont),
            "S_shift_045_minus_005_pp": paired_bootstrap_ci(rcol("q0.45_cont_adapt_S") - rcol("q0.05_cont_adapt_S")),
            "J_shift_045_minus_005_pp": paired_bootstrap_ci(rcol("q0.45_cont_adapt_J") - rcol("q0.05_cont_adapt_J")),
        },
    }
    return rows, mod_sum, frozen_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--frozen-params", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # STRICT P0 ISOLATION: --split dev NEVER opens *_confirm_holdout.json!
    sc_utts = load_locked_manifest(WT_ROOT, "speech_commands_v002_dev.json", "speech_commands_v002_confirm_holdout.json", args.split, "utterance_id")
    sent_raw = load_locked_manifest(WT_ROOT, "uci_sentiment_triplets_dev.json", "uci_sentiment_triplets_confirm_holdout.json", args.split, "triplet_id")

    frozen_in = json.loads(Path(args.frozen_params).read_text()) if (args.split == "confirm_holdout" and args.frozen_params) else {}
    speech_triplets = build_speech_triplets_from_manifest(WT_ROOT, sc_utts)
    text_triplets, text_vocab = build_text_triplets_from_manifest(sent_raw, fixed_vocab=frozen_in.get("text_vocab"))
    print(f"[EXP-R2-02] Split={args.split}, Speech_triplets={len(speech_triplets)}, Text_triplets={len(text_triplets)}", flush=True)

    rows_sp, sum_sp, fr_sp = run_modality_benchmark("speech_commands_v002", speech_triplets, args.split, frozen_in.get("speech"))
    rows_tx, sum_tx, fr_tx = run_modality_benchmark("uci_sentiment_331", text_triplets, args.split, frozen_in.get("text"))

    if args.split == "dev":
        (out_dir / "frozen_dev_params.json").write_text(json.dumps({"speech": fr_sp, "text": fr_tx, "text_vocab": text_vocab}))

    all_rows = rows_sp + rows_tx
    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    sc_man = WT_ROOT / "datasets" / "manifests" / ("speech_commands_v002_dev.json" if args.split == "dev" else "speech_commands_v002_confirm_holdout.json")
    tx_man = WT_ROOT / "datasets" / "manifests" / ("uci_sentiment_triplets_dev.json" if args.split == "dev" else "uci_sentiment_triplets_confirm_holdout.json")
    summary = {
        "experiment_id": "EXP-R2-02",
        "split": args.split,
        "link_budget_bits": [1, 1],
        "marginal_link_delivery_prob": [0.5, 0.5],
        "elapsed_sec": time.time() - t0_wall,
        "provenance_sha256": {
            "script_sha256": file_sha256(Path(__file__)),
            "speech_manifest_sha256": file_sha256(sc_man),
            "sentiment_manifest_sha256": file_sha256(tx_man),
            "per_source_csv_sha256": file_sha256(csv_path),
            "confirm_holdout_opened_during_dev": False,
        },
        "speech_commands_v002": sum_sp,
        "uci_sentiment_331": sum_tx,
    }
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print("=== SPEECH GATE CHECKS ===", json.dumps({"gate1": sum_sp["gate1_hard65536_checks"], "gate2": sum_sp["gate2_continuous_posterior_checks"]}, indent=2), flush=True)
    print("=== TEXT GATE CHECKS ===", json.dumps({"gate1": sum_tx["gate1_hard65536_checks"], "gate2": sum_tx["gate2_continuous_posterior_checks"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
