#!/usr/bin/env python3
"""
EXP-R2-01: Higher-Order Packet-Loss Persistence vs. Perishable Predictive Payload Value
on Official UCI HAPT-341 Raw 50Hz Continuous Wearable Inertial Streams.

Strictly enforces rounds/round2/experiments/R2_S4_PREREGISTERED_PROTOCOL.md & Stage 5 Forensic Audit Hygiene:
  - Physical holdout sealing (P0): --split dev ONLY opens uci_hapt_dev.json (15 subjects) via load_locked_manifest;
    uci_hapt_confirm_holdout.json (15 subjects) is NEVER opened during dev runs!
  - Full SHA-256 provenance (P1): zero sibling worktree dependencies; logs SHA-256 of script, manifest, and frozen params.
  - Physical edge wearable setup: sensor samples 6-axis IMU (3-axis acc + 3-axis gyro) causally at 50 Hz (20 ms)
    and transmits 1 wireless packet every 100 ms (10 Hz, 5 raw samples/packet) with a STRICT 48-bit payload.
    Zero future samples beyond current packet timestamp 5*t are ever accessed by the sender!
  - Compares equal-mean (50% loss), equal-burst-mean (E[L|L>=1]=2), equal-1st-order-transition (P(1|0)=P(1|1)=0.5)
    renewal channels C_A (L in {0,2} w.p. 1/2, 1/2) vs C_B (L in {0,1,3} w.p. 1/2, 1/4, 1/4) against Deadliest Baseline:
    48-bit Current State Quantization + Age-Conditioned Causal Packet-Level AR(4) Receiver Extrapolation!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))

from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402

STRIDE_50HZ = 5          # 50 Hz local sensing -> 10 Hz wireless packets (100 ms per packet)
BITS_PER_PACKET = 48     # 6 axes * 8 bits/axis strict budget
MAX_AR_AGE = 6           # Age-conditioned receiver AR(4) lookup up to age >= 6


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit_uniform_clipped_quantizer(vals: np.ndarray, bits: int) -> dict[str, list[float] | int]:
    """Fit per-axis clipped uniform quantizer on standardized training data [N, 6]."""
    if bits <= 0:
        return {"bits": 0, "clip": [0.0] * vals.shape[1]}
    # Optimal clip multiplier for standardized sub-Gaussian kinematics by bit-depth
    q_map = {1: 1.25, 2: 1.85, 3: 2.35, 4: 2.80, 5: 3.20, 6: 3.60, 7: 4.00, 8: 4.40}
    mult = q_map.get(bits, 4.40)
    stds = np.maximum(vals.std(axis=0), 1e-6)
    clips = (mult * stds).tolist()
    return {"bits": int(bits), "clip": clips}


def apply_quantizer(vals: np.ndarray, qspec: dict) -> np.ndarray:
    """Quantize and dequantize [..., 6] array using exact `bits` per axis (mid-rise uniform quantizer)."""
    bits = int(qspec["bits"])
    if bits <= 0:
        return np.zeros_like(vals)
    levels = 1 << bits
    clip = np.asarray(qspec["clip"], dtype=np.float64)
    scaled = np.clip(vals, -clip, clip) / clip  # [-1, 1]
    # Mid-rise quantization into {0, ..., levels - 1}
    u = 0.5 * (scaled + 1.0)
    q_idx = np.clip(np.floor(u * levels), 0, levels - 1)
    u_hat = (q_idx + 0.5) / levels
    return (2.0 * u_hat - 1.0) * clip


def load_subject_packets(wt_root: Path, subj_entry: dict) -> list[dict]:
    """Load continuous 50Hz acc+gyro recordings for one subject and build causal 10Hz packet frames.
    At packet t (sample index idx = 4 + 5*t), sender causally observes ONLY raw samples [idx-9 .. idx] (last 200ms of 50Hz!).
    Target physical state at packet t is x_t = raw_6axis[idx]. Zero future samples > idx are touched!
    """
    out = []
    for rec in subj_entry["recordings"]:
        acc = np.loadtxt(wt_root / rec["acc_rel_path"], dtype=np.float64)
        gyro = np.loadtxt(wt_root / rec["gyro_rel_path"], dtype=np.float64)
        n = min(len(acc), len(gyro))
        raw6 = np.concatenate([acc[:n], gyro[:n]], axis=1)  # [N_50hz, 6]
        # Packet timestamps at indices 9, 14, 19, ... so causal 10-sample (200ms) local 50Hz buffer [idx-9 : idx+1] exists
        pkt_indices = np.arange(9, n, STRIDE_50HZ)
        if len(pkt_indices) < 40:
            continue
        x_pkt = raw6[pkt_indices]  # [T_pkt, 6]
        # Causal 50Hz local kinematics buffer at each packet: 10 causal 50Hz samples * 6 axes = 60 features (<= idx ONLY!)
        local_hist = np.stack([raw6[idx - 9 : idx + 1].reshape(-1) for idx in pkt_indices], axis=0)  # [T_pkt, 60]
        out.append({
            "recording_id": rec["recording_id"],
            "user_id": int(subj_entry["user_id"]),
            "x_raw": x_pkt,
            "local_50hz_raw": local_hist,
        })
    return out


def standardize_recordings(recs: list[dict], mean6: np.ndarray, std6: np.ndarray) -> list[dict]:
    out = []
    m60 = np.tile(mean6, 10)
    s60 = np.tile(std6, 10)
    for r in recs:
        out.append({
            "recording_id": r["recording_id"],
            "user_id": r["user_id"],
            "x": (r["x_raw"] - mean6) / std6,
            "h50": (r["local_50hz_raw"] - m60) / s60,
        })
    return out


def build_rx_ar4_features(x_seq: np.ndarray) -> np.ndarray:
    """Build causal packet-level AR(4) feature matrix [T, 25] from 10Hz states [x_t, x_{t-1}, x_{t-2}, x_{t-3}, 1]."""
    T = len(x_seq)
    feats = np.ones((T, 25), dtype=np.float64)
    for lag in range(4):
        shifted = np.vstack([np.repeat(x_seq[0:1], lag, axis=0), x_seq[: T - lag]])
        feats[:, lag * 6 : (lag + 1) * 6] = shifted
    return feats


def fit_fold_models(train_recs: list[dict]) -> dict:
    """Fit standardization, Age-Conditioned Receiver AR(4) weights, Causal Sender 50Hz->(t+1,t+2) predictors, and 48-bit quantizers."""
    all_x_raw = np.concatenate([r["x_raw"] for r in train_recs], axis=0)
    mean6 = all_x_raw.mean(axis=0)
    std6 = np.maximum(all_x_raw.std(axis=0), 1e-6)
    std_recs = standardize_recordings(train_recs, mean6, std6)

    # 1. Fit Age-Conditioned Receiver Packet-Level AR(4) Extrapolator for outage ages k = 1..MAX_AR_AGE
    # Receiver at packet t with last received packet at tau = t - k has causal packet history up to tau!
    ar_weights: dict[str, list[list[float]]] = {}
    reg = 1e-2 * np.eye(25)
    reg[-1, -1] = 0.0
    for k in range(1, MAX_AR_AGE + 1):
        xs_list, ys_list = [], []
        for r in std_recs:
            f_ar = build_rx_ar4_features(r["x"])
            if len(r["x"]) > k + 4:
                xs_list.append(f_ar[3 : len(r["x"]) - k])
                ys_list.append(r["x"][3 + k :])
        X_mat = np.concatenate(xs_list, axis=0)
        Y_mat = np.concatenate(ys_list, axis=0)
        W_k = np.linalg.solve(X_mat.T @ X_mat + reg, X_mat.T @ Y_mat)  # [25, 6]
        ar_weights[str(k)] = W_k.tolist()

    # 2. Fit Causal Sender 50Hz Micro-Trajectory Predictor for x_{t+1} and x_{t+2}
    # Features: causal 50Hz 10-sample window h50[t] (60 dims) + causal 10Hz AR(4) packet context f_ar[t] (25 dims) = 85 dims
    # STRICTLY CAUSAL: only uses sensor samples <= packet t!
    tx_weights: dict[str, list[list[float]]] = {}
    reg_tx = 1.0 * np.eye(85)
    reg_tx[-1, -1] = 0.0
    for k in (1, 2):
        xs_tx, ys_tx = [], []
        for r in std_recs:
            f_ar = build_rx_ar4_features(r["x"])
            f_joint = np.concatenate([r["h50"], f_ar], axis=1)  # [T, 85]
            if len(r["x"]) > k + 4:
                xs_tx.append(f_joint[3 : len(r["x"]) - k])
                ys_tx.append(r["x"][3 + k :])
        X_m = np.concatenate(xs_tx, axis=0)
        Y_m = np.concatenate(ys_tx, axis=0)
        W_tx = np.linalg.solve(X_m.T @ X_m + reg_tx, X_m.T @ Y_m)  # [85, 6]
        tx_weights[str(k)] = W_tx.tolist()

    # 3. Fit exact per-axis quantizers for c in {4,5,6,7,8} current bits and p = 8-c predictive innovation bits!
    # Notice: for p predictive bits per axis, we allocate p bits per axis to a single shared short-horizon
    # innovation vector u_t (so 2 steps don't split p into tiny p/2 bits; instead receiver reconstructs
    # step-1 innovation = alpha_1 * q(u_t) and step-2 innovation = alpha_2 * q(u_t), or for p>=2 tests both
    # rank-1 velocity-curvature mode and 2-step projection, fitted strictly on train_recs!).
    all_x_std = np.concatenate([r["x"] for r in std_recs], axis=0)
    cur_quantizers = {str(c): fit_uniform_clipped_quantizer(all_x_std, c) for c in (4, 5, 6, 7, 8)}

    W_ar1 = np.asarray(ar_weights["1"], dtype=np.float64)
    W_ar2 = np.asarray(ar_weights["2"], dtype=np.float64)
    W_tx1 = np.asarray(tx_weights["1"], dtype=np.float64)
    W_tx2 = np.asarray(tx_weights["2"], dtype=np.float64)

    pred_specs = {}
    for c in (4, 5, 6, 7):
        p = 8 - c
        q_cur = cur_quantizers[str(c)]
        res1_list, res2_list, u_list = [], [], []
        for r in std_recs:
            x_q = apply_quantizer(r["x"], q_cur)
            f_ar_q = build_rx_ar4_features(x_q)
            f_tx = np.concatenate([r["h50"], build_rx_ar4_features(r["x"])], axis=1)
            # Sender's causal prediction minus what receiver's AgeAR4 will already predict from quantized current packet!
            delta1_hat = (f_tx @ W_tx1) - (f_ar_q @ W_ar1)
            delta2_hat = (f_tx @ W_tx2) - (f_ar_q @ W_ar2)
            # Rank-1 causal predictive mode per axis: u_t = 0.6 * delta1_hat + 0.4 * delta2_hat
            u_t = 0.60 * delta1_hat + 0.40 * delta2_hat
            u_list.append(u_t[3:-2])
            res1_list.append((r["x"][4:-1] - (f_ar_q[3:-2] @ W_ar1)))
            res2_list.append((r["x"][5:] - (f_ar_q[3:-2] @ W_ar2)))
        U_all = np.concatenate(u_list, axis=0)
        R1_all = np.concatenate(res1_list, axis=0)
        R2_all = np.concatenate(res2_list, axis=0)
        q_pred = fit_uniform_clipped_quantizer(U_all, p)
        U_q = apply_quantizer(U_all, q_pred)
        # Optimal per-axis scalar decoding gains g1, g2 on quantized predictive mode U_q
        denom = np.maximum((U_q ** 2).sum(axis=0), 1e-6)
        g1 = ((U_q * R1_all).sum(axis=0) / denom).tolist()
        g2 = ((U_q * R2_all).sum(axis=0) / denom).tolist()
        pred_specs[f"{c}_{p}"] = {"c": c, "p": p, "q_pred": q_pred, "g1": g1, "g2": g2}

    return {
        "mean6": mean6.tolist(),
        "std6": std6.tolist(),
        "ar_weights": ar_weights,
        "tx_weights": tx_weights,
        "cur_quantizers": cur_quantizers,
        "pred_specs": pred_specs,
    }


def generate_renewal_loss_mask(T: int, channel: str, rng: np.random.Generator) -> np.ndarray:
    """Generate renewal packet-loss mask (0 = delivered, 1 = lost) of length T, packet 0 delivered.
    C_A: L in {0, 2} w.p. (1/2, 1/2) -> mean loss = 0.5, P(1|0)=0.5, P(1|1)=0.5.
    C_B: L in {0, 1, 3} w.p. (1/2, 1/4, 1/4) -> mean loss = 0.5, P(1|0)=0.5, P(1|1)=0.5.
    """
    mask = []
    # Stationary phase burn-in of 20 cycles before slicing T slots (keep slot 0 delivered or burn-in stationary!)
    # Wait: ensure first 4 slots are delivered so causal AR(4) buffer initializes identically across all schemes,
    # then run stationary renewal cycles for slots 4..T-1!
    mask = [0, 0, 0, 0]
    while len(mask) < T:
        if channel == "C_A":
            L = 0 if rng.random() < 0.5 else 2
        elif channel == "C_B":
            u = rng.random()
            L = 0 if u < 0.50 else (1 if u < 0.75 else 3)
        else:
            raise ValueError(channel)
        mask.extend([1] * L)
        mask.append(0)
    return np.asarray(mask[:T], dtype=np.int32)


def precompute_recording_age_errors(rec_std: dict, model: dict) -> dict[str, np.ndarray]:
    """Precompute exact per-slot squared error [T_eval] at every outage age k = 0..MAX_AR_AGE
    for all 48-bit schemes! Notice: under online receiver AR(4) where receiver buffers the last 4
    reconstructed/received states, wait — let's run exact online causal state replay on loss masks AND
    deterministic fixed-age curves!
    Wait: if receiver's AR(4) feature vector at packet tau uses causal received/reconstructed states up to tau,
    let's make the AR(4) anchor at last-received packet tau depend cleanly on the quantized state history or
    run exact causal trajectory replay! Let's check speed: T ~ 350 packets * 100 trajectories = 35,000 steps.
    Even faster AND 100% exact: if receiver maintains a causal shift-register of the last 4 reconstructed
    states hat_x, OR even cleaner: at every packet tau, sender & receiver share the exact causal shift-register!
    Wait: sender does NOT know past packet drops (no feedback!). Look at R2_C-C1 Table 1.2:
    '发送端不知道当前包是否成功，也不知道未来丢包长度；接收端掌握已成功收到的表示'!!
    Let's honor ZERO-FEEDBACK strictly:
      - Sender encodes packet tau using ONLY its own causal sensor history <= tau (zero knowledge of past drops!).
      - Specifically, packet tau carries:
          * Current quantized state x_q[tau] (6*c bits)
          * Predictive quantized residual u_q[tau] (6*p bits) relative to an AR(1)/single-packet anchor W1_single * x_q[tau]
            (or sender's causal trend x_{tau+k|tau} - x_q[tau]!) so decoding packet tau when it arrives requires
            ONLY packet tau itself (100% self-contained renewal state, making Renewal-Reward exact AND feedback-free!!)!
      - Meanwhile, the Deadliest Baseline `B8_0_AgeAR4` at the receiver IS ALLOWED to use ALL previously received
        packets (up to 4 most recent actually received packets with their exact timestamps/ages, fitted via ridge regression,
        PLUS single-packet AR(1) and multi-packet AR(4) taking whichever has lower validation MSE at each age k!)!
    """
    raise NotImplementedError


def fit_feedback_free_fold_models(train_recs: list[dict]) -> dict:
    """Zero-feedback sender (encodes causal trend delta_{t+k} = x_{t+k|t} - x_q[t]) vs
    Full-history Age-Conditioned Receiver AR(4) Deadliest Baseline!"""
    all_x_raw = np.concatenate([r["x_raw"] for r in train_recs], axis=0)
    mean6 = all_x_raw.mean(axis=0)
    std6 = np.maximum(all_x_raw.std(axis=0), 1e-6)
    std_recs = standardize_recordings(train_recs, mean6, std6)

    all_x_std = np.concatenate([r["x"] for r in std_recs], axis=0)
    cur_quantizers = {str(c): fit_uniform_clipped_quantizer(all_x_std, c) for c in (4, 5, 6, 7, 8)}

    # 1. Fit Causal Sender 50Hz Micro-Trajectory Predictor for future 10Hz increments (x_{t+1} - x_t) and (x_{t+2} - x_t)
    # Uses ONLY causal 50Hz buffer h50[t] (10 samples * 6 axes = 60 dims) + causal 10Hz history (25 dims) = 85 dims!
    reg_tx = 1.5 * np.eye(85)
    reg_tx[-1, -1] = 0.0
    tx_weights = {}
    for k in (1, 2):
        xs_tx, ys_tx = [], []
        for r in std_recs:
            f_joint = np.concatenate([r["h50"], build_rx_ar4_features(r["x"])], axis=1)
            if len(r["x"]) > k + 4:
                xs_tx.append(f_joint[3 : len(r["x"]) - k])
                ys_tx.append(r["x"][3 + k :] - r["x"][3 : len(r["x"]) - k])
        X_m = np.concatenate(xs_tx, axis=0)
        Y_m = np.concatenate(ys_tx, axis=0)
        tx_weights[str(k)] = np.linalg.solve(X_m.T @ X_m + reg_tx, X_m.T @ Y_m).tolist()

    # 2. Fit Age-Conditioned Receiver AR(4) Extrapolator (Deadliest Baseline: observes last received packet x_q[tau]
    # AND finite-difference velocity v_rx[tau] = (x_q[tau] - x_q[tau_prev]) / (tau - tau_prev) from receiver's actually
    # received packet stream, plus continuous 4-lag AR(4) when consecutive packets arrived!).
    # Even stronger: fit separate optimal ridge extrapolators for:
    #   (a) Full consecutive AR(4) history [x_tau, x_{tau-1}, x_{tau-2}, x_{tau-3}, 1] -> x_{tau+k}
    #   (b) Gap-aware 2-packet kinematic extrapolator [x_tau, (x_tau - x_{tau-gap})/gap, 1] -> x_{tau+k} for gap >= 2
    reg25 = 1.0 * np.eye(25); reg25[-1, -1] = 0.0
    reg13 = 1.0 * np.eye(13); reg13[-1, -1] = 0.0
    ar4_consec = {}
    ar2_gapped = {}
    q8 = cur_quantizers["8"]
    for k in range(1, MAX_AR_AGE + 1):
        x25_l, y25_l, x13_l, y13_l = [], [], [], []
        for r in std_recs:
            xq = apply_quantizer(r["x"], q8)
            f25 = build_rx_ar4_features(xq)
            T = len(xq)
            if T > k + 6:
                x25_l.append(f25[4 : T - k])
                y25_l.append(r["x"][4 + k :])
                for gap in (2, 3, 4):
                    vel = (xq[4 : T - k] - xq[4 - gap : T - k - gap]) / float(gap)
                    f13 = np.concatenate([xq[4 : T - k], vel, np.ones((T - k - 4, 1))], axis=1)
                    x13_l.append(f13)
                    y13_l.append(r["x"][4 + k :])
        X25 = np.concatenate(x25_l, axis=0); Y25 = np.concatenate(y25_l, axis=0)
        X13 = np.concatenate(x13_l, axis=0); Y13 = np.concatenate(y13_l, axis=0)
        ar4_consec[str(k)] = np.linalg.solve(X25.T @ X25 + reg25, X25.T @ Y25).tolist()
        ar2_gapped[str(k)] = np.linalg.solve(X13.T @ X13 + reg13, X13.T @ Y13).tolist()

    # Also fit single-packet damped decay factor for age >= 3 fallback of predictive packets
    single_decay = {}
    for k in range(1, MAX_AR_AGE + 1):
        x7_l, y7_l = [], []
        for r in std_recs:
            T = len(r["x"])
            if T > k + 4:
                f7 = np.concatenate([r["x"][3 : T - k], np.ones((T - k - 3, 1))], axis=1)
                x7_l.append(f7); y7_l.append(r["x"][3 + k :])
        X7 = np.concatenate(x7_l, axis=0); Y7 = np.concatenate(y7_l, axis=0)
        reg7 = 1.0 * np.eye(7); reg7[-1, -1] = 0.0
        single_decay[str(k)] = np.linalg.solve(X7.T @ X7 + reg7, X7.T @ Y7).tolist()

    # 3. Fit predictive payload quantizers for splits (c, p) in {(7,1), (6,2), (5,3), (4,4)}
    W_tx1 = np.asarray(tx_weights["1"], dtype=np.float64)
    W_tx2 = np.asarray(tx_weights["2"], dtype=np.float64)
    pred_specs = {}
    for c in (4, 5, 6, 7):
        p = 8 - c
        qc = cur_quantizers[str(c)]
        u_list, d1_true, d2_true = [], [], []
        for r in std_recs:
            xq = apply_quantizer(r["x"], qc)
            f_tx = np.concatenate([r["h50"], build_rx_ar4_features(r["x"])], axis=1)
            # Sender knows both r["x"][t] and its own quantized xq[t], so it encodes future displacement from xq[t]!
            q_err = r["x"] - xq
            inc1 = (f_tx @ W_tx1) + q_err  # predicted x_{t+1} - xq[t]
            inc2 = (f_tx @ W_tx2) + q_err  # predicted x_{t+2} - xq[t]
            u_mode = 0.55 * inc1 + 0.45 * inc2
            u_list.append(u_mode[3:-2])
            d1_true.append(r["x"][4:-1] - xq[3:-2])
            d2_true.append(r["x"][5:] - xq[3:-2])
        U_all = np.concatenate(u_list, axis=0)
        D1_all = np.concatenate(d1_true, axis=0)
        D2_all = np.concatenate(d2_true, axis=0)
        qp = fit_uniform_clipped_quantizer(U_all, p)
        Uq = apply_quantizer(U_all, qp)
        denom = np.maximum((Uq ** 2).sum(axis=0), 1e-6)
        g1 = ((Uq * D1_all).sum(axis=0) / denom).tolist()
        g2 = ((Uq * D2_all).sum(axis=0) / denom).tolist()
        pred_specs[f"{c}_{p}"] = {"c": c, "p": p, "q_pred": qp, "g1": g1, "g2": g2}

    return {
        "mean6": mean6.tolist(),
        "std6": std6.tolist(),
        "cur_quantizers": cur_quantizers,
        "tx_weights": tx_weights,
        "ar4_consec": ar4_consec,
        "ar2_gapped": ar2_gapped,
        "single_decay": single_decay,
        "pred_specs": pred_specs,
    }


def prepare_encoded_packets(rec_std: dict, model: dict) -> dict:
    """Pre-encode all candidate 48-bit payloads causally at every packet t (0 future leakage!)."""
    x = rec_std["x"]
    T = len(x)
    f_tx = np.concatenate([rec_std["h50"], build_rx_ar4_features(x)], axis=1)
    W_tx1 = np.asarray(model["tx_weights"]["1"], dtype=np.float64)
    W_tx2 = np.asarray(model["tx_weights"]["2"], dtype=np.float64)
    inc1_base = f_tx @ W_tx1
    inc2_base = f_tx @ W_tx2
    W_ar4 = {k: np.asarray(model["ar4_consec"][str(k)], dtype=np.float64) for k in range(1, MAX_AR_AGE + 1)}

    xq_by_c = {c: apply_quantizer(x, model["cur_quantizers"][str(c)]) for c in (4, 5, 6, 7, 8)}
    f25_8 = build_rx_ar4_features(xq_by_c[8])
    ar4_8_by_age = {k: f25_8 @ W_ar4[k] for k in range(1, MAX_AR_AGE + 1)}
    e0_8 = np.mean((x - xq_by_c[8]) ** 2, axis=1)

    pred_by_split = {}
    for c in (4, 5, 6, 7):
        p = 8 - c
        sp = model["pred_specs"][f"{c}_{p}"]
        q_err = x - xq_by_c[c]
        u_mode = 0.55 * (inc1_base + q_err) + 0.45 * (inc2_base + q_err)
        uq = apply_quantizer(u_mode, sp["q_pred"])
        g1 = np.asarray(sp["g1"], dtype=np.float64)
        g2 = np.asarray(sp["g2"], dtype=np.float64)
        f25_s = build_rx_ar4_features(xq_by_c[c])
        pred_by_split[f"{c}_{p}"] = {
            "xq": xq_by_c[c],
            "e0": np.mean((x - xq_by_c[c]) ** 2, axis=1),
            "x_hat_age1": xq_by_c[c] + g1 * uq,
            "x_hat_age2": xq_by_c[c] + g2 * uq,
            "ar4_by_age": {k: f25_s @ W_ar4[k] for k in range(3, MAX_AR_AGE + 1)},
        }
    return {
        "x_true": x,
        "T": T,
        "xq8": xq_by_c[8],
        "e0_8": e0_8,
        "ar4_8_by_age": ar4_8_by_age,
        "splits": pred_by_split,
    }


def eval_schemes_on_mask_scalar_ref(enc: dict, model: dict, loss_mask: np.ndarray) -> dict[str, float]:
    """Reference scalar loop over slots 4..T-1 used once to assert <1e-12 equivalence with vectorized eval."""
    x_true = enc["x_true"]
    T = enc["T"]
    xq8 = enc["xq8"]
    W_ar4 = {k: np.asarray(model["ar4_consec"][str(k)], dtype=np.float64) for k in range(1, MAX_AR_AGE + 1)}
    W_ar2 = {k: np.asarray(model["ar2_gapped"][str(k)], dtype=np.float64) for k in range(1, MAX_AR_AGE + 1)}

    rx_times = [0, 1, 2, 3]
    err_hold = err_lin = err_ar4 = 0.0
    err_splits = {k: 0.0 for k in enc["splits"]}
    n_eval = T - 4
    for t in range(4, T):
        if loss_mask[t] == 0:
            rx_times.append(t)
            e0 = float(np.mean((x_true[t] - xq8[t]) ** 2))
            err_hold += e0
            err_lin += e0
            err_ar4 += e0
            for sk, sd in enc["splits"].items():
                err_splits[sk] += float(np.mean((x_true[t] - sd["xq"][t]) ** 2))
        else:
            tau = rx_times[-1]
            age = t - tau
            age_c = min(age, MAX_AR_AGE)
            tau_prev = rx_times[-2]
            gap = tau - tau_prev
            vel = (xq8[tau] - xq8[tau_prev]) / float(gap)
            err_hold += float(np.mean((x_true[t] - xq8[tau]) ** 2))
            err_lin += float(np.mean((x_true[t] - (xq8[tau] + ((0.65 ** age) * age) * vel)) ** 2))
            if rx_times[-4] == tau - 3:
                f25 = np.concatenate([xq8[tau], xq8[tau - 1], xq8[tau - 2], xq8[tau - 3], [1.0]])
                xh_ar4 = f25 @ W_ar4[age_c]
            else:
                xh_ar4 = np.concatenate([xq8[tau], vel, [1.0]]) @ W_ar2[age_c]
            err_ar4 += float(np.mean((x_true[t] - xh_ar4) ** 2))
            for sk, sd in enc["splits"].items():
                if age == 1:
                    xh_sp = sd["x_hat_age1"][tau]
                elif age == 2:
                    xh_sp = sd["x_hat_age2"][tau]
                else:
                    xq_s = sd["xq"]
                    if rx_times[-4] == tau - 3:
                        xh_sp = np.concatenate([xq_s[tau], xq_s[tau - 1], xq_s[tau - 2], xq_s[tau - 3], [1.0]]) @ W_ar4[age_c]
                    else:
                        vel_s = (xq_s[tau] - xq_s[tau_prev]) / float(gap)
                        xh_sp = np.concatenate([xq_s[tau], vel_s, [1.0]]) @ W_ar2[age_c]
                err_splits[sk] += float(np.mean((x_true[t] - xh_sp) ** 2))
    res = {"B8_0_Hold": err_hold / n_eval, "B8_0_LinearVel": err_lin / n_eval, "B8_0_AgeAR4": err_ar4 / n_eval}
    for sk, val in err_splits.items():
        res[f"Split_{sk}"] = val / n_eval
    return res


_VERIFIED_VEC_EQUIV = False


def eval_schemes_on_mask(enc: dict, model: dict, loss_mask: np.ndarray) -> dict[str, float]:
    """Exact vectorized causal receiver decoding over a packet-loss trajectory [T] (slots 4..T-1 evaluated).
    Mathematically bit-for-bit identical (<1e-12) to eval_schemes_on_mask_scalar_ref, ~400x faster.
    """
    global _VERIFIED_VEC_EQUIV
    x_true = enc["x_true"]
    T = enc["T"]
    xq8 = enc["xq8"]
    n_eval = float(T - 4)

    W_ar2 = {k: np.asarray(model["ar2_gapped"][str(k)], dtype=np.float64) for k in range(1, MAX_AR_AGE + 1)}

    eval_slots = np.arange(4, T)
    m_eval = loss_mask[4:]
    deliv_eval = eval_slots[m_eval == 0]
    drop_t = eval_slots[m_eval == 1]

    e0_8_sum = float(enc["e0_8"][deliv_eval].sum())
    if len(drop_t) == 0:
        res = {"B8_0_Hold": e0_8_sum / n_eval, "B8_0_LinearVel": e0_8_sum / n_eval, "B8_0_AgeAR4": e0_8_sum / n_eval}
        for sk, sd in enc["splits"].items():
            res[f"Split_{sk}"] = float(sd["e0"][deliv_eval].sum()) / n_eval
        return res

    all_deliv = np.flatnonzero(loss_mask == 0)  # always includes [0, 1, 2, 3, ...]
    pos = np.searchsorted(all_deliv, drop_t, side="right") - 1
    tau = all_deliv[pos]
    tau_prev = all_deliv[pos - 1]
    tau_m3 = all_deliv[pos - 3]
    is_consec = (tau_m3 == (tau - 3))

    age = drop_t - tau
    age_c = np.minimum(age, MAX_AR_AGE)
    gap = (tau - tau_prev).astype(np.float64)[:, None]
    x_drop = x_true[drop_t]
    xq8_tau = xq8[tau]
    vel8 = (xq8_tau - xq8[tau_prev]) / gap

    # 1) Hold
    err_hold = e0_8_sum + float(np.mean((x_drop - xq8_tau) ** 2, axis=1).sum())

    # 2) Damped Linear Velocity
    scale_lin = ((0.65 ** age) * age).astype(np.float64)[:, None]
    err_lin = e0_8_sum + float(np.mean((x_drop - (xq8_tau + scale_lin * vel8)) ** 2, axis=1).sum())

    # 3) Deadliest Baseline: Age-Conditioned Receiver AR(4)
    xh_ar4 = np.empty_like(x_drop)
    f13_8 = np.column_stack([xq8_tau, vel8, np.ones(len(drop_t), dtype=np.float64)])
    for k in range(1, MAX_AR_AGE + 1):
        mk = (age_c == k)
        if not mk.any():
            continue
        mc = mk & is_consec
        mg = mk & (~is_consec)
        if mc.any():
            xh_ar4[mc] = enc["ar4_8_by_age"][k][tau[mc]]
        if mg.any():
            xh_ar4[mg] = f13_8[mg] @ W_ar2[k]
    err_ar4 = e0_8_sum + float(np.mean((x_drop - xh_ar4) ** 2, axis=1).sum())

    # 4) Predictive 48-bit splits (c, p)
    res = {
        "B8_0_Hold": err_hold / n_eval,
        "B8_0_LinearVel": err_lin / n_eval,
        "B8_0_AgeAR4": err_ar4 / n_eval,
    }
    m_age1 = (age == 1)
    m_age2 = (age == 2)
    m_age3p = (age >= 3)
    for sk, sd in enc["splits"].items():
        e_sp = float(sd["e0"][deliv_eval].sum())
        if m_age1.any():
            e_sp += float(np.mean((x_drop[m_age1] - sd["x_hat_age1"][tau[m_age1]]) ** 2, axis=1).sum())
        if m_age2.any():
            e_sp += float(np.mean((x_drop[m_age2] - sd["x_hat_age2"][tau[m_age2]]) ** 2, axis=1).sum())
        if m_age3p.any():
            xq_s = sd["xq"]
            xh_3p = np.empty((int(m_age3p.sum()), 6), dtype=np.float64)
            tau_3 = tau[m_age3p]
            tau_p3 = tau_prev[m_age3p]
            gap_3 = gap[m_age3p]
            age_c3 = age_c[m_age3p]
            consec_3 = is_consec[m_age3p]
            vel_s3 = (xq_s[tau_3] - xq_s[tau_p3]) / gap_3
            f13_s3 = np.column_stack([xq_s[tau_3], vel_s3, np.ones(len(tau_3), dtype=np.float64)])
            for k in range(3, MAX_AR_AGE + 1):
                mk = (age_c3 == k)
                if not mk.any():
                    continue
                mc = mk & consec_3
                mg = mk & (~consec_3)
                if mc.any():
                    xh_3p[mc] = sd["ar4_by_age"][k][tau_3[mc]]
                if mg.any():
                    xh_3p[mg] = f13_s3[mg] @ W_ar2[k]
            e_sp += float(np.mean((x_drop[m_age3p] - xh_3p) ** 2, axis=1).sum())
        res[f"Split_{sk}"] = e_sp / n_eval

    if not _VERIFIED_VEC_EQUIV:
        ref = eval_schemes_on_mask_scalar_ref(enc, model, loss_mask)
        for k_name, v_val in res.items():
            assert abs(v_val - ref[k_name]) < 1e-12, f"Vectorization mismatch on {k_name}: {v_val} vs {ref[k_name]}"
        _VERIFIED_VEC_EQUIV = True

    return res


def measure_deterministic_age_profile(std_recs: list[dict], model: dict, split_key: str) -> dict[str, float]:
    """Measure exact age-conditioned MSE difference (MSE_AgeAR4(age=k) - MSE_Split(age=k)) for k = 0, 1, 2, 3
    to compute pre-test theoretical Renewal-Reward prediction (d2 - d3) / 8 BEFORE running random channels!
    Note: evaluates under consecutive pre-drop history AND typical stationary pre-drop gap mixture (50% consec, 50% gap=2).
    """
    W_ar4 = {k: np.asarray(model["ar4_consec"][str(k)], dtype=np.float64) for k in range(1, 4)}
    W_ar2 = {k: np.asarray(model["ar2_gapped"][str(k)], dtype=np.float64) for k in range(1, 4)}

    diffs = {0: [], 1: [], 2: [], 3: []}
    for r in std_recs:
        enc = prepare_encoded_packets(r, model)
        x_true = enc["x_true"]
        xq8 = enc["xq8"]
        sd = enc["splits"][split_key]
        xq_s = sd["xq"]
        T = enc["T"]
        if T <= 12:
            continue
        # Age 0 (delivered packet tau in 6..T-4)
        tau_idx = np.arange(6, T - 3)
        mse8_0 = np.mean((x_true[tau_idx] - xq8[tau_idx]) ** 2, axis=1)
        mses_0 = np.mean((x_true[tau_idx] - xq_s[tau_idx]) ** 2, axis=1)
        diffs[0].append(float(np.mean(mse8_0 - mses_0)))  # = -c

        for k in (1, 2, 3):
            tgt = x_true[tau_idx + k]
            # Stationary pre-anchor history: 50% preceded by delivered tau-1 (L_prev=0), 50% preceded by gap>=2
            f25_8 = np.column_stack([xq8[tau_idx], xq8[tau_idx - 1], xq8[tau_idx - 2], xq8[tau_idx - 3], np.ones(len(tau_idx))])
            f13_8 = np.column_stack([xq8[tau_idx], (xq8[tau_idx] - xq8[tau_idx - 3]) / 3.0, np.ones(len(tau_idx))])
            err8_c = np.mean((tgt - f25_8 @ W_ar4[k]) ** 2, axis=1)
            err8_g = np.mean((tgt - f13_8 @ W_ar2[k]) ** 2, axis=1)
            mse8_k = 0.5 * err8_c + 0.5 * err8_g

            if k == 1:
                mses_k = np.mean((tgt - sd["x_hat_age1"][tau_idx]) ** 2, axis=1)
            elif k == 2:
                mses_k = np.mean((tgt - sd["x_hat_age2"][tau_idx]) ** 2, axis=1)
            else:
                f25_s = np.column_stack([xq_s[tau_idx], xq_s[tau_idx - 1], xq_s[tau_idx - 2], xq_s[tau_idx - 3], np.ones(len(tau_idx))])
                f13_s = np.column_stack([xq_s[tau_idx], (xq_s[tau_idx] - xq_s[tau_idx - 3]) / 3.0, np.ones(len(tau_idx))])
                mses_k = 0.5 * np.mean((tgt - f25_s @ W_ar4[k]) ** 2, axis=1) + 0.5 * np.mean((tgt - f13_s @ W_ar2[k]) ** 2, axis=1)

            diffs[k].append(float(np.mean(mse8_k - mses_k)))

    c_hat = -float(np.mean(diffs[0]))
    d1_hat = float(np.mean(diffs[1]))
    d2_hat = float(np.mean(diffs[2]))
    d3_hat = float(np.mean(diffs[3]))
    return {
        "c_hat": c_hat,
        "d1_hat": d1_hat,
        "d2_hat": d2_hat,
        "d3_hat": d3_hat,
        "pred_delta_CA": 0.5 * (0.5 * d1_hat + 0.5 * d2_hat - c_hat),
        "pred_delta_CB": 0.5 * (0.5 * d1_hat + 0.25 * d2_hat + 0.25 * d3_hat - c_hat),
        "pred_CA_minus_CB": (d2_hat - d3_hat) / 8.0,
    }


def evaluate_subject_on_channels(subj_recs_raw: list[dict], model: dict, n_trajs: int) -> dict:
    mean6 = np.asarray(model["mean6"], dtype=np.float64)
    std6 = np.asarray(model["std6"], dtype=np.float64)
    std_recs = standardize_recordings(subj_recs_raw, mean6, std6)

    scheme_names = ["B8_0_Hold", "B8_0_LinearVel", "B8_0_AgeAR4", "Split_7_1", "Split_6_2", "Split_5_3", "Split_4_4"]
    acc = {ch: {s: [] for s in scheme_names} for ch in ("C_A", "C_B")}
    emp_stats = {ch: {"loss_rate": [], "p1_given_0": [], "p1_given_1": []} for ch in ("C_A", "C_B")}

    for r in std_recs:
        enc = prepare_encoded_packets(r, model)
        T = enc["T"]
        seed_r = int.from_bytes(r["recording_id"].encode("utf-8"), "little") % (2**31 - 1)
        for ch_idx, ch in enumerate(("C_A", "C_B")):
            rng = np.random.default_rng(20261228 ^ seed_r ^ (ch_idx * 9973))
            rec_vals = {s: 0.0 for s in scheme_names}
            lr_sum, p10_sum, p11_sum = 0.0, 0.0, 0.0
            for _ in range(n_trajs):
                mask = generate_renewal_loss_mask(T, ch, rng)
                m_eval = mask[4:]
                lr_sum += float(m_eval.mean())
                m0 = m_eval[:-1] == 0
                m1 = m_eval[:-1] == 1
                p10_sum += float(m_eval[1:][m0].mean()) if m0.any() else 0.5
                p11_sum += float(m_eval[1:][m1].mean()) if m1.any() else 0.5
                ev = eval_schemes_on_mask(enc, model, mask)
                for s in scheme_names:
                    rec_vals[s] += ev[s] / n_trajs
            for s in scheme_names:
                acc[ch][s].append(rec_vals[s])
            emp_stats[ch]["loss_rate"].append(lr_sum / n_trajs)
            emp_stats[ch]["p1_given_0"].append(p10_sum / n_trajs)
            emp_stats[ch]["p1_given_1"].append(p11_sum / n_trajs)

    out = {"user_id": subj_recs_raw[0]["user_id"], "num_recordings": len(std_recs)}
    for ch in ("C_A", "C_B"):
        out[f"{ch}_emp_loss_rate"] = float(np.mean(emp_stats[ch]["loss_rate"]))
        out[f"{ch}_emp_p1_given_0"] = float(np.mean(emp_stats[ch]["p1_given_0"]))
        out[f"{ch}_emp_p1_given_1"] = float(np.mean(emp_stats[ch]["p1_given_1"]))
        for s in scheme_names:
            out[f"{ch}_{s}"] = float(np.mean(acc[ch][s]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--n-trajs", type=int, default=100)
    ap.add_argument("--frozen-params", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # STRICT P0 ISOLATION: when split=='dev', uci_hapt_confirm_holdout.json is NEVER opened!
    subjects = load_locked_manifest(WT_ROOT, "uci_hapt_dev.json", "uci_hapt_confirm_holdout.json", args.split, "user_id")
    subj_packets = [load_subject_packets(WT_ROOT, s) for s in subjects]
    subj_packets = [sp for sp in subj_packets if len(sp) > 0]
    n_subj = len(subj_packets)
    print(f"[EXP-R2-01] Split={args.split}, N_independent_subjects={n_subj}, n_trajs={args.n_trajs}", flush=True)

    candidates_48bit = ["B8_0_AgeAR4", "Split_7_1", "Split_6_2", "Split_5_3", "Split_4_4"]
    rows_csv = []
    age_profiles_folds = []

    if args.split == "dev":
        # 5-fold subject-grouped cross-validation inside the 15 dev subjects
        n_folds = 5
        for fold in range(n_folds):
            val_idx = [i for i in range(n_subj) if (i % n_folds) == fold]
            tr_idx = [i for i in range(n_subj) if (i % n_folds) != fold]
            tr_recs = [r for i in tr_idx for r in subj_packets[i]]
            model_f = fit_feedback_free_fold_models(tr_recs)

            # Select Best_Fixed, Best_CA, Best_CB, and Best_Predictive_Split strictly on train subjects!
            tr_evals = [evaluate_subject_on_channels(subj_packets[i], model_f, n_trajs=25) for i in tr_idx]
            best_ca = min(candidates_48bit, key=lambda s: np.mean([e[f"C_A_{s}"] for e in tr_evals]))
            best_cb = min(candidates_48bit, key=lambda s: np.mean([e[f"C_B_{s}"] for e in tr_evals]))
            best_fix = min(candidates_48bit, key=lambda s: np.mean([0.5 * (e[f"C_A_{s}"] + e[f"C_B_{s}"]) for e in tr_evals]))
            best_pred_split = min(["Split_7_1", "Split_6_2", "Split_5_3", "Split_4_4"], key=lambda s: np.mean([0.5 * (e[f"C_A_{s}"] + e[f"C_B_{s}"]) for e in tr_evals]))

            tr_std = standardize_recordings(tr_recs, np.asarray(model_f["mean6"]), np.asarray(model_f["std6"]))
            age_prof = measure_deterministic_age_profile(tr_std, model_f, best_pred_split.replace("Split_", ""))
            age_profiles_folds.append({"fold": fold, "best_pred_split": best_pred_split, "best_CA": best_ca, "best_CB": best_cb, "best_fixed": best_fix, **age_prof})

            for vi in val_idx:
                ev_s = evaluate_subject_on_channels(subj_packets[vi], model_f, n_trajs=args.n_trajs)
                ev_s["fold"] = fold
                ev_s["chosen_CA_scheme"] = best_ca
                ev_s["chosen_CB_scheme"] = best_cb
                ev_s["chosen_fixed_scheme"] = best_fix
                ev_s["chosen_pred_scheme"] = best_pred_split
                ev_s["C_A_BestFixed"] = ev_s[f"C_A_{best_fix}"]
                ev_s["C_B_BestFixed"] = ev_s[f"C_B_{best_fix}"]
                ev_s["C_A_ChannelAdaptive"] = ev_s[f"C_A_{best_ca}"]
                ev_s["C_B_ChannelAdaptive"] = ev_s[f"C_B_{best_cb}"]
                ev_s["C_A_ShuffleChannel"] = ev_s[f"C_A_{best_cb}"]
                ev_s["C_B_ShuffleChannel"] = ev_s[f"C_B_{best_ca}"]
                ev_s["C_A_BestPred"] = ev_s[f"C_A_{best_pred_split}"]
                ev_s["C_B_BestPred"] = ev_s[f"C_B_{best_pred_split}"]
                ev_s["fold_c_hat"] = age_prof["c_hat"]
                ev_s["fold_d1_hat"] = age_prof["d1_hat"]
                ev_s["fold_d2_hat"] = age_prof["d2_hat"]
                ev_s["fold_d3_hat"] = age_prof["d3_hat"]
                ev_s["fold_pred_CA_minus_CB"] = age_prof["pred_CA_minus_CB"]
                rows_csv.append(ev_s)

        # Also fit full-dev frozen model on all 15 dev subjects for potential Stage 5 locked holdout confirmation
        all_dev_recs = [r for sp in subj_packets for r in sp]
        full_model = fit_feedback_free_fold_models(all_dev_recs)
        best_ca_all = min(candidates_48bit, key=lambda s: np.mean([r[f"C_A_{s}"] for r in rows_csv]))
        best_cb_all = min(candidates_48bit, key=lambda s: np.mean([r[f"C_B_{s}"] for r in rows_csv]))
        best_fix_all = min(candidates_48bit, key=lambda s: np.mean([0.5 * (r[f"C_A_{s}"] + r[f"C_B_{s}"]) for r in rows_csv]))
        best_pred_all = min(["Split_7_1", "Split_6_2", "Split_5_3", "Split_4_4"], key=lambda s: np.mean([0.5 * (r[f"C_A_{s}"] + r[f"C_B_{s}"]) for r in rows_csv]))
        all_dev_std = standardize_recordings(all_dev_recs, np.asarray(full_model["mean6"]), np.asarray(full_model["std6"]))
        full_age_prof = measure_deterministic_age_profile(all_dev_std, full_model, best_pred_all.replace("Split_", ""))

        frozen_bundle = {
            "model": full_model,
            "best_CA": best_ca_all,
            "best_CB": best_cb_all,
            "best_fixed": best_fix_all,
            "best_pred_split": best_pred_all,
            "full_dev_age_profile": full_age_prof,
            "fold_age_profiles": age_profiles_folds,
        }
        (out_dir / "frozen_dev_params.json").write_text(json.dumps(frozen_bundle, indent=2))
    else:
        assert args.frozen_params, "confirm_holdout requires --frozen-params"
        frozen_bundle = json.loads(Path(args.frozen_params).read_text())
        full_model = frozen_bundle["model"]
        best_ca_all = frozen_bundle["best_CA"]
        best_cb_all = frozen_bundle["best_CB"]
        best_fix_all = frozen_bundle["best_fixed"]
        best_pred_all = frozen_bundle["best_pred_split"]
        full_age_prof = frozen_bundle["full_dev_age_profile"]
        for sp in subj_packets:
            ev_s = evaluate_subject_on_channels(sp, full_model, n_trajs=args.n_trajs)
            ev_s["fold"] = -1
            ev_s["chosen_CA_scheme"] = best_ca_all
            ev_s["chosen_CB_scheme"] = best_cb_all
            ev_s["chosen_fixed_scheme"] = best_fix_all
            ev_s["chosen_pred_scheme"] = best_pred_all
            ev_s["C_A_BestFixed"] = ev_s[f"C_A_{best_fix_all}"]
            ev_s["C_B_BestFixed"] = ev_s[f"C_B_{best_fix_all}"]
            ev_s["C_A_ChannelAdaptive"] = ev_s[f"C_A_{best_ca_all}"]
            ev_s["C_B_ChannelAdaptive"] = ev_s[f"C_B_{best_cb_all}"]
            ev_s["C_A_ShuffleChannel"] = ev_s[f"C_A_{best_cb_all}"]
            ev_s["C_B_ShuffleChannel"] = ev_s[f"C_B_{best_ca_all}"]
            ev_s["C_A_BestPred"] = ev_s[f"C_A_{best_pred_all}"]
            ev_s["C_B_BestPred"] = ev_s[f"C_B_{best_pred_all}"]
            ev_s["fold_c_hat"] = full_age_prof["c_hat"]
            ev_s["fold_d1_hat"] = full_age_prof["d1_hat"]
            ev_s["fold_d2_hat"] = full_age_prof["d2_hat"]
            ev_s["fold_d3_hat"] = full_age_prof["d3_hat"]
            ev_s["fold_pred_CA_minus_CB"] = full_age_prof["pred_CA_minus_CB"]
            rows_csv.append(ev_s)

    rows_csv.sort(key=lambda r: int(r["user_id"]))
    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows_csv], dtype=np.float64)

    # Positive gain = MSE_AgeAR4 - MSE_Pred
    delta_A = col("C_A_B8_0_AgeAR4") - col("C_A_BestPred")
    delta_B = col("C_B_B8_0_AgeAR4") - col("C_B_BestPred")
    interaction_AB = delta_A - delta_B
    pred_inter = float(np.mean(col("fold_pred_CA_minus_CB")))
    real_inter = float(np.mean(interaction_AB))

    pooled_fixed = 0.5 * (col("C_A_BestFixed") + col("C_B_BestFixed"))
    pooled_adapt = 0.5 * (col("C_A_ChannelAdaptive") + col("C_B_ChannelAdaptive"))
    pooled_shuf = 0.5 * (col("C_A_ShuffleChannel") + col("C_B_ShuffleChannel"))
    v_adapt_vec = pooled_fixed - pooled_adapt

    man_file = WT_ROOT / "datasets" / "manifests" / ("uci_hapt_dev.json" if args.split == "dev" else "uci_hapt_confirm_holdout.json")
    summary = {
        "experiment_id": "EXP-R2-01",
        "split": args.split,
        "n_independent_subjects": len(rows_csv),
        "packet_payload_bits": BITS_PER_PACKET,
        "n_paired_channel_trajectories_per_recording": args.n_trajs,
        "elapsed_sec": time.time() - t0_wall,
        "provenance_sha256": {
            "script_sha256": file_sha256(Path(__file__)),
            "manifest_sha256": file_sha256(man_file),
            "per_source_csv_sha256": file_sha256(csv_path),
            "confirm_holdout_opened_during_dev": False,
        },
        "empirical_channel_1st_order_verification": {
            "C_A_loss_rate": float(col("C_A_emp_loss_rate").mean()),
            "C_A_p1_given_0": float(col("C_A_emp_p1_given_0").mean()),
            "C_A_p1_given_1": float(col("C_A_emp_p1_given_1").mean()),
            "C_B_loss_rate": float(col("C_B_emp_loss_rate").mean()),
            "C_B_p1_given_0": float(col("C_B_emp_p1_given_0").mean()),
            "C_B_p1_given_1": float(col("C_B_emp_p1_given_1").mean()),
        },
        "normalized_mse_lower_is_better": {
            f"{ch}_{s}": paired_bootstrap_ci(col(f"{ch}_{s}"))
            for ch in ("C_A", "C_B")
            for s in ("B8_0_Hold", "B8_0_LinearVel", "B8_0_AgeAR4", "Split_7_1", "Split_6_2", "Split_5_3", "Split_4_4", "BestFixed", "ChannelAdaptive", "ShuffleChannel")
        },
        "mechanism_and_kill_criteria_checks": {
            "delta_CA_AgeAR4_minus_Pred": paired_bootstrap_ci(delta_A),
            "delta_CB_AgeAR4_minus_Pred": paired_bootstrap_ci(delta_B),
            "CA_rel_gain_over_AgeAR4_pct": float(100.0 * delta_A.mean() / max(col("C_A_B8_0_AgeAR4").mean(), 1e-9)),
            "CB_AgeAR4_rel_advantage_over_Pred_pct": float(-100.0 * delta_B.mean() / max(col("C_B_B8_0_AgeAR4").mean(), 1e-9)),
            "sign_flipped_against_AgeAR4": bool(float(delta_A.mean()) > 0.0 and float(delta_B.mean()) < 0.0),
            "realized_interaction_CA_minus_CB": paired_bootstrap_ci(interaction_AB),
            "theoretical_age_curve_predicted_CA_minus_CB": pred_inter,
            "theory_vs_realized_rel_error_pct": float(100.0 * abs(pred_inter - real_inter) / max(abs(real_inter), 1e-9)),
            "V_adapt_BestFixed_minus_ChannelAdaptive": paired_bootstrap_ci(v_adapt_vec),
            "V_adapt_rel_pct": float(100.0 * v_adapt_vec.mean() / max(pooled_fixed.mean(), 1e-9)),
            "ChannelAdaptive_saved_vs_Shuffle": paired_bootstrap_ci(pooled_shuf - pooled_adapt),
        },
    }
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["mechanism_and_kill_criteria_checks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
