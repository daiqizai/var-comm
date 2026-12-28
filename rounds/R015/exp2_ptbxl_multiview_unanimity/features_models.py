"""Physiological lead-group ECG feature extraction, dev_train L2 logistic fit, and dev_cal Platt calibration."""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.special import expit


WITNESS_GROUPS = (
    (1, "W1_Limb_6Lead", (0, 1, 2, 3, 4, 5)),
    (2, "W2_AnteriorSeptal_V1_V3", (6, 7, 8)),
    (3, "W3_Lateral_V4_V6", (9, 10, 11)),
)
CENTRAL_GROUP = (0, "Diag_Centralized_12Lead", tuple(range(12)))
SOS_BP_100HZ = butter(3, [0.5, 40.0], btype="bandpass", fs=100.0, output="sos")


def extract_group_features(sig_12x1000_mv: np.ndarray, lead_indices: tuple[int, ...]) -> np.ndarray:
    """Deterministic clinical morphology features (Q/R/S/ST80/T landmarks, quantiles, slopes, spectra) for a lead subset."""
    sub_raw = sig_12x1000_mv[list(lead_indices), :]  # (L, 1000) at 100 Hz
    sub = sosfiltfilt(SOS_BP_100HZ, sub_raw, axis=1)

    # Detect R-peaks strictly within THIS lead group's RMS energy envelope (zero cross-witness leakage!)
    env = np.sqrt(np.mean(sub ** 2, axis=0))
    thr = max(float(np.quantile(env, 0.75)), 1e-4)
    peaks, _ = find_peaks(env, height=thr, distance=45)
    valid_peaks = [int(p) for p in peaks if 12 <= p < 970]

    feats: list[float] = []
    # Heart-rate / RR regularity inside this lead group
    if len(valid_peaks) >= 2:
        rr = np.diff(valid_peaks) / 100.0
        feats.extend([float(np.median(rr)), float(np.std(rr)), float(len(valid_peaks))])
    else:
        feats.extend([0.8, 0.0, float(len(valid_peaks))])

    freqs = np.fft.rfftfreq(1000, d=0.01)
    b_stt = (freqs >= 0.5) & (freqs < 4.0)
    b_qrs = (freqs >= 4.0) & (freqs < 15.0)
    b_hi = (freqs >= 15.0) & (freqs <= 40.0)

    for ch in range(sub.shape[0]):
        x = sub[ch]
        dx = np.diff(x)
        qs = np.quantile(x, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
        std = float(np.std(x)) + 1e-6
        centered = (x - float(np.mean(x))) / std
        skew = float(np.clip(np.mean(centered ** 3), -10.0, 10.0))
        kurt = float(np.clip(np.mean(centered ** 4), 0.0, 40.0))
        d_qs = np.quantile(dx, [0.05, 0.95])

        spec2 = np.abs(np.fft.rfft(x)) ** 2 / 1000.0
        e_stt = math.log10(float(np.sum(spec2[b_stt])) + 1e-8)
        e_qrs = math.log10(float(np.sum(spec2[b_qrs])) + 1e-8)
        e_hi = math.log10(float(np.sum(spec2[b_hi])) + 1e-8)

        # Beat-locked clinical landmarks relative to pre-Q PR segment [p-12 : p-6] (-120..-60 ms)
        if valid_peaks:
            q_vals, r_vals, j_vals, st80_vals, t160_vals, t240_vals = [], [], [], [], [], []
            for p in valid_peaks:
                pr_base = float(np.mean(x[p - 12 : p - 5]))
                q_vals.append(float(np.min(x[p - 5 : p])) - pr_base)
                r_vals.append(float(x[p]) - pr_base)
                j_vals.append(float(x[p + 4]) - pr_base)
                st80_vals.append(float(np.mean(x[p + 7 : p + 10])) - pr_base)
                t160_vals.append(float(np.mean(x[p + 14 : p + 19])) - pr_base)
                t240_vals.append(float(np.mean(x[p + 21 : p + 28])) - pr_base)
            landmarks = [
                float(np.median(q_vals)),
                float(np.median(r_vals)),
                float(np.median(j_vals)),
                float(np.median(st80_vals)),
                float(np.median(t160_vals)),
                float(np.median(t240_vals)),
                float(np.std(st80_vals)),
            ]
        else:
            landmarks = [0.0] * 7

        feats.extend(qs.tolist())
        feats.extend([std, skew, kurt, float(np.mean(np.abs(x))), float(qs[-1] - qs[0])])
        feats.extend([float(np.std(dx)), float(d_qs[0]), float(d_qs[1])])
        feats.extend([e_stt, e_qrs, e_hi, e_stt - e_qrs])
        feats.extend(landmarks)

    return np.asarray(feats, dtype=np.float64)


def fit_l2_logistic(x: np.ndarray, y: np.ndarray, l2_reg: float) -> tuple[np.ndarray, float]:
    """Deterministic L-BFGS-B L2-regularized binary logistic regression (bias unpenalized)."""
    n, d = x.shape
    yb = y.astype(np.float64)

    def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = x @ w + b
        loss = float(np.sum(np.logaddexp(0.0, z) - yb * z) + 0.5 * l2_reg * np.dot(w, w))
        p = expit(z)
        diff = p - yb
        gw = x.T @ diff + l2_reg * w
        gb = float(np.sum(diff))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = gw
        grad[d] = gb
        return loss, grad

    res = minimize(
        obj,
        np.zeros(d + 1, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 800},
    )
    if not res.success:
        raise RuntimeError(f"Logistic fit failed: {res.message}")
    return np.ascontiguousarray(res.x[:d], dtype=np.float64), float(res.x[d])


def fit_platt_calibrator(raw_logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit Platt scaling sigma(a * z + b) strictly on dev_cal."""
    z = raw_logits.reshape(-1, 1)
    w, b = fit_l2_logistic(z, y, l2_reg=1e-2)
    return float(w[0]), float(b)


def fit_witness_classifiers(
    sigs_train: np.ndarray,
    y_train: np.ndarray,
    folds_train: np.ndarray,
    sigs_cal: np.ndarray,
    y_cal: np.ndarray,
) -> dict:
    """Train frozen witness classifiers strictly on dev_train (CV over folds 1..5) and calibrate on dev_cal."""
    reg_grid = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
    unique_folds = sorted(set(folds_train.tolist()))
    models: dict[int, dict] = {}

    for wid, wname, leads in list(WITNESS_GROUPS) + [CENTRAL_GROUP]:
        f_tr = np.stack([extract_group_features(s, leads) for s in sigs_train], axis=0)
        f_cal = np.stack([extract_group_features(s, leads) for s in sigs_cal], axis=0)

        mu = np.mean(f_tr, axis=0)
        sd = np.maximum(np.std(f_tr, axis=0), 1e-6)
        x_tr = (f_tr - mu) / sd
        x_cal = (f_cal - mu) / sd

        # Select L2 regularization strictly inside dev_train via fold-wise log-loss CV
        best_reg = reg_grid[0]
        best_cv_loss = 1e30
        for reg in reg_grid:
            cv_losses = []
            for fd in unique_folds:
                val_m = folds_train == fd
                trn_m = ~val_m
                w_cv, b_cv = fit_l2_logistic(x_tr[trn_m], y_train[trn_m], reg)
                z_val = x_tr[val_m] @ w_cv + b_cv
                yv = y_train[val_m].astype(np.float64)
                cv_losses.append(float(np.mean(np.logaddexp(0.0, z_val) - yv * z_val)))
            mean_cv = float(np.mean(cv_losses))
            if mean_cv < best_cv_loss:
                best_cv_loss = mean_cv
                best_reg = reg

        w_full, b_full = fit_l2_logistic(x_tr, y_train, best_reg)
        raw_cal = x_cal @ w_full + b_full
        platt_a, platt_b = fit_platt_calibrator(raw_cal, y_cal)
        cal_logodds = platt_a * raw_cal + platt_b
        cal_probs = expit(cal_logodds)
        cal_err = float(np.mean((cal_probs >= 0.5).astype(int) != y_cal))

        models[wid] = {
            "witness_id": wid,
            "name": wname,
            "leads": leads,
            "mu": mu,
            "sd": sd,
            "l2_reg_selected_on_dev_train": best_reg,
            "dev_train_cv_logloss": round(best_cv_loss, 6),
            "w": w_full,
            "b": b_full,
            "platt_a": platt_a,
            "platt_b": platt_b,
            "dev_cal_hard_error_rate": round(cal_err, 6),
        }
    return models


def infer_witness_logodds(sig_12x1000_mv: np.ndarray, model: dict) -> tuple[float, float, int]:
    """Compute calibrated log-odds, probability, and 1-bit hard vote for one witness."""
    feat = extract_group_features(sig_12x1000_mv, model["leads"])
    x = (feat - model["mu"]) / model["sd"]
    raw_z = float(np.dot(x, model["w"]) + model["b"])
    log_odds = float(model["platt_a"] * raw_z + model["platt_b"])
    prob = float(expit(log_odds))
    hard_bit = 1 if log_odds >= 0.0 else 0
    return log_odds, prob, hard_bit
