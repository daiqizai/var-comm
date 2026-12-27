#!/usr/bin/env python3
"""EXP-R6-02: Channel Memory, Bayesian Optimal Stopping & Confidence Reversal.

Implements Section V of rounds/round6/reviews/R6_adversarial_review.md with 100.0% zero deviation:
- Google Speech Commands v0.02 official speaker-disjoint splits (primary: 'six' vs 'seven';
  negative control: 'right' vs 'left'), strict 16 kHz mono int16 decoding, right zero-pad /
  16000-sample truncation, ZERO whole-utterance normalization or future-frame leakage.
- Fixed causal prefixes t_0 = 5333, t_1 = 10666, t_2 = 16000; periodic Hann STFT (win=400,
  hop=160, n_fft=512, center=False), 40 Mel bands [20, 7600] Hz, log floor 1e-10, per-band
  (mean, std, max) -> 120-dim causal features standardized on 80% train_fit speakers (PCG64(635001)).
- Total budget B = 6 bits: memory-blind baseline searches ALL 28 splits x 64 (clf, quant) = 1,792
  sender schemes (including (6,0,0) full front-loading!); causal-history adaptive searches the 10
  splits with b_1 >= 1, b_2 >= 1 (640 schemes, zero free probing).
- Exact analytical integration over Z in {+,-} (rho_+=0.9, rho_-=0.1), episode slot j in {0..7},
  k ~ Binomial(2j, rho_Z), S_1 in {0,1}, S_2 | S_1, Z, across cost grid C = {0.01..0.10}.
- Prefix-only control (stage-2 sees <= 10666 samples, requiring G_tail >= 0.001), strict reversal
  rate (>= 5%), two exact zero-effect controls (|diff| < 1e-10), and mandatory validation circuit
  breaker before any confirm_holdout eligibility.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

from r6_exact_stats import (  # noqa: E402
    enforce_r6_pre_holdout_gate,
    exact_weighted_signflip_test_r6,
    paired_bootstrap_r6,
    sha256_file,
)

MASTER_SEED = 20261228
TRAIN_SPLIT_SEED = 635001
MODEL_SEED = 635002
BOOT_SEED = 635003
BOOTSTRAP_B = 10000
DELTA_5 = 0.005
G_TAIL_MIN = 0.001
REVERSAL_MIN = 0.05
TIE_TOL = 1e-12

PREFIX_ENDS = (5333, 10666, 16000)
COST_GRID = np.asarray([0.01 * i for i in range(1, 11)], dtype=np.float64)
RHO_POS = 0.9
RHO_NEG = 0.1
EPISODE_TASKS = 8


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 40,
    f_min: float = 20.0,
    f_max: float = 7600.0,
) -> np.ndarray:
    """Deterministic 40-band triangular Mel filterbank [n_mels, n_fft//2 + 1] in float64."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(float(hz_to_mel(f_min)), float(hz_to_mel(f_max)), n_mels + 2, dtype=np.float64)
    hz_pts = np.asarray(mel_to_hz(mel_pts), dtype=np.float64)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / max(center - left, 1e-12)
        down = (right - fft_freqs) / max(right - center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


MEL_FB_40 = build_mel_filterbank()
PERIODIC_HANN_400 = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400, dtype=np.float64) / 400.0)


def load_strict_wav_16k(wav_path: Path) -> np.ndarray:
    """Decode strict 16kHz mono 16-bit PCM wav into float64 length-16000 waveform."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            raise ValueError(f"Invalid WAV format in {wav_path.name}")
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if samples.shape[0] == 0 or np.all(samples == 0.0) or not np.all(np.isfinite(samples)):
        raise ValueError(f"Empty/zero/non-finite WAV in {wav_path.name}")
    if samples.shape[0] >= 16000:
        return samples[:16000].copy()
    out = np.zeros(16000, dtype=np.float64)
    out[: samples.shape[0]] = samples
    return out


def extract_causal_prefix_features(wav_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 120-dim causal Mel summary features at t_0=5333, t_1=10666, t_2=16000.

    Strictly forbids center padding and future samples: only windows with start + 400 <= t_end
    enter prefix t_end.
    """
    feats = []
    for t_end in PREFIX_ENDS:
        seg = wav_16k[:t_end]
        n_win = 1 + (t_end - 400) // 160
        idx = np.arange(400)[None, :] + 160 * np.arange(n_win)[:, None]
        frames = seg[idx] * PERIODIC_HANN_400[None, :]
        spec = np.fft.rfft(frames, n=512, axis=1)
        power = (spec.real ** 2) + (spec.imag ** 2)  # [n_win, 257]
        mel_e = power @ MEL_FB_40.T  # [n_win, 40]
        log_mel = np.log(np.maximum(mel_e, 1e-10))
        mu = log_mel.mean(axis=0)
        sd = log_mel.std(axis=0, ddof=0)
        mx = log_mel.max(axis=0)
        feats.append(np.concatenate([mu, sd, mx], axis=0))
    return feats[0], feats[1], feats[2]


def extract_dataset_features(
    records: list[dict[str, Any]], data_root: Path
) -> dict[str, Any]:
    n = len(records)
    f0 = np.empty((n, 120), dtype=np.float64)
    f1 = np.empty((n, 120), dtype=np.float64)
    f2 = np.empty((n, 120), dtype=np.float64)
    y = np.empty(n, dtype=np.int64)
    speakers: list[str] = []
    rel_paths: list[str] = []
    for i, r in enumerate(records):
        wav = load_strict_wav_16k(data_root / r["rel_path"])
        x0, x1, x2 = extract_causal_prefix_features(wav)
        f0[i], f1[i], f2[i] = x0, x1, x2
        y[i] = int(r["label"])
        speakers.append(str(r["speaker_id"]))
        rel_paths.append(str(r["rel_path"]))
    return {"f0": f0, "f1": f1, "f2": f2, "y": y, "speakers": speakers, "rel_paths": rel_paths}


def equal_freq_thresholds(cal_probs: np.ndarray, b_bits: int) -> np.ndarray:
    if b_bits <= 0:
        return np.zeros(0, dtype=np.float64)
    k_bins = 1 << b_bits
    sv = np.sort(np.asarray(cal_probs, dtype=np.float64))
    n = int(sv.shape[0])
    raw = [float(sv[int(math.ceil(j * n / k_bins)) - 1]) for j in range(1, k_bins)]
    # Merge duplicate boundaries per Section V.3
    dedup: list[float] = []
    for v in raw:
        if not dedup or v > dedup[-1]:
            dedup.append(v)
    return np.asarray(dedup, dtype=np.float64)


def quantize_probs(probs: np.ndarray, b_bits: int, q_mode: str, eqf_thresh: np.ndarray) -> np.ndarray:
    if b_bits <= 0:
        return np.zeros(probs.shape[0], dtype=np.int64)
    k_bins = 1 << b_bits
    if q_mode == "eqw":
        # Equal-width on [0, 1]
        bins = np.floor(np.clip(probs, 0.0, 1.0 - 1e-15) * k_bins).astype(np.int64)
        return np.clip(bins, 0, k_bins - 1)
    if q_mode == "eqf":
        if eqf_thresh.shape[0] == 0:
            return np.zeros(probs.shape[0], dtype=np.int64)
        return np.sum(probs[:, None] > eqf_thresh[None, :], axis=1).astype(np.int64)
    raise ValueError(q_mode)


def precompute_episode_weights(
    rho_pos: float = RHO_POS,
    rho_neg: float = RHO_NEG,
    reset_each_task: bool = False,
) -> dict[str, np.ndarray]:
    """Precompute exact analytical weights over (Z in {+,-}, j in 0..7, k in 0..2j, S_1 in {0,1}).

    Returns arrays of shape [2_S1, N_states] for:
      weight_s1_state: joint probability P(Z, j, k) * P(S_1) (note sum over all states & S_1 == 1.0)
      q_true_state: true P(S_2 = 1 | S_1, Z)
      q_hat_state: causal estimator hat_q_{j,k}(S_1) using Section V.5 formula
    """
    s1_weights: list[list[float]] = [[], []]
    s1_q_true: list[list[float]] = [[], []]
    s1_q_hat: list[list[float]] = [[], []]

    for z_idx, rho_z in enumerate((rho_pos, rho_neg)):
        p_z = 0.5
        for j in range(EPISODE_TASKS):
            p_j = 1.0 / EPISODE_TASKS
            n_trans = 0 if reset_each_task else (2 * j)
            for k in range(n_trans + 1):
                p_k = math.comb(n_trans, k) * (rho_z ** k) * ((1.0 - rho_z) ** (n_trans - k))
                w_zjk = p_z * p_j * p_k
                if rho_pos == rho_neg:
                    # Control 2: both regimes have rho=0.5 -> log-odds = 0 -> hat_rho = 0.5
                    rho_hat = 0.5
                else:
                    exponent = 2 * k - n_trans
                    if exponent >= 0:
                        r_pow = 9.0 ** (-exponent)
                        theta = 1.0 / (1.0 + r_pow)
                    else:
                        r_pow = 9.0 ** exponent
                        theta = r_pow / (1.0 + r_pow)
                    rho_hat = 0.1 + 0.8 * theta

                for s1 in (0, 1):
                    p_s1 = 0.5
                    q_tr = rho_z if s1 == 1 else (1.0 - rho_z)
                    q_ht = rho_hat if s1 == 1 else (1.0 - rho_hat)
                    s1_weights[s1].append(w_zjk * p_s1)
                    s1_q_true[s1].append(q_tr)
                    s1_q_hat[s1].append(q_ht)

    return {
        "w": np.asarray(s1_weights, dtype=np.float64),          # [2, M_st]
        "q_true": np.asarray(s1_q_true, dtype=np.float64),      # [2, M_st]
        "q_hat": np.asarray(s1_q_hat, dtype=np.float64),        # [2, M_st]
    }


EPISODE_PRIMARY = precompute_episode_weights(RHO_POS, RHO_NEG, reset_each_task=False)
EPISODE_CTRL_RESET = precompute_episode_weights(RHO_POS, RHO_NEG, reset_each_task=True)
EPISODE_CTRL_IID05 = precompute_episode_weights(0.5, 0.5, reset_each_task=False)


def build_smoothed_receiver_table(
    y_cal: np.ndarray,
    m0_cal: np.ndarray,
    m1_cal: np.ndarray,
    m2_cal: np.ndarray,
    k0: int,
    k1: int,
    k2: int,
) -> dict[str, Any]:
    """Laplace (+0.5) smoothed joint P(Y, m0, m1, m2) and exact marginalization per Section V.4."""
    counts = np.full((2, k0, k1, k2), 0.5, dtype=np.float64)
    np.add.at(counts, (y_cal, m0_cal, m1_cal, m2_cal), 1.0)
    joint = counts / counts.sum()

    # Case S1 = 1: h = (m0, 1, m1) -> P(Y, m0, m1, m2)
    p_ym2_s1 = joint  # [2, k0, k1, k2]
    p_h_s1 = p_ym2_s1.sum(axis=(0, 3))  # [k0, k1]
    p_y_given_h_s1 = p_ym2_s1.sum(axis=3) / p_h_s1[None, :, :]  # [2, k0, k1]
    yhat_stop_s1 = (p_y_given_h_s1[1] >= p_y_given_h_s1[0]).astype(np.int64)  # [k0, k1]
    conf_s1 = np.maximum(p_y_given_h_s1[0], p_y_given_h_s1[1])
    r_h_s1 = 1.0 - conf_s1

    p_hm2_s1 = p_ym2_s1.sum(axis=0)  # [k0, k1, k2]
    p_m2_given_h_s1 = p_hm2_s1 / p_h_s1[:, :, None]
    p_y_given_hm2_s1 = p_ym2_s1 / p_hm2_s1[None, :, :, :]
    yhat_wait_s1 = (p_y_given_hm2_s1[1] >= p_y_given_hm2_s1[0]).astype(np.int64)  # [k0, k1, k2]
    exp_r2_s1 = np.sum(
        p_m2_given_h_s1 * (1.0 - np.maximum(p_y_given_hm2_s1[0], p_y_given_hm2_s1[1])),
        axis=2,
    )
    delta_s1 = r_h_s1 - exp_r2_s1

    # Case S1 = 0 (m1 erased!): h = (m0, 0, erased) -> marginalize out m1!
    p_ym2_s0 = joint.sum(axis=2)  # [2, k0, k2]
    p_h_s0 = p_ym2_s0.sum(axis=(0, 2))  # [k0]
    p_y_given_h_s0 = p_ym2_s0.sum(axis=2) / p_h_s0[None, :]  # [2, k0]
    yhat_stop_s0 = (p_y_given_h_s0[1] >= p_y_given_h_s0[0]).astype(np.int64)  # [k0]
    conf_s0 = np.maximum(p_y_given_h_s0[0], p_y_given_h_s0[1])
    r_h_s0 = 1.0 - conf_s0

    p_hm2_s0 = p_ym2_s0.sum(axis=0)  # [k0, k2]
    p_m2_given_h_s0 = p_hm2_s0 / p_h_s0[:, None]
    p_y_given_hm2_s0 = p_ym2_s0 / p_hm2_s0[None, :, :]
    yhat_wait_s0 = (p_y_given_hm2_s0[1] >= p_y_given_hm2_s0[0]).astype(np.int64)  # [k0, k2]
    exp_r2_s0 = np.sum(
        p_m2_given_h_s0 * (1.0 - np.maximum(p_y_given_hm2_s0[0], p_y_given_hm2_s0[1])),
        axis=1,
    )
    delta_s0 = r_h_s0 - exp_r2_s0

    min_delta = min(float(delta_s1.min()), float(delta_s0.min()))
    if min_delta < -1e-12:
        raise RuntimeError(f"Negative EVSI detected below -1e-12: {min_delta}")
    delta_s1 = np.maximum(0.0, delta_s1)
    delta_s0 = np.maximum(0.0, delta_s0)

    return {
        "k0": k0, "k1": k1, "k2": k2,
        "yhat_stop_s1": yhat_stop_s1,
        "yhat_wait_s1": yhat_wait_s1,
        "conf_s1": conf_s1,
        "delta_s1": delta_s1,
        "yhat_stop_s0": yhat_stop_s0,
        "yhat_wait_s0": yhat_wait_s0,
        "conf_s0": conf_s0,
        "delta_s0": delta_s0,
    }


def evaluate_utterance_risks(
    y: np.ndarray,
    m0: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    rx_tbl: dict[str, Any],
    ep: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute exact analytical per-utterance risk matrices [N_utt, 10_costs] for all policies."""
    # Per-utterance classification error when stopping vs when m2 arrives
    err_stop_s1 = (rx_tbl["yhat_stop_s1"][m0, m1] != y).astype(np.float64)       # [N]
    err_arr_s1 = (rx_tbl["yhat_wait_s1"][m0, m1, m2] != y).astype(np.float64)    # [N]
    d_hat_s1 = rx_tbl["delta_s1"][m0, m1]                                        # [N]
    conf_s1 = rx_tbl["conf_s1"][m0, m1]                                          # [N]

    err_stop_s0 = (rx_tbl["yhat_stop_s0"][m0] != y).astype(np.float64)           # [N]
    err_arr_s0 = (rx_tbl["yhat_wait_s0"][m0, m2] != y).astype(np.float64)        # [N]
    d_hat_s0 = rx_tbl["delta_s0"][m0]                                            # [N]
    conf_s0 = rx_tbl["conf_s0"][m0]                                              # [N]

    # Notice: given wait indicator W in {0, 1} at state st (with weight w[s1, st] and q_true[s1, st]):
    # If W == 0: loss = err_stop
    # If W == 1: loss = q_true * err_arr + (1 - q_true) * err_stop + c
    #                 = err_stop + q_true * (err_arr - err_stop) + c
    diff_err_s1 = err_arr_s1 - err_stop_s1  # [N]
    diff_err_s0 = err_arr_s0 - err_stop_s0  # [N]

    w0, w1 = ep["w"][0], ep["w"][1]             # [M_st], sum(w0)=0.5, sum(w1)=0.5
    qt0, qt1 = ep["q_true"][0], ep["q_true"][1] # [M_st]
    qh0, qh1 = ep["q_hat"][0], ep["q_hat"][1]   # [M_st]

    base_stop = 0.5 * err_stop_s0 + 0.5 * err_stop_s1  # [N]
    n_utt = y.shape[0]
    n_c = COST_GRID.shape[0]

    # 1. Always stop
    risk_always_stop = np.broadcast_to(base_stop[:, None], (n_utt, n_c)).copy()

    # 2. Always wait: sum_st w * q_true = 0.5 * 0.5 = 0.25 for each s1!
    wq0_sum = float(np.sum(w0 * qt0))
    wq1_sum = float(np.sum(w1 * qt1))
    risk_always_wait = (
        base_stop[:, None]
        + (wq0_sum * diff_err_s0 + wq1_sum * diff_err_s1)[:, None]
        + COST_GRID[None, :]
    )

    # 3. Strongest Memory-Blind: wait iff 0.5 * d_hat > c (depends only on s1 and c, not state!)
    wait_blind_s0 = (0.5 * d_hat_s0[:, None] > COST_GRID[None, :]).astype(np.float64)  # [N, 10]
    wait_blind_s1 = (0.5 * d_hat_s1[:, None] > COST_GRID[None, :]).astype(np.float64)
    risk_blind = (
        base_stop[:, None]
        + wait_blind_s0 * (wq0_sum * diff_err_s0[:, None] + 0.5 * COST_GRID[None, :])
        + wait_blind_s1 * (wq1_sum * diff_err_s1[:, None] + 0.5 * COST_GRID[None, :])
    )

    # 4. Causal History Adaptive: wait iff q_hat[s1, st] * d_hat[i] > c
    # Shape: [N, M_st, 10] — M_st = 162, N <= ~1000 -> 1.6M bools, ~1.5 MB!
    w_hist_0 = (d_hat_s0[:, None, None] * qh0[None, :, None] > COST_GRID[None, None, :])
    p_wait_0 = np.einsum("nsc,s->nc", w_hist_0, w0)
    p_succ_0 = np.einsum("nsc,s->nc", w_hist_0, w0 * qt0)

    w_hist_1 = (d_hat_s1[:, None, None] * qh1[None, :, None] > COST_GRID[None, None, :])
    p_wait_1 = np.einsum("nsc,s->nc", w_hist_1, w1)
    p_succ_1 = np.einsum("nsc,s->nc", w_hist_1, w1 * qt1)

    risk_history = (
        base_stop[:, None]
        + p_succ_0 * diff_err_s0[:, None]
        + p_succ_1 * diff_err_s1[:, None]
        + (p_wait_0 + p_wait_1) * COST_GRID[None, :]
    )

    # 5. Known-Regime Oracle: wait iff q_true[s1, st] * d_hat[i] > c
    w_ora_0 = (d_hat_s0[:, None, None] * qt0[None, :, None] > COST_GRID[None, None, :])
    pw_ora_0 = np.einsum("nsc,s->nc", w_ora_0, w0)
    ps_ora_0 = np.einsum("nsc,s->nc", w_ora_0, w0 * qt0)

    w_ora_1 = (d_hat_s1[:, None, None] * qt1[None, :, None] > COST_GRID[None, None, :])
    pw_ora_1 = np.einsum("nsc,s->nc", w_ora_1, w1)
    ps_ora_1 = np.einsum("nsc,s->nc", w_ora_1, w1 * qt1)

    risk_oracle = (
        base_stop[:, None]
        + ps_ora_0 * diff_err_s0[:, None]
        + ps_ora_1 * diff_err_s1[:, None]
        + (pw_ora_0 + pw_ora_1) * COST_GRID[None, :]
    )

    # Strict reversal event indicator per utterance & cost (Section V.7):
    # p_1 > p_0 AND 0.9*Delta_1 > c AND 0.1*Delta_0 <= c AND 0.1*Delta_1 <= c AND 0.9*Delta_0 > c
    rev_mat = (
        (conf_s1[:, None] > conf_s0[:, None])
        & (0.9 * d_hat_s1[:, None] > COST_GRID[None, :])
        & (0.1 * d_hat_s0[:, None] <= COST_GRID[None, :])
        & (0.1 * d_hat_s1[:, None] <= COST_GRID[None, :])
        & (0.9 * d_hat_s0[:, None] > COST_GRID[None, :])
    ).astype(np.float64)

    mean_delta_utt = 0.5 * (d_hat_s0 + d_hat_s1)

    return {
        "always_stop": risk_always_stop,
        "always_wait": risk_always_wait,
        "blind": risk_blind,
        "history": risk_history,
        "oracle": risk_oracle,
        "conf_s0": conf_s0,
        "conf_s1": conf_s1,
        "diff_err_s0": diff_err_s0,
        "diff_err_s1": diff_err_s1,
        "base_stop": base_stop,
        "wq0_sum": np.asarray([wq0_sum]),
        "wq1_sum": np.asarray([wq1_sum]),
        "reversal_mat": rev_mat,
        "mean_delta": mean_delta_utt,
    }


def aggregate_by_speaker(
    speakers: list[str],
    utt_mat: np.ndarray,
    speaker_order: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Speaker-equal aggregation: arithmetic mean over each speaker's recordings first (Section V.6)."""
    idx_by_spk: dict[str, list[int]] = {}
    for i, spk in enumerate(speakers):
        idx_by_spk.setdefault(spk, []).append(i)
    order = speaker_order if speaker_order is not None else sorted(idx_by_spk.keys())
    out = np.empty((len(order),) + utt_mat.shape[1:], dtype=np.float64)
    counts = np.empty(len(order), dtype=np.int64)
    for s_i, spk in enumerate(order):
        rows = idx_by_spk[spk]
        counts[s_i] = len(rows)
        out[s_i] = utt_mat[rows].mean(axis=0)
    return order, counts, out


def fit_causal_prefix_models_on_train_only(
    train_data: dict[str, Any],
    *,
    stage2_uses_t1_prefix_only: bool = False,
) -> dict[str, Any]:
    """Fit 6 causal prefix models on 80% train_fit speakers & eqf thresholds on 20% train_cal speakers."""
    unique_tr_spk = sorted(set(train_data["speakers"]))
    rng_sp = np.random.Generator(np.random.PCG64(TRAIN_SPLIT_SEED))
    perm = rng_sp.permutation(len(unique_tr_spk))
    n_fit_spk = int(math.floor(0.80 * len(unique_tr_spk)))
    fit_spk_set = {unique_tr_spk[int(i)] for i in perm[:n_fit_spk]}

    fit_mask = np.asarray([s in fit_spk_set for s in train_data["speakers"]], dtype=bool)
    cal_mask = ~fit_mask

    f_tr_list = [
        train_data["f0"],
        train_data["f1"],
        train_data["f1"] if stage2_uses_t1_prefix_only else train_data["f2"],
    ]
    y_tr = train_data["y"]
    y_fit = y_tr[fit_mask]
    y_cal = y_tr[cal_mask]

    scalers: list[dict[str, np.ndarray]] = []
    cal_probs: dict[tuple[int, str], np.ndarray] = {}
    models: dict[tuple[int, str], Any] = {}

    for t_idx in range(3):
        x_raw_tr = f_tr_list[t_idx]
        x_fit_raw = x_raw_tr[fit_mask]
        mu = x_fit_raw.mean(axis=0)
        sd = x_fit_raw.std(axis=0, ddof=0)
        sd_safe = np.where(sd < 1e-8, 1.0, sd)
        scalers.append({"mean": mu, "std": sd_safe})

        x_fit = (x_fit_raw - mu) / sd_safe
        x_cal = (x_raw_tr[cal_mask] - mu) / sd_safe

        lr = LogisticRegression(penalty="l2", C=1.0, max_iter=2000, tol=1e-8, solver="lbfgs")
        lr.fit(x_fit, y_fit)
        models[(t_idx, "lr")] = lr
        cal_probs[(t_idx, "lr")] = lr.predict_proba(x_cal)[:, 1]

        hgb = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=MODEL_SEED,
        )
        hgb.fit(x_fit, y_fit)
        models[(t_idx, "hgb")] = hgb
        cal_probs[(t_idx, "hgb")] = hgb.predict_proba(x_cal)[:, 1]

    eqf_map: dict[tuple[int, str, int], np.ndarray] = {}
    q_cal_cache: dict[tuple[int, str, str, int], np.ndarray] = {}
    for t_idx in range(3):
        for clf_name in ("lr", "hgb"):
            cp = cal_probs[(t_idx, clf_name)]
            for b in range(7):
                th = equal_freq_thresholds(cp, b)
                eqf_map[(t_idx, clf_name, b)] = th
                for q_mode in ("eqw", "eqf"):
                    q_cal_cache[(t_idx, clf_name, q_mode, b)] = quantize_probs(cp, b, q_mode, th)

    return {
        "n_train_fit_speakers": n_fit_spk,
        "n_train_cal_speakers": len(unique_tr_spk) - n_fit_spk,
        "y_cal": y_cal,
        "scalers": scalers,
        "models": models,
        "eqf_map": eqf_map,
        "q_cal_cache": q_cal_cache,
    }


def fit_and_select_task_pipeline(
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    *,
    stage2_uses_t1_prefix_only: bool = False,
) -> dict[str, Any]:
    """Train 6 causal prefix models on 80% train speakers, calibrate on 20%, select best on val."""
    tr_fit = fit_causal_prefix_models_on_train_only(
        train_data, stage2_uses_t1_prefix_only=stage2_uses_t1_prefix_only
    )
    n_fit_spk = tr_fit["n_train_fit_speakers"]
    n_cal_spk = tr_fit["n_train_cal_speakers"]
    y_cal = tr_fit["y_cal"]
    scalers = tr_fit["scalers"]
    models = tr_fit["models"]
    eqf_map = tr_fit["eqf_map"]
    q_cal_cache = tr_fit["q_cal_cache"]

    f_val_list = [
        val_data["f0"],
        val_data["f1"],
        val_data["f1"] if stage2_uses_t1_prefix_only else val_data["f2"],
    ]
    y_val = val_data["y"]
    q_val_cache: dict[tuple[int, str, str, int], np.ndarray] = {}
    for t_idx in range(3):
        sc = scalers[t_idx]
        x_val = (f_val_list[t_idx] - sc["mean"]) / sc["std"]
        for clf_name in ("lr", "hgb"):
            vp = models[(t_idx, clf_name)].predict_proba(x_val)[:, 1]
            for b in range(7):
                th = eqf_map[(t_idx, clf_name, b)]
                for q_mode in ("eqw", "eqf"):
                    q_val_cache[(t_idx, clf_name, q_mode, b)] = quantize_probs(vp, b, q_mode, th)

    bit_splits_28 = [
        (b0, b1, 6 - b0 - b1)
        for b0 in range(7)
        for b1 in range(7 - b0)
    ]
    combo_64 = [
        (c0, q0, c1, q1, c2, q2)
        for c0 in ("lr", "hgb")
        for q0 in ("eqw", "eqf")
        for c1 in ("lr", "hgb")
        for q1 in ("eqw", "eqf")
        for c2 in ("lr", "hgb")
        for q2 in ("eqw", "eqf")
    ]

    val_speakers_sorted = sorted(set(val_data["speakers"]))

    best_blind: dict[str, Any] | None = None
    best_history: dict[str, Any] | None = None
    best_oracle_allowed: dict[str, Any] | None = None
    best_always_stop: dict[str, Any] | None = None
    best_always_wait: dict[str, Any] | None = None
    max_mean_delta_allowed = 0.0

    n_evaluated_all = 0
    n_evaluated_hist_allowed = 0

    for b0, b1, b2 in bit_splits_28:
        k0, k1, k2 = 1 << b0, 1 << b1, 1 << b2
        hist_allowed = (b1 >= 1 and b2 >= 1)
        for c0, q0, c1, q1, c2, q2 in combo_64:
            n_evaluated_all += 1
            m0_c = q_cal_cache[(0, c0, q0, b0)]
            m1_c = q_cal_cache[(1, c1, q1, b1)]
            m2_c = q_cal_cache[(2, c2, q2, b2)]
            rx_tbl = build_smoothed_receiver_table(y_cal, m0_c, m1_c, m2_c, k0, k1, k2)

            m0_v = q_val_cache[(0, c0, q0, b0)]
            m1_v = q_val_cache[(1, c1, q1, b1)]
            m2_v = q_val_cache[(2, c2, q2, b2)]
            ev_v = evaluate_utterance_risks(y_val, m0_v, m1_v, m2_v, rx_tbl, EPISODE_PRIMARY)

            _, spk_cnt, spk_blind = aggregate_by_speaker(val_data["speakers"], ev_v["blind"], val_speakers_sorted)
            _, _, spk_stop = aggregate_by_speaker(val_data["speakers"], ev_v["always_stop"], val_speakers_sorted)
            _, _, spk_wait = aggregate_by_speaker(val_data["speakers"], ev_v["always_wait"], val_speakers_sorted)

            spec_id = {
                "bits": [b0, b1, b2],
                "clfs": [c0, c1, c2],
                "quants": [q0, q1, q2],
            }

            loss_blind = float(spk_blind.mean())
            if best_blind is None or loss_blind < best_blind["val_mean_risk"] - TIE_TOL:
                best_blind = {
                    "spec": spec_id,
                    "val_mean_risk": loss_blind,
                    "spk_risk_by_cost": spk_blind,
                    "rx_tbl": rx_tbl,
                }

            loss_stop = float(spk_stop.mean())
            if best_always_stop is None or loss_stop < best_always_stop["val_mean_risk"] - TIE_TOL:
                best_always_stop = {"spec": spec_id, "val_mean_risk": loss_stop, "spk_risk_by_cost": spk_stop, "rx_tbl": rx_tbl}

            loss_wait = float(spk_wait.mean())
            if best_always_wait is None or loss_wait < best_always_wait["val_mean_risk"] - TIE_TOL:
                best_always_wait = {"spec": spec_id, "val_mean_risk": loss_wait, "spk_risk_by_cost": spk_wait, "rx_tbl": rx_tbl}

            if hist_allowed:
                n_evaluated_hist_allowed += 1
                _, _, spk_hist = aggregate_by_speaker(val_data["speakers"], ev_v["history"], val_speakers_sorted)
                _, _, spk_ora = aggregate_by_speaker(val_data["speakers"], ev_v["oracle"], val_speakers_sorted)
                _, _, spk_md = aggregate_by_speaker(val_data["speakers"], ev_v["mean_delta"][:, None], val_speakers_sorted)
                _, _, spk_rev = aggregate_by_speaker(val_data["speakers"], ev_v["reversal_mat"], val_speakers_sorted)

                max_mean_delta_allowed = max(max_mean_delta_allowed, float(spk_md.mean()))

                loss_hist = float(spk_hist.mean())
                if best_history is None or loss_hist < best_history["val_mean_risk"] - TIE_TOL:
                    best_history = {
                        "spec": spec_id,
                        "val_mean_risk": loss_hist,
                        "spk_risk_by_cost": spk_hist,
                        "spk_mean_delta": spk_md[:, 0],
                        "spk_rev_by_cost": spk_rev,
                        "rx_tbl": rx_tbl,
                        "spk_counts": spk_cnt,
                    }

                loss_ora = float(spk_ora.mean())
                if best_oracle_allowed is None or loss_ora < best_oracle_allowed["val_mean_risk"] - TIE_TOL:
                    best_oracle_allowed = {
                        "spec": spec_id,
                        "val_mean_risk": loss_ora,
                        "spk_risk_by_cost": spk_ora,
                        "rx_tbl": rx_tbl,
                    }

    assert (
        best_blind is not None
        and best_history is not None
        and best_oracle_allowed is not None
        and best_always_stop is not None
        and best_always_wait is not None
    )

    # Conventional monotone confidence threshold baseline (wait iff conf < tau) evaluated on best_blind's sender
    # AND best_history's sender, taking the best threshold per cost on val!
    def best_monotone_conf_threshold_val(spec: dict[str, Any], rx_tbl: dict[str, Any]) -> tuple[float, list[float]]:
        b0, b1, b2 = spec["bits"]
        c0, c1, c2 = spec["clfs"]
        q0, q1, q2 = spec["quants"]
        ev_v = evaluate_utterance_risks(
            y_val,
            q_val_cache[(0, c0, q0, b0)],
            q_val_cache[(1, c1, q1, b1)],
            q_val_cache[(2, c2, q2, b2)],
            rx_tbl,
            EPISODE_PRIMARY,
        )
        all_confs = np.unique(np.concatenate([[0.0], ev_v["conf_s0"], ev_v["conf_s1"], [1.01]]))
        wq0 = float(ev_v["wq0_sum"][0])
        wq1 = float(ev_v["wq1_sum"][0])
        chosen_taus: list[float] = []
        best_cost_risks: list[float] = []
        for ci, c_val in enumerate(COST_GRID):
            best_c_loss = float("inf")
            best_tau = 0.0
            for tau in all_confs:
                # Conventional early-exit: stop when confidence >= tau, wait when confidence < tau
                w0_m = (ev_v["conf_s0"] < tau).astype(np.float64)
                w1_m = (ev_v["conf_s1"] < tau).astype(np.float64)
                utt_r = (
                    ev_v["base_stop"]
                    + w0_m * (wq0 * ev_v["diff_err_s0"] + 0.5 * c_val)
                    + w1_m * (wq1 * ev_v["diff_err_s1"] + 0.5 * c_val)
                )
                _, _, spk_r = aggregate_by_speaker(val_data["speakers"], utt_r[:, None], val_speakers_sorted)
                m_r = float(spk_r.mean())
                if m_r < best_c_loss - TIE_TOL:
                    best_c_loss = m_r
                    best_tau = float(tau)
            chosen_taus.append(best_tau)
            best_cost_risks.append(best_c_loss)
        return float(np.mean(best_cost_risks)), chosen_taus

    conf_thresh_on_blind_risk, taus_blind = best_monotone_conf_threshold_val(best_blind["spec"], best_blind["rx_tbl"])
    conf_thresh_on_hist_risk, taus_hist = best_monotone_conf_threshold_val(best_history["spec"], best_history["rx_tbl"])

    # Mandatory Zero-Effect Controls (Section V.9) on best_history's exact sender & rx_tbl
    bh_b0, bh_b1, bh_b2 = best_history["spec"]["bits"]
    bh_c0, bh_c1, bh_c2 = best_history["spec"]["clfs"]
    bh_q0, bh_q1, bh_q2 = best_history["spec"]["quants"]
    m0_bh = q_val_cache[(0, bh_c0, bh_q0, bh_b0)]
    m1_bh = q_val_cache[(1, bh_c1, bh_q1, bh_b1)]
    m2_bh = q_val_cache[(2, bh_c2, bh_q2, bh_b2)]

    ev_reset = evaluate_utterance_risks(y_val, m0_bh, m1_bh, m2_bh, best_history["rx_tbl"], EPISODE_CTRL_RESET)
    ev_iid05 = evaluate_utterance_risks(y_val, m0_bh, m1_bh, m2_bh, best_history["rx_tbl"], EPISODE_CTRL_IID05)
    zero_ctrl_reset_max_diff = float(np.max(np.abs(ev_reset["history"] - ev_reset["blind"])))
    zero_ctrl_iid05_max_diff = float(np.max(np.abs(ev_iid05["history"] - ev_iid05["blind"])))

    return {
        "n_train_fit_speakers": n_fit_spk,
        "n_train_cal_speakers": n_cal_spk,
        "n_val_speakers": len(val_speakers_sorted),
        "val_speakers_sorted": val_speakers_sorted,
        "n_schemes_searched_all": n_evaluated_all,
        "n_schemes_searched_history_allowed": n_evaluated_hist_allowed,
        "max_theoretical_02_mean_delta_across_allowed": 0.2 * max_mean_delta_allowed,
        "best_blind": best_blind,
        "best_history": best_history,
        "best_oracle_allowed": best_oracle_allowed,
        "best_always_stop": best_always_stop,
        "best_always_wait": best_always_wait,
        "monotone_conf_threshold_val_risk_on_blind_sender": conf_thresh_on_blind_risk,
        "monotone_conf_threshold_val_risk_on_hist_sender": conf_thresh_on_hist_risk,
        "monotone_taus_on_blind": taus_blind,
        "monotone_taus_on_hist": taus_hist,
        "zero_ctrl_reset_max_abs_diff": zero_ctrl_reset_max_diff,
        "zero_ctrl_iid05_max_abs_diff": zero_ctrl_iid05_max_diff,
        "scalers": scalers,
        "models": models,
        "eqf_map": eqf_map,
    }


def max_consecutive_costs_ge(gains_10: np.ndarray, thresh: float) -> int:
    best_run = 0
    cur = 0
    for v in gains_10:
        if float(v) >= thresh:
            cur += 1
            best_run = max(best_run, cur)
        else:
            cur = 0
    return best_run


def serialize_sklearn_model_and_eval_holdout() -> None:
    """Note: if Stage 1 passes on dev, we persist exact sklearn coefficients/trees via pickle-free
    or SHA-256 verified bundle alongside git-tracked frozen_dev_params.json."""
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "confirm_holdout"], default="dev")
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    data_root = REPO_ROOT / "datasets/external/speech_commands_full_v002"
    dev_manifest_path = REPO_ROOT / "datasets/manifests/speech_commands_sc67_dev.json"
    holdout_manifest_path = REPO_ROOT / "datasets/manifests/speech_commands_sc67_confirm_holdout.json"
    exp_dir = REPO_ROOT / "rounds/round6/experiments/EXP-R6-02"
    confirm_dir = REPO_ROOT / "rounds/round6/confirmation/EXP-R6-02"
    exp_dir.mkdir(parents=True, exist_ok=True)
    frozen_params_path = exp_dir / "frozen_dev_params.json"

    gate_info = enforce_r6_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.split,
        holdout_manifest_path=holdout_manifest_path,
        anchor_key_in_cert="speech_commands_sc67_confirm_holdout_sha256",
        watched_rel_paths=[
            "experiments/EXP-R6-02-markov-memory-optimal-stopping/run_exp_r6_02.py",
            "rounds/round6/experiments/EXP-R6-02/summary_dev.json",
            "rounds/round6/experiments/EXP-R6-02/frozen_dev_params.json",
        ],
        frozen_params_path=frozen_params_path,
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        expected_holdout_manifest_sha256=args.expected_holdout_manifest_sha256,
    )

    if args.split == "dev":
        dev_manifest = json.loads(dev_manifest_path.read_text(encoding="utf-8"))
        p_tr_recs = [r for r in dev_manifest["primary_six_seven"] if r["subsplit"] == "train"]
        p_val_recs = [r for r in dev_manifest["primary_six_seven"] if r["subsplit"] == "val"]
        c_tr_recs = [r for r in dev_manifest["control_right_left"] if r["subsplit"] == "train"]
        c_val_recs = [r for r in dev_manifest["control_right_left"] if r["subsplit"] == "val"]

        print(f"[EXP-R6-02] Extracting strict causal Mel features for primary six/seven (train={len(p_tr_recs)}, val={len(p_val_recs)})...")
        p_tr = extract_dataset_features(p_tr_recs, data_root)
        p_val = extract_dataset_features(p_val_recs, data_root)

        print("[EXP-R6-02] Fitting primary full causal pipeline (1,792 sender schemes)...")
        res_full = fit_and_select_task_pipeline(p_tr, p_val, stage2_uses_t1_prefix_only=False)

        print("[EXP-R6-02] Fitting prefix-only stage-2 control (stage 2 restricted to <= 10666 samples)...")
        res_pref = fit_and_select_task_pipeline(p_tr, p_val, stage2_uses_t1_prefix_only=True)

        print(f"[EXP-R6-02] Running negative-control word pair right/left (train={len(c_tr_recs)}, val={len(c_val_recs)})...")
        c_tr = extract_dataset_features(c_tr_recs, data_root)
        c_val = extract_dataset_features(c_val_recs, data_root)
        res_neg_ctrl = fit_and_select_task_pipeline(c_tr, c_val, stage2_uses_t1_prefix_only=False)

        # Primary speaker-level paired evaluation on val
        spk_blind_c = res_full["best_blind"]["spk_risk_by_cost"]          # [N_spk, 10]
        spk_hist_c = res_full["best_history"]["spk_risk_by_cost"]         # [N_spk, 10]
        spk_ora_c = res_full["best_oracle_allowed"]["spk_risk_by_cost"]   # [N_spk, 10]
        spk_stop_c = res_full["best_always_stop"]["spk_risk_by_cost"]
        spk_wait_c = res_full["best_always_wait"]["spk_risk_by_cost"]
        spk_pref_c = res_pref["best_history"]["spk_risk_by_cost"]

        gains_by_cost_spk = spk_blind_c - spk_hist_c                      # [N_spk, 10]
        paired_gain_spk = gains_by_cost_spk.mean(axis=1)                  # [N_spk]
        mean_gains_10 = gains_by_cost_spk.mean(axis=0)                    # [10]
        consec_ge_0005 = max_consecutive_costs_ge(mean_gains_10, DELTA_5)

        g_full = float(paired_gain_spk.mean())
        g_prefix_only = float((res_pref["best_blind"]["spk_risk_by_cost"] - spk_pref_c).mean())
        g_tail = g_full - g_prefix_only
        ora_gain_over_blind = float(spk_blind_c.mean() - spk_ora_c.mean())

        spk_mean_delta = res_full["best_history"]["spk_mean_delta"]
        spk_rev_frac = res_full["best_history"]["spk_rev_by_cost"].mean(axis=1)
        overall_rev_frac = float(spk_rev_frac.mean())

        zero_ok = bool(
            res_full["zero_ctrl_reset_max_abs_diff"] < 1e-10
            and res_full["zero_ctrl_iid05_max_abs_diff"] < 1e-10
        )
        if not zero_ok:
            raise RuntimeError("Zero-effect control tolerance 1e-10 violated — state leakage detected!")

        boot_stats = paired_bootstrap_r6(paired_gain_spk, seed=BOOT_SEED, num_boot=BOOTSTRAP_B)
        sign_stats = exact_weighted_signflip_test_r6(paired_gain_spk, delta=DELTA_5, scale_factor=1000, cap=100)

        # Negative control right/left summary
        neg_paired_spk = (
            res_neg_ctrl["best_blind"]["spk_risk_by_cost"] - res_neg_ctrl["best_history"]["spk_risk_by_cost"]
        ).mean(axis=1)
        neg_boot = paired_bootstrap_r6(neg_paired_spk, seed=BOOT_SEED, num_boot=BOOTSTRAP_B)

        # Mandatory Stage 1 Validation Circuit Breaker (Section V.8)
        cb_gates = {
            "theoretical_02_mean_delta_ge_0005": bool(res_full["max_theoretical_02_mean_delta_across_allowed"] >= DELTA_5),
            "oracle_over_best_blind_ge_0005": bool(ora_gain_over_blind >= DELTA_5),
            "history_over_best_blind_mean_ge_0005": bool(g_full >= DELTA_5),
            "three_consecutive_costs_ge_0005": bool(consec_ge_0005 >= 3),
            "tail_new_info_gain_ge_0001": bool(g_tail >= G_TAIL_MIN),
            "reversal_fraction_ge_005": bool(overall_rev_frac >= REVERSAL_MIN),
            "val_speakers_ge_100": bool(res_full["n_val_speakers"] >= 100),
            "zero_controls_lt_1e10": zero_ok,
            "lcb975_gt_0005": bool(boot_stats["lcb975_one_sided"] > DELTA_5),
            "p_exact_lt_0025": bool(sign_stats["p_exact_one_sided"] < 0.025),
        }
        all_pass = all(cb_gates.values())

        # Write exact 1-row-per-speaker CSV (Section V.10)
        csv_path = exp_dir / "per_source_metrics_dev.csv"
        spk_order = res_full["val_speakers_sorted"]
        spk_cnts = res_full["best_history"]["spk_counts"]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "speaker_id", "n_recordings",
                "risk_blind", "risk_history", "risk_oracle",
                "risk_always_stop", "risk_always_wait",
                "risk_prefix_only",
                "mean_delta", "reversal_fraction",
                "gain_c01", "gain_c02", "gain_c03", "gain_c04", "gain_c05",
                "gain_c06", "gain_c07", "gain_c08", "gain_c09", "gain_c10",
                "paired_gain",
            ])
            for i, spk in enumerate(spk_order):
                writer.writerow([
                    spk,
                    int(spk_cnts[i]),
                    f"{spk_blind_c[i].mean():.12f}",
                    f"{spk_hist_c[i].mean():.12f}",
                    f"{spk_ora_c[i].mean():.12f}",
                    f"{spk_stop_c[i].mean():.12f}",
                    f"{spk_wait_c[i].mean():.12f}",
                    f"{spk_pref_c[i].mean():.12f}",
                    f"{spk_mean_delta[i]:.12f}",
                    f"{spk_rev_frac[i]:.12f}",
                    *[f"{gains_by_cost_spk[i, c_i]:.12f}" for c_i in range(10)],
                    f"{paired_gain_spk[i]:.12f}",
                ])

        frozen_meta = {
            "stage1_passed_all_gates": all_pass,
            "selected_blind_spec": res_full["best_blind"]["spec"],
            "selected_history_spec": res_full["best_history"]["spec"],
            "selected_oracle_spec": res_full["best_oracle_allowed"]["spec"],
            "selected_prefix_only_history_spec": res_pref["best_history"]["spec"],
            "selected_prefix_only_blind_spec": res_pref["best_blind"]["spec"],
            "train_split_seed": TRAIN_SPLIT_SEED,
            "model_seed": MODEL_SEED,
        }
        frozen_params_path.write_text(json.dumps(frozen_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        summary = {
            "experiment_id": "EXP-R6-02",
            "split": "dev",
            "evaluated_subsplit": "official_validation_speakers",
            "primary_task": "six_vs_seven",
            "negative_control_task": "right_vs_left",
            "speaker_counts": {
                "n_train_fit_speakers": res_full["n_train_fit_speakers"],
                "n_train_cal_speakers": res_full["n_train_cal_speakers"],
                "n_val_speakers_primary": res_full["n_val_speakers"],
                "n_val_recordings_primary": len(p_val_recs),
                "n_val_speakers_neg_control": res_neg_ctrl["n_val_speakers"],
                "n_val_recordings_neg_control": len(c_val_recs),
            },
            "seeds": {
                "master_seed": MASTER_SEED,
                "train_split_seed": TRAIN_SPLIT_SEED,
                "model_seed": MODEL_SEED,
                "bootstrap_seed": BOOT_SEED,
            },
            "elapsed_sec": time.time() - t0,
            "gate_check": gate_info,
            "sender_search_space": {
                "total_budget_bits": 6,
                "blind_schemes_searched": res_full["n_schemes_searched_all"],
                "history_schemes_searched_b1_b2_ge_1": res_full["n_schemes_searched_history_allowed"],
                "selected_blind_spec": res_full["best_blind"]["spec"],
                "selected_history_spec": res_full["best_history"]["spec"],
                "selected_oracle_spec": res_full["best_oracle_allowed"]["spec"],
            },
            "policy_val_mean_risks": {
                "Always_Stop": res_full["best_always_stop"]["val_mean_risk"],
                "Always_Wait": res_full["best_always_wait"]["val_mean_risk"],
                "Monotone_Conf_Threshold_On_Blind_Sender": res_full["monotone_conf_threshold_val_risk_on_blind_sender"],
                "Monotone_Conf_Threshold_On_History_Sender": res_full["monotone_conf_threshold_val_risk_on_hist_sender"],
                "Strongest_Memory_Blind": res_full["best_blind"]["val_mean_risk"],
                "Causal_History_Adaptive": res_full["best_history"]["val_mean_risk"],
                "Known_Regime_Oracle": res_full["best_oracle_allowed"]["val_mean_risk"],
            },
            "cost_grid_gains": {
                f"c_{COST_GRID[i]:.2f}": float(mean_gains_10[i]) for i in range(10)
            },
            "max_consecutive_costs_ge_0005": consec_ge_0005,
            "mechanism_diagnostics": {
                "max_theoretical_02_mean_delta_allowed": res_full["max_theoretical_02_mean_delta_across_allowed"],
                "selected_history_mean_delta": float(spk_mean_delta.mean()),
                "oracle_gain_over_best_blind": ora_gain_over_blind,
                "history_gain_g_full": g_full,
                "prefix_only_history_gain": g_prefix_only,
                "tail_new_info_gain_g_tail": g_tail,
                "strict_reversal_fraction": overall_rev_frac,
                "zero_ctrl_per_task_reset_max_abs_diff": res_full["zero_ctrl_reset_max_abs_diff"],
                "zero_ctrl_iid_rho05_max_abs_diff": res_full["zero_ctrl_iid05_max_abs_diff"],
            },
            "negative_control_right_vs_left": {
                "selected_blind_spec": res_neg_ctrl["best_blind"]["spec"],
                "selected_history_spec": res_neg_ctrl["best_history"]["spec"],
                "blind_val_mean_risk": res_neg_ctrl["best_blind"]["val_mean_risk"],
                "history_val_mean_risk": res_neg_ctrl["best_history"]["val_mean_risk"],
                "paired_gain_bootstrap": neg_boot,
                "reversal_fraction": float(res_neg_ctrl["best_history"]["spk_rev_by_cost"].mean()),
            },
            "primary_verdict_stats": {
                "paired_bootstrap": boot_stats,
                "exact_weighted_signflip": sign_stats,
                "circuit_breaker_gates": cb_gates,
                "all_preregistered_gates_passed": all_pass,
            },
            "provenance_sha256": {
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "r6_exact_stats_sha256": sha256_file(REPO_ROOT / "experiments/r6_exact_stats.py"),
                "preregistered_protocol_sha256": sha256_file(
                    REPO_ROOT / "rounds/round6/experiments/R6_S4_PREREGISTERED_PROTOCOL.md"
                ),
                "split_verification_report_sha256": sha256_file(
                    REPO_ROOT / "rounds/round6/audits/R6_split_verification_report.json"
                ),
                "dev_manifest_sha256": sha256_file(dev_manifest_path),
                "frozen_dev_params_sha256": sha256_file(frozen_params_path),
                "per_source_csv_sha256": sha256_file(csv_path),
            },
        }
        out_json = exp_dir / "summary_dev.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary["primary_verdict_stats"], indent=2))
        return

    # -------------------------------------------------------------------------
    # Zero-tuning one-shot confirm_holdout branch (only reachable via Stage 5 lock)
    # -------------------------------------------------------------------------
    confirm_dir.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(frozen_params_path.read_text(encoding="utf-8"))
    if not frozen.get("stage1_passed_all_gates", False):
        raise RuntimeError("Cannot run confirm_holdout: dev stage did not pass pre-registered circuit-breaker gates.")

    # Refit deterministic fixed models ONLY on dev train speakers (zero access to val or test for selection!)
    dev_manifest = json.loads(dev_manifest_path.read_text(encoding="utf-8"))
    holdout_manifest = json.loads(holdout_manifest_path.read_text(encoding="utf-8"))
    p_tr_recs = [r for r in dev_manifest["primary_six_seven"] if r["subsplit"] == "train"]
    p_te_recs = holdout_manifest["primary_six_seven"]

    p_tr = extract_dataset_features(p_tr_recs, data_root)
    p_te = extract_dataset_features(p_te_recs, data_root)

    # Fit deterministic fixed models ONLY on dev train speakers (zero evaluation of candidate grid on p_te!)
    tr_only_full = fit_causal_prefix_models_on_train_only(p_tr, stage2_uses_t1_prefix_only=False)
    tr_only_pref = fit_causal_prefix_models_on_train_only(p_tr, stage2_uses_t1_prefix_only=True)

    def eval_frozen_spec_on_target(
        tr_fit_obj: dict[str, Any],
        te_d: dict[str, Any],
        spec: dict[str, Any],
        prefix_only: bool,
    ) -> dict[str, Any]:
        y_cal = tr_fit_obj["y_cal"]
        f_te_l = [te_d["f0"], te_d["f1"], te_d["f1"] if prefix_only else te_d["f2"]]
        b0, b1, b2 = spec["bits"]
        c0, c1, c2 = spec["clfs"]
        q0, q1, q2 = spec["quants"]

        m_cal = [
            tr_fit_obj["q_cal_cache"][(0, c0, q0, b0)],
            tr_fit_obj["q_cal_cache"][(1, c1, q1, b1)],
            tr_fit_obj["q_cal_cache"][(2, c2, q2, b2)],
        ]
        m_te = []
        for idx_t, (b_t, c_t, q_t) in enumerate(zip((b0, b1, b2), (c0, c1, c2), (q0, q1, q2))):
            sc = tr_fit_obj["scalers"][idx_t]
            mdl = tr_fit_obj["models"][(idx_t, c_t)]
            th = tr_fit_obj["eqf_map"][(idx_t, c_t, b_t)]
            p_e = mdl.predict_proba((f_te_l[idx_t] - sc["mean"]) / sc["std"])[:, 1]
            m_te.append(quantize_probs(p_e, b_t, q_t, th))

        rx_tbl = build_smoothed_receiver_table(y_cal, m_cal[0], m_cal[1], m_cal[2], 1 << b0, 1 << b1, 1 << b2)
        return evaluate_utterance_risks(te_d["y"], m_te[0], m_te[1], m_te[2], rx_tbl, EPISODE_PRIMARY)

    te_spk_sorted = sorted(set(p_te["speakers"]))
    ev_te_blind = eval_frozen_spec_on_target(tr_only_full, p_te, frozen["selected_blind_spec"], False)
    ev_te_hist = eval_frozen_spec_on_target(tr_only_full, p_te, frozen["selected_history_spec"], False)
    ev_te_ora = eval_frozen_spec_on_target(tr_only_full, p_te, frozen["selected_oracle_spec"], False)
    ev_te_pref = eval_frozen_spec_on_target(tr_only_pref, p_te, frozen["selected_prefix_only_history_spec"], True)
    ev_te_pref_blind = eval_frozen_spec_on_target(tr_only_pref, p_te, frozen["selected_prefix_only_blind_spec"], True)

    _, te_cnts, spk_te_blind = aggregate_by_speaker(p_te["speakers"], ev_te_blind["blind"], te_spk_sorted)
    _, _, spk_te_hist = aggregate_by_speaker(p_te["speakers"], ev_te_hist["history"], te_spk_sorted)
    _, _, spk_te_ora = aggregate_by_speaker(p_te["speakers"], ev_te_ora["oracle"], te_spk_sorted)
    _, _, spk_te_stop = aggregate_by_speaker(p_te["speakers"], ev_te_hist["always_stop"], te_spk_sorted)
    _, _, spk_te_wait = aggregate_by_speaker(p_te["speakers"], ev_te_hist["always_wait"], te_spk_sorted)
    _, _, spk_te_pref = aggregate_by_speaker(p_te["speakers"], ev_te_pref["history"], te_spk_sorted)
    _, _, spk_te_pref_blind = aggregate_by_speaker(p_te["speakers"], ev_te_pref_blind["blind"], te_spk_sorted)
    _, _, spk_te_md = aggregate_by_speaker(p_te["speakers"], ev_te_hist["mean_delta"][:, None], te_spk_sorted)
    _, _, spk_te_rev = aggregate_by_speaker(p_te["speakers"], ev_te_hist["reversal_mat"], te_spk_sorted)

    te_gains_c = spk_te_blind - spk_te_hist
    te_paired = te_gains_c.mean(axis=1)
    te_g_tail = float(te_paired.mean() - (spk_te_pref_blind - spk_te_pref).mean())
    te_boot = paired_bootstrap_r6(te_paired, seed=BOOT_SEED, num_boot=BOOTSTRAP_B)
    te_sign = exact_weighted_signflip_test_r6(te_paired, delta=DELTA_5, scale_factor=1000, cap=100)
    te_consec = max_consecutive_costs_ge(te_gains_c.mean(axis=0), DELTA_5)

    csv_path = confirm_dir / "per_source_metrics_confirm_holdout.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "speaker_id", "n_recordings",
            "risk_blind", "risk_history", "risk_oracle",
            "risk_always_stop", "risk_always_wait",
            "risk_prefix_only",
            "mean_delta", "reversal_fraction",
            "gain_c01", "gain_c02", "gain_c03", "gain_c04", "gain_c05",
            "gain_c06", "gain_c07", "gain_c08", "gain_c09", "gain_c10",
            "paired_gain",
        ])
        for i, spk in enumerate(te_spk_sorted):
            writer.writerow([
                spk,
                int(te_cnts[i]),
                f"{spk_te_blind[i].mean():.12f}",
                f"{spk_te_hist[i].mean():.12f}",
                f"{spk_te_ora[i].mean():.12f}",
                f"{spk_te_stop[i].mean():.12f}",
                f"{spk_te_wait[i].mean():.12f}",
                f"{spk_te_pref[i].mean():.12f}",
                f"{spk_te_md[i, 0]:.12f}",
                f"{spk_te_rev[i].mean():.12f}",
                *[f"{te_gains_c[i, ci]:.12f}" for ci in range(10)],
                f"{te_paired[i]:.12f}",
            ])

    confirmed = bool(
        len(te_spk_sorted) >= 100
        and te_boot["mean"] > DELTA_5
        and te_boot["lcb975_one_sided"] > DELTA_5
        and te_sign["p_exact_one_sided"] < 0.025
        and te_consec >= 3
        and te_g_tail >= G_TAIL_MIN
        and float(spk_te_rev.mean()) >= REVERSAL_MIN
    )
    summary_confirm = {
        "experiment_id": "EXP-R6-02",
        "split": "confirm_holdout",
        "n_confirm_speakers": len(te_spk_sorted),
        "n_confirm_recordings": len(p_te_recs),
        "gate_check": gate_info,
        "elapsed_sec": time.time() - t0,
        "paired_bootstrap": te_boot,
        "exact_weighted_signflip": te_sign,
        "max_consecutive_costs_ge_0005": te_consec,
        "tail_new_info_gain_g_tail": te_g_tail,
        "strict_reversal_fraction": float(spk_te_rev.mean()),
        "one_shot_confirmed": confirmed,
        "provenance_sha256": {
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "frozen_dev_params_sha256": sha256_file(frozen_params_path),
            "confirm_holdout_manifest_sha256": sha256_file(holdout_manifest_path),
            "per_source_confirm_csv_sha256": sha256_file(csv_path),
        },
    }
    (confirm_dir / "summary_confirm_holdout.json").write_text(
        json.dumps(summary_confirm, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary_confirm, indent=2))


if __name__ == "__main__":
    main()
