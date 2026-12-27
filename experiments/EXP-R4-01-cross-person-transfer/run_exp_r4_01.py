#!/usr/bin/env python3
"""
EXP-R4-01 (Pre-Registered Round 4 E1 / Candidate #6):
Cross-Speaker & Cross-Writer Real Perceptual Frontend Reproduction & Baseline Ladder Stress Test
on TWO Real Physical Sensing Modalities (Strictly 1 Row = 1 Natural Physical Source Unit):
  - Modality A: Google Speech Commands v0.02 (dev: 119 speakers / 2,007 clean 16kHz WAVs; confirm_holdout: 120 disjoint speakers SEALED)
    * Primary Core-10 semantic attributes: A = Motion/Actuator {up,down,left,right,stop,go}, B = Positive/Engage {up,right,go,yes,on}
    * Pre-registered sensitivity: 4-command directional Cartesian subset {up,down,left,right} (A = vertical/horizontal, B = pos/neg)
  - Modality B: UCI Pen-Based Recognition of Handwritten Digits #81 (dev: 30 UNIPEN-tagged writers / 7,494 dynamic trajectories;
    confirm_holdout: 14 disjoint writers SEALED)
    * Attributes identical to EXP-R3-01: A = (digit >= 5), B = (digit % 2)

Enforces ALL Stage 3 Adversarial Review mandates (R4_adversarial_review.md Section 4.1 & 4.2):
  1) Zero person leakage: Outer 5-fold CV grouped strictly by speaker_id / writer_id; inner temperature calibration AND
     inner 4-block OOF table selection also grouped strictly by speaker_id / writer_id!
  2) Complete baseline ladder: Truth(Y), Hard-256, Cont-Fixed-65536 (F*), Cont-Fixed-K<=3 (K3), Simple-Switch(AB->AA), Cont-Adapt-65536 (A*).
  3) Epsilon-optimal codebook cardinality K_s^eps at eps in {0.05, 0.10, 0.30} pp + effective entropy cardinality 2^H(M).
  4) 10,000-replicate Person-Cluster Paired Bootstrap (primary: person-equal-weighted; secondary: sample-weighted + LOO range).
  5) Exports frozen out-of-fold calibrated posteriors (oof_posteriors_dev.npz, SHA-256 bound) so EXP-R4-02 and EXP-R4-03
     reuse the EXACT same perceptual posteriors without retraining!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))
if str(WT_ROOT / "experiments" / "EXP-R3-01-blackwell-granularity") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments" / "EXP-R3-01-blackwell-granularity"))

import common_stats  # noqa: E402
from common_stats import load_locked_manifest  # noqa: E402
from run_exp_r3_01 import (  # noqa: E402
    LOSS_MAT_4X4,
    W_PRIORITY,
    eval_cont4_spec_per_sample,
    eval_hard_spec_per_sample,
    file_sha256,
    fit_cont4_global_65536_tables_torch,
    fit_hard256_boolean_encoders,
    json_dumps,
)

SPEECH_COMMANDS_10 = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CMD_TO_IDX = {c: i for i, c in enumerate(SPEECH_COMMANDS_10)}
MOTION_SET = {"up", "down", "left", "right", "stop", "go"}
POS_POLARITY_SET = {"up", "right", "go", "yes", "on"}
DIR4_SET = {"up", "down", "left", "right"}


# ==============================================================================
# 1. Person-Cluster Bootstrap & Cardinality Metrics (R4_adversarial_review Sec 4)
# ==============================================================================

def person_cluster_bootstrap_ci(
    per_sample_vec: np.ndarray,
    person_ids: list[str],
    n_boot: int = 10000,
    seed: int = 202612284,
) -> dict:
    """10,000-replicate person-cluster paired bootstrap!
    Primary: person-equal-weighted mean across unique individuals;
    Secondary: sample-weighted cluster mean + leave-one-person-out [min, max] stability.
    """
    uniq_p = sorted(set(person_ids))
    G = len(uniq_p)
    p_to_idx = {p: i for i, p in enumerate(uniq_p)}
    sums = np.zeros(G, dtype=np.float64)
    cnts = np.zeros(G, dtype=np.float64)
    for val, pid in zip(per_sample_vec, person_ids):
        gi = p_to_idx[pid]
        sums[gi] += float(val)
        cnts[gi] += 1.0
    p_means = sums / np.maximum(cnts, 1.0)

    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, G, size=(n_boot, G))
    boot_eq = p_means[b_idx].mean(axis=1)
    boot_sw = sums[b_idx].sum(axis=1) / np.maximum(cnts[b_idx].sum(axis=1), 1.0)

    # Leave-one-person-out range
    tot_eq = float(p_means.sum())
    loo_vals = (tot_eq - p_means) / max(G - 1, 1)

    return {
        "n_persons": G,
        "n_samples": int(len(per_sample_vec)),
        "person_equal_mean": float(p_means.mean()),
        "between_person_std": float(p_means.std(ddof=1)),
        "ci95_low": float(np.quantile(boot_eq, 0.025)),
        "ci90_low_onesided95": float(np.quantile(boot_eq, 0.05)),
        "ci90_high_onesided95": float(np.quantile(boot_eq, 0.95)),
        "ci95_high": float(np.quantile(boot_eq, 0.975)),
        "prob_gt_0": float((boot_eq > 0.0).mean()),
        "sample_weighted_mean": float(per_sample_vec.mean()),
        "sample_weighted_cluster_ci95": [float(np.quantile(boot_sw, 0.025)), float(np.quantile(boot_sw, 0.975))],
        "loo_min_mean": float(loo_vals.min()),
        "loo_max_mean": float(loo_vals.max()),
    }


def assign_balanced_person_folds(person_ids: list[str], n_folds: int = 5) -> dict[str, int]:
    """Deterministically assign unique person IDs to n_folds balanced by sample count (greedy descending)."""
    cnt = Counter(person_ids)
    ordered = sorted(cnt.keys(), key=lambda p: (-cnt[p], p))
    fold_loads = [0] * n_folds
    p_fold: dict[str, int] = {}
    for p in ordered:
        best_f = int(np.argmin(fold_loads))
        p_fold[p] = best_f
        fold_loads[best_f] += cnt[p]
    return p_fold


def codeword_entropy_stats(m_picks: np.ndarray) -> dict:
    cnt = np.bincount(m_picks.astype(np.int32), minlength=4).astype(np.float64)
    probs = cnt / max(float(cnt.sum()), 1.0)
    nz = probs[probs > 0]
    ent_bits = float(-np.sum(nz * np.log2(nz)))
    return {
        "codeword_probs_m0_to_m3": [float(x) for x in probs],
        "used_support_K": int((cnt > 0).sum()),
        "effective_entropy_K_2powH": float(2.0 ** ent_bits),
        "min_nonzero_codeword_share": float(nz.min()) if len(nz) > 0 else 0.0,
    }


def calibrate_logits_temperature(raw_logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    if len(y_cal) < 15:
        return 1.0
    g1 = np.exp(np.linspace(math.log(0.15), math.log(8.0), 81))

    def _eval_grid(grid: np.ndarray) -> float:
        best_t = 1.0
        best_nll = 1e18
        for t_v in grid.tolist():
            z = raw_logits_cal * t_v
            zm = z - z.max(axis=1, keepdims=True)
            ez = np.exp(zm)
            pr = ez / ez.sum(axis=1, keepdims=True)
            nll = float(-np.log(np.maximum(pr[np.arange(len(y_cal)), y_cal], 1e-12)).mean())
            if nll < best_nll:
                best_nll = nll
                best_t = float(t_v)
        return best_t

    t1 = _eval_grid(g1)
    g2 = np.linspace(max(0.05, t1 * 0.85), t1 * 1.18, 81)
    return _eval_grid(g2)


def logits_to_p10(raw_logits: np.ndarray, temp: float) -> np.ndarray:
    z = raw_logits * temp
    zm = z - z.max(axis=1, keepdims=True)
    ez = np.exp(zm)
    return ez / ez.sum(axis=1, keepdims=True)


# ==============================================================================
# 2. Modality A: Clean 16kHz Spoken Audio Log-Mel Conv1D Frontend (Zero External Weights)
# ==============================================================================

def _mel_filterbank(n_fft: int = 512, sr: int = 16000, n_mels: int = 32) -> np.ndarray:
    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_pts = np.linspace(hz_to_mel(80.0), hz_to_mel(7600.0), n_mels + 2)
    hz_pts = mel_to_hz(m_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_l, f_c):
            if f_c > f_l:
                fb[m - 1, k] = (k - f_l) / (f_c - f_l)
        for k in range(f_c, f_r):
            if f_r > f_c:
                fb[m - 1, k] = (f_r - k) / (f_r - f_c)
    return fb


MEL_FB_32 = _mel_filterbank(512, 16000, 32)
HANN_400 = np.hanning(400).astype(np.float32)


def extract_clean_logmel_32x98(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sig = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if len(sig) < 16000:
        sig = np.pad(sig, (0, 16000 - len(sig)))
    elif len(sig) > 16000:
        # Center 1.0s window around peak energy
        cs = np.cumsum(np.pad(sig ** 2, (1, 0)))
        win_e = cs[16000:] - cs[:-16000]
        st = int(np.argmax(win_e))
        sig = sig[st : st + 16000]
    sig = sig / max(float(np.sqrt(np.mean(sig ** 2))), 1e-4)
    frames = np.lib.stride_tricks.sliding_window_view(sig, 400)[::160] * HANN_400  # [98, 400]
    power = (np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2).astype(np.float32)   # [98, 257]
    mel = np.log1p(power @ MEL_FB_32.T)  # [98, 32]
    return mel.T.astype(np.float32)      # [32, 98]


class SmallAudioConv1D(nn.Module):
    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)  # [B, 128, 24]
        p_avg = h.mean(dim=-1)
        p_max = h.amax(dim=-1)
        return self.head(torch.cat([p_avg, p_max], dim=-1))


def fit_speech_model_bundle(X_mel: np.ndarray, y_cmd: np.ndarray, spk_ids: list[str], tr_mask: np.ndarray, device: torch.device, seed: int) -> dict:
    tr_spks = sorted({spk_ids[i] for i in np.flatnonzero(tr_mask)})
    n_cal_spk = max(3, len(tr_spks) // 5)
    cal_spk_set = set(tr_spks[-n_cal_spk:])
    fit_idx = np.array([i for i in np.flatnonzero(tr_mask) if spk_ids[i] not in cal_spk_set], dtype=np.int64)
    cal_idx = np.array([i for i in np.flatnonzero(tr_mask) if spk_ids[i] in cal_spk_set], dtype=np.int64)

    mu = X_mel[fit_idx].mean(axis=(0, 2), keepdims=True)
    sd = np.maximum(X_mel[fit_idx].std(axis=(0, 2), keepdims=True), 1e-4)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SmallAudioConv1D(10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=42)
    loss_fn = nn.CrossEntropyLoss()

    Xf_t = torch.tensor((X_mel[fit_idx] - mu) / sd, dtype=torch.float32, device=device)
    yf_t = torch.tensor(y_cmd[fit_idx], dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bs = 64
    model.train()
    for _ in range(42):
        perm = torch.randperm(len(fit_idx), generator=gen).to(device)
        for st in range(0, len(fit_idx), bs):
            bi = perm[st : st + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xf_t[bi]), yf_t[bi])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        Xc_t = torch.tensor((X_mel[cal_idx] - mu) / sd, dtype=torch.float32, device=device)
        raw_cal = model(Xc_t).cpu().numpy().astype(np.float64)
    temp = calibrate_logits_temperature(raw_cal, y_cmd[cal_idx])
    return {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "mu": mu, "sd": sd, "temp": temp}


def predict_speech_bundle(X_mel_sub: np.ndarray, bundle: dict, device: torch.device) -> np.ndarray:
    model = SmallAudioConv1D(10).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    with torch.no_grad():
        Xv_t = torch.tensor((X_mel_sub - bundle["mu"]) / bundle["sd"], dtype=torch.float32, device=device)
        raw = model(Xv_t).cpu().numpy().astype(np.float64)
    return logits_to_p10(raw, float(bundle["temp"]))


def fit_predict_speech_fold(
    X_mel: np.ndarray,
    y_cmd: np.ndarray,
    spk_ids: list[str],
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, float]:
    bnd = fit_speech_model_bundle(X_mel, y_cmd, spk_ids, tr_mask, device, seed)
    return predict_speech_bundle(X_mel[va_mask], bnd, device), float(bnd["temp"])


# ==============================================================================
# 3. Modality B: Dynamic Stylus Kinematics MLP Frontend (Writer-Grouped Calibration)
# ==============================================================================

def build_pendigits_kinematic_features(traj16: np.ndarray) -> np.ndarray:
    """Expand 8-point (x_t, y_t) trajectory [N, 16] with velocities (dx, dy), speeds, curvature & endpoints [N, 41]."""
    pts = traj16.astype(np.float32).reshape(-1, 8, 2) / 100.0  # [N, 8, 2]
    vel = pts[:, 1:, :] - pts[:, :-1, :]                        # [N, 7, 2]
    spd = np.linalg.norm(vel, axis=-1)                          # [N, 7]
    acc = vel[:, 1:, :] - vel[:, :-1, :]                        # [N, 6, 2]
    acc_mag = np.linalg.norm(acc, axis=-1)                      # [N, 6]
    end_vec = pts[:, -1, :] - pts[:, 0, :]                      # [N, 2]
    bbox = pts.max(axis=1) - pts.min(axis=1)                    # [N, 2]
    return np.concatenate([
        pts.reshape(-1, 16),
        vel.reshape(-1, 14),
        spd,
        acc_mag[:, :2],
        end_vec,
        bbox,
    ], axis=1).astype(np.float32)  # [N, 43]


class KinematicMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(128, 96),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Linear(96, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_pendigits_model_bundle(X_kin: np.ndarray, y_cls: np.ndarray, wrt_ids: list[str], tr_mask: np.ndarray, device: torch.device, seed: int) -> dict:
    tr_wrts = sorted({wrt_ids[i] for i in np.flatnonzero(tr_mask)})
    n_cal_w = max(3, len(tr_wrts) // 5)
    cal_w_set = set(tr_wrts[-n_cal_w:])
    fit_idx = np.array([i for i in np.flatnonzero(tr_mask) if wrt_ids[i] not in cal_w_set], dtype=np.int64)
    cal_idx = np.array([i for i in np.flatnonzero(tr_mask) if wrt_ids[i] in cal_w_set], dtype=np.int64)

    mu = X_kin[fit_idx].mean(axis=0, keepdims=True)
    sd = np.maximum(X_kin[fit_idx].std(axis=0, keepdims=True), 1e-4)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = KinematicMLP(X_kin.shape[1], 10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36)
    loss_fn = nn.CrossEntropyLoss()

    Xf_t = torch.tensor((X_kin[fit_idx] - mu) / sd, dtype=torch.float32, device=device)
    yf_t = torch.tensor(y_cls[fit_idx], dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bs = 128
    model.train()
    for _ in range(36):
        perm = torch.randperm(len(fit_idx), generator=gen).to(device)
        for st in range(0, len(fit_idx), bs):
            bi = perm[st : st + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xf_t[bi]), yf_t[bi])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        Xc_t = torch.tensor((X_kin[cal_idx] - mu) / sd, dtype=torch.float32, device=device)
        raw_cal = model(Xc_t).cpu().numpy().astype(np.float64)
    temp = calibrate_logits_temperature(raw_cal, y_cls[cal_idx])
    return {"in_dim": int(X_kin.shape[1]), "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "mu": mu, "sd": sd, "temp": temp}


def predict_pendigits_bundle(X_kin_sub: np.ndarray, bundle: dict, device: torch.device) -> np.ndarray:
    model = KinematicMLP(int(bundle["in_dim"]), 10).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    with torch.no_grad():
        Xv_t = torch.tensor((X_kin_sub - bundle["mu"]) / bundle["sd"], dtype=torch.float32, device=device)
        raw = model(Xv_t).cpu().numpy().astype(np.float64)
    return logits_to_p10(raw, float(bundle["temp"]))


def fit_predict_pendigits_fold(
    X_kin: np.ndarray,
    y_cls: np.ndarray,
    wrt_ids: list[str],
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, float]:
    bnd = fit_pendigits_model_bundle(X_kin, y_cls, wrt_ids, tr_mask, device, seed)
    return predict_pendigits_bundle(X_kin[va_mask], bnd, device), float(bnd["temp"])


# ==============================================================================
# 4. Unified Out-of-Fold Baseline Ladder & Epsilon-Optimal Granularity Evaluator
# ==============================================================================

def evaluate_modality_protocol(
    modality_name: str,
    item_ids: list[str],
    person_ids: list[str],
    folds: np.ndarray,
    p10_oof: np.ndarray,
    q4_oof: np.ndarray,
    q4_inner_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] | None,
    y_10: np.ndarray,
    s_true: np.ndarray,
    device: torch.device,
    frozen_tables: dict | None = None,
) -> tuple[dict, list[dict]]:
    N = len(s_true)
    true_A = (s_true >> 1) & 1
    true_B = s_true & 1

    # Ground-truth perception oracle Y (q4_truth one-hot with 1e-7 smoothing)
    q4_truth = np.full((N, 4), 1e-7, dtype=np.float64)
    q4_truth[np.arange(N), s_true] = 1.0 - 3e-7

    rows = []
    for i in range(N):
        rows.append({
            "modality": modality_name,
            "source_id": item_ids[i],
            "person_id": person_ids[i],
            "fold": int(folds[i]),
            "y_10": int(y_10[i]),
            "true_A": int(true_A[i]),
            "true_B": int(true_B[i]),
            "pA": float(q4_oof[i, 2] + q4_oof[i, 3]),
            "pB": float(q4_oof[i, 1] + q4_oof[i, 3]),
        })

    mW_all = np.zeros(N, dtype=np.int32)
    mG_all = np.zeros(N, dtype=np.int32)
    fold_list = sorted(set(folds.tolist()))

    for f_id in fold_list:
        va_idx = np.flatnonzero(folds == f_id)
        if frozen_tables is not None:
            hf_truth = frozen_tables["hf_truth"]
            hf = frozen_tables["hf"]
            cf = frozen_tables["cf"]
        else:
            assert q4_inner_by_fold is not None
            tr_idx = np.flatnonzero(folds != f_id)
            q4_tr_in, s_tr_in = q4_inner_by_fold[f_id]
            hf_truth = fit_hard256_boolean_encoders(q4_truth[tr_idx], s_true[tr_idx])
            hf = fit_hard256_boolean_encoders(q4_tr_in, s_tr_in)
            cf = fit_cont4_global_65536_tables_torch(q4_tr_in, s_tr_in, device)

        q4_va = q4_oof[va_idx]
        s_va = s_true[va_idx]
        qt_va = q4_truth[va_idx]

        rw_ty, _, _ = eval_hard_spec_per_sample(qt_va, s_va, hf_truth["best_W"], "W")
        rg_ty, _, _ = eval_hard_spec_per_sample(qt_va, s_va, hf_truth["best_G"], "G")
        rw_tyf, _, _ = eval_hard_spec_per_sample(qt_va, s_va, hf_truth["best_fixed"], "W")
        rg_tyf, _, _ = eval_hard_spec_per_sample(qt_va, s_va, hf_truth["best_fixed"], "G")

        rw_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_fixed"], "W")
        rg_hf, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_fixed"], "G")
        rw_ha, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_W"], "W")
        rg_ha, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["best_G"], "G")
        rw_fine, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["named_fine_AB"], "W")
        rg_rep, _, _ = eval_hard_spec_per_sample(q4_va, s_va, hf["named_repeat_AA"], "G")

        rw_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed"], "W")
        rg_cf, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed"], "G")
        rw_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed_kle3"], "W")
        rg_cf3, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["best_fixed_kle3"], "G")
        rw_ca, _, _, mw_ca = eval_cont4_spec_per_sample(q4_va, s_va, cf["W_by_k"]["4"], "W")
        rg_ca, _, eBg_ca, mg_ca = eval_cont4_spec_per_sample(q4_va, s_va, cf["G_by_k"]["4"], "G")

        mW_all[va_idx] = mw_ca
        mG_all[va_idx] = mg_ca

        for kv in ("1", "2", "3", "4"):
            rw_k, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["W_by_k"][kv], "W")
            rg_k, _, _, _ = eval_cont4_spec_per_sample(q4_va, s_va, cf["G_by_k"][kv], "G")
            for lk, gi in enumerate(va_idx):
                rows[gi][f"W_cont_kle{kv}"] = float(rw_k[lk])
                rows[gi][f"G_cont_kle{kv}"] = float(rg_k[lk])

        for lk, gi in enumerate(va_idx):
            rows[gi]["V_truth_Y_pp"] = float(0.5 * (rw_tyf[lk] + rg_tyf[lk]) - 0.5 * (rw_ty[lk] + rg_ty[lk]))
            rows[gi]["W_hard_fixed"] = float(rw_hf[lk])
            rows[gi]["G_hard_fixed"] = float(rg_hf[lk])
            rows[gi]["W_hard_adapt"] = float(rw_ha[lk])
            rows[gi]["G_hard_adapt"] = float(rg_ha[lk])
            rows[gi]["Pooled_simple_switch"] = float(0.5 * (rw_fine[lk] + rg_rep[lk]))
            rows[gi]["W_cont_fixed"] = float(rw_cf[lk])
            rows[gi]["G_cont_fixed"] = float(rg_cf[lk])
            rows[gi]["W_cont_fixed_kle3"] = float(rw_cf3[lk])
            rows[gi]["G_cont_fixed_kle3"] = float(rg_cf3[lk])
            rows[gi]["W_cont_adapt"] = float(rw_ca[lk])
            rows[gi]["G_cont_adapt"] = float(rg_ca[lk])
            rows[gi]["G_cont_adapt_B_err"] = float(eBg_ca[lk])

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    pA_v = col("pA")
    pB_v = col("pB")
    brier_A = float(np.mean((pA_v - true_A) ** 2))
    brier_B = float(np.mean((pB_v - true_B) ** 2))

    c_fix_pool = 0.5 * (col("W_cont_fixed") + col("G_cont_fixed"))
    c_fix3_pool = 0.5 * (col("W_cont_fixed_kle3") + col("G_cont_fixed_kle3"))
    c_ada_pool = 0.5 * (col("W_cont_adapt") + col("G_cont_adapt"))
    h_fix_pool = 0.5 * (col("W_hard_fixed") + col("G_hard_fixed"))
    h_ada_pool = 0.5 * (col("W_hard_adapt") + col("G_hard_adapt"))

    v_deploy_cont = c_fix_pool - c_ada_pool
    v_deploy_vs_k3 = c_fix3_pool - c_ada_pool
    v_deploy_hard = h_fix_pool - h_ada_pool
    v_truth = col("V_truth_Y_pp")

    # Person-equal-weighted risks by cardinality limit k in 1..4 for epsilon-optimal K_s^eps!
    w_by_k_eq = {}
    g_by_k_eq = {}
    for kv in (1, 2, 3, 4):
        w_by_k_eq[kv] = person_cluster_bootstrap_ci(col(f"W_cont_kle{kv}"), person_ids, n_boot=2000)["person_equal_mean"]
        g_by_k_eq[kv] = person_cluster_bootstrap_ci(col(f"G_cont_kle{kv}"), person_ids, n_boot=2000)["person_equal_mean"]

    w_min = min(w_by_k_eq.values())
    g_min = min(g_by_k_eq.values())
    k_eps_W = {}
    k_eps_G = {}
    for eps_pp in (0.05, 0.10, 0.30):
        k_eps_W[f"eps_{eps_pp:.2f}pp"] = min(k for k in (1, 2, 3, 4) if w_by_k_eq[k] <= w_min + eps_pp + 1e-12)
        k_eps_G[f"eps_{eps_pp:.2f}pp"] = min(k for k in (1, 2, 3, 4) if g_by_k_eq[k] <= g_min + eps_pp + 1e-12)

    v_cont_ci = person_cluster_bootstrap_ci(v_deploy_cont, person_ids, n_boot=10000)
    mod_summary = {
        "modality": modality_name,
        "n_persons": len(set(person_ids)),
        "n_samples": N,
        "quadrant_counts_AB": {f"AB={(s>>1)&1}{s&1}": int((s_true == s).sum()) for s in range(4)},
        "frontend_quality": {
            "acc_10class_pct": float(100.0 * (np.argmax(p10_oof, axis=1) == y_10).mean()),
            "attr_A_err_pct": float(100.0 * ((pA_v >= 0.5).astype(int) != true_A).mean()),
            "attr_B_err_pct": float(100.0 * ((pB_v >= 0.5).astype(int) != true_B).mean()),
            "brier_A": brier_A,
            "brier_B": brier_B,
        },
        "baseline_ladder_pooled_risk_pct": {
            "Hard_256_Fixed": person_cluster_bootstrap_ci(h_fix_pool, person_ids, n_boot=4000),
            "Hard_256_Adaptive": person_cluster_bootstrap_ci(h_ada_pool, person_ids, n_boot=4000),
            "Cont_65536_Fixed_Fstar": person_cluster_bootstrap_ci(c_fix_pool, person_ids, n_boot=4000),
            "Cont_Fixed_K3_Gate": person_cluster_bootstrap_ci(c_fix3_pool, person_ids, n_boot=4000),
            "Simple_Switch_AB_to_AA": person_cluster_bootstrap_ci(col("Pooled_simple_switch"), person_ids, n_boot=4000),
            "Cont_65536_Adaptive_Astar": person_cluster_bootstrap_ci(c_ada_pool, person_ids, n_boot=4000),
        },
        "adaptation_gains_person_cluster_10000_pp": {
            "V_truth_Y_reference_pp": person_cluster_bootstrap_ci(v_truth, person_ids, n_boot=4000),
            "V_deploy_hard256_pp": person_cluster_bootstrap_ci(v_deploy_hard, person_ids, n_boot=10000),
            "V_deploy_cont65536_primary_pp": v_cont_ci,
            "V_deploy_cont_vs_K3_gate_pp": person_cluster_bootstrap_ci(v_deploy_vs_k3, person_ids, n_boot=10000),
            "D_W_2_pp": person_cluster_bootstrap_ci(col("W_cont_kle2") - col("W_cont_kle4"), person_ids, n_boot=10000),
            "D_G_2_pp": person_cluster_bootstrap_ci(col("G_cont_kle2") - col("G_cont_kle4"), person_ids, n_boot=10000),
        },
        "epsilon_optimal_granularity_and_entropy": {
            "W_person_equal_risk_by_kmax_pct": {str(k): w_by_k_eq[k] for k in (1, 2, 3, 4)},
            "G_person_equal_risk_by_kmax_pct": {str(k): g_by_k_eq[k] for k in (1, 2, 3, 4)},
            "K_W_epsilon": k_eps_W,
            "K_G_epsilon": k_eps_G,
            "W_codeword_usage": codeword_entropy_stats(mW_all),
            "G_codeword_usage": codeword_entropy_stats(mG_all),
        },
    }
    return mod_summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], default="dev")
    ap.add_argument("--frozen-bundle", type=str, default="")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")

    def _p10_to_q4_speech(p10: np.ndarray) -> np.ndarray:
        q4 = np.zeros((len(p10), 4), dtype=np.float64)
        for ci, cmd in enumerate(SPEECH_COMMANDS_10):
            sc = ((1 if cmd in MOTION_SET else 0) << 1) | (1 if cmd in POS_POLARITY_SET else 0)
            q4[:, sc] += p10[:, ci]
        return np.clip(q4, 1e-7, 1.0)

    def _p10_to_q4_digit(p10: np.ndarray) -> np.ndarray:
        q4 = np.zeros((len(p10), 4), dtype=np.float64)
        for d_cls in range(10):
            q4[:, ((1 if d_cls >= 5 else 0) << 1) | (d_cls & 1)] += p10[:, d_cls]
        return np.clip(q4, 1e-7, 1.0)

    # --------------------------------------------------------------------------
    # Modality A: Google Speech Commands v0.02
    # --------------------------------------------------------------------------
    sp_items = load_locked_manifest(WT_ROOT, "speech_commands_v002_dev.json", "speech_commands_v002_confirm_holdout.json", args.split, "utterance_id")
    N_sp = len(sp_items)
    sp_ids = [r["utterance_id"] for r in sp_items]
    sp_spks = [r["speaker_id"] for r in sp_items]
    sp_cmds = [r["command"] for r in sp_items]
    y_sp = np.array([CMD_TO_IDX[c] for c in sp_cmds], dtype=np.int32)
    A_sp = np.array([1 if c in MOTION_SET else 0 for c in sp_cmds], dtype=np.int32)
    B_sp = np.array([1 if c in POS_POLARITY_SET else 0 for c in sp_cmds], dtype=np.int32)
    s_sp = (A_sp << 1) | B_sp

    print(f"[EXP-R4-01] Split={args.split}: Extracting clean 32x98 log-Mel spectrograms for {N_sp} WAVs across {len(set(sp_spks))} speakers...", flush=True)
    X_mel = np.stack([extract_clean_logmel_32x98(WT_ROOT / r["wav_rel_path"]) for r in sp_items], axis=0)

    # --------------------------------------------------------------------------
    # Modality B: UCI Pendigits #81
    # --------------------------------------------------------------------------
    pen_items = load_locked_manifest(WT_ROOT, "uci_pendigits81_dev.json", "uci_pendigits81_confirm_holdout.json", args.split, "pendigit_id")
    N_pen = len(pen_items)
    pen_ids = [r["pendigit_id"] for r in pen_items]
    pen_wrts = [r["writer_id"] for r in pen_items]
    y_pen = np.array([int(r["digit_class"]) for r in pen_items], dtype=np.int32)
    A_pen = (y_pen >= 5).astype(np.int32)
    B_pen = (y_pen & 1).astype(np.int32)
    s_pen = (A_pen << 1) | B_pen
    X_kin = build_pendigits_kinematic_features(np.array([r["traj_16d"] for r in pen_items], dtype=np.float32))

    if args.split == "dev":
        sp_fold_map = assign_balanced_person_folds(sp_spks, 5)
        sp_folds = np.array([sp_fold_map[s] for s in sp_spks], dtype=np.int32)
        p10_sp = np.zeros((N_sp, 10), dtype=np.float64)
        q4_sp = np.zeros((N_sp, 4), dtype=np.float64)
        q4_sp_inner: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for f_id in range(5):
            va_m = (sp_folds == f_id)
            tr_m = ~va_m
            p10_va, _ = fit_predict_speech_fold(X_mel, y_sp, sp_spks, tr_m, va_m, device, 2026122810 + f_id)
            p10_sp[va_m] = p10_va
            q4_sp[va_m] = _p10_to_q4_speech(p10_va)
            other_folds = [g for g in range(5) if g != f_id]
            q4_in_parts, s_in_parts = [], []
            for g_hold in other_folds:
                in_va = (sp_folds == g_hold)
                in_tr = tr_m & (~in_va)
                p10_in, _ = fit_predict_speech_fold(X_mel, y_sp, sp_spks, in_tr, in_va, device, 2026122850 + f_id * 10 + g_hold)
                q4_in_parts.append(_p10_to_q4_speech(p10_in))
                s_in_parts.append(s_sp[in_va])
            q4_sp_inner[f_id] = (np.concatenate(q4_in_parts, axis=0), np.concatenate(s_in_parts, axis=0))

        sp_sum, sp_rows = evaluate_modality_protocol(
            "SpeechCommands_Core10", sp_ids, sp_spks, sp_folds, p10_sp, q4_sp, q4_sp_inner, y_sp, s_sp, device
        )

        dir_mask = np.array([c in DIR4_SET for c in sp_cmds], dtype=bool)
        dir_idx = np.flatnonzero(dir_mask)
        dir_cmds = [sp_cmds[i] for i in dir_idx]
        s_dir = (np.array([1 if c in {"up", "down"} else 0 for c in dir_cmds], dtype=np.int32) << 1) | np.array([1 if c in {"up", "right"} else 0 for c in dir_cmds], dtype=np.int32)
        dir_cols = [CMD_TO_IDX["left"], CMD_TO_IDX["right"], CMD_TO_IDX["down"], CMD_TO_IDX["up"]]
        p4_raw = p10_sp[dir_idx][:, dir_cols]
        q4_dir = np.clip(p4_raw / np.maximum(p4_raw.sum(axis=1, keepdims=True), 1e-9), 1e-7, 1.0)
        dir_folds = sp_folds[dir_idx]
        q4_dir_inner = {f_id: (q4_dir[dir_folds != f_id], s_dir[dir_folds != f_id]) for f_id in range(5)}
        sp_dir4_sum, _ = evaluate_modality_protocol(
            "SpeechCommands_Dir4_Sensitivity", [sp_ids[i] for i in dir_idx], [sp_spks[i] for i in dir_idx],
            dir_folds, p10_sp[dir_idx], q4_dir, q4_dir_inner, y_sp[dir_idx], s_dir, device,
        )

        pen_fold_map = assign_balanced_person_folds(pen_wrts, 5)
        pen_folds = np.array([pen_fold_map[w] for w in pen_wrts], dtype=np.int32)
        p10_pen = np.zeros((N_pen, 10), dtype=np.float64)
        q4_pen = np.zeros((N_pen, 4), dtype=np.float64)
        q4_pen_inner: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for f_id in range(5):
            va_m = (pen_folds == f_id)
            tr_m = ~va_m
            p10_va, _ = fit_predict_pendigits_fold(X_kin, y_pen, pen_wrts, tr_m, va_m, device, 2026122910 + f_id)
            p10_pen[va_m] = p10_va
            q4_pen[va_m] = _p10_to_q4_digit(p10_va)
            other_folds = [g for g in range(5) if g != f_id]
            q4_in_parts, s_in_parts = [], []
            for g_hold in other_folds:
                in_va = (pen_folds == g_hold)
                in_tr = tr_m & (~in_va)
                p10_in, _ = fit_predict_pendigits_fold(X_kin, y_pen, pen_wrts, in_tr, in_va, device, 2026122950 + f_id * 10 + g_hold)
                q4_in_parts.append(_p10_to_q4_digit(p10_in))
                s_in_parts.append(s_pen[in_va])
            q4_pen_inner[f_id] = (np.concatenate(q4_in_parts, axis=0), np.concatenate(s_in_parts, axis=0))

        pen_sum, pen_rows = evaluate_modality_protocol(
            "Pendigits81_Kinematic", pen_ids, pen_wrts, pen_folds, p10_pen, q4_pen, q4_pen_inner, y_pen, s_pen, device
        )

        # Save frozen full-dev model & communication tables bundle BEFORE writing summary_dev.json!
        qt_sp = np.full((N_sp, 4), 1e-7, dtype=np.float64); qt_sp[np.arange(N_sp), s_sp] = 1.0 - 3e-7
        qt_dir = np.full((len(s_dir), 4), 1e-7, dtype=np.float64); qt_dir[np.arange(len(s_dir)), s_dir] = 1.0 - 3e-7
        qt_pen = np.full((N_pen, 4), 1e-7, dtype=np.float64); qt_pen[np.arange(N_pen), s_pen] = 1.0 - 3e-7
        frozen_bundle_path = out_dir / "frozen_dev_bundle.pt"
        torch.save({
            "speech_model": fit_speech_model_bundle(X_mel, y_sp, sp_spks, np.ones(N_sp, dtype=bool), device, 2026123001),
            "speech_tables": {
                "hf_truth": fit_hard256_boolean_encoders(qt_sp, s_sp),
                "hf": fit_hard256_boolean_encoders(q4_sp, s_sp),
                "cf": fit_cont4_global_65536_tables_torch(q4_sp, s_sp, device),
            },
            "speech_dir4_tables": {
                "hf_truth": fit_hard256_boolean_encoders(qt_dir, s_dir),
                "hf": fit_hard256_boolean_encoders(q4_dir, s_dir),
                "cf": fit_cont4_global_65536_tables_torch(q4_dir, s_dir, device),
            },
            "pendigits_model": fit_pendigits_model_bundle(X_kin, y_pen, pen_wrts, np.ones(N_pen, dtype=bool), device, 2026123002),
            "pendigits_tables": {
                "hf_truth": fit_hard256_boolean_encoders(qt_pen, s_pen),
                "hf": fit_hard256_boolean_encoders(q4_pen, s_pen),
                "cf": fit_cont4_global_65536_tables_torch(q4_pen, s_pen, device),
            },
        }, frozen_bundle_path)

        npz_path = out_dir / "frozen_oof_posteriors_dev.npz"
        save_dict = {
            "speech_q4_oof": q4_sp, "speech_s_true": s_sp, "speech_folds": sp_folds,
            "speech_person_ids": np.array(sp_spks), "speech_source_ids": np.array(sp_ids),
            "pendigits_q4_oof": q4_pen, "pendigits_s_true": s_pen, "pendigits_folds": pen_folds,
            "pendigits_person_ids": np.array(pen_wrts), "pendigits_source_ids": np.array(pen_ids),
        }
        for f_id in range(5):
            save_dict[f"speech_inner_q4_f{f_id}"] = q4_sp_inner[f_id][0]
            save_dict[f"speech_inner_s_f{f_id}"] = q4_sp_inner[f_id][1]
            save_dict[f"pendigits_inner_q4_f{f_id}"] = q4_pen_inner[f_id][0]
            save_dict[f"pendigits_inner_s_f{f_id}"] = q4_pen_inner[f_id][1]
        np.savez_compressed(npz_path, **save_dict)
    else:
        assert args.frozen_bundle, "confirm_holdout requires --frozen-bundle"
        frozen_bundle_path = Path(args.frozen_bundle)
        fb = torch.load(frozen_bundle_path, map_location="cpu", weights_only=False)
        # Assert zero person overlap between dev and confirm_holdout!
        dev_sp = json.loads((WT_ROOT / "datasets" / "manifests" / "speech_commands_v002_dev.json").read_text())
        dev_pen = json.loads((WT_ROOT / "datasets" / "manifests" / "uci_pendigits81_dev.json").read_text())
        assert len({r["speaker_id"] for r in dev_sp} & set(sp_spks)) == 0, "Speaker overlap!"
        assert len({r["writer_id"] for r in dev_pen} & set(pen_wrts)) == 0, "Writer overlap!"

        p10_sp = predict_speech_bundle(X_mel, fb["speech_model"], device)
        q4_sp = _p10_to_q4_speech(p10_sp)
        sp_folds = np.full(N_sp, -1, dtype=np.int32)
        sp_sum, sp_rows = evaluate_modality_protocol(
            "SpeechCommands_Core10", sp_ids, sp_spks, sp_folds, p10_sp, q4_sp, None, y_sp, s_sp, device, frozen_tables=fb["speech_tables"]
        )

        dir_mask = np.array([c in DIR4_SET for c in sp_cmds], dtype=bool)
        dir_idx = np.flatnonzero(dir_mask)
        dir_cmds = [sp_cmds[i] for i in dir_idx]
        s_dir = (np.array([1 if c in {"up", "down"} else 0 for c in dir_cmds], dtype=np.int32) << 1) | np.array([1 if c in {"up", "right"} else 0 for c in dir_cmds], dtype=np.int32)
        dir_cols = [CMD_TO_IDX["left"], CMD_TO_IDX["right"], CMD_TO_IDX["down"], CMD_TO_IDX["up"]]
        p4_raw = p10_sp[dir_idx][:, dir_cols]
        q4_dir = np.clip(p4_raw / np.maximum(p4_raw.sum(axis=1, keepdims=True), 1e-9), 1e-7, 1.0)
        sp_dir4_sum, _ = evaluate_modality_protocol(
            "SpeechCommands_Dir4_Sensitivity", [sp_ids[i] for i in dir_idx], [sp_spks[i] for i in dir_idx],
            np.full(len(dir_idx), -1, dtype=np.int32), p10_sp[dir_idx], q4_dir, None, y_sp[dir_idx], s_dir, device,
            frozen_tables=fb["speech_dir4_tables"],
        )

        p10_pen = predict_pendigits_bundle(X_kin, fb["pendigits_model"], device)
        q4_pen = _p10_to_q4_digit(p10_pen)
        pen_folds = np.full(N_pen, -1, dtype=np.int32)
        pen_sum, pen_rows = evaluate_modality_protocol(
            "Pendigits81_Kinematic", pen_ids, pen_wrts, pen_folds, p10_pen, q4_pen, None, y_pen, s_pen, device, frozen_tables=fb["pendigits_tables"]
        )
        npz_path = out_dir / "frozen_oof_posteriors_confirm_holdout.npz"
        np.savez_compressed(npz_path, speech_q4_oof=q4_sp, speech_s_true=s_sp, pendigits_q4_oof=q4_pen, pendigits_s_true=s_pen)

    all_rows = sp_rows + pen_rows
    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    sp_ci = sp_sum["adaptation_gains_person_cluster_10000_pp"]["V_deploy_cont65536_primary_pp"]
    pen_ci = pen_sum["adaptation_gains_person_cluster_10000_pp"]["V_deploy_cont65536_primary_pp"]
    sp_kW = sp_sum["epsilon_optimal_granularity_and_entropy"]["K_W_epsilon"]["eps_0.10pp"]
    sp_kG = sp_sum["epsilon_optimal_granularity_and_entropy"]["K_G_epsilon"]["eps_0.10pp"]
    pen_kW = pen_sum["epsilon_optimal_granularity_and_entropy"]["K_W_epsilon"]["eps_0.10pp"]
    pen_kG = pen_sum["epsilon_optimal_granularity_and_entropy"]["K_G_epsilon"]["eps_0.10pp"]

    strong_repro = bool(sp_ci["ci95_low"] > 1.00 and pen_ci["ci95_low"] > 1.00 and sp_kW == 4 and sp_kG <= 2 and pen_kW == 4 and pen_kG <= 2)
    weak_repro = bool((not strong_repro) and sp_ci["ci95_low"] > 0.30 and pen_ci["ci95_low"] > 0.30)
    substantive_fail = bool(sp_ci["ci95_high"] < 0.30 or pen_ci["ci95_high"] < 0.30)

    tier_label = (
        "STRONG_CROSS_MODALITY_REPRODUCTION"
        if strong_repro
        else "WEAK_CROSS_MODALITY_REPRODUCTION"
        if weak_repro
        else "SUBSTANTIVE_FALSIFICATION"
        if substantive_fail
        else "PARTIAL_OR_UNDERPOWERED"
    )

    sp_man_name = "speech_commands_v002_dev.json" if args.split == "dev" else "speech_commands_v002_confirm_holdout.json"
    pen_man_name = "uci_pendigits81_dev.json" if args.split == "dev" else "uci_pendigits81_confirm_holdout.json"

    summary = {
        "experiment_id": "EXP-R4-01",
        "split": args.split,
        "elapsed_sec": time.time() - t0,
        "provenance_sha256": {
            "script_sha256": file_sha256(Path(__file__)),
            "common_stats_sha256": file_sha256(Path(common_stats.__file__)),
            "speech_manifest_sha256": file_sha256(WT_ROOT / "datasets" / "manifests" / sp_man_name),
            "pendigits_manifest_sha256": file_sha256(WT_ROOT / "datasets" / "manifests" / pen_man_name),
            "frozen_bundle_sha256": file_sha256(frozen_bundle_path),
            "per_source_csv_sha256": file_sha256(csv_path),
            "frozen_oof_npz_sha256": file_sha256(npz_path),
        },
        "speech_commands_core10_primary": sp_sum,
        "speech_commands_dir4_sensitivity": sp_dir4_sum,
        "uci_pendigits81_kinematic_primary": pen_sum,
        "preregistered_e1_verdict": {
            "tier_verdict": tier_label,
            "strong_reproduction": strong_repro,
            "weak_reproduction": weak_repro,
            "substantive_falsification": substantive_fail,
        },
    }
    (out_dir / f"summary_{args.split}.json").write_text(json_dumps(summary, indent=2))
    print(json_dumps({
        "split": args.split,
        "speech_V_deploy": sp_ci,
        "pendigits_V_deploy": pen_ci,
        "verdict": summary["preregistered_e1_verdict"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
