"""Single-codeblock TS 38.212 rate matching, layered normalized min-sum and calibration."""

from __future__ import annotations

import ctypes as ct
import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import py3gpp as nr
from py3gpp.nrDLSCHInfo import getZarray
from py3gpp.nrLDPCEncode import _encode_thangaraj, _load_basegraph

from .env import build_decoder


def load_ldpc_c_lib() -> ct.CDLL:
    dl = ct.CDLL(str(build_decoder()))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dl.nr_decode.argtypes = [f32, ct.c_int, ct.c_int, i32, i32, i32, ct.c_int]
    dl.nr_decode.restype = ct.c_int
    return dl


class LDPCBlock:
    """One transport block per graph. All decoder indices include the 2Z puncture."""

    def __init__(self, payload: int, n_re: int, dl_lib=None, n_iter=25, *, q=2, rv2_re=1024):
        if q not in (2, 4) or min(payload, n_re, n_iter, rv2_re) <= 0 or payload >= n_re * q:
            raise ValueError("Expected QPSK/16-QAM and positive dimensions with rate below one")
        self.A, self.n_re, self.q = int(payload), int(n_re), q
        self.E = self.n_re * q
        self.rate = self.A / self.E
        self.n_iter = n_iter
        info = nr.nrDLSCHInfo(self.A, self.rate)
        if info["C"] != 1:
            raise ValueError("Payload requires transport block segmentation")
        self.bg = int(info["BGN"])
        self.poly = info["CRC"]
        self.B = self.A + int(info["L"])
        self.Z = int(info["Zc"])
        self.K = int(info["K"])
        self.N = int(info["N"])

        self.iLS = next(i for i, grp in enumerate(getZarray()) if self.Z in grp)
        self.bm = _load_basegraph(self.iLS, self.bg)

        self.decoder = (dl_lib or load_ldpc_c_lib()).nr_decode
        self.v_idx = self.rate_match_indices(0, self.n_re)
        self.v_idx_rv2 = self.rate_match_indices(2, rv2_re)
        rows, cols = np.nonzero(self.bm >= 0)
        self.cols = np.ascontiguousarray(cols, dtype=np.int32)
        self.shifts = np.ascontiguousarray(self.bm[rows, cols] % self.Z, dtype=np.int32)
        self.start = np.r_[0, np.cumsum(np.bincount(rows))].astype(np.int32)
        z = np.arange(self.Z, dtype=np.int32)
        self.check_indices = self.cols[:, None] * self.Z + (z + self.shifts[:, None]) % self.Z

    def rate_match_indices(self, rv: int, n_re: int) -> np.ndarray:
        """TS 38.212 §5.4.2 with Ncb=N. Skip shortened bits before bit interleaving."""
        marked = np.arange(self.N) + 2 * self.Z
        marked[(marked >= self.B) & (marked < self.K)] = -1
        mod = {2: "QPSK", 4: "16QAM"}[self.q]
        return nr.nrRateMatchLDPC(marked[:, None], n_re * self.q, rv, mod, 1).astype(np.int32)

    def encode_full(self, bits):
        bits = np.asarray(bits)
        if bits.shape != (self.A,) or not np.isin(bits, [0, 1]).all():
            raise ValueError(f"Expected {self.A} payload bits")
        u = np.zeros(self.K, dtype=np.uint8)
        u[: self.B] = nr.nrCRCEncode(bits.astype(int), self.poly).ravel()
        return _encode_thangaraj(self.bm, self.Z, u).astype(np.uint8)

    def encode_batch(self, bits_batch):
        return np.stack([self.encode_full(bits)[self.v_idx] for bits in bits_batch])

    def encode_rv2(self, bits):
        return self.encode_full(bits)[self.v_idx_rv2]

    def compute_full_syndrome_fraction(self, llrs):
        """Fraction of unsatisfied checks over all lifted rows, including punctures."""
        hard = np.asarray(llrs) < 0
        if hard.shape != (self.N + 2 * self.Z,):
            raise ValueError("Expected one full, unpunctured graph")
        hard[self.B : self.K] = False
        parity = np.bitwise_xor.reduceat(hard[self.check_indices], self.start[:-1], axis=0)
        return float(parity.mean())

    def decode_with_syndrome_batch(self, channels, rv2=None):
        """Scatter-add channel observations before starting a fresh BP pass per image."""
        channels = np.asarray(channels)
        if channels.ndim != 2 or channels.shape[1] != self.E:
            raise ValueError(f"Expected a batch of {self.E} RV0 LLRs")
        rounds = [(self.v_idx, channels)]
        if rv2 is not None:
            if np.shape(rv2) != (len(channels), len(self.v_idx_rv2)):
                raise ValueError("Incorrect RV2 batch shape")
            rounds.append((self.v_idx_rv2, np.asarray(rv2)))
        raw = np.empty((len(channels), self.A), np.float32)
        ok = np.empty(len(raw), bool)
        eta = np.empty(len(raw), np.float32)
        for i in range(len(raw)):
            v = np.zeros(self.N + 2 * self.Z, dtype=np.float32)
            for indices, observations in rounds:
                np.add.at(v, indices, observations[i].clip(-50, 50))
            v[self.B : self.K] = 64
            self.decoder(v, self.Z, len(self.bm), self.start, self.cols, self.shifts, self.n_iter)
            raw[i] = v[: self.A]
            decoded = (v[: self.B] < 0).astype(int)
            check = nr.nrCRCEncode(decoded[: self.A], self.poly).ravel()
            ok[i] = np.array_equal(check, decoded)
            eta[i] = self.compute_full_syndrome_fraction(v)
        return dict(
            raw_app=raw,
            hard=(raw < 0).astype(np.uint8),
            crc_ok=ok,
            eta_synd=eta,
            mean_abs_l=np.abs(raw).mean(axis=1),
        )

    def decode_soft_batch(self, channels):
        result = self.decode_with_syndrome_batch(channels)
        return result["raw_app"], result["hard"], result["crc_ok"]

    def combine(self, rv0, rv2):
        return self.decode_with_syndrome_batch(np.asarray(rv0)[None], np.asarray(rv2)[None])


def verify_syndrome_zero_on_clean_codeword(dl_lib: ct.CDLL) -> None:
    """Self-test guaranteeing full lifted parity-check syndrome is identically 0.000000 on clean 3GPP BG2 codewords."""
    blk = LDPCBlock(1408, 2048, dl_lib, 25)
    rng = np.random.default_rng(123)
    bits = rng.integers(0, 2, size=(4, 1408), dtype=np.uint8)
    coded = blk.encode_batch(bits)
    clean_llrs = (1.0 - 2.0 * coded.astype(np.float32)) * 25.0
    out = blk.decode_with_syndrome_batch(clean_llrs)
    assert np.all(out["crc_ok"]) and float(out["eta_synd"].max()) == 0.0, (
        f"Syndrome check failed: {out['eta_synd']}"
    )


def calib_metrics_and_diagram(scaled_llrs: np.ndarray, true_bits: np.ndarray) -> dict[str, Any]:
    z = np.clip(scaled_llrs.reshape(-1).astype(np.float64), -36.0, 36.0)
    b = true_bits.reshape(-1).astype(np.float64)
    p0 = 1.0 / (1.0 + np.exp(-z))
    p1 = 1.0 - p0
    p_true = (1.0 - b) * p0 + b * p1
    nll = float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))
    brier = float(np.mean((p1 - b) ** 2))
    conf = np.maximum(p0, p1)
    acc = ((z < 0.0).astype(np.float64) == b).astype(np.float64)
    bins = np.linspace(0.5, 1.0, 11)
    ece = 0.0
    rel_bins = []
    for i in range(10):
        m = (conf >= bins[i]) & (conf < bins[i + 1] + (1e-9 if i == 9 else 0.0))
        cnt = int(m.sum())
        if cnt > 0:
            c_m, a_m = float(conf[m].mean()), float(acc[m].mean())
            ece += (cnt / float(z.size)) * abs(a_m - c_m)
            rel_bins.append(
                {
                    "bin_lo": float(bins[i]),
                    "bin_hi": float(bins[i + 1]),
                    "count": cnt,
                    "mean_conf": c_m,
                    "emp_acc": a_m,
                }
            )
        else:
            rel_bins.append(
                {
                    "bin_lo": float(bins[i]),
                    "bin_hi": float(bins[i + 1]),
                    "count": 0,
                    "mean_conf": 0.5 * (bins[i] + bins[i + 1]),
                    "emp_acc": 0.0,
                }
            )
    return {"nll": nll, "brier": brier, "ece": float(ece), "reliability_bins": rel_bins}


def fit_syndrome_calibration_models(
    cal_raw_llrs: np.ndarray,  # [N_fail, A]
    cal_true_bits: np.ndarray,  # [N_fail, A]
    cal_eta_synd: np.ndarray,  # [N_fail]
    cal_mean_abs: np.ndarray,  # [N_fail]
) -> dict[str, Any]:
    """Fit M0 (tau=1), M1 (scalar tau0), M2 (syndrome-conditioned), and M3 (syndrome + mean|L|) via Adam on Cal16."""
    torch.device("cpu")
    L_t = torch.from_numpy(cal_raw_llrs.astype(np.float32))
    B_t = torch.from_numpy(cal_true_bits.astype(np.float32))
    E_t = torch.from_numpy(cal_eta_synd.astype(np.float32)).unsqueeze(1)
    M_t = torch.from_numpy((cal_mean_abs / 20.0).astype(np.float32)).unsqueeze(1)
    zero_synd = (E_t <= 1e-6).float()

    def bce_from_tau(tau_vec: torch.Tensor) -> torch.Tensor:
        logits_1 = -(tau_vec * L_t).clamp(-36.0, 36.0)
        return F.binary_cross_entropy_with_logits(logits_1, B_t)

    # M1: Scalar tau0
    p_m1 = nn.Parameter(torch.tensor([-0.4]))
    opt1 = torch.optim.Adam([p_m1], lr=0.05)
    for _ in range(250):
        tau1 = torch.sigmoid(p_m1).clamp(0.02, 1.0)
        loss1 = bce_from_tau(tau1)
        opt1.zero_grad()
        loss1.backward()
        opt1.step()
    tau0_star = float(torch.sigmoid(p_m1).clamp(0.02, 1.0).item())

    # M2: Syndrome-conditioned: tau(eta) = clip(exp(a0 + a1 * eta + a_z * I(eta==0)), 0.02, 1.5)
    a_m2 = nn.Parameter(torch.tensor([math.log(tau0_star), -4.0, 0.0]))
    opt2 = torch.optim.Adam([a_m2], lr=0.05)
    for _ in range(400):
        tau2 = torch.exp(a_m2[0] + a_m2[1] * E_t + a_m2[2] * zero_synd).clamp(0.02, 1.5)
        loss2 = bce_from_tau(tau2)
        opt2.zero_grad()
        loss2.backward()
        opt2.step()
    w_m2 = [float(x) for x in a_m2.detach().numpy()]

    # M3: Syndrome + Mean-|L| Joint Calibration: tau(eta, |L|/20) = clip(exp(b0 + b1 * eta + b2 * (|L|/20) + b_z * I(eta==0)), 0.02, 1.5)
    b_m3 = nn.Parameter(torch.tensor([w_m2[0], w_m2[1], -0.2, w_m2[2]]))
    opt3 = torch.optim.Adam([b_m3], lr=0.04)
    for _ in range(500):
        tau3 = torch.exp(b_m3[0] + b_m3[1] * E_t + b_m3[2] * M_t + b_m3[3] * zero_synd).clamp(
            0.02, 1.5
        )
        loss3 = bce_from_tau(tau3)
        opt3.zero_grad()
        loss3.backward()
        opt3.step()
    w_m3 = [float(x) for x in b_m3.detach().numpy()]

    return {
        "M1_tau0": tau0_star,
        "M2_weights_a0_a1_az": w_m2,
        "M3_weights_b0_b1_b2_bz": w_m3,
    }


def apply_calib_model(
    model_tag: str,
    fit_params: dict[str, Any],
    dec_out: dict[str, np.ndarray],
) -> np.ndarray:
    """Return calibrated post-LDPC bit LLRs [B, A] under M0, M1, M2, or M3."""
    models = ("M0_Uncalibrated", "M1_Scalar", "M2_Syndrome", "M3_Syndrome_Dispersion")
    model_tag = {name[:2]: name for name in models}.get(model_tag, model_tag)
    if model_tag not in models:
        raise ValueError(model_tag)
    raw = dec_out["raw_app"]
    hard = dec_out["hard"]
    ok = dec_out["crc_ok"]
    eta = dec_out["eta_synd"]
    m_abs = dec_out["mean_abs_l"] / 20.0
    B_sz, A = raw.shape
    out = np.empty((B_sz, A), dtype=np.float32)

    for i in range(B_sz):
        if ok[i]:
            out[i] = (1.0 - 2.0 * hard[i].astype(np.float32)) * 36.0
        else:
            z_ind = 1.0 if eta[i] <= 1e-6 else 0.0
            if model_tag == "M0_Uncalibrated":
                tau = 1.0
            elif model_tag == "M1_Scalar":
                tau = fit_params["M1_tau0"]
            elif model_tag == "M2_Syndrome":
                a0, a1, az = fit_params["M2_weights_a0_a1_az"]
                tau = float(np.clip(math.exp(a0 + a1 * float(eta[i]) + az * z_ind), 0.02, 1.5))
            elif model_tag == "M3_Syndrome_Dispersion":
                b0, b1, b2, bz = fit_params["M3_weights_b0_b1_b2_bz"]
                tau = float(
                    np.clip(
                        math.exp(b0 + b1 * float(eta[i]) + b2 * float(m_abs[i]) + bz * z_ind),
                        0.02,
                        1.5,
                    )
                )
            else:
                raise ValueError(model_tag)
            out[i] = np.clip(tau * raw[i], -36.0, 36.0)
    return out


def calibrate_app_llr_temperature(raw_llrs: np.ndarray, true_bits: np.ndarray) -> dict[str, Any]:
    """Fit post-LDPC APP-LLR temperature tau in (0.02, 1.0] on CRC-failed calibration codeblocks via bit NLL."""
    llrs = raw_llrs.reshape(-1).astype(np.float64)
    bits = true_bits.reshape(-1).astype(np.float64)

    def nll_and_ece(tau: float) -> tuple[float, float]:
        stats = calib_metrics_and_diagram(tau * llrs, bits)
        return stats["nll"], stats["ece"]

    nll_raw, ece_raw = nll_and_ece(1.0)
    grid = np.concatenate([np.linspace(0.02, 0.30, 57), np.linspace(0.32, 1.00, 35)])
    best_tau, best_nll, best_ece = 1.0, nll_raw, ece_raw
    for t_cand in grid:
        nl, ec = nll_and_ece(float(t_cand))
        if nl < best_nll:
            best_tau, best_nll, best_ece = float(t_cand), nl, ec
    return {
        "num_crc_failed_bits": int(llrs.size),
        "tau_app_star": best_tau,
        "nll_uncalibrated_tau1": nll_raw,
        "nll_calibrated": best_nll,
        "ece_uncalibrated_tau1": ece_raw,
        "ece_calibrated": best_ece,
    }
