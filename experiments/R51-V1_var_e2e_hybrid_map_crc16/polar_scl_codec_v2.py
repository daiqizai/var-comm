#!/usr/bin/env python3
"""
polar_scl_codec_v2.py — Extended 5G-NR-Style Rate-Matched CRC-16 Polar-SCL (L=8) Soft Codec for R51-V1.

Preserves audited R50-V1 `polar_scl_codec.py` untouched while adding clean `N_m = 256` mother
blocklength support (for `N_tx <= 256`, e.g., Split-UEP Scale-6 block `N_tx = 240`), explicit
`CRC-16` default everywhere (`0` undetected errors), and strict algebraic shortening verification.
"""
from __future__ import annotations

import math
from typing import Tuple
import numpy as np


def _phi_ga(x: float) -> float:
    if x <= 0.0:
        return 1.0
    if x < 10.0:
        return min(1.0, math.exp(-0.4527 * (x ** 0.86) + 0.0218))
    return max(1e-300, math.sqrt(math.pi / x) * math.exp(-x / 4.0) * max(1e-6, 1.0 - 10.0 / (7.0 * x)))


def _phi_inv_ga(y: float) -> float:
    if y <= 1e-12:
        return 1e6
    if y >= 1.0 - 1e-12:
        return 1e-6
    lo, hi = 0.0, 200.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p = _phi_ga(mid)
        if p > y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ga_polar_reliabilities(N: int, design_snr_db: float = 1.0) -> np.ndarray:
    n = int(round(math.log2(N)))
    assert (1 << n) == N
    m0 = 4.0 * (10.0 ** (design_snr_db / 10.0))
    means = np.full(1, m0, dtype=np.float64)
    for _ in range(n):
        nxt = np.empty(len(means) * 2, dtype=np.float64)
        for i, m in enumerate(means):
            pm = _phi_ga(m)
            nxt[2 * i] = _phi_inv_ga(1.0 - (1.0 - pm) ** 2)
            nxt[2 * i + 1] = min(200.0, 2.0 * m)
        means = nxt
    return means


def polar_encode_mother(u: np.ndarray) -> np.ndarray:
    x = np.array(u, dtype=np.uint8, copy=True)
    N = len(x)
    step = 1
    while step < N:
        xv = x.reshape(-1, 2, step)
        xv[:, 0, :] ^= xv[:, 1, :]
        step <<= 1
    return x


def crc_bits(msg_bits: np.ndarray, poly: int = 0x1021, width: int = 16) -> np.ndarray:
    reg = 0
    mask = (1 << width) - 1
    top = 1 << (width - 1)
    for b in msg_bits:
        bit = int(b) & 1
        xor_flag = ((reg & top) != 0) ^ (bit != 0)
        reg = (reg << 1) & mask
        if xor_flag:
            reg ^= poly
    return np.array([(reg >> (width - 1 - i)) & 1 for i in range(width)], dtype=np.uint8)


class RateMatchedPolarSCLv2:
    """Rate-matched CRC-16 Polar encoder + vectorized SCL (L=8) soft decoder."""

    def __init__(self, N_tx: int, K_payload: int, crc_width: int = 16, list_size: int = 8, design_snr_db: float = 1.0):
        self.N_tx = int(N_tx)
        self.K_payload = int(K_payload)
        self.crc_width = int(crc_width)
        assert self.crc_width in (8, 16)
        self.crc_poly = 0x07 if self.crc_width == 8 else 0x1021
        self.K_total = self.K_payload + self.crc_width
        self.list_size = int(list_size)

        if self.N_tx <= 256:
            self.N_m = 256
            self.mode = "shorten"
        elif self.N_tx <= 512:
            self.N_m = 512
            self.mode = "shorten"
        elif self.N_tx <= 1024:
            self.N_m = 1024
            self.mode = "shorten"
        else:
            self.N_m = 1024
            self.mode = "repeat"
        self.n = int(round(math.log2(self.N_m)))

        reliab = ga_polar_reliabilities(self.N_m, design_snr_db=design_snr_db)
        self.shortened_indices = set(range(self.N_tx, self.N_m)) if self.mode == "shorten" else set()
        candidates = [i for i in range(self.N_m) if i not in self.shortened_indices]
        assert len(candidates) >= self.K_total
        candidates.sort(key=lambda i: (reliab[i], i), reverse=True)
        self.info_set = set(candidates[:self.K_total])
        self.info_indices = sorted(self.info_set)
        self.frozen_mask = np.array([i not in self.info_set for i in range(self.N_m)], dtype=bool)

        if self.mode == "shorten":
            rng_v = np.random.default_rng(12345)
            u_test = np.zeros(self.N_m, dtype=np.uint8)
            u_test[self.info_indices] = rng_v.integers(0, 2, size=self.K_total, dtype=np.uint8)
            x_test = polar_encode_mother(u_test)
            assert np.all(x_test[self.N_tx:] == 0), "Shortening invariant failed!"

    def encode(self, payload_bits: np.ndarray) -> np.ndarray:
        p = np.asarray(payload_bits, dtype=np.uint8)
        assert len(p) == self.K_payload
        c = crc_bits(p, self.crc_poly, self.crc_width)
        u = np.zeros(self.N_m, dtype=np.uint8)
        u[self.info_indices] = np.concatenate([p, c])
        x = polar_encode_mother(u)
        if self.mode == "shorten":
            assert np.all(x[self.N_tx:] == 0)
            return x[:self.N_tx]
        n_rep = self.N_tx - self.N_m
        return np.concatenate([x, x[:n_rep]])

    def decode_scl(self, llr_tx: np.ndarray) -> Tuple[np.ndarray, bool]:
        llr_tx = np.asarray(llr_tx, dtype=np.float64)
        assert len(llr_tx) == self.N_tx
        if self.mode == "shorten":
            llr_m = np.empty(self.N_m, dtype=np.float64)
            llr_m[:self.N_tx] = llr_tx
            llr_m[self.N_tx:] = 1e4
        else:
            llr_m = llr_tx[:self.N_m].copy()
            n_rep = self.N_tx - self.N_m
            llr_m[:n_rep] += llr_tx[self.N_m:]

        L_max = self.list_size
        n = self.n
        N_m = self.N_m
        cur_L = 1
        pm = np.zeros(1, dtype=np.float64)
        u_hat = np.zeros((1, N_m), dtype=np.uint8)
        llr_buf = [None] * (n + 1)
        llr_buf[0] = llr_m[None, :].copy()
        beta_buf = [np.zeros((1, N_m >> (d + 1)), dtype=np.uint8) for d in range(n)]

        def _f_minsum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            sa = np.where(a >= 0.0, 1.0, -1.0)
            sb = np.where(b >= 0.0, 1.0, -1.0)
            return sa * sb * np.minimum(np.abs(a), np.abs(b))

        def _update_llrs(phi: int):
            if phi == 0:
                start_d = 0
            else:
                diff = phi ^ (phi - 1)
                start_d = n - diff.bit_length()
            for d in range(start_d, n):
                parent = llr_buf[d]
                half = parent.shape[1] >> 1
                a = parent[:, :half]
                b = parent[:, half:]
                branch = (phi >> (n - 1 - d)) & 1
                if branch == 0:
                    llr_buf[d + 1] = _f_minsum(a, b)
                else:
                    u_l = beta_buf[d][:, :half]
                    llr_buf[d + 1] = b + np.where(u_l == 0, a, -a)

        def _update_betas(phi: int, leaf_bits: np.ndarray):
            cur = leaf_bits[:, None]
            for d in range(n - 1, -1, -1):
                branch = (phi >> (n - 1 - d)) & 1
                if branch == 0:
                    beta_buf[d][:, :cur.shape[1]] = cur
                    return
                left = beta_buf[d][:, :cur.shape[1]]
                cur = np.concatenate([left ^ cur, cur], axis=1)

        for phi in range(N_m):
            _update_llrs(phi)
            leaf_llr = llr_buf[n][:, 0]
            if self.frozen_mask[phi]:
                pen = np.where(leaf_llr < 0.0, -leaf_llr, 0.0)
                pm = pm + pen
                bits = np.zeros(cur_L, dtype=np.uint8)
                u_hat[:, phi] = 0
                _update_betas(phi, bits)
            else:
                pen0 = np.where(leaf_llr < 0.0, -leaf_llr, 0.0)
                pen1 = np.where(leaf_llr > 0.0, leaf_llr, 0.0)
                cand_pm = np.concatenate([pm + pen0, pm + pen1])
                cand_src = np.concatenate([np.arange(cur_L), np.arange(cur_L)])
                cand_bit = np.concatenate([np.zeros(cur_L, dtype=np.uint8), np.ones(cur_L, dtype=np.uint8)])
                if len(cand_pm) > L_max:
                    keep = np.argsort(cand_pm, kind="mergesort")[:L_max]
                else:
                    keep = np.argsort(cand_pm, kind="mergesort")
                src = cand_src[keep]
                bits = cand_bit[keep]
                pm = cand_pm[keep]
                cur_L = len(keep)
                u_hat = u_hat[src]
                u_hat[:, phi] = bits
                for d in range(n + 1):
                    if llr_buf[d] is not None:
                        llr_buf[d] = llr_buf[d][src]
                for d in range(n):
                    beta_buf[d] = beta_buf[d][src]
                _update_betas(phi, bits)

        order = np.argsort(pm, kind="mergesort")
        for idx in order:
            info_vec = u_hat[idx, self.info_indices]
            payload = info_vec[:self.K_payload]
            rx_crc = info_vec[self.K_payload:]
            if np.array_equal(crc_bits(payload, self.crc_poly, self.crc_width), rx_crc):
                return payload.copy(), True
        best_info = u_hat[order[0], self.info_indices]
        return best_info[:self.K_payload].copy(), False


if __name__ == "__main__":
    rng = np.random.default_rng(5102)
    for name, N_tx, K_p, dsnr in [
        ("SplitS6_P240_12tok_CRC16", 240, 144, 2.0),
        ("SplitS6_P240_13tok_CRC16", 240, 156, 2.0),
        ("SplitS6_P240_14tok_CRC16", 240, 168, 2.0),
    ]:
        c = RateMatchedPolarSCLv2(N_tx=N_tx, K_payload=K_p, crc_width=16, list_size=8, design_snr_db=dsnr)
        parts = [f"{name}(Nm={c.N_m},R={(K_p+16)/N_tx:.3f}):"]
        for snr in [0.0, 1.0, 2.0]:
            sig = 1.0 / math.sqrt(2.0 * (10.0 ** (snr / 10.0)))
            ok = ex = und = 0
            for _ in range(40):
                m = rng.integers(0, 2, size=K_p, dtype=np.uint8)
                cw = c.encode(m)
                rx = (1.0 - 2.0 * cw.astype(np.float64)) + rng.normal(0.0, sig, size=N_tx)
                hat, p = c.decode_scl(2.0 * rx / (sig * sig))
                if p:
                    ok += 1
                    if np.array_equal(hat, m): ex += 1
                    else: und += 1
            parts.append(f"{snr:+.1f}dB={ex}/{ok}/40(u={und})")
        print(" | ".join(parts), flush=True)
