"""Single-block TS 38.212 CRC, LDPC rate matching and layered min-sum decoding."""
import ctypes as ct

import numpy as np
import py3gpp as nr
from py3gpp.nrDLSCHInfo import getZarray
from py3gpp.nrLDPCEncode import _encode_thangaraj, _load_basegraph

from .env import build_nr_decoder


def load_ldpc_c_lib() -> ct.CDLL:
    dl = ct.CDLL(str(build_nr_decoder()))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dl.nr_decode.argtypes = [f32, ct.c_int, ct.c_int, i32, i32, i32, ct.c_int]
    dl.nr_decode.restype = ct.c_int
    return dl


class SoftNR3GPPLDPCBlock:
    """Rate-matched QC-LDPC block with soft output and transport CRC."""

    def __init__(self, payload_bits_A: int, n_re_qpsk: int, dl_lib: ct.CDLL, n_iter: int = 25) -> None:
        self.A = int(payload_bits_A)
        self.n_re = int(n_re_qpsk)
        self.E = 2 * self.n_re
        self.rate = self.A / float(self.E)
        self.n_iter = int(n_iter)

        info = nr.nrDLSCHInfo(self.A, min(0.92, max(0.08, self.rate)))
        assert int(info["C"]) == 1, f"Expected single 3GPP codeblock C=1, got C={info['C']} for A={self.A}, E={self.E}"
        self.bg = int(info["BGN"])
        self.poly = info["CRC"]
        self.B = self.A + int(info["L"])
        self.Z = int(info["Zc"])
        self.K = int(info["K"])
        self.N = int(info["N"])

        self.iLS = next(i for i, grp in enumerate(getZarray()) if self.Z in grp)
        self.bm = _load_basegraph(self.iLS, self.bg)

        marked = np.arange(self.N, dtype=int)
        full_i = marked + 2 * self.Z
        marked[(full_i >= self.B) & (full_i < self.K)] = -1
        self.rm_map = nr.nrRateMatchLDPC(marked[:, None], self.E, 0, "QPSK", 1).astype(int).ravel()
        self.valid_mask = self.rm_map >= 0
        self.v_idx = (self.rm_map[self.valid_mask] + 2 * self.Z).astype(np.int32)

        rows, cols = np.nonzero(self.bm >= 0)
        self.cols = np.ascontiguousarray(cols, dtype=np.int32)
        self.shifts = np.ascontiguousarray(self.bm[rows, cols] % self.Z, dtype=np.int32)
        self.start = np.ascontiguousarray(np.r_[0, np.cumsum(np.bincount(rows, minlength=len(self.bm)))], dtype=np.int32)
        self.decoder = dl_lib.nr_decode

    def encode_batch(self, bits_batch: np.ndarray) -> np.ndarray:
        """Encode [B, A] uint8 bits -> [B, E] uint8 rate-matched 3GPP LDPC coded bits."""
        B_sz = bits_batch.shape[0]
        out = np.empty((B_sz, self.E), dtype=np.uint8)
        for i in range(B_sz):
            u = nr.nrCRCEncode(bits_batch[i].astype(int), self.poly).ravel().astype(np.uint8)
            v = np.zeros(self.K, dtype=np.uint8)
            v[: self.B] = u
            full = _encode_thangaraj(self.bm, self.Z, v).astype(np.uint8)
            out[i] = full[2 * self.Z :][self.rm_map]
        return out

    def decode_soft_batch(self, ch_llrs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode [B, E] channel LLRs (positive = bit 0, negative = bit 1).
        Returns:
          raw_app_llrs: [B, A] float32 post-BP soft a-posteriori bit LLRs
          hard_bits: [B, A] uint8 hard-sliced bits
          crc_ok: [B] bool authentic 3GPP CRC pass indicator
        """
        B_sz = ch_llrs_batch.shape[0]
        raw_app = np.empty((B_sz, self.A), dtype=np.float32)
        hard = np.empty((B_sz, self.A), dtype=np.uint8)
        crc_ok = np.zeros((B_sz,), dtype=bool)
        for i in range(B_sz):
            v = np.zeros(self.N + 2 * self.Z, dtype=np.float32)
            np.add.at(v, self.v_idx, np.clip(ch_llrs_batch[i, self.valid_mask], -50.0, 50.0))
            v[self.B : self.K] = 64.0
            self.decoder(v, self.Z, len(self.bm), self.start, self.cols, self.shifts, self.n_iter)
            u_hat = (v[: self.B] < 0.0).astype(np.uint8)
            p_hat = u_hat[: self.A]
            raw_app[i] = v[: self.A]
            hard[i] = p_hat
            u_chk = nr.nrCRCEncode(p_hat.astype(int), self.poly).ravel().astype(np.uint8)
            if np.array_equal(u_chk, u_hat):
                crc_ok[i] = True
        return raw_app, hard, crc_ok
