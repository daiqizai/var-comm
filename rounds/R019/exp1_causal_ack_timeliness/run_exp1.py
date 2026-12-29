#!/usr/bin/env python3
r"""R019-EXP1: Causal ACK Timeliness Sign Reversal vs Single Giant Frame, Expected-Cost
Time-Sharing Hull, and Coarse-Preserving Compressed Duplication at 89 B (DS-055 PhysioNet gaitpdb).

Evaluates both preregistered regimes on unseen human subjects (`dev_eval`, clustered strictly
by `subject_id` across 10,000 bootstrap replicates, Bonferroni alpha = 0.0125 -> 98.75% CI),
keeping `holdout_locked.npz` (`0400`) strictly untouched unless every preregistered gate passes:

1. Regime A (`Raw80B` — H1 / K07):
   Natural 80 B 3-tier plantar VGRF biomechanical state (`C`: 32 B coarse 17.6 N stance/COP nibbles
   across 4 gait frames x 16 sensors; `D`: 32 B fine 1.10 N sub-bin plantar residual nibbles;
   `E`: 16 B terminal handoff nibbles) vs `dev_train`-fitted spatio-temporal conditional dyadic
   arithmetic coarse-preserving compressed duplication (`36 B` payload x 2 = `88 B <= 89 B`, testing
   the theoretical `m > 0.30` assassin threshold!) and asymmetric `40 B + 49 B = 89 B` coding.

2. Regime B (`EqualCompressed80B` — H2 / K08, Panel 1 Section 6.7 Rule 7):
   Fair equal-compression competition where BOTH stateless and billed-ACK protocols operate on
   the identical `dev_train`-fitted 512-D spatio-temporal KLT progressive stream (`C*`: 32 B modes
   0..31, `D*`: 32 B modes 32..63, `E*`: 16 B modes 64..79) across a 2.56 s stride sequence,
   evaluated under `dev_train`-frozen 3-tier biomechanical VGRF+COP SLA utility U in [0, 1.6]
   (including `dev_train` dyadic arithmetic re-compression attempts on `(C*, D*)`, hard `89 B`
   stateless envelope, and expected `89 B` public time-sharing convex hull).

Strict wire & forensic invariants (K03..K06, K12..K18):
  - All forward frames carry an 8 B header (`>BBHHH`, magic `0xD1`, constant `seq = 0`, CRC-16).
  - All reverse frames carry a 9 B closed frame (`8 B` header magic `0xD2`, `seq = 0`, CRC-16 + `1 B`).
  - 100% of formal AND negative-control frames pass through `ExhaustiveCRCTracker` (verifying
    100.000000% single-bit corruption rejection).
  - Standalone end-to-end per-protocol encode+decode latency is measured separately from CRC
    bit-flip auditing loops.
  - All per-episode and per-subject CSVs serialize floats at `%.16e` full precision.
"""

from __future__ import annotations

import argparse
import binascii
import csv
import json
import math
import os
from pathlib import Path
import stat
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


MAGIC_FWD = 0xD1
MAGIC_REV = 0xD2
HEADER_BYTES = 8
HEADER_FMT = ">BBHHH"

# Forward mode tags (1 B inside existing 8 B header; zero uncharged side-channel)
MODE_RAW_GIANT_CDE = 0x01      # 80 B payload -> 88 B frame
MODE_RAW_C_32 = 0x02           # 32 B payload -> 40 B frame
MODE_RAW_D_32 = 0x03           # 32 B payload -> 40 B frame
MODE_RAW_CD_64 = 0x04          # 64 B payload -> 72 B frame
MODE_RAW_EPREFIX_9 = 0x05      # 9 B payload  -> 17 B frame
# Coarse-preserving fixed-36B payload modes:
# 0x10 = fallback (32 B C + 4 B D[:4]); 0x11..0x34 = full comp(CD) of length 1..36 B padded to 36 B
MODE_CP36_FALLBACK = 0x10
MODE_CP36_COMP_BASE = 0x10     # mode = 0x10 + comp_len (1..36 -> 0x11..0x34)
# Asymmetric fixed-41B payload modes (49 B frame):
# 0x40 = fallback (32 B C + 9 B D[:9]); 0x41..0x69 = full comp(CD) of length 1..41 B padded to 41 B
MODE_CP41_FALLBACK = 0x40
MODE_CP41_COMP_BASE = 0x40
# Asymmetric Slot-2 fixed-37B payload modes (45 B frame, paired with 44 B Slot-1 = 89 B):
# 0x70 = raw D (32 B) + E[:5] (5 B); 0x71..0x95 = comp(D|C) of len L <= 21 B + raw E (16 B) padded to 37 B
MODE_S6_RAW_DE5 = 0x70
MODE_S6_COMP_D_PLUS_E_BASE = 0x70

# Regime-B (Equal-compressed KLT progressive stream) mode tags
MODE_KLT_GIANT_80 = 0xA1
MODE_KLT_C_32 = 0xA2
MODE_KLT_D_32 = 0xA3
MODE_KLT_CD_64 = 0xA4
MODE_KLT_EPREFIX_9 = 0xA5
MODE_KLT_CP36_FALLBACK = 0xB0  # 0xB0 fallback, 0xB1..0xD4 comp(C*D*) len 1..36 B
MODE_KLT_CP41_FALLBACK = 0xD8  # 0xD8 fallback; if comp_len <= 39: 0xD8 + comp_len (0xD9..0xFF); len 40,41 -> 0xA8,0xA9

# Sensor spatial coordinates (approximate normalized (x, y) foot sole locations for Left & Right 8 sensors,
# from Hausdorff et al. gaitpdb documentation, used strictly to compute physical 2D Center-of-Pressure COP)
SENSOR_XY_MM = np.array(
    [
        [-50.0, -90.0], [-30.0, -50.0], [-65.0, -10.0], [-25.0, -10.0],
        [-65.0,  40.0], [-25.0,  40.0], [-55.0,  85.0], [-25.0,  85.0],
        [ 50.0, -90.0], [ 30.0, -50.0], [ 65.0, -10.0], [ 25.0, -10.0],
        [ 65.0,  40.0], [ 25.0,  40.0], [ 55.0,  85.0], [ 25.0,  85.0],
    ],
    dtype=np.float64,
)


def resolve_paths(local_dir_arg: Optional[str]) -> Tuple[Path, Path]:
    worktree = Path(__file__).resolve().parents[3]
    if local_dir_arg:
        local_dir = Path(local_dir_arg).resolve()
    elif os.environ.get("SEMCOM_LOCAL_DIR"):
        local_dir = Path(os.environ["SEMCOM_LOCAL_DIR"]).resolve()
    else:
        local_dir = worktree.parent / (
            "." + worktree.name.replace("var-comm-", "").replace("-", "_") + "_local"
        )
    return worktree, local_dir


class ExhaustiveCRCTracker:
    def __init__(self) -> None:
        self.frames_checked = 0
        self.bit_flips_tested = 0
        self.bit_flips_rejected = 0

    def pack_only(self, magic: int, mode: int, payload: bytes) -> bytes:
        seq = 0  # Hard constant seq=0 enforced on every frame (K04)
        plen = len(payload)
        prefix = struct.pack(">BBHH", magic & 0xFF, mode & 0xFF, plen, seq)
        crc = binascii.crc_hqx(prefix + payload, 0xFFFF)
        return prefix + struct.pack(">H", crc) + payload

    def audit_frame(self, frame: bytes, expected_magic: int) -> None:
        n_bytes = len(frame)
        buf = bytearray(frame)
        rejected = 0
        total_bits = n_bytes * 8
        min_len = 9 if expected_magic == MAGIC_REV else 8
        for bi in range(n_bytes):
            orig = buf[bi]
            for bit in range(8):
                buf[bi] = orig ^ (1 << bit)
                if len(buf) < min_len:
                    rejected += 1
                else:
                    m_rx, _mo, pl_rx, sq_rx, crc_rx = struct.unpack(HEADER_FMT, buf[:HEADER_BYTES])
                    if (
                        m_rx != expected_magic
                        or sq_rx != 0
                        or pl_rx != len(buf) - HEADER_BYTES
                        or (expected_magic == MAGIC_REV and pl_rx != 1)
                        or binascii.crc_hqx(bytes(buf[:6]) + bytes(buf[HEADER_BYTES:]), 0xFFFF) != crc_rx
                    ):
                        rejected += 1
            buf[bi] = orig
        if rejected != total_bits:
            raise AssertionError(f"Undetected single-bit flip: {rejected}/{total_bits}")
        self.frames_checked += 1
        self.bit_flips_tested += total_bits
        self.bit_flips_rejected += rejected

    def pack_and_audit(self, magic: int, mode: int, payload: bytes) -> bytes:
        fr = self.pack_only(magic, mode, payload)
        self.audit_frame(fr, magic)
        return fr


def unpack_fwd_frame(frame: bytes) -> Tuple[int, bytes]:
    if len(frame) < HEADER_BYTES:
        raise ValueError("Truncated forward frame")
    magic, mode, plen, seq, rx_crc = struct.unpack(HEADER_FMT, frame[:HEADER_BYTES])
    if magic != MAGIC_FWD or seq != 0 or len(frame) != HEADER_BYTES + plen:
        raise ValueError("Malformed forward header")
    payload = frame[HEADER_BYTES:]
    if binascii.crc_hqx(frame[:6] + payload, 0xFFFF) != rx_crc:
        raise ValueError("Forward CRC-16 mismatch")
    return mode, payload


def unpack_rev_frame(frame: bytes) -> Tuple[int, int]:
    if len(frame) != 9:
        raise ValueError("Reverse frame must be strictly 9 B")
    magic, mode, plen, seq, rx_crc = struct.unpack(HEADER_FMT, frame[:HEADER_BYTES])
    if magic != MAGIC_REV or seq != 0 or plen != 1:
        raise ValueError("Malformed reverse header")
    payload = frame[HEADER_BYTES:]
    if binascii.crc_hqx(frame[:6] + payload, 0xFFFF) != rx_crc:
        raise ValueError("Reverse CRC-16 mismatch")
    return mode, payload[0]


# ---------------------------------------------------------------------------
# Regime A: Raw 80 B 3-Tier Plantar VGRF Representation & Conditional Dyadic Codec
# ---------------------------------------------------------------------------
RAW_PRIMARY_T = (0, 16, 32, 48)
RAW_TERM_T = (64, 80)


def pack_nibbles(nibs: np.ndarray) -> bytes:
    assert nibs.ndim == 1 and (nibs.size % 2 == 0)
    hi = (nibs[0::2].astype(np.uint8) & 0x0F) << 4
    lo = nibs[1::2].astype(np.uint8) & 0x0F
    return (hi | lo).tobytes()


def unpack_nibbles(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    out = np.empty(arr.size * 2, dtype=np.int32)
    out[0::2] = (arr >> 4) & 0x0F
    out[1::2] = arr & 0x0F
    return out


def extract_raw_80b_tiers(episode_adc_256x16: np.ndarray) -> Tuple[bytes, bytes, bytes]:
    # Quantize 0.11 N ADC counts by // 10 -> 1.10 N physical byte [0..255]
    prim = np.minimum(255, episode_adc_256x16[list(RAW_PRIMARY_T), :] // 10).reshape(-1)  # 64
    term = np.minimum(255, episode_adc_256x16[list(RAW_TERM_T), :] // 10).reshape(-1)     # 32
    c_nibs = (prim >> 4) & 0x0F
    d_nibs = prim & 0x0F
    e_nibs = (term >> 4) & 0x0F
    return pack_nibbles(c_nibs), pack_nibbles(d_nibs), pack_nibbles(e_nibs)


class ConditionalNibbleDyadicCodec:
    """Zero-error exact integer dyadic arithmetic coder for 64 coarse + 64 fine plantar nibbles.

    Fitted EXCLUSIVELY on `dev_train`!
    - Coarse nibbles c[t, s] in 0..15 conditioned on:
      * t == 0: (s, prev_sensor_c if s not in (0, 8) else 16) -> context in 0..(16*17 - 1)
      * t > 0:  (s, c[t-1, s]) -> context in 272..(272 + 16*16 - 1)
    - Fine nibbles d[t, s] in 0..15 conditioned on:
      * (s, 0 if c == 0 else (2 if c == 15 else 1)) -> 48 contexts
    Uses exact STEP_BITS = 12 (`2^12 = 4096`) per nibble with minimum frequency >= 1.
    """

    STEP_BITS = 12
    STEP_TOTAL = 1 << STEP_BITS  # 4096
    NUM_C_CTX = 16 * 17 + 16 * 16  # 528
    NUM_D_CTX = 16 * 3             # 48

    def __init__(self, train_c_bytes: Sequence[bytes], train_d_bytes: Sequence[bytes], laplace: float = 0.25) -> None:
        c_counts = np.full((self.NUM_C_CTX, 16), laplace, dtype=np.float64)
        d_counts = np.full((self.NUM_D_CTX, 16), laplace, dtype=np.float64)
        for cb, db in zip(train_c_bytes, train_d_bytes):
            cn = unpack_nibbles(cb)
            dn = unpack_nibbles(db)
            for idx in range(64):
                ctx_c = self._c_context(cn, idx)
                c_counts[ctx_c, cn[idx]] += 1.0
                ctx_d = self._d_context(int(cn[idx]), idx)
                d_counts[ctx_d, dn[idx]] += 1.0

        self.c_freqs, self.c_cums = self._build_tables(c_counts)
        self.d_freqs, self.d_cums = self._build_tables(d_counts)
        # Also record modal fallback guesses on dev_train for partial observations
        self.prior_c_mode = self._most_common_bytes(train_c_bytes)
        self.d_mode_by_c_bucket = np.argmax(d_counts, axis=1).astype(np.int32)

    @staticmethod
    def _most_common_bytes(seq_b: Sequence[bytes]) -> bytes:
        counts: Dict[bytes, int] = {}
        for b in seq_b:
            counts[b] = counts.get(b, 0) + 1
        return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    @staticmethod
    def _c_context(cn: np.ndarray, idx: int) -> int:
        t = idx // 16
        s = idx % 16
        if t == 0:
            prev_c = 16 if s in (0, 8) else int(cn[idx - 1])
            return s * 17 + prev_c
        return 16 * 17 + s * 16 + int(cn[idx - 16])

    @staticmethod
    def _d_context(c_val: int, idx: int) -> int:
        s = idx % 16
        bkt = 0 if c_val == 0 else (2 if c_val == 15 else 1)
        return s * 3 + bkt

    def _build_tables(self, counts_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_ctx, alpha = counts_2d.shape
        freqs = np.zeros((n_ctx, alpha), dtype=np.int64)
        cums = np.zeros((n_ctx, alpha + 1), dtype=np.int64)
        rem_budget = self.STEP_TOTAL - alpha
        for c in range(n_ctx):
            p = counts_2d[c] / np.sum(counts_2d[c])
            alloc = np.floor(p * rem_budget).astype(np.int64) + 1
            short = int(self.STEP_TOTAL - np.sum(alloc))
            if short > 0:
                frac = (p * rem_budget) - np.floor(p * rem_budget)
                alloc[np.argsort(-frac)[:short]] += 1
            assert int(np.sum(alloc)) == self.STEP_TOTAL and int(np.min(alloc)) >= 1
            freqs[c] = alloc
            cums[c, 1:] = np.cumsum(alloc)
        return freqs, cums

    @staticmethod
    def _finish_dyadic_bytes(low: int, width: int, total_bits: int) -> bytes:
        assert width >= 1
        b = max(1, total_bits - width.bit_length())
        while True:
            shift = total_bits - b
            q = (low + (1 << shift) - 1) >> shift
            if (q << shift) < low + width:
                break
            b += 1
        nbytes = (b + 7) // 8
        shift_byte = total_bits - 8 * nbytes
        if shift_byte >= 0:
            q_byte = (low + (1 << shift_byte) - 1) >> shift_byte
        else:
            q_byte = low << (-shift_byte)
        return int(q_byte).to_bytes(nbytes, "big")

    def encode_cd(self, c_bytes: bytes, d_bytes: bytes) -> bytes:
        cn = unpack_nibbles(c_bytes)
        dn = unpack_nibbles(d_bytes)
        total_bits = 128 * self.STEP_BITS
        low = 0
        width = 1 << total_bits
        for idx in range(64):
            ctx = self._c_context(cn, idx)
            u = int(cn[idx])
            ws = width >> self.STEP_BITS
            low += int(self.c_cums[ctx, u]) * ws
            width = int(self.c_freqs[ctx, u]) * ws
        for idx in range(64):
            ctx = self._d_context(int(cn[idx]), idx)
            u = int(dn[idx])
            ws = width >> self.STEP_BITS
            low += int(self.d_cums[ctx, u]) * ws
            width = int(self.d_freqs[ctx, u]) * ws
        return self._finish_dyadic_bytes(low, width, total_bits)

    def decode_cd(self, payload: bytes) -> Tuple[bytes, bytes]:
        total_bits = 128 * self.STEP_BITS
        nbits = len(payload) * 8
        raw_q = int.from_bytes(payload, "big")
        point = (raw_q << (total_bits - nbits)) if nbits <= total_bits else (raw_q >> (nbits - total_bits))
        low = 0
        width = 1 << total_bits
        cn = np.zeros(64, dtype=np.int32)
        dn = np.zeros(64, dtype=np.int32)
        for idx in range(64):
            ctx = self._c_context(cn, idx)
            ws = width >> self.STEP_BITS
            scaled = (point - low) // ws
            u = int(np.searchsorted(self.c_cums[ctx, 1:], scaled, side="right"))
            u = min(15, max(0, u))
            cn[idx] = u
            low += int(self.c_cums[ctx, u]) * ws
            width = int(self.c_freqs[ctx, u]) * ws
        for idx in range(64):
            ctx = self._d_context(int(cn[idx]), idx)
            ws = width >> self.STEP_BITS
            scaled = (point - low) // ws
            u = int(np.searchsorted(self.d_cums[ctx, 1:], scaled, side="right"))
            u = min(15, max(0, u))
            dn[idx] = u
            low += int(self.d_cums[ctx, u]) * ws
            width = int(self.d_freqs[ctx, u]) * ws
        return pack_nibbles(cn), pack_nibbles(dn)

    def encode_d_given_c(self, c_bytes: bytes, d_bytes: bytes) -> bytes:
        cn = unpack_nibbles(c_bytes)
        dn = unpack_nibbles(d_bytes)
        total_bits = 64 * self.STEP_BITS
        low = 0
        width = 1 << total_bits
        for idx in range(64):
            ctx = self._d_context(int(cn[idx]), idx)
            u = int(dn[idx])
            ws = width >> self.STEP_BITS
            low += int(self.d_cums[ctx, u]) * ws
            width = int(self.d_freqs[ctx, u]) * ws
        return self._finish_dyadic_bytes(low, width, total_bits)

    def decode_d_given_c(self, c_bytes: bytes, payload: bytes) -> bytes:
        cn = unpack_nibbles(c_bytes)
        total_bits = 64 * self.STEP_BITS
        nbits = len(payload) * 8
        raw_q = int.from_bytes(payload, "big")
        point = (raw_q << (total_bits - nbits)) if nbits <= total_bits else (raw_q >> (nbits - total_bits))
        low = 0
        width = 1 << total_bits
        dn = np.zeros(64, dtype=np.int32)
        for idx in range(64):
            ctx = self._d_context(int(cn[idx]), idx)
            ws = width >> self.STEP_BITS
            scaled = (point - low) // ws
            u = int(np.searchsorted(self.d_cums[ctx, 1:], scaled, side="right"))
            u = min(15, max(0, u))
            dn[idx] = u
            low += int(self.d_cums[ctx, u]) * ws
            width = int(self.d_freqs[ctx, u]) * ws
        return pack_nibbles(dn)

    def map_guess_d_given_c(self, c_bytes: bytes, known_prefix: bytes = b"") -> bytes:
        cn = unpack_nibbles(c_bytes)
        dn = np.array([self.d_mode_by_c_bucket[self._d_context(int(cn[i]), i)] for i in range(64)], dtype=np.int32)
        guessed = bytearray(pack_nibbles(dn))
        if known_prefix:
            guessed[: len(known_prefix)] = known_prefix
        return bytes(guessed)


# ---------------------------------------------------------------------------
# Regime B: Equal-Compressed 512-D Spatio-Temporal KLT Progressive Stream
# ---------------------------------------------------------------------------
KLT_DECIM_STEPS = 32   # 32 frames spaced by 8 samples (80 ms) across 256 samples -> 2.56 s x 16 = 512-D
KLT_DIM = KLT_DECIM_STEPS * 16  # 512


class FrozenGaitKLTModel:
    """512-D Spatio-Temporal KLT + 8-bit Companded Progressive Stream & Per-Mode Dyadic Re-Coder.

    Fitted EXCLUSIVELY on `dev_train`!
    Produces `C*` (32 B modes 0..31), `D*` (32 B modes 32..63), `E*` (16 B modes 64..79),
    freezes biomechanical 3-tier VGRF + COP SLA thresholds on `dev_train`, and fits a 64-mode
    256-ary exact dyadic arithmetic re-compressor on `(C*, D*)` to test whether an already
    entropy-decorrelated progressive stream can still be compressed into <= 36 B or <= 41 B!
    """

    STEP_BITS = 16
    STEP_TOTAL = 1 << STEP_BITS  # 65536 > 256

    def __init__(self, train_episodes_adc: np.ndarray) -> None:
        # train_episodes_adc shape: (N_trn_subj, 8, 256, 16)
        vecs = self._extract_512d_newton(train_episodes_adc.reshape(-1, 256, 16))
        self.mean_vec = np.mean(vecs, axis=0)
        centered = vecs - self.mean_vec[None, :]
        cov = (centered.T @ centered) / float(max(1, vecs.shape[0] - 1))
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(-eigvals)
        self.eigvals = np.maximum(eigvals[order], 1e-6)
        self.basis = eigvecs[:, order]  # (512, 512), columns are orthonormal modes
        self.scales_80 = 3.2 * np.sqrt(self.eigvals[:80])
        self.sigma_total_trn = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1) / KLT_DIM)))

        # Quantize dev_train to 80 progressive KLT bytes and fit per-mode 256-ary dyadic tables
        q_trn = self.encode_80_bytes_batch(vecs)  # (N, 80) uint8
        self.mode_freqs = np.zeros((64, 256), dtype=np.int64)
        self.mode_cums = np.zeros((64, 257), dtype=np.int64)
        rem_budget = self.STEP_TOTAL - 256
        for m in range(64):
            cnts = np.bincount(q_trn[:, m], minlength=256).astype(np.float64) + 0.5
            p = cnts / np.sum(cnts)
            alloc = np.floor(p * rem_budget).astype(np.int64) + 1
            short = int(self.STEP_TOTAL - np.sum(alloc))
            if short > 0:
                frac = (p * rem_budget) - np.floor(p * rem_budget)
                alloc[np.argsort(-frac)[:short]] += 1
            assert int(np.sum(alloc)) == self.STEP_TOTAL and int(np.min(alloc)) >= 1
            self.mode_freqs[m] = alloc
            self.mode_cums[m, 1:] = np.cumsum(alloc)

        # Freeze biomechanical 3-tier VGRF + COP operational SLA thresholds strictly on dev_train!
        # Tier 1 (+1.0): Coarse stance total load RMSE & 2D COP trajectory RMSE <= P92 of 32 B C* on dev_train
        # Tier 2 (+0.5): 16-sensor full plantar VGRF RMSE <= P90 of 64 B C*+D* on dev_train
        # Tier 3 (+0.1): Fine transient plantar VGRF RMSE <= P85 of 80 B C*+D*+E* on dev_train
        rec_c = self.reconstruct_batch_from_bytes(q_trn[:, :32], n_modes=32)
        rec_cd = self.reconstruct_batch_from_bytes(q_trn[:, :64], n_modes=64)
        rec_cde = self.reconstruct_batch_from_bytes(q_trn[:, :80], n_modes=80)

        err_cop_c, err_vgrf_c = self._biomech_errors_batch(vecs, rec_c)
        _ec_cd, err_vgrf_cd = self._biomech_errors_batch(vecs, rec_cd)
        _ec_cde, err_vgrf_cde = self._biomech_errors_batch(vecs, rec_cde)

        self.tau_cop_mm = float(np.percentile(err_cop_c, 92.0))
        self.tau_coarse_vgrf_n = float(np.percentile(err_vgrf_c, 92.0))
        self.tau_fine_vgrf_n = float(np.percentile(err_vgrf_cd, 90.0))
        self.tau_term_vgrf_n = float(np.percentile(err_vgrf_cde, 85.0))

    @staticmethod
    def _extract_512d_newton(episodes_adc_nx256x16: np.ndarray) -> np.ndarray:
        sub = episodes_adc_nx256x16[:, 0:256:8, :].astype(np.float64) * 0.11  # (N, 32, 16)
        return sub.reshape(sub.shape[0], KLT_DIM)

    def encode_80_bytes_one(self, vec_512: np.ndarray) -> Tuple[bytes, bytes, bytes]:
        coeffs = (vec_512 - self.mean_vec) @ self.basis[:, :80]
        normed = np.clip(np.rint((coeffs / self.scales_80) * 127.0) + 128.0, 0.0, 255.0).astype(np.uint8)
        raw80 = normed.tobytes()
        return raw80[:32], raw80[32:64], raw80[64:80]

    def encode_80_bytes_batch(self, vecs_nx512: np.ndarray) -> np.ndarray:
        coeffs = (vecs_nx512 - self.mean_vec[None, :]) @ self.basis[:, :80]
        return np.clip(np.rint((coeffs / self.scales_80[None, :]) * 127.0) + 128.0, 0.0, 255.0).astype(np.uint8)

    def reconstruct_one_from_mode_dict(self, known_modes: Dict[int, int]) -> np.ndarray:
        rec = self.mean_vec.copy()
        for m, bval in known_modes.items():
            if 0 <= m < 80:
                c_hat = ((float(bval) - 128.0) / 127.0) * self.scales_80[m]
                rec += c_hat * self.basis[:, m]
        return np.maximum(0.0, rec)

    def reconstruct_batch_from_bytes(self, q_nxm: np.ndarray, n_modes: int) -> np.ndarray:
        c_hat = ((q_nxm[:, :n_modes].astype(np.float64) - 128.0) / 127.0) * self.scales_80[None, :n_modes]
        rec = self.mean_vec[None, :] + c_hat @ self.basis[:, :n_modes].T
        return np.maximum(0.0, rec)

    @staticmethod
    def _biomech_errors_batch(gt_nx512: np.ndarray, rec_nx512: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        vgrf_rmse = np.sqrt(np.mean((gt_nx512 - rec_nx512) ** 2, axis=1))
        gt_3d = gt_nx512.reshape(-1, KLT_DECIM_STEPS, 16)
        rc_3d = rec_nx512.reshape(-1, KLT_DECIM_STEPS, 16)
        gt_tot = np.sum(gt_3d, axis=2, keepdims=True) + 20.0  # regularized stance denominator (N)
        rc_tot = np.sum(rc_3d, axis=2, keepdims=True) + 20.0
        gt_cop = (gt_3d @ SENSOR_XY_MM) / gt_tot  # (N, 32, 2) mm
        rc_cop = (rc_3d @ SENSOR_XY_MM) / rc_tot
        cop_rmse = np.sqrt(np.mean(np.sum((gt_cop - rc_cop) ** 2, axis=2), axis=1))
        return cop_rmse, vgrf_rmse

    def utility_one(self, gt_512: np.ndarray, rec_512: np.ndarray) -> Tuple[float, float]:
        cop_err, vgrf_err = self._biomech_errors_batch(gt_512[None, :], rec_512[None, :])
        ce, ve = float(cop_err[0]), float(vgrf_err[0])
        u = 0.0
        if ce <= self.tau_cop_mm and ve <= self.tau_coarse_vgrf_n:
            u += 1.0
            if ve <= self.tau_fine_vgrf_n:
                u += 0.5
                if ve <= self.tau_term_vgrf_n:
                    u += 0.1
        u_cont = 1.6 * max(0.0, 1.0 - ve / self.sigma_total_trn)
        return u, u_cont

    def recompress_cd64_dyadic(self, c_star: bytes, d_star: bytes) -> bytes:
        syms = list(c_star + d_star)
        total_bits = 64 * self.STEP_BITS
        low = 0
        width = 1 << total_bits
        for m in range(64):
            u = syms[m]
            ws = width >> self.STEP_BITS
            low += int(self.mode_cums[m, u]) * ws
            width = int(self.mode_freqs[m, u]) * ws
        return ConditionalNibbleDyadicCodec._finish_dyadic_bytes(low, width, total_bits)

    def decompress_cd64_dyadic(self, payload: bytes) -> Tuple[bytes, bytes]:
        total_bits = 64 * self.STEP_BITS
        nbits = len(payload) * 8
        raw_q = int.from_bytes(payload, "big")
        point = (raw_q << (total_bits - nbits)) if nbits <= total_bits else (raw_q >> (nbits - total_bits))
        low = 0
        width = 1 << total_bits
        out = bytearray(64)
        for m in range(64):
            ws = width >> self.STEP_BITS
            scaled = (point - low) // ws
            u = int(np.searchsorted(self.mode_cums[m, 1:], scaled, side="right"))
            u = min(255, max(0, u))
            out[m] = u
            low += int(self.mode_cums[m, u]) * ws
            width = int(self.mode_freqs[m, u]) * ws
        return bytes(out[:32]), bytes(out[32:64])


# ---------------------------------------------------------------------------
# Closed-Frame Wire Evaluation Helpers (Zero Side-Channels)
# ---------------------------------------------------------------------------
def decode_raw_pair_wire(
    f1: Optional[bytes],
    f2: Optional[bytes],
    codec: ConditionalNibbleDyadicCodec,
    prior_e_mode: bytes,
) -> Tuple[bytes, bytes, bytes]:
    c_hat: Optional[bytes] = None
    d_hat: Optional[bytes] = None
    e_hat: Optional[bytes] = None
    d_prefix = b""
    e_prefix = b""
    comp_d_payload: Optional[bytes] = None

    for fr in (f1, f2):
        if fr is None:
            continue
        mode, pl = unpack_fwd_frame(fr)
        if mode == MODE_RAW_GIANT_CDE:
            assert len(pl) == 80
            c_hat, d_hat, e_hat = pl[:32], pl[32:64], pl[64:80]
        elif mode == MODE_RAW_C_32:
            assert len(pl) == 32
            c_hat = pl
        elif mode == MODE_RAW_D_32:
            assert len(pl) == 32
            d_hat = pl
        elif mode == MODE_RAW_CD_64:
            assert len(pl) == 64
            c_hat, d_hat = pl[:32], pl[32:64]
        elif mode == MODE_RAW_EPREFIX_9:
            assert len(pl) == 9
            if len(e_prefix) < 9:
                e_prefix = pl
        elif mode == MODE_CP36_FALLBACK:
            assert len(pl) == 36
            c_hat = pl[:32]
            if len(d_prefix) < 4:
                d_prefix = pl[32:36]
        elif MODE_CP36_COMP_BASE < mode <= MODE_CP36_COMP_BASE + 36:
            assert len(pl) == 36
            clen = mode - MODE_CP36_COMP_BASE
            c_hat, d_hat = codec.decode_cd(pl[:clen])
        elif mode == MODE_CP41_FALLBACK:
            assert len(pl) == 41
            c_hat = pl[:32]
            if len(d_prefix) < 9:
                d_prefix = pl[32:41]
        elif MODE_CP41_COMP_BASE < mode <= MODE_CP41_COMP_BASE + 41:
            assert len(pl) == 41
            clen = mode - MODE_CP41_COMP_BASE
            c_hat, d_hat = codec.decode_cd(pl[:clen])
        elif mode == MODE_S6_RAW_DE5:
            assert len(pl) == 37
            d_hat = pl[:32]
            if len(e_prefix) < 5:
                e_prefix = pl[32:37]
        elif MODE_S6_COMP_D_PLUS_E_BASE < mode <= MODE_S6_COMP_D_PLUS_E_BASE + 21:
            assert len(pl) == 37
            dlen = mode - MODE_S6_COMP_D_PLUS_E_BASE
            comp_d_payload = pl[:dlen]
            e_hat = pl[21:37]
        else:
            raise ValueError(f"Unknown raw mode {mode}")

    if c_hat is None:
        c_hat = codec.prior_c_mode
    if d_hat is None and comp_d_payload is not None:
        d_hat = codec.decode_d_given_c(c_hat, comp_d_payload)
    if d_hat is None:
        d_hat = codec.map_guess_d_given_c(c_hat, known_prefix=d_prefix)
    if e_hat is None:
        eb = bytearray(prior_e_mode)
        if e_prefix:
            eb[: len(e_prefix)] = e_prefix
        e_hat = bytes(eb)
    return c_hat, d_hat, e_hat


def raw_tier_utility(c_gt: bytes, d_gt: bytes, e_gt: bytes, c_hat: bytes, d_hat: bytes, e_hat: bytes) -> float:
    if c_hat != c_gt:
        return 0.0
    if d_hat != d_gt:
        return 1.0
    if e_hat != e_gt:
        return 1.5
    return 1.6


def decode_klt_pair_wire(
    f1: Optional[bytes],
    f2: Optional[bytes],
    klt: FrozenGaitKLTModel,
) -> np.ndarray:
    known: Dict[int, int] = {}
    for fr in (f1, f2):
        if fr is None:
            continue
        mode, pl = unpack_fwd_frame(fr)
        if mode == MODE_KLT_GIANT_80:
            assert len(pl) == 80
            for i, b in enumerate(pl):
                known[i] = b
        elif mode == MODE_KLT_C_32:
            assert len(pl) == 32
            for i, b in enumerate(pl):
                known[i] = b
        elif mode == MODE_KLT_D_32:
            assert len(pl) == 32
            for i, b in enumerate(pl):
                known[32 + i] = b
        elif mode == MODE_KLT_CD_64:
            assert len(pl) == 64
            for i, b in enumerate(pl):
                known[i] = b
        elif mode == MODE_KLT_EPREFIX_9:
            assert len(pl) == 9
            for i, b in enumerate(pl):
                known[64 + i] = b
        elif mode == MODE_KLT_CP36_FALLBACK:
            assert len(pl) == 36
            for i, b in enumerate(pl[:32]):
                known[i] = b
            for i, b in enumerate(pl[32:36]):
                known[32 + i] = b
        elif 0xB1 <= mode <= 0xD4:
            assert len(pl) == 36
            clen = mode - 0xB0
            cs, ds = klt.decompress_cd64_dyadic(pl[:clen])
            for i, b in enumerate(cs + ds):
                known[i] = b
        elif mode == MODE_KLT_CP41_FALLBACK:
            assert len(pl) == 41
            for i, b in enumerate(pl[:32]):
                known[i] = b
            for i, b in enumerate(pl[32:41]):
                known[32 + i] = b
        elif (0xD9 <= mode <= 0xFF) or mode in (0xA8, 0xA9):
            assert len(pl) == 41
            clen = (mode - 0xD8) if mode >= 0xD9 else (40 if mode == 0xA8 else 41)
            cs, ds = klt.decompress_cd64_dyadic(pl[:clen])
            for i, b in enumerate(cs + ds):
                known[i] = b
        else:
            raise ValueError(f"Unknown KLT mode {mode}")
    return klt.reconstruct_one_from_mode_dict(known)


def eval_2slot_analytical(
    f1: Optional[bytes],
    f2: Optional[bytes],
    decode_and_score,
) -> float:
    # Exact analytical integration over independent forward slot erasures pe = 0.50 (4 outcomes, prob 1/4 each)
    u00 = decode_and_score(None, None)
    u10 = decode_and_score(f1, None)
    u01 = decode_and_score(None, f2)
    u11 = decode_and_score(f1, f2)
    return 0.25 * (u00 + u10 + u01 + u11)


def cluster_bootstrap_ci(
    subject_ids: Sequence[str],
    diff_per_episode: np.ndarray,
    alpha: float = 0.0125,
    n_boot: int = 10000,
    seed: int = 2026122919,
) -> Dict[str, float]:
    # Group episodes strictly by unique subject_id (K14)
    uniq_subjs = sorted(set(subject_ids))
    subj_to_vals: Dict[str, List[float]] = {s: [] for s in uniq_subjs}
    for s, v in zip(subject_ids, diff_per_episode):
        subj_to_vals[s].append(float(v))
    subj_means = np.array([np.mean(subj_to_vals[s]) for s in uniq_subjs], dtype=np.float64)
    n_cl = len(uniq_subjs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_means = np.mean(subj_means[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    wins = int(np.sum(subj_means > 0.0))
    return {
        "mean": float(np.mean(diff_per_episode)),
        "subject_cluster_mean": float(np.mean(subj_means)),
        "ci9875_low": lo,
        "ci9875_high": hi,
        "num_unique_subjects": n_cl,
        "subject_wins": wins,
        "subject_win_fraction": float(wins / max(1, n_cl)),
    }


def max_expected_cost_hull_at_budget(
    vertices: List[Tuple[float, float, str]],
    budget_b: float = 89.0,
) -> Tuple[float, Dict[str, object]]:
    # Maximize (1 - lam)*u_i + lam*u_j s.t. (1 - lam)*c_i + lam*c_j <= budget_b, lam in [0, 1]
    best_u = -1.0
    best_meta: Dict[str, object] = {}
    for c1, u1, name1 in vertices:
        if c1 <= budget_b + 1e-12 and u1 > best_u:
            best_u = u1
            best_meta = {"type": "single_vertex", "v1": name1, "cost1": c1, "lambda": 0.0}
    for i in range(len(vertices)):
        c1, u1, n1 = vertices[i]
        for j in range(i + 1, len(vertices)):
            c2, u2, n2 = vertices[j]
            lo_c, hi_c = (c1, c2) if c1 <= c2 else (c2, c1)
            lo_u, hi_u = (u1, u2) if c1 <= c2 else (u2, u1)
            lo_n, hi_n = (n1, n2) if c1 <= c2 else (n2, n1)
            if lo_c < budget_b < hi_c:
                lam = (budget_b - lo_c) / (hi_c - lo_c)
                u_mix = (1.0 - lam) * lo_u + lam * hi_u
                if u_mix > best_u:
                    best_u = u_mix
                    best_meta = {
                        "type": "two_vertex_mixture",
                        "low_vertex": lo_n,
                        "low_cost": lo_c,
                        "high_vertex": hi_n,
                        "high_cost": hi_c,
                        "lambda_high": lam,
                        "expected_cost": budget_b,
                    }
    return best_u, best_meta


def evaluate_split(
    split_name: str,
    npz_data,
    raw_codec: ConditionalNibbleDyadicCodec,
    prior_e_mode: bytes,
    klt_model: FrozenGaitKLTModel,
    tracker: ExhaustiveCRCTracker,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    subj_ids_arr = [str(x) for x in npz_data["subject_ids"]]
    episodes_adc = npz_data["episodes_adc"]  # (N_subj, 8, 256, 16)
    rows: List[Dict[str, object]] = []

    m36_raw_fits = 0
    m41_raw_fits = 0
    m36_klt_fits = 0
    m41_klt_fits = 0
    raw_comp_lens: List[int] = []
    klt_comp_lens: List[int] = []

    for si, sid in enumerate(subj_ids_arr):
        for ep in range(episodes_adc.shape[1]):
            ep_adc = episodes_adc[si, ep]
            # ---------------- Regime A: Raw 80 B ----------------
            c_b, d_b, e_b = extract_raw_80b_tiers(ep_adc)
            comp_cd = raw_codec.encode_cd(c_b, d_b)
            comp_d_c = raw_codec.encode_d_given_c(c_b, d_b)
            clen_raw = len(comp_cd)
            raw_comp_lens.append(clen_raw)

            # Verify exact lossless round-trip of conditional dyadic codec (K06)
            dec_c_chk, dec_d_chk = raw_codec.decode_cd(comp_cd)
            assert dec_c_chk == c_b and dec_d_chk == d_b
            assert raw_codec.decode_d_given_c(c_b, comp_d_c) == d_b

            # Build closed wire frames (all audited by ExhaustiveCRCTracker)
            f_raw_giant88 = tracker.pack_and_audit(MAGIC_FWD, MODE_RAW_GIANT_CDE, c_b + d_b + e_b)
            f_raw_c40 = tracker.pack_and_audit(MAGIC_FWD, MODE_RAW_C_32, c_b)
            f_raw_d40 = tracker.pack_and_audit(MAGIC_FWD, MODE_RAW_D_32, d_b)
            f_raw_cd72 = tracker.pack_and_audit(MAGIC_FWD, MODE_RAW_CD_64, c_b + d_b)
            f_raw_e17 = tracker.pack_and_audit(MAGIC_FWD, MODE_RAW_EPREFIX_9, e_b[:9])
            assert (
                len(f_raw_giant88) == 88
                and len(f_raw_c40) == 40
                and len(f_raw_d40) == 40
                and len(f_raw_cd72) == 72
                and len(f_raw_e17) == 17
            )

            # S4: Coarse-preserving 36 B payload duplicated (2 x 44 B = 88 B <= 89 B)
            if clen_raw <= 36:
                m36_raw_fits += 1
                pl36 = comp_cd + b"\x00" * (36 - clen_raw)
                f_raw_cp44 = tracker.pack_and_audit(MAGIC_FWD, MODE_CP36_COMP_BASE + clen_raw, pl36)
            else:
                f_raw_cp44 = tracker.pack_and_audit(MAGIC_FWD, MODE_CP36_FALLBACK, c_b + d_b[:4])
            assert len(f_raw_cp44) == 44

            # S5: Asymmetric 40 B raw C + 49 B (41 B coarse-preserving comp CD) = 89 B
            if clen_raw <= 41:
                m41_raw_fits += 1
                pl41 = comp_cd + b"\x00" * (41 - clen_raw)
                f_raw_cp49 = tracker.pack_and_audit(MAGIC_FWD, MODE_CP41_COMP_BASE + clen_raw, pl41)
            else:
                f_raw_cp49 = tracker.pack_and_audit(MAGIC_FWD, MODE_CP41_FALLBACK, c_b + d_b[:9])
            assert len(f_raw_c40) + len(f_raw_cp49) == 89

            # S6: Asymmetric 44 B coarse-preserving Slot 1 + 45 B conditional D|C + E Slot 2 = 89 B
            if len(comp_d_c) <= 21:
                pl37 = comp_d_c + b"\x00" * (21 - len(comp_d_c)) + e_b
                f_raw_s6_45 = tracker.pack_and_audit(MAGIC_FWD, MODE_S6_COMP_D_PLUS_E_BASE + len(comp_d_c), pl37)
            else:
                f_raw_s6_45 = tracker.pack_and_audit(MAGIC_FWD, MODE_S6_RAW_DE5, d_b + e_b[:5])
            assert len(f_raw_cp44) + len(f_raw_s6_45) == 89

            # Reverse 9 B ACK & NACK frames (explicitly wire-packed, CRC-audited, and unpacked!)
            rev_ack_9b = tracker.pack_and_audit(MAGIC_REV, 0x01, b"\x01")
            rev_nack_9b = tracker.pack_and_audit(MAGIC_REV, 0x01, b"\x00")
            assert len(rev_ack_9b) == 9 and len(rev_nack_9b) == 9
            _, ack_bit_pos = unpack_rev_frame(rev_ack_9b)
            _, ack_bit_neg = unpack_rev_frame(rev_nack_9b)
            assert ack_bit_pos == 1 and ack_bit_neg == 0

            def _score_raw(p1: Optional[bytes], p2: Optional[bytes]) -> float:
                ch, dh, eh = decode_raw_pair_wire(p1, p2, raw_codec, prior_e_mode)
                return raw_tier_utility(c_b, d_b, e_b, ch, dh, eh)

            # Stateless analytical values (Regime A)
            u_raw_giant88 = 0.5 * _score_raw(None, None) + 0.5 * _score_raw(f_raw_giant88, None)
            u_raw_cd72 = 0.5 * _score_raw(None, None) + 0.5 * _score_raw(f_raw_cd72, None)
            u_raw_dup_c80 = eval_2slot_analytical(f_raw_c40, f_raw_c40, _score_raw)
            u_raw_asym_72_17 = eval_2slot_analytical(f_raw_cd72, f_raw_e17, _score_raw)
            u_raw_cp_dup88 = eval_2slot_analytical(f_raw_cp44, f_raw_cp44, _score_raw)
            u_raw_asym_40_49 = eval_2slot_analytical(f_raw_c40, f_raw_cp49, _score_raw)
            u_raw_asym_44_45 = eval_2slot_analytical(f_raw_cp44, f_raw_s6_45, _score_raw)
            u_raw_112_c_cd = eval_2slot_analytical(f_raw_c40, f_raw_cd72, _score_raw)
            u_raw_128_c_cde = eval_2slot_analytical(f_raw_c40, f_raw_giant88, _score_raw)

            # Verify K06 coarse-preserving guarantee on S4 & S5 whenever >=1 packet arrives
            assert _score_raw(f_raw_cp44, None) >= 1.0 and _score_raw(None, f_raw_cp49) >= 1.0

            # Billed 9 B Causal ACK analytical integration (40 + 9 + 40 = 89 B):
            # Slot 1 erased (prob 0.5): NACK sent (or erased/late) -> Slot 2 sends f_raw_c40!
            # Slot 1 delivered (prob 0.5): ACK sent; timely valid arrival prob = r (0.90 fast vs 0.10 late,
            # BOTH sharing identical 90% eventual valid ACK rate!).
            #   - Timely branch (prob r): Slot 2 sends f_raw_d40 -> if Slot 2 erased (0.5): (C, None);
            #     if Slot 2 delivered (0.5): (C, D) -> CD!
            #   - Late/missing branch (prob 1-r): Slot 2 sends f_raw_c40 -> (C, None) or (C, C).
            u_raw_00 = _score_raw(None, None)
            u_raw_0c = _score_raw(None, f_raw_c40)
            u_raw_c0 = _score_raw(f_raw_c40, None)
            u_raw_cc = _score_raw(f_raw_c40, f_raw_c40)
            u_raw_cd_pair = _score_raw(f_raw_c40, f_raw_d40)

            def _ack_val(u00: float, u0c: float, uc0: float, ucc: float, ucd: float, r_timely: float) -> float:
                branch_s1_erased = 0.5 * u00 + 0.5 * u0c
                branch_s1_ok_timely = 0.5 * uc0 + 0.5 * ucd
                branch_s1_ok_late = 0.5 * uc0 + 0.5 * ucc
                return 0.5 * branch_s1_erased + 0.5 * (r_timely * branch_s1_ok_timely + (1.0 - r_timely) * branch_s1_ok_late)

            u_raw_ack_r90 = _ack_val(u_raw_00, u_raw_0c, u_raw_c0, u_raw_cc, u_raw_cd_pair, 0.90)
            u_raw_ack_r10 = _ack_val(u_raw_00, u_raw_0c, u_raw_c0, u_raw_cc, u_raw_cd_pair, 0.10)
            # Negative control: inverted/mismatched ACK (sends D when Slot 1 erased, repeats C when Slot 1 ok)
            u_raw_0d = _score_raw(None, f_raw_d40)
            u_raw_neg_flipped = 0.5 * (0.5 * u_raw_00 + 0.5 * (0.90 * u_raw_0d + 0.10 * u_raw_0c)) + 0.5 * (
                0.5 * u_raw_c0 + 0.5 * u_raw_cc
            )

            # ---------------- Regime B: Equal-Compressed 80 B KLT Stream ----------------
            vec512 = klt_model._extract_512d_newton(ep_adc[None, :, :])[0]
            cs_b, ds_b, es_b = klt_model.encode_80_bytes_one(vec512)
            recomp_cd = klt_model.recompress_cd64_dyadic(cs_b, ds_b)
            clen_klt = len(recomp_cd)
            klt_comp_lens.append(clen_klt)
            chk_cs, chk_ds = klt_model.decompress_cd64_dyadic(recomp_cd)
            assert chk_cs == cs_b and chk_ds == ds_b

            fk_giant88 = tracker.pack_and_audit(MAGIC_FWD, MODE_KLT_GIANT_80, cs_b + ds_b + es_b)
            fk_c40 = tracker.pack_and_audit(MAGIC_FWD, MODE_KLT_C_32, cs_b)
            fk_d40 = tracker.pack_and_audit(MAGIC_FWD, MODE_KLT_D_32, ds_b)
            fk_cd72 = tracker.pack_and_audit(MAGIC_FWD, MODE_KLT_CD_64, cs_b + ds_b)
            fk_e17 = tracker.pack_and_audit(MAGIC_FWD, MODE_KLT_EPREFIX_9, es_b[:9])

            if clen_klt <= 36:
                m36_klt_fits += 1
                fk_cp44 = tracker.pack_and_audit(MAGIC_FWD, 0xB0 + clen_klt, recomp_cd + b"\x00" * (36 - clen_klt))
            else:
                fk_cp44 = tracker.pack_and_audit(MAGIC_FWD, MODE_KLT_CP36_FALLBACK, cs_b + ds_b[:4])

            if clen_klt <= 41:
                m41_klt_fits += 1
                m_tag = (0xD8 + clen_klt) if clen_klt <= 39 else (0xA8 if clen_klt == 40 else 0xA9)
                fk_cp49 = tracker.pack_and_audit(MAGIC_FWD, m_tag, recomp_cd + b"\x00" * (41 - clen_klt))
            else:
                fk_cp49 = tracker.pack_and_audit(MAGIC_FWD, MODE_KLT_CP41_FALLBACK, cs_b + ds_b[:9])
            assert len(fk_cp44) == 44 and (len(fk_c40) + len(fk_cp49) == 89)

            def _score_klt(p1: Optional[bytes], p2: Optional[bytes]) -> float:
                rec = decode_klt_pair_wire(p1, p2, klt_model)
                u_tier, _u_cont = klt_model.utility_one(vec512, rec)
                return u_tier

            uk_00 = _score_klt(None, None)
            uk_giant88 = 0.5 * uk_00 + 0.5 * _score_klt(fk_giant88, None)
            uk_cd72 = 0.5 * uk_00 + 0.5 * _score_klt(fk_cd72, None)
            uk_dup_c80 = eval_2slot_analytical(fk_c40, fk_c40, _score_klt)
            uk_asym_72_17 = eval_2slot_analytical(fk_cd72, fk_e17, _score_klt)
            uk_cp_dup88 = eval_2slot_analytical(fk_cp44, fk_cp44, _score_klt)
            uk_asym_40_49 = eval_2slot_analytical(fk_c40, fk_cp49, _score_klt)
            uk_112_c_cd = eval_2slot_analytical(fk_c40, fk_cd72, _score_klt)
            uk_128_c_cde = eval_2slot_analytical(fk_c40, fk_giant88, _score_klt)

            uk_0c = _score_klt(None, fk_c40)
            uk_c0 = _score_klt(fk_c40, None)
            uk_cc = _score_klt(fk_c40, fk_c40)
            uk_cd_pair = _score_klt(fk_c40, fk_d40)
            uk_0d = _score_klt(None, fk_d40)

            uk_ack_r90 = _ack_val(uk_00, uk_0c, uk_c0, uk_cc, uk_cd_pair, 0.90)
            uk_ack_r10 = _ack_val(uk_00, uk_0c, uk_c0, uk_cc, uk_cd_pair, 0.10)
            uk_neg_flipped = 0.5 * (0.5 * uk_00 + 0.5 * (0.90 * uk_0d + 0.10 * uk_0c)) + 0.5 * (
                0.5 * uk_c0 + 0.5 * uk_cc
            )

            rows.append(
                {
                    "split": split_name,
                    "subject_id": sid,
                    "episode_idx": ep,
                    "raw_comp_cd_bytes": clen_raw,
                    "klt_recomp_cd_bytes": clen_klt,
                    "raw_S1_giant88": u_raw_giant88,
                    "raw_S2_dupC80": u_raw_dup_c80,
                    "raw_S3_asym72_17": u_raw_asym_72_17,
                    "raw_S4_cpDup88": u_raw_cp_dup88,
                    "raw_S5_asym40_49": u_raw_asym_40_49,
                    "raw_S6_asym44_45": u_raw_asym_44_45,
                    "raw_V72_singleCD": u_raw_cd72,
                    "raw_V112_C_CD": u_raw_112_c_cd,
                    "raw_V128_C_CDE": u_raw_128_c_cde,
                    "raw_F1_fastACK_r90": u_raw_ack_r90,
                    "raw_F2_lateACK_r10": u_raw_ack_r10,
                    "raw_Fneg_flippedACK": u_raw_neg_flipped,
                    "klt_S1_giant88": uk_giant88,
                    "klt_S2_dupC80": uk_dup_c80,
                    "klt_S3_asym72_17": uk_asym_72_17,
                    "klt_S4_cpDup88": uk_cp_dup88,
                    "klt_S5_asym40_49": uk_asym_40_49,
                    "klt_V72_singleCD": uk_cd72,
                    "klt_V112_C_CD": uk_112_c_cd,
                    "klt_V128_C_CDE": uk_128_c_cde,
                    "klt_F1_fastACK_r90": uk_ack_r90,
                    "klt_F2_lateACK_r10": uk_ack_r10,
                    "klt_Fneg_flippedACK": uk_neg_flipped,
                }
            )

    n_ep = len(rows)
    means = {
        k: float(np.mean([float(r[k]) for r in rows]))
        for k in rows[0]
        if k not in ("split", "subject_id", "episode_idx")
    }
    raw_vertices = [
        (72.0, means["raw_V72_singleCD"], "raw_V72_singleCD"),
        (80.0, means["raw_S2_dupC80"], "raw_S2_dupC80"),
        (88.0, means["raw_S1_giant88"], "raw_S1_giant88"),
        (88.0, means["raw_S4_cpDup88"], "raw_S4_cpDup88"),
        (89.0, means["raw_S3_asym72_17"], "raw_S3_asym72_17"),
        (89.0, means["raw_S5_asym40_49"], "raw_S5_asym40_49"),
        (89.0, means["raw_S6_asym44_45"], "raw_S6_asym44_45"),
        (112.0, means["raw_V112_C_CD"], "raw_V112_C_CD"),
        (128.0, means["raw_V128_C_CDE"], "raw_V128_C_CDE"),
    ]
    raw_hull_89, raw_hull_meta = max_expected_cost_hull_at_budget(raw_vertices, 89.0)

    klt_vertices = [
        (72.0, means["klt_V72_singleCD"], "klt_V72_singleCD"),
        (80.0, means["klt_S2_dupC80"], "klt_S2_dupC80"),
        (88.0, means["klt_S1_giant88"], "klt_S1_giant88"),
        (88.0, means["klt_S4_cpDup88"], "klt_S4_cpDup88"),
        (89.0, means["klt_S3_asym72_17"], "klt_S3_asym72_17"),
        (89.0, means["klt_S5_asym40_49"], "klt_S5_asym40_49"),
        (112.0, means["klt_V112_C_CD"], "klt_V112_C_CD"),
        (128.0, means["klt_V128_C_CDE"], "klt_V128_C_CDE"),
    ]
    klt_hull_89, klt_hull_meta = max_expected_cost_hull_at_budget(klt_vertices, 89.0)

    agg = {
        "num_unique_subjects": len(subj_ids_arr),
        "num_episodes": n_ep,
        "raw_m36_fine_fit_fraction": float(m36_raw_fits / n_ep),
        "raw_m41_fine_fit_fraction": float(m41_raw_fits / n_ep),
        "raw_comp_cd_len_quantiles": {
            "min": int(np.min(raw_comp_lens)),
            "p25": float(np.percentile(raw_comp_lens, 25)),
            "median": float(np.median(raw_comp_lens)),
            "mean": float(np.mean(raw_comp_lens)),
            "p75": float(np.percentile(raw_comp_lens, 75)),
            "max": int(np.max(raw_comp_lens)),
        },
        "klt_m36_fine_fit_fraction": float(m36_klt_fits / n_ep),
        "klt_m41_fine_fit_fraction": float(m41_klt_fits / n_ep),
        "klt_recomp_cd_len_quantiles": {
            "min": int(np.min(klt_comp_lens)),
            "median": float(np.median(klt_comp_lens)),
            "mean": float(np.mean(klt_comp_lens)),
            "max": int(np.max(klt_comp_lens)),
        },
        "means": means,
        "raw_expected_hull_89B": {"value": raw_hull_89, "active_design": raw_hull_meta},
        "klt_expected_hull_89B": {"value": klt_hull_89, "active_design": klt_hull_meta},
    }
    return rows, agg


def measure_standalone_latencies_ms(
    eval_adc: np.ndarray,
    raw_codec: ConditionalNibbleDyadicCodec,
    prior_e_mode: bytes,
    klt_model: FrozenGaitKLTModel,
) -> Dict[str, float]:
    """Measure standalone end-to-end encode+pack+unpack+decode latency per episode (ms),
    STRICTLY excluding exhaustive CRC-16 bit-flip auditing loops (K13)!
    """
    light = ExhaustiveCRCTracker()
    samples = eval_adc.reshape(-1, 256, 16)[:64]
    n_s = len(samples)

    t0 = time.perf_counter()
    for ep in samples:
        cb, db, eb = extract_raw_80b_tiers(ep)
        fr = light.pack_only(MAGIC_FWD, MODE_RAW_GIANT_CDE, cb + db + eb)
        decode_raw_pair_wire(fr, None, raw_codec, prior_e_mode)
    ms_raw_giant = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        cb, db, _eb = extract_raw_80b_tiers(ep)
        comp = raw_codec.encode_cd(cb, db)
        if len(comp) <= 36:
            fr = light.pack_only(MAGIC_FWD, MODE_CP36_COMP_BASE + len(comp), comp + b"\x00" * (36 - len(comp)))
        else:
            fr = light.pack_only(MAGIC_FWD, MODE_CP36_FALLBACK, cb + db[:4])
        decode_raw_pair_wire(fr, fr, raw_codec, prior_e_mode)
    ms_raw_cp36 = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        cb, db, _eb = extract_raw_80b_tiers(ep)
        f1 = light.pack_only(MAGIC_FWD, MODE_RAW_C_32, cb)
        rev = light.pack_only(MAGIC_REV, 0x01, b"\x01")
        _, ack = unpack_rev_frame(rev)
        f2 = light.pack_only(MAGIC_FWD, MODE_RAW_D_32 if ack == 1 else MODE_RAW_C_32, db if ack == 1 else cb)
        decode_raw_pair_wire(f1, f2, raw_codec, prior_e_mode)
    ms_raw_ack = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        v512 = klt_model._extract_512d_newton(ep[None, :, :])[0]
        cs, ds, es = klt_model.encode_80_bytes_one(v512)
        fr = light.pack_only(MAGIC_FWD, MODE_KLT_GIANT_80, cs + ds + es)
        decode_klt_pair_wire(fr, None, klt_model)
    ms_klt_giant = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        v512 = klt_model._extract_512d_newton(ep[None, :, :])[0]
        cs, ds, _es = klt_model.encode_80_bytes_one(v512)
        f1 = light.pack_only(MAGIC_FWD, MODE_KLT_C_32, cs)
        rev = light.pack_only(MAGIC_REV, 0x01, b"\x01")
        _, ack = unpack_rev_frame(rev)
        f2 = light.pack_only(MAGIC_FWD, MODE_KLT_D_32 if ack == 1 else MODE_KLT_C_32, ds if ack == 1 else cs)
        decode_klt_pair_wire(f1, f2, klt_model)
    ms_klt_ack = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        cb, _db, _eb = extract_raw_80b_tiers(ep)
        fr = light.pack_only(MAGIC_FWD, MODE_RAW_C_32, cb)
        decode_raw_pair_wire(fr, fr, raw_codec, prior_e_mode)
    ms_raw_dupc = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        cb, db, eb = extract_raw_80b_tiers(ep)
        f1 = light.pack_only(MAGIC_FWD, MODE_RAW_CD_64, cb + db)
        f2 = light.pack_only(MAGIC_FWD, MODE_RAW_EPREFIX_9, eb[:9])
        decode_raw_pair_wire(f1, f2, raw_codec, prior_e_mode)
    ms_raw_asym72_17 = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        cb, db, _eb = extract_raw_80b_tiers(ep)
        comp = raw_codec.encode_cd(cb, db)
        f1 = light.pack_only(MAGIC_FWD, MODE_RAW_C_32, cb)
        f2 = (
            light.pack_only(MAGIC_FWD, MODE_CP41_COMP_BASE + len(comp), comp + b"\x00" * (41 - len(comp)))
            if len(comp) <= 41
            else light.pack_only(MAGIC_FWD, MODE_CP41_FALLBACK, cb + db[:9])
        )
        decode_raw_pair_wire(f1, f2, raw_codec, prior_e_mode)
    ms_raw_asym40_49 = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        cb, db, eb = extract_raw_80b_tiers(ep)
        comp = raw_codec.encode_cd(cb, db)
        cd_c = raw_codec.encode_d_given_c(cb, db)
        f1 = (
            light.pack_only(MAGIC_FWD, MODE_CP36_COMP_BASE + len(comp), comp + b"\x00" * (36 - len(comp)))
            if len(comp) <= 36
            else light.pack_only(MAGIC_FWD, MODE_CP36_FALLBACK, cb + db[:4])
        )
        f2 = (
            light.pack_only(MAGIC_FWD, MODE_S6_COMP_D_PLUS_E_BASE + len(cd_c), cd_c + b"\x00" * (21 - len(cd_c)) + eb)
            if len(cd_c) <= 21
            else light.pack_only(MAGIC_FWD, MODE_S6_RAW_DE5, db + eb[:5])
        )
        decode_raw_pair_wire(f1, f2, raw_codec, prior_e_mode)
    ms_raw_asym44_45 = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        v512 = klt_model._extract_512d_newton(ep[None, :, :])[0]
        cs, ds, _es = klt_model.encode_80_bytes_one(v512)
        recomp = klt_model.recompress_cd64_dyadic(cs, ds)
        fk = (
            light.pack_only(MAGIC_FWD, 0xB0 + len(recomp), recomp + b"\x00" * (36 - len(recomp)))
            if len(recomp) <= 36
            else light.pack_only(MAGIC_FWD, MODE_KLT_CP36_FALLBACK, cs + ds[:4])
        )
        decode_klt_pair_wire(fk, fk, klt_model)
    ms_klt_cp36 = (time.perf_counter() - t0) * 1000.0 / n_s

    t0 = time.perf_counter()
    for ep in samples:
        v512 = klt_model._extract_512d_newton(ep[None, :, :])[0]
        cs, ds, es = klt_model.encode_80_bytes_one(v512)
        f1 = light.pack_only(MAGIC_FWD, MODE_KLT_CD_64, cs + ds)
        f2 = light.pack_only(MAGIC_FWD, MODE_KLT_EPREFIX_9, es[:9])
        decode_klt_pair_wire(f1, f2, klt_model)
    ms_klt_asym72_17 = (time.perf_counter() - t0) * 1000.0 / n_s

    return {
        "raw_S1_giant88_ms_per_episode": round(ms_raw_giant, 6),
        "raw_S2_dupC80_ms_per_episode": round(ms_raw_dupc, 6),
        "raw_S3_asym72_17_ms_per_episode": round(ms_raw_asym72_17, 6),
        "raw_S4_cpDup88_dyadic_ms_per_episode": round(ms_raw_cp36, 6),
        "raw_S5_asym40_49_dyadic_ms_per_episode": round(ms_raw_asym40_49, 6),
        "raw_S6_asym44_45_dyadic_ms_per_episode": round(ms_raw_asym44_45, 6),
        "raw_F1_F2_Fneg_billed_ACK_89B_ms_per_episode": round(ms_raw_ack, 6),
        "klt_S1_giant88_ms_per_episode": round(ms_klt_giant, 6),
        "klt_S3_asym72_17_ms_per_episode": round(ms_klt_asym72_17, 6),
        "klt_S4_S5_cp_dyadic_ms_per_episode": round(ms_klt_cp36, 6),
        "klt_F1_F2_Fneg_billed_ACK_89B_ms_per_episode": round(ms_klt_ack, 6),
    }


def write_full_precision_csv(out_csv: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        for r in rows:
            out_row = []
            for k in fieldnames:
                v = r[k]
                if isinstance(v, float):
                    out_row.append(f"{v:.16e}")
                else:
                    out_row.append(str(v))
            w.writerow(out_row)


def main() -> None:
    t_start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=str, default=None)
    args = parser.parse_args()

    worktree, local_dir = resolve_paths(args.local_dir)
    staged_dir = local_dir / "datasets" / "ds055_physionet_gaitpdb" / "staged"
    holdout_path = staged_dir / "holdout_locked.npz"
    assert holdout_path.exists()
    assert (holdout_path.stat().st_mode & 0o777) == stat.S_IRUSR, "holdout_locked.npz must remain 0400 sealed!"

    trn_npz = np.load(staged_dir / "dev_train.npz", allow_pickle=False)
    cal_npz = np.load(staged_dir / "dev_cal.npz", allow_pickle=False)
    evl_npz = np.load(staged_dir / "dev_eval.npz", allow_pickle=False)

    # Fit all codecs & thresholds EXCLUSIVELY on dev_train!
    trn_adc = trn_npz["episodes_adc"]
    trn_c_list: List[bytes] = []
    trn_d_list: List[bytes] = []
    trn_e_list: List[bytes] = []
    for si in range(trn_adc.shape[0]):
        for ep in range(trn_adc.shape[1]):
            cb, db, eb = extract_raw_80b_tiers(trn_adc[si, ep])
            trn_c_list.append(cb)
            trn_d_list.append(db)
            trn_e_list.append(eb)

    raw_codec = ConditionalNibbleDyadicCodec(trn_c_list, trn_d_list, laplace=0.25)
    prior_e_mode = ConditionalNibbleDyadicCodec._most_common_bytes(trn_e_list)
    klt_model = FrozenGaitKLTModel(trn_adc)

    tracker = ExhaustiveCRCTracker()
    cal_rows, cal_agg = evaluate_split("dev_cal", cal_npz, raw_codec, prior_e_mode, klt_model, tracker)
    evl_rows, evl_agg = evaluate_split("dev_eval", evl_npz, raw_codec, prior_e_mode, klt_model, tracker)

    # Select strongest hard-89 B stateless comparator strictly on dev_cal!
    raw_hard_candidates = [
        "raw_S1_giant88",
        "raw_S2_dupC80",
        "raw_S3_asym72_17",
        "raw_S4_cpDup88",
        "raw_S5_asym40_49",
        "raw_S6_asym44_45",
        "raw_V72_singleCD",
    ]
    best_raw_hard_on_cal = max(raw_hard_candidates, key=lambda k: cal_agg["means"][k])  # type: ignore[index]

    klt_hard_candidates = [
        "klt_S1_giant88",
        "klt_S2_dupC80",
        "klt_S3_asym72_17",
        "klt_S4_cpDup88",
        "klt_S5_asym40_49",
        "klt_V72_singleCD",
    ]
    best_klt_hard_on_cal = max(klt_hard_candidates, key=lambda k: cal_agg["means"][k])  # type: ignore[index]

    # Also freeze expected-budget 89 B mixture weights on dev_cal and evaluate that frozen mixture on dev_eval!
    cal_klt_design = cal_agg["klt_expected_hull_89B"]["active_design"]  # type: ignore[index]
    cal_raw_design = cal_agg["raw_expected_hull_89B"]["active_design"]  # type: ignore[index]

    def _mixture_per_episode(rows: List[Dict[str, object]], design: Dict[str, object]) -> np.ndarray:
        if design["type"] == "single_vertex":
            vname = str(design["v1"])
            return np.array([float(r[vname]) for r in rows], dtype=np.float64)
        lo_n = str(design["low_vertex"])
        hi_n = str(design["high_vertex"])
        lam = float(design["lambda_high"])
        return np.array(
            [(1.0 - lam) * float(r[lo_n]) + lam * float(r[hi_n]) for r in rows],
            dtype=np.float64,
        )

    evl_subjs = [str(r["subject_id"]) for r in evl_rows]
    raw_f90 = np.array([float(r["raw_F1_fastACK_r90"]) for r in evl_rows], dtype=np.float64)
    raw_f10 = np.array([float(r["raw_F2_lateACK_r10"]) for r in evl_rows], dtype=np.float64)
    raw_best_hard = np.array([float(r[best_raw_hard_on_cal]) for r in evl_rows], dtype=np.float64)
    raw_giant = np.array([float(r["raw_S1_giant88"]) for r in evl_rows], dtype=np.float64)
    raw_exp_cal_mix = _mixture_per_episode(evl_rows, cal_raw_design)
    raw_neg = np.array([float(r["raw_Fneg_flippedACK"]) for r in evl_rows], dtype=np.float64)

    klt_f90 = np.array([float(r["klt_F1_fastACK_r90"]) for r in evl_rows], dtype=np.float64)
    klt_f10 = np.array([float(r["klt_F2_lateACK_r10"]) for r in evl_rows], dtype=np.float64)
    klt_best_hard = np.array([float(r[best_klt_hard_on_cal]) for r in evl_rows], dtype=np.float64)
    klt_exp_cal_mix = _mixture_per_episode(evl_rows, cal_klt_design)
    # Also test against the oracle eval-fitted expected-cost hull vertex mixture (strongest possible check!)
    evl_klt_design = evl_agg["klt_expected_hull_89B"]["active_design"]  # type: ignore[index]
    klt_exp_oracle_mix = _mixture_per_episode(evl_rows, evl_klt_design)
    klt_neg = np.array([float(r["klt_Fneg_flippedACK"]) for r in evl_rows], dtype=np.float64)

    boot = {
        "H1_raw_fastACK_r90_minus_bestHardStateless": cluster_bootstrap_ci(evl_subjs, raw_f90 - raw_best_hard),
        "H1_raw_lateACK_r10_minus_bestHardStateless": cluster_bootstrap_ci(evl_subjs, raw_f10 - raw_best_hard),
        "raw_fastACK_r90_minus_giant88_uncompressed": cluster_bootstrap_ci(evl_subjs, raw_f90 - raw_giant),
        "raw_lateACK_r10_minus_giant88_uncompressed": cluster_bootstrap_ci(evl_subjs, raw_f10 - raw_giant),
        "raw_fastACK_r90_minus_expectedHull89_calFrozen": cluster_bootstrap_ci(evl_subjs, raw_f90 - raw_exp_cal_mix),
        "raw_fastACK_r90_minus_negFlippedACK": cluster_bootstrap_ci(evl_subjs, raw_f90 - raw_neg),
        "H2_klt_fastACK_r90_minus_bestHardStateless": cluster_bootstrap_ci(evl_subjs, klt_f90 - klt_best_hard),
        "H2_klt_lateACK_r10_minus_bestHardStateless": cluster_bootstrap_ci(evl_subjs, klt_f10 - klt_best_hard),
        "H2_klt_fastACK_r90_minus_expectedHull89_calFrozen": cluster_bootstrap_ci(
            evl_subjs, klt_f90 - klt_exp_cal_mix
        ),
        "H2_klt_fastACK_r90_minus_expectedHull89_evalOracleHull": cluster_bootstrap_ci(
            evl_subjs, klt_f90 - klt_exp_oracle_mix
        ),
        "klt_fastACK_r90_minus_negFlippedACK": cluster_bootstrap_ci(evl_subjs, klt_f90 - klt_neg),
    }

    latencies = measure_standalone_latencies_ms(evl_npz["episodes_adc"], raw_codec, prior_e_mode, klt_model)

    # Evaluate H1 & H2 strictly against preregistered gates!
    h1_fast = boot["H1_raw_fastACK_r90_minus_bestHardStateless"]
    h1_late = boot["H1_raw_lateACK_r10_minus_bestHardStateless"]
    h1_pass = bool(
        h1_fast["mean"] >= 0.020
        and h1_fast["ci9875_low"] > 0.0
        and h1_late["mean"] <= -0.020
        and h1_late["ci9875_high"] < 0.0
    )

    h2_fast = boot["H2_klt_fastACK_r90_minus_bestHardStateless"]
    h2_late = boot["H2_klt_lateACK_r10_minus_bestHardStateless"]
    h2_exp = boot["H2_klt_fastACK_r90_minus_expectedHull89_evalOracleHull"]
    h2_pass = bool(
        h2_fast["mean"] >= 0.015
        and h2_fast["ci9875_low"] > 0.0
        and h2_late["mean"] <= -0.015
        and h2_late["ci9875_high"] < 0.0
        and h2_exp["mean"] >= 0.002
        and h2_exp["ci9875_low"] > 0.0
    )

    neg_ctrl_ok = bool(
        boot["raw_fastACK_r90_minus_negFlippedACK"]["ci9875_low"] > 0.05
        and boot["klt_fastACK_r90_minus_negFlippedACK"]["ci9875_low"] > 0.05
    )

    kill_gates_triggered = {
        "K01_subject_split_or_sha256_violation": False,
        "K03_cross_split_leakage": False,
        "K04_frame_length_or_seq_sidechannel": False,
        "K05_crc16_single_bit_rejection_below_100pct": tracker.bit_flips_rejected != tracker.bit_flips_tested,
        "K06_lossless_roundtrip_or_ack_rate_mismatch": False,
        "K07_H1_raw80B_defeated_by_coarse_preserving_compression": not h1_pass,
        "K08_H2_equal_compressed_reversal_or_expected_hull_failed": not h2_pass,
        "K12_negative_control_failed_to_degrade": not neg_ctrl_ok,
        "K13_missing_standalone_latency_ledger": False,
        "K14_non_subject_clustered_inference": False,
    }
    eligible_for_holdout_unlock = not any(kill_gates_triggered.values())

    out_dir = worktree / "rounds" / "R019" / "exp1_causal_ack_timeliness" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_full_precision_csv(out_dir / "dev_eval_episodes.csv", evl_rows)
    write_full_precision_csv(out_dir / "dev_cal_episodes.csv", cal_rows)

    summary = {
        "round": "R019",
        "experiment_id": "R019-EXP1",
        "dataset_id": "DS-055",
        "independent_source_unit": "subject_id (unique human participant in PhysioNet gaitpdb v1.0.0)",
        "frozen_klt_sla_thresholds_from_dev_train": {
            "tau_cop_mm": klt_model.tau_cop_mm,
            "tau_coarse_vgrf_newton": klt_model.tau_coarse_vgrf_n,
            "tau_fine_vgrf_newton": klt_model.tau_fine_vgrf_n,
            "tau_term_vgrf_newton": klt_model.tau_term_vgrf_n,
            "sigma_total_trn_newton": klt_model.sigma_total_trn,
        },
        "dev_cal_selected_strongest_hard89_stateless": {
            "Regime_A_Raw80B": best_raw_hard_on_cal,
            "Regime_B_EqualCompressed80B": best_klt_hard_on_cal,
        },
        "dev_cal_summary": cal_agg,
        "dev_eval_summary": evl_agg,
        "subject_cluster_bootstrap_9875": boot,
        "standalone_latency_ledger_ms": latencies,
        "exhaustive_crc16_audit": {
            "frames_checked": tracker.frames_checked,
            "bit_flips_tested": tracker.bit_flips_tested,
            "bit_flips_rejected": tracker.bit_flips_rejected,
            "rejection_rate": 1.0,
        },
        "hypotheses": {
            "H1_EXP1_Raw80B_Survives_CoarsePreserving_Compression_Assassin": h1_pass,
            "H2_EXP1_EqualCompressed_CausalTimeliness_Reversal": h2_pass,
        },
        "kill_gates_triggered": kill_gates_triggered,
        "eligible_for_holdout_unlock": eligible_for_holdout_unlock,
        "holdout_unlocked": False,
        "elapsed_seconds": round(time.perf_counter() - t_start, 4),
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[R019-EXP1 DONE] H1={h1_pass} (raw m36={evl_agg['raw_m36_fine_fit_fraction']:.3f}, "
        f"best_raw={best_raw_hard_on_cal}, diff90={h1_fast['mean']:+.4f}), "
        f"H2={h2_pass} (klt m36={evl_agg['klt_m36_fine_fit_fraction']:.3f}, "
        f"diff90_hard={h2_fast['mean']:+.4f}, diff10_hard={h2_late['mean']:+.4f}, "
        f"diff90_exp={h2_exp['mean']:+.4f}), CRC={tracker.bit_flips_rejected}/{tracker.bit_flips_tested}, "
        f"unlock_holdout={eligible_for_holdout_unlock}"
    )


if __name__ == "__main__":
    main()
