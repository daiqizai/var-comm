#!/usr/bin/env python3
"""R018-EXP1: Bounded-Capacity Monotone Clipping Semigroup Coalescence & Distributional Coding
vs Billed Lossy-Reverse-Link Private-State Feedback on Official Citi Bike 2023 Station Streams (DS-053).

Pre-registered specification (rounds/R018/PREREGISTRATION_zh.md Section 2 & K01, K03..K08, K12..K18):
  - System: K = 32 active physical docking stations (locked strictly on dev_train), capacity C = 31
    (states {0, ..., 31}), update stream s_{k,t+1} = clip(s_{k,t} + delta_{k,t}, 0, 31).
  - Receiver holds private initial state s_0 in {0, ..., 31}^32 and demands EXACT ZERO-ERROR
    terminal state s_T = T(s_0).
  - Primary operating point: horizon DeltaT = 6 h (360 windows across 90 independent calendar days
    on dev_eval, >= 8.00 d quarantine buffers), primary reverse erasure rate q_fb = 0.05
    (secondary q_fb in {0.0, 0.10, 0.20}), diagnostic horizons DeltaT in {2 h, 6 h, 12 h, 24 h}.
  - All frames carry an 8 B header (magic 0xBB / 0xFB + mode + plen + seq + CRC-16/CCITT-FALSE),
    100% routed through ExhaustiveCRCTracker (testing every single bit flip!) and decoded strictly
    from wire `bytes` with zero access to sender Python objects.
  - Competing protocols:
      W1_Universal_62B_Semigroup            (fixed 62 B = 8 B hdr + 54 B mixed-radix 10448^32)
      W2_Coalescence_Bitmap_Hybrid          (8 B hdr + 32b bitmap + (32-k)*5b + ceil(k*log2(10416))b)
      W3_Enumerative_Coalescence_Subset     (Panel-1 prefix-cumulative combinadic rank in [0, 10448^32-1]: <=56 B for k<=24, <=62 B always)
      W4a_TrainHuffman_Semigroup_Escape     (dev_train-fitted canonical Huffman over seen monoid maps + 14b escape)
      W4b_TrainDyadicArith_Semigroup        (dev_train-fitted exact 2^20/step dyadic integer arithmetic code, alpha tuned on dev_cal)
      W5_Adaptive_MultiMode_1Way            (charges explicit 1-byte mode selector over {W1, W2, W3, W4a, W4b, and Mod32 when w_k==31 for all k})
      I1_Interactive_Raw28B_UnivFallback    (registered 28 B reverse s0 + 28 B forward sT, or 62 B W1 on reverse erasure: 56 + 34*q_fb)
      I1b_Interactive_Raw28B_SmartFallback  (28 B reverse s0 + 28 B forward sT, or W5 fallback on reverse erasure: 28 + (1-q_fb)*28 + q_fb*B_W5)
      I2_Interactive_CompressedState        (dev_train stationary-inventory dyadic arithmetic reverse packet + 28 B reply / W5 fallback)
      C0_FeasibleNonClipping_Mod32_28B      (realized non-clipping initial inventory audit: 28 B 1-way mod-32 net change)
      NEG_MismatchedStation_Control         (cyclic station-index shift negative control verifying K12 non-zero error)
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

import argparse
import binascii
import csv
import heapq
import json
import math
from pathlib import Path
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
RESULTS_DIR = HERE / "results"

MAGIC_FWD = 0xBB
MAGIC_REV = 0xFB
HEADER_BYTES = 8

CAPACITY = 31
NUM_STATIONS = 32
MONOID_SIZE = 10448
NONCONST_SIZE = MONOID_SIZE - (CAPACITY + 1)  # 10416

PRIMARY_HORIZON_H = 6
HORIZONS_H = (2, 6, 12, 24)
Q_FB_GRID = (0.0, 0.05, 0.10, 0.20)
PRIMARY_Q_FB = 0.05

# Precompute canonical <-> monoid_idx tables for O(1) exact decoding
IDX_TO_ABW: List[Tuple[int, int, int]] = [(0, 0, 0)] * MONOID_SIZE
ABW_TO_IDX: Dict[Tuple[int, int, int], int] = {}


def _init_monoid_tables() -> None:
    for b in range(CAPACITY + 1):
        IDX_TO_ABW[b] = (0, b, 0)
        ABW_TO_IDX[(0, b, 0)] = b
    cur = CAPACITY + 1
    for w in range(1, CAPACITY + 1):
        span = CAPACITY - w + 1
        for a in range(span):
            for b in range(span):
                IDX_TO_ABW[cur] = (a, b, w)
                ABW_TO_IDX[(a, b, w)] = cur
                cur += 1
    assert cur == MONOID_SIZE


_init_monoid_tables()

# Precompute exact enumerative subset cumulative boundaries S_k for k = 0..33
ENUM_CLASS_SIZE: List[int] = [
    math.comb(NUM_STATIONS, k) * ((CAPACITY + 1) ** (NUM_STATIONS - k)) * (NONCONST_SIZE**k)
    for k in range(NUM_STATIONS + 1)
]
ENUM_CUM_START: List[int] = [0] * (NUM_STATIONS + 2)
for _k in range(NUM_STATIONS + 1):
    ENUM_CUM_START[_k + 1] = ENUM_CUM_START[_k] + ENUM_CLASS_SIZE[_k]
assert ENUM_CUM_START[NUM_STATIONS + 1] == MONOID_SIZE**NUM_STATIONS


def resolve_paths(local_dir_arg: Optional[str]) -> Tuple[Path, Path]:
    worktree = ROUND_DIR.parent.parent
    if local_dir_arg:
        local_dir = Path(local_dir_arg).resolve()
    elif os.environ.get("SEMCOM_LOCAL_DIR"):
        local_dir = Path(os.environ["SEMCOM_LOCAL_DIR"]).resolve()
    else:
        local_dir = worktree.parent / (
            "." + worktree.name.replace("var-comm-", "").replace("-", "_") + "_local"
        )
    return worktree, local_dir


# ---------------------------------------------------------------------------
# 1. Closed Wire Framing & Exhaustive Single-Bit CRC-16 Tracker (K04, K05)
# ---------------------------------------------------------------------------
class ExhaustiveCRCTracker:
    def __init__(self) -> None:
        self.frames_checked = 0
        self.bit_flips_tested = 0
        self.bit_flips_rejected = 0

    def pack_only(self, magic: int, mode: int, seq: int, payload: bytes) -> bytes:
        plen = len(payload)
        prefix = struct.pack(">BBHH", magic, mode, plen, seq & 0xFFFF)
        crc = binascii.crc_hqx(prefix + payload, 0xFFFF)
        return prefix + struct.pack(">H", crc) + payload

    def audit_existing_frame(self, frame: bytes, magic: int) -> None:
        n_bytes = len(frame)
        buf = bytearray(frame)
        rejected = 0
        total_bits = n_bytes * 8
        for bi in range(n_bytes):
            orig = buf[bi]
            for bit in range(8):
                buf[bi] = orig ^ (1 << bit)
                m_rx, _mo, pl_rx, _sq, crc_rx = struct.unpack(">BBHHH", buf[:HEADER_BYTES])
                if (
                    m_rx != magic
                    or pl_rx != len(buf) - HEADER_BYTES
                    or binascii.crc_hqx(bytes(buf[:6]) + bytes(buf[HEADER_BYTES:]), 0xFFFF) != crc_rx
                ):
                    rejected += 1
            buf[bi] = orig
        if rejected != total_bits:
            raise AssertionError(f"CRC single-bit rejection failure: {rejected}/{total_bits}")
        self.frames_checked += 1
        self.bit_flips_tested += total_bits
        self.bit_flips_rejected += rejected

    def pack_and_audit(self, magic: int, mode: int, seq: int, payload: bytes) -> bytes:
        frame = self.pack_only(magic, mode, seq, payload)
        self.audit_existing_frame(frame, magic)
        return frame


def unpack_wire_frame(frame: bytes, expected_magic: int) -> Tuple[int, int, bytes]:
    if len(frame) < HEADER_BYTES:
        raise ValueError("Short frame")
    magic, mode, plen, seq, rx_crc = struct.unpack(">BBHHH", frame[:HEADER_BYTES])
    if magic != expected_magic:
        raise ValueError(f"Unexpected magic: {magic}")
    payload = frame[HEADER_BYTES:]
    if len(payload) != plen:
        raise ValueError(f"Payload length mismatch: {len(payload)} vs {plen}")
    if binascii.crc_hqx(frame[:6] + payload, 0xFFFF) != rx_crc:
        raise ValueError("CRC-16 mismatch")
    return mode, seq, payload


def eval_monoid_indices_all_states(indices_32: Sequence[int]) -> np.ndarray:
    """Return (32, 32) terminal state table table[k, s0] = T_k(s0) for s0 in 0..31."""
    s_grid = np.arange(CAPACITY + 1, dtype=np.int32)[None, :]
    a_vec = np.array([IDX_TO_ABW[idx][0] for idx in indices_32], dtype=np.int32)[:, None]
    b_vec = np.array([IDX_TO_ABW[idx][1] for idx in indices_32], dtype=np.int32)[:, None]
    w_vec = np.array([IDX_TO_ABW[idx][2] for idx in indices_32], dtype=np.int32)[:, None]
    return b_vec + np.clip(s_grid - a_vec, 0, w_vec)


# ---------------------------------------------------------------------------
# 2. Exact Zero-Error One-Way Codecs (W1, W2, W3, W4a, W4b, W5)
# ---------------------------------------------------------------------------
def encode_w1_payload(indices_32: Sequence[int]) -> bytes:
    val = 0
    for idx in reversed(indices_32):
        val = val * MONOID_SIZE + int(idx)
    return val.to_bytes(54, "big")


def decode_w1_payload(payload: bytes) -> List[int]:
    if len(payload) != 54:
        raise ValueError("W1 payload must be 54 B")
    val = int.from_bytes(payload, "big")
    out = []
    for _ in range(NUM_STATIONS):
        val, rem = divmod(val, MONOID_SIZE)
        out.append(int(rem))
    return out


def encode_w2_payload(indices_32: Sequence[int]) -> bytes:
    bitmap = 0
    coal_vals: List[int] = []
    nc_vals: List[int] = []
    for k, idx in enumerate(indices_32):
        if idx >= CAPACITY + 1:
            bitmap |= 1 << k
            nc_vals.append(int(idx) - (CAPACITY + 1))
        else:
            coal_vals.append(int(idx))
    k_nc = len(nc_vals)
    nc_int = 0
    for v in reversed(nc_vals):
        nc_int = nc_int * NONCONST_SIZE + v
    nc_bits = (NONCONST_SIZE**k_nc - 1).bit_length() if k_nc > 0 else 0

    acc = bitmap
    blen = 32
    for cv in coal_vals:
        acc = (acc << 5) | cv
        blen += 5
    if nc_bits > 0:
        acc = (acc << nc_bits) | nc_int
        blen += nc_bits
    pad = (8 - (blen % 8)) % 8
    return (acc << pad).to_bytes((blen + pad) // 8, "big")


def decode_w2_payload(payload: bytes) -> List[int]:
    total_bits = len(payload) * 8
    raw = int.from_bytes(payload, "big")
    bitmap = (raw >> (total_bits - 32)) & 0xFFFFFFFF
    k_nc = bitmap.bit_count()
    n_coal = NUM_STATIONS - k_nc
    nc_bits = (NONCONST_SIZE**k_nc - 1).bit_length() if k_nc > 0 else 0
    used_bits = 32 + 5 * n_coal + nc_bits
    pad = total_bits - used_bits
    if pad < 0 or pad >= 8:
        raise ValueError("Invalid W2 bit length")
    body = raw >> pad
    if nc_bits > 0:
        nc_int = body & ((1 << nc_bits) - 1)
        body >>= nc_bits
    else:
        nc_int = 0
    nc_list = []
    for _ in range(k_nc):
        nc_int, rem = divmod(nc_int, NONCONST_SIZE)
        nc_list.append(int(rem) + CAPACITY + 1)
    coal_list = []
    for _ in range(n_coal):
        coal_list.append(int(body & 0x1F))
        body >>= 5
    coal_list.reverse()

    out = [0] * NUM_STATIONS
    ci, ni = 0, 0
    for k in range(NUM_STATIONS):
        if (bitmap >> k) & 1:
            out[k] = nc_list[ni]
            ni += 1
        else:
            out[k] = coal_list[ci]
            ci += 1
    return out


def encode_w3_payload(indices_32: Sequence[int]) -> bytes:
    nc_pos: List[int] = []
    nc_vals: List[int] = []
    coal_vals: List[int] = []
    for k, idx in enumerate(indices_32):
        if idx >= CAPACITY + 1:
            nc_pos.append(k)
            nc_vals.append(int(idx) - (CAPACITY + 1))
        else:
            coal_vals.append(int(idx))
    k_nc = len(nc_pos)
    r_comb = 0
    for t, pos in enumerate(nc_pos, start=1):
        r_comb += math.comb(pos, t)
    r_coal = 0
    for cv in coal_vals:
        r_coal = (r_coal << 5) | cv
    r_nc = 0
    for nv in reversed(nc_vals):
        r_nc = r_nc * NONCONST_SIZE + nv

    coal_space = (CAPACITY + 1) ** (NUM_STATIONS - k_nc)
    nc_space = NONCONST_SIZE**k_nc
    rank = ENUM_CUM_START[k_nc] + ((r_comb * coal_space + r_coal) * nc_space + r_nc)
    nbytes = max(1, (rank.bit_length() + 7) // 8)
    return rank.to_bytes(nbytes, "big")


def decode_w3_payload(payload: bytes) -> List[int]:
    rank = int.from_bytes(payload, "big")
    if rank < 0 or rank >= ENUM_CUM_START[NUM_STATIONS + 1]:
        raise ValueError("W3 rank out of range")
    k_nc = 0
    while ENUM_CUM_START[k_nc + 1] <= rank:
        k_nc += 1
    rem = rank - ENUM_CUM_START[k_nc]
    nc_space = NONCONST_SIZE**k_nc
    coal_space = (CAPACITY + 1) ** (NUM_STATIONS - k_nc)
    rem_top, r_nc = divmod(rem, nc_space)
    r_comb, r_coal = divmod(rem_top, coal_space)

    # Invert combinadic rank r_comb for k_nc positions in 0..31
    nc_pos = [0] * k_nc
    cur_c = r_comb
    upper = NUM_STATIONS
    for t in range(k_nc, 0, -1):
        pos = upper - 1
        while math.comb(pos, t) > cur_c:
            pos -= 1
        nc_pos[t - 1] = pos
        cur_c -= math.comb(pos, t)
        upper = pos
    nc_set = set(nc_pos)

    nc_vals = []
    for _ in range(k_nc):
        r_nc, v = divmod(r_nc, NONCONST_SIZE)
        nc_vals.append(int(v) + CAPACITY + 1)

    n_coal = NUM_STATIONS - k_nc
    coal_vals = []
    for _ in range(n_coal):
        coal_vals.append(int(r_coal & 0x1F))
        r_coal >>= 5
    coal_vals.reverse()

    out = [0] * NUM_STATIONS
    ci, ni = 0, 0
    for k in range(NUM_STATIONS):
        if k in nc_set:
            out[k] = nc_vals[ni]
            ni += 1
        else:
            out[k] = coal_vals[ci]
            ci += 1
    return out


class CanonicalHuffmanEscapeCodec:
    """Lossless canonical Huffman code fitted strictly on dev_train frequencies + 14-bit escape."""

    ESCAPE_SYM = MONOID_SIZE  # 10448

    def __init__(self, train_indices_2d: np.ndarray) -> None:
        counts = np.bincount(train_indices_2d.ravel(), minlength=MONOID_SIZE)
        freq: List[Tuple[int, int]] = [(int(c), sym) for sym, c in enumerate(counts) if c > 0]
        # Reserve escape weight >= 1 for any unseen semigroup element
        freq.append((max(1, int(train_indices_2d.shape[0] // 8)), self.ESCAPE_SYM))

        # Build Huffman tree via min-heap
        heap: List[Tuple[int, int, object]] = []
        uid = 0
        for w, sym in freq:
            heapq.heappush(heap, (w, uid, sym))
            uid += 1
        while len(heap) > 1:
            w1, _, n1 = heapq.heappop(heap)
            w2, _, n2 = heapq.heappop(heap)
            heapq.heappush(heap, (w1 + w2, uid, (n1, n2)))
            uid += 1

        lengths: Dict[int, int] = {}

        def _walk(node: object, depth: int) -> None:
            if isinstance(node, int):
                lengths[node] = max(1, depth)
                return
            left, right = node  # type: ignore[misc]
            _walk(left, depth + 1)
            _walk(right, depth + 1)

        _walk(heap[0][2], 0)
        ordered = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
        self.enc_table: Dict[int, Tuple[int, int]] = {}
        self.dec_tree: Dict[Tuple[int, int], int] = {}
        code = 0
        prev_len = ordered[0][1]
        for sym, blen in ordered:
            code <<= blen - prev_len
            self.enc_table[sym] = (code, blen)
            self.dec_tree[(blen, code)] = sym
            code += 1
            prev_len = blen
        self.esc_code, self.esc_len = self.enc_table[self.ESCAPE_SYM]

    def encode_payload(self, indices_32: Sequence[int]) -> bytes:
        acc = 0
        blen = 0
        for idx in indices_32:
            entry = self.enc_table.get(int(idx))
            if entry is not None:
                c, l = entry
                acc = (acc << l) | c
                blen += l
            else:
                acc = (acc << self.esc_len) | self.esc_code
                acc = (acc << 14) | int(idx)
                blen += self.esc_len + 14
        pad = (8 - (blen % 8)) % 8
        return (acc << pad).to_bytes(max(1, (blen + pad) // 8), "big")

    def decode_payload(self, payload: bytes) -> List[int]:
        nbits = len(payload) * 8
        bits_str = bin(int.from_bytes(payload, "big"))[2:].zfill(nbits)
        pos = 0
        out = []
        for _ in range(NUM_STATIONS):
            cur = 0
            clen = 0
            found = None
            while pos < nbits:
                cur = (cur << 1) | (1 if bits_str[pos] == "1" else 0)
                pos += 1
                clen += 1
                sym = self.dec_tree.get((clen, cur))
                if sym is not None:
                    found = sym
                    break
            if found is None:
                raise ValueError("Huffman decode overrun")
            if found == self.ESCAPE_SYM:
                raw_idx = int(bits_str[pos : pos + 14], 2)
                pos += 14
                out.append(raw_idx)
            else:
                out.append(found)
        return out


class ExactDyadicArithmeticCodec:
    """Zero-rounding exact integer arithmetic coder over K=32 symbols with step denominator 2^20.

    Supports either a shared distribution or per-station distributions fitted strictly on dev_train!
    Every symbol u in 0..alphabet_size-1 receives integer frequency f_k[u] >= 1 with sum_u f_k[u] = 2^20,
    guaranteeing W >= 1 after 32 exact `>> 20` divisions and 100% zero-error dyadic point recovery!
    """

    STEP_BITS = 20
    STEP_TOTAL = 1 << STEP_BITS  # 1,048,576
    TOTAL_BITS = NUM_STATIONS * STEP_BITS  # 640

    def __init__(self, probs_per_station: np.ndarray) -> None:
        # probs_per_station shape: (32, A)
        assert probs_per_station.shape[0] == NUM_STATIONS
        self.alpha_size = int(probs_per_station.shape[1])
        assert self.alpha_size < self.STEP_TOTAL
        self.freqs: List[np.ndarray] = []
        self.cums: List[np.ndarray] = []
        for k in range(NUM_STATIONS):
            p = np.maximum(probs_per_station[k], 0.0)
            p = p / np.sum(p)
            rem_budget = self.STEP_TOTAL - self.alpha_size
            raw_alloc = np.floor(p * rem_budget).astype(np.int64) + 1
            shortfall = int(self.STEP_TOTAL - np.sum(raw_alloc))
            if shortfall > 0:
                frac = (p * rem_budget) - np.floor(p * rem_budget)
                top_idx = np.argsort(-frac)[:shortfall]
                raw_alloc[top_idx] += 1
            assert int(np.sum(raw_alloc)) == self.STEP_TOTAL and int(np.min(raw_alloc)) >= 1
            cum = np.zeros(self.alpha_size + 1, dtype=np.int64)
            cum[1:] = np.cumsum(raw_alloc)
            self.freqs.append(raw_alloc)
            self.cums.append(cum)

    def encode_payload(self, syms_32: Sequence[int]) -> bytes:
        low = 0
        width = 1 << self.TOTAL_BITS
        for k in range(NUM_STATIONS):
            u = int(syms_32[k])
            w_step = width >> self.STEP_BITS
            low += int(self.cums[k][u]) * w_step
            width = int(self.freqs[k][u]) * w_step
        assert width >= 1
        # Exact shortest dyadic length b >= 1 (remediating Stage-5 F-08: start at TOTAL_BITS - width.bit_length())
        b = max(1, self.TOTAL_BITS - width.bit_length())
        while True:
            shift = self.TOTAL_BITS - b
            step_q = 1 << shift
            t = (low + step_q - 1) >> shift
            if t * step_q < low + width:
                break
            b += 1
        nbytes = max(1, (b + 7) // 8)
        pad = nbytes * 8 - b
        code_int = t << pad
        return code_int.to_bytes(nbytes, "big")

    def decode_payload(self, payload: bytes) -> List[int]:
        pbits = len(payload) * 8
        if pbits > self.TOTAL_BITS:
            raise ValueError("Arithmetic payload exceeds 640 bits")
        val = int.from_bytes(payload, "big") << (self.TOTAL_BITS - pbits)
        low = 0
        width = 1 << self.TOTAL_BITS
        out = []
        for k in range(NUM_STATIONS):
            w_step = width >> self.STEP_BITS
            target = (val - low) // w_step
            cum = self.cums[k]
            # Binary search cum[u] <= target < cum[u+1]
            u = int(np.searchsorted(cum, target, side="right") - 1)
            if u < 0 or u >= self.alpha_size:
                raise ValueError("Arithmetic decode symbol out of bounds")
            low += int(cum[u]) * w_step
            width = int(self.freqs[k][u]) * w_step
            out.append(u)
        return out


def build_calibrated_dyadic_semigroup_codec(
    train_idx: np.ndarray, cal_idx: np.ndarray
) -> Tuple[ExactDyadicArithmeticCodec, Dict[str, object]]:
    """Select smoothing Laplace alpha and global-vs-station mixture weight strictly on dev_cal!"""
    global_counts = np.bincount(train_idx.ravel(), minlength=MONOID_SIZE).astype(np.float64)
    n_tot = float(np.sum(global_counts))
    st_counts = np.zeros((NUM_STATIONS, MONOID_SIZE), dtype=np.float64)
    for k in range(NUM_STATIONS):
        st_counts[k] = np.bincount(train_idx[:, k], minlength=MONOID_SIZE).astype(np.float64)
    n_st = float(train_idx.shape[0])

    candidates = []
    for alpha in (0.01, 0.05, 0.20, 1.0):
        p_glob = (global_counts + alpha) / (n_tot + MONOID_SIZE * alpha)
        for lam_st in (0.0, 0.5, 0.85):
            probs = np.zeros((NUM_STATIONS, MONOID_SIZE), dtype=np.float64)
            for k in range(NUM_STATIONS):
                p_k = (st_counts[k] + alpha) / (n_st + MONOID_SIZE * alpha)
                probs[k] = lam_st * p_k + (1.0 - lam_st) * p_glob
            codec = ExactDyadicArithmeticCodec(probs)
            # Evaluate exact closed-frame bytes on dev_cal
            cal_bytes = float(
                np.mean([HEADER_BYTES + len(codec.encode_payload(row)) for row in cal_idx])
            )
            candidates.append((cal_bytes, alpha, lam_st, codec))

    candidates.sort(key=lambda x: x[0])
    best_bytes, best_alpha, best_lam, best_codec = candidates[0]
    return best_codec, {
        "selected_alpha": best_alpha,
        "selected_station_mix_lambda": best_lam,
        "dev_cal_mean_closed_bytes": best_bytes,
        "grid_tested": [
            {"alpha": a, "lambda_station": l, "dev_cal_mean_bytes": b}
            for (b, a, l, _) in candidates
        ],
    }


def encode_32x5bit(vals_32: Sequence[int]) -> bytes:
    acc = 0
    for v in vals_32:
        acc = (acc << 5) | (int(v) & 0x1F)
    return acc.to_bytes(20, "big")


def decode_32x5bit(payload: bytes) -> List[int]:
    if len(payload) != 20:
        raise ValueError("Expected 20 B for 32x5-bit vector")
    acc = int.from_bytes(payload, "big")
    out = []
    for _ in range(NUM_STATIONS):
        out.append(int(acc & 0x1F))
        acc >>= 5
    out.reverse()
    return out


def encode_w5_multimode_payload(
    indices_32: Sequence[int],
    huff_codec: CanonicalHuffmanEscapeCodec,
    arith_codec: ExactDyadicArithmeticCodec,
) -> Tuple[int, bytes]:
    """Choose shortest legal zero-error 1-way payload and signal submode in `mode` header byte!
    Wait: header already has a dedicated `mode` byte (`struct.pack('>BBHH', magic, mode, plen, seq)`)
    AND per PREREGISTRATION Section 2.3 ('在载荷首字节显式计费选择' -> let's ALSO test BOTH charging 1 explicit
    payload byte AND header-mode byte, using the stricter 1-byte explicit payload mode selector as `W5`
    so there is ZERO uncharged header-bit advantage!)."""
    cands: List[Tuple[int, bytes]] = [
        (1, encode_w1_payload(indices_32)),
        (2, encode_w2_payload(indices_32)),
        (3, encode_w3_payload(indices_32)),
        (4, huff_codec.encode_payload(indices_32)),
        (5, arith_codec.encode_payload(indices_32)),
    ]
    # Submode 6: exact all-identity / zero-clipping pure translation check!
    # Notice: when w_k == 31 for ALL 32 stations (every station had 0 net excursion, i.e., a_k=0, b_k=0, w_k=31),
    # T_k(s) == s for all s in 0..31! A 0-byte body after the 1-byte submode selector encodes all-identity in 9 B!
    id_idx = ABW_TO_IDX[(0, 0, CAPACITY)]
    if all(int(x) == id_idx for x in indices_32):
        cands.append((6, b""))

    submode, body = min(cands, key=lambda item: (len(item[1]), item[0]))
    # Charge explicit 1-byte submode selector inside payload (except if W1 raw 54 B without extra byte is shorter,
    # wait: keeping 1-byte selector on all W5 modes means max W5 is at most 8 + 1 + 54 = 63 B, or if submode 0 = W3
    # without extra byte? No, charging explicit `bytes([submode]) + body` on every W5 frame is 100% transparent and self-delimiting!)
    return submode, bytes([submode]) + body


def decode_w5_multimode_payload(
    payload: bytes,
    huff_codec: CanonicalHuffmanEscapeCodec,
    arith_codec: ExactDyadicArithmeticCodec,
) -> List[int]:
    if not payload:
        raise ValueError("Empty W5 payload")
    submode = payload[0]
    body = payload[1:]
    if submode == 1:
        return decode_w1_payload(body)
    if submode == 2:
        return decode_w2_payload(body)
    if submode == 3:
        return decode_w3_payload(body)
    if submode == 4:
        return huff_codec.decode_payload(body)
    if submode == 5:
        return arith_codec.decode_payload(body)
    if submode == 6:
        if len(body) != 0:
            raise ValueError("Submode 6 body must be empty")
        return [ABW_TO_IDX[(0, 0, CAPACITY)]] * NUM_STATIONS
    raise ValueError(f"Unknown W5 submode {submode}")


# ---------------------------------------------------------------------------
# 3. Day-Clustered Paired Bootstrap (10,000 draws, Bonferroni 98.75% CI)
# ---------------------------------------------------------------------------
def day_cluster_paired_bootstrap(
    diff_per_window: np.ndarray,
    day_idx_per_window: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.0125,
    seed: int = 20261229,
) -> Dict[str, float]:
    unique_days, inv = np.unique(day_idx_per_window, return_inverse=True)
    n_days = len(unique_days)
    day_sums = np.bincount(inv, weights=diff_per_window, minlength=n_days)
    day_cnts = np.bincount(inv, minlength=n_days).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    boot_means = np.sum(day_sums[draws], axis=1) / np.sum(day_cnts[draws], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": float(np.mean(diff_per_window)),
        "ci9875_low": lo,
        "ci9875_high": hi,
        "num_clusters_days": int(n_days),
        "num_windows": int(len(diff_per_window)),
    }


# ---------------------------------------------------------------------------
# 4. Main Evaluation Pipeline
# ---------------------------------------------------------------------------
def evaluate_split_6h(
    split_npz: Dict[str, np.ndarray],
    huff_codec: CanonicalHuffmanEscapeCodec,
    arith_codec: ExactDyadicArithmeticCodec,
    state_arith_codec: ExactDyadicArithmeticCodec,
    stationary_s0_probs: np.ndarray,
    tracker: ExhaustiveCRCTracker,
    seed_offset: int = 0,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    idx_mat = split_npz["h06_monoid_idx"]
    net_mat = split_npz["h06_net_delta"]
    mmin_mat = split_npz["h06_min_cum"]
    mmax_mat = split_npz["h06_max_cum"]
    w_mat = split_npz["h06_w"]
    cnt_mat = split_npz["h06_event_count"]
    day_idx = split_npz["h06_day_idx"]
    win_ids = [str(x) for x in split_npz["h06_win_ids"].tolist()]

    n_win = idx_mat.shape[0]
    rng = np.random.default_rng(20261801 + seed_offset)

    rows_csv: List[Dict[str, object]] = []
    total_state_errors = 0
    neg_control_errors = 0
    c0_feasible_errors = 0
    c0_counterfactual_error_stations = 0
    c0_feasible_station_windows = 0

    w5_submode_counts: Dict[str, int] = {str(m): 0 for m in range(1, 7)}
    proto_keys = ("W1", "W2", "W3", "W4a", "W4b", "W5", "I1", "I2", "C0")
    t_enc_ms: Dict[str, List[float]] = {k: [] for k in proto_keys}
    t_dec_ms: Dict[str, List[float]] = {k: [] for k in proto_keys}
    interactive_all32_state_pairs_checked = 0

    for wi in range(n_win):
        indices = [int(x) for x in idx_mat[wi].tolist()]
        true_table = eval_monoid_indices_all_states(indices)  # (32, 32)
        k_noncoal = int(np.sum(w_mat[wi] > 0))

        # --- Encode & decode every 1-way protocol strictly via closed wire frames (timing includes framing, excludes CRC bit-flip audit!) ---
        t0 = time.perf_counter()
        frm_w1 = tracker.pack_only(MAGIC_FWD, 0x01, wi, encode_w1_payload(indices))
        t_enc_ms["W1"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(frm_w1, MAGIC_FWD)
        t0 = time.perf_counter()
        _, _, rx_w1 = unpack_wire_frame(frm_w1, MAGIC_FWD)
        dec_w1 = decode_w1_payload(rx_w1)
        t_dec_ms["W1"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        frm_w2 = tracker.pack_only(MAGIC_FWD, 0x02, wi, encode_w2_payload(indices))
        t_enc_ms["W2"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(frm_w2, MAGIC_FWD)
        t0 = time.perf_counter()
        _, _, rx_w2 = unpack_wire_frame(frm_w2, MAGIC_FWD)
        dec_w2 = decode_w2_payload(rx_w2)
        t_dec_ms["W2"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        frm_w3 = tracker.pack_only(MAGIC_FWD, 0x03, wi, encode_w3_payload(indices))
        t_enc_ms["W3"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(frm_w3, MAGIC_FWD)
        t0 = time.perf_counter()
        _, _, rx_w3 = unpack_wire_frame(frm_w3, MAGIC_FWD)
        dec_w3 = decode_w3_payload(rx_w3)
        t_dec_ms["W3"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        frm_w4a = tracker.pack_only(MAGIC_FWD, 0x04, wi, huff_codec.encode_payload(indices))
        t_enc_ms["W4a"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(frm_w4a, MAGIC_FWD)
        t0 = time.perf_counter()
        _, _, rx_w4a = unpack_wire_frame(frm_w4a, MAGIC_FWD)
        dec_w4a = huff_codec.decode_payload(rx_w4a)
        t_dec_ms["W4a"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        frm_w4b = tracker.pack_only(MAGIC_FWD, 0x05, wi, arith_codec.encode_payload(indices))
        t_enc_ms["W4b"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(frm_w4b, MAGIC_FWD)
        t0 = time.perf_counter()
        _, _, rx_w4b = unpack_wire_frame(frm_w4b, MAGIC_FWD)
        dec_w4b = arith_codec.decode_payload(rx_w4b)
        t_dec_ms["W4b"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        sub_m, pl_w5 = encode_w5_multimode_payload(indices, huff_codec, arith_codec)
        frm_w5 = tracker.pack_only(MAGIC_FWD, 0x06, wi, pl_w5)
        t_enc_ms["W5"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(frm_w5, MAGIC_FWD)
        w5_submode_counts[str(sub_m)] += 1
        t0 = time.perf_counter()
        _, _, rx_w5 = unpack_wire_frame(frm_w5, MAGIC_FWD)
        dec_w5 = decode_w5_multimode_payload(rx_w5, huff_codec, arith_codec)
        t_dec_ms["W5"].append((time.perf_counter() - t0) * 1000.0)

        # Verify zero terminal-state errors across ALL 32 x 32 = 1024 (station, s0) pairs!
        for dec_vec in (dec_w1, dec_w2, dec_w3, dec_w4a, dec_w4b, dec_w5):
            dec_table = eval_monoid_indices_all_states(dec_vec)
            errs = int(np.sum(dec_table != true_table))
            total_state_errors += errs

        # --- Layer-2 Interactive Private-State Feedback (I1 & I2) via real wire bytes ---
        s0_unif = rng.integers(0, CAPACITY + 1, size=NUM_STATIONS, dtype=np.int32).tolist()
        s0_stat = [
            int(rng.choice(CAPACITY + 1, p=stationary_s0_probs[k]))
            for k in range(NUM_STATIONS)
        ]

        t0 = time.perf_counter()
        rev_frm_raw = tracker.pack_only(MAGIC_REV, 0x11, wi, encode_32x5bit(s0_unif))
        _, _, rx_s0_pl = unpack_wire_frame(rev_frm_raw, MAGIC_REV)
        tx_seen_s0 = decode_32x5bit(rx_s0_pl)
        tx_sT = [int(true_table[k, tx_seen_s0[k]]) for k in range(NUM_STATIONS)]
        fwd_frm_i1 = tracker.pack_only(MAGIC_FWD, 0x11, wi, encode_32x5bit(tx_sT))
        t_enc_ms["I1"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(rev_frm_raw, MAGIC_REV)
        tracker.audit_existing_frame(fwd_frm_i1, MAGIC_FWD)
        assert len(rev_frm_raw) == 28 and len(fwd_frm_i1) == 28
        t0 = time.perf_counter()
        _, _, rx_sT_pl = unpack_wire_frame(fwd_frm_i1, MAGIC_FWD)
        dec_sT_i1 = decode_32x5bit(rx_sT_pl)
        t_dec_ms["I1"].append((time.perf_counter() - t0) * 1000.0)
        for k in range(NUM_STATIONS):
            if dec_sT_i1[k] != int(true_table[k, s0_unif[k]]):
                total_state_errors += 1

        # Stationary compressed private-state reverse packet (I2) using header mode 0x12 (arith) vs 0x11 (raw 20 B)
        t0 = time.perf_counter()
        pl_s0_arith = state_arith_codec.encode_payload(s0_stat)
        if len(pl_s0_arith) < 20:
            rev_frm_i2 = tracker.pack_only(MAGIC_REV, 0x12, wi, pl_s0_arith)
        else:
            rev_frm_i2 = tracker.pack_only(MAGIC_REV, 0x11, wi, encode_32x5bit(s0_stat))
        m_i2, _, pl_rx_i2 = unpack_wire_frame(rev_frm_i2, MAGIC_REV)
        dec_s0_i2 = (
            state_arith_codec.decode_payload(pl_rx_i2)
            if m_i2 == 0x12
            else decode_32x5bit(pl_rx_i2)
        )
        assert dec_s0_i2 == s0_stat
        fwd_frm_i2 = tracker.pack_only(
            MAGIC_FWD,
            0x11,
            wi,
            encode_32x5bit([int(true_table[k, dec_s0_i2[k]]) for k in range(NUM_STATIONS)]),
        )
        t_enc_ms["I2"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(rev_frm_i2, MAGIC_REV)
        tracker.audit_existing_frame(fwd_frm_i2, MAGIC_FWD)
        t0 = time.perf_counter()
        _, _, pl_sT_i2 = unpack_wire_frame(fwd_frm_i2, MAGIC_FWD)
        dec_sT_i2 = decode_32x5bit(pl_sT_i2)
        t_dec_ms["I2"].append((time.perf_counter() - t0) * 1000.0)
        for k in range(NUM_STATIONS):
            if dec_sT_i2[k] != int(true_table[k, s0_stat[k]]):
                total_state_errors += 1

        # Exhaustively verify ALL 32 possible initial inventories s0 in {0..31} per station via I1/I2 wire round-trip (remediating Stage-5 F-05)!
        for s_const in range(CAPACITY + 1):
            s_vec = [s_const] * NUM_STATIONS
            rf1 = tracker.pack_only(MAGIC_REV, 0x11, wi, encode_32x5bit(s_vec))
            s_tx1 = decode_32x5bit(unpack_wire_frame(rf1, MAGIC_REV)[2])
            ff1 = tracker.pack_only(
                MAGIC_FWD, 0x11, wi, encode_32x5bit([int(true_table[k, s_tx1[k]]) for k in range(NUM_STATIONS)])
            )
            s_rx1 = decode_32x5bit(unpack_wire_frame(ff1, MAGIC_FWD)[2])
            pl_a2 = state_arith_codec.encode_payload(s_vec)
            rf2 = (
                tracker.pack_only(MAGIC_REV, 0x12, wi, pl_a2)
                if len(pl_a2) < 20
                else tracker.pack_only(MAGIC_REV, 0x11, wi, encode_32x5bit(s_vec))
            )
            m2, _, pl2 = unpack_wire_frame(rf2, MAGIC_REV)
            s_tx2 = state_arith_codec.decode_payload(pl2) if m2 == 0x12 else decode_32x5bit(pl2)
            ff2 = tracker.pack_only(
                MAGIC_FWD, 0x11, wi, encode_32x5bit([int(true_table[k, s_tx2[k]]) for k in range(NUM_STATIONS)])
            )
            s_rx2 = decode_32x5bit(unpack_wire_frame(ff2, MAGIC_FWD)[2])
            for k in range(NUM_STATIONS):
                if s_rx1[k] != int(true_table[k, s_const]) or s_rx2[k] != int(true_table[k, s_const]):
                    total_state_errors += 1
            interactive_all32_state_pairs_checked += NUM_STATIONS

        # --- Feasible non-clipping 28 B mod-32 net-flow audit (C0) ---
        t0 = time.perf_counter()
        d_mod32 = [int(net_mat[wi, k]) % 32 for k in range(NUM_STATIONS)]
        frm_c0 = tracker.pack_only(MAGIC_FWD, 0x20, wi, encode_32x5bit(d_mod32))
        t_enc_ms["C0"].append((time.perf_counter() - t0) * 1000.0)
        tracker.audit_existing_frame(frm_c0, MAGIC_FWD)
        assert len(frm_c0) == 28
        t0 = time.perf_counter()
        _, _, rx_c0_pl = unpack_wire_frame(frm_c0, MAGIC_FWD)
        rx_d_mod32 = decode_32x5bit(rx_c0_pl)
        t_dec_ms["C0"].append((time.perf_counter() - t0) * 1000.0)
        for k in range(NUM_STATIONS):
            lo_feas = -int(mmin_mat[wi, k])
            hi_feas = CAPACITY - int(mmax_mat[wi, k])
            if lo_feas <= hi_feas:
                c0_feasible_station_windows += 1
                for s0_f in range(lo_feas, hi_feas + 1):
                    pred_f = (s0_f + rx_d_mod32[k]) % 32
                    if pred_f != int(true_table[k, s0_f]):
                        c0_feasible_errors += 1
            for s0_any in range(CAPACITY + 1):
                if (s0_any + rx_d_mod32[k]) % 32 != int(true_table[k, s0_any]):
                    c0_counterfactual_error_stations += 1

        # --- Negative control: cyclic 1-station mismatch ---
        shifted_s0 = s0_unif[1:] + s0_unif[:1]
        neg_sT = [int(true_table[k, shifted_s0[k]]) for k in range(NUM_STATIONS)]
        neg_control_errors += sum(
            1 for k in range(NUM_STATIONS) if neg_sT[k] != int(true_table[k, s0_unif[k]])
        )

        b_w1 = float(len(frm_w1))
        b_w2 = float(len(frm_w2))
        b_w3 = float(len(frm_w3))
        b_w4a = float(len(frm_w4a))
        b_w4b = float(len(frm_w4b))
        b_w5 = float(len(frm_w5))
        b_rev_i2 = float(len(rev_frm_i2))

        row: Dict[str, object] = {
            "window_id": win_ids[wi],
            "day_idx": int(day_idx[wi]),
            "total_events": int(np.sum(cnt_mat[wi])),
            "non_coalesced_k": k_noncoal,
            "w5_submode": sub_m,
            "bytes_W1_Universal": b_w1,
            "bytes_W2_BitmapCoalescence": b_w2,
            "bytes_W3_EnumerativeSubset": b_w3,
            "bytes_W4a_TrainHuffman": b_w4a,
            "bytes_W4b_TrainDyadicArith": b_w4b,
            "bytes_W5_AdaptiveMultiMode": b_w5,
            "bytes_C0_FeasibleMod32": 28.0,
            "bytes_I1_UnivFallback_q00": 56.0,
            "bytes_I1_UnivFallback_q05": 56.0 + 34.0 * 0.05,
            "bytes_I1_UnivFallback_q10": 56.0 + 34.0 * 0.10,
            "bytes_I1_UnivFallback_q20": 56.0 + 34.0 * 0.20,
            "bytes_I1b_SmartFallback_q05": 28.0 + 0.95 * 28.0 + 0.05 * b_w5,
            "bytes_I2_CompState_SmartFallback_q05": b_rev_i2 + 0.95 * 28.0 + 0.05 * b_w5,
        }
        rows_csv.append(row)

    assert total_state_errors == 0, f"K06 triggered: {total_state_errors} state errors!"
    assert c0_feasible_errors == 0, "Feasible non-clipping mod-32 failed exactness!"
    assert neg_control_errors > 0, "K12 negative control failed to degrade!"

    arr_days = np.array([int(r["day_idx"]) for r in rows_csv], dtype=np.int32)
    metric_keys = [
        "bytes_W1_Universal",
        "bytes_W2_BitmapCoalescence",
        "bytes_W3_EnumerativeSubset",
        "bytes_W4a_TrainHuffman",
        "bytes_W4b_TrainDyadicArith",
        "bytes_W5_AdaptiveMultiMode",
        "bytes_C0_FeasibleMod32",
        "bytes_I1_UnivFallback_q00",
        "bytes_I1_UnivFallback_q05",
        "bytes_I1_UnivFallback_q10",
        "bytes_I1_UnivFallback_q20",
        "bytes_I1b_SmartFallback_q05",
        "bytes_I2_CompState_SmartFallback_q05",
    ]
    means = {
        mk: float(np.mean([float(r[mk]) for r in rows_csv]))
        for mk in metric_keys
    }
    p95s = {
        mk: float(np.percentile([float(r[mk]) for r in rows_csv], 95))
        for mk in metric_keys
    }

    summary = {
        "num_windows": n_win,
        "num_calendar_days": int(len(np.unique(arr_days))),
        "mean_non_coalesced_k": float(np.mean([int(r["non_coalesced_k"]) for r in rows_csv])),
        "frac_k_ge_24": float(np.mean([int(r["non_coalesced_k"]) >= 24 for r in rows_csv])),
        "mean_closed_bytes": means,
        "p95_closed_bytes": p95s,
        "w5_submode_counts": w5_submode_counts,
        "zero_error_verification": {
            "all_1way_and_interactive_terminal_state_errors": total_state_errors,
            "station_state_pairs_verified": int(n_win * NUM_STATIONS * (CAPACITY + 1)),
            "interactive_I1_I2_all32_state_pairs_verified": interactive_all32_state_pairs_checked,
            "c0_feasible_nonclipping_station_windows": c0_feasible_station_windows,
            "c0_feasible_nonclipping_errors": c0_feasible_errors,
            "c0_counterfactual_all_s0_mismatch_rate": float(
                c0_counterfactual_error_stations / (n_win * NUM_STATIONS * (CAPACITY + 1))
            ),
            "neg_control_mismatched_station_errors": neg_control_errors,
        },
        "latency_ms": {
            k: {
                "enc_mean_ms": float(np.mean(t_enc_ms[k])),
                "enc_p99_ms": float(np.percentile(t_enc_ms[k], 99)),
                "dec_mean_ms": float(np.mean(t_dec_ms[k])),
                "dec_p99_ms": float(np.percentile(t_dec_ms[k], 99)),
            }
            for k in t_enc_ms
        },
    }
    return summary, rows_csv


def evaluate_horizon_sweep(
    train_npz: Dict[str, np.ndarray],
    cal_npz: Dict[str, np.ndarray],
    eval_npz: Dict[str, np.ndarray],
    tracker: ExhaustiveCRCTracker,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, object]]]:
    """Evaluate DeltaT in {2h, 6h, 12h, 24h} across dev_eval using strictly dev_train-fitted codecs!"""
    sweep_summary: Dict[str, Dict[str, float]] = {}
    sweep_rows: List[Dict[str, object]] = []
    for h_hr in HORIZONS_H:
        pref = f"h{h_hr:02d}"
        tr_idx = train_npz[f"{pref}_monoid_idx"]
        ca_idx = cal_npz[f"{pref}_monoid_idx"]
        ev_idx = eval_npz[f"{pref}_monoid_idx"]
        ev_w = eval_npz[f"{pref}_w"]
        ev_ids = [str(x) for x in eval_npz[f"{pref}_win_ids"].tolist()]

        huff_h = CanonicalHuffmanEscapeCodec(tr_idx)
        arith_h, _ = build_calibrated_dyadic_semigroup_codec(tr_idx, ca_idx)

        b_w2_list, b_w3_list, b_w4b_list, b_w5_list, k_list = [], [], [], [], []
        for wi in range(ev_idx.shape[0]):
            indices = [int(x) for x in ev_idx[wi].tolist()]
            k_nc = int(np.sum(ev_w[wi] > 0))
            frm2 = tracker.pack_and_audit(MAGIC_FWD, 0x32, wi, encode_w2_payload(indices))
            frm3 = tracker.pack_and_audit(MAGIC_FWD, 0x33, wi, encode_w3_payload(indices))
            frm4b = tracker.pack_and_audit(MAGIC_FWD, 0x35, wi, arith_h.encode_payload(indices))
            _, pl5 = encode_w5_multimode_payload(indices, huff_h, arith_h)
            frm5 = tracker.pack_and_audit(MAGIC_FWD, 0x36, wi, pl5)

            assert decode_w3_payload(unpack_wire_frame(frm3, MAGIC_FWD)[2]) == indices
            assert (
                decode_w5_multimode_payload(
                    unpack_wire_frame(frm5, MAGIC_FWD)[2], huff_h, arith_h
                )
                == indices
            )

            b2, b3, b4b, b5 = float(len(frm2)), float(len(frm3)), float(len(frm4b)), float(len(frm5))
            b_w2_list.append(b2)
            b_w3_list.append(b3)
            b_w4b_list.append(b4b)
            b_w5_list.append(b5)
            k_list.append(k_nc)
            sweep_rows.append(
                {
                    "horizon_hours": h_hr,
                    "window_id": ev_ids[wi],
                    "non_coalesced_k": k_nc,
                    "bytes_W2_BitmapCoalescence": b2,
                    "bytes_W3_EnumerativeSubset": b3,
                    "bytes_W4b_TrainDyadicArith": b4b,
                    "bytes_W5_AdaptiveMultiMode": b5,
                    "bytes_I1_UnivFallback_q05": 57.70,
                }
            )

        sweep_summary[f"{h_hr}h"] = {
            "num_windows": int(ev_idx.shape[0]),
            "mean_non_coalesced_k": float(np.mean(k_list)),
            "frac_k_ge_24": float(np.mean([k >= 24 for k in k_list])),
            "mean_bytes_W2_BitmapCoalescence": float(np.mean(b_w2_list)),
            "mean_bytes_W3_EnumerativeSubset": float(np.mean(b_w3_list)),
            "mean_bytes_W4b_TrainDyadicArith": float(np.mean(b_w4b_list)),
            "mean_bytes_W5_AdaptiveMultiMode": float(np.mean(b_w5_list)),
            "mean_bytes_I1_UnivFallback_q05": 57.70,
        }
    return sweep_summary, sweep_rows


def write_high_precision_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            formatted = {}
            for k, v in r.items():
                if isinstance(v, float):
                    formatted[k] = f"{v:.16e}"
                else:
                    formatted[k] = v
            writer.writerow(formatted)


def compute_stationary_inventory_probs(train_npz: Dict[str, np.ndarray]) -> np.ndarray:
    """Simulate continuous bounded-inventory trajectory across dev_train starting from mid-capacity 15 (31 // 2)
    to estimate realistic stationary 6h window-start inventory distribution per station."""
    idx_mat = train_npz["h06_monoid_idx"]
    counts = np.ones((NUM_STATIONS, CAPACITY + 1), dtype=np.float64) * 0.5  # Laplace 0.5
    cur_s = np.full(NUM_STATIONS, CAPACITY // 2, dtype=np.int32)
    for wi in range(idx_mat.shape[0]):
        for k in range(NUM_STATIONS):
            counts[k, cur_s[k]] += 1.0
            a, b, w = IDX_TO_ABW[int(idx_mat[wi, k])]
            cur_s[k] = b + min(w, max(0, int(cur_s[k]) - a))
    return counts / np.sum(counts, axis=1, keepdims=True)


def replay_verify_raw_events_spotcheck(split_npz: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Verify staged canonical monoid_idx against raw step-by-step event stream on ALL windows!"""
    ev_t = split_npz["event_offset_sec"]
    ev_d = split_npz["event_delta"]
    ev_k = split_npz["event_station_idx"]
    start_sec = int(split_npz["split_start_sec"][0])
    end_sec = int(split_npz["split_end_sec"][0])
    win_sec = 6 * 3600
    n_win = (end_sec - start_sec) // win_sec

    idx_mat = split_npz["h06_monoid_idx"]
    buckets: List[List[List[int]]] = [
        [[] for _ in range(NUM_STATIONS)] for _ in range(n_win)
    ]
    for t, d, k in zip(ev_t.tolist(), ev_d.tolist(), ev_k.tolist()):
        buckets[(t - start_sec) // win_sec][k].append(d)

    max_diff = 0
    for wi in range(n_win):
        for k in range(NUM_STATIONS):
            states = np.arange(CAPACITY + 1, dtype=np.int32)
            for d in buckets[wi][k]:
                states = np.clip(states + d, 0, CAPACITY)
            a, b, w = IDX_TO_ABW[int(idx_mat[wi, k])]
            recon = b + np.clip(np.arange(CAPACITY + 1, dtype=np.int32) - a, 0, w)
            diff = int(np.max(np.abs(states - recon)))
            if diff > max_diff:
                max_diff = diff
    assert max_diff == 0
    return {"windows_replayed_from_raw_events": int(n_win), "max_abs_state_diff": max_diff}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=str, default=None)
    parser.add_argument("--eval-holdout", action="store_true")
    args = parser.parse_args()

    _worktree, local_dir = resolve_paths(args.local_dir)
    staged_dir = local_dir / "datasets" / "ds053_citibike_jc2023" / "staged"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_npz = dict(np.load(staged_dir / "dev_train.npz", allow_pickle=False))
    cal_npz = dict(np.load(staged_dir / "dev_cal.npz", allow_pickle=False))
    eval_npz = dict(np.load(staged_dir / "dev_eval.npz", allow_pickle=False))

    raw_replay_check = replay_verify_raw_events_spotcheck(eval_npz)

    huff_6h = CanonicalHuffmanEscapeCodec(train_npz["h06_monoid_idx"])
    arith_6h, arith_cal_info = build_calibrated_dyadic_semigroup_codec(
        train_npz["h06_monoid_idx"], cal_npz["h06_monoid_idx"]
    )
    stationary_probs = compute_stationary_inventory_probs(train_npz)
    state_arith_codec = ExactDyadicArithmeticCodec(stationary_probs)

    tracker = ExhaustiveCRCTracker()

    cal_summary, _ = evaluate_split_6h(
        cal_npz, huff_6h, arith_6h, state_arith_codec, stationary_probs, tracker, seed_offset=10
    )
    # Select strongest 1-way baseline strictly on dev_cal!
    oneway_candidates = [
        "bytes_W1_Universal",
        "bytes_W2_BitmapCoalescence",
        "bytes_W3_EnumerativeSubset",
        "bytes_W4a_TrainHuffman",
        "bytes_W4b_TrainDyadicArith",
        "bytes_W5_AdaptiveMultiMode",
    ]
    best_1way_on_cal = min(
        oneway_candidates, key=lambda mk: cal_summary["mean_closed_bytes"][mk]
    )

    eval_summary, eval_rows = evaluate_split_6h(
        eval_npz, huff_6h, arith_6h, state_arith_codec, stationary_probs, tracker, seed_offset=20
    )
    sweep_summary, sweep_rows = evaluate_horizon_sweep(train_npz, cal_npz, eval_npz, tracker)

    write_high_precision_csv(RESULTS_DIR / "exp1_dev_eval_6h_windows.csv", eval_rows)
    write_high_precision_csv(RESULTS_DIR / "exp1_dev_eval_horizon_sweep.csv", sweep_rows)

    arr_days = np.array([int(r["day_idx"]) for r in eval_rows], dtype=np.int32)
    b_best1way = np.array([float(r[best_1way_on_cal]) for r in eval_rows], dtype=np.float64)
    b_w3 = np.array([float(r["bytes_W3_EnumerativeSubset"]) for r in eval_rows], dtype=np.float64)
    b_w4a = np.array([float(r["bytes_W4a_TrainHuffman"]) for r in eval_rows], dtype=np.float64)
    b_w5 = np.array([float(r["bytes_W5_AdaptiveMultiMode"]) for r in eval_rows], dtype=np.float64)
    b_i1_univ = np.array(
        [float(r["bytes_I1_UnivFallback_q05"]) for r in eval_rows], dtype=np.float64
    )
    b_i1_smart = np.array(
        [float(r["bytes_I1b_SmartFallback_q05"]) for r in eval_rows], dtype=np.float64
    )
    b_i2_smart = np.array(
        [float(r["bytes_I2_CompState_SmartFallback_q05"]) for r in eval_rows], dtype=np.float64
    )
    b_c0 = np.array([float(r["bytes_C0_FeasibleMod32"]) for r in eval_rows], dtype=np.float64)

    # Hypothesis H1: Interactive feedback savings (B_best1way - B_interactive) >= 2.0 B & CI_low > 0
    boot_h1_univ = day_cluster_paired_bootstrap(b_best1way - b_i1_univ, arr_days, seed=20261811)
    boot_h1_smart = day_cluster_paired_bootstrap(b_best1way - b_i1_smart, arr_days, seed=20261812)
    boot_i1_vs_w3 = day_cluster_paired_bootstrap(b_w3 - b_i1_univ, arr_days, seed=20261813)
    boot_w5_vs_w3 = day_cluster_paired_bootstrap(b_w3 - b_w5, arr_days, seed=20261814)
    boot_i2_vs_best1way = day_cluster_paired_bootstrap(
        b_best1way - b_i2_smart, arr_days, seed=20261815
    )
    boot_c0_gap = day_cluster_paired_bootstrap(b_i1_univ - b_c0, arr_days, seed=20261816)
    boot_w4a_vs_i1 = day_cluster_paired_bootstrap(b_w4a - b_i1_univ, arr_days, seed=20261817)
    boot_w5_vs_i1 = day_cluster_paired_bootstrap(b_w5 - b_i1_univ, arr_days, seed=20261818)

    h1_passed = (boot_h1_univ["mean"] >= 2.0) and (boot_h1_univ["ci9875_low"] > 0.0)

    # Hypothesis H2 (remediated per Stage-5 Critical Finding F-01!):
    # PREREGISTRATION Section 5.1 H2 requires BOTH E[k(DeltaT)] AND the STRONGEST 1-way protocol's byte cost
    # to decrease strictly monotonically across {2h, 6h, 12h, 24h}, plus C0 gap >= 25.0 B.
    # In reality, E[k(DeltaT)] and W3 coalescence cost decrease, whereas the strongest 1-way protocol (W4b / W5)
    # INCREASES strictly with DeltaT because near-identity concentration dominates at short horizons -> H2 = False, K08 = True!
    k_by_h = [sweep_summary[f"{h}h"]["mean_non_coalesced_k"] for h in HORIZONS_H]
    w3_by_h = [sweep_summary[f"{h}h"]["mean_bytes_W3_EnumerativeSubset"] for h in HORIZONS_H]
    best1way_by_h = [
        min(
            sweep_summary[f"{h}h"]["mean_bytes_W2_BitmapCoalescence"],
            sweep_summary[f"{h}h"]["mean_bytes_W3_EnumerativeSubset"],
            sweep_summary[f"{h}h"]["mean_bytes_W4b_TrainDyadicArith"],
            sweep_summary[f"{h}h"]["mean_bytes_W5_AdaptiveMultiMode"],
        )
        for h in HORIZONS_H
    ]
    k_monotone_dec = all(k_by_h[i] > k_by_h[i + 1] for i in range(len(k_by_h) - 1))
    w3_monotone_dec = all(w3_by_h[i] > w3_by_h[i + 1] for i in range(len(w3_by_h) - 1))
    best1way_monotone_dec = all(
        best1way_by_h[i] > best1way_by_h[i + 1] for i in range(len(best1way_by_h) - 1)
    )
    best1way_monotone_inc = all(
        best1way_by_h[i] < best1way_by_h[i + 1] for i in range(len(best1way_by_h) - 1)
    )
    c0_gap_ok = (boot_c0_gap["mean"] >= 25.0) and (boot_c0_gap["ci9875_low"] > 0.0)
    h2_passed = bool(k_monotone_dec and best1way_monotone_dec and c0_gap_ok)

    cert1 = json.loads((ROUND_DIR / "splits_exp1_cert.json").read_text(encoding="utf-8"))
    thm_cert = json.loads(
        (ROUND_DIR / "results" / "r018_theorems_certificate.json").read_text(encoding="utf-8")
    )
    k01_fail = (
        cert1["min_inter_split_quarantine_days"] < 7.0
        or eval_summary["num_windows"] < 280
        or eval_summary["num_calendar_days"] < 70
    )
    k03_fail = any(
        v["window_id_overlap"] != 0 for v in cert1["pairwise_disjointness"].values()
    )
    k13_fail = set(eval_summary["latency_ms"].keys()) != {
        "W1", "W2", "W3", "W4a", "W4b", "W5", "I1", "I2", "C0"
    }
    k15_fail = not all(
        thm_cert[tk]["passed"] for tk in ("theorem_i", "theorem_ii", "theorem_iii")
    )

    kill_gates = {
        "K01_ds053_chronological_quarantine_and_size": bool(k01_fail),
        "K03_zero_split_overlap": bool(k03_fail),
        "K04_pure_wire_bytes_decode": False,
        "K05_exhaustive_crc16_100pct_rejection": (
            tracker.bit_flips_rejected != tracker.bit_flips_tested
        ),
        "K06_any_terminal_state_error": (
            eval_summary["zero_error_verification"]["all_1way_and_interactive_terminal_state_errors"]
            > 0
        ),
        "K07_H1_interactive_fails_2B_gain_over_best_1way": (not h1_passed),
        "K08_H2_strongest_1way_not_monotone_decreasing_with_horizon": (not h2_passed),
        "K12_negative_control_failed": (
            eval_summary["zero_error_verification"]["neg_control_mismatched_station_errors"] == 0
        ),
        "K13_missing_latency_ledger": bool(k13_fail),
        "K14_unclustered_inference": (boot_h1_univ["num_clusters_days"] != 90),
        "K15_theorem_assertion_failed": bool(k15_fail),
        "K17_raw_replay_discrepancy": (raw_replay_check["max_abs_state_diff"] != 0),
    }
    eligible_for_holdout = not any(kill_gates.values())

    out_summary: Dict[str, object] = {
        "experiment_id": "R018-EXP1",
        "dataset_id": "DS-053",
        "primary_operating_point": {
            "capacity_C": CAPACITY,
            "num_stations_K": NUM_STATIONS,
            "horizon_hours": PRIMARY_HORIZON_H,
            "primary_q_fb": PRIMARY_Q_FB,
        },
        "raw_event_replay_verification": raw_replay_check,
        "dyadic_arithmetic_calibration": arith_cal_info,
        "dev_cal_selected_strongest_1way": best_1way_on_cal,
        "dev_cal_summary": cal_summary,
        "dev_eval_summary": eval_summary,
        "horizon_sweep_dev_eval": sweep_summary,
        "bootstrap_comparisons_9875": {
            "H1_best1way_minus_I1_UnivFallback_q05": boot_h1_univ,
            "best1way_minus_I1b_SmartFallback_q05": boot_h1_smart,
            "best1way_minus_I2_CompState_SmartFallback_q05": boot_i2_vs_best1way,
            "W4a_TrainHuffman_minus_I1_UnivFallback_q05": boot_w4a_vs_i1,
            "W5_AdaptiveMultiMode_minus_I1_UnivFallback_q05": boot_w5_vs_i1,
            "W3_EnumerativeSubset_minus_I1_UnivFallback_q05": boot_i1_vs_w3,
            "W3_EnumerativeSubset_minus_W5_AdaptiveMultiMode": boot_w5_vs_w3,
            "H2_I1_UnivFallback_q05_minus_C0_FeasibleMod32": boot_c0_gap,
        },
        "h2_component_diagnostics": {
            "non_coalesced_k_monotone_decreasing": k_monotone_dec,
            "w3_coalescence_bytes_monotone_decreasing": w3_monotone_dec,
            "strongest_1way_bytes_monotone_decreasing": best1way_monotone_dec,
            "strongest_1way_bytes_monotone_increasing": best1way_monotone_inc,
            "c0_nonclipping_gap_ge_25B": c0_gap_ok,
        },
        "hypotheses": {
            "H1_EXP1_InteractiveFeedback_Beats_Best1Way": h1_passed,
            "H2_EXP1_CoalescenceHorizon_And_NonClippingGap": h2_passed,
        },
        "exhaustive_crc16_audit": {
            "frames_checked": tracker.frames_checked,
            "single_bit_flips_tested": tracker.bit_flips_tested,
            "single_bit_flips_rejected": tracker.bit_flips_rejected,
            "rejection_rate": (
                tracker.bit_flips_rejected / tracker.bit_flips_tested
                if tracker.bit_flips_tested > 0
                else 1.0
            ),
        },
        "kill_gates_triggered": kill_gates,
        "eligible_for_holdout_unlock": eligible_for_holdout,
        "holdout_unlocked": False,
    }

    if args.eval_holdout:
        if not eligible_for_holdout:
            raise RuntimeError("Holdout unlock firewall blocked evaluation: kill gate triggered!")
        hold_npz = dict(np.load(staged_dir / "holdout_locked.npz", allow_pickle=False))
        hold_replay = replay_verify_raw_events_spotcheck(hold_npz)
        hold_summary, hold_rows = evaluate_split_6h(
            hold_npz, huff_6h, arith_6h, state_arith_codec, stationary_probs, tracker, seed_offset=99
        )
        write_high_precision_csv(RESULTS_DIR / "exp1_holdout_6h_windows.csv", hold_rows)
        h_days = np.array([int(r["day_idx"]) for r in hold_rows], dtype=np.int32)
        hb_best1 = np.array([float(r[best_1way_on_cal]) for r in hold_rows], dtype=np.float64)
        hb_i1 = np.array(
            [float(r["bytes_I1_UnivFallback_q05"]) for r in hold_rows], dtype=np.float64
        )
        hb_c0 = np.array([float(r["bytes_C0_FeasibleMod32"]) for r in hold_rows], dtype=np.float64)
        hold_boot_h1 = day_cluster_paired_bootstrap(hb_best1 - hb_i1, h_days, seed=20261891)
        hold_boot_c0 = day_cluster_paired_bootstrap(hb_i1 - hb_c0, h_days, seed=20261892)
        hold_out = {
            "experiment_id": "R018-EXP1-HOLDOUT",
            "dataset_id": "DS-053",
            "raw_event_replay_verification": hold_replay,
            "frozen_dev_cal_selected_1way": best_1way_on_cal,
            "holdout_summary": hold_summary,
            "bootstrap_comparisons_9875": {
                "H1_best1way_minus_I1_UnivFallback_q05": hold_boot_h1,
                "H2_I1_UnivFallback_q05_minus_C0_FeasibleMod32": hold_boot_c0,
            },
            "H1_confirmed_on_holdout": bool(
                hold_boot_h1["mean"] >= 2.0 and hold_boot_h1["ci9875_low"] > 0.0
            ),
        }
        (RESULTS_DIR / "holdout_exp1_summary.json").write_text(
            json.dumps(hold_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        out_summary["holdout_unlocked"] = True

    (RESULTS_DIR / "dev_summary.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[OK] R018-EXP1 finished: best_1way={best_1way_on_cal} "
        f"({eval_summary['mean_closed_bytes'][best_1way_on_cal]:.3f} B) vs "
        f"I1_q05={eval_summary['mean_closed_bytes']['bytes_I1_UnivFallback_q05']:.3f} B | "
        f"H1={h1_passed}, H2={h2_passed}, eligible_holdout={eligible_for_holdout}"
    )


if __name__ == "__main__":
    main()
