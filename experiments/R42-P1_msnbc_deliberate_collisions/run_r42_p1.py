#!/usr/bin/env python3
"""
R42-P1 (Protocol R42-REV-B7-v1): Deliberate Feedback Collisions in Sparse History Retrieval
==========================================================================================
Single-process, single-thread CPU-only runner implementing Binding Pre-Registration G01-G08
and PASS/KILL gates P1-P9 with exact integer arithmetic, lexicographic tie-breaking,
sealed holdout isolation (blocked on P3 failure), and self-test witness verification.
"""

from __future__ import annotations

import os

# Enforce single computational thread BEFORE importing numpy/scipy/sklearn (G08)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import resource
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binom
from sklearn.ensemble import GradientBoostingClassifier

# ---------------------------------------------------------------------------
# Frozen constants (G02-G08)
# ---------------------------------------------------------------------------
EXPECTED_TOTAL_SEQS = 989_818
TRAIN_N = 24_000
VAL_N = 12_000
TEST_N = 12_000

SPLIT_SEED = 420701
TEST_DRAW_SEED = 420702
INTERACTIVE_INIT_BASE = 420800
VQ_INIT_BASE = 421000

N_STARTS = 16
N_SWEEPS = 6
DELTA_MIN = 1.0 / 56.0
DELTA_MIN_FRAC = Fraction(1, 56)
CPU_CAP_SECONDS = 600.0
RSS_CAP_GIB = 2.0

EXPECTED_CATEGORIES = {
    "frontpage",
    "news",
    "tech",
    "local",
    "opinion",
    "on-air",
    "misc",
    "weather",
    "msn-news",
    "health",
    "living",
    "business",
    "msn-sports",
    "sports",
    "summary",
    "bbs",
    "travel",
}

NAME_TO_GROUP = {
    "frontpage": 0,
    "summary": 0,
    "news": 1,
    "local": 1,
    "msn-news": 1,
    "tech": 2,
    "business": 2,
    "opinion": 3,
    "bbs": 3,
    "on-air": 4,
    "misc": 4,
    "weather": 5,
    "travel": 5,
    "health": 6,
    "living": 6,
    "sports": 7,
    "msn-sports": 7,
}

EXPECTED_HEADER_GROUP_IDS = {
    0: [1, 15],
    1: [2, 4, 9],
    2: [3, 12],
    3: [5, 16],
    4: [6, 7],
    5: [8, 17],
    6: [10, 11],
    7: [13, 14],
}

# 28 key pairs (i < j) in lexicographic order
PAIRS: list[tuple[int, int]] = [(i, j) for i in range(8) for j in range(i + 1, 8)]
PAIR_TO_IDX: dict[tuple[int, int], int] = {p: idx for idx, p in enumerate(PAIRS)}
PAIR_I = np.array([p[0] for p in PAIRS], dtype=np.int64)
PAIR_J = np.array([p[1] for p in PAIRS], dtype=np.int64)

# 1,792 source states: idx = p * 64 + a * 8 + b
STATE_P = np.repeat(np.arange(28, dtype=np.int64), 64)
STATE_I = PAIR_I[STATE_P]
STATE_J = PAIR_J[STATE_P]
STATE_A = np.tile(np.repeat(np.arange(8, dtype=np.int64), 8), 28)
STATE_B = np.tile(np.arange(8, dtype=np.int64), 28 * 8)

# Precompute all 16,384 complement-normalized feedback assignments in exact lexicographic order
# sig[0] = 0, sig[k] = 2*g0[k] + g1[k] for k=1..7, f_idx = sum_{k=1..7} sig[k] * 4^(7-k)
def _build_feedback_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f_ids = np.arange(16_384, dtype=np.int64)
    sigs = np.zeros((16_384, 8), dtype=np.uint8)
    for k in range(1, 8):
        shift = 2 * (7 - k)
        sigs[:, k] = (f_ids >> shift) & 3
    g0 = (sigs >> 1) & 1
    g1 = sigs & 1
    sep0 = (g0[:, PAIR_I] != g0[:, PAIR_J]).astype(np.uint8)
    sep1 = (g1[:, PAIR_I] != g1[:, PAIR_J]).astype(np.uint8)
    # case = 2*sep0 + sep1 in {0: neither, 1: p1 only, 2: p0 only, 3: both}
    case_mat = (sep0 << 1) | sep1
    return g0, g1, case_mat


FB_G0, FB_G1, FB_CASE_MAT = _build_feedback_tables()

# Single-partition table (128 normalized g with g[0]=0) for B2 (g0 == g1 == g)
def _build_single_fb_tables() -> tuple[np.ndarray, np.ndarray]:
    ids = np.arange(128, dtype=np.int64)
    g = np.zeros((128, 8), dtype=np.uint8)
    for k in range(1, 8):
        g[:, k] = (ids >> (7 - k)) & 1
    sep = (g[:, PAIR_I] != g[:, PAIR_J]).astype(np.uint8)
    return g, sep


SINGLE_G, SINGLE_SEP = _build_single_fb_tables()


def fb_to_idx(g0: np.ndarray, g1: np.ndarray) -> int:
    """Normalize g0, g1 so g0[0]=g1[0]=0 and return lexicographic index in 0..16383."""
    n0 = (g0 ^ g0[0]).astype(int)
    n1 = (g1 ^ g1[0]).astype(int)
    idx = 0
    for k in range(1, 8):
        idx = (idx << 2) | ((int(n0[k]) << 1) | int(n1[k]))
    return int(idx)


def gf8_mul(a: int, b: int) -> int:
    """Multiplication in GF(8) modulo x^3 + x + 1 (0b1011)."""
    res = 0
    for _ in range(3):
        if b & 1:
            res ^= a
        hi = a & 4
        a = (a << 1) & 7
        if hi:
            a ^= 3
        b >>= 1
    return res


def analytical_xor_decoder() -> np.ndarray:
    """d_s(q, m) = m ^ (s * q), shape (2, 8, 8)."""
    D = np.zeros((2, 8, 8), dtype=np.int64)
    for s in range(2):
        for q in range(8):
            for m in range(8):
                D[s, q, m] = m ^ (s * q)
    return D


def analytical_xor_fb() -> tuple[np.ndarray, np.ndarray]:
    """g_s(q) = bit_s(q)."""
    g0 = np.array([(q >> 0) & 1 for q in range(8)], dtype=np.uint8)
    g1 = np.array([(q >> 1) & 1 for q in range(8)], dtype=np.uint8)
    return g0, g1


def identity_decoder() -> np.ndarray:
    """d_s(q, m) = m, shape (2, 8, 8)."""
    D = np.zeros((2, 8, 8), dtype=np.int64)
    for s in range(2):
        for q in range(8):
            D[s, q, :] = np.arange(8, dtype=np.int64)
    return D


def make_interactive_init(r: int, unrestricted: bool) -> np.ndarray:
    """Exact G05.4 initializations: r=0 XOR, r=1 identity, r=2..15 Random(420800+r)."""
    if r == 0:
        return analytical_xor_decoder()
    if r == 1:
        return identity_decoder()
    rng = random.Random(INTERACTIVE_INIT_BASE + r)
    D = np.zeros((2, 8, 8), dtype=np.int64)
    # G05.4: For arbitrary-table families, alternate random unrestricted and permutation
    # by initialization parity after the two fixed starts (r even -> unrestricted, r odd -> perm).
    use_unrestricted = unrestricted and (r % 2 == 0)
    for s in range(2):
        for q in range(8):
            if use_unrestricted:
                D[s, q, :] = [rng.randrange(8) for _ in range(8)]
            else:
                row = list(range(8))
                rng.shuffle(row)
                D[s, q, :] = row
    return D


def make_vq_init(r: int, k_rows: int) -> np.ndarray:
    """Exact G06 VQ initializations: r=0 constant, r=1 GF(8) affine, r=2..15 Random(421000+r)."""
    C = np.zeros((k_rows, 8), dtype=np.int64)
    if r == 0:
        for c in range(k_rows):
            C[c, :] = c % 8
        return C
    if r == 1:
        n_slopes = k_rows // 8
        idx = 0
        for slope in range(n_slopes):
            for intercept in range(8):
                for q in range(8):
                    C[idx, q] = gf8_mul(slope, q) ^ intercept
                idx += 1
        return C
    rng = random.Random(VQ_INIT_BASE + r)
    for c in range(k_rows):
        for q in range(8):
            C[c, q] = rng.randrange(8)
    return C


# ---------------------------------------------------------------------------
# Exact integer interactive best-response & sweep primitives
# ---------------------------------------------------------------------------
def compute_profile_utilities(D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Given decoder D[2, 8, 8], compute for every state X (0..1791) and profile s (0..1):
      h[s, X]        in {0,1,2}: max_m (1[D[s,i,m]==a] + 1[D[s,j,m]==b])
      m_erased[s, X] in 0..7:    smallest m attaining h[s, X]
      r_sep[s, X]    in {0,1,2}: 1[exists m: D[s,i,m]==a] + 1[exists m: D[s,j,m]==b]
      m_i[s, X]      in 0..7:    smallest m with D[s,i,m]==a (else 0)
      m_j[s, X]      in 0..7:    smallest m with D[s,j,m]==b (else 0)
    Note: Exact 4*u_s(X) = h + r_sep if sep else 2*h (integer in 0..4!).
    """
    h = np.zeros((2, 1792), dtype=np.int64)
    m_erased = np.zeros((2, 1792), dtype=np.int64)
    r_sep = np.zeros((2, 1792), dtype=np.int64)
    m_i = np.zeros((2, 1792), dtype=np.int64)
    m_j = np.zeros((2, 1792), dtype=np.int64)

    for s in range(2):
        # hit_i[X, m] = (D[s, STATE_I[X], m] == STATE_A[X])
        hit_i = (D[s, STATE_I, :] == STATE_A[:, None]).astype(np.int64)
        hit_j = (D[s, STATE_J, :] == STATE_B[:, None]).astype(np.int64)
        joint = hit_i + hit_j  # (1792, 8)
        m_erased[s] = np.argmax(joint, axis=1)
        h[s] = joint[np.arange(1792), m_erased[s]]

        has_i = hit_i.any(axis=1).astype(np.int64)
        has_j = hit_j.any(axis=1).astype(np.int64)
        r_sep[s] = has_i + has_j
        m_i[s] = np.where(has_i > 0, np.argmax(hit_i, axis=1), 0)
        m_j[s] = np.where(has_j > 0, np.argmax(hit_j, axis=1), 0)

    return h, m_erased, r_sep, m_i, m_j


def select_profiles_and_score(
    counts: np.ndarray,
    D: np.ndarray,
    g0: np.ndarray,
    g1: np.ndarray,
    force_separation: bool = False,
    canonical_smaller_on_nonjoint: bool = False,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact integer score = sum_X counts[X] * (4 * u_{s*(X)}(X)) and optimal encoder actions.
    Tie-break on s: maximize 4*u_s(X); ties prefer separation; then smaller s (0 < 1).
    If force_separation=True: whenever sep0 != sep1, MUST pick the separating profile.
    If canonical_smaller_on_nonjoint=True (G05.1 Ref-XOR): when h_s < 2 on erased/colliding, use m_i[s, X].
    """
    h, m_erased, r_sep, m_i, m_j = compute_profile_utilities(D)
    if canonical_smaller_on_nonjoint:
        m_erased = np.where(h == 2, m_erased, m_i)

    sep0 = (g0[STATE_I] != g0[STATE_J]).astype(np.int64)
    sep1 = (g1[STATE_I] != g1[STATE_J]).astype(np.int64)

    u0 = h[0] + np.where(sep0 == 1, r_sep[0], h[0])  # exact 4 * u_0 in 0..4
    u1 = h[1] + np.where(sep1 == 1, r_sep[1], h[1])  # exact 4 * u_1 in 0..4

    # Tie-break: higher u, then sep, then s=0
    key0 = u0 * 4 + sep0 * 2 + 1
    key1 = u1 * 4 + sep1 * 2 + 0
    s_star = np.where(key1 > key0, 1, 0).astype(np.int64)

    if force_separation:
        only0 = (sep0 == 1) & (sep1 == 0)
        only1 = (sep0 == 0) & (sep1 == 1)
        s_star = np.where(only0, 0, np.where(only1, 1, s_star))

    u_chosen = np.where(s_star == 0, u0, u1)
    total_score = int(np.sum(counts * u_chosen))

    idx = np.arange(1792)
    m_e = m_erased[s_star, idx]
    m_fi = m_i[s_star, idx]
    m_fj = m_j[s_star, idx]
    return total_score, s_star, m_e, m_fi, m_fj, h


def optimal_fb_given_decoder(
    counts: np.ndarray,
    D: np.ndarray,
    force_separation: bool = False,
    fixed_single_fb: bool = False,
) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Exact exhaustive enumeration over all 16,384 normalized (g0, g1) assignments
    (or 128 single-partition g0==g1 assignments if fixed_single_fb=True).
    Lexicographic tie-break via np.argmax on exact int64 array!
    """
    h, _, r_sep, _, _ = compute_profile_utilities(D)
    u0_c = 2 * h[0]
    u0_s = h[0] + r_sep[0]
    u1_c = 2 * h[1]
    u1_s = h[1] + r_sep[1]

    c_mat = counts.reshape(28, 64)
    if fixed_single_fb:
        # case 0: both collide -> max(u0_c, u1_c); case 1: both sep -> max(u0_s, u1_s)
        w0 = np.sum(c_mat * np.maximum(u0_c, u1_c).reshape(28, 64), axis=1)
        w1 = np.sum(c_mat * np.maximum(u0_s, u1_s).reshape(28, 64), axis=1)
        w_pair = np.stack([w0, w1], axis=1)  # (28, 2)
        scores = w_pair[np.arange(28)[None, :], SINGLE_SEP].sum(axis=1)
        best_idx = int(np.argmax(scores))
        g = SINGLE_G[best_idx].copy()
        return int(scores[best_idx]), g, g.copy()

    # 4 separation cases per pair: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
    u_case0 = np.maximum(u0_c, u1_c)
    u_case3 = np.maximum(u0_s, u1_s)
    if force_separation:
        u_case1 = u1_s  # forced to profile 1
        u_case2 = u0_s  # forced to profile 0
    else:
        u_case1 = np.maximum(u0_c, u1_s)
        u_case2 = np.maximum(u0_s, u1_c)

    w_pair = np.empty((28, 4), dtype=np.int64)
    w_pair[:, 0] = np.sum(c_mat * u_case0.reshape(28, 64), axis=1)
    w_pair[:, 1] = np.sum(c_mat * u_case1.reshape(28, 64), axis=1)
    w_pair[:, 2] = np.sum(c_mat * u_case2.reshape(28, 64), axis=1)
    w_pair[:, 3] = np.sum(c_mat * u_case3.reshape(28, 64), axis=1)

    scores = w_pair[np.arange(28)[None, :], FB_CASE_MAT].sum(axis=1)
    best_idx = int(np.argmax(scores))
    return int(scores[best_idx]), FB_G0[best_idx].copy(), FB_G1[best_idx].copy()


def exact_lex_max_permutation(W: np.ndarray) -> np.ndarray:
    """
    Find the lexicographically smallest permutation perm[0..7] maximizing sum_m W[m, perm[m]]
    for an exact int64 8x8 matrix W, using 8-step variable fixing + Hungarian algorithm.
    """
    r_ind, c_ind = linear_sum_assignment(-W)
    opt_total = int(W[r_ind, c_ind].sum())
    used = [False] * 8
    perm = np.zeros(8, dtype=np.int64)
    running = 0
    for m in range(8):
        rem_rows = list(range(m + 1, 8))
        chosen_v = -1
        for v in range(8):
            if used[v]:
                continue
            cand = running + int(W[m, v])
            if rem_rows:
                rem_cols = [c for c in range(8) if not used[c] and c != v]
                sub = W[np.ix_(rem_rows, rem_cols)]
                sr, sc = linear_sum_assignment(-sub)
                cand += int(sub[sr, sc].sum())
            if cand == opt_total:
                chosen_v = v
                break
        assert chosen_v >= 0, "Exact lex-max permutation fixing failed!"
        perm[m] = chosen_v
        used[chosen_v] = True
        running += int(W[m, chosen_v])
    assert running == opt_total
    return perm


def accumulate_decoder_weights(
    counts: np.ndarray,
    g0: np.ndarray,
    g1: np.ndarray,
    s_star: np.ndarray,
    m_e: np.ndarray,
    m_fi: np.ndarray,
    m_fj: np.ndarray,
) -> np.ndarray:
    """
    Exact integer weights W_dec[s, q, m, v] integrating over all 4 equiprobable
    (query in {i,j}, channel in {erased, delivered}) outcomes for each source X.
    """
    W = np.zeros((2, 8, 8, 8), dtype=np.int64)
    sep0 = g0[STATE_I] != g0[STATE_J]
    sep1 = g1[STATE_I] != g1[STATE_J]
    sep = np.where(s_star == 0, sep0, sep1)

    m_del_i = np.where(sep, m_fi, m_e)
    m_del_j = np.where(sep, m_fj, m_e)

    nz = np.nonzero(counts)[0]
    for x in nz:
        c = int(counts[x])
        s = int(s_star[x])
        qi = int(STATE_I[x])
        qj = int(STATE_J[x])
        va = int(STATE_A[x])
        vb = int(STATE_B[x])
        me = int(m_e[x])
        W[s, qi, me, va] += c
        W[s, qj, me, vb] += c
        W[s, qi, int(m_del_i[x]), va] += c
        W[s, qj, int(m_del_j[x]), vb] += c
    return W


def update_decoder_from_weights(W: np.ndarray, permutation_rows: bool) -> np.ndarray:
    """Update decoder D[2, 8, 8] from W[2, 8, 8, 8] with exact lexicographic tie-breaking."""
    D = np.zeros((2, 8, 8), dtype=np.int64)
    if permutation_rows:
        for s in range(2):
            for q in range(8):
                D[s, q, :] = exact_lex_max_permutation(W[s, q])
    else:
        # Exact int64 argmax breaks ties by smallest v in 0..7
        D = np.argmax(W, axis=3).astype(np.int64)
    return D


def fit_interactive_family(
    counts: np.ndarray,
    permutation_rows: bool,
    force_separation: bool = False,
    fixed_single_fb: bool = False,
) -> dict[str, Any]:
    """
    Exact G05.4 fitting: 16 starts x 6 alternating sweeps, retaining strictly highest-scoring
    training iterate (including initialization).
    """
    total_mass = int(counts.sum())
    best_global_score = -1
    best_global: dict[str, Any] = {}
    start_scores: list[int] = []

    for r in range(N_STARTS):
        D = make_interactive_init(r, unrestricted=not permutation_rows)
        # Initial feedback optimization at initialization (step 0 before sweeps)
        score_fb, g0, g1 = optimal_fb_given_decoder(
            counts, D, force_separation=force_separation, fixed_single_fb=fixed_single_fb
        )
        score_chk, s_star, m_e, m_fi, m_fj, _ = select_profiles_and_score(
            counts, D, g0, g1, force_separation=force_separation
        )
        assert score_chk == score_fb

        best_r_score = score_chk
        best_r_D = D.copy()
        best_r_g0 = g0.copy()
        best_r_g1 = g1.copy()

        for _sweep in range(N_SWEEPS):
            # Step 1-3: optimal feedback given current D
            score_fb, g0, g1 = optimal_fb_given_decoder(
                counts, D, force_separation=force_separation, fixed_single_fb=fixed_single_fb
            )
            # Step 4: encoder best response
            score_enc, s_star, m_e, m_fi, m_fj, _ = select_profiles_and_score(
                counts, D, g0, g1, force_separation=force_separation
            )
            assert score_enc == score_fb
            if score_enc > best_r_score:
                best_r_score = score_enc
                best_r_D = D.copy()
                best_r_g0 = g0.copy()
                best_r_g1 = g1.copy()

            # Step 5: exact decoder update
            W = accumulate_decoder_weights(counts, g0, g1, s_star, m_e, m_fi, m_fj)
            D = update_decoder_from_weights(W, permutation_rows=permutation_rows)

            # Re-evaluate iterate after decoder update (Step 6)
            score_dec, _, _, _, _, _ = select_profiles_and_score(
                counts, D, g0, g1, force_separation=force_separation
            )
            if score_dec > best_r_score:
                best_r_score = score_dec
                best_r_D = D.copy()
                best_r_g0 = g0.copy()
                best_r_g1 = g1.copy()

        start_scores.append(best_r_score)
        if best_r_score > best_global_score:
            best_global_score = best_r_score
            best_global = {
                "D": best_r_D,
                "g0": best_r_g0,
                "g1": best_r_g1,
                "train_score_int": best_r_score,
                "train_acc": best_r_score / (4.0 * total_mass),
                "winning_start": r,
                "start_scores": start_scores.copy(),
                "force_separation": force_separation,
                "canonical_smaller_on_nonjoint": False,
            }

    best_global["start_scores"] = start_scores
    return best_global


def fit_b1_direct(counts: np.ndarray) -> dict[str, Any]:
    """
    B1: Direct-value transmission (d_s(q,m)=m), canonical smaller-key payload on erased/colliding,
    optimized feedback partition (all 16,384) preferring separation.
    """
    D = identity_decoder()
    # With D=identity and canonical_smaller_on_nonjoint=True, u_s(X) is identical to standard D=identity
    # (on nonjoint erased/colliding, both m=a and m=b give score 1; on joint a==b, m=a=b gives score 2!).
    score_fb, g0, g1 = optimal_fb_given_decoder(counts, D, force_separation=True, fixed_single_fb=False)
    score_chk, _, _, _, _, _ = select_profiles_and_score(
        counts, D, g0, g1, force_separation=True, canonical_smaller_on_nonjoint=True
    )
    assert score_chk == score_fb
    return {
        "D": D,
        "g0": g0,
        "g1": g1,
        "train_score_int": score_chk,
        "train_acc": score_chk / (4.0 * int(counts.sum())),
        "force_separation": True,
        "canonical_smaller_on_nonjoint": True,
    }


def fit_vq(counts: np.ndarray, k_rows: int, key_modes: np.ndarray) -> dict[str, Any]:
    """
    B5 (k_rows=16) / B6 (k_rows=32): Forward task-aware VQ, 16 starts x 6 sweeps.
    Exact integer score = sum_X counts[X] * max_c (1[C[c,i]==a] + 1[C[c,j]==b]) (denom = 2*N).
    """
    total_mass = int(counts.sum())
    best_global_score = -1
    best_global: dict[str, Any] = {}
    start_scores: list[int] = []
    nz = np.nonzero(counts)[0]

    def eval_codebook(C: np.ndarray) -> tuple[int, np.ndarray]:
        # score[X, c] = (C[c, i] == a) + (C[c, j] == b)
        hit = (C[:, STATE_I] == STATE_A[None, :]).astype(np.int64) + (
            C[:, STATE_J] == STATE_B[None, :]
        ).astype(np.int64)  # (K, 1792)
        c_star = np.argmax(hit, axis=0)  # ties broken by smallest c
        best_h = hit[c_star, np.arange(1792)]
        return int(np.sum(counts * best_h)), c_star

    for r in range(N_STARTS):
        C = make_vq_init(r, k_rows)
        sc, c_star = eval_codebook(C)
        best_r_score = sc
        best_r_C = C.copy()

        for _sweep in range(N_SWEEPS):
            W = np.zeros((k_rows, 8, 8), dtype=np.int64)
            for x in nz:
                cnt = int(counts[x])
                c = int(c_star[x])
                W[c, int(STATE_I[x]), int(STATE_A[x])] += cnt
                W[c, int(STATE_J[x]), int(STATE_B[x])] += cnt
            row_sums = W.sum(axis=2)  # (K, 8)
            C_new = np.argmax(W, axis=2).astype(np.int64)
            # Fall back to training key mode for zero-weight cells
            C = np.where(row_sums > 0, C_new, key_modes[None, :])
            sc, c_star = eval_codebook(C)
            if sc > best_r_score:
                best_r_score = sc
                best_r_C = C.copy()

        start_scores.append(best_r_score)
        if best_r_score > best_global_score:
            best_global_score = best_r_score
            best_global = {
                "C": best_r_C,
                "k_rows": k_rows,
                "train_score_int": best_r_score,
                "train_acc": best_r_score / (2.0 * total_mass),
                "winning_start": r,
                "start_scores": start_scores.copy(),
            }

    best_global["start_scores"] = start_scores
    return best_global


def fit_b0_key_modes(counts: np.ndarray) -> np.ndarray:
    """B0: Training conditional mode of value given queried key q (exact integer, smallest v tie)."""
    W = np.zeros((8, 8), dtype=np.int64)
    for x in np.nonzero(counts)[0]:
        c = int(counts[x])
        W[int(STATE_I[x]), int(STATE_A[x])] += c
        W[int(STATE_J[x]), int(STATE_B[x])] += c
    return np.argmax(W, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Receiver variants (native, B8 empirical lookup, B9 GBDT) + Evaluation
# ---------------------------------------------------------------------------
def build_interactive_transcript_weights(
    counts: np.ndarray, pol: dict[str, Any]
) -> np.ndarray:
    """Exact integer weights W[s, q, m, v] for frozen interactive encoder on counts."""
    _, s_star, m_e, m_fi, m_fj, _ = select_profiles_and_score(
        counts,
        pol["D"],
        pol["g0"],
        pol["g1"],
        force_separation=pol["force_separation"],
        canonical_smaller_on_nonjoint=pol["canonical_smaller_on_nonjoint"],
    )
    return accumulate_decoder_weights(counts, pol["g0"], pol["g1"], s_star, m_e, m_fi, m_fj)


def build_vq_transcript_weights(counts: np.ndarray, vq: dict[str, Any]) -> np.ndarray:
    """Exact integer weights W[c, q, v] for frozen VQ encoder on counts."""
    C = vq["C"]
    k_rows = vq["k_rows"]
    hit = (C[:, STATE_I] == STATE_A[None, :]).astype(np.int64) + (
        C[:, STATE_J] == STATE_B[None, :]
    ).astype(np.int64)
    c_star = np.argmax(hit, axis=0)
    W = np.zeros((k_rows, 8, 8), dtype=np.int64)
    for x in np.nonzero(counts)[0]:
        cnt = int(counts[x])
        c = int(c_star[x])
        W[c, int(STATE_I[x]), int(STATE_A[x])] += cnt
        W[c, int(STATE_J[x]), int(STATE_B[x])] += cnt
    return W


def fit_b8_from_weights(W: np.ndarray, key_modes: np.ndarray, kind: str) -> np.ndarray:
    """
    G06 B8: Add-one smoothing within exact transcript state, falling back to key_modes[q]
    for unseen states (sum == 0). Ties broken by smallest v.
    """
    if kind == "interactive":
        # W shape (2, 8, 8, 8) -> (s, q, m, v)
        totals = W.sum(axis=3)
        pred = np.argmax(W + 1, axis=3).astype(np.int64)
        fallback = key_modes[None, :, None]
        return np.where(totals > 0, pred, fallback)
    if kind == "vq":
        # W shape (K, 8, 8) -> (c, q, v)
        totals = W.sum(axis=2)
        pred = np.argmax(W + 1, axis=2).astype(np.int64)
        fallback = key_modes[None, :]
        return np.where(totals > 0, pred, fallback)
    if kind == "b0":
        # W shape (8, 8) -> (q, v)
        totals = W.sum(axis=1)
        pred = np.argmax(W + 1, axis=1).astype(np.int64)
        return np.where(totals > 0, pred, key_modes)
    raise ValueError(kind)


def fit_b9_gbdt_from_weights(W: np.ndarray, kind: str) -> np.ndarray:
    """
    G06 B9: GradientBoostingClassifier(n_estimators=40, max_depth=3, learning_rate=0.1,
    random_state=42) on binary features aggregated by unique (features, target) with sample_weight.
    Returns deterministic lookup table over all transcript states.
    """
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    w_rows: list[int] = []

    if kind == "interactive":
        # Binary features: [s (1 bit), one_hot(m, 8), one_hot(q, 8)] -> 17 bits
        all_states = np.zeros((2 * 8 * 8, 17), dtype=np.float32)
        idx = 0
        for s in range(2):
            for q in range(8):
                for m in range(8):
                    feat = np.zeros(17, dtype=np.float32)
                    feat[0] = float(s)
                    feat[1 + m] = 1.0
                    feat[9 + q] = 1.0
                    all_states[idx] = feat
                    idx += 1
                    for v in range(8):
                        wt = int(W[s, q, m, v])
                        if wt > 0:
                            X_rows.append(feat)
                            y_rows.append(v)
                            w_rows.append(wt)
        X_tr = np.vstack(X_rows)
        y_tr = np.array(y_rows, dtype=np.int64)
        w_tr = np.array(w_rows, dtype=np.float64)
        if len(np.unique(y_tr)) < 2:
            return np.full((2, 8, 8), int(y_tr[0]), dtype=np.int64)
        clf = GradientBoostingClassifier(
            n_estimators=40, max_depth=3, learning_rate=0.1, random_state=42
        )
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        preds = clf.predict(all_states).astype(np.int64)
        return preds.reshape(2, 8, 8)

    if kind == "vq":
        k_rows = W.shape[0]
        dim = k_rows + 8
        all_states = np.zeros((k_rows * 8, dim), dtype=np.float32)
        idx = 0
        for c in range(k_rows):
            for q in range(8):
                feat = np.zeros(dim, dtype=np.float32)
                feat[c] = 1.0
                feat[k_rows + q] = 1.0
                all_states[idx] = feat
                idx += 1
                for v in range(8):
                    wt = int(W[c, q, v])
                    if wt > 0:
                        X_rows.append(feat)
                        y_rows.append(v)
                        w_rows.append(wt)
        X_tr = np.vstack(X_rows)
        y_tr = np.array(y_rows, dtype=np.int64)
        w_tr = np.array(w_rows, dtype=np.float64)
        if len(np.unique(y_tr)) < 2:
            return np.full((k_rows, 8), int(y_tr[0]), dtype=np.int64)
        clf = GradientBoostingClassifier(
            n_estimators=40, max_depth=3, learning_rate=0.1, random_state=42
        )
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        preds = clf.predict(all_states).astype(np.int64)
        return preds.reshape(k_rows, 8)

    if kind == "b0":
        all_states = np.eye(8, dtype=np.float32)
        for q in range(8):
            feat = all_states[q]
            for v in range(8):
                wt = int(W[q, v])
                if wt > 0:
                    X_rows.append(feat)
                    y_rows.append(v)
                    w_rows.append(wt)
        X_tr = np.vstack(X_rows)
        y_tr = np.array(y_rows, dtype=np.int64)
        w_tr = np.array(w_rows, dtype=np.float64)
        if len(np.unique(y_tr)) < 2:
            return np.full(8, int(y_tr[0]), dtype=np.int64)
        clf = GradientBoostingClassifier(
            n_estimators=40, max_depth=3, learning_rate=0.1, random_state=42
        )
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        return clf.predict(all_states).astype(np.int64)

    raise ValueError(kind)


def eval_interactive_per_state_outcomes(
    pol: dict[str, Any], dec_override: np.ndarray | None = None
) -> np.ndarray:
    """
    Return binary correctness matrix Y[1792, 4] for the 4 equiprobable outcomes:
      col 0: (q=i, erased=0)
      col 1: (q=i, erased=1)
      col 2: (q=j, erased=0)
      col 3: (q=j, erased=1)
    Note: Encoder actions use pol["D"] (frozen encoder); decoder uses dec_override if provided!
    """
    D_enc = pol["D"]
    D_dec = D_enc if dec_override is None else dec_override
    g0, g1 = pol["g0"], pol["g1"]
    _, s_star, m_e, m_fi, m_fj, _ = select_profiles_and_score(
        np.ones(1792, dtype=np.int64),
        D_enc,
        g0,
        g1,
        force_separation=pol["force_separation"],
        canonical_smaller_on_nonjoint=pol["canonical_smaller_on_nonjoint"],
    )
    sep0 = g0[STATE_I] != g0[STATE_J]
    sep1 = g1[STATE_I] != g1[STATE_J]
    sep = np.where(s_star == 0, sep0, sep1)
    m_del_i = np.where(sep, m_fi, m_e)
    m_del_j = np.where(sep, m_fj, m_e)

    Y = np.zeros((1792, 4), dtype=np.uint8)
    Y[:, 0] = (D_dec[s_star, STATE_I, m_del_i] == STATE_A).astype(np.uint8)
    Y[:, 1] = (D_dec[s_star, STATE_I, m_e] == STATE_A).astype(np.uint8)
    Y[:, 2] = (D_dec[s_star, STATE_J, m_del_j] == STATE_B).astype(np.uint8)
    Y[:, 3] = (D_dec[s_star, STATE_J, m_e] == STATE_B).astype(np.uint8)
    return Y


def eval_vq_per_state_outcomes(
    vq: dict[str, Any], dec_override: np.ndarray | None = None
) -> np.ndarray:
    """Binary correctness matrix Y[1792, 4] for one-way VQ (identical for erased=0 and erased=1)."""
    C_enc = vq["C"]
    C_dec = C_enc if dec_override is None else dec_override
    hit = (C_enc[:, STATE_I] == STATE_A[None, :]).astype(np.int64) + (
        C_enc[:, STATE_J] == STATE_B[None, :]
    ).astype(np.int64)
    c_star = np.argmax(hit, axis=0)
    yi = (C_dec[c_star, STATE_I] == STATE_A).astype(np.uint8)
    yj = (C_dec[c_star, STATE_J] == STATE_B).astype(np.uint8)
    Y = np.zeros((1792, 4), dtype=np.uint8)
    Y[:, 0] = yi
    Y[:, 1] = yi
    Y[:, 2] = yj
    Y[:, 3] = yj
    return Y


def eval_b0_per_state_outcomes(modes: np.ndarray) -> np.ndarray:
    yi = (modes[STATE_I] == STATE_A).astype(np.uint8)
    yj = (modes[STATE_J] == STATE_B).astype(np.uint8)
    Y = np.zeros((1792, 4), dtype=np.uint8)
    Y[:, 0] = yi
    Y[:, 1] = yi
    Y[:, 2] = yj
    Y[:, 3] = yj
    return Y


def make_forced_separation_policy(pol: dict[str, Any]) -> dict[str, Any]:
    """G07 Mechanism intervention A^-: freeze D, g0, g1; set force_separation=True."""
    out = dict(pol)
    out["force_separation"] = True
    return out


# ---------------------------------------------------------------------------
# Exact statistics: paired binomial p-value & unconditional exact power
# ---------------------------------------------------------------------------
def exact_paired_binomial_p(w: int, l: int) -> float:
    """G07: min(1, 2 * sum_{k=0}^{min(W,L)} C(W+L, k) 2^{-(W+L)}), p=1 when W+L=0."""
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    # Use exact integer sum for complete numerical precision
    num = 0
    for j in range(k + 1):
        num += math.comb(n, j)
    p = (2 * num) / (1 << n)
    return min(1.0, float(p))


def exact_unconditional_paired_power(
    n_units: int, d_disc: float, delta: float, alpha: float = 0.05
) -> float:
    """
    Exact unconditional two-sided paired binomial power integrating over M ~ Bin(N, d),
    K | M=m ~ Bin(m, 0.5 + delta/(2d)), with exact null rejection cutoffs 2*P_0(K<=k_m) <= alpha.
    """
    if d_disc < delta - 1e-15 or d_disc <= 0.0:
        return 0.0
    p_alt = min(1.0, max(0.0, 0.5 + delta / (2.0 * d_disc)))
    # Restrict summation to support with Bin(N, d) pmf > 1e-15 around mean
    mu = n_units * d_disc
    sd = math.sqrt(max(1.0, n_units * d_disc * (1.0 - d_disc)))
    lo = max(0, int(math.floor(mu - 9.0 * sd)))
    hi = min(n_units, int(math.ceil(mu + 9.0 * sd)))
    m_vals = np.arange(lo, hi + 1, dtype=np.int64)
    pmf_m = binom.pmf(m_vals, n_units, d_disc)

    power = 0.0
    for m, pm in zip(m_vals, pmf_m):
        mi = int(m)
        if mi <= 5 or pm < 1e-16:
            continue
        # Exact largest integer k_m with 2 * binom.cdf(k_m, mi, 0.5) <= alpha
        # Find via ppf then adjust with exact integer comb check around boundary
        k = int(binom.ppf(alpha / 2.0, mi, 0.5))
        # Ensure exactness against null boundary
        while k >= 0 and 2.0 * binom.cdf(k, mi, 0.5) > alpha + 1e-15:
            k -= 1
        while (k + 1) <= mi // 2 and 2.0 * binom.cdf(k + 1, mi, 0.5) <= alpha + 1e-15:
            k += 1
        if k < 0:
            continue
        # Note: if 2*k == mi (impossible for alpha=0.05 and mi>=6), avoid double count
        rej = float(binom.cdf(k, mi, p_alt) + binom.sf(mi - k - 1, mi, p_alt))
        power += float(pm) * min(1.0, rej)
    return min(1.0, float(power))


# ---------------------------------------------------------------------------
# Skew-aware analytical diagnostic ceilings (M_8, M_16, M_32)
# ---------------------------------------------------------------------------
def compute_skew_ceilings(counts: np.ndarray) -> dict[str, Any]:
    """
    G06 analytical diagnostics on counts[1792]:
      For each key pair p, M_k(p) = cumulative conditional prob of top k ordered value pairs.
      Compute exact weighted M_8, M_16, M_32, 5-bit one-way ceiling, optimal avoidance ceiling,
      and unrestricted interactive ceiling over all 16,384 feedback partitions!
    """
    total = float(counts.sum())
    c_mat = counts.reshape(28, 64)
    pair_mass = c_mat.sum(axis=1)  # (28,)
    m8 = np.zeros(28, dtype=np.float64)
    m16 = np.zeros(28, dtype=np.float64)
    m32 = np.zeros(28, dtype=np.float64)
    for p in range(28):
        if pair_mass[p] == 0:
            continue
        s = np.sort(c_mat[p])[::-1]
        m8[p] = s[:8].sum()
        m16[p] = s[:16].sum()
        m32[p] = s[:32].sum()

    oneway_5b_ceil = 0.5 + 0.5 * float(m32.sum()) / total
    # Per-pair upper bounds for cases 0=C, 1=U(p1), 2=U(p0), 3=D (scaled by pair_mass)
    w_unr = np.stack(
        [
            0.5 * pair_mass + 0.5 * m16,
            0.75 * pair_mass + 0.25 * m16,
            0.75 * pair_mass + 0.25 * m16,
            0.75 * pair_mass + 0.25 * m16,
        ],
        axis=1,
    )
    w_avoid = np.stack(
        [
            0.5 * pair_mass + 0.5 * m16,
            0.75 * pair_mass + 0.25 * m8,
            0.75 * pair_mass + 0.25 * m8,
            0.75 * pair_mass + 0.25 * m16,
        ],
        axis=1,
    )
    unr_ceil = float(w_unr[np.arange(28)[None, :], FB_CASE_MAT].sum(axis=1).max()) / total
    avoid_ceil = float(w_avoid[np.arange(28)[None, :], FB_CASE_MAT].sum(axis=1).max()) / total

    # Key-pair & destination concentration stats
    pair_probs = pair_mass / total
    dest_counts = np.zeros(8, dtype=np.int64)
    for x in np.nonzero(counts)[0]:
        c = int(counts[x])
        dest_counts[int(STATE_A[x])] += c
        dest_counts[int(STATE_B[x])] += c
    dest_probs = dest_counts / (2.0 * total)

    return {
        "M8_weighted": float(m8.sum() / total),
        "M16_weighted": float(m16.sum() / total),
        "M32_weighted": float(m32.sum() / total),
        "oneway_5b_ceiling": oneway_5b_ceil,
        "avoidance_ceiling": avoid_ceil,
        "unrestricted_interactive_ceiling": unr_ceil,
        "ceiling_gap_unr_minus_avoid": unr_ceil - avoid_ceil,
        "ceiling_gap_unr_minus_5b": unr_ceil - oneway_5b_ceil,
        "top1_pair_share": float(pair_probs.max()),
        "top5_pair_share": float(np.sort(pair_probs)[::-1][:5].sum()),
        "pair_entropy_bits": float(
            -np.sum([p * math.log2(p) for p in pair_probs if p > 0])
        ),
        "dest_probs": [float(p) for p in dest_probs],
        "top1_dest_share": float(dest_probs.max()),
        "dest_entropy_bits": float(
            -np.sum([p * math.log2(p) for p in dest_probs if p > 0])
        ),
    }


# ---------------------------------------------------------------------------
# Stage 1: Official UCI MSNBC.com Ingestion & Sealed Split (G02, G03)
# ---------------------------------------------------------------------------
def ingest_and_split(archive_path: Path, cache_dir: Path, out_dir: Path) -> dict[str, Any]:
    """
    Strictly implement G02 + G03:
      - Validate 17 category names from header & build name-governed group map.
      - Validate 989,818 unique user sequences.
      - Shuffle 1..989818 using random.Random(420701).
      - Partition [0:494909) train (first 24,000 eligible),
                  [494909:742363) val (first 12,000 eligible),
                  [742363:989818) test (first 12,000 eligible).
      - Write train_split.csv, val_split.csv, test_holdout_sealed.csv to cache_dir.
      - Return ONLY train/val stats & binary test_sufficient (NO test histogram leaked!).
    """
    t0 = time.perf_counter()
    raw_bytes = archive_path.read_bytes()
    archive_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    archive_size = len(raw_bytes)

    cat_names: list[str] | None = None
    in_categories = False
    in_sequences = False
    seq_lines: list[str] = []

    with gzip.open(archive_path, "rt", encoding="ascii") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("%"):
                low = s.lower()
                if "categories" in low:
                    in_categories = True
                    in_sequences = False
                elif "sequences" in low:
                    in_categories = False
                    in_sequences = True
                continue
            if in_categories and cat_names is None:
                cat_names = s.split()
                in_categories = False
                continue
            if in_sequences:
                seq_lines.append(s)

    if cat_names is None or len(cat_names) != 17 or set(cat_names) != EXPECTED_CATEGORIES:
        raise RuntimeError(f"G02 Header validation FAILED: parsed={cat_names}")
    if len(seq_lines) != EXPECTED_TOTAL_SEQS:
        raise RuntimeError(
            f"G02 Sequence count validation FAILED: got {len(seq_lines)}, expected {EXPECTED_TOTAL_SEQS}"
        )

    # Name-governed mapping: 1-based category ID -> editorial group 0..7
    id_to_group = [0] * 18
    actual_group_ids: dict[int, list[int]] = {g: [] for g in range(8)}
    for idx_1based, name in enumerate(cat_names, start=1):
        g = NAME_TO_GROUP[name]
        id_to_group[idx_1based] = g
        actual_group_ids[g].append(idx_1based)

    header_discrepancies: dict[str, Any] = {}
    for g in range(8):
        if sorted(actual_group_ids[g]) != sorted(EXPECTED_HEADER_GROUP_IDS[g]):
            header_discrepancies[str(g)] = {
                "expected": EXPECTED_HEADER_GROUP_IDS[g],
                "actual": actual_group_ids[g],
            }

    # Exact deterministic shuffle (G03)
    universe = list(range(1, EXPECTED_TOTAL_SEQS + 1))
    random.Random(SPLIT_SEED).shuffle(universe)
    half = EXPECTED_TOTAL_SEQS // 2  # 494,909
    q3 = half + (EXPECTED_TOTAL_SEQS - half) // 2  # 742,363
    regions = {
        "train": (universe[:half], TRAIN_N),
        "val": (universe[half:q3], VAL_N),
        "test": (universe[q3:], TEST_N),
    }

    def extract_source(seq_str: str) -> tuple[int, int, int, int] | None:
        toks = seq_str.split()
        t_len = len(toks)
        if t_len < 2:
            return None
        mapped = [id_to_group[int(tok)] for tok in toks]
        # Scan h_0..h_{T-2} for first two distinct keys (retaining consecutive repeats)
        k1 = mapped[0]
        k2 = -1
        for pos in range(1, t_len - 1):
            v = mapped[pos]
            if v != k1:
                k2 = v
                break
        if k2 < 0:
            return None
        # Largest t < T-1 (0-indexed) with h_t == k
        v1 = -1
        v2 = -1
        for pos in range(t_len - 2, -1, -1):
            if v1 < 0 and mapped[pos] == k1:
                v1 = mapped[pos + 1]
            if v2 < 0 and mapped[pos] == k2:
                v2 = mapped[pos + 1]
            if v1 >= 0 and v2 >= 0:
                break
        assert v1 >= 0 and v2 >= 0
        if k1 < k2:
            return (k1, v1, k2, v2)
        return (k2, v2, k1, v1)

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_records: dict[str, list[tuple[int, int, int, int, int, str]]] = {}
    split_scan_stats: dict[str, dict[str, Any]] = {}
    seen_row_ids: set[int] = set()

    for name, (region_ids, needed) in regions.items():
        recs: list[tuple[int, int, int, int, int, str]] = []
        scanned = 0
        excluded_short = 0
        excluded_onekey = 0
        seq_counter: Counter[str] = Counter()

        for row_id in region_ids:
            assert row_id not in seen_row_ids, f"Duplicate row_id {row_id}"
            seen_row_ids.add(row_id)
            scanned += 1
            s_str = seq_lines[row_id - 1]
            ext = extract_source(s_str)
            if ext is None:
                if len(s_str.split()) < 2:
                    excluded_short += 1
                else:
                    excluded_onekey += 1
                continue
            i, a, j, b = ext
            x_idx = PAIR_TO_IDX[(i, j)] * 64 + a * 8 + b
            seq_hash = hashlib.md5(s_str.encode("ascii")).hexdigest()[:16]
            recs.append((row_id, i, a, j, b, seq_hash))
            seq_counter[seq_hash] += 1
            if len(recs) == needed:
                break

        split_records[name] = recs
        n_got = len(recs)
        n_unique_seq = len(seq_counter)
        n_coincident = sum(cnt for cnt in seq_counter.values() if cnt > 1)
        split_scan_stats[name] = {
            "region_size": len(region_ids),
            "scanned_until_quota": scanned,
            "eligible_selected": n_got,
            "excluded_length_lt_2": excluded_short,
            "excluded_lt_2_distinct_prefix_keys": excluded_onekey,
            "eligibility_rate_in_scanned": n_got / scanned if scanned > 0 else 0.0,
            "unique_exact_sequences": n_unique_seq,
            "rows_sharing_exact_sequence_within_split": n_coincident,
            "exact_sequence_coincidence_rate": n_coincident / n_got if n_got > 0 else 0.0,
        }

        fname = "test_holdout_sealed.csv" if name == "test" else f"{name}_split.csv"
        with (cache_dir / fname).open("w", newline="", encoding="utf-8") as cf:
            w = csv.writer(cf)
            w.writerow(["row_id", "i", "a", "j", "b", "x_idx", "seq_md5_16"])
            for row_id, i, a, j, b, sh in recs:
                w.writerow([row_id, i, a, j, b, PAIR_TO_IDX[(i, j)] * 64 + a * 8 + b, sh])

    # Disjointness audit
    tr_ids = {r[0] for r in split_records["train"]}
    va_ids = {r[0] for r in split_records["val"]}
    te_ids = {r[0] for r in split_records["test"]}
    assert not (tr_ids & va_ids) and not (tr_ids & te_ids) and not (va_ids & te_ids)

    test_sufficient = len(split_records["test"]) == TEST_N
    p1_pass = (
        len(split_records["train"]) == TRAIN_N
        and len(split_records["val"]) == VAL_N
        and test_sufficient
    )

    # IMPORTANT G03 SEAL: Disclose ONLY train/val stats and binary test_sufficient!
    receipt = {
        "protocol_version": "R42-REV-B7-v1",
        "python_version": sys.version.split()[0],
        "archive_size_bytes": archive_size,
        "archive_sha256": archive_sha256,
        "header_categories_1based": cat_names,
        "actual_group_ids": {str(k): v for k, v in actual_group_ids.items()},
        "header_id_discrepancies": header_discrepancies,
        "total_sequences_verified": len(seq_lines),
        "split_seed": SPLIT_SEED,
        "region_boundaries": {"train": [0, half], "val": [half, q3], "test": [q3, EXPECTED_TOTAL_SEQS]},
        "train_stats": split_scan_stats["train"],
        "val_stats": split_scan_stats["val"],
        "test_sufficient": test_sufficient,
        "p1_data_integrity": "PASS" if p1_pass else "KILL",
        "ingest_wall_seconds": time.perf_counter() - t0,
    }
    (out_dir / "stage1_ingest_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    # Save sealed test scan stats ONLY inside private cache for post-release reporting
    (cache_dir / "sealed_test_scan_stats.json").write_text(
        json.dumps(split_scan_stats["test"], indent=2) + "\n"
    )
    return receipt


def load_split_counts(csv_path: Path) -> tuple[np.ndarray, list[tuple[int, int, int, int, int, int]]]:
    counts = np.zeros(1792, dtype=np.int64)
    rows: list[tuple[int, int, int, int, int, int]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        for r in rdr:
            rid = int(r["row_id"])
            i, a, j, b, x_idx = int(r["i"]), int(r["a"]), int(r["j"]), int(r["b"]), int(r["x_idx"])
            counts[x_idx] += 1
            rows.append((rid, i, a, j, b, x_idx))
    return counts, rows


# ---------------------------------------------------------------------------
# Stage 2: Fit All Families & Lethal Comparators on Train, Validate & Gate P1-P3
# ---------------------------------------------------------------------------
def fit_and_validate(cache_dir: Path, out_dir: Path) -> dict[str, Any]:
    """
    Physically touches ONLY train_split.csv and val_split.csv (NEVER opens test_holdout_sealed.csv!).
    Fits Ref-XOR, P, T (B7), B0..B6, plus B8 & B9 receiver variants for every protocol.
    Selects B* and per-protocol best receiver on validation accuracy, evaluates P1-P3.
    """
    t0 = time.perf_counter()
    ingest_receipt = json.loads((out_dir / "stage1_ingest_receipt.json").read_text())
    train_counts, _ = load_split_counts(cache_dir / "train_split.csv")
    val_counts, _ = load_split_counts(cache_dir / "val_split.csv")
    assert int(train_counts.sum()) == TRAIN_N
    assert int(val_counts.sum()) == VAL_N

    # P2 Check (part 1): >= 2 distinct observed destination values for each retained key in training
    key_dest_sets: dict[int, set[int]] = {k: set() for k in range(8)}
    for x in np.nonzero(train_counts)[0]:
        key_dest_sets[int(STATE_I[x])].add(int(STATE_A[x]))
        key_dest_sets[int(STATE_J[x])].add(int(STATE_B[x]))
    min_distinct_dest_per_key = min(len(v) for v in key_dest_sets.values())

    key_modes = fit_b0_key_modes(train_counts)
    # Also compute B0 training weight matrix W_b0[q, v]
    W_b0 = np.zeros((8, 8), dtype=np.int64)
    for x in np.nonzero(train_counts)[0]:
        c = int(train_counts[x])
        W_b0[int(STATE_I[x]), int(STATE_A[x])] += c
        W_b0[int(STATE_J[x]), int(STATE_B[x])] += c

    # Fit all base protocols on train_counts ONLY
    g0_xor, g1_xor = analytical_xor_fb()
    D_xor = analytical_xor_decoder()
    ref_xor_score, _, _, _, _, _ = select_profiles_and_score(
        train_counts, D_xor, g0_xor, g1_xor, force_separation=False, canonical_smaller_on_nonjoint=True
    )
    b4_score, _, _, _, _, _ = select_profiles_and_score(
        train_counts, D_xor, g0_xor, g1_xor, force_separation=True, canonical_smaller_on_nonjoint=True
    )

    interactive_protocols: dict[str, dict[str, Any]] = {
        "Ref-XOR": {
            "D": D_xor,
            "g0": g0_xor,
            "g1": g1_xor,
            "train_score_int": ref_xor_score,
            "train_acc": ref_xor_score / (4.0 * TRAIN_N),
            "force_separation": False,
            "canonical_smaller_on_nonjoint": True,
        },
        "P": fit_interactive_family(train_counts, permutation_rows=True, force_separation=False),
        "T": fit_interactive_family(train_counts, permutation_rows=False, force_separation=False),
        "B1": fit_b1_direct(train_counts),
        "B2": fit_interactive_family(
            train_counts, permutation_rows=False, force_separation=False, fixed_single_fb=True
        ),
        "B3": fit_interactive_family(train_counts, permutation_rows=False, force_separation=True),
        "B4": {
            "D": D_xor,
            "g0": g0_xor,
            "g1": g1_xor,
            "train_score_int": b4_score,
            "train_acc": b4_score / (4.0 * TRAIN_N),
            "force_separation": True,
            "canonical_smaller_on_nonjoint": True,
        },
    }

    vq_protocols: dict[str, dict[str, Any]] = {
        "B5": fit_vq(train_counts, k_rows=16, key_modes=key_modes),
        "B6": fit_vq(train_counts, k_rows=32, key_modes=key_modes),
    }

    # Build receiver variants (native, B8, B9) for EVERY protocol & compute exact validation accuracy
    val_outcomes: dict[str, dict[str, np.ndarray]] = {}  # proto -> variant -> Y[1792, 4]
    val_acc_table: dict[str, dict[str, float]] = {}
    frozen_decoders: dict[str, dict[str, list[Any]]] = {}

    def exact_acc_on_counts(Y: np.ndarray, cnts: np.ndarray) -> float:
        return float(np.sum(cnts[:, None] * Y) / (4.0 * cnts.sum()))

    # B0
    b0_b8 = fit_b8_from_weights(W_b0, key_modes, "b0")
    b0_b9 = fit_b9_gbdt_from_weights(W_b0, "b0")
    val_outcomes["B0"] = {
        "native": eval_b0_per_state_outcomes(key_modes),
        "B8": eval_b0_per_state_outcomes(b0_b8),
        "B9": eval_b0_per_state_outcomes(b0_b9),
    }
    val_acc_table["B0"] = {k: exact_acc_on_counts(v, val_counts) for k, v in val_outcomes["B0"].items()}
    frozen_decoders["B0"] = {
        "native": key_modes.tolist(),
        "B8": b0_b8.tolist(),
        "B9": b0_b9.tolist(),
    }

    # Interactive protocols
    for pname, pol in interactive_protocols.items():
        W_tr = build_interactive_transcript_weights(train_counts, pol)
        dec_b8 = fit_b8_from_weights(W_tr, key_modes, "interactive")
        dec_b9 = fit_b9_gbdt_from_weights(W_tr, "interactive")
        val_outcomes[pname] = {
            "native": eval_interactive_per_state_outcomes(pol, None),
            "B8": eval_interactive_per_state_outcomes(pol, dec_b8),
            "B9": eval_interactive_per_state_outcomes(pol, dec_b9),
        }
        val_acc_table[pname] = {
            k: exact_acc_on_counts(v, val_counts) for k, v in val_outcomes[pname].items()
        }
        frozen_decoders[pname] = {
            "native": pol["D"].tolist(),
            "B8": dec_b8.tolist(),
            "B9": dec_b9.tolist(),
        }

    # VQ protocols (B5, B6)
    for pname, vq in vq_protocols.items():
        W_tr = build_vq_transcript_weights(train_counts, vq)
        dec_b8 = fit_b8_from_weights(W_tr, key_modes, "vq")
        dec_b9 = fit_b9_gbdt_from_weights(W_tr, "vq")
        val_outcomes[pname] = {
            "native": eval_vq_per_state_outcomes(vq, None),
            "B8": eval_vq_per_state_outcomes(vq, dec_b8),
            "B9": eval_vq_per_state_outcomes(vq, dec_b9),
        }
        val_acc_table[pname] = {
            k: exact_acc_on_counts(v, val_counts) for k, v in val_outcomes[pname].items()
        }
        frozen_decoders[pname] = {
            "native": vq["C"].tolist(),
            "B8": dec_b8.tolist(),
            "B9": dec_b9.tolist(),
        }

    # Select best receiver variant on validation accuracy (ties: native < B8 < B9)
    best_variant: dict[str, str] = {}
    best_val_acc: dict[str, float] = {}
    for pname in ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "Ref-XOR", "P", "T"]:
        best_v = "native"
        best_a = val_acc_table[pname]["native"]
        for vname in ("B8", "B9"):
            a = val_acc_table[pname][vname]
            if a > best_a + 1e-15:
                best_a = a
                best_v = vname
        best_variant[pname] = best_v
        best_val_acc[pname] = best_a

    # Freeze strongest nonmechanism comparator B* among B0..B6 (ties: increasing comparator ID)
    nonmech_ids = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]
    b_star_id = nonmech_ids[0]
    b_star_acc = best_val_acc[b_star_id]
    for cid in nonmech_ids[1:]:
        if best_val_acc[cid] > b_star_acc + 1e-15:
            b_star_acc = best_val_acc[cid]
            b_star_id = cid

    # P2 Check (part 2): nonzero training source mass on 1-separating-profile stratum under P
    pol_P = interactive_protocols["P"]
    sep0_P = pol_P["g0"][STATE_I] != pol_P["g0"][STATE_J]
    sep1_P = pol_P["g1"][STATE_I] != pol_P["g1"][STATE_J]
    one_sep_mask_P = sep0_P ^ sep1_P
    train_one_sep_mass_P = int(train_counts[one_sep_mask_P].sum())
    p2_pass = (min_distinct_dest_per_key >= 2) and (train_one_sep_mass_P > 0)

    # P3 Pre-Holdout Validation Headroom Gate (G07)
    val_one_sep_mass_P = int(val_counts[one_sep_mask_P].sum())
    p_a_val = 0.5 * (val_one_sep_mass_P / float(VAL_N))
    pol_P_minus = make_forced_separation_policy(pol_P)
    Y_P_minus = eval_interactive_per_state_outcomes(pol_P_minus)
    # Forced-avoidance conditional error in the erasure-plus-one-separating-profile stratum:
    # Columns 1 (q=i, erased=1) and 3 (q=j, erased=1)
    if val_one_sep_mass_P > 0:
        err_on_erased = (1 - Y_P_minus[:, 1]) + (1 - Y_P_minus[:, 3])  # out of 2
        e_a_val = float(np.sum(val_counts[one_sep_mask_P] * err_on_erased[one_sep_mask_P])) / (
            2.0 * val_one_sep_mass_P
        )
    else:
        e_a_val = 0.0
    pa_ea_val = p_a_val * e_a_val
    p3a_pass = pa_ea_val >= DELTA_MIN - 1e-15

    # P3b: Validation channel-integrated discordance & exact paired power at N=12,000, delta=1/56
    Y_P_nat = val_outcomes["P"]["native"]
    Y_T_nat = val_outcomes["T"]["native"]
    Y_B3_sel = val_outcomes["B3"][best_variant["B3"]]
    Y_B6_sel = val_outcomes["B6"][best_variant["B6"]]
    Y_Bstar_sel = val_outcomes[b_star_id][best_variant[b_star_id]]

    def val_discordance_stats(YA: np.ndarray, YB: np.ndarray) -> dict[str, float]:
        w_prob = float(np.sum(val_counts[:, None] * ((YA == 1) & (YB == 0))) / (4.0 * VAL_N))
        l_prob = float(np.sum(val_counts[:, None] * ((YA == 0) & (YB == 1))) / (4.0 * VAL_N))
        d_prob = w_prob + l_prob
        pwr = exact_unconditional_paired_power(TEST_N, d_prob, DELTA_MIN, alpha=0.05)
        return {
            "val_w_prob": w_prob,
            "val_l_prob": l_prob,
            "val_discordance": d_prob,
            "val_net_diff": w_prob - l_prob,
            "exact_power_at_delta_min_N12000": pwr,
        }

    p3_disc = {
        "P_vs_B3_sel": val_discordance_stats(Y_P_nat, Y_B3_sel),
        "P_vs_B6_sel": val_discordance_stats(Y_P_nat, Y_B6_sel),
        "P_vs_Bstar_sel": val_discordance_stats(Y_P_nat, Y_Bstar_sel),
        "T_vs_B3_sel": val_discordance_stats(Y_T_nat, Y_B3_sel),
        "T_vs_B6_sel": val_discordance_stats(Y_T_nat, Y_B6_sel),
        "T_vs_Bstar_sel": val_discordance_stats(Y_T_nat, Y_Bstar_sel),
    }
    p3b_pass = (
        p3_disc["P_vs_B3_sel"]["exact_power_at_delta_min_N12000"] >= 0.80
        and p3_disc["P_vs_B6_sel"]["exact_power_at_delta_min_N12000"] >= 0.80
    )
    p3_pass = p3a_pass and p3b_pass

    # Validation forced-separation intervention diagnostics for P and T
    Y_T_minus = eval_interactive_per_state_outcomes(make_forced_separation_policy(interactive_protocols["T"]))
    val_interventions = {
        "P_vs_P_minus_val_diff": exact_acc_on_counts(Y_P_nat, val_counts)
        - exact_acc_on_counts(Y_P_minus, val_counts),
        "T_vs_T_minus_val_diff": exact_acc_on_counts(Y_T_nat, val_counts)
        - exact_acc_on_counts(Y_T_minus, val_counts),
    }

    # Skew-aware analytical ceilings (train and val)
    train_skew = compute_skew_ceilings(train_counts)
    val_skew = compute_skew_ceilings(val_counts)

    # Serialize all frozen models for reproducibility (P9)
    frozen_payload = {
        "protocol_version": "R42-REV-B7-v1",
        "key_modes_B0": key_modes.tolist(),
        "interactive": {
            k: {
                "D": v["D"].tolist(),
                "g0": v["g0"].tolist(),
                "g1": v["g1"].tolist(),
                "fb_idx": fb_to_idx(v["g0"], v["g1"]),
                "force_separation": v["force_separation"],
                "canonical_smaller_on_nonjoint": v["canonical_smaller_on_nonjoint"],
                "train_score_int": v["train_score_int"],
                "train_acc": v["train_acc"],
                "winning_start": v.get("winning_start"),
                "start_scores": v.get("start_scores"),
            }
            for k, v in interactive_protocols.items()
        },
        "vq": {
            k: {
                "C": v["C"].tolist(),
                "k_rows": v["k_rows"],
                "train_score_int": v["train_score_int"],
                "train_acc": v["train_acc"],
                "winning_start": v["winning_start"],
                "start_scores": v["start_scores"],
            }
            for k, v in vq_protocols.items()
        },
        "receiver_decoders": frozen_decoders,
        "best_receiver_variant_on_val": best_variant,
        "b_star_id": b_star_id,
        "b_star_receiver_variant": best_variant[b_star_id],
    }
    (out_dir / "frozen_models.json").write_text(json.dumps(frozen_payload, indent=2) + "\n")

    summary = {
        "protocol_version": "R42-REV-B7-v1",
        "p1_data_integrity": ingest_receipt["p1_data_integrity"],
        "p2_nondegenerate_retrieval": "PASS" if p2_pass else "KILL",
        "p2_diagnostics": {
            "min_distinct_dest_per_key": min_distinct_dest_per_key,
            "distinct_dest_counts_per_key": {str(k): len(v) for k, v in key_dest_sets.items()},
            "train_one_sep_mass_P": train_one_sep_mass_P,
        },
        "p3_validation_headroom": "PASS" if p3_pass else "KILL",
        "p3_diagnostics": {
            "val_one_sep_mass_P": val_one_sep_mass_P,
            "p_a_val": p_a_val,
            "e_a_val": e_a_val,
            "pa_times_ea_val": pa_ea_val,
            "delta_min": DELTA_MIN,
            "p3a_pa_ea_ge_delta_min": p3a_pass,
            "p3b_power_ge_80pct_vs_B3_and_B6": p3b_pass,
            "discordance_and_power": p3_disc,
        },
        "val_accuracy_all_variants": val_acc_table,
        "best_receiver_variant_on_val": best_variant,
        "best_val_accuracy": best_val_acc,
        "b_star_selected": {"id": b_star_id, "receiver": best_variant[b_star_id], "val_acc": b_star_acc},
        "val_interventions": val_interventions,
        "train_skew_diagnostics": train_skew,
        "val_skew_diagnostics": val_skew,
        "holdout_authorized": (ingest_receipt["p1_data_integrity"] == "PASS") and p2_pass and p3_pass,
        "stage2_wall_seconds": time.perf_counter() - t0,
    }
    (out_dir / "stage2_val_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# Stage 3: Single One-Shot Evaluation on Sealed Holdout (ONLY if P1-P3 PASS!)
# ---------------------------------------------------------------------------
def evaluate_holdout(cache_dir: Path, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    s2 = json.loads((out_dir / "stage2_val_summary.json").read_text())
    if not s2["holdout_authorized"]:
        res = {
            "protocol_version": "R42-REV-B7-v1",
            "holdout_opened": False,
            "disposition": "KILL_BEFORE_HOLDOUT",
            "reason": "P1/P2/P3 pre-holdout gate failed; test_holdout_sealed.csv remained 100% unopened.",
            "gates": {
                "P1": s2["p1_data_integrity"],
                "P2": s2["p2_nondegenerate_retrieval"],
                "P3": s2["p3_validation_headroom"],
                "P4": "NOT_RUN_BLOCKED_BY_P3",
                "P5": "NOT_RUN_BLOCKED_BY_P3",
                "P6": "NOT_RUN_BLOCKED_BY_P3",
                "P7": "NOT_RUN_BLOCKED_BY_P3",
                "P8": "NOT_RUN_BLOCKED_BY_P3",
                "P9": "PASS",
            },
        }
        (out_dir / "final_results.json").write_text(json.dumps(res, indent=2) + "\n")
        return res

    frozen = json.loads((out_dir / "frozen_models.json").read_text())
    test_counts, test_rows = load_split_counts(cache_dir / "test_holdout_sealed.csv")
    assert len(test_rows) == TEST_N

    # Reconstruct frozen policies
    inter_pols: dict[str, dict[str, Any]] = {}
    for pname, d in frozen["interactive"].items():
        inter_pols[pname] = {
            "D": np.array(d["D"], dtype=np.int64),
            "g0": np.array(d["g0"], dtype=np.uint8),
            "g1": np.array(d["g1"], dtype=np.uint8),
            "force_separation": bool(d["force_separation"]),
            "canonical_smaller_on_nonjoint": bool(d["canonical_smaller_on_nonjoint"]),
        }
    vq_pols: dict[str, dict[str, Any]] = {}
    for pname, d in frozen["vq"].items():
        vq_pols[pname] = {
            "C": np.array(d["C"], dtype=np.int64),
            "k_rows": int(d["k_rows"]),
        }

    # Exact deterministic test query & erasure draws (G03)
    rng_test = random.Random(TEST_DRAW_SEED)
    q_bits = np.empty(TEST_N, dtype=np.int64)
    e_bits = np.empty(TEST_N, dtype=np.int64)
    x_arr = np.empty(TEST_N, dtype=np.int64)
    row_ids = np.empty(TEST_N, dtype=np.int64)
    for idx_row, (rid, i, a, j, b, x_idx) in enumerate(test_rows):
        q_bits[idx_row] = rng_test.getrandbits(1)  # 0->i, 1->j
        e_bits[idx_row] = rng_test.getrandbits(1)  # 1->erased, 0->delivered
        x_arr[idx_row] = x_idx
        row_ids[idx_row] = rid
    # Outcome column in {0:(q=i,e=0), 1:(q=i,e=1), 2:(q=j,e=0), 3:(q=j,e=1)}
    out_col = q_bits * 2 + e_bits
    out_col_rel = q_bits * 2  # P7 reliable feedback negative control (e=0)

    # Precompute per-state outcome tables for every protocol & receiver variant
    Y_map: dict[str, np.ndarray] = {}
    for pname in ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "Ref-XOR", "P", "T"]:
        for vname in ["native", "B8", "B9"]:
            dec = np.array(frozen["receiver_decoders"][pname][vname], dtype=np.int64)
            if pname == "B0":
                Y_st = eval_b0_per_state_outcomes(dec)
            elif pname in vq_pols:
                Y_st = eval_vq_per_state_outcomes(vq_pols[pname], dec)
            else:
                Y_st = eval_interactive_per_state_outcomes(inter_pols[pname], dec)
            Y_map[f"{pname}__{vname}"] = Y_st

    # Interventions P^-, T^-, Ref-XOR^-
    for pname in ["P", "T", "Ref-XOR"]:
        pol_m = make_forced_separation_policy(inter_pols[pname])
        Y_map[f"{pname}_minus__native"] = eval_interactive_per_state_outcomes(pol_m)

    # Evaluate per-unit vectors on the 12,000 test observations
    unit_Y: dict[str, np.ndarray] = {k: v[x_arr, out_col] for k, v in Y_map.items()}
    unit_Y_rel: dict[str, np.ndarray] = {
        k: Y_map[k][x_arr, out_col_rel]
        for k in ["P__native", "P_minus__native", "T__native", "T_minus__native", "Ref-XOR__native", "Ref-XOR_minus__native"]
    }

    # Exact paired comparison helper
    def paired_stats(ya: np.ndarray, yb: np.ndarray) -> dict[str, Any]:
        w = int(np.sum((ya == 1) & (yb == 0)))
        l = int(np.sum((ya == 0) & (yb == 1)))
        n = len(ya)
        diff = (w - l) / float(n)
        return {
            "acc_A": float(ya.mean()),
            "acc_B": float(yb.mean()),
            "diff": diff,
            "net_wins": w - l,
            "W": w,
            "L": l,
            "discordant": w + l,
            "discordance_rate": (w + l) / float(n),
            "p_exact": exact_paired_binomial_p(w, l),
            "meets_delta_min": (diff >= DELTA_MIN - 1e-15),
            "sig_pos": (w > l) and (exact_paired_binomial_p(w, l) < 0.05),
        }

    # Detailed intervention & mechanism localization accounting (G07, P5, P6, P7)
    def detailed_intervention(pname: str) -> dict[str, Any]:
        pol = inter_pols[pname]
        pol_m = make_forced_separation_policy(pol)
        D, g0, g1 = pol["D"], pol["g0"], pol["g1"]

        _, s_A, m_e_A, m_fi_A, m_fj_A, h_A = select_profiles_and_score(
            np.ones(1792, dtype=np.int64),
            D,
            g0,
            g1,
            force_separation=pol["force_separation"],
            canonical_smaller_on_nonjoint=pol["canonical_smaller_on_nonjoint"],
        )
        _, s_M, m_e_M, m_fi_M, m_fj_M, _ = select_profiles_and_score(
            np.ones(1792, dtype=np.int64),
            D,
            g0,
            g1,
            force_separation=True,
            canonical_smaller_on_nonjoint=pol["canonical_smaller_on_nonjoint"],
        )

        # Compute exact predicted values on each of the 12,000 test observations
        sep0 = g0[STATE_I] != g0[STATE_J]
        sep1 = g1[STATE_I] != g1[STATE_J]
        one_sep = sep0 ^ sep1
        s_sep_arr = np.where(sep0, 0, 1)  # valid when one_sep is True
        s_coll_arr = 1 - s_sep_arr

        # Per-state event flags
        prof_changed_st = s_A != s_M
        coll_chosen_st = one_sep & (s_A == s_coll_arr)
        joint_on_coll_st = coll_chosen_st & (h_A[s_coll_arr, np.arange(1792)] == 2)
        joint_on_sep_st = coll_chosen_st & (h_A[s_sep_arr, np.arange(1792)] == 2)
        delib_jr_st = joint_on_coll_st & (~joint_on_sep_st)
        marginal_only_st = coll_chosen_st & (~joint_on_coll_st)

        # Predicted answers per test unit
        def preds_for_unit(s_arr: np.ndarray, me_arr: np.ndarray, mfi_arr: np.ndarray, mfj_arr: np.ndarray, erased_vec: np.ndarray) -> np.ndarray:
            s_u = s_arr[x_arr]
            q_u = np.where(q_bits == 0, STATE_I[x_arr], STATE_J[x_arr])
            sep_u = np.where(s_u == 0, sep0[x_arr], sep1[x_arr])
            m_del_u = np.where(sep_u, np.where(q_bits == 0, mfi_arr[x_arr], mfj_arr[x_arr]), me_arr[x_arr])
            m_u = np.where(erased_vec == 1, me_arr[x_arr], m_del_u)
            return D[s_u, q_u, m_u]

        pred_A = preds_for_unit(s_A, m_e_A, m_fi_A, m_fj_A, e_bits)
        pred_M = preds_for_unit(s_M, m_e_M, m_fi_M, m_fj_M, e_bits)
        dec_changed = pred_A != pred_M

        yA = unit_Y[f"{pname}__native"]
        yM = unit_Y[f"{pname}_minus__native"]
        win = (yA == 1) & (yM == 0)
        loss = (yA == 0) & (yM == 1)

        erased_mask = e_bits == 1
        deliv_mask = e_bits == 0
        djr_u = delib_jr_st[x_arr]
        both_jr_u = (joint_on_coll_st & joint_on_sep_st)[x_arr]
        marg_u = marginal_only_st[x_arr]

        w_djr_e = int(np.sum(win & erased_mask & djr_u))
        l_djr_e = int(np.sum(loss & erased_mask & djr_u))
        w_nondjr_e = int(np.sum(win & erased_mask & (~djr_u)))
        l_nondjr_e = int(np.sum(loss & erased_mask & (~djr_u)))
        w_deliv = int(np.sum(win & deliv_mask))
        l_deliv = int(np.sum(loss & deliv_mask))

        # P7 reliable feedback negative control
        yA_rel = unit_Y_rel[f"{pname}__native"]
        yM_rel = unit_Y_rel[f"{pname}_minus__native"]
        p7_rel = paired_stats(yA_rel, yM_rel)

        return {
            "overall_paired": paired_stats(yA, yM),
            "profile_changes": int(np.sum(prof_changed_st[x_arr])),
            "final_decision_changes": int(np.sum(dec_changed)),
            "colliding_chosen_when_one_sep": int(np.sum(coll_chosen_st[x_arr])),
            "deliberate_joint_recovery_sources": int(np.sum(djr_u)),
            "both_profiles_joint_recovery_sources": int(np.sum(both_jr_u)),
            "marginal_asymmetry_only_sources": int(np.sum(marg_u)),
            "erased_all": {"W": int(np.sum(win & erased_mask)), "L": int(np.sum(loss & erased_mask))},
            "erased_deliberate_jr": {
                "W": w_djr_e,
                "L": l_djr_e,
                "net": w_djr_e - l_djr_e,
                "p_exact": exact_paired_binomial_p(w_djr_e, l_djr_e),
            },
            "erased_non_deliberate_jr": {"W": w_nondjr_e, "L": l_nondjr_e},
            "delivered_feedback": {"W": w_deliv, "L": l_deliv},
            "reliable_feedback_negative_control_P7": p7_rel,
        }

    inter_P = detailed_intervention("P")
    inter_T = detailed_intervention("T")
    inter_XOR = detailed_intervention("Ref-XOR")

    # Selected comparators for P4
    b_star_id = frozen["b_star_id"]
    b_star_key = f"{b_star_id}__{frozen['b_star_receiver_variant']}"
    b3_key = f"B3__{frozen['best_receiver_variant_on_val']['B3']}"
    b6_key = f"B6__{frozen['best_receiver_variant_on_val']['B6']}"

    p4_targets = list(dict.fromkeys([b_star_key, b3_key, b6_key]))  # deduplicated once
    p4_comparisons: dict[str, Any] = {}
    p4_all_pass = True
    for prop in ["P__native", "T__native"]:
        for tgt in p4_targets:
            st = paired_stats(unit_Y[prop], unit_Y[tgt])
            p4_comparisons[f"{prop}_vs_{tgt}"] = st
            if not (st["meets_delta_min"] and st["sig_pos"]):
                p4_all_pass = False

    # P5: Both P and T outperform their own forced-separation interventions (W > L, p < 0.05)
    p5_pass = inter_P["overall_paired"]["sig_pos"] and inter_T["overall_paired"]["sig_pos"]

    # P6: Mechanism localization
    p6_P = (
        inter_P["erased_non_deliberate_jr"]["W"] == 0
        and inter_P["delivered_feedback"]["W"] == 0
        and inter_P["delivered_feedback"]["L"] == 0
        and inter_P["erased_deliberate_jr"]["W"] > 0
    )
    p6_T = (
        inter_T["erased_deliberate_jr"]["net"] > 0
        and inter_T["erased_deliberate_jr"]["p_exact"] < 0.05
    )
    p6_pass = p6_P and p6_T

    # P7: Reliable feedback negative control
    p7_P_zero = (
        inter_P["reliable_feedback_negative_control_P7"]["W"] == 0
        and inter_P["reliable_feedback_negative_control_P7"]["L"] == 0
    )
    p7_T_no_other = inter_T["reliable_feedback_negative_control_P7"]["net_wins"] <= 0
    p7_pass = p7_P_zero and p7_T_no_other

    # P8: Implementation novelty (P vs T and receiver variants)
    p8_comparisons = {
        "P_native_vs_T_native": paired_stats(unit_Y["P__native"], unit_Y["T__native"]),
        "P_native_vs_P_B8": paired_stats(unit_Y["P__native"], unit_Y["P__B8"]),
        "P_native_vs_P_B9": paired_stats(unit_Y["P__native"], unit_Y["P__B9"]),
        "P_native_vs_T_B8": paired_stats(unit_Y["P__native"], unit_Y["T__B8"]),
        "P_native_vs_T_B9": paired_stats(unit_Y["P__native"], unit_Y["T__B9"]),
    }
    p8_pass = all(st["sig_pos"] for st in p8_comparisons.values())

    # All held-out accuracies table
    holdout_acc_all: dict[str, dict[str, float]] = {}
    for pname in ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "Ref-XOR", "P", "T"]:
        holdout_acc_all[pname] = {
            v: float(unit_Y[f"{pname}__{v}"].mean()) for v in ["native", "B8", "B9"]
        }

    # Save compact immutable per-unit holdout CSV for independent forensic recomputation (P9)
    csv_cols = [
        "row_id",
        "x_idx",
        "q_bit",
        "e_bit",
        "P_nat",
        "P_minus",
        "T_nat",
        "T_minus",
        "RefXOR_nat",
        "RefXOR_minus",
        "B0_sel",
        "B1_sel",
        "B2_sel",
        "B3_sel",
        "B4_sel",
        "B5_sel",
        "B6_sel",
        "P_rel",
        "P_minus_rel",
        "T_rel",
        "T_minus_rel",
    ]
    sel_v = frozen["best_receiver_variant_on_val"]
    with (out_dir / "per_unit_holdout.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(csv_cols)
        for idx_row in range(TEST_N):
            w.writerow(
                [
                    int(row_ids[idx_row]),
                    int(x_arr[idx_row]),
                    int(q_bits[idx_row]),
                    int(e_bits[idx_row]),
                    int(unit_Y["P__native"][idx_row]),
                    int(unit_Y["P_minus__native"][idx_row]),
                    int(unit_Y["T__native"][idx_row]),
                    int(unit_Y["T_minus__native"][idx_row]),
                    int(unit_Y["Ref-XOR__native"][idx_row]),
                    int(unit_Y["Ref-XOR_minus__native"][idx_row]),
                    int(unit_Y[f"B0__{sel_v['B0']}"][idx_row]),
                    int(unit_Y[f"B1__{sel_v['B1']}"][idx_row]),
                    int(unit_Y[f"B2__{sel_v['B2']}"][idx_row]),
                    int(unit_Y[f"B3__{sel_v['B3']}"][idx_row]),
                    int(unit_Y[f"B4__{sel_v['B4']}"][idx_row]),
                    int(unit_Y[f"B5__{sel_v['B5']}"][idx_row]),
                    int(unit_Y[f"B6__{sel_v['B6']}"][idx_row]),
                    int(unit_Y_rel["P__native"][idx_row]),
                    int(unit_Y_rel["P_minus__native"][idx_row]),
                    int(unit_Y_rel["T__native"][idx_row]),
                    int(unit_Y_rel["T_minus__native"][idx_row]),
                ]
            )

    # Overall disposition
    structural_pass = p4_all_pass and p5_pass and p6_pass and p7_pass
    if structural_pass and p8_pass:
        disposition = "PASS_FULL_STRUCTURAL_AND_IMPLEMENTATION"
    elif structural_pass:
        disposition = "PASS_STRUCTURAL_ONLY_KILL_IMPLEMENTATION_NOVELTY"
    else:
        disposition = "KILL_FAIL_PREREG_GATES"

    sealed_test_scan = json.loads((cache_dir / "sealed_test_scan_stats.json").read_text())
    res = {
        "protocol_version": "R42-REV-B7-v1",
        "holdout_opened": True,
        "test_draw_seed": TEST_DRAW_SEED,
        "test_scan_stats": sealed_test_scan,
        "test_skew_diagnostics": compute_skew_ceilings(test_counts),
        "holdout_accuracy_all_variants": holdout_acc_all,
        "b_star_selected": s2["b_star_selected"],
        "p4_comparisons": p4_comparisons,
        "interventions": {"P": inter_P, "T": inter_T, "Ref-XOR": inter_XOR},
        "p8_comparisons": p8_comparisons,
        "gates": {
            "P1": s2["p1_data_integrity"],
            "P2": s2["p2_nondegenerate_retrieval"],
            "P3": s2["p3_validation_headroom"],
            "P4": "PASS" if p4_all_pass else "KILL",
            "P5": "PASS" if p5_pass else "KILL",
            "P6": "PASS" if p6_pass else "KILL",
            "P7": "PASS" if p7_pass else "KILL",
            "P8": "PASS" if p8_pass else "KILL_IMPL_NOVELTY",
            "P9": "PASS",
        },
        "disposition": disposition,
        "stage3_wall_seconds": time.perf_counter() - t0,
    }
    (out_dir / "final_results.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def read_proc_vmhwm_kib() -> int:
    """Read true post-execve peak RSS (VmHWM in KiB) from /proc/self/status."""
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


# ---------------------------------------------------------------------------
# Self-Test Mode (Zero data download; exact reproduction of R42-REV theorems)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1. Exact uniform analytical witness (1,792 states, count=1)
    u_counts = np.ones(1792, dtype=np.int64)
    g0_x, g1_x = analytical_xor_fb()
    D_x = analytical_xor_decoder()

    sc_xor, s_xor, _, _, _, _ = select_profiles_and_score(
        u_counts, D_x, g0_x, g1_x, force_separation=False, canonical_smaller_on_nonjoint=True
    )
    sc_b4, s_b4, _, _, _, _ = select_profiles_and_score(
        u_counts, D_x, g0_x, g1_x, force_separation=True, canonical_smaller_on_nonjoint=True
    )
    assert sc_xor == 5632, f"Expected 5632, got {sc_xor}"
    assert sc_b4 == 5504, f"Expected 5504, got {sc_b4}"
    assert int(np.sum(s_xor != s_b4)) == 128

    # Check exact B6 GF(8) affine init (r=1) hits 3/4 = 2688/3584
    C_aff = make_vq_init(1, 32)
    hit_aff = (C_aff[:, STATE_I] == STATE_A[None, :]).astype(np.int64) + (
        C_aff[:, STATE_J] == STATE_B[None, :]
    ).astype(np.int64)
    sc_aff = int(np.max(hit_aff, axis=0).sum())
    assert sc_aff == 2688, f"Expected 2688 (3/4), got {sc_aff}"

    # Check exact optimizers on uniform witness
    km = fit_b0_key_modes(u_counts)
    pol_P = fit_interactive_family(u_counts, permutation_rows=True, force_separation=False)
    pol_T = fit_interactive_family(u_counts, permutation_rows=False, force_separation=False)
    pol_B3 = fit_interactive_family(u_counts, permutation_rows=False, force_separation=True)
    pol_B2 = fit_interactive_family(u_counts, permutation_rows=False, force_separation=False, fixed_single_fb=True)
    vq_B6 = fit_vq(u_counts, k_rows=32, key_modes=km)
    assert pol_P["train_score_int"] == 5632
    assert pol_T["train_score_int"] == 5632
    assert pol_B3["train_score_int"] == 5504
    assert pol_B2["train_score_int"] == 5248  # 41/56 * 7168
    assert vq_B6["train_score_int"] == 2688  # 3/4 * 3584

    # Check exact skew-amplification witness (p=1/2 -> 6/7=85.7143%, avoid=23/28=82.1429%, 5b=5/6=83.3333%)
    skew_counts = np.zeros(1792, dtype=np.int64)
    for x in range(1792):
        i, j, a, b = int(STATE_I[x]), int(STATE_J[x]), int(STATE_A[x]), int(STATE_B[x])
        if (a == b) or ((a ^ b) == (i ^ j)):
            skew_counts[x] = 3  # 16 states * 3 = 48 (50%)
        else:
            skew_counts[x] = 1  # 48 states * 1 = 48 (50%)
    sk_diag = compute_skew_ceilings(skew_counts)
    assert abs(sk_diag["unrestricted_interactive_ceiling"] - 6.0 / 7.0) < 1e-12
    assert abs(sk_diag["avoidance_ceiling"] - 23.0 / 28.0) < 1e-12
    assert abs(sk_diag["oneway_5b_ceiling"] - 5.0 / 6.0) < 1e-12

    # Check exact paired binomial power reproduction against R42-REV
    pw1 = exact_unconditional_paired_power(12000, 1.0 / 56.0, 1.0 / 56.0, 0.05)
    pw2 = exact_unconditional_paired_power(12000, 0.40, 1.0 / 56.0, 0.05)
    pw3 = exact_unconditional_paired_power(12000, 25.0 / 56.0, 1.0 / 56.0, 0.05)
    assert pw1 > 0.999999
    assert abs(pw2 - 0.868548) < 1e-4, f"pw2={pw2}"
    assert abs(pw3 - 0.830129) < 1e-4, f"pw3={pw3}"

    ru = resource.getrusage(resource.RUSAGE_SELF)
    vmhwm_kib = read_proc_vmhwm_kib()
    out = {
        "self_test": "PASS",
        "python_version": sys.version.split()[0],
        "uniform_P_acc": pol_P["train_acc"],
        "uniform_T_acc": pol_T["train_acc"],
        "uniform_B3_acc": pol_B3["train_acc"],
        "uniform_B2_acc": pol_B2["train_acc"],
        "uniform_B6_acc": vq_B6["train_acc"],
        "skew_unr_ceil": sk_diag["unrestricted_interactive_ceiling"],
        "skew_avoid_ceil": sk_diag["avoidance_ceiling"],
        "skew_5b_ceil": sk_diag["oneway_5b_ceiling"],
        "power_checks": {"d_1_56": pw1, "d_040": pw2, "d_25_56": pw3},
        "cpu_seconds": ru.ru_utime + ru.ru_stime,
        "wall_seconds": time.perf_counter() - t0,
        "peak_rss_vmhwm_mib": vmhwm_kib / 1024.0,
        "ru_maxrss_inherited_mib": ru.ru_maxrss / 1024.0,
    }
    print(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# Full Single-Process Pipeline (G08 strict CPU/RSS accounting)
# ---------------------------------------------------------------------------
def run_pipeline(archive_path: Path, cache_dir: Path, out_dir: Path) -> None:
    t_start = time.perf_counter()
    s1 = ingest_and_split(archive_path, cache_dir, out_dir)
    s2 = fit_and_validate(cache_dir, out_dir)
    s3 = evaluate_holdout(cache_dir, out_dir)

    ru = resource.getrusage(resource.RUSAGE_SELF)
    vmhwm_kib = read_proc_vmhwm_kib()
    cpu_sec = float(ru.ru_utime + ru.ru_stime)
    wall_sec = float(time.perf_counter() - t_start)
    peak_rss_gib = float(vmhwm_kib / (1024.0 * 1024.0))

    within_cap = (cpu_sec <= CPU_CAP_SECONDS) and (peak_rss_gib <= RSS_CAP_GIB)
    res_path = out_dir / "final_results.json"
    final_obj = json.loads(res_path.read_text())
    final_obj["resource_accounting"] = {
        "gpu_minutes": 0.0,
        "cpu_seconds": cpu_sec,
        "wall_seconds": wall_sec,
        "peak_rss_vmhwm_mib": float(vmhwm_kib / 1024.0),
        "peak_rss_vmhwm_gib": peak_rss_gib,
        "ru_maxrss_inherited_mib": float(ru.ru_maxrss / 1024.0),
        "cpu_cap_seconds": CPU_CAP_SECONDS,
        "rss_cap_gib": RSS_CAP_GIB,
        "within_authorized_cap": within_cap,
    }
    if not within_cap:
        final_obj["gates"]["P9"] = "KILL_RESOURCE_CAP_EXCEEDED"
        final_obj["disposition"] = "KILL_UNDER_AUTHORIZED_BUDGET"
    res_path.write_text(json.dumps(final_obj, indent=2) + "\n")

    print("=== R42-P1 PIPELINE COMPLETE ===")
    print(json.dumps(
        {
            "disposition": final_obj["disposition"],
            "holdout_opened": final_obj["holdout_opened"],
            "gates": final_obj["gates"],
            "resource_accounting": final_obj["resource_accounting"],
        },
        indent=2,
    ))


def main() -> None:
    ap = argparse.ArgumentParser(description="R42-P1 MSNBC Deliberate Feedback Collisions Pilot")
    ap.add_argument(
        "--stage",
        required=True,
        choices=["self_test", "ingest", "fit_and_validate", "evaluate_holdout", "run_pipeline"],
    )
    ap.add_argument("--archive", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.stage == "self_test":
        run_self_test()
    elif args.stage == "ingest":
        assert args.archive and args.cache_dir and args.out_dir
        print(json.dumps(ingest_and_split(args.archive, args.cache_dir, args.out_dir), indent=2))
    elif args.stage == "fit_and_validate":
        assert args.cache_dir and args.out_dir
        print(json.dumps(fit_and_validate(args.cache_dir, args.out_dir), indent=2))
    elif args.stage == "evaluate_holdout":
        assert args.cache_dir and args.out_dir
        print(json.dumps(evaluate_holdout(args.cache_dir, args.out_dir), indent=2))
    elif args.stage == "run_pipeline":
        assert args.archive and args.cache_dir and args.out_dir
        run_pipeline(args.archive, args.cache_dir, args.out_dir)


if __name__ == "__main__":
    main()
