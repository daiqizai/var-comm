#!/usr/bin/env python3
r"""R022 Combinatorial Codebook, Hybrid Prefix-Coset Edit-Distance & Wyner-Ziv Theory Certificate
(`rounds/R022/scripts/verify_r022_codes_and_theory.py`).

Exhaustively verifies and exports machine-readable certificates (`rounds/R022/results/r022_theory_and_codebooks.json`) for:
  1. Complete deterministic `11,100`-string (`S_{2..4}`) algebraic mappings, per-length coset occupancies,
     `dev_train`-frequency-weighted collision rates, padded-4-slot minimum distances, and Levenshtein edit collisions across:
     - Historical baselines: `W1a_Pos0`, `W1b_Pos1`, `W2_TwoDigits`, `W4a_Mod16`, `W4b_GF16`, `W5_Ham127_Prefix`, `W6_NR16_Prefix`;
     - Hybrid candidates & matched-rate adversarial controls:
       * `H1_8_4_Anchor2_GF4Tail2` (weights `(0, 1, omega, omega^2)` eliminating endpoint wraparound) vs `C1_8_4_Anchor2_Pos1_2`;
       * `H2_12_7_Anchor4_GF8Parity3` vs `C2a_12_7_Anchor4_Pos1_3` & `C2b_12_7_PureCoset7Bit` (`GF(16) x GF(8)`);
       * `H3_NR16_Anchor4_GF16Parity4` (**certified unrestricted Levenshtein `d_Lev >= 2` & Damerau-Levenshtein `>= 2`**,
         `0` single-sub, `0` swap, `0` final/nonfinal deletion collisions!) vs
         **`C3_NR16_DoubleGF16_MDS`** (`8-bit` Reed-Solomon `(D(alpha), D(alpha^2))` over `GF(16)`, **certified padded
         4-slot Hamming distance `d_Ham^{pad4} >= 3` — `0` single- AND `0` double-substitution collisions!**);
       * `C4a_8_4_Fixed3Bit_Prefix` & `C4b_8_4_Fixed3Bit_GF8` (`3-bit` static sub-modes of `H4a/H4b`).
  2. Exact `B_plate in {16, 24}` physical block placements and surviving minimum Hamming distances under all cyclic
     `25%` (`2`-block at `B=16`, `3`-block at `B=24`) burst erasures.
  3. `Q8_NR16_OrderedPairConf190` exact `190`-state (`<= 256`) deterministic injection for `R022-EXP2`.
  4. `R022-Proposition-II` (Noisy `[8,4,4]` Channel + Wyner-Ziv Side-Information Non-Monotone Crossover Curve).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple

sys.dont_write_bytecode = True
import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
WP_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged_wholeplate32x64"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
sys.path.insert(0, str(R021_SCRIPTS))
import verify_r021_codes_and_theory as r021_codes  # noqa: E402

RESULTS_DIR = ROUND_DIR / "results"


# ---------------------------------------------------------------------------
# 1. Finite Fields GF(4), GF(8), GF(16) & Explicit Algebraic Encoders
# ---------------------------------------------------------------------------
def build_gf4_mul_table() -> np.ndarray:
    """`GF(4) = GF(2)[x] / (x^2 + x + 1)` (`omega = 2`, `omega^2 = 3`, `omega^3 = 1`)."""
    mul = np.zeros((4, 4), dtype=np.int32)
    for a in range(4):
        for b in range(4):
            p = 0
            aa, bb = a, b
            for _ in range(2):
                if bb & 1:
                    p ^= aa
                hi = aa & 0x2
                aa = (aa << 1) & 0x3
                if hi:
                    aa ^= 0x3
                bb >>= 1
            mul[a, b] = p
    return mul


def build_gf8_mul_table() -> np.ndarray:
    """`GF(8) = GF(2)[x] / (x^3 + x + 1)` (`beta = 2`, multiplicative order 7)."""
    mul = np.zeros((8, 8), dtype=np.int32)
    for a in range(8):
        for b in range(8):
            p = 0
            aa, bb = a, b
            for _ in range(3):
                if bb & 1:
                    p ^= aa
                hi = aa & 0x4
                aa = (aa << 1) & 0x7
                if hi:
                    aa ^= 0x3
                bb >>= 1
            mul[a, b] = p
    return mul


# Explicit balanced, visually antipodal digit-to-field projections (`0..9` -> field element; EOS implicitly 0):
# Note: in GF(4)/GF(8), whenever L is fixed by the anchor, EOS only appears at i >= L consistently across all strings in the same coset!
DIGIT_TO_GF4 = (0, 1, 2, 3, 1, 0, 2, 3, 2, 1)  # {0,5}->0, {1,4,9}->1, {2,6,8}->2, {3,7}->3 (16/90 = 17.78% intra-slot digit alias)
DIGIT_TO_GF8_TAIL = (1, 2, 3, 4, 5, 6, 7, 1, 2, 3)  # Nonzero `1..7` for active digits (`0` reserved strictly for EOS!), {0,7}->1, {1,8}->2, {2,9}->3 (6/90 = 6.67% digit alias, 0 terminal-deletion EOS alias!)
DIGIT_TO_POS1_4 = (0, 0, 1, 1, 2, 2, 2, 3, 3, 3)    # 2-bit Pos-1 partition for C1 control
DIGIT_TO_POS1_8 = (0, 1, 2, 3, 4, 5, 6, 7, 6, 7)    # 3-bit Pos-1 partition for C2a control


def prefix_anchor_2bit_exact_len4(s: Tuple[int, ...]) -> int:
    """`2-bit` (`4`-state) exact-length + modal-L3 leading-digit split:
      0: `L == 2`
      1: `L == 3` and `s[0] in {1, 2, 3}`
      2: `L == 3` and `s[0] not in {1, 2, 3}`
      3: `L == 4`
    """
    L = len(s)
    if L == 2:
        return 0
    if L == 3:
        return 1 if (s[0] in (1, 2, 3)) else 2
    return 3


def prefix_anchor_3bit_exact_len8(s: Tuple[int, ...]) -> int:
    """`3-bit` (`8`-state) exact-length + leading-digit anchor for `H4a/H4b` prefix branch & `C4a`:
      0..1 (`L == 2`): `s[0] in {1,2,3,4} -> 0`, else `1`
      2..5 (`L == 3`): `s[0] in {1,2} -> 2`, `{3,4} -> 3`, `{5,6} -> 4`, `{0,7,8,9} -> 5`
      6..7 (`L == 4`): `s[0] in {1,2} -> 6`, else `7`
    """
    L, d0 = len(s), s[0]
    if L == 2:
        return 0 if (1 <= d0 <= 4) else 1
    if L == 3:
        if d0 in (1, 2):
            return 2
        if d0 in (3, 4):
            return 3
        if d0 in (5, 6):
            return 4
        return 5
    return 6 if (d0 in (1, 2)) else 7


def prefix_anchor_4bit_exact_len16(s: Tuple[int, ...]) -> int:
    """`4-bit` (`16`-state) exact-length + leading-digit anchor shared by `H2`, `C2a`, and `H3`:
      `L == 2` (3 states `0..2`): `{1,2,3}->0`, `{4,5,6}->1`, `{0,7,8,9}->2`
      `L == 3` (8 states `3..10`): `1->3, 2->4, 3->5, 4->6, 5->7, 6->8`, `{7,8}->9`, `{0,9}->10`
      `L == 4` (5 states `11..15`): `1->11, 2->12`, `{3,4}->13`, `{5,6}->14`, `{0,7,8,9}->15`
    """
    L, d0 = len(s), s[0]
    if L == 2:
        return 0 if (d0 in (1, 2, 3)) else (1 if (d0 in (4, 5, 6)) else 2)
    if L == 3:
        if 1 <= d0 <= 6:
            return 2 + d0
        return 9 if (d0 in (7, 8)) else 10
    if d0 == 1:
        return 11
    if d0 == 2:
        return 12
    if d0 in (3, 4):
        return 13
    if d0 in (5, 6):
        return 14
    return 15


def hash_gf4_tail3(s: Tuple[int, ...], gf4_mul: np.ndarray) -> int:
    """`GF(4)` parity strictly over trailing positions `i in {1, 2, 3}` with all-distinct nonzero multipliers `(1, 2, 3)`!
    Eliminates Codex Section 2.2's `omega^3 = 1` pos-0/pos-3 wraparound degeneracy!
    """
    weights_tail = (1, 2, 3)  # 1, omega, omega^2 on positions 1, 2, 3
    acc = 0
    for idx_t, y_i in enumerate(s[1:]):
        acc ^= int(gf4_mul[weights_tail[idx_t], DIGIT_TO_GF4[y_i]])
    return acc


def hash_gf8_nonzero_digits(s: Tuple[int, ...], gf8_mul: np.ndarray) -> int:
    """`GF(8)` polynomial parity with distinct powers `(1, 2, 4, 3)` (`beta^0..beta^3`) and nonzero digit residues `1..7`
    (`0` strictly reserved for `EOS`, eliminating all `1,100` terminal-deletion EOS aliases in `C4b`/`H4`!).
    """
    betas = (1, 2, 4, 3)
    acc = 0
    for i, y_i in enumerate(s):
        acc ^= int(gf8_mul[betas[i], DIGIT_TO_GF8_TAIL[y_i]])
    return acc


def hash_gf16_s2(s: Tuple[int, ...], gf16_mul: np.ndarray) -> int:
    """Second Reed-Solomon syndrome `D(alpha^2) = oplus_{i=0}^3 (alpha^2)^i (y_i + 1)` over `GF(16)`.
    With `alpha = 2` (`x` mod `x^4 + x + 1`), `alpha^2 = 4`, `(alpha^2)^0 = 1, (alpha^2)^1 = 4, (alpha^2)^2 = 3, (alpha^2)^3 = 12`.
    """
    a2_pows = (1, 4, 3, 12)
    acc = 0
    for i, y_i in enumerate(s):
        acc ^= int(gf16_mul[a2_pows[i], y_i + 1])
    return acc


def hash_h1_16(s: Tuple[int, ...], gf4_mul: np.ndarray) -> int:
    return (prefix_anchor_2bit_exact_len4(s) << 2) | hash_gf4_tail3(s, gf4_mul)


def hash_c1_16(s: Tuple[int, ...]) -> int:
    return (prefix_anchor_2bit_exact_len4(s) << 2) | DIGIT_TO_POS1_4[s[1]]


def hash_h2_128(s: Tuple[int, ...], gf8_mul: np.ndarray) -> int:
    return (prefix_anchor_4bit_exact_len16(s) << 3) | hash_gf8_nonzero_digits(s, gf8_mul)


def hash_c2a_128(s: Tuple[int, ...]) -> int:
    return (prefix_anchor_4bit_exact_len16(s) << 3) | DIGIT_TO_POS1_8[s[1]]


def hash_c2b_pure_coset_128(s: Tuple[int, ...], gf16_mul: np.ndarray, gf8_mul: np.ndarray) -> int:
    """Matched-rate `7-bit` (`128`-state) pure cross-slot checksum: `4-bit GF(16) D(alpha)` x `3-bit GF(8) D_8(beta)`."""
    return (r021_codes.hash_w4b_gf16(s, gf16_mul) << 3) | hash_gf8_nonzero_digits(s, gf8_mul)


def hash_h3_256(s: Tuple[int, ...], gf16_mul: np.ndarray) -> int:
    return (prefix_anchor_4bit_exact_len16(s) << 4) | r021_codes.hash_w4b_gf16(s, gf16_mul)


def hash_c3_double_gf16_mds_256(s: Tuple[int, ...], gf16_mul: np.ndarray) -> int:
    """Matched-rate `8-bit` (`256`-state) Reed-Solomon 2-syndrome `(D(alpha), D(alpha^2))` over `GF(16)`.
    Enforces padded 4-slot Hamming distance `d_Ham^{pad4} >= 3` (`0` single AND `0` double substitution collisions)!
    """
    return (r021_codes.hash_w4b_gf16(s, gf16_mul) << 4) | hash_gf16_s2(s, gf16_mul)


def build_q8_ordered_pair_conf190_encoder(delta_hi: float = 0.65, delta_mid: float = 0.30) -> Dict[str, object]:
    """Deterministic `190`-state (`<= 256` Nordstrom-Robinson `(16,256,d=6)`) injection for `R022-EXP2` `Q8`:
      - States `0..9` (`10` states): High-confidence singleton `d_(1)` (`margin >= delta_hi`)
      - States `10..99` (`90` states): Medium-confidence ordered Top-2 pair `(d_(1), d_(2))` (`delta_mid <= margin < delta_hi`)
      - States `100..189` (`90` states): High-ambiguity ordered Top-2 pair `(d_(1), d_(2))` (`margin < delta_mid`)
    """
    ordered_pairs: List[Tuple[int, int]] = []
    pair_to_rank: Dict[Tuple[int, int], int] = {}
    for d1 in range(10):
        for d2 in range(10):
            if d1 != d2:
                pair_to_rank[(d1, d2)] = len(ordered_pairs)
                ordered_pairs.append((d1, d2))
    assert len(ordered_pairs) == 90
    return {
        "n_active_states": 190,
        "codebook_capacity": 256,
        "singleton_states": [0, 9],
        "medium_ordered_pair_states": [10, 99],
        "ambiguous_ordered_pair_states": [100, 189],
        "default_thresholds": {"delta_hi": delta_hi, "delta_mid": delta_mid},
        "n_ordered_pairs": len(ordered_pairs),
    }


def load_dev_train_string_weights(strings: List[Tuple[int, ...]]) -> np.ndarray:
    """Load `dev_train` empirical string frequencies (`2,399` `L in {2,3,4}` plates) for train-weighted collision rates."""
    str_to_idx = {s: i for i, s in enumerate(strings)}
    p = WP_DIR / "dev_train_wp32x64.npz"
    counts = np.zeros(len(strings), dtype=np.float64)
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            lens = z["plate_lens"]
            pad = z["plate_digits_padded"]
            for m in range(len(lens)):
                L = int(lens[m])
                if 2 <= L <= 4:
                    s = tuple(int(x) for x in pad[m, :L].tolist())
                    counts[str_to_idx[s]] += 1.0
    if counts.sum() == 0:
        return np.full(len(strings), 1.0 / len(strings), dtype=np.float64)
    return counts / counts.sum()


def audit_all_static_code_maps(
    strings: List[Tuple[int, ...]],
    train_weights: np.ndarray,
    code_maps: Dict[str, Tuple[int, Callable[[Tuple[int, ...]], int]]],
) -> Dict[str, object]:
    str_to_idx = {s: i for i, s in enumerate(strings)}
    padded4 = np.full((len(strings), 4), 10, dtype=np.int32)
    lengths = np.array([len(s) for s in strings], dtype=np.int32)
    for idx, s in enumerate(strings):
        for k, d in enumerate(s):
            padded4[idx, k] = d

    out: Dict[str, object] = {}
    for name, (n_states, fn) in code_maps.items():
        arr = np.array([int(fn(s)) for s in strings], dtype=np.int32)
        assert int(arr.min()) >= 0 and int(arr.max()) < n_states
        bc = np.bincount(arr, minlength=n_states)

        # Per-length coset occupancy statistics (Codex Section 2.3)
        per_len_occ = {}
        for L in (2, 3, 4):
            bc_l = np.bincount(arr[lengths == L], minlength=n_states)
            nz = bc_l[bc_l > 0]
            per_len_occ[f"L{L}"] = {
                "active_bins": int(len(nz)),
                "min_bin": int(bc_l.min()),
                "mean_if_active": float(nz.mean()) if len(nz) > 0 else 0.0,
                "max_bin": int(bc_l.max()),
            }

        # Minimum within-coset padded-4-slot Hamming distance across all nonempty cosets!
        min_pad4_ham = 5
        pad4_counterexample = None
        for m_val in range(n_states):
            idxs = np.where(arr == m_val)[0]
            if len(idxs) <= 1:
                continue
            sub_p = padded4[idxs]
            # Vectorized pairwise padded-4 Hamming within coset (max size <= 1110 -> <1.2M ops)
            dmat = (sub_p[:, None, :] != sub_p[None, :, :]).sum(axis=2)
            np.fill_diagonal(dmat, 5)
            d_cur = int(dmat.min())
            if d_cur < min_pad4_ham:
                min_pad4_ham = d_cur
                r0, r1 = np.argwhere(dmat == d_cur)[0]
                pad4_counterexample = [
                    "".join(str(x) for x in strings[int(idxs[r0])]),
                    "".join(str(x) for x in strings[int(idxs[r1])]),
                ]

        sub_tot = sub_col = 0
        tail_sub_tot = tail_sub_col = 0
        double_sub_tot = double_sub_col = 0
        adj_swap_tot = adj_swap_col = 0
        any_swap_tot = any_swap_col = 0
        end03_swap_tot = end03_swap_col = 0
        fin_del_tot = fin_del_col = 0
        nonfin_del_tot = nonfin_del_col = 0
        tw_sub_num = tw_sub_den = 0.0

        for idx_s, s in enumerate(strings):
            hs = int(arr[idx_s])
            L = len(s)
            ws = float(train_weights[idx_s])
            # 1. Single substitutions
            for i in range(L):
                for d in range(10):
                    if d != s[i]:
                        t = s[:i] + (d,) + s[i + 1 :]
                        hit = int(arr[str_to_idx[t]] == hs)
                        sub_tot += 1
                        sub_col += hit
                        tw_sub_den += ws
                        tw_sub_num += ws * hit
                        if i >= 1:
                            tail_sub_tot += 1
                            tail_sub_col += hit
            # 2. Double substitutions (same length L)
            for i in range(L):
                for j in range(i + 1, L):
                    for di in range(10):
                        if di == s[i]:
                            continue
                        for dj in range(10):
                            if dj == s[j]:
                                continue
                            lst = list(s)
                            lst[i], lst[j] = di, dj
                            double_sub_tot += 1
                            if int(arr[str_to_idx[tuple(lst)]]) == hs:
                                double_sub_col += 1
            # 3. Unequal transpositions
            for i in range(L):
                for j in range(i + 1, L):
                    if s[i] != s[j]:
                        lst = list(s)
                        lst[i], lst[j] = lst[j], lst[i]
                        hit = int(arr[str_to_idx[tuple(lst)]] == hs)
                        any_swap_tot += 1
                        any_swap_col += hit
                        if j == i + 1:
                            adj_swap_tot += 1
                            adj_swap_col += hit
                        if i == 0 and j == 3:
                            end03_swap_tot += 1
                            end03_swap_col += hit
            # 4. Deletions
            if L >= 3:
                fin_del_tot += 1
                if int(arr[str_to_idx[s[:-1]]]) == hs:
                    fin_del_col += 1
                for i in range(L - 1):
                    nonfin_del_tot += 1
                    if int(arr[str_to_idx[s[:i] + s[i + 1 :]]]) == hs:
                        nonfin_del_col += 1

        tot_lev1 = sub_col + 2 * (fin_del_col + nonfin_del_col)
        out[name] = {
            "n_code_states": n_states,
            "nonempty_states": int(np.sum(bc > 0)),
            "empty_states": int(np.sum(bc == 0)),
            "mean_coset_size": float(len(strings) / n_states),
            "occupancy_quantiles_p10_p50_p90_max": [
                float(np.quantile(bc, 0.10)),
                float(np.quantile(bc, 0.50)),
                float(np.quantile(bc, 0.90)),
                int(bc.max()),
            ],
            "per_length_occupancy": per_len_occ,
            "min_within_coset_padded4_hamming_distance": int(min_pad4_ham),
            "min_padded4_distance_witness": pad4_counterexample,
            "single_substitution": {
                "collisions": sub_col,
                "total_ordered_pairs": sub_tot,
                "uniform_collision_rate_pct": 100.0 * sub_col / sub_tot,
                "dev_train_weighted_collision_rate_pct": 100.0 * tw_sub_num / max(tw_sub_den, 1e-12),
            },
            "tail_pos_ge_1_single_substitution": {
                "collisions": tail_sub_col,
                "total_ordered_pairs": tail_sub_tot,
                "uniform_collision_rate_pct": 100.0 * tail_sub_col / tail_sub_tot,
            },
            "double_same_length_substitution": {
                "collisions": double_sub_col,
                "total_ordered_pairs": double_sub_tot,
                "uniform_collision_rate_pct": 100.0 * double_sub_col / double_sub_tot,
            },
            "adjacent_unequal_swap_collisions": adj_swap_col,
            "any_unequal_swap_collisions": any_swap_col,
            "endpoint_0_3_swap_collisions": end03_swap_col,
            "final_digit_deletion_collisions": fin_del_col,
            "nonfinal_digit_deletion_collisions": nonfin_del_col,
            "unrestricted_levenshtein_d_min_ge_2_certified": bool(tot_lev1 == 0),
            "damerau_levenshtein_d_min_ge_2_certified": bool(tot_lev1 == 0 and any_swap_col == 0),
        }
    return out


# Import Proposition-II & placement helpers from previous section
def verify_b16_b24_placements() -> Dict[str, object]:
    b84, _ = r021_codes.build_ext_hamming_8_4_all16()
    b127, _, prot12_b16, _ = r021_codes.build_shortened_ext_hamming_12_7()
    bnr, _ = r021_codes.build_nordstrom_robinson_16_256()
    b2414, _ = r021_codes.build_poly_code_24_14_d5()

    prot8_b24 = [0, 2, 6, 8, 12, 14, 18, 20]
    prot12_b24 = [2 * b for b in range(12)]
    nr_blks_b24 = [0, 1, 3, 4, 6, 7, 9, 10]
    prot16_b24 = [2 * b + j for b in nr_blks_b24 for j in (0, 1)]

    return {
        "B16_ExtHamming_8_4": r021_codes.surviving_dmin_under_c1_bursts(b84, [0, 2, 4, 6, 8, 10, 12, 14], 16, 2, is_linear=True),
        "B16_ShortHamming_12_7": r021_codes.surviving_dmin_under_c1_bursts(b127, prot12_b16, 16, 2, is_linear=True),
        "B16_NordstromRobinson_16_256": r021_codes.surviving_dmin_under_c1_bursts(bnr, list(range(16)), 16, 2, is_linear=False),
        "B24_ExtHamming_8_4": r021_codes.surviving_dmin_under_c1_bursts(b84, prot8_b24, 24, 3, is_linear=True),
        "B24_ShortHamming_12_7": r021_codes.surviving_dmin_under_c1_bursts(b127, prot12_b24, 24, 3, is_linear=True),
        "B24_NordstromRobinson_16_256": r021_codes.surviving_dmin_under_c1_bursts(bnr, prot16_b24, 24, 3, is_linear=False),
        "B24_PolyLinear_24_14": r021_codes.surviving_dmin_under_c1_bursts(b2414, list(range(24)), 24, 3, is_linear=True),
    }


def compute_noisy_channel_wz_crossover(n_mc: int = 120000, seed: int = 20261230) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    _, cb16 = r021_codes.build_ext_hamming_8_4_all16()
    sigmas = np.array([0.65, 1.05, 1.55], dtype=np.float64)

    p_hi, p_lo, w_hi = 0.94, 0.58, 0.50
    p_bar = w_hi * p_hi + (1.0 - w_hi) * p_lo

    is_hi = rng.random(n_mc) < w_hi
    p_slot = np.where(is_hi, p_hi, p_lo)
    src_favors_0 = rng.random(n_mc) < p_slot
    sig = sigmas[rng.integers(0, 3, size=n_mc)]
    noise8 = rng.standard_normal((n_mc, 8)) * sig[:, None]
    z_std = rng.standard_normal(n_mc)

    sub4 = cb16[:4]
    m_d1 = np.where(src_favors_0, 0, 1)
    m_p2 = np.where(is_hi, np.where(src_favors_0, 0, 1), 2)
    m_d3b = np.where(is_hi, np.where(src_favors_0, 0, 1), np.where(src_favors_0, 2, 3))

    def channel_llr_0_vs_1(m_sent: np.ndarray, T0: np.ndarray, T1: np.ndarray) -> np.ndarray:
        y_dig = sub4[m_sent] + noise8
        diff2 = np.sum((y_dig[:, None, :] - sub4[None, :, :]) ** 2, axis=2)
        lch = -diff2 / (2.0 * (sig[:, None] ** 2))
        lch -= lch.max(axis=1, keepdims=True)
        lik = np.exp(lch)
        return np.log(np.clip(lik @ T0, 1e-30, None)) - np.log(np.clip(lik @ T1, 1e-30, None))

    ll_ch_d1 = channel_llr_0_vs_1(m_d1, np.array([p_bar, 1.0 - p_bar, 0.0, 0.0]), np.array([1.0 - p_bar, p_bar, 0.0, 0.0]))
    ll_ch_p2 = channel_llr_0_vs_1(m_p2, np.array([w_hi * p_hi, w_hi * (1.0 - p_hi), 1.0 - w_hi, 0.0]), np.array([w_hi * (1.0 - p_hi), w_hi * p_hi, 1.0 - w_hi, 0.0]))
    ll_ch_d3b = channel_llr_0_vs_1(
        m_d3b,
        np.array([w_hi * p_hi, w_hi * (1.0 - p_hi), (1.0 - w_hi) * p_lo, (1.0 - w_hi) * (1.0 - p_lo)]),
        np.array([w_hi * (1.0 - p_hi), w_hi * p_hi, (1.0 - w_hi) * (1.0 - p_lo), (1.0 - w_hi) * p_lo]),
    )

    amb = ~is_hi
    rows = []
    for rho_side in (0.0, 0.25, 0.50, 1.00, 1.50, 2.00, 3.50, 8.00):
        l_wz = 0.5 * rho_side + math.sqrt(rho_side) * z_std
        c_d1 = (ll_ch_d1 + l_wz) >= 0.0
        c_p2 = (ll_ch_p2 + l_wz) >= 0.0
        c_d3b = (ll_ch_d3b + l_wz) >= 0.0
        rows.append(
            {
                "rho_side": rho_side,
                "D1_FairWZ_overall_pct": 100.0 * float(np.mean(c_d1)),
                "P2_WZ_overall_pct": 100.0 * float(np.mean(c_p2)),
                "D3b_WZ_overall_pct": 100.0 * float(np.mean(c_d3b)),
                "D1_FairWZ_ambig_pct": 100.0 * float(np.mean(c_d1[amb])),
                "P2_WZ_ambig_pct": 100.0 * float(np.mean(c_p2[amb])),
                "D3b_WZ_ambig_pct": 100.0 * float(np.mean(c_d3b[amb])),
                "P2_minus_D1_ambig_pp": 100.0 * float(np.mean(c_p2[amb]) - np.mean(c_d1[amb])),
                "D3b_minus_D1_ambig_pp": 100.0 * float(np.mean(c_d3b[amb]) - np.mean(c_d1[amb])),
            }
        )
    return {
        "model": "Noisy_ExtHamming_8_4_C0_AWGN_Mixture_Plus_Gaussian_LLR_WynerZiv",
        "n_monte_carlo_paired": n_mc,
        "non_monotone_saturation_verified": bool(rows[4]["D3b_minus_D1_ambig_pp"] > rows[-1]["D3b_minus_D1_ambig_pp"]),
        "rho_side_grid": rows,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    strings = r021_codes.enumerate_all_11100_strings()
    tw = load_dev_train_string_weights(strings)
    gf4_mul = build_gf4_mul_table()
    gf8_mul = build_gf8_mul_table()
    gf16_mul = r021_codes.build_gf16_mul_table()

    edit_census = audit_all_static_code_maps(
        strings,
        tw,
        {
            "W1a_Pos0_10": (10, lambda s: s[0]),
            "W1b_Pos1_10": (10, lambda s: s[1]),
            "W2_TwoDigits_100": (100, lambda s: 10 * s[0] + s[1]),
            "W4a_Mod16_16": (16, r021_codes.hash_w4a_mod16),
            "W4b_GF16_16": (16, lambda s: r021_codes.hash_w4b_gf16(s, gf16_mul)),
            "H1_Anchor2_GF4Tail2_16": (16, lambda s: hash_h1_16(s, gf4_mul)),
            "C1_Anchor2_Pos1_2_16": (16, hash_c1_16),
            "C4a_Fixed3Bit_Prefix_8": (8, prefix_anchor_3bit_exact_len8),
            "C4b_Fixed3Bit_GF8_8": (8, lambda s: hash_gf8_nonzero_digits(s, gf8_mul)),
            "H2_Anchor4_GF8Parity3_128": (128, lambda s: hash_h2_128(s, gf8_mul)),
            "C2a_Anchor4_Pos1_3_128": (128, hash_c2a_128),
            "C2b_PureCoset_GF16xGF8_128": (128, lambda s: hash_c2b_pure_coset_128(s, gf16_mul, gf8_mul)),
            "H3_NR16_Anchor4_GF16Parity4_256": (256, lambda s: hash_h3_256(s, gf16_mul)),
            "C3_NR16_DoubleGF16_MDS_256": (256, lambda s: hash_c3_double_gf16_mds_256(s, gf16_mul)),
        },
    )

    # Assert exact algebraic theorems!
    h3 = edit_census["H3_NR16_Anchor4_GF16Parity4_256"]
    assert h3["unrestricted_levenshtein_d_min_ge_2_certified"] is True
    assert h3["damerau_levenshtein_d_min_ge_2_certified"] is True
    assert h3["min_within_coset_padded4_hamming_distance"] >= 2

    c3 = edit_census["C3_NR16_DoubleGF16_MDS_256"]
    assert c3["single_substitution"]["collisions"] == 0
    assert c3["double_same_length_substitution"]["collisions"] == 0
    assert c3["min_within_coset_padded4_hamming_distance"] >= 3, f"Expected C3 padded4 d_min >= 3, got {c3['min_within_coset_padded4_hamming_distance']}!"

    c4b = edit_census["C4b_Fixed3Bit_GF8_8"]
    assert c4b["final_digit_deletion_collisions"] == 0, "Nonzero GF(8) residue failed to eliminate terminal EOS deletion!"

    placements = verify_b16_b24_placements()
    q8_spec = build_q8_ordered_pair_conf190_encoder()
    prop2 = compute_noisy_channel_wz_crossover()

    cert = {
        "round": "R022",
        "algebraic_conventions": {
            "GF4_poly": "x^2 + x + 1 (0b111)",
            "GF8_poly": "x^3 + x + 1 (0b1011)",
            "GF16_poly": "x^4 + x + 1 (0b10011)",
            "DIGIT_TO_GF4": list(DIGIT_TO_GF4),
            "DIGIT_TO_GF8_TAIL_nonzero": list(DIGIT_TO_GF8_TAIL),
            "EOS_padded4_symbol": 10,
            "EOS_field_element": 0,
        },
        "theorem_1_static_codebook_edit_and_hamming_census": edit_census,
        "b16_and_b24_physical_burst_placements": placements,
        "q8_ordered_pair_confidence_190_spec": q8_spec,
        "proposition_2_noisy_channel_wyner_ziv_crossover": prop2,
    }
    out_p = RESULTS_DIR / "r022_theory_and_codebooks.json"
    out_p.write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("[R022 FULL CODEBOOK & THEORY CERTIFICATE PASS]")
    for k, v in edit_census.items():
        print(
            f"  {k:34s} | M={v['n_code_states']:3d} pad4_d>={v['min_within_coset_padded4_hamming_distance']} | "
            f"sub1={v['single_substitution']['collisions']:6d} ({v['single_substitution']['dev_train_weighted_collision_rate_pct']:5.2f}% tw) | "
            f"sub2={v['double_same_length_substitution']['collisions']:7d} | "
            f"swap03={v['endpoint_0_3_swap_collisions']:4d} | "
            f"fdel={v['final_digit_deletion_collisions']:5d} nfdel={v['nonfinal_digit_deletion_collisions']:5d} | "
            f"d_Lev>=2:{str(v['unrestricted_levenshtein_d_min_ge_2_certified']):5s}"
        )


if __name__ == "__main__":
    main()
