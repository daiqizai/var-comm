"""Asset-free pure-CPU mathematical & protocol unit tests for Route B (`Swin-NQ + UCLR + SC-PBA`)."""
from __future__ import annotations

import math
import numpy as np

_FACT16 = [math.factorial(i) for i in range(16)]


def _build_rm14_codebook() -> np.ndarray:
    cols = np.arange(16, dtype=np.uint8)
    g_mat = np.stack([
        np.ones(16, dtype=np.uint8),
        (cols >> 3) & 1,
        (cols >> 2) & 1,
        (cols >> 1) & 1,
        cols & 1,
    ], axis=0)
    msgs = ((np.arange(32, dtype=np.uint8)[:, None] >> np.arange(4, -1, -1)) & 1).astype(np.uint8)
    c_bits = (msgs @ g_mat) & 1
    return c_bits, (1.0 - 2.0 * c_bits.astype(np.float32))


def _encode_perm16_lehmer45(perm16: list[int]) -> np.ndarray:
    pool = list(range(16))
    val = 0
    for i in range(16):
        idx = pool.index(int(perm16[i]))
        val += idx * _FACT16[15 - i]
        pool.pop(idx)
    return np.array([(val >> (44 - b)) & 1 for b in range(45)], dtype=np.uint8)


def _decode_perm16_lehmer45(bits45: np.ndarray) -> list[int]:
    val = 0
    for b in range(45):
        val = (val << 1) | int(bits45[b] & 1)
    val = val % math.factorial(16)
    pool = list(range(16))
    perm = []
    for i in range(16):
        idx, val = divmod(val, _FACT16[15 - i])
        perm.append(pool.pop(int(idx)))
    return perm


def _solve_dp_exact_1d(e_gb: np.ndarray, k_up: int) -> tuple[np.ndarray, float]:
    g_num = e_gb.shape[0]
    inf = 1e30
    dp = np.full((g_num + 1, k_up + 1), inf, dtype=np.float64)
    choice = np.zeros((g_num + 1, k_up + 1), dtype=np.int64)
    dp[0, 0] = 0.0
    for g in range(1, g_num + 1):
        for k in range(k_up + 1):
            best_v, best_j = inf, 0
            for j in range(min(3, k) + 1):
                cand = dp[g - 1, k - j] + float(e_gb[g - 1, j])
                if cand < best_v:
                    best_v, best_j = cand, j
            dp[g, k] = best_v
            choice[g, k] = best_j
    b_opt = np.ones(g_num, dtype=np.int64)
    rem = k_up
    for g in range(g_num, 0, -1):
        j = int(choice[g, rem])
        b_opt[g - 1] = 1 + j
        rem -= j
    return b_opt, float(dp[g_num, k_up])


def test_dyadic_prefix_nesting_and_pam_energy() -> None:
    rng = np.random.default_rng(20261221)
    v = np.clip(rng.uniform(0.0, 1.0, size=20000), 0.0, 1.0 - 1e-7)
    k4 = np.floor(16.0 * v).astype(np.int64)
    for b in (1, 2, 3, 4):
        L = 1 << b
        kb_shift = k4 >> (4 - b)
        kb_direct = np.floor(float(L) * v).astype(np.int64)
        assert np.array_equal(kb_shift, kb_direct)
        sc = math.sqrt(2.0 * (L * L - 1.0) / 3.0)
        pam = np.array([(2.0 * k - (L - 1.0)) / sc for k in range(L)], dtype=np.float64)
        # Uniform 1D PAM average energy is 0.5, so 2D complex QAM average energy is 1.0
        assert abs(float(np.mean(pam ** 2)) - 0.5) < 1e-12


def test_lehmer45_permutation_roundtrip_and_total_safety() -> None:
    rng = np.random.default_rng(77)
    for extreme in [list(range(16)), list(range(15, -1, -1))]:
        assert _decode_perm16_lehmer45(_encode_perm16_lehmer45(extreme)) == extreme
    for _ in range(500):
        p = rng.permutation(16).tolist()
        assert _decode_perm16_lehmer45(_encode_perm16_lehmer45(p)) == p
    # Arbitrary corrupted 45-bit pattern still maps to a valid permutation of {0..15}
    for _ in range(200):
        bad_bits = rng.integers(0, 2, size=45, dtype=np.uint8)
        dec = _decode_perm16_lehmer45(bad_bits)
        assert sorted(dec) == list(range(16))


def test_rm14_min_distance_8_and_error_correction() -> None:
    c_bits, bpsk = _build_rm14_codebook()
    assert c_bits.shape == (32, 16)
    min_d = 16
    for i in range(32):
        for j in range(i + 1, 32):
            d = int(np.sum(c_bits[i] != c_bits[j]))
            min_d = min(min_d, d)
    assert min_d == 8
    # Since d_min = 8, up to 3 hard bit flips are 100% uniquely corrected by ML correlation
    rng = np.random.default_rng(99)
    for msg in range(32):
        rx = bpsk[msg].copy()
        flip_idx = rng.choice(16, size=3, replace=False)
        rx[flip_idx] *= -1.0
        ml_hat = int(np.argmax(bpsk @ rx))
        assert ml_hat == msg


def test_convex_topk_matches_exact_dp() -> None:
    rng = np.random.default_rng(1234)
    # Base strictly decreasing & strictly convex distortion prototype
    d_proto = np.array([0.145, 0.052, 0.019, 0.007], dtype=np.float64)
    for _ in range(40):
        weights = rng.uniform(0.15, 5.0, size=16)
        scales = rng.uniform(0.6, 1.8, size=16)
        e_gb = (weights * scales)[:, None] * d_proto[None, :]
        deltas = e_gb[:, :-1] - e_gb[:, 1:]  # [16, 3], strictly decreasing per row
        assert np.all(deltas[:, 0] > deltas[:, 1]) and np.all(deltas[:, 1] > deltas[:, 2]) and np.all(deltas[:, 2] > 0)
        flat = deltas.reshape(-1)
        for k_up in range(0, 49):
            _, dp_val = _solve_dp_exact_1d(e_gb, k_up)
            if k_up == 0:
                b_tk = np.ones(16, dtype=np.int64)
            elif k_up == 48:
                b_tk = np.full(16, 4, dtype=np.int64)
            else:
                top_idx = np.argpartition(-flat, k_up - 1)[:k_up]
                mask = np.zeros(48, dtype=np.int64)
                mask[top_idx] = 1
                b_tk = 1 + mask.reshape(16, 3).sum(axis=-1)
            tk_val = float(sum(e_gb[g, b_tk[g] - 1] for g in range(16)))
            assert abs(tk_val - dp_val) < 1e-12


def test_permonly_9word_rm14_packing_and_embedded_backbone() -> None:
    # 1. Verify minimal 45-bit permutation-only header fits in exact 9 x RM(1,4) words (72 QPSK syms, 5 punctured slots/blk => 3.9609 b/sym)
    rng = np.random.default_rng(2026)
    _, bpsk = _build_rm14_codebook()
    for _ in range(50):
        perm = rng.permutation(16).tolist()
        bits45 = _encode_perm16_lehmer45(perm)
        assert bits45.shape == (45,)
        w5 = bits45.reshape(9, 5)
        w_idx = (w5[:, 0] << 4) | (w5[:, 1] << 3) | (w5[:, 2] << 2) | (w5[:, 3] << 1) | w5[:, 4]
        tx_words = bpsk[w_idx].copy()  # [9, 16]
        # Flip 2 bits in every RM(1,4) word -> still 100% error-free!
        for wi in range(9):
            flips = rng.choice(16, size=2, replace=False)
            tx_words[wi, flips] *= -1.0
        dec_idx = np.argmax(tx_words @ bpsk.T, axis=-1)
        dec_bits = np.stack(
            [(dec_idx >> 4) & 1, (dec_idx >> 3) & 1, (dec_idx >> 2) & 1, (dec_idx >> 1) & 1, dec_idx & 1],
            axis=-1,
        ).reshape(-1).astype(np.uint8)
        assert _decode_perm16_lehmer45(dec_bits) == perm
    billed_permonly = (16 * (256 - 5) * 4 + 16 * 5 * 2) / 4096.0
    assert abs(billed_permonly - 3.9609375) < 1e-9 and billed_permonly < 4.0

    # 2. Verify embedded in-repo SwinJSCC backbone imports cleanly without any external vendor directory
    import sys
    from pathlib import Path
    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from swin_nq_routeB.swinjscc_backbone.network import SwinJSCC
    assert SwinJSCC is not None
