#!/usr/bin/env python3
"""Independent CPU verification of all quantitative counterexamples in R13-REV.

Zero locked holdouts accessed. Pure exact arithmetic / enumeration / linear algebra.
Persists reproducible CSV tables under experiments/R13-REV_counterexamples/.
"""
import csv
import itertools
import json
import math
import os
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def verify_blind3_sql():
    """Exact verification of Blind-3 (R13-A1) erasure rates & 3 superior classical attacks."""
    p = 0.30
    q = 1.0 - p
    # Exact binomial K ~ Bin(3, 0.7)
    probs = {k: math.comb(3, k) * (q ** k) * (p ** (3 - k)) for k in range(4)}
    p_ge2 = probs[2] + probs[3]
    p_single_each = q * (p ** 2)
    p_syntax_cap = p_ge2 + probs[1] / 256.0 + probs[0] / (2 ** 24)

    # Regimes (q8, q16)
    regimes = [
        ("Sparse", 0.75, 0.999),
        ("Mixed", 0.60, 0.80),
        ("Dense", 0.05, 0.20),
    ]
    rows = []
    for name, q8, q16 in regimes:
        prop_lb = p_ge2 + p_single_each * (q16 + 2.0 * q8)
        rep_pref = (1.0 - p ** 3) * q16
        attack_a = 1.0 - p ** 2  # 2 x (3B + 1B hdr) = 8B <= 9B
        rows.append({
            "regime": name,
            "q8": q8,
            "q16": q16,
            "proposed_lb": round(prop_lb, 8),
            "repeat_prefix16": round(rep_pref, 8),
            "attack_a_2x4B_exact": round(attack_a, 8),
        })

    # Exact verification of Attack B (shifted scalar quantizer) and Attack C (any-2 bijective code)
    # Construct the exact active block (40% of blocks): timestamps at local offsets 254, 766, ..., 65278
    # Note: SQL predicate event_time >= cutoff is constant on [l, u] iff NO timestamp in [l, u)
    # Wait: cutoff x in [l, u] has count(>= l) == count(>= u) iff no timestamp t satisfies l <= t < u
    # Wait! Let's check exact boundary condition:
    # count(t >= x): if t=254, then x <= 254 includes t=254, x >= 255 excludes t=254!
    # So count(t >= l) == count(t >= u) iff NO timestamp t in (l, u]! Wait:
    # Let's verify: for l=0, u=254: at x=0, t=254>=0 (yes); at x=254, t=254>=254 (yes) -> SAME!
    # For l=254, u=255: at x=254, t=254>=254 (yes); at x=255, t=254>=255 (no) -> DIFFERENT!
    # So count(t >= x) is constant on [l, u] iff NO timestamp t satisfies l < t <= u? Wait:
    # Test t=254 on [0, 255]: at x=0 (yes), at x=255 (no) -> DIFFERENT! Because l=0 <= 254 < 255=u!
    # Test t=254 on [0, 254]: at x=0 (yes), at x=254 (yes) -> SAME! Because t=254 is NOT < u!
    # Test t=254 on [255, 510]: at x=255 (no), at x=510 (no) -> SAME! Because t=254 < l!
    # THEREFORE exact equivalence condition for >= cutoff on [l, u] is:
    # NO timestamp t in [l, u) (i.e. l <= t < u)!
    ts_active = set(range(254, 65536, 512))  # 128 timestamps: 254, 766, ..., 65278
    assert len(ts_active) == 128

    # Prefix sum of timestamps for O(1) query of whether any t in [l, u)
    pref = np.zeros(65537, dtype=np.int32)
    for t in ts_active:
        pref[t + 1] = 1
    pref = np.cumsum(pref)

    def interval_equiv_active(l, u):
        # count(>= l) == count(>= u) iff no t in [l, u)
        return (pref[u] - pref[l]) == 0

    # Verify original code (A, B), (A, C), (A, B^C) on all 65,536 (B, C) in active block
    orig_cert = [0, 0, 0]
    p1_sets = {}
    p2_sets = {}
    p3_sets = {}
    for b in range(256):
        for c in range(256):
            x = (b << 8) | c
            p1_sets.setdefault(b, []).append(x)
            p2_sets.setdefault(c, []).append(x)
            p3_sets.setdefault(b ^ c, []).append(x)

    # Check exact feasible set equivalence (even tighter than hull!) & hull equivalence
    for b in range(256):
        for c in range(256):
            for idx, (k, dmap) in enumerate([(b, p1_sets), (c, p2_sets), (b ^ c, p3_sets)]):
                xs = dmap[k]
                if interval_equiv_active(min(xs), max(xs)):
                    orig_cert[idx] += 1
    orig_rates_active = [v / 65536.0 for v in orig_cert]
    # Note: for P1 (knowing B): x in [256*B, 256*B+255]. Timestamp at 256*B+254 when B is even -> inside [l, u)!
    # When B is odd -> no timestamp in [256*B, 256*B+255] -> equiv! So exactly 128/256 = 0.50!
    assert abs(orig_rates_active[0] - 0.5) < 1e-12
    assert orig_rates_active[1] == 0.0 and orig_rates_active[2] == 0.0

    # Overall mixed DB: 60% empty blocks (cert=1.0 for all singletons), 40% active blocks
    q8_emp = 0.60 * 1.0 + 0.40 * 0.0
    q16_emp = 0.60 * 1.0 + 0.40 * orig_rates_active[0]
    p_orig_exact = p_ge2 + p_single_each * (
        (0.60 * 1.0 + 0.40 * orig_rates_active[0])
        + (0.60 * 1.0 + 0.40 * orig_rates_active[1])
        + (0.60 * 1.0 + 0.40 * orig_rates_active[2])
    )

    # Attack B: Shifted scalar quantizer J = min(255, (256*B + C + 1) // 256), sent 3x as (A, J)
    j_sets = {}
    for x in range(65536):
        j = min(255, (x + 1) // 256)
        j_sets.setdefault(j, []).append(x)
    j_equiv_cnt = 0
    for x in range(65536):
        j = min(255, (x + 1) // 256)
        xs = j_sets[j]
        if interval_equiv_active(min(xs), max(xs)):
            j_equiv_cnt += 1
    # Wait! Let's check: for J=0 -> x in [0, 254], max=254, [0, 254) has NO timestamp (254 is at upper boundary u)!
    # For J=1 -> x in [255, 510], no timestamp!
    # For J=2 -> x in [511, 766], timestamp 766 is at upper boundary u -> NO timestamp in [511, 766)!
    # ALL 65,536 values certify in active block!!
    assert j_equiv_cnt == 65536, f"Expected 65536, got {j_equiv_cnt}"
    p_attack_b = (1.0 - p ** 3) * (0.60 * 1.0 + 0.40 * (j_equiv_cnt / 65536.0))

    # Attack C: Any-2 bijective code W = (B + 1[C == 255]) mod 256; send (A,W), (A,C), (A,W^C)
    pair12, pair13, pair23 = set(), set(), set()
    w_sets, c_sets, x_sets = {}, {}, {}
    for b in range(256):
        for c in range(256):
            x = (b << 8) | c
            w = (b + (1 if c == 255 else 0)) % 256
            pair12.add((w, c))
            pair13.add((w, w ^ c))
            pair23.add((c, w ^ c))
            w_sets.setdefault(w, []).append(x)
            c_sets.setdefault(c, []).append(x)
            x_sets.setdefault(w ^ c, []).append(x)
    assert len(pair12) == 65536 and len(pair13) == 65536 and len(pair23) == 65536

    att_c_cert = [0, 0, 0]
    for b in range(256):
        for c in range(256):
            w = (b + (1 if c == 255 else 0)) % 256
            for idx, (k, dmap) in enumerate([(w, w_sets), (c, c_sets), (w ^ c, x_sets)]):
                xs = dmap[k]
                if interval_equiv_active(min(xs), max(xs)):
                    att_c_cert[idx] += 1
    att_c_active = [v / 65536.0 for v in att_c_cert]
    # W=0 wraps around (B=255,C=255 -> x=65535 and B=0,C=0..254 -> x=0..254), so hull is [0,65535] (fails!)
    # W=1..255 are contiguous [256*W-1, 256*W+254] -> all 255/256 pass!!
    assert abs(att_c_active[0] - 255.0 / 256.0) < 1e-12
    p_attack_c = p_ge2 + p_single_each * (
        (0.60 + 0.40 * att_c_active[0])
        + (0.60 + 0.40 * att_c_active[1])
        + (0.60 + 0.40 * att_c_active[2])
    )

    with open(os.path.join(OUT_DIR, "blind3_sql_counterexamples.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    detail = {
        "p_ge2": p_ge2,
        "p_single_each": p_single_each,
        "p_syntax_cap": p_syntax_cap,
        "mixed_q8": q8_emp,
        "mixed_q16": q16_emp,
        "proposed_exact_mixed": p_orig_exact,
        "attack_a_2x4B": 1.0 - p ** 2,
        "attack_b_shifted_quant_mixed": p_attack_b,
        "attack_b_gain_pp": (p_attack_b - p_orig_exact) * 100.0,
        "attack_c_any2_bijective_mixed": p_attack_c,
        "attack_c_gain_pp": (p_attack_c - p_orig_exact) * 100.0,
        "attack_c_active_singletons": att_c_active,
        "attack_c_pairs_injective": [len(pair12), len(pair13), len(pair23)],
    }
    return detail


def verify_blind4_procrustes():
    """Exact verification of Blind-4 (R13-D3) Gilbert-Elliott, compact-SVD rank failure, and orthogonal invariance."""
    # Gilbert-Elliott: p=0.2, B=2 => P(B->G)=0.5, P(G->B)=0.125
    p_bg = 0.5
    p_gb = 0.125
    pi_b = 0.2
    pi_g = 0.8
    counts = {k: 0.0 for k in range(5)}
    for seq in itertools.product([0, 1], repeat=4):  # 1 = Good (received), 0 = Bad (erased)
        prob = pi_g if seq[0] == 1 else pi_b
        for a, b in zip(seq[:-1], seq[1:]):
            if a == 1 and b == 1:
                prob *= (1.0 - p_gb)
            elif a == 1 and b == 0:
                prob *= p_gb
            elif a == 0 and b == 1:
                prob *= p_bg
            else:
                prob *= (1.0 - p_bg)
        counts[sum(seq)] += prob

    # Rank-deficiency counterexample for compact SVD
    L = np.eye(3)
    Z = np.zeros((3, 50))
    Z[0, 0] = 1.0
    # Compact SVD keeping only nonzero singular values (rank 1)
    U, s, Vt = np.linalg.svd(L.T @ Z, full_matrices=False)
    nz = s > 1e-12
    Y_compact = L @ U[:, nz] @ Vt[nz, :]
    err_compact = float(np.linalg.norm(Y_compact @ Y_compact.T - L @ L.T, "fro"))

    # Orthonormal-completed thin SVD (all 3 rows of Vt)
    Y_thin = L @ U @ Vt
    err_thin = float(np.linalg.norm(Y_thin @ Y_thin.T - L @ L.T, "fro"))

    # Also test random rank-2 Z with rank-3 L
    rng = np.random.default_rng(20261228)
    A = rng.standard_normal((3, 3))
    G_target = A @ A.T + 0.5 * np.eye(3)
    L_rand = np.linalg.cholesky(G_target)
    Z_rank2 = rng.standard_normal((3, 2)) @ rng.standard_normal((2, 50))
    Ur, sr, Vtr = np.linalg.svd(L_rand.T @ Z_rank2, full_matrices=False)
    nzr = sr > 1e-10
    Yr_comp = L_rand @ Ur[:, nzr] @ Vtr[nzr, :]
    Yr_thin = L_rand @ Ur @ Vtr
    err_rand_comp = float(np.linalg.norm(Yr_comp @ Yr_comp.T - G_target, "fro"))
    err_rand_thin = float(np.linalg.norm(Yr_thin @ Yr_thin.T - G_target, "fro"))

    # Orthogonal temporal invariance test: time reversal, circular shift, polarity flip
    X_sig = rng.standard_normal((3, 50))
    G0 = X_sig @ X_sig.T
    inv_reverse = float(np.linalg.norm((X_sig[:, ::-1] @ X_sig[:, ::-1].T) - G0, "fro"))
    inv_roll = float(np.linalg.norm((np.roll(X_sig, 17, axis=1) @ np.roll(X_sig, 17, axis=1).T) - G0, "fro"))
    inv_flip = float(np.linalg.norm(((-X_sig) @ (-X_sig).T) - G0, "fro"))

    rows = [{"received_packets": k, "exact_prob": round(counts[k], 10), "pct": round(counts[k] * 100.0, 6)} for k in range(5)]
    with open(os.path.join(OUT_DIR, "blind4_ge_probs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return {
        "ge_probs": {k: round(v, 10) for k, v in counts.items()},
        "rs42_outage_pct": round((counts[0] + counts[1]) * 100.0, 6),
        "compact_svd_rank1_frob_err": err_compact,
        "thin_svd_rank1_frob_err": err_thin,
        "compact_svd_rank2_frob_err": err_rand_comp,
        "thin_svd_rank2_frob_err": err_rand_thin,
        "temporal_invariance_reverse_err": inv_reverse,
        "temporal_invariance_roll_err": inv_roll,
        "temporal_invariance_polarity_err": inv_flip,
    }


def verify_blind5_var_coupling():
    """Exact verification of Blind-5 (R13-B3) finite-sample marginal-preserving permutation theorem."""
    # 1,860 bits check
    scales = [1, 2, 3, 4, 5, 6, 8]
    tokens = sum(s * s for s in scales)
    bits = tokens * 12
    bpp = bits / (256 * 256)

    # Verify finite-sample marginal preservation + additive invariance + relational change on M=32 samples
    rng = np.random.default_rng(1305)
    M, V = 32, 4096
    # 10x10 split into A (50 tokens) and B (50 tokens), correlated latent pose y_A, y_B
    A = rng.integers(0, V, size=(M, 50))
    B = rng.integers(0, V, size=(M, 50))
    # Define arbitrary nonlinear compatibility score & additive functions g(A), h(B)
    wA = rng.standard_normal(50)
    wB = rng.standard_normal(50)
    yA = (A % 16) @ wA
    yB = (B % 16) @ wB
    # Optimal permutation sorting yB to match yA order (maximizes sign agreement 1[yA > 0] == 1[yB > 0] / correlation)
    ordA = np.argsort(yA)
    ordB = np.argsort(yB)
    pi = np.empty(M, dtype=int)
    pi[ordA] = ordB
    B_perm = B[pi]

    # Check exact token-by-token marginal counts at every position
    max_marginal_diff = 0
    for j in range(50):
        c1 = np.bincount(B[:, j], minlength=V)
        c2 = np.bincount(B_perm[:, j], minlength=V)
        max_marginal_diff = max(max_marginal_diff, int(np.max(np.abs(c1 - c2))))

    # Check additive statistic f(A,B) = mean(yA) + mean(yB) invariance
    add_before = float(np.mean(yA + yB))
    add_after = float(np.mean(yA + yB[pi]))
    # Check nonlinear relational statistic P(sign(yA) == sign(yB))
    rel_before = float(np.mean((yA > np.median(yA)) == (yB > np.median(yB))))
    rel_after = float(np.mean((yA > np.median(yA)) == (yB[pi] > np.median(yB))))

    return {
        "tokens_through_8x8": tokens,
        "bits_fixed12": bits,
        "bpp_256x256": bpp,
        "max_marginal_count_diff": max_marginal_diff,
        "additive_stat_diff": abs(add_after - add_before),
        "relational_agree_before": rel_before,
        "relational_agree_after": rel_after,
    }


def verify_blind1_6_7():
    """Verify Blind-1 Bayes/timing, Blind-6 rate/repair fractions, Blind-7 flip inflation & 6-bit side channel."""
    # Blind-1
    r_adapt = 0.5 * (0.1 * 0.200 + 0.9 * 0.100) + 0.5 * (0.9 * 0.160 + 0.1 * 0.140)
    r_fixed = 0.150
    two_med_backbones = 2 * 26.27 + 4.0  # starts at 4ms -> completes at 56.54 ms < 82 ms!

    # Blind-6
    wire_bps = 168 * 8 / 0.020
    mean_good, mean_burst = 68.0, 12.0
    p_ontime = mean_good / (mean_good + mean_burst)
    p_delay = 4.0 / (mean_good + mean_burst)
    p_lost = 8.0 / (mean_good + mean_burst)
    frac_affected_A = np.mean([(L - 4) / L for L in [10, 12, 14]])
    ratio_exp_A = np.mean([L - 4 for L in [10, 12, 14]]) / np.mean([10, 12, 14])
    dred_4kbps_14frames_bytes = 4 + 20 + 14 * 10  # hdr + 8kbps primary + 14x4kbps history = 164 B <= 168 B

    # Blind-7 flip-rate null inflation curve
    flip_rows = []
    for e in [0.005, 0.010, 0.015, 0.020, 0.030, 0.050, 0.100]:
        p_flip = 1.0 - (1.0 - e) ** 8 - (e ** 8)
        flip_rows.append({"per_offset_err": e, "null_8offset_flip_prob": round(p_flip, 8)})
    with open(os.path.join(OUT_DIR, "blind7_flip_inflation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flip_rows[0].keys()))
        w.writeheader()
        w.writerows(flip_rows)

    return {
        "blind1": {
            "r_adapt": round(r_adapt, 8),
            "r_fixed": r_fixed,
            "rel_gain_pct": round((r_fixed - r_adapt) / r_fixed * 100.0, 6),
            "two_median_backbones_finish_ms": round(two_med_backbones, 3),
            "depth_arrival_ms": 82.0,
        },
        "blind6": {
            "wire_bps": wire_bps,
            "p_ontime": p_ontime,
            "p_delay": p_delay,
            "p_lost": p_lost,
            "E_NA_over_E_L": ratio_exp_A,
            "E_of_NA_over_L": float(frac_affected_A),
            "dred_14frame_packing_bytes": dred_4kbps_14frames_bytes,
            "packet_budget_bytes": 168,
        },
        "blind7": {
            "bits_audio_plus_3b_align": 70 * 2 * 10 + 3,
            "bits_audio_plus_6b_word_label": 70 * 2 * 10 + 6,
            "envelope_bits": 1408,
            "p_flip_at_e015": round(1.0 - (1.0 - 0.015) ** 8 - 0.015 ** 8, 8),
        },
    }


def main():
    res = {
        "blind3_sql": verify_blind3_sql(),
        "blind4_procrustes": verify_blind4_procrustes(),
        "blind5_var": verify_blind5_var_coupling(),
        "blind1_6_7": verify_blind1_6_7(),
    }
    with open(os.path.join(OUT_DIR, "r13_counterexamples_summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
