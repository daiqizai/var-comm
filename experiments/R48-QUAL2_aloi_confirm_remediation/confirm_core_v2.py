#!/usr/bin/env python3
"""
Canonical Mathematical, Statistical, Packet-Serialization, Wire-Schedule, and Total Decision-Function Engine
for ALOI-CONFIRM One-Shot External Confirmation (`R48-QUAL2`; Resolves P0-06, P0-07, P0-08, P0-09, P0-11, P0-12).

Shared by:
  - `run_r48_confirm.py` (production & synthetic-mode execution)
  - `replay_r48_confirm.py` (exhaustive 100%-field standalone fresh-disk verification)
  - `supervisor_r48_confirm.py` (single final master adjudication)
  - `test_r48_qual2.py` (Patch 16 hostile executable qualification suite)

Strictly CPU-only NumPy/SciPy/stdlib (ZERO GPU dependency, ZERO dataset I/O).
"""
import hashlib
import itertools
import math
import struct
import zlib
from fractions import Fraction
import numpy as np
from scipy.optimize import brentq

# =============================================================================
# Frozen Protocol Constants (All Scientific Thresholds Unchanged from R28/R46!)
# =============================================================================
SEEDS = (2401, 2402, 2403, 2404, 2405)
N_REAL = 3
N_OBJECTS = 100
N_VIEWS_SPLIT = 24
LEVELS = ("L2", "L3", "M1")
SPACINGS = ("60", "0_D", "0_I")
SPACING_SHIFTS = {
    "60": ((0, 1, 2), (0, 4, 8)),
    "0_D": ((0, 0, 0), (0, 0, 0)),
    "0_I": ((0, 1, 2), (0, 0, 0)),
}
WRONG_POSE_G_SHIFT_60 = (0, 12, 6)
DEGRADATION_LADDER = {
    "L2": dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15, seed_slot=2),
    "L3": dict(blur_sigma=1.70, cutout=40, noise_sigma=0.20, seed_slot=3),
    "M1": dict(blur_sigma=2.00, cutout=48, noise_sigma=0.25, seed_slot=0),
}
BASE_RX = ("feature_avg", "common_pose", "wrong_pose", "indep_pose")
ALT_RX = ("log_opinion_pool", "late_probability")
ALL_RX = BASE_RX + ALT_RX

# Exact Historical Manifest & Checkpoint Digests (P0-04, P0-05)
EXPECTED_CONFIRM_MANIFEST_SHA256 = "a63f04267abe5a1a099b292a9607e0c119c05d22983d8b659a11741a6edc512a"
EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"
EXPECTED_DINO_CONFIG_SHA256 = "6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0"
EXPECTED_DINO_PROC_SHA256 = "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"
EXPECTED_TRANSPORT_SHA256 = "d6e2f65195ad30d46e2ec28dd0f50b00a44fac48430406d10af7ca977175c3dc"

# Exact Rational Optical Eligibility Constants (Patch 5)
A_REF_FRAC = Fraction(6007, 36000)
A_ELIG_LO_FRAC = Fraction(3307, 36000)
A_ELIG_HI_FRAC = Fraction(8707, 36000)
A_CALIB_FRAC = Fraction(5972, 36000)
MAX_CALIB_SHIFT_FRAC = Fraction(1, 10)

# Calibration, Tolerance, Bootstrap & Trace Constants (Patches 4, 6, 8, 13)
BETA_MIN = 1e-4
BETA_MAX = 100.0
BETA_XTOL = 1e-13
BETA_RTOL = 1e-13
BETA_GRAD_TOL = 1e-8
STRICT_TOL = 1e-12      # strict scientific inequalities (a - b > STRICT_TOL)
TIE_TOL = 1e-12         # deterministic pair-tie & zero-denominator guard
DENOM_TOL = 1e-12       # u1 > DENOM_TOL & Delta_Full_Static > DENOM_TOL
LOG100 = math.log(100.0)

BOOT_SEED = 20261229
BOOT_DRAWS = 20000
EXPECTED_BOOT_IDX_INT32_SHA256 = "5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba"

TRACE_SEED = 280401
TRACE_EPISODES_PER_REGIME = 8
TRACE_BURST_LEN = 24
EXPECTED_TRACE_UINT8_SHA256 = "6c707a1a91ac68d964ec6b38f2a64010a3e58f9578d43547232e472afd20a5e3"

REP5_BSC_EPS = 0.20
REP5_ERR_PROB = 10.0 * (REP5_BSC_EPS ** 3) - 15.0 * (REP5_BSC_EPS ** 4) + 6.0 * (REP5_BSC_EPS ** 5)  # 0.05792
REP5_FEEDBACK_SPEC = dict(
    feedback_code="Rep-5 majority vote",
    feedback_bits_per_H16_block=5,
    bsc_flip_prob=REP5_BSC_EPS,
    majority_bit_error_prob=REP5_ERR_PROB,
    bit_mapping={"AAB": "00000", "AAA": "11111"},
    posterior_redecision=True,
    tie_rule="expected_diff >= 0.0 -> AAA",
    overhead_disclosure="5 reverse-link bits per H=16 block explicitly tracked; zero forward-link payload reduction.",
)

W_EVAL_LIST = (0.15, 0.16, 0.20, 0.23, 0.25)
HORIZONS = (4, 8, 16)
PAIR_PRIORITY = ("110", "101", "011")
PAIR_DEFS = {"110": (6, 1), "101": (5, 2), "011": (3, 4)}
FROZEN_ROUTE_STR = "FFCFFCC"
FROZEN_ROUTE_BOOL8 = np.array([False, False, False, True, False, False, True, True], dtype=bool)

# Exact Wire Packet Header & RS(3,1) Analytical Reconciliation Constants (P0-09)
PKT_MAGIC = b"R28I"
PKT_VERSION = 1
PKT_CODEC_INT8 = 1
PKT_CODEC_FLUSH = 0
PKT_HEADER_FMT = "<4sBBHII"
PKT_HEADER_BYTES = struct.calcsize(PKT_HEADER_FMT)
assert PKT_HEADER_BYTES == 16
PKT_PAYLOAD_BYTES = 768
PKT_TOTAL_BYTES = PKT_HEADER_BYTES + PKT_PAYLOAD_BYTES  # 784 bytes

RS31_ANALYTICAL_SPEC = dict(
    classification="ANALYTICAL_UPPER_BOUND_ONLY",
    inter_camera_cooperation_bandwidth_excluded=True,
    source_feature_dims=768,
    quant_bits_per_dim_2bit=2,
    payload_bits_per_view=1536,
    views_per_block=3,
    payload_bits_per_block=4608,
    explicit_zero_pad_bits_per_block=1536,
    total_wire_bits_per_block=6144,
    transmitted_blocks_per_triplet=3,
    total_payload_bits_per_3blocks=13824,
    total_zero_pad_bits_per_3blocks=4608,
    total_wire_bits_per_3blocks=18432,
    disclaimer="Cooperative RS(3,1) is strictly an analytical upper bound excluding inter-camera payload exchange, sync, and latency; 4,608 payload + 1,536 zero-pad = 6,144 bits/block across 3 transmitted blocks explicitly reconciled.",
)

# Exact 3-Packet Higher-Order Erasure Laws (Identical 1-pkt=0.5, 2-pkt=0.375 marginals!)
MASKS = list(itertools.product((0, 1), repeat=3))
M_ARR = np.array(MASKS, dtype=np.int64)
P_ENV_INT = np.array([
    [11, 1, 1, 3, 1, 3, 3, 9],
    [9, 3, 3, 1, 3, 1, 1, 11],
], dtype=np.int64)
P_ENV = P_ENV_INT.astype(np.float64) / 32.0
SIGNS = np.array([(-1) ** (3 - sum(m)) for m in MASKS], dtype=np.float64)
STATS8 = np.array([
    [m[0], m[1], m[2], m[0] & m[1], m[0] & m[2], m[1] & m[2]]
    for m in MASKS
], dtype=np.int64)

# Schema-aware intentional null key allowlist (P0-12)
INTENTIONAL_NULL_KEYS = frozenset({
    "D_over_Full", "D_over_Full_uncapped", "shuffle_removal_uncapped",
    "l2_track2_sr_w020_D_over_Full", "F_minus_S",
    "w_E", "w_O", "w_lo", "w_hi", "w_lo_cal", "w_hi_cal", "w_lo_eval", "w_hi_eval",
    "matched_host_pid", "external_device_monitor_digest", "external_open_audit_digest",
    "mount_receipt_digest",
})
INELIGIBLE_CI_KEYS = frozenset({
    "T_ci95", "R_ci95", "A_ci95", "B_ci95", "R_prime_ci95", "A_prime_ci95", "B_prime_ci95",
    "J_ci95", "abs_sup_ci95", "T_0D_ci95", "T_0I_ci95", "T_60_minus_T_0D_ci95", "T_60_minus_T_0I_ci95",
    "F_minus_S_ci95", "F_minus_Q_ci95", "Q_minus_S_ci95", "F_minus_BestStatic_ci95",
    "T_ci95_lo", "T_ci95_hi", "R_ci95_lo", "R_ci95_hi", "A_ci95_lo", "A_ci95_hi",
    "B_ci95_lo", "B_ci95_hi", "R_rev_ci95_lo", "R_rev_ci95_hi", "A_rev_ci95_lo", "A_rev_ci95_hi",
    "B_rev_ci95_lo", "B_rev_ci95_hi", "J_ci95_lo", "J_ci95_hi",
    "abs_sup_ci95_lo", "abs_sup_ci95_hi", "T_60_minus_T_0D_ci95_lo", "T_60_minus_T_0D_ci95_hi",
    "T_60_minus_T_0I_ci95_lo", "T_60_minus_T_0I_ci95_hi",
})


# =============================================================================
# 1. Exact Manifest Ranking Reconstruction & Rational Optical Eligibility (P0-04, P0-05)
# =============================================================================
def expected_aloi_confirm_object_ids() -> list:
    """Reconstruct exact R28 ALOI-CONFIRM 100 object IDs (ranks 101..200) deterministically."""
    ranked = sorted(
        range(1, 1001),
        key=lambda oid: (hashlib.sha256(f"R28-ALOI-v1/{oid:04d}".encode("ascii")).hexdigest(), oid),
    )
    return ranked[100:200]


def exact_fractional_acc1_from_scores(score_list_5seeds_3masks, y_int) -> Fraction:
    """Exact Python Fraction Acc1 over 5 seeds x 3 singletons x 7,200 examples (fractional tie credit)."""
    total_credit = Fraction(0, 1)
    total_count = 0
    for sc in score_list_5seeds_3masks:
        rm = np.max(sc, axis=1, keepdims=True)
        is_max = (sc == rm)
        n_tied = np.sum(is_max, axis=1)
        idx = np.arange(sc.shape[0])
        hit = is_max[idx, y_int]
        hit_ties = n_tied[hit]
        uniq, cnts = np.unique(hit_ties, return_counts=True)
        for u_val, c_val in zip(uniq.tolist(), cnts.tolist()):
            total_credit += Fraction(int(c_val), int(u_val))
        total_count += int(sc.shape[0])
    return total_credit / Fraction(total_count, 1)


def check_optical_eligibility(acc1_frac: Fraction) -> dict:
    """Binding S2/S3 optical eligibility gate in exact unrounded rational arithmetic."""
    in_band = (A_ELIG_LO_FRAC <= acc1_frac <= A_ELIG_HI_FRAC)
    shift = abs(acc1_frac - A_CALIB_FRAC)
    within_shift = (shift <= MAX_CALIB_SHIFT_FRAC)
    return dict(
        a_ref_exact=f"{A_REF_FRAC.numerator}/{A_REF_FRAC.denominator}",
        a_ref_float=float(A_REF_FRAC),
        a_calib_exact=f"{A_CALIB_FRAC.numerator}/{A_CALIB_FRAC.denominator}",
        a_calib_float=float(A_CALIB_FRAC),
        elig_lo_exact=f"{A_ELIG_LO_FRAC.numerator}/{A_ELIG_LO_FRAC.denominator}",
        elig_hi_exact=f"{A_ELIG_HI_FRAC.numerator}/{A_ELIG_HI_FRAC.denominator}",
        a_confirm_exact=f"{acc1_frac.numerator}/{acc1_frac.denominator}",
        a_confirm_float=float(acc1_frac),
        equiv_correct_out_of_36000=float(acc1_frac * 36000),
        abs_shift_from_calib_exact=f"{shift.numerator}/{shift.denominator}",
        abs_shift_from_calib_float=float(shift),
        in_band_inclusive=bool(in_band),
        within_0_10_shift=bool(within_shift),
        optical_eligible=bool(in_band and within_shift),
    )


# =============================================================================
# 2. Exact Bootstrap & Trace Generators (R28 SHA-256 Verified, P0-09)
# =============================================================================
def build_r28_bootstrap_matrix(n_obj: int = N_OBJECTS, seed: int = BOOT_SEED, n_draws: int = BOOT_DRAWS):
    rng = np.random.default_rng(seed)
    bidx = rng.integers(0, n_obj, size=(n_draws, n_obj), dtype=np.int32)
    bidx_sha = hashlib.sha256(np.ascontiguousarray(bidx, dtype="<i4").tobytes()).hexdigest()
    if n_obj == N_OBJECTS and seed == BOOT_SEED and n_draws == BOOT_DRAWS:
        assert bidx_sha == EXPECTED_BOOT_IDX_INT32_SHA256, f"Bootstrap index SHA mismatch: {bidx_sha}"
    bw = np.zeros((n_draws, n_obj), dtype=np.float64)
    inv_n = 1.0 / float(n_obj)
    for bi in range(n_draws):
        np.add.at(bw[bi], bidx[bi], inv_n)
    return bw, bidx, bidx_sha


def generate_paired_traces_l2():
    """Deterministically generate 576,000-slot paired L2 traces and verify canonical SHA-256."""
    rng_tr = np.random.default_rng(TRACE_SEED)
    traces = np.empty((len(SEEDS), N_REAL, N_OBJECTS, 2 * TRACE_EPISODES_PER_REGIME, TRACE_BURST_LEN), dtype=np.uint8)
    for e_i in (0, 1):
        sl = slice(e_i * TRACE_EPISODES_PER_REGIME, (e_i + 1) * TRACE_EPISODES_PER_REGIME)
        traces[:, :, :, sl, :] = rng_tr.choice(
            8, size=(len(SEEDS), N_REAL, N_OBJECTS, TRACE_EPISODES_PER_REGIME, TRACE_BURST_LEN), p=P_ENV[e_i]
        ).astype(np.uint8)
    t_sha = hashlib.sha256(np.ascontiguousarray(traces, dtype=np.uint8).tobytes()).hexdigest()
    assert t_sha == EXPECTED_TRACE_UINT8_SHA256, f"Trace SHA mismatch: {t_sha}"
    return traces, t_sha


def ci95_linear(arr: np.ndarray):
    return [float(x) for x in np.quantile(arr, [0.025, 0.975], method="linear")]


# =============================================================================
# 3. Exact Integer-Symmetrized H = 4, 8, 16 Enumeration & Bayes Operators (P0-07!)
# =============================================================================
def _exact_int_weight_tables(h: int):
    """
    Compute EXACT arbitrary-precision Python integer numerators (denominator = 32**h) for
    all Full LR states (n3-n0, n1-n2) and all D=N1-N2 states using the exact 4-class
    multinomial reduction:
      W_E(n0,n1,n2,n3) = (h! / (n0!n1!n2!n3!)) * 11^n0 * 3^n1 * 9^n2 * 9^n3
      W_O(n0,n1,n2,n3) = (h! / (n0!n1!n2!n3!)) * 9^n0 * 9^n1 * 3^n2 * 11^n3
    Guarantees BIT-FOR-BIT exact symmetry: P(D=k | O) == P(D=-k | E) and P(D=0 | E) == P(D=0 | O)!
    """
    fact_py = [math.factorial(i) for i in range(h + 1)]
    fh = fact_py[h]
    lr_int = {}
    d_int = [[0, 0] for _ in range(2 * h + 1)]
    for n0 in range(h + 1):
        for n1 in range(h + 1 - n0):
            for n2 in range(h + 1 - n0 - n1):
                n3 = h - n0 - n1 - n2
                mult = fh // (fact_py[n0] * fact_py[n1] * fact_py[n2] * fact_py[n3])
                we = mult * (11 ** n0) * (3 ** n1) * (9 ** n2) * (9 ** n3)
                wo = mult * (9 ** n0) * (9 ** n1) * (3 ** n2) * (11 ** n3)
                key = (n3 - n0 + h) * (2 * h + 1) + (n1 - n2 + h)
                cur = lr_int.get(key)
                if cur is None:
                    lr_int[key] = [we, wo]
                else:
                    cur[0] += we
                    cur[1] += wo
                dk = (n1 - n2) + h
                d_int[dk][0] += we
                d_int[dk][1] += wo
    den = 32 ** h
    assert sum(v[0] for v in d_int) == den and sum(v[1] for v in d_int) == den
    # Exact symmetry assertion (P0-07!)
    for k in range(2 * h + 1):
        assert d_int[k][0] == d_int[2 * h - k][1], f"Exact D symmetry failed at k={k}"
    assert d_int[h][0] == d_int[h][1], "Exact D=0 symmetry failed!"

    sorted_lr_keys = sorted(lr_int.keys())
    p_full_exact = np.array([[lr_int[k][0] / den, lr_int[k][1] / den] for k in sorted_lr_keys], dtype=np.float64)
    p_d_exact = np.array([[d_int[k][0] / den, d_int[k][1] / den] for k in range(2 * h + 1)], dtype=np.float64)
    assert p_d_exact[h, 0] == p_d_exact[h, 1], "Float64 D=0 bit-for-bit equality failed!"
    return np.array(sorted_lr_keys, dtype=np.int64), p_full_exact, p_d_exact, d_int, lr_int, den


def build_horizon_tables(h: int) -> dict:
    """Exact multinomial enumeration for H in {4, 8, 16} with exact integer symmetry & marginal checks."""
    expected_sz = {4: 330, 8: 6435, 16: 245157}[h]
    sz = math.comb(h + 7, 7)
    assert sz == expected_sz, f"Unexpected histogram count at H={h}: {sz}"

    # Verify identical 1-pkt=0.5 and 2-pkt=0.375 marginals across E and O
    for c in range(3):
        assert abs(float(P_ENV[0, M_ARR[:, c] == 1].sum()) - 0.5) <= 1e-15
        assert abs(float(P_ENV[1, M_ARR[:, c] == 1].sum()) - 0.5) <= 1e-15
    for c1, c2 in ((0, 1), (0, 2), (1, 2)):
        assert abs(float(P_ENV[0, (M_ARR[:, c1] == 1) & (M_ARR[:, c2] == 1)].sum()) - 0.375) <= 1e-15
        assert abs(float(P_ENV[1, (M_ARR[:, c1] == 1) & (M_ARR[:, c2] == 1)].sum()) - 0.375) <= 1e-15

    # Exact integer-symmetrized Full & D tables (fixes P0-07 bit-for-bit!)
    lr_keys_exact, p_full_exact, p_d_exact, d_int, lr_int, den = _exact_int_weight_tables(h)

    bars = np.fromiter(itertools.combinations(range(h + 7), 7), dtype=(np.int32, 7), count=sz)
    n = np.diff(bars, axis=1, prepend=np.int32(-1), append=np.int32(h + 7)) - 1
    fact = np.array([math.factorial(i) for i in range(h + 1)], dtype=np.float64)
    prob = (fact[h] / fact[n].prod(axis=1))[:, None] * np.prod(P_ENV.T[None, :, :] ** n[:, :, None], axis=1)
    assert np.all(np.abs(prob.sum(axis=0) - 1.0) <= 1e-11), f"Mass error at H={h}"

    packed6 = n @ (STATS8 @ ((h + 1) ** np.arange(6, dtype=np.int64)))
    _, idx6 = np.unique(packed6, return_inverse=True)
    p_six = np.column_stack([np.bincount(idx6, weights=prob[:, e]) for e in (0, 1)])

    mix_full = prob.sum(axis=1)
    mix_low = p_six.sum(axis=1)[idx6]
    shuffled = p_six[idx6] * (mix_full / mix_low)[:, None]
    assert np.all(np.abs(shuffled.sum(axis=0) - 1.0) <= 1e-11), f"Shuffle mass error at H={h}"

    n0 = n[:, 0]
    n1 = n[:, [1, 2, 4]].sum(axis=1)
    n2 = n[:, [3, 5, 6]].sum(axis=1)
    n3 = n[:, 7]
    lr_key = (n3 - n0 + h) * (2 * h + 1) + (n1 - n2 + h)
    u_lr, f_inv = np.unique(lr_key, return_inverse=True)
    assert np.array_equal(u_lr, lr_keys_exact), "LR state key mismatch"
    p_full_hist = np.column_stack([np.bincount(f_inv, weights=prob[:, e]) for e in (0, 1)])
    p_shuf = np.column_stack([np.bincount(f_inv, weights=shuffled[:, e]) for e in (0, 1)])
    assert float(np.max(np.abs(p_full_hist - p_full_exact))) <= 1e-13, "Full float vs exact-int drift!"

    p_d_hist = np.zeros((2 * h + 1, 2), dtype=np.float64)
    for e in (0, 1):
        np.add.at(p_d_hist[:, e], (n1 - n2) + h, prob[:, e])
    assert float(np.max(np.abs(p_d_hist - p_d_exact))) <= 1e-13, "D float vs exact-int drift!"

    # Sorted posterior structure for exact Six-Stat Bayes decision
    q6 = p_six[:, 1] / p_six.sum(axis=1)
    ord6 = np.argsort(q6, kind="mergesort")
    q6_s, low_s = q6[ord6], p_six[ord6]
    um = np.empty(len(q6_s), dtype=bool)
    um[0] = True
    um[1:] = q6_s[1:] != q6_s[:-1]
    u_st = np.flatnonzero(um)
    q6_u = q6_s[u_st]
    low_u = np.column_stack([np.add.reduceat(low_s[:, 0], u_st), np.add.reduceat(low_s[:, 1], u_st)])
    low_pref = np.vstack([np.zeros((1, 2)), np.cumsum(low_u, axis=0)])

    return dict(
        H=h, count_vectors=sz, six_states=int(len(p_six)), full_lr_states=int(len(p_full_exact)),
        d_states=int(len(p_d_exact)),
        p_full=p_full_exact, p_shuf=p_shuf, p_d=p_d_exact, p_six=p_six,
        lr_keys=lr_keys_exact, q6_u=q6_u, low_u=low_u, low_pref=low_pref,
        full_state_id_acc=float(0.5 * p_full_exact.max(axis=1).sum()),
        six_state_id_acc=float(0.5 * p_six.max(axis=1).sum()),
        d_state_id_acc=float(0.5 * p_d_exact.max(axis=1).sum()),
        d0_exact_symmetry_diff=float(abs(p_d_exact[h, 0] - p_d_exact[h, 1])),
    )


def exact_policy_rates(h_tab: dict, dc: np.ndarray, return_decisions: bool = False):
    """Exact action-AAA rates (r_E, r_O) with bit-exact symmetric tie handling (expected_diff >= 0.0 -> AAA)."""
    dl, dh = float(dc[0]), float(dc[1])
    # Exact tie guard at 0.0: for bit-exact equal probs (e.g. D=0) with dl == -dh, p0*dl + p1*dh == 0.0 >= 0.0!
    score_f = h_tab["p_full"] @ dc
    ch_f = (score_f >= 0.0).astype(np.float64)
    r_full = np.clip(ch_f @ h_tab["p_full"], 0.0, 1.0)
    r_shuf = np.clip(ch_f @ h_tab["p_shuf"], 0.0, 1.0)

    score_d = h_tab["p_d"] @ dc
    ch_d = (score_d >= 0.0).astype(np.float64)
    r_d = np.clip(ch_d @ h_tab["p_d"], 0.0, 1.0)

    q6_u, low_u, low_pref = h_tab["q6_u"], h_tab["low_u"], h_tab["low_pref"]
    tot = low_pref[-1]
    if dl >= 0.0 and dh >= 0.0:
        r_six = tot.copy()
    elif dl < 0.0 and dh < 0.0:
        r_six = np.zeros(2, dtype=np.float64)
    elif dh > dl:
        t = -dl / (dh - dl)
        idx = int(np.searchsorted(q6_u, t, side="left"))
        while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) >= 0.0:
            idx -= 1
        while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) < 0.0:
            idx += 1
        r_six = tot - low_pref[idx]
    else:
        t = dl / (dl - dh)
        idx = int(np.searchsorted(q6_u, t, side="right"))
        while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) >= 0.0:
            idx += 1
        while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) < 0.0:
            idx -= 1
        r_six = low_pref[idx]
    r_six = np.clip(r_six, 0.0, 1.0)

    # Rep-5 noisy feedback of D's 1-bit action decision (5 bits, BSC eps=0.20, p_err=0.05792) + Bayes redecision
    py1 = (1.0 - REP5_ERR_PROB) * r_d + REP5_ERR_PROB * (1.0 - r_d)
    p_r5 = np.vstack([1.0 - py1, py1])
    ch_r5 = (p_r5 @ dc >= 0.0).astype(np.float64)
    r_rep5 = np.clip(ch_r5 @ p_r5, 0.0, 1.0)

    st_aaa = bool(dc.sum() >= 0.0)
    r_static = np.array([1.0, 1.0] if st_aaa else [0.0, 0.0], dtype=np.float64)
    out = dict(
        full=r_full, six=r_six, shuf=r_shuf, d=r_d, rep5=r_rep5, static=r_static,
        best_static_action=("AAA" if st_aaa else "AAB"),
    )
    if return_decisions:
        out["decisions"] = dict(
            full_aaa_bits=ch_f.astype(np.uint8).tolist(),
            d_aaa_bits=ch_d.astype(np.uint8).tolist(),
            rep5_aaa_bits=ch_r5.astype(np.uint8).tolist(),
        )
    return out


def action_diffs(u8: np.ndarray, w: float, plabel: str):
    """Return (f = u_AAA - u_AAB, u_AAB) for pair in {'110', '101', '011'}."""
    aab = np.zeros_like(u8)
    for m in range(8):
        b0, b1, b2 = MASKS[m]
        if plabel == "110":
            mp_m, mb_m = (b0 << 2) | (b1 << 1), b2
        elif plabel == "101":
            mp_m, mb_m = (b0 << 2) | b2, (b1 << 1)
        elif plabel == "011":
            mp_m, mb_m = (b1 << 1) | b2, (b0 << 2)
        else:
            raise ValueError(f"Unknown pair: {plabel}")
        aab[..., m] = u8[..., mp_m] + w * u8[..., mb_m]
    return u8 - aab, aab


def select_cal_opt_pair_deterministic(cal_m: np.ndarray) -> str:
    """Tolerance-aware deterministic pair selection (priority: 110 > 101 > 011 within TIE_TOL)."""
    best_pl = PAIR_PRIORITY[0]
    best_val = float(cal_m[PAIR_DEFS[best_pl][0]])
    for pl in PAIR_PRIORITY[1:]:
        v = float(cal_m[PAIR_DEFS[pl][0]])
        if v > best_val + TIE_TOL:
            best_val = v
            best_pl = pl
    return best_pl


def compute_switching_roots(u8: np.ndarray, plabel: str) -> dict:
    """
    Exact Two-Axis switching roots (P0-11 FIXED: direct complementary-mask slope, ZERO subtraction!):
      num_z   = P_z^T [u(m) - u(m & p)]
      slope_z = P_z^T [u(m & p_bar)]   (computed DIRECTLY from complementary mask, zero cancellation!)
      w_z     = num_z / slope_z,  z in {E, O}.
    """
    u_mp = np.zeros_like(u8, dtype=np.float64)
    u_mbar = np.zeros_like(u8, dtype=np.float64)
    for m in range(8):
        b0, b1, b2 = MASKS[m]
        if plabel == "110":
            mp_m, mb_m = (b0 << 2) | (b1 << 1), b2
        elif plabel == "101":
            mp_m, mb_m = (b0 << 2) | b2, (b1 << 1)
        elif plabel == "011":
            mp_m, mb_m = (b1 << 1) | b2, (b0 << 2)
        else:
            raise ValueError(f"Unknown pair: {plabel}")
        u_mp[m] = u8[mp_m]
        u_mbar[m] = u8[mb_m]

    num = P_ENV @ (u8 - u_mp)
    slope = P_ENV @ u_mbar
    slopes_valid = bool(np.all(np.isfinite(slope)) and np.all(slope > DENOM_TOL))
    if not slopes_valid:
        return dict(
            valid=False, reason="NONPOSITIVE_OR_NONFINITE_SLOPE",
            slopes=[float(slope[0]), float(slope[1])],
            w_E=None, w_O=None, w_lo=None, w_hi=None, collapsed=True, in_operational_domain=False,
        )
    w_E = float(num[0] / slope[0])
    w_O = float(num[1] / slope[1])
    if not (math.isfinite(w_E) and math.isfinite(w_O)):
        return dict(
            valid=False, reason="NONFINITE_ROOT",
            slopes=[float(slope[0]), float(slope[1])],
            w_E=None, w_O=None, w_lo=None, w_hi=None, collapsed=True, in_operational_domain=False,
        )
    w_lo, w_hi = (w_E, w_O) if w_E <= w_O else (w_O, w_E)
    collapsed = bool((w_hi - w_lo) <= STRICT_TOL)
    in_domain = bool((w_lo > STRICT_TOL) and (w_hi < 1.0 - STRICT_TOL))
    if collapsed:
        reason = "COLLAPSED_INTERVAL"
    elif not in_domain:
        reason = "OUT_OF_OPERATIONAL_DOMAIN"
    else:
        reason = "VALID"
    return dict(
        valid=bool((not collapsed) and in_domain),
        reason=reason,
        slopes=[float(slope[0]), float(slope[1])],
        w_E=w_E, w_O=w_O, w_lo=w_lo, w_hi=w_hi, collapsed=collapsed, in_operational_domain=in_domain,
    )


def find_unexpected_nonfinite(obj, path="root", allowed_null_keys=INTENTIONAL_NULL_KEYS, allow_ineligible_ci_nulls=False):
    """
    Schema-aware recursive validator (P0-12 FIXED):
      - Checks Python floats, NumPy scalars, AND NumPy arrays for NaN/Inf.
      - Flags unexpected None values unless leaf key is explicitly permitted in `allowed_null_keys`
        (or in `INELIGIBLE_CI_KEYS` when `allow_ineligible_ci_nulls=True`).
    """
    bad = []
    if obj is None:
        leaf = path.split(".")[-1].split("[")[0]
        if (leaf not in allowed_null_keys) and (not (allow_ineligible_ci_nulls and leaf in INELIGIBLE_CI_KEYS)):
            bad.append(f"UNEXPECTED_NULL:{path}")
    elif isinstance(obj, bool):
        return bad
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            bad.append(f"NONFINITE:{path}={obj}")
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and (not bool(np.all(np.isfinite(obj)))):
            bad.append(f"NONFINITE_ARRAY:{path}")
    elif isinstance(obj, dict):
        sub_inelig = allow_ineligible_ci_nulls or (obj.get("max_nonpos_u1_boot", 0) not in (0, None)) or (obj.get("n_nonpos_u1_boot", 0) not in (0, None)) or (obj.get("valid_denom") is False)
        for k, v in obj.items():
            bad.extend(find_unexpected_nonfinite(v, f"{path}.{k}", allowed_null_keys, sub_inelig))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(find_unexpected_nonfinite(v, f"{path}[{i}]", allowed_null_keys, allow_ineligible_ci_nulls))
    return bad


# =============================================================================
# 4. Canonical `brentq` Beta Fitting & Scoring (IDENTICAL Solver Contract, P0-06!)
# =============================================================================
def fit_beta_bounded_brentq_cpu(score_arrays, y_int):
    """
    Canonical float64 bounded convex NLL calibration via `scipy.optimize.brentq` (xtol=rtol=1e-13).
    IDENTICAL algorithm & stopping contract to production GPU `brentq` -> < 1e-14 agreement!
    Explicitly rejects any NaN/Inf in inputs, gradients, NLL, or root (P0-06 FIXED!).
    """
    for a in score_arrays:
        if not bool(np.all(np.isfinite(a))):
            return (math.nan, False, False, math.nan, math.nan, "FAILED_NONFINITE")

    xs = [a.astype(np.float64) - np.max(a.astype(np.float64), axis=1, keepdims=True) for a in score_arrays]
    x = np.ascontiguousarray(np.concatenate(xs, axis=0), dtype=np.float64)
    ys = np.tile(y_int, len(score_arrays))
    n = len(ys)
    ii = np.arange(n)
    x_true = x[ii, ys]
    target = float(np.sum(x_true))

    buf = np.empty_like(x)

    def grad(b):
        np.multiply(x, b, out=buf)
        np.exp(buf, out=buf)
        return float((np.sum(np.einsum("ij,ij->i", buf, x) / np.sum(buf, axis=1)) - target) / n)

    def nll(b):
        np.multiply(x, b, out=buf)
        np.exp(buf, out=buf)
        lse = np.log(np.sum(buf, axis=1))
        return float(-np.mean(b * x_true - lse))

    g_lo = grad(BETA_MIN)
    nll_lo = nll(BETA_MIN)
    if not (math.isfinite(g_lo) and math.isfinite(nll_lo)):
        return (math.nan, False, False, g_lo, nll_lo, "FAILED_NONFINITE")
    if g_lo >= 0.0:
        return (BETA_MIN, True, False, g_lo, nll_lo, "BOUND_LOWER")

    g_hi = grad(BETA_MAX)
    nll_hi = nll(BETA_MAX)
    if not (math.isfinite(g_hi) and math.isfinite(nll_hi)):
        return (math.nan, False, False, g_hi, nll_hi, "FAILED_NONFINITE")
    if g_hi <= 0.0:
        return (BETA_MAX, False, True, g_hi, nll_hi, "BOUND_UPPER")

    try:
        b = float(brentq(grad, BETA_MIN, BETA_MAX, xtol=BETA_XTOL, rtol=BETA_RTOL))
    except Exception:
        return (math.nan, False, False, math.nan, math.nan, "FAILED_CONVERGENCE")
    g_b, nll_b = grad(b), nll(b)
    if not (math.isfinite(b) and math.isfinite(g_b) and math.isfinite(nll_b)):
        return (b, False, False, g_b, nll_b, "FAILED_NONFINITE")
    if abs(g_b) > BETA_GRAD_TOL:
        return (b, False, False, g_b, nll_b, "FAILED_CONVERGENCE")
    return (b, False, False, g_b, nll_b, "INTERIOR_CONVERGED")


def eval_scores_cpu(sc_dict, betas, y_int, n_real=N_REAL, n_obj=N_OBJECTS, n_views=N_VIEWS_SPLIT, return_frame_u=False):
    """Evaluate per-object utility (n_obj, 8), fractional-tie accuracy (n_obj, 8), and optional frame_u on CPU."""
    u_obj = np.zeros((n_obj, 8), dtype=np.float64)
    acc_obj = np.zeros((n_obj, 8), dtype=np.float64)
    acc_obj[:, 0] = 1.0 / float(n_obj)
    u_fr = np.zeros((n_real, n_obj, n_views, 8), dtype=np.float64) if return_frame_u else None
    idx = np.arange(len(y_int))
    for m in range(1, 8):
        k_sz = int(M_ARR[m].sum())
        b = betas[k_sz] if isinstance(betas, dict) else float(betas)
        a = sc_dict[m].astype(np.float64)
        rm = np.max(a, axis=1, keepdims=True)
        im = (a == rm)
        corr = np.where(im[idx, y_int], 1.0 / np.sum(im, axis=1).astype(np.float64), 0.0)
        acc_obj[:, m] = corr.reshape(n_real, n_obj, n_views).mean(axis=(0, 2))
        lg = a * b
        mx = np.max(lg, axis=1)
        lse = mx + np.log(np.sum(np.exp(lg - mx[:, None]), axis=1))
        fv = (LOG100 + (lg[idx, y_int] - lse)).reshape(n_real, n_obj, n_views)
        if return_frame_u:
            u_fr[:, :, :, m] = fv
        u_obj[:, m] = fv.mean(axis=(0, 2))
    return (u_obj, acc_obj, u_fr) if return_frame_u else (u_obj, acc_obj)


# =============================================================================
# 5. Wire-Level Framed INT8 Serialization, Flush Packets & 24-Slot Schedule (P0-09!)
# =============================================================================
def serialize_int8_packets_wire(q_u8: np.ndarray, codec_id: int = PKT_CODEC_INT8, seq_start: int = 0) -> bytes:
    """Serialize (n_vec, 768) uint8 payloads into 784-byte framed wire packets with CRC32."""
    n_vec, dim = q_u8.shape
    assert dim == PKT_PAYLOAD_BYTES, f"Expected 768 dim, got {dim}"
    buf = bytearray(n_vec * PKT_TOTAL_BYTES)
    for i in range(n_vec):
        pay = q_u8[i].tobytes()
        crc = zlib.crc32(pay) & 0xFFFFFFFF
        hdr = struct.pack(PKT_HEADER_FMT, PKT_MAGIC, PKT_VERSION, codec_id, PKT_PAYLOAD_BYTES, seq_start + i, crc)
        off = i * PKT_TOTAL_BYTES
        buf[off:off + PKT_HEADER_BYTES] = hdr
        buf[off + PKT_HEADER_BYTES:off + PKT_TOTAL_BYTES] = pay
    return bytes(buf)


def serialize_flush_packets_wire(n_flush: int = 3, seq_start: int = 69) -> bytes:
    """Serialize explicit 784-byte zero-payload CRC32-framed flush packets (PKT_CODEC_FLUSH=0, P0-09!)."""
    zeros = np.zeros((n_flush, PKT_PAYLOAD_BYTES), dtype=np.uint8)
    return serialize_int8_packets_wire(zeros, codec_id=PKT_CODEC_FLUSH, seq_start=seq_start)


def decode_int8_packets_wire(wire_bytes: bytes, expected_n_vec: int, expected_codec: int = PKT_CODEC_INT8, seq_start: int = 0) -> np.ndarray:
    """Decode (n_vec, 768) uint8 payloads EXCLUSIVELY from framed wire bytes; hard fail on any corruption."""
    if len(wire_bytes) != expected_n_vec * PKT_TOTAL_BYTES:
        raise ValueError(f"Wire length mismatch: {len(wire_bytes)} != {expected_n_vec * PKT_TOTAL_BYTES}")
    dec = np.empty((expected_n_vec, PKT_PAYLOAD_BYTES), dtype=np.uint8)
    for i in range(expected_n_vec):
        off = i * PKT_TOTAL_BYTES
        magic, ver, cid, plen, seq_i, crc_h = struct.unpack(PKT_HEADER_FMT, wire_bytes[off:off + PKT_HEADER_BYTES])
        if not (magic == PKT_MAGIC and ver == PKT_VERSION and cid == expected_codec and plen == PKT_PAYLOAD_BYTES and seq_i == seq_start + i):
            raise ValueError(f"Corrupt packet header at seq {seq_start + i}")
        pay = wire_bytes[off + PKT_HEADER_BYTES:off + PKT_TOTAL_BYTES]
        if (zlib.crc32(pay) & 0xFFFFFFFF) != crc_h:
            raise ValueError(f"CRC32 corruption detected at packet seq {seq_start + i}")
        dec[i] = np.frombuffer(pay, dtype=np.uint8)
    return dec


def verify_24slot_interleaver_wire_schedule(q_u8_burst_24x3: np.ndarray, burst_masks_24: np.ndarray) -> dict:
    """
    Construct & verify BOTH complete 24-slot wire schedules from real framed bytes (P0-09 FIXED!):
      - Uncoded schedule: 24 slots x 3 views = 72 INT8 packets = 56,448 B = 451,584 wire bits.
      - Interleaved (+1-block) schedule: slot t carries (v0[t], v1[t], v2[t-1]) for t=1..22;
        slot 0 carries (v0[0], v1[0], FLUSH_0); slot 23 carries (FLUSH_1, FLUSH_2, v2[22]);
        total = 69 INT8 data packets + 3 explicit PKT_CODEC_FLUSH packets = 72 packets = 451,584 wire bits!
      - Applies exact erasure masks `burst_masks_24` on the wire stream and verifies every completed frame's
        decoded bytes match original payloads and effective mask M'_t = (M_t & 6) | (M_{t+1} & 1)!
    """
    assert q_u8_burst_24x3.shape == (TRACE_BURST_LEN, 3, PKT_PAYLOAD_BYTES)
    assert burst_masks_24.shape == (TRACE_BURST_LEN,)

    # 1. Uncoded 72-packet wire stream
    unc_wire = serialize_int8_packets_wire(q_u8_burst_24x3.reshape(72, PKT_PAYLOAD_BYTES), codec_id=PKT_CODEC_INT8, seq_start=0)
    assert len(unc_wire) == 72 * PKT_TOTAL_BYTES
    unc_dec = decode_int8_packets_wire(unc_wire, 72, expected_codec=PKT_CODEC_INT8, seq_start=0).reshape(24, 3, PKT_PAYLOAD_BYTES)
    assert np.array_equal(unc_dec, q_u8_burst_24x3)

    # 2. Interleaved 72-packet wire stream (69 data packets + 3 real PKT_CODEC_FLUSH packets!)
    slot_pkts = []
    flush_positions = []
    seq = 0
    for t in range(TRACE_BURST_LEN):
        for cam in range(3):
            is_flush = (t == 0 and cam == 2) or (t == 23 and cam in (0, 1))
            if is_flush:
                pkt = serialize_flush_packets_wire(1, seq_start=seq)
                flush_positions.append([t, cam, seq])
            else:
                src_t = t if cam in (0, 1) else (t - 1)
                pkt = serialize_int8_packets_wire(q_u8_burst_24x3[src_t:src_t + 1, cam, :], codec_id=PKT_CODEC_INT8, seq_start=seq)
            slot_pkts.append((t, cam, is_flush, seq, pkt))
            seq += 1
    assert len(slot_pkts) == 72 and len(flush_positions) == 3
    int_wire = b"".join(x[4] for x in slot_pkts)
    assert len(int_wire) == len(unc_wire) == 72 * PKT_TOTAL_BYTES

    # 3. Erase packets according to burst_masks_24 & reconstruct 23 completed frames strictly from surviving wire bytes!
    recv_cam = {}
    flush_verified = 0
    for t, cam, is_flush, sq, pkt in slot_pkts:
        bit = (int(burst_masks_24[t]) >> (2 - cam)) & 1
        if is_flush:
            # Verify flush header & CRC32 even before channel
            f_dec = decode_int8_packets_wire(pkt, 1, expected_codec=PKT_CODEC_FLUSH, seq_start=sq)
            assert np.all(f_dec == 0)
            flush_verified += 1
            continue
        if bit == 1:
            pay = decode_int8_packets_wire(pkt, 1, expected_codec=PKT_CODEC_INT8, seq_start=sq)[0]
            src_t = t if cam in (0, 1) else (t - 1)
            recv_cam[(src_t, cam)] = pay

    mismatches = 0
    for ft in range(TRACE_BURST_LEN - 1):
        eff_m = 0
        for cam in range(3):
            if (ft, cam) in recv_cam:
                assert np.array_equal(recv_cam[(ft, cam)], q_u8_burst_24x3[ft, cam])
                eff_m |= (1 << (2 - cam))
        exp_m = (int(burst_masks_24[ft]) & 6) | (int(burst_masks_24[ft + 1]) & 1)
        if eff_m != exp_m:
            mismatches += 1
    assert mismatches == 0 and flush_verified == 3
    return dict(
        uncoded_wire_bytes=len(unc_wire),
        interleaved_wire_bytes=len(int_wire),
        wire_bits_per_burst=len(int_wire) * 8,
        data_packets_interleaved=69,
        flush_packets_interleaved=3,
        flush_positions=flush_positions,
        completed_frames=23,
        effective_mask_mismatches=mismatches,
        equal_wire_charge_verified=True,
    )


# =============================================================================
# 6. Complete Track 1 (Gates A, B, C, Interleaver + 7-Branch Table) & Track 2 (T2-P1..P4)
# =============================================================================
def eval_norm_policy_boot(ev_u_obj: np.ndarray, rates_2: np.ndarray, w_val: float, boot_w: np.ndarray, plabel: str = "110", norm_u_obj=None):
    _, aab_e = action_diffs(ev_u_obj, w_val, plabel)
    u_pol_obj = np.zeros(ev_u_obj.shape[0], dtype=np.float64)
    for e in (0, 1):
        r_e = float(rates_2[e])
        u_pol_obj += 0.5 * (r_e * (ev_u_obj @ P_ENV[e]) + (1.0 - r_e) * (aab_e @ P_ENV[e]))
    ref_obj = ev_u_obj if norm_u_obj is None else norm_u_obj
    u1_obj = ref_obj[:, [1, 2, 4]].mean(axis=1)
    u1_mean = float(u1_obj.mean())
    if (not math.isfinite(u1_mean)) or (u1_mean <= DENOM_TOL):
        return None, None, int(boot_w.shape[0])
    pt = float(u_pol_obj.mean() / u1_mean)
    b_u1 = boot_w @ u1_obj
    n_nonpos = int(np.sum((~np.isfinite(b_u1)) | (b_u1 <= DENOM_TOL)))
    if n_nonpos > 0:
        return pt, None, n_nonpos
    return pt, (boot_w @ u_pol_obj) / b_u1, 0


def evaluate_track1_gate_a(cal_5: np.ndarray, ev_5: np.ndarray, h16: dict, boot_w: np.ndarray, w_val: float = 0.23, plabel: str = "110") -> dict:
    """Exact R28 Gate A with full schema & per-seed denom failure propagation (P0-08 FIXED!)."""
    cm_pool = cal_5.mean(axis=(0, 1))
    u1_cal = float(cm_pool[[1, 2, 4]].mean())
    empty_crit = {f"c{i}": False for i in range(1, 7)}
    if (not math.isfinite(u1_cal)) or (u1_cal <= DENOM_TOL):
        return dict(
            valid_denom=False, any_seed_invalid_denom=True, n_nonpos_u1_boot=int(boot_w.shape[0]),
            w=w_val, pair=plabel, best_static_action="UNDEFINED", cal_dc=[0.0, 0.0], policy_rates={},
            F=None, S=None, Q=None, D=None, BestStatic=None,
            F_minus_S=None, F_minus_S_ci95=[None, None], F_minus_Q=None, F_minus_Q_ci95=[None, None],
            Q_minus_S=None, Q_minus_S_ci95=[None, None], F_minus_BestStatic=None, F_minus_BestStatic_ci95=[None, None],
            zero_gain_case=True, shuffle_removal_uncapped=None, seeds_F_minus_S_gt_0=0,
            per_seed={str(sd): dict(F_minus_S=None, valid_denom=False) for sd in SEEDS},
            criteria=empty_crit, gate_a_pass=False,
        )
    u_cn = cm_pool / u1_cal
    fc, _ = action_diffs(u_cn, w_val, plabel)
    dc = P_ENV @ fc
    rates = exact_policy_rates(h16, dc)

    ev_m = ev_5.mean(axis=0)
    F_p, F_b, np_f = eval_norm_policy_boot(ev_m, rates["full"], w_val, boot_w, plabel)
    S_p, S_b, _ = eval_norm_policy_boot(ev_m, rates["six"], w_val, boot_w, plabel)
    Q_p, Q_b, _ = eval_norm_policy_boot(ev_m, rates["shuf"], w_val, boot_w, plabel)
    D_p, D_b, _ = eval_norm_policy_boot(ev_m, rates["d"], w_val, boot_w, plabel)
    St_p, St_b, _ = eval_norm_policy_boot(ev_m, rates["static"], w_val, boot_w, plabel)

    if any(v is None for v in (F_p, S_p, Q_p, D_p, St_p)):
        return dict(
            valid_denom=False, any_seed_invalid_denom=True, n_nonpos_u1_boot=int(boot_w.shape[0]),
            w=w_val, pair=plabel, best_static_action=rates["best_static_action"],
            cal_dc=[float(dc[0]), float(dc[1])], policy_rates={k: rates[k].tolist() for k in ("full", "six", "shuf", "d", "static")},
            F=None, S=None, Q=None, D=None, BestStatic=None,
            F_minus_S=None, F_minus_S_ci95=[None, None], F_minus_Q=None, F_minus_Q_ci95=[None, None],
            Q_minus_S=None, Q_minus_S_ci95=[None, None], F_minus_BestStatic=None, F_minus_BestStatic_ci95=[None, None],
            zero_gain_case=True, shuffle_removal_uncapped=None, seeds_F_minus_S_gt_0=0,
            per_seed={str(sd): dict(F_minus_S=None, valid_denom=False) for sd in SEEDS},
            criteria=empty_crit, gate_a_pass=False,
        )

    fs_p, fq_p, qs_p, fst_p = F_p - S_p, F_p - Q_p, Q_p - S_p, F_p - St_p
    valid_boot = (np_f == 0 and all(v is not None for v in (F_b, S_b, Q_b, St_b)))
    fs_ci = ci95_linear(F_b - S_b) if valid_boot else [None, None]
    fq_ci = ci95_linear(F_b - Q_b) if valid_boot else [None, None]
    qs_ci = ci95_linear(Q_b - S_b) if valid_boot else [None, None]
    fst_ci = ci95_linear(F_b - St_b) if valid_boot else [None, None]

    seeds_pos = 0
    any_seed_bad = False
    per_seed = {}
    for si, sd in enumerate(SEEDS):
        cms = cal_5[si].mean(axis=0)
        u1s = float(cms[[1, 2, 4]].mean())
        if (not math.isfinite(u1s)) or (u1s <= DENOM_TOL):
            any_seed_bad = True
            per_seed[str(sd)] = dict(F_minus_S=None, valid_denom=False)
            continue
        fcs, _ = action_diffs(cms / u1s, w_val, plabel)
        rs_s = exact_policy_rates(h16, P_ENV @ fcs)
        fp_s, _, _ = eval_norm_policy_boot(ev_5[si], rs_s["full"], w_val, boot_w, plabel)
        sp_s, _, _ = eval_norm_policy_boot(ev_5[si], rs_s["six"], w_val, boot_w, plabel)
        if fp_s is None or sp_s is None:
            any_seed_bad = True
            per_seed[str(sd)] = dict(F_minus_S=None, valid_denom=False)
            continue
        diff_s = fp_s - sp_s
        if diff_s > STRICT_TOL:
            seeds_pos += 1
        per_seed[str(sd)] = dict(F_minus_S=diff_s, valid_denom=True)

    zero_gain = bool(abs(fs_p) <= 1e-14)
    shuf_rem = None if zero_gain else float(fq_p / fs_p)
    c1 = bool(fs_p >= 0.001)
    c2 = bool(valid_boot and fs_ci[0] > STRICT_TOL)
    c3 = bool((not any_seed_bad) and (seeds_pos == len(SEEDS)))
    c4 = bool(valid_boot and fq_ci[0] > STRICT_TOL)
    c5 = bool((not zero_gain) and (fs_p > 0.0) and (qs_p <= 0.10 * fs_p))
    c6 = bool(valid_boot and fst_ci[0] > STRICT_TOL)
    return dict(
        valid_denom=bool(not any_seed_bad), any_seed_invalid_denom=any_seed_bad,
        n_nonpos_u1_boot=np_f, w=w_val, pair=plabel,
        best_static_action=rates["best_static_action"],
        cal_dc=[float(dc[0]), float(dc[1])],
        policy_rates={k: rates[k].tolist() for k in ("full", "six", "shuf", "d", "static")},
        F=F_p, S=S_p, Q=Q_p, D=D_p, BestStatic=St_p,
        F_minus_S=fs_p, F_minus_S_ci95=fs_ci,
        F_minus_Q=fq_p, F_minus_Q_ci95=fq_ci,
        Q_minus_S=qs_p, Q_minus_S_ci95=qs_ci,
        F_minus_BestStatic=fst_p, F_minus_BestStatic_ci95=fst_ci,
        zero_gain_case=zero_gain, shuffle_removal_uncapped=shuf_rem,
        seeds_F_minus_S_gt_0=seeds_pos, per_seed=per_seed,
        criteria=dict(c1=c1, c2=c2, c3=c3, c4=c4, c5=c5, c6=c6),
        gate_a_pass=bool((not any_seed_bad) and c1 and c2 and c3 and c4 and c5 and c6),
    )


def evaluate_track1_gate_b(u_dict_lvl: dict, boot_w: np.ndarray) -> dict:
    """
    Exact R28 Gate B with COMPLETE schema even on zero denom & PER-QUANTITY independent CIs (P0-08 FIXED!):
    An invalid `0_I` bootstrap draw ONLY nulls `T_0I` & `T_60_minus_T_0I` CIs without wiping unaffected `T/R/A/B/J`!
    """
    def _k3_pb(arr5):
        ev = arr5.mean(axis=0)
        m = ev.mean(axis=0)
        u1 = float(m[[1, 2, 4]].mean())
        if (not math.isfinite(u1)) or (u1 <= DENOM_TOL):
            return None, None, int(boot_w.shape[0])
        k_pt = float((m / u1) @ SIGNS)
        b = boot_w @ ev
        d = b[:, [1, 2, 4]].mean(axis=1)
        n_np = int(np.sum((~np.isfinite(d)) | (d <= DENOM_TOL)))
        if n_np > 0:
            return k_pt, None, n_np
        return k_pt, (b / d[:, None]) @ SIGNS, 0

    keys = {
        "I0": ("60", "indep_pose", "fixed_beta1"),
        "W0": ("60", "wrong_pose", "fixed_beta1"),
        "C0": ("60", "common_pose", "fixed_beta1"),
        "C1": ("60", "common_pose", "subset_beta"),
        "W1": ("60", "wrong_pose", "subset_beta"),
        "I1": ("60", "indep_pose", "subset_beta"),
        "FA1": ("60", "feature_avg", "subset_beta"),
        "I0_0D": ("0_D", "indep_pose", "fixed_beta1"),
        "C1_0D": ("0_D", "common_pose", "subset_beta"),
        "I0_0I": ("0_I", "indep_pose", "fixed_beta1"),
        "C1_0I": ("0_I", "common_pose", "subset_beta"),
    }
    pts, bs, nps = {}, {}, {}
    for k, tup in keys.items():
        pts[k], bs[k], nps[k] = _k3_pb(u_dict_lvl[tup])
    max_np = max(nps.values())
    all_pts_valid = all(v is not None for v in pts.values())

    def _sub(a, b):
        return None if (a is None or b is None) else float(a - b)

    def _ci_diff(ba, bb):
        return ci95_linear(ba - bb) if (ba is not None and bb is not None) else [None, None]

    R_pt = _sub(pts["I0"], pts["W0"])
    A_pt = _sub(pts["W0"], pts["C0"])
    B_pt = _sub(pts["C0"], pts["C1"])
    Rp_pt = _sub(pts["I1"], pts["W1"])
    Ap_pt = _sub(pts["W1"], pts["C1"])
    Bp_pt = _sub(pts["I0"], pts["I1"])
    T_pt = _sub(pts["I0"], pts["C1"])
    J_pt = _sub(Bp_pt, B_pt)
    abs_sup_pt = None if (pts["FA1"] is None or pts["C1"] is None) else float(abs(pts["FA1"]) - abs(pts["C1"]))
    T0D_pt = _sub(pts["I0_0D"], pts["C1_0D"])
    T0I_pt = _sub(pts["I0_0I"], pts["C1_0I"])
    Tm0D_pt = _sub(T_pt, T0D_pt)
    Tm0I_pt = _sub(T_pt, T0I_pt)

    if all(v is not None for v in (R_pt, A_pt, B_pt, Rp_pt, Ap_pt, Bp_pt, T_pt, J_pt)):
        tel_err = float(max(abs((R_pt + A_pt + B_pt) - T_pt), abs((Rp_pt + Ap_pt + Bp_pt) - T_pt), abs(J_pt - ((R_pt + A_pt) - (Rp_pt + Ap_pt)))))
    else:
        tel_err = None

    # Per-quantity independent CIs (P0-08 FIXED!)
    T_b = (bs["I0"] - bs["C1"]) if (bs["I0"] is not None and bs["C1"] is not None) else None
    B_b = (bs["C0"] - bs["C1"]) if (bs["C0"] is not None and bs["C1"] is not None) else None
    Bp_b = (bs["I0"] - bs["I1"]) if (bs["I0"] is not None and bs["I1"] is not None) else None
    T0D_b = (bs["I0_0D"] - bs["C1_0D"]) if (bs["I0_0D"] is not None and bs["C1_0D"] is not None) else None
    T0I_b = (bs["I0_0I"] - bs["C1_0I"]) if (bs["I0_0I"] is not None and bs["C1_0I"] is not None) else None

    cis = dict(
        T=ci95_linear(T_b) if T_b is not None else [None, None],
        R=_ci_diff(bs["I0"], bs["W0"]),
        A=_ci_diff(bs["W0"], bs["C0"]),
        B=ci95_linear(B_b) if B_b is not None else [None, None],
        R_prime=_ci_diff(bs["I1"], bs["W1"]),
        A_prime=_ci_diff(bs["W1"], bs["C1"]),
        B_prime=ci95_linear(Bp_b) if Bp_b is not None else [None, None],
        J=_ci_diff(Bp_b, B_b),
        abs_sup=ci95_linear(np.abs(bs["FA1"]) - np.abs(bs["C1"])) if (bs["FA1"] is not None and bs["C1"] is not None) else [None, None],
        T_0D=ci95_linear(T0D_b) if T0D_b is not None else [None, None],
        T_0I=ci95_linear(T0I_b) if T0I_b is not None else [None, None],
        T_60_minus_T_0D=_ci_diff(T_b, T0D_b),
        T_60_minus_T_0I=_ci_diff(T_b, T0I_b),
    )

    c_T = bool(T_pt is not None and cis["T"][0] is not None and T_pt >= 0.10 and cis["T"][0] > STRICT_TOL)
    c_R = bool(cis["R"][0] is not None and cis["R"][0] > STRICT_TOL)
    c_A = bool(cis["A"][0] is not None and cis["A"][0] > STRICT_TOL)
    c_B = bool(cis["B"][0] is not None and cis["B"][0] > STRICT_TOL)
    c_J = bool(cis["J"][1] is not None and cis["J"][1] < -STRICT_TOL)
    c_asup = bool(abs_sup_pt is not None and cis["abs_sup"][0] is not None and abs_sup_pt >= 0.05 and cis["abs_sup"][0] > STRICT_TOL)
    c_0D = bool(cis["T_60_minus_T_0D"][0] is not None and cis["T_60_minus_T_0D"][0] > STRICT_TOL)
    c_0I = bool(cis["T_60_minus_T_0I"][0] is not None and cis["T_60_minus_T_0I"][0] > STRICT_TOL)
    c_tel = bool(tel_err is not None and tel_err <= 1e-12)

    if not all_pts_valid:
        sup_ok = False
        mech_ok = False
        gb_class = "GATE_B_NONPOS_POINT_U1"
    elif max_np > 0:
        sup_ok = False
        mech_ok = False
        gb_class = f"NORM_BOOT_UNDEFINED_NONPOS_U1_{max_np}"
    else:
        sup_ok = bool(c_T and c_asup and c_0D and c_0I and c_tel)
        mech_ok = bool(c_R and c_A and c_B and c_J)
        gb_class = (
            "GATE_B_FULL_MECHANISM_PASS" if (sup_ok and mech_ok)
            else ("SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED" if sup_ok else "GATE_B_FAILED")
        )

    return dict(
        valid_denom=bool(all_pts_valid),
        per_key_nonpos_u1_boot=dict(nps),
        max_nonpos_u1_boot=max_np,
        K={f"K_{k}": (None if v is None else float(v)) for k, v in pts.items()},
        T=T_pt, T_ci95=cis["T"],
        R=R_pt, R_ci95=cis["R"], A=A_pt, A_ci95=cis["A"], B=B_pt, B_ci95=cis["B"],
        R_prime=Rp_pt, R_prime_ci95=cis["R_prime"], A_prime=Ap_pt, A_prime_ci95=cis["A_prime"],
        B_prime=Bp_pt, B_prime_ci95=cis["B_prime"],
        J=J_pt, J_ci95=cis["J"],
        abs_sup=abs_sup_pt, abs_sup_ci95=cis["abs_sup"],
        T_0D=T0D_pt, T_0D_ci95=cis["T_0D"], T_0I=T0I_pt, T_0I_ci95=cis["T_0I"],
        T_60_minus_T_0D=Tm0D_pt, T_60_minus_T_0D_ci95=cis["T_60_minus_T_0D"],
        T_60_minus_T_0I=Tm0I_pt, T_60_minus_T_0I_ci95=cis["T_60_minus_T_0I"],
        telescoping_err=tel_err,
        criteria=dict(c_T=c_T, c_R=c_R, c_A=c_A, c_B=c_B, c_J=c_J, c_abs_sup=c_asup, c_0D=c_0D, c_0I=c_0I, c_tel=c_tel),
        suppression_survives=sup_ok,
        classification=gb_class,
        gate_b_pass=bool(sup_ok and mech_ok),
    )


def evaluate_track1_gate_c_codec(cal_i8: np.ndarray, ev_i8: np.ndarray, cal_fp: np.ndarray, ev_fp: np.ndarray, h16: dict, boot_w: np.ndarray, w_val: float = 0.23, plabel: str = "110") -> dict:
    """Exact R28 Gate C codec test with consistent STRICT_TOL on -0.005 fidelity margin (P0-12 FIXED!)."""
    cm_f = cal_fp.mean(axis=0)
    u1_cf = float(cm_f[[1, 2, 4]].mean())
    cm_i = cal_i8.mean(axis=0)
    u1_ci = float(cm_i[[1, 2, 4]].mean())
    if (not math.isfinite(u1_cf)) or (u1_cf <= DENOM_TOL) or (not math.isfinite(u1_ci)) or (u1_ci <= DENOM_TOL):
        return dict(
            valid_denom=False, n_nonpos_u1_boot=int(boot_w.shape[0]), w=w_val, pair=plabel,
            U_INT8_matched_fp32policy=None, U_FP32_fp32policy=None,
            U_INT8_minus_U_FP32=None, U_INT8_minus_U_FP32_ci95=[None, None],
            INT8_Full_minus_Six=None, INT8_Full_minus_Six_ci95=[None, None],
            c_fidelity_gt_m0005=False, c_int8_fs_gt_0=False, gate_c_codec_pass=False,
        )

    fc_f, _ = action_diffs(cm_f / u1_cf, w_val, plabel)
    rates_f = exact_policy_rates(h16, P_ENV @ fc_f)
    fc_i, _ = action_diffs(cm_i / u1_ci, w_val, plabel)
    rates_i = exact_policy_rates(h16, P_ENV @ fc_i)

    U_i8_matched_p, U_i8_matched_b, np1 = eval_norm_policy_boot(ev_i8, rates_f["full"], w_val, boot_w, plabel, norm_u_obj=ev_fp)
    U_fp_p, U_fp_b, np2 = eval_norm_policy_boot(ev_fp, rates_f["full"], w_val, boot_w, plabel, norm_u_obj=ev_fp)
    Fi_p, Fi_b, np3 = eval_norm_policy_boot(ev_i8, rates_i["full"], w_val, boot_w, plabel, norm_u_obj=ev_fp)
    Si_p, Si_b, np4 = eval_norm_policy_boot(ev_i8, rates_i["six"], w_val, boot_w, plabel, norm_u_obj=ev_fp)
    max_np = max(np1, np2, np3, np4)
    if max_np > 0 or any(v is None for v in (U_i8_matched_p, U_fp_p, Fi_p, Si_p)):
        return dict(
            valid_denom=False, n_nonpos_u1_boot=max_np, w=w_val, pair=plabel,
            U_INT8_matched_fp32policy=U_i8_matched_p, U_FP32_fp32policy=U_fp_p,
            U_INT8_minus_U_FP32=None, U_INT8_minus_U_FP32_ci95=[None, None],
            INT8_Full_minus_Six=None, INT8_Full_minus_Six_ci95=[None, None],
            c_fidelity_gt_m0005=False, c_int8_fs_gt_0=False, gate_c_codec_pass=False,
        )

    fid_p = U_i8_matched_p - U_fp_p
    fid_ci = ci95_linear(U_i8_matched_b - U_fp_b)
    fs_p = Fi_p - Si_p
    fs_ci = ci95_linear(Fi_b - Si_b)
    c_fid = bool(fid_ci[0] > -0.005 + STRICT_TOL)  # P0-12 consistent STRICT_TOL margin!
    c_fs = bool(fs_ci[0] > STRICT_TOL)
    return dict(
        valid_denom=True, n_nonpos_u1_boot=0, w=w_val, pair=plabel,
        fp32_policy_rates={k: rates_f[k].tolist() for k in ("full", "six")},
        int8_policy_rates={k: rates_i[k].tolist() for k in ("full", "six")},
        U_INT8_matched_fp32policy=U_i8_matched_p, U_FP32_fp32policy=U_fp_p,
        U_INT8_minus_U_FP32=fid_p, U_INT8_minus_U_FP32_ci95=fid_ci,
        INT8_Full_minus_Six=fs_p, INT8_Full_minus_Six_ci95=fs_ci,
        c_fidelity_gt_m0005=c_fid, c_int8_fs_gt_0=c_fs,
        gate_c_codec_pass=bool(c_fid and c_fs),
    )


def evaluate_interleaver_1blk(frame_u: np.ndarray, traces: np.ndarray, int8_ev_u5: np.ndarray, boot_w: np.ndarray) -> tuple:
    """Guarded 576,000-slot paired +1-block interleaver evaluation (P0-08 FIXED: zero unguarded division!)."""
    s_i = np.arange(len(SEEDS))[:, None, None, None, None]
    r_i = np.arange(N_REAL)[None, :, None, None, None]
    o_i = np.arange(N_OBJECTS)[None, None, :, None, None]
    t_a = np.arange(TRACE_BURST_LEN)[None, None, None, None, :]
    t_in = np.arange(TRACE_BURST_LEN - 1)[None, None, None, None, :]
    u_unc_obj = frame_u[s_i, r_i, o_i, t_a, traces].mean(axis=(0, 1, 3, 4))
    m_int = (traces[:, :, :, :, :-1] & 6) | (traces[:, :, :, :, 1:] & 1)
    u_int_obj = frame_u[s_i, r_i, o_i, t_in, m_int].sum(axis=4).mean(axis=(0, 1, 3)) / float(TRACE_BURST_LEN)
    u1_i8_obj = int8_ev_u5.mean(axis=0)[:, [1, 2, 4]].mean(axis=1)
    u1_mean = float(u1_i8_obj.mean())
    b_u1 = boot_w @ u1_i8_obj
    n_nonpos = int(np.sum((~np.isfinite(b_u1)) | (b_u1 <= DENOM_TOL)))
    if (not math.isfinite(u1_mean)) or (u1_mean <= DENOM_TOL) or (n_nonpos > 0):
        res = dict(
            valid_denom=False, n_nonpos_u1_boot=max(n_nonpos, 1 if u1_mean <= DENOM_TOL else 0),
            total_paired_slots=int(traces.size), completed_frames_total=int(traces.size // TRACE_BURST_LEN * (TRACE_BURST_LEN - 1)),
            flush_packet_positions_total=int(traces.size // TRACE_BURST_LEN * 3),
            wire_bits_per_24slot_burst=72 * PKT_TOTAL_BYTES * 8,
            U_uncoded_int8=None, U_interleaved_int8=None, lambda_lat_star=None, lambda_lat_star_ci95=[None, None],
            verdict="INTERLEAVER_DENOM_INVALID", rs31_analytical_spec=RS31_ANALYTICAL_SPEC,
        )
        return res, u_unc_obj, u_int_obj

    lam_pt = float((u_int_obj.mean() - u_unc_obj.mean()) / u1_mean)
    lam_ci = ci95_linear(((boot_w @ u_int_obj) - (boot_w @ u_unc_obj)) / b_u1)
    verdict = "INTERLEAVING_SUPPORTED" if (lam_pt >= 0.001 and lam_ci[0] > STRICT_TOL) else ("INTERLEAVING_HARMFUL" if lam_ci[1] < -STRICT_TOL else "INTERLEAVING_UNRESOLVED")
    res = dict(
        valid_denom=True, n_nonpos_u1_boot=0,
        total_paired_slots=int(traces.size),
        completed_frames_total=int(traces.size // TRACE_BURST_LEN * (TRACE_BURST_LEN - 1)),
        flush_packet_positions_total=int(traces.size // TRACE_BURST_LEN * 3),
        wire_bits_per_24slot_burst=72 * PKT_TOTAL_BYTES * 8,
        U_uncoded_int8=float(u_unc_obj.mean() / u1_mean),
        U_interleaved_int8=float(u_int_obj.mean() / u1_mean),
        lambda_lat_star=lam_pt, lambda_lat_star_ci95=lam_ci,
        verdict=verdict, rs31_analytical_spec=RS31_ANALYTICAL_SPEC,
    )
    return res, u_unc_obj, u_int_obj


def classify_track1_total(gate_a_pass: bool, gate_b_class: str, gate_c_codec_pass: bool) -> str:
    """Total 7-branch Track 1 decision table (Patch 9): exhaustive over all 12 valid outcomes!"""
    is_full_b = (gate_b_class == "GATE_B_FULL_MECHANISM_PASS")
    is_supp_b = (gate_b_class == "SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED")
    if gate_a_pass:
        if is_full_b:
            return "TRACK1_FULL_R28_EXTERNAL_TRANSFER" if gate_c_codec_pass else "TRACK1_POLICY_AND_MECHANISM_CODEC_FAIL"
        if is_supp_b:
            return "TRACK1_POLICY_AND_SUPPRESSION_MECHANISM_UNCONFIRMED"
        return "TRACK1_POLICY_ONLY_TRANSFER"
    else:
        if is_full_b:
            return "TRACK1_MECHANISM_WITHOUT_FROZEN_W_POLICY"
        if is_supp_b:
            return "TRACK1_SUPPRESSION_ONLY"
        return "TRACK1_PHASE_B_TRANSFER_FAILURE"


def evaluate_track2_all_gates(
    cal_fa_5: np.ndarray, ev_fa_5: np.ndarray,
    cal_cp_5: np.ndarray, ev_cp_5: np.ndarray,
    gate_b_l2: dict, max_singleton_diff: float,
    h16: dict, boot_w: np.ndarray,
    frozen_route_bool8: np.ndarray = FROZEN_ROUTE_BOOL8,
    w_primary: float = 0.20, pair_primary: str = "110",
) -> dict:
    """Complete Track 2 evaluation (Patches 10–12 + direct complementary-mask slope P0-11!)."""
    cal_sr_5 = np.where(frozen_route_bool8[None, None, :], cal_cp_5, cal_fa_5)
    ev_sr_5 = np.where(frozen_route_bool8[None, None, :], ev_cp_5, ev_fa_5)

    ev_fa_m = ev_fa_5.mean(axis=(0, 1))
    ev_sr_m = ev_sr_5.mean(axis=(0, 1))
    ev_cp_m = ev_cp_5.mean(axis=(0, 1))

    rt_fa = compute_switching_roots(ev_fa_m, pair_primary)
    rt_sr = compute_switching_roots(ev_sr_m, pair_primary)
    rt_cp = compute_switching_roots(ev_cp_m, pair_primary)
    if rt_fa["valid"] and rt_sr["valid"] and rt_cp["valid"]:
        ineqs = dict(
            wL_FA_lt_SR=bool((rt_sr["w_lo"] - rt_fa["w_lo"]) > STRICT_TOL),
            wL_SR_lt_CP=bool((rt_cp["w_lo"] - rt_sr["w_lo"]) > STRICT_TOL),
            wH_FA_lt_SR=bool((rt_sr["w_hi"] - rt_fa["w_hi"]) > STRICT_TOL),
            wH_SR_lt_CP=bool((rt_cp["w_hi"] - rt_sr["w_hi"]) > STRICT_TOL),
            wL_SR_lt_w020=bool((w_primary - rt_sr["w_lo"]) > STRICT_TOL),
            w020_lt_wH_SR=bool((rt_sr["w_hi"] - w_primary) > STRICT_TOL),
        )
        p1_pass = bool(all(ineqs.values()))
    else:
        ineqs = {k: False for k in ("wL_FA_lt_SR", "wL_SR_lt_CP", "wH_FA_lt_SR", "wH_SR_lt_CP", "wL_SR_lt_w020", "w020_lt_wH_SR")}
        p1_pass = False

    cal_sr_m = cal_sr_5.mean(axis=(0, 1))
    fc, _ = action_diffs(cal_sr_m, w_primary, pair_primary)
    dc = P_ENV @ fc
    rates = exact_policy_rates(h16, dc)

    ev_sr_obj = ev_sr_5.mean(axis=0)
    fe, aab_e = action_diffs(ev_sr_m, w_primary, pair_primary)
    de, base_e = P_ENV @ fe, P_ENV @ aab_e
    u_st = float((base_e + rates["static"] * de).mean())
    u_six = float((base_e + rates["six"] * de).mean())
    u_d = float((base_e + rates["d"] * de).mean())
    u_fl = float((base_e + rates["full"] * de).mean())

    fl_st, fl_six, d_st = u_fl - u_st, u_fl - u_six, u_d - u_st
    ni95_pt = d_st - 0.95 * fl_st

    b_raw = boot_w @ ev_sr_obj
    b_f, _ = action_diffs(b_raw, w_primary, pair_primary)
    b_de = b_f @ P_ENV.T
    b_fl_st = ((rates["full"] - rates["static"])[None, :] * b_de).mean(axis=1)
    b_fl_six = ((rates["full"] - rates["six"])[None, :] * b_de).mean(axis=1)
    b_d_st = ((rates["d"] - rates["static"])[None, :] * b_de).mean(axis=1)
    b_ni95 = b_d_st - 0.95 * b_fl_st

    ci_fl_st = ci95_linear(b_fl_st)
    ci_fl_six = ci95_linear(b_fl_six)
    ci_d_st = ci95_linear(b_d_st)
    ci_ni95 = ci95_linear(b_ni95)

    seeds_fs_pos = 0
    per_seed_fs = {}
    for si, sd in enumerate(SEEDS):
        fcs, _ = action_diffs(cal_sr_5[si].mean(axis=0), w_primary, pair_primary)
        rs_s = exact_policy_rates(h16, P_ENV @ fcs)
        fes, _ = action_diffs(ev_sr_5[si].mean(axis=0), w_primary, pair_primary)
        des = P_ENV @ fes
        fs_s = float(((rs_s["full"] - rs_s["six"]) * des).mean())
        per_seed_fs[str(sd)] = fs_s
        if fs_s > STRICT_TOL:
            seeds_fs_pos += 1

    p2_crit = dict(
        full_minus_static_ge_0_0020=bool(fl_st >= 0.0020),
        L95_full_minus_static_gt_0=bool(ci_fl_st[0] > STRICT_TOL),
        full_minus_six_ge_0_0010=bool(fl_six >= 0.0010),
        L95_full_minus_six_gt_0=bool(ci_fl_six[0] > STRICT_TOL),
        all_5_seeds_full_minus_six_gt_0=bool(seeds_fs_pos == len(SEEDS)),
    )
    p2_pass = bool(all(p2_crit.values()))

    denom_ok = bool(fl_st > DENOM_TOL)
    r_D = float(d_st / fl_st) if denom_ok else None
    p3_crit = dict(
        denom_gt_1e_12=denom_ok,
        r_D_ge_0_95=bool(denom_ok and (r_D >= 0.95)),
        L95_ni95_margin_gt_0=bool(denom_ok and (ci_ni95[0] > STRICT_TOL)),
    )
    p3_pass = bool(all(p3_crit.values()))

    gb_ok = bool(gate_b_l2.get("valid_denom", False) and gate_b_l2.get("max_nonpos_u1_boot", 1) == 0)
    if gb_ok:
        p4_crit = dict(
            T_ge_0_10_and_L95_gt_0=bool(gate_b_l2["T"] >= 0.10 and gate_b_l2["T_ci95"][0] > STRICT_TOL),
            A_ge_0_05_and_L95_gt_0=bool(gate_b_l2["A"] >= 0.05 and gate_b_l2["A_ci95"][0] > STRICT_TOL),
            U95_J_lt_0=bool(gate_b_l2["J_ci95"][1] < -STRICT_TOL),
            L95_T60_minus_T0D_gt_0=bool(gate_b_l2["T_60_minus_T_0D_ci95"][0] > STRICT_TOL),
            L95_T60_minus_T0I_gt_0=bool(gate_b_l2["T_60_minus_T_0I_ci95"][0] > STRICT_TOL),
            telescoping_le_1e_12=bool(gate_b_l2["telescoping_err"] <= 1e-12),
            singleton_diff_le_1e_12=bool(max_singleton_diff <= 1e-12),
            l2_nonpos_u1_zero=True,
        )
        p4_pass = bool(all(p4_crit.values()))
    else:
        p4_crit = dict(l2_nonpos_u1_zero=False)
        p4_pass = False

    if p1_pass and p2_pass and p3_pass and p4_pass:
        t2_verdict = "TRACK2_TWOAXIS_CONFIRMED"
    elif p1_pass and p2_pass:
        t2_verdict = "TRACK2_PARTIAL_POLICY_ONLY"
    else:
        t2_verdict = "TRACK2_PRIMARY_NOT_CONFIRMED"

    return dict(
        T2_P1=dict(roots=dict(FA=rt_fa, SR=rt_sr, CP=rt_cp), inequalities_6=ineqs, passed=p1_pass),
        T2_P2=dict(
            Full_minus_Static_nat=fl_st, Full_minus_Static_ci95=ci_fl_st,
            Full_minus_Six_nat=fl_six, Full_minus_Six_ci95=ci_fl_six,
            D_minus_Static_nat=d_st, D_minus_Static_ci95=ci_d_st,
            seeds_Full_minus_Six_gt_0=seeds_fs_pos, per_seed_Full_minus_Six=per_seed_fs,
            criteria=p2_crit, passed=p2_pass,
        ),
        T2_P3=dict(
            D_over_Full_uncapped=r_D, D_ni95_margin_nat=ni95_pt, D_ni95_ci95=ci_ni95,
            criteria=p3_crit, passed=p3_pass,
        ),
        T2_P4=dict(criteria=p4_crit, passed=p4_pass),
        track2_verdict=t2_verdict,
    )


# =============================================================================
# 7. Master Precedence-Ordered Total Decision Function (Patch 13 + P0-12!)
# =============================================================================
def evaluate_master_decision(
    custody_and_resource_ok: bool,
    custody_reasons: list,
    execution_integrity_ok: bool,
    execution_reasons: list,
    optical_elig: dict,
    track1_gate_a: dict,
    track1_gate_b: dict,
    track1_gate_c_codec: dict,
    interleaver_verdict: str,
    track2_result: dict,
) -> dict:
    """Single total 5-level precedence-ordered decision function invoked ONLY by final supervisor adjudication!"""
    if not custody_and_resource_ok:
        return dict(
            precedence_level=1,
            overall_status="INVALID_OR_KILL_STOP",
            track1_verdict="INVALID_OR_KILL_STOP",
            track2_verdict="INVALID_OR_KILL_STOP",
            interleaver_engineering_verdict="INVALID_OR_KILL_STOP",
            certification_status="INVALID_OR_KILL_STOP",
            blocking_reasons=list(custody_reasons),
        )
    if not execution_integrity_ok:
        return dict(
            precedence_level=2,
            overall_status="INVALID_EXECUTION_FAILURE",
            track1_verdict="INVALID_EXECUTION_FAILURE",
            track2_verdict="INVALID_EXECUTION_FAILURE",
            interleaver_engineering_verdict="INVALID_EXECUTION_FAILURE",
            certification_status="INVALID_EXECUTION_FAILURE",
            blocking_reasons=list(execution_reasons),
        )
    if not optical_elig.get("optical_eligible", False):
        return dict(
            precedence_level=3,
            overall_status="OUT_OF_REGIME_INCONCLUSIVE",
            track1_verdict="OUT_OF_REGIME_INCONCLUSIVE",
            track2_verdict="OUT_OF_REGIME_INCONCLUSIVE",
            interleaver_engineering_verdict="OUT_OF_REGIME_INCONCLUSIVE",
            certification_status="PENDING_INDEPENDENT_AUDIT",
            blocking_reasons=["OPTICAL_ELIGIBILITY_FAILED"],
        )
    t1_v = classify_track1_total(
        bool(track1_gate_a.get("gate_a_pass", False)),
        str(track1_gate_b.get("classification", "GATE_B_FAILED")),
        bool(track1_gate_c_codec.get("gate_c_codec_pass", False)),
    )
    t2_v = str(track2_result["track2_verdict"])
    return dict(
        precedence_level=4,
        overall_status="VALID_ELIGIBLE_EVALUATED",
        track1_verdict=t1_v,
        track2_verdict=t2_v,
        interleaver_engineering_verdict=str(interleaver_verdict),
        certification_status="PENDING_INDEPENDENT_AUDIT",
        blocking_reasons=[],
    )
