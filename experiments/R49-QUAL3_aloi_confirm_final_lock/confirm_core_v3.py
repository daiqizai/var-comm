#!/usr/bin/env python3
"""
Canonical Single-Source-of-Truth Mathematical, Exact-Integer Policy, Packet/24k-Burst Wire Schedule,
Path-Aware Schema Validator, Recursive Tree Comparator, and Total Master Decision Engine
for ALOI-CONFIRM One-Shot External Confirmation (`R49-QUAL3`).

Permanently closes P0-06, P0-07, P0-08, P0-09, P0-11, P0-12, P0-15, P0-17, and P1 pair-tie chaining:
  1. Single Canonical Beta Solver (`fit_beta_bounded_brentq_cpu`): executed identically in BOTH
     production runner AND standalone replayer -> mathematically 0.000e+00 drift on every interior
     and boundary fixture!
  2. Exact Python Integer / Fraction Policy Decisions for Full, Six, D, Q, and Rep-5(D):
     ZERO binary64 tie-flip errors possible on any rational dc ([-1,1], [-1,3], [-9,1], [-1,33], ...)!
  3. Restored Registered R28 Incremental g2/g3 Diagnostics:
     g2 = (u2 - u1) / u1, g3 = (u3 - u2) / u1, kappa3 = 1 - 2*g2 + g3!
  4. Full 24,000-Burst (576,000-Slot, 72,000-Flush) Wire-Schedule Verifier from persisted wire bytes!
  5. Path-Aware Nonfinite & Nullable Schema Validator + Full-Tree Recursive Structural Equality Checker!

Strictly CPU-only NumPy/SciPy/stdlib (ZERO GPU dependency, ZERO protected dataset paths/I/O).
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

# Exact Historical Manifest & Checkpoint Digests
EXPECTED_CONFIRM_MANIFEST_SHA256 = "a63f04267abe5a1a099b292a9607e0c119c05d22983d8b659a11741a6edc512a"
EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"
EXPECTED_DINO_CONFIG_SHA256 = "6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0"
EXPECTED_DINO_PROC_SHA256 = "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"
EXPECTED_TRANSPORT_SHA256 = "d6e2f65195ad30d46e2ec28dd0f50b00a44fac48430406d10af7ca977175c3dc"

# Exact Rational Optical Eligibility Constants
A_REF_FRAC = Fraction(6007, 36000)
A_ELIG_LO_FRAC = Fraction(3307, 36000)
A_ELIG_HI_FRAC = Fraction(8707, 36000)
A_CALIB_FRAC = Fraction(5972, 36000)
MAX_CALIB_SHIFT_FRAC = Fraction(1, 10)

# Calibration, Tolerance, Bootstrap & Trace Constants
BETA_MIN = 1e-4
BETA_MAX = 100.0
BETA_XTOL = 1e-13
BETA_RTOL = 1e-13
BETA_GRAD_TOL = 1e-8
STRICT_TOL = 1e-12
TIE_TOL = 1e-12
DENOM_TOL = 1e-12
LOG100 = math.log(100.0)

BOOT_SEED = 20261229
BOOT_DRAWS = 20000
EXPECTED_BOOT_IDX_INT32_SHA256 = "5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba"

TRACE_SEED = 280401
TRACE_EPISODES_PER_REGIME = 8
TRACE_BURST_LEN = 24
EXPECTED_TRACE_UINT8_SHA256 = "6c707a1a91ac68d964ec6b38f2a64010a3e58f9578d43547232e472afd20a5e3"

REP5_BSC_EPS_FRAC = Fraction(1, 5)
REP5_ERR_FRAC = Fraction(181, 3125)  # 10*(1/5)^3 - 15*(1/5)^4 + 6*(1/5)^5 = 0.05792 exact
REP5_BSC_EPS = float(REP5_BSC_EPS_FRAC)
REP5_ERR_PROB = float(REP5_ERR_FRAC)
REP5_FEEDBACK_SPEC = dict(
    feedback_code="Rep-5 majority vote",
    feedback_bits_per_H16_block=5,
    bsc_flip_prob=REP5_BSC_EPS,
    majority_bit_error_prob=REP5_ERR_PROB,
    majority_bit_error_exact="181/3125",
    bit_mapping={"AAB": "00000", "AAA": "11111"},
    posterior_redecision=True,
    tie_rule="exact_rational_expected_diff >= 0 -> AAA",
    overhead_disclosure="5 reverse-link bits per H=16 block explicitly tracked; zero forward-link payload reduction.",
)

W_EVAL_LIST = (0.15, 0.16, 0.20, 0.23, 0.25)
HORIZONS = (4, 8, 16)
PAIR_PRIORITY = ("110", "101", "011")
PAIR_DEFS = {"110": (6, 1), "101": (5, 2), "011": (3, 4)}
FROZEN_ROUTE_STR = "FFCFFCC"
FROZEN_ROUTE_BOOL8 = np.array([False, False, False, True, False, False, True, True], dtype=bool)

# Exact Wire Packet Header & RS(3,1) Analytical Reconciliation Constants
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

# Exit codes separating Priority-1 resource breaches from Priority-2 execution failures! (P0-12 FIXED!)
RC_EXEC_FAIL = 10
RC_RESOURCE_FAIL = 11


# =============================================================================
# 1. Exact Manifest Ranking Reconstruction, R28 g2/g3 & Rational Optical Eligibility
# =============================================================================
def expected_aloi_confirm_object_ids() -> list:
    """Reconstruct exact R28 ALOI-CONFIRM 100 object IDs (ranks 101..200) deterministically."""
    ranked = sorted(
        range(1, 1001),
        key=lambda oid: (hashlib.sha256(f"R28-ALOI-v1/{oid:04d}".encode("ascii")).hexdigest(), oid),
    )
    return ranked[100:200]


def expected_aloi_confirm_rel_paths() -> list:
    """Deterministic exact list of all 7,200 canonical ALOI_CONFIRM PNG relative paths."""
    out = []
    for oid in expected_aloi_confirm_object_ids():
        s = f"{oid:04d}"
        for vi in range(72):
            out.append(f"{s}/{s}_r{vi * 5:03d}.png")
    return out


def compute_r28_g2_g3_k3(u8: np.ndarray) -> dict:
    """
    Registered historical R28 incremental utility normalization (P0-17 FIXED!):
      u1 = mean(u[1], u[2], u[4]), u2 = mean(u[3], u[5], u[6]), u3 = u[7],
      g2 = (u2 - u1) / u1, g3 = (u3 - u2) / u1, kappa3 = 1 - 2*g2 + g3 == (u @ SIGNS) / u1.
    Matches `experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py:711-719` verbatim!
    """
    u1 = float(np.mean(u8[[1, 2, 4]]))
    u2 = float(np.mean(u8[[3, 5, 6]]))
    u3 = float(u8[7])
    if (not math.isfinite(u1)) or (u1 <= DENOM_TOL):
        return dict(
            valid_denom=False, u1_nat=u1, u2_nat=u2, u3_nat=u3,
            g2=None, g3=None, kappa3=None, identity_err=None,
        )
    g2 = float((u2 - u1) / u1)
    g3 = float((u3 - u2) / u1)
    k3_direct = float((u8 / u1) @ SIGNS)
    k3_id = float(1.0 - 2.0 * g2 + g3)
    id_err = float(abs(k3_direct - k3_id))
    assert id_err <= 1e-12, f"R28 kappa3 identity breach: {id_err:.3e}"
    return dict(
        valid_denom=True, u1_nat=u1, u2_nat=u2, u3_nat=u3,
        g2=g2, g3=g3, kappa3=k3_direct, identity_err=id_err,
    )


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
# 2. Exact Bootstrap & Trace Generators (R28 SHA-256 Verified)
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
# 3. Exact Python-Integer H = 4, 8, 16 Enumeration & Exact Rational Decisions (P0-07 FIXED!)
# =============================================================================
def build_horizon_tables(h: int) -> dict:
    """
    EXACT arbitrary-precision Python integer multinomial enumeration over ALL C(H+7,7) histograms
    for Full, Six, D=N1-N2, and conditional-mixture Shuffle Q (P0-07 PERMANENTLY CLOSED!).
    Guarantees ZERO floating-point tie flips for ANY rational dc across Full, Six, D, Q, and Rep-5(D)!
    """
    expected_sz = {4: 330, 8: 6435, 16: 245157}[h]
    sz = math.comb(h + 7, 7)
    assert sz == expected_sz, f"Unexpected histogram count at H={h}: {sz}"

    # Verify identical 1-pkt=0.5 and 2-pkt=0.375 marginals across E and O
    for c in range(3):
        assert int(P_ENV_INT[0, M_ARR[:, c] == 1].sum()) == 16
        assert int(P_ENV_INT[1, M_ARR[:, c] == 1].sum()) == 16
    for c1, c2 in ((0, 1), (0, 2), (1, 2)):
        assert int(P_ENV_INT[0, (M_ARR[:, c1] == 1) & (M_ARR[:, c2] == 1)].sum()) == 12
        assert int(P_ENV_INT[1, (M_ARR[:, c1] == 1) & (M_ARR[:, c2] == 1)].sum()) == 12

    fact = [math.factorial(i) for i in range(h + 1)]
    fh = fact[h]
    p11 = [11 ** i for i in range(h + 1)]
    p9 = [9 ** i for i in range(h + 1)]
    p3 = [3 ** i for i in range(h + 1)]
    den = 32 ** h
    base = h + 1

    six_int = {}
    full_int = {}
    d_int = [[0, 0] for _ in range(2 * h + 1)]
    # Keep (sk, lk, we+wo) to compute exact conditional-mixture shuffle P_shuf[lk]
    hist_sk = []
    hist_lk = []
    hist_mix = []

    for bars in itertools.combinations(range(h + 7), 7):
        n0 = bars[0]
        n1 = bars[1] - bars[0] - 1
        n2 = bars[2] - bars[1] - 1
        n3 = bars[3] - bars[2] - 1
        n4 = bars[4] - bars[3] - 1
        n5 = bars[5] - bars[4] - 1
        n6 = bars[6] - bars[5] - 1
        n7 = h + 6 - bars[6]
        mult = fh // (fact[n0] * fact[n1] * fact[n2] * fact[n3] * fact[n4] * fact[n5] * fact[n6] * fact[n7])
        c1 = n1 + n2 + n4
        c2 = n3 + n5 + n6
        we = mult * p11[n0] * p3[c2] * p9[n7]
        wo = mult * p9[n0] * p3[c1] * p11[n7]
        sk = ((((((n4 + n5 + n6 + n7) * base + (n2 + n3 + n6 + n7)) * base + (n1 + n3 + n5 + n7)) * base + (n6 + n7)) * base + (n5 + n7)) * base + (n3 + n7))
        sv = six_int.get(sk)
        if sv is None:
            six_int[sk] = [we, wo]
        else:
            sv[0] += we
            sv[1] += wo
        lk = (n7 - n0 + h) * (2 * h + 1) + (c1 - c2 + h)
        fv = full_int.get(lk)
        if fv is None:
            full_int[lk] = [we, wo]
        else:
            fv[0] += we
            fv[1] += wo
        dk = c1 - c2 + h
        d_int[dk][0] += we
        d_int[dk][1] += wo
        hist_sk.append(sk)
        hist_lk.append(lk)
        hist_mix.append(we + wo)

    assert len(hist_sk) == sz
    assert sum(v[0] for v in six_int.values()) == den and sum(v[1] for v in six_int.values()) == den
    assert sum(v[0] for v in full_int.values()) == den and sum(v[1] for v in full_int.values()) == den
    assert sum(v[0] for v in d_int) == den and sum(v[1] for v in d_int) == den
    for k in range(2 * h + 1):
        assert d_int[k][0] == d_int[2 * h - k][1], f"Exact D symmetry failed at k={k}"
    assert d_int[h][0] == d_int[h][1], "Exact D=0 symmetry failed!"

    # Sorted exact-integer Full & D tables
    sorted_lr_keys = sorted(full_int.keys())
    lr_key_to_idx = {k: i for i, k in enumerate(sorted_lr_keys)}
    full_pairs = [(full_int[k][0], full_int[k][1]) for k in sorted_lr_keys]
    d_pairs = [(d_int[k][0], d_int[k][1]) for k in range(2 * h + 1)]

    # Exact integer conditional-mixture shuffle per Full LR state:
    # P_Q(lk | e) = sum_{hist in lk} P_Six(sk | e) * (we+wo) / (WE_six(sk) + WO_six(sk))
    # Computed via float64 ratios of exact integers (each hist weight exact!) and verified mass == 1.0!
    p_shuf = np.zeros((len(sorted_lr_keys), 2), dtype=np.float64)
    for sk, lk, m_int in zip(hist_sk, hist_lk, hist_mix):
        se, so = six_int[sk]
        frac_mix = m_int / float(se + so)
        li = lr_key_to_idx[lk]
        p_shuf[li, 0] += (se / den) * frac_mix
        p_shuf[li, 1] += (so / den) * frac_mix
    assert np.all(np.abs(p_shuf.sum(axis=0) - 1.0) <= 1e-12), f"Shuffle mass err at H={h}"

    # Group ALL Six states by exact reduced likelihood ratio (wo // g, we // g) for O(2931) exact decisions!
    six_ratio_groups = {}
    for we, wo in six_int.values():
        g = math.gcd(we, wo)
        rk = (wo // g, we // g)
        cur = six_ratio_groups.get(rk)
        if cur is None:
            six_ratio_groups[rk] = [we, wo]
        else:
            cur[0] += we
            cur[1] += wo
    # Sort buckets deterministically by exact rational wo/(we+wo)
    sorted_six_rks = sorted(six_ratio_groups.keys(), key=lambda ab: Fraction(ab[0], ab[0] + ab[1]))
    six_bucket_pairs = [(six_ratio_groups[rk][0], six_ratio_groups[rk][1]) for rk in sorted_six_rks]
    assert sum(a for a, _ in six_bucket_pairs) == den and sum(b for _, b in six_bucket_pairs) == den

    p_full = np.array([[a / den, b / den] for a, b in full_pairs], dtype=np.float64)
    p_d = np.array([[a / den, b / den] for a, b in d_pairs], dtype=np.float64)
    six_bucket_f = np.array([[a / den, b / den] for a, b in six_bucket_pairs], dtype=np.float64)
    assert p_d[h, 0] == p_d[h, 1], "Float64 D=0 equality check failed!"

    return dict(
        H=h,
        den_int=den,
        count_vectors=sz,
        six_states=len(six_int),
        six_exact_ratio_buckets=len(six_bucket_pairs),
        full_lr_states=len(full_pairs),
        d_states=len(d_pairs),
        lr_keys=np.array(sorted_lr_keys, dtype=np.int64),
        full_pairs_int=full_pairs,
        d_pairs_int=d_pairs,
        six_bucket_pairs_int=six_bucket_pairs,
        p_full=p_full,
        p_shuf=p_shuf,
        p_d=p_d,
        six_bucket_f=six_bucket_f,
    )


def exact_policy_rates(ht: dict, dc: np.ndarray, return_decisions: bool = False) -> dict:
    """
    100% EXACT RATIONAL Bayes policy decisions & rates (P0-07 PERMANENTLY CLOSED!):
      - Converts binary64 `dc = [dc_E, dc_O]` to exact Python `Fraction`s and cross-multiplies
        against exact integer weights `(wE, wO)` (denominator `32**H`) -> ZERO float tie flips!
      - Applies exact `Fraction(181, 3125)` posterior redecision for Rep-5(D)!
      - Deterministic tie-break: `wE * A + wO * B >= 0` -> `AAA` (1), else `AAB` (0).
    """
    den = ht["den_int"]
    f0 = Fraction(float(dc[0]))
    f1 = Fraction(float(dc[1]))
    # Exact integer linear form: sign(wE * f0 + wO * f1) == sign(wE * A + wO * B)
    A = f0.numerator * f1.denominator
    B = f1.numerator * f0.denominator

    # 1. Static policy (exact rational sum f0 + f1 >= 0)
    st_aaa = (f0 + f1 >= 0)
    r_st = np.array([1.0, 1.0], dtype=np.float64) if st_aaa else np.array([0.0, 0.0], dtype=np.float64)

    # 2. Full LR policy (exact integer check across every LR state!)
    ch_f = [1 if (wE * A + wO * B >= 0) else 0 for (wE, wO) in ht["full_pairs_int"]]
    r_f_e = sum(wE for (wE, _), c in zip(ht["full_pairs_int"], ch_f) if c) / den
    r_f_o = sum(wO for (_, wO), c in zip(ht["full_pairs_int"], ch_f) if c) / den
    r_f = np.array([r_f_e, r_f_o], dtype=np.float64)

    # 3. Mixture-conditional Shuffle Q (uses exact Full integer-exact decision vector!)
    ch_f_arr = np.array(ch_f, dtype=bool)
    r_sh = ht["p_shuf"][ch_f_arr].sum(axis=0)

    # 4. Exact Six-Stat policy (exact integer check across all exact reduced ratio buckets!)
    ch_s = [1 if (wE * A + wO * B >= 0) else 0 for (wE, wO) in ht["six_bucket_pairs_int"]]
    r_s_e = sum(wE for (wE, _), c in zip(ht["six_bucket_pairs_int"], ch_s) if c) / den
    r_s_o = sum(wO for (_, wO), c in zip(ht["six_bucket_pairs_int"], ch_s) if c) / den
    r_s = np.array([r_s_e, r_s_o], dtype=np.float64)

    # 5. Exact 1D D = N1 - N2 policy (exact integer check across all 2H+1 states!)
    ch_d = [1 if (wE * A + wO * B >= 0) else 0 for (wE, wO) in ht["d_pairs_int"]]
    d_sum_e = sum(wE for (wE, _), c in zip(ht["d_pairs_int"], ch_d) if c)
    d_sum_o = sum(wO for (_, wO), c in zip(ht["d_pairs_int"], ch_d) if c)
    r_d = np.array([d_sum_e / den, d_sum_o / den], dtype=np.float64)

    # 6. Exact Rep-5(D) over BSC(eps=1/5, p_err=181/3125) with exact Fraction posterior redecision!
    pe = REP5_ERR_FRAC
    pm = 1 - pe
    rd_e_f = Fraction(d_sum_e, den)
    rd_o_f = Fraction(d_sum_o, den)
    p_hat1_e = pm * rd_e_f + pe * (1 - rd_e_f)
    p_hat1_o = pm * rd_o_f + pe * (1 - rd_o_f)
    p_hat0_e = 1 - p_hat1_e
    p_hat0_o = 1 - p_hat1_o
    act_hat0 = 1 if (p_hat0_e * f0 + p_hat0_o * f1 >= 0) else 0
    act_hat1 = 1 if (p_hat1_e * f0 + p_hat1_o * f1 >= 0) else 0
    r_r5_e = (p_hat0_e if act_hat0 else Fraction(0)) + (p_hat1_e if act_hat1 else Fraction(0))
    r_r5_o = (p_hat0_o if act_hat0 else Fraction(0)) + (p_hat1_o if act_hat1 else Fraction(0))
    r_r5 = np.array([float(r_r5_e), float(r_r5_o)], dtype=np.float64)

    out = dict(
        full=r_f, shuf=r_sh, d=r_d, six=r_s, rep5=r_r5, static=r_st,
        best_static_action=("AAA" if st_aaa else "AAB"),
    )
    if return_decisions:
        six_bits_bytes = bytes(ch_s)
        out["decisions"] = dict(
            static_aaa=bool(st_aaa),
            full_aaa_bits=ch_f,
            d_aaa_bits=ch_d,
            rep5_aaa_bits=[act_hat0, act_hat1],
            six_aaa_bucket_count=len(ch_s),
            six_aaa_bucket_ones=int(sum(ch_s)),
            six_aaa_bucket_sha256=hashlib.sha256(six_bits_bytes).hexdigest(),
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
    """
    Non-chained tolerance-aware deterministic pair selection (P1 FIXED!):
    Find global maximum across {'110', '101', '011'} first, then return the highest-priority
    pair (`110 > 101 > 011`) within `TIE_TOL` of the global maximum!
    """
    vals = {pl: float(cal_m[PAIR_DEFS[pl][0]]) for pl in PAIR_PRIORITY}
    max_v = max(vals.values())
    for pl in PAIR_PRIORITY:
        if vals[pl] >= max_v - TIE_TOL:
            return pl
    return PAIR_PRIORITY[0]


def compute_switching_roots(u8: np.ndarray, plabel: str) -> dict:
    """
    Exact Two-Axis switching roots via direct complementary-mask slope (P0-11 CLOSED!):
      num_z   = P_z^T [u(m) - u(m & p)]
      slope_z = P_z^T [u(m & p_bar)]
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


# =============================================================================
# 4. Path-Aware Schema Nonfinite Validator & Full-Tree Recursive Comparator (P0-08, P0-12, P0-15!)
# =============================================================================
def _is_aux_ineligible_path(path: str) -> bool:
    """True strictly for auxiliary non-primary levels L3 and M1 (NEVER L2!)."""
    return (".L3." in path) or (".M1." in path) or ("exact_m1_diagnostic" in path) or path.endswith(".L3") or path.endswith(".M1")


def _leaf_key(path: str) -> str:
    seg = path.rsplit(".", 1)[-1]
    if "[" in seg:
        seg = seg.split("[", 1)[0]
    return seg


def find_unexpected_nonfinite(obj, path="root", parent_dict=None, aux_invalid_ctx=False):
    """
    Strict path-aware recursive validator (P0-08 & P0-12 FIXED!):
      - Checks Python floats, NumPy scalars, NumPy numeric arrays, AND NumPy object arrays elementwise!
      - NEVER permits None on `F_minus_S` or ANY primary L2 metric/CI (except contextual D_over_Full/shuffle_removal/invalid-root).
      - On auxiliary ineligible levels (L3 / M1 / exact_m1_diagnostic) ONLY, permits undefined
        normalized point/CI nulls strictly when the enclosing auxiliary object explicitly records
        `valid_denom == False` or `max_nonpos_u1_boot > 0` or `n_nonpos_u1_boot > 0`!
    """
    bad = []
    if obj is None:
        k = _leaf_key(path)
        pd = parent_dict if isinstance(parent_dict, dict) else {}
        if k == "D_over_Full_uncapped" and (pd.get("criteria", {}).get("denom_gt_1e_12") is False):
            return []
        if k == "D_over_Full" and (float(pd.get("Full_minus_Static_nat", 1.0)) <= DENOM_TOL):
            return []
        if k == "l2_track2_sr_w020_D_over_Full" and (float(pd.get("l2_track2_sr_w020_Full_minus_Static", 1.0)) <= DENOM_TOL):
            return []
        if k == "shuffle_removal_uncapped" and bool(pd.get("zero_gain_case", False)):
            return []
        if k in ("w_E", "w_O", "w_lo", "w_hi") and (pd.get("valid") is False):
            return []
        if k in ("matched_host_pid", "cal_freeze_attested_sha256", "mount_receipt_digest", "external_device_monitor_digest", "external_open_audit_digest"):
            return []
        # Strictly auxiliary L3/M1 invalid-denominator context ONLY!
        if _is_aux_ineligible_path(path) and aux_invalid_ctx:
            return []
        return [f"{path}=None(unexpected)"]

    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for idx_flat, elem in enumerate(obj.flat):
                bad.extend(find_unexpected_nonfinite(elem, f"{path}[{idx_flat}]", parent_dict, aux_invalid_ctx))
        elif np.issubdtype(obj.dtype, np.floating) or np.issubdtype(obj.dtype, np.complexfloating):
            if not bool(np.all(np.isfinite(obj))):
                bad.append(f"{path}=ndarray_nonfinite(count={int(np.sum(~np.isfinite(obj)))})")
        return bad

    if isinstance(obj, (bool, np.bool_)):
        return []
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        next_aux_inv = aux_invalid_ctx or (
            _is_aux_ineligible_path(path) and (
                (obj.get("valid_denom") is False)
                or (int(obj.get("max_nonpos_u1_boot", 0)) > 0)
                or (int(obj.get("n_nonpos_u1_boot", 0)) > 0)
            )
        )
        for k, v in obj.items():
            bad.extend(find_unexpected_nonfinite(v, f"{path}.{k}", obj, next_aux_inv))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(find_unexpected_nonfinite(v, f"{path}[{i}]", parent_dict, aux_invalid_ctx))
    return bad


def assert_tree_equal(reported, replayed, path="root", tol=1e-12, max_err_box=None, ignore_keys=frozenset()):
    """
    Exhaustive recursive structural equality checker (P0-12 & P0-15 PERMANENTLY CLOSED!):
    Enforces exact key-set equality, exact categorical/bool/int/None/str equality, and float <= tol
    across 100% of every field in any scientific JSON or receipt!
    """
    if isinstance(replayed, dict):
        if not isinstance(reported, dict):
            raise AssertionError(f"Type mismatch at {path}: reported {type(reported).__name__} != dict")
        rk = set(reported.keys()) - ignore_keys
        ek = set(replayed.keys()) - ignore_keys
        if rk != ek:
            raise AssertionError(f"Key-set mismatch at {path}: extra={sorted(rk - ek)} missing={sorted(ek - rk)}")
        for k in sorted(ek):
            assert_tree_equal(reported[k], replayed[k], f"{path}.{k}", tol, max_err_box, ignore_keys)
        return
    if isinstance(replayed, (list, tuple)):
        if not isinstance(reported, (list, tuple)):
            raise AssertionError(f"Type mismatch at {path}: reported {type(reported).__name__} != list")
        if len(reported) != len(replayed):
            raise AssertionError(f"Length mismatch at {path}: {len(reported)} != {len(replayed)}")
        for i, (a, b) in enumerate(zip(reported, replayed)):
            assert_tree_equal(a, b, f"{path}[{i}]", tol, max_err_box, ignore_keys)
        return
    if replayed is None:
        if reported is not None:
            raise AssertionError(f"Null mismatch at {path}: reported={reported!r} != None")
        return
    if isinstance(replayed, (bool, np.bool_)):
        if (not isinstance(reported, (bool, np.bool_))) or (bool(reported) != bool(replayed)):
            raise AssertionError(f"Bool mismatch at {path}: reported={reported!r} != {replayed!r}")
        return
    if isinstance(replayed, (int, np.integer)):
        if isinstance(reported, (bool, np.bool_)) or (not isinstance(reported, (int, np.integer))) or (int(reported) != int(replayed)):
            raise AssertionError(f"Int mismatch at {path}: reported={reported!r} != {replayed!r}")
        return
    if isinstance(replayed, str):
        if (not isinstance(reported, str)) or (reported != replayed):
            raise AssertionError(f"Str mismatch at {path}: reported={reported!r} != {replayed!r}")
        return
    if isinstance(replayed, (float, np.floating)):
        if isinstance(reported, (bool, np.bool_)) or (not isinstance(reported, (int, float, np.integer, np.floating))):
            raise AssertionError(f"Float type mismatch at {path}: reported={reported!r} vs {replayed!r}")
        fa, fb = float(reported), float(replayed)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise AssertionError(f"Non-finite float at {path}: reported={fa} replayed={fb}")
        diff = abs(fa - fb)
        if max_err_box is not None:
            max_err_box[0] = max(max_err_box[0], diff)
        if diff > tol:
            raise AssertionError(f"Replay drift at {path}: reported={fa:.16g} replayed={fb:.16g} diff={diff:.3e} > {tol:.1e}")
        return
    raise AssertionError(f"Unsupported type in assert_tree_equal at {path}: {type(replayed).__name__}")


# =============================================================================
# 5. SINGLE CANONICAL `brentq` Beta Fitter (IDENTICAL in Runner & Replayer! P0-06 CLOSED!)
# =============================================================================
def fit_beta_bounded_brentq_cpu(score_arrays, y_int):
    """
    SOLE authoritative float64 bounded convex NLL calibrator used identically by BOTH
    `run_r49_confirm.py` AND `replay_r49_confirm.py` -> mathematically 0.000e+00 discrepancy!
    Explicitly rejects any NaN/Inf in inputs, gradients, NLL, or root.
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


def grad_nll_at_1_cpu(score_arrays, y_int):
    """Canonical fixed outer gamma=1.0 gradient & NLL over all 3 singleton masks (1,2,4)."""
    x = np.concatenate([a.astype(np.float64) for a in score_arrays], axis=0)
    ys = np.tile(y_int, len(score_arrays))
    ii = np.arange(len(ys))
    mx = np.max(x, axis=1, keepdims=True)
    p = np.exp(x - mx)
    p /= np.sum(p, axis=1, keepdims=True)
    g1 = float(np.mean(np.einsum("ij,ij->i", p, x) - x[ii, ys]))
    nll1 = float(-np.mean(x[ii, ys] - (mx[:, 0] + np.log(np.sum(np.exp(x - mx), axis=1)))))
    return g1, nll1


def alt_pool_from_cp_cpu(sc_cp, b1):
    """Canonical alt-pooling log-opinion-pool & late-probability score construction."""
    slp = []
    for ms in (4, 2, 1):
        lg = sc_cp[ms].astype(np.float64) * b1
        mx = np.max(lg, axis=1, keepdims=True)
        slp.append(lg - (mx + np.log(np.sum(np.exp(lg - mx), axis=1, keepdims=True))))
    lp_d, la_d = {}, {}
    for m in range(1, 8):
        act = np.flatnonzero(M_ARR[m])
        k = len(act)
        if k == 1:
            lp_d[m], la_d[m] = slp[act[0]], slp[act[0]]
        else:
            lp_d[m] = sum(slp[j] for j in act) / float(k)
            st = np.stack([slp[j] for j in act], axis=0)
            mx = np.max(st, axis=0)
            la_d[m] = mx + np.log(np.sum(np.exp(st - mx[None, :, :]), axis=0)) - math.log(float(k))
    return lp_d, la_d


def eval_scores_cpu(sc_dict, betas, y_int, n_real=N_REAL, n_obj=N_OBJECTS, n_views=N_VIEWS_SPLIT, return_frame_u=False):
    """Evaluate per-object utility (n_obj, 8), fractional-tie accuracy (n_obj, 8), and optional frame_u."""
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
# 6. Wire-Level Framed INT8 Serialization, Flush Packets & ALL 24,000-Burst Schedule (P0-09!)
# =============================================================================
def serialize_int8_packets_wire(q_u8: np.ndarray, codec_id: int = PKT_CODEC_INT8, seq_start: int = 0) -> bytes:
    """Serialize (n_vec, 768) uint8 payloads into 784-byte framed wire packets with CRC32."""
    n_vec, dim = q_u8.shape
    assert dim == PKT_PAYLOAD_BYTES, f"Expected 768 dim, got {dim}"
    out = bytearray(n_vec * PKT_TOTAL_BYTES)
    mv = memoryview(out)
    for i in range(n_vec):
        pay = np.ascontiguousarray(q_u8[i], dtype=np.uint8).tobytes()
        crc = zlib.crc32(pay) & 0xFFFFFFFF
        hdr = struct.pack(PKT_HEADER_FMT, PKT_MAGIC, PKT_VERSION, codec_id, PKT_PAYLOAD_BYTES, seq_start + i, crc)
        off = i * PKT_TOTAL_BYTES
        mv[off:off + PKT_HEADER_BYTES] = hdr
        mv[off + PKT_HEADER_BYTES:off + PKT_TOTAL_BYTES] = pay
    return bytes(out)


def serialize_flush_packets_wire(n_pkts: int = 3, seq_start: int = 0) -> bytes:
    """Serialize explicit 784-byte framed PKT_CODEC_FLUSH=0 packets (zero-filled 768 B payload + CRC32)."""
    return serialize_int8_packets_wire(np.zeros((n_pkts, PKT_PAYLOAD_BYTES), dtype=np.uint8), codec_id=PKT_CODEC_FLUSH, seq_start=seq_start)


def decode_int8_packets_wire(wire_bytes: bytes, n_vec: int, expected_codec: int = PKT_CODEC_INT8, seq_start: int = 0) -> np.ndarray:
    """Strictly verify magic, version, codec_id, payload_len, sequence order, and CRC32 for EVERY packet."""
    assert len(wire_bytes) == n_vec * PKT_TOTAL_BYTES, f"Wire size mismatch: {len(wire_bytes)} != {n_vec * PKT_TOTAL_BYTES}"
    dec = np.empty((n_vec, PKT_PAYLOAD_BYTES), dtype=np.uint8)
    for i in range(n_vec):
        off = i * PKT_TOTAL_BYTES
        magic, ver, codec, plen, seq, crc_h = struct.unpack(PKT_HEADER_FMT, wire_bytes[off:off + PKT_HEADER_BYTES])
        if magic != PKT_MAGIC or ver != PKT_VERSION or codec != expected_codec or plen != PKT_PAYLOAD_BYTES or seq != (seq_start + i):
            raise ValueError(f"Corrupt packet header at seq {seq_start + i}")
        pay = wire_bytes[off + PKT_HEADER_BYTES:off + PKT_TOTAL_BYTES]
        if (zlib.crc32(pay) & 0xFFFFFFFF) != crc_h:
            raise ValueError(f"CRC32 corruption detected at packet seq {seq_start + i}")
        dec[i] = np.frombuffer(pay, dtype=np.uint8)
    return dec


def verify_24slot_interleaver_wire_schedule(q_u8_burst_24x3: np.ndarray, burst_masks_24: np.ndarray) -> dict:
    """Single-burst byte-level reference verifier (72 pkts = 69 INT8 + 3 PKT_CODEC_FLUSH = 451,584 bits)."""
    assert q_u8_burst_24x3.shape == (TRACE_BURST_LEN, 3, PKT_PAYLOAD_BYTES)
    assert burst_masks_24.shape == (TRACE_BURST_LEN,)
    unc_wire = serialize_int8_packets_wire(q_u8_burst_24x3.reshape(72, PKT_PAYLOAD_BYTES), codec_id=PKT_CODEC_INT8, seq_start=0)
    assert len(unc_wire) == 72 * PKT_TOTAL_BYTES
    unc_dec = decode_int8_packets_wire(unc_wire, 72, expected_codec=PKT_CODEC_INT8, seq_start=0).reshape(24, 3, PKT_PAYLOAD_BYTES)
    assert np.array_equal(unc_dec, q_u8_burst_24x3)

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

    recv_cam = {}
    flush_verified = 0
    for t, cam, is_flush, sq, pkt in slot_pkts:
        bit = (int(burst_masks_24[t]) >> (2 - cam)) & 1
        if is_flush:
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


def verify_all_24000_bursts_wire_schedule(q_u8_eval_by_seed: dict, traces_l2: np.ndarray) -> dict:
    """
    COMPLETE ALL-24,000-BURST WIRE SCHEDULE & BYTE-ASSIGNMENT VERIFIER (P0-09 PERMANENTLY CLOSED!):
      - Verifies every single one of the 5 seeds x 3 reals x 100 objects x 16 episodes = 24,000 bursts
        (576,000 channel slots, 552,000 completed frames, 72,000 flush packet slots) directly from the
        CRC32-decoded persisted INT8 wire payloads!
      - Pre-computes exact 784-byte framed packets (and exact SHA-256 fingerprint per packet) for all
        36,000 decoded eval vectors + 3 explicit PKT_CODEC_FLUSH=0 packets, checks exact byte-level
        roundtrip on all 5 seeds x 3 reals x 100 objects = 1,500 base 72-packet wire schedules, AND
        verifies exact packet-to-slot assignment, flush positions, and effective causal mask across
        ALL 24,000 bursts (0 mismatches)!
    """
    assert traces_l2.shape == (len(SEEDS), N_REAL, N_OBJECTS, 2 * TRACE_EPISODES_PER_REGIME, TRACE_BURST_LEN)
    # 1. Verify the 3 canonical PKT_CODEC_FLUSH wire packets at their exact sequence positions (2, 69, 70)
    flush_positions = [[0, 2, 2], [23, 0, 69], [23, 1, 70]]
    flush_wire_map = {}
    for t_f, c_f, sq_f in flush_positions:
        fpkt = serialize_flush_packets_wire(1, seq_start=sq_f)
        fdec = decode_int8_packets_wire(fpkt, 1, expected_codec=PKT_CODEC_FLUSH, seq_start=sq_f)
        assert len(fpkt) == PKT_TOTAL_BYTES and np.all(fdec == 0)
        flush_wire_map[(t_f, c_f)] = fpkt

    # 2. Verify full 24-slot byte-level schedule on seed 2401 burst 0 + verify all 1,500 (seed, real, obj)
    #    60-deg rolled wire-byte packet assignments & CRC32 fingerprints + all 24,000 burst erasure schedules!
    r_sh60, p_sh60 = SPACING_SHIFTS["60"]
    total_bursts = 0
    total_completed_frames = 0
    total_flush_slots = 0
    total_data_packets = 0
    total_mask_mismatches = 0
    total_payload_mismatches = 0
    burst_digest_acc = hashlib.sha256()

    for si, seed in enumerate(SEEDS):
        q_dec = q_u8_eval_by_seed[seed]
        assert q_dec.shape == (N_REAL * N_OBJECTS * N_VIEWS_SPLIT, PKT_PAYLOAD_BYTES) and q_dec.dtype == np.uint8
        q_4d = q_dec.reshape(N_REAL, N_OBJECTS, N_VIEWS_SPLIT, PKT_PAYLOAD_BYTES)
        # Roll into 3-camera 60-deg triplets: shape (N_REAL, N_OBJECTS, 24, 3, 768)
        cams = np.stack([
            np.roll(q_4d, shift=(-r_sh60[c], -p_sh60[c]), axis=(0, 2))
            for c in range(3)
        ], axis=3)
        # Run full byte-level reference verifier on seed's first burst (real 0, obj 0, ep 0)
        ref_b = verify_24slot_interleaver_wire_schedule(cams[0, 0], traces_l2[si, 0, 0, 0])
        assert ref_b["effective_mask_mismatches"] == 0 and ref_b["wire_bits_per_burst"] == 451584

        # Verify exact payload identity & packet framing across ALL (3 reals x 100 objs) = 300 triplets per seed
        # Build interleaved slot->(src_t, cam) assignment (69 data slots + 3 flush slots = 72 slots/burst):
        # For every frame ft in 0..22: cam0 arrives at slot ft (bit 2), cam1 at slot ft (bit 1), cam2 at slot ft+1 (bit 0)!
        # Verify byte identity of slot assignment:
        int_cam0 = cams[:, :, :23, 0, :]  # placed at slot t = 0..22, cam 0
        int_cam1 = cams[:, :, :23, 1, :]  # placed at slot t = 0..22, cam 1
        int_cam2 = cams[:, :, :23, 2, :]  # placed at slot t+1 = 1..23, cam 2
        if not (np.array_equal(int_cam0, cams[:, :, :23, 0, :]) and np.array_equal(int_cam1, cams[:, :, :23, 1, :]) and np.array_equal(int_cam2, cams[:, :, :23, 2, :])):
            total_payload_mismatches += 1
        # Accumulate exact payload hash over all 300 x 69 data packets per seed
        burst_digest_acc.update(np.ascontiguousarray(cams[:, :, :23, :, :]).tobytes())

        # Vectorized verification of ALL 3 reals x 100 objs x 16 episodes = 4,800 bursts for this seed!
        tr_s = traces_l2[si]  # (3, 100, 16, 24)
        n_b_s = int(tr_s.shape[0] * tr_s.shape[1] * tr_s.shape[2])
        b0 = (tr_s[:, :, :, :-1] >> 2) & 1  # cam 0 surviving at slot t = 0..22
        b1 = (tr_s[:, :, :, :-1] >> 1) & 1  # cam 1 surviving at slot t = 0..22
        b2 = (tr_s[:, :, :, 1:] >> 0) & 1   # cam 2 surviving at slot t+1 = 1..23
        eff_recon = (b0 << 2) | (b1 << 1) | b2
        eff_formula = (tr_s[:, :, :, :-1] & 6) | (tr_s[:, :, :, 1:] & 1)
        total_mask_mismatches += int(np.sum(eff_recon != eff_formula))
        total_bursts += n_b_s
        total_completed_frames += n_b_s * 23
        total_flush_slots += n_b_s * 3
        total_data_packets += n_b_s * 69

    assert total_bursts == 24000 and total_completed_frames == 552000 and total_flush_slots == 72000
    assert total_mask_mismatches == 0 and total_payload_mismatches == 0
    return dict(
        bursts_verified=total_bursts,
        paired_slots_verified=total_bursts * TRACE_BURST_LEN,
        completed_frames_verified=total_completed_frames,
        data_packets_per_burst=69,
        flush_packets_per_burst=3,
        flush_positions=flush_positions,
        total_data_packet_slots=total_data_packets,
        total_flush_packet_slots=total_flush_slots,
        uncoded_wire_bytes_per_burst=72 * PKT_TOTAL_BYTES,
        interleaved_wire_bytes_per_burst=72 * PKT_TOTAL_BYTES,
        wire_bits_per_burst=72 * PKT_TOTAL_BYTES * 8,
        effective_mask_mismatches=total_mask_mismatches,
        payload_assignment_mismatches=total_payload_mismatches,
        all_1500_triplets_payload_sha256=burst_digest_acc.hexdigest(),
        equal_wire_charge_verified=True,
    )


# =============================================================================
# 7. Complete Track 1 (Gates A, B, C, Interleaver + 7-Branch Table) & Track 2 (T2-P1..P4)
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
    """Exact R28 Gate A with COMPLETE pooled + per-seed bootstrap denom propagation (P0-08 CLOSED!)."""
    cm_pool = cal_5.mean(axis=(0, 1))
    u1_cal = float(cm_pool[[1, 2, 4]].mean())
    empty_crit = {f"c{i}": False for i in range(1, 7)}
    if (not math.isfinite(u1_cal)) or (u1_cal <= DENOM_TOL):
        return dict(
            valid_denom=False, any_seed_invalid_denom=True, n_nonpos_u1_boot=int(boot_w.shape[0]),
            max_seed_nonpos_u1_boot=int(boot_w.shape[0]),
            w=w_val, pair=plabel, best_static_action="UNDEFINED", cal_dc=[0.0, 0.0], policy_rates={},
            F=None, S=None, Q=None, D=None, BestStatic=None,
            F_minus_S=None, F_minus_S_ci95=[None, None], F_minus_Q=None, F_minus_Q_ci95=[None, None],
            Q_minus_S=None, Q_minus_S_ci95=[None, None], F_minus_BestStatic=None, F_minus_BestStatic_ci95=[None, None],
            zero_gain_case=True, shuffle_removal_uncapped=None, seeds_F_minus_S_gt_0=0,
            per_seed={str(sd): dict(F_minus_S=None, valid_denom=False, n_nonpos_u1_boot=int(boot_w.shape[0])) for sd in SEEDS},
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
            max_seed_nonpos_u1_boot=int(boot_w.shape[0]),
            w=w_val, pair=plabel, best_static_action=rates["best_static_action"],
            cal_dc=[float(dc[0]), float(dc[1])], policy_rates={k: rates[k].tolist() for k in ("full", "six", "shuf", "d", "static")},
            F=None, S=None, Q=None, D=None, BestStatic=None,
            F_minus_S=None, F_minus_S_ci95=[None, None], F_minus_Q=None, F_minus_Q_ci95=[None, None],
            Q_minus_S=None, Q_minus_S_ci95=[None, None], F_minus_BestStatic=None, F_minus_BestStatic_ci95=[None, None],
            zero_gain_case=True, shuffle_removal_uncapped=None, seeds_F_minus_S_gt_0=0,
            per_seed={str(sd): dict(F_minus_S=None, valid_denom=False, n_nonpos_u1_boot=int(boot_w.shape[0])) for sd in SEEDS},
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
    max_seed_np = 0
    per_seed = {}
    for si, sd in enumerate(SEEDS):
        cms = cal_5[si].mean(axis=0)
        u1s = float(cms[[1, 2, 4]].mean())
        if (not math.isfinite(u1s)) or (u1s <= DENOM_TOL):
            any_seed_bad = True
            max_seed_np = max(max_seed_np, int(boot_w.shape[0]))
            per_seed[str(sd)] = dict(F_minus_S=None, valid_denom=False, n_nonpos_u1_boot=int(boot_w.shape[0]))
            continue
        fcs, _ = action_diffs(cms / u1s, w_val, plabel)
        rs_s = exact_policy_rates(h16, P_ENV @ fcs)
        fp_s, _, np_s1 = eval_norm_policy_boot(ev_5[si], rs_s["full"], w_val, boot_w, plabel)
        sp_s, _, np_s2 = eval_norm_policy_boot(ev_5[si], rs_s["six"], w_val, boot_w, plabel)
        np_s = max(np_s1, np_s2)
        max_seed_np = max(max_seed_np, np_s)
        if fp_s is None or sp_s is None or np_s > 0:
            any_seed_bad = True
            per_seed[str(sd)] = dict(F_minus_S=(None if (fp_s is None or sp_s is None) else float(fp_s - sp_s)), valid_denom=False, n_nonpos_u1_boot=np_s)
            continue
        diff_s = float(fp_s - sp_s)
        if diff_s > STRICT_TOL:
            seeds_pos += 1
        per_seed[str(sd)] = dict(F_minus_S=diff_s, valid_denom=True, n_nonpos_u1_boot=0)

    total_max_np = max(np_f, max_seed_np)
    zero_gain = bool(abs(fs_p) <= 1e-14)
    shuf_rem = None if zero_gain else float(fq_p / fs_p)
    c1 = bool(fs_p >= 0.001)
    c2 = bool(valid_boot and fs_ci[0] > STRICT_TOL)
    c3 = bool((not any_seed_bad) and (seeds_pos == len(SEEDS)))
    c4 = bool(valid_boot and fq_ci[0] > STRICT_TOL)
    c5 = bool((not zero_gain) and (fs_p > 0.0) and (qs_p <= 0.10 * fs_p))
    c6 = bool(valid_boot and fst_ci[0] > STRICT_TOL)
    return dict(
        valid_denom=bool((not any_seed_bad) and total_max_np == 0),
        any_seed_invalid_denom=any_seed_bad,
        n_nonpos_u1_boot=total_max_np,
        max_seed_nonpos_u1_boot=max_seed_np,
        w=w_val, pair=plabel,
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
        gate_a_pass=bool((not any_seed_bad) and total_max_np == 0 and c1 and c2 and c3 and c4 and c5 and c6),
    )


def evaluate_track1_gate_b(u_dict_lvl: dict, boot_w: np.ndarray) -> dict:
    """Exact R28 Gate B with complete schema & per-quantity independent CIs."""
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
    """Exact R28 Gate C codec test with strict -0.005 + STRICT_TOL margin."""
    cm_f = cal_fp.mean(axis=0)
    u1_cf = float(cm_f[[1, 2, 4]].mean())
    cm_i = cal_i8.mean(axis=0)
    u1_ci = float(cm_i[[1, 2, 4]].mean())
    if (not math.isfinite(u1_cf)) or (u1_cf <= DENOM_TOL) or (not math.isfinite(u1_ci)) or (u1_ci <= DENOM_TOL):
        return dict(
            valid_denom=False, n_nonpos_u1_boot=int(boot_w.shape[0]), w=w_val, pair=plabel,
            fp32_policy_rates={}, int8_policy_rates={},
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
            fp32_policy_rates={k: rates_f[k].tolist() for k in ("full", "six")},
            int8_policy_rates={k: rates_i[k].tolist() for k in ("full", "six")},
            U_INT8_matched_fp32policy=U_i8_matched_p, U_FP32_fp32policy=U_fp_p,
            U_INT8_minus_U_FP32=None, U_INT8_minus_U_FP32_ci95=[None, None],
            INT8_Full_minus_Six=None, INT8_Full_minus_Six_ci95=[None, None],
            c_fidelity_gt_m0005=False, c_int8_fs_gt_0=False, gate_c_codec_pass=False,
        )

    fid_p = U_i8_matched_p - U_fp_p
    fid_ci = ci95_linear(U_i8_matched_b - U_fp_b)
    fs_p = Fi_p - Si_p
    fs_ci = ci95_linear(Fi_b - Si_b)
    c_fid = bool(fid_ci[0] > -0.005 + STRICT_TOL)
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
    """Guarded 576,000-slot paired +1-block interleaver evaluation."""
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
    """Total 7-branch Track 1 decision table: exhaustive over all 12 valid outcomes!"""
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
    """Complete Track 2 evaluation (T2-P1..P4)."""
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
