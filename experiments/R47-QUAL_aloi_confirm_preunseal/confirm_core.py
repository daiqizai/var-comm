#!/usr/bin/env python3
"""
Canonical Mathematical, Statistical, Packet-Serialization, and Total Decision-Function Engine
for ALOI-CONFIRM One-Shot External Confirmation (Patches 4–13 of R46-AUDIT Section 25).

Shared by:
  - `run_r47_confirm.py` (production & synthetic-mode execution)
  - `replay_r47_confirm.py` (standalone fresh-disk verification)
  - `test_r47_synthetic_fixtures.py` (Patch 16 executable qualification suite)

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
# Frozen Protocol Constants (Patches 3–13)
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
REP5_BSC_EPS = 0.20
REP5_ERR_PROB = 10.0 * (REP5_BSC_EPS ** 3) - 15.0 * (REP5_BSC_EPS ** 4) + 6.0 * (REP5_BSC_EPS ** 5)  # 0.05792

W_EVAL_LIST = (0.15, 0.16, 0.20, 0.23, 0.25)
HORIZONS = (4, 8, 16)
PAIR_PRIORITY = ("110", "101", "011")
PAIR_DEFS = {"110": (6, 1), "101": (5, 2), "011": (3, 4)}
FROZEN_ROUTE_STR = "FFCFFCC"
FROZEN_ROUTE_BOOL8 = np.array([False, False, False, True, False, False, True, True], dtype=bool)

# Exact Wire Packet Header & RS(3,1) Analytical Reconciliation Constants (Patch 8)
PKT_MAGIC = b"R28I"
PKT_VERSION = 1
PKT_CODEC_INT8 = 1
PKT_CODEC_FLUSH = 0
PKT_HEADER_FMT = "<4sBBHII"
PKT_HEADER_BYTES = struct.calcsize(PKT_HEADER_FMT)
assert PKT_HEADER_BYTES == 16
RS31_INHERITED_PAD_BITS = 1536  # reconciled analytical-only RS(3,1) padding bits (192 bytes)

# Exact 3-Packet Higher-Order Erasure Laws (Identical 1-pkt=0.5, 2-pkt=0.375 marginals!)
MASKS = list(itertools.product((0, 1), repeat=3))
M_ARR = np.array(MASKS, dtype=np.int64)
P_ENV = np.array([
    [11, 1, 1, 3, 1, 3, 3, 9],
    [9, 3, 3, 1, 3, 1, 1, 11],
], dtype=np.float64) / 32.0
SIGNS = np.array([(-1) ** (3 - sum(m)) for m in MASKS], dtype=np.float64)
STATS8 = np.array([
    [m[0], m[1], m[2], m[0] & m[1], m[0] & m[2], m[1] & m[2]]
    for m in MASKS
], dtype=np.int64)


# =============================================================================
# 1. Exact Rational Acc1 & Optical Eligibility (Patch 5)
# =============================================================================
def exact_fractional_acc1_from_scores(score_list_5seeds_3masks, y_int):
    """
    Compute EXACT rational Acc1 over 5 seeds x 3 singletons x 7,200 examples (or 5 x 3 x 24 x 100 = 36,000
    distinct single-view evaluations per mask averaged across the 3 symmetric singletons = 108,000 evaluations).
    Uses exact Python Fraction arithmetic for fractional tie credit (1 / n_tied_max).
    """
    total_credit = Fraction(0, 1)
    total_count = 0
    for sc in score_list_5seeds_3masks:
        rm = np.max(sc, axis=1, keepdims=True)
        is_max = (sc == rm)
        n_tied = np.sum(is_max, axis=1)
        idx = np.arange(sc.shape[0])
        hit = is_max[idx, y_int]
        # Sum exact Fractions by unique tie multiplicity (fast: almost always 1!)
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
# 2. Exact Bootstrap Matrix (R28-Compatible int32 SHA-256 Verified, Patch 4)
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


def ci95_linear(arr: np.ndarray):
    return [float(x) for x in np.quantile(arr, [0.025, 0.975], method="linear")]


# =============================================================================
# 3. Exact H = 4, 8, 16 Multinomial Enumeration & Bayes Operators (Patch 6)
# =============================================================================
def build_horizon_tables(h: int) -> dict:
    """Exact multinomial enumeration for H in {4, 8, 16} with marginal & normalization checks."""
    expected_sz = {4: 330, 8: 6435, 16: 245157}[h]
    sz = math.comb(h + 7, 7)
    assert sz == expected_sz, f"Unexpected histogram count at H={h}: {sz}"

    # Verify identical 1-pkt and 2-pkt marginals across E and O
    for c in range(3):
        m0 = float(P_ENV[0, M_ARR[:, c] == 1].sum())
        m1 = float(P_ENV[1, M_ARR[:, c] == 1].sum())
        assert abs(m0 - 0.5) <= 1e-15 and abs(m1 - 0.5) <= 1e-15
    for c1, c2 in ((0, 1), (0, 2), (1, 2)):
        m0 = float(P_ENV[0, (M_ARR[:, c1] == 1) & (M_ARR[:, c2] == 1)].sum())
        m1 = float(P_ENV[1, (M_ARR[:, c1] == 1) & (M_ARR[:, c2] == 1)].sum())
        assert abs(m0 - 0.375) <= 1e-15 and abs(m1 - 0.375) <= 1e-15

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
    _, f_inv = np.unique(lr_key, return_inverse=True)
    p_full = np.column_stack([np.bincount(f_inv, weights=prob[:, e]) for e in (0, 1)])
    p_shuf = np.column_stack([np.bincount(f_inv, weights=shuffled[:, e]) for e in (0, 1)])

    p_d = np.zeros((2 * h + 1, 2), dtype=np.float64)
    for e in (0, 1):
        np.add.at(p_d[:, e], (n1 - n2) + h, prob[:, e])
    assert np.all(np.abs(p_d.sum(axis=0) - 1.0) <= 1e-11), f"D mass error at H={h}"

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
        H=h, count_vectors=sz, six_states=int(len(p_six)), full_lr_states=int(len(p_full)),
        d_states=int(len(p_d)),
        p_full=p_full, p_shuf=p_shuf, p_d=p_d, p_six=p_six,
        q6_u=q6_u, low_u=low_u, low_pref=low_pref,
        full_state_id_acc=float(0.5 * p_full.max(axis=1).sum()),
        six_state_id_acc=float(0.5 * p_six.max(axis=1).sum()),
        d_state_id_acc=float(0.5 * p_d.max(axis=1).sum()),
    )


def exact_policy_rates(h_tab: dict, dc: np.ndarray):
    """Exact action-AAA rates (r_E, r_O) for Full, Six, CondShuffle Q, 1D D, Rep-5(D), and BestStatic."""
    dl, dh = float(dc[0]), float(dc[1])
    ch_f = (h_tab["p_full"] @ dc >= 0.0).astype(np.float64)
    r_full = np.clip(ch_f @ h_tab["p_full"], 0.0, 1.0)
    r_shuf = np.clip(ch_f @ h_tab["p_shuf"], 0.0, 1.0)

    ch_d = (h_tab["p_d"] @ dc >= 0.0).astype(np.float64)
    r_d = np.clip(ch_d @ h_tab["p_d"], 0.0, 1.0)

    # Exact Six-Stat via sorted posterior prefix sums (ties choose AAA >= 0.0)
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

    # Rep-5 noisy feedback of D's 1-bit action decision (eps=0.20 -> p_err=0.05792) + Bayes redecision
    py1 = (1.0 - REP5_ERR_PROB) * r_d + REP5_ERR_PROB * (1.0 - r_d)
    p_r5 = np.vstack([1.0 - py1, py1])
    r_rep5 = np.clip(((p_r5 @ dc >= 0.0).astype(np.float64)) @ p_r5, 0.0, 1.0)

    st_aaa = bool(dc.sum() >= 0.0)
    r_static = np.array([1.0, 1.0] if st_aaa else [0.0, 0.0], dtype=np.float64)
    return dict(
        full=r_full, six=r_six, shuf=r_shuf, d=r_d, rep5=r_rep5, static=r_static,
        best_static_action=("AAA" if st_aaa else "AAB"),
    )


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
    Exact Two-Axis switching roots (Patch 11):
      Delta_z(w) = P_z^T [u(m) - u(m & p)] - w * P_z^T u(m & p_bar)
      w_z = (P_z^T [u(m) - u(m & p)]) / (P_z^T u(m & p_bar)), z in {E, O}.
    Explicitly checks slope > DENOM_TOL, finite roots, and non-collapsed interval.
    """
    f0, _ = action_diffs(u8, 0.0, plabel)
    f1, _ = action_diffs(u8, 1.0, plabel)
    num = P_ENV @ f0
    slope = P_ENV @ (f0 - f1)
    slopes_valid = bool(np.all(np.isfinite(slope)) and np.all(slope > DENOM_TOL))
    if not slopes_valid:
        return dict(
            valid=False, reason="NONPOSITIVE_OR_NONFINITE_SLOPE",
            slopes=[float(slope[0]), float(slope[1])],
            w_E=None, w_O=None, w_lo=None, w_hi=None, collapsed=True,
        )
    w_E = float(num[0] / slope[0])
    w_O = float(num[1] / slope[1])
    if not (math.isfinite(w_E) and math.isfinite(w_O)):
        return dict(
            valid=False, reason="NONFINITE_ROOT",
            slopes=[float(slope[0]), float(slope[1])],
            w_E=w_E, w_O=w_O, w_lo=None, w_hi=None, collapsed=True,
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


def find_unexpected_nonfinite(obj, path="root", allowed_null_keys=None):
    """Walk nested dict/list structures; return list of any unexpected NaN/Inf floats (Patch 13)."""
    bad = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, (np.floating,)):
        if not math.isfinite(float(obj)):
            bad.append(f"{path}={float(obj)}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_unexpected_nonfinite(v, f"{path}.{k}", allowed_null_keys))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(find_unexpected_nonfinite(v, f"{path}[{i}]", allowed_null_keys))
    return bad


# =============================================================================
# 4. CPU Reference Beta Fitting & Scoring (Used by Replayer & Synthetic Tests)
# =============================================================================
def fit_beta_bounded_cpu(score_arrays, y_int):
    """Exact float64 bounded convex NLL calibration on CPU via safeguarded bracketed Newton-Raphson."""
    xs = [a - np.max(a, axis=1, keepdims=True) for a in score_arrays]
    x = np.concatenate(xs, axis=0).astype(np.float64)
    ys = np.tile(y_int, len(score_arrays))
    n = len(ys)
    ii = np.arange(n)
    x_true = x[ii, ys]
    target = float(np.sum(x_true))

    def grad_hess_nll(b):
        p = np.exp(b * x)
        z = np.sum(p, axis=1)
        inv_z = 1.0 / z
        px = np.sum(p * x, axis=1) * inv_z
        px2 = np.sum(p * (x * x), axis=1) * inv_z
        g = float((np.sum(px) - target) / n)
        h = float(np.sum(np.maximum(px2 - px * px, 0.0)) / n)
        nll_val = float(-np.mean(b * x_true - np.log(z)))
        return g, h, nll_val

    g_lo, _, nll_lo = grad_hess_nll(BETA_MIN)
    if g_lo >= 0.0:
        return (BETA_MIN, True, False, g_lo, nll_lo, "BOUND_LOWER")
    g_hi, _, nll_hi = grad_hess_nll(BETA_MAX)
    if g_hi <= 0.0:
        return (BETA_MAX, False, True, g_hi, nll_hi, "BOUND_UPPER")

    lo, hi = BETA_MIN, BETA_MAX
    b = 10.0 if (lo < 10.0 < hi) else 0.5 * (lo + hi)
    for _ in range(40):
        g, h, nll_b = grad_hess_nll(b)
        if abs(g) <= 1e-13:
            break
        if g < 0.0:
            lo = b
        else:
            hi = b
        if hi - lo <= 1e-13 * max(1.0, abs(b)):
            break
        if h > 1e-18:
            b_new = b - g / h
            if lo < b_new < hi:
                b = b_new
                continue
        b = 0.5 * (lo + hi)

    g_b, _, nll_b = grad_hess_nll(b)
    if abs(g_b) > BETA_GRAD_TOL:
        # Fallback exact brentq polish if Newton stopped early
        def _g_only(bv):
            p = np.exp(bv * x)
            return float((np.sum(np.sum(p * x, axis=1) / np.sum(p, axis=1)) - target) / n)
        b = float(brentq(_g_only, lo, hi, xtol=BETA_XTOL, rtol=BETA_RTOL))
        g_b, _, nll_b = grad_hess_nll(b)

    if (not math.isfinite(b)) or (abs(g_b) > BETA_GRAD_TOL):
        return (b, False, False, g_b, nll_b, "FAILED_CONVERGENCE")
    return (float(b), False, False, g_b, nll_b, "INTERIOR_CONVERGED")


def eval_scores_cpu(sc_dict, betas, y_int, n_real=N_REAL, n_obj=N_OBJECTS, n_views=N_VIEWS_SPLIT):
    """Evaluate per-object utility (n_obj, 8) and fractional-tie accuracy (n_obj, 8) on CPU."""
    u_obj = np.zeros((n_obj, 8), dtype=np.float64)
    acc_obj = np.zeros((n_obj, 8), dtype=np.float64)
    acc_obj[:, 0] = 1.0 / float(n_obj)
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
        u_obj[:, m] = (LOG100 + (lg[idx, y_int] - lse).reshape(n_real, n_obj, n_views)).mean(axis=(0, 2))
    return u_obj, acc_obj


# =============================================================================
# 5. Wire-Level Framed INT8 Packet Serialization & Corruption Detection (Patch 8)
# =============================================================================
def serialize_int8_packets_wire(q_u8: np.ndarray, codec_id: int = PKT_CODEC_INT8) -> bytes:
    """Serialize (n_vec, 768) uint8 payloads into 784-byte framed wire packets with CRC32."""
    n_vec, dim = q_u8.shape
    assert dim == 768, f"Expected 768 dim, got {dim}"
    pkt_bytes = PKT_HEADER_BYTES + 768
    buf = bytearray(n_vec * pkt_bytes)
    for i in range(n_vec):
        pay = q_u8[i].tobytes()
        crc = zlib.crc32(pay) & 0xFFFFFFFF
        hdr = struct.pack(PKT_HEADER_FMT, PKT_MAGIC, PKT_VERSION, codec_id, 768, i, crc)
        off = i * pkt_bytes
        buf[off:off + PKT_HEADER_BYTES] = hdr
        buf[off + PKT_HEADER_BYTES:off + pkt_bytes] = pay
    return bytes(buf)


def decode_int8_packets_wire(wire_bytes: bytes, expected_n_vec: int, expected_codec: int = PKT_CODEC_INT8) -> np.ndarray:
    """Decode (n_vec, 768) uint8 payloads EXCLUSIVELY from framed wire bytes; hard fail on any corruption."""
    pkt_bytes = PKT_HEADER_BYTES + 768
    if len(wire_bytes) != expected_n_vec * pkt_bytes:
        raise ValueError(f"Wire length mismatch: {len(wire_bytes)} != {expected_n_vec * pkt_bytes}")
    dec = np.empty((expected_n_vec, 768), dtype=np.uint8)
    for i in range(expected_n_vec):
        off = i * pkt_bytes
        magic, ver, cid, plen, seq_i, crc_h = struct.unpack(PKT_HEADER_FMT, wire_bytes[off:off + PKT_HEADER_BYTES])
        if not (magic == PKT_MAGIC and ver == PKT_VERSION and cid == expected_codec and plen == 768 and seq_i == i):
            raise ValueError(f"Corrupt packet header at seq {i}")
        pay = wire_bytes[off + PKT_HEADER_BYTES:off + pkt_bytes]
        if (zlib.crc32(pay) & 0xFFFFFFFF) != crc_h:
            raise ValueError(f"CRC32 corruption detected at packet seq {i}")
        dec[i] = np.frombuffer(pay, dtype=np.uint8)
    return dec


# =============================================================================
# 6. Complete Track 1 (Gates A, B, C + 7-Branch Table) & Track 2 (T2-P1..P4)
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
    """Exact R28 Gate A (6 conjunctive criteria, pooled 5-seed aggregate + per-seed cal-frozen 5/5 check)."""
    cm_pool = cal_5.mean(axis=(0, 1))
    u1_cal = float(cm_pool[[1, 2, 4]].mean())
    if (not math.isfinite(u1_cal)) or (u1_cal <= DENOM_TOL):
        return dict(valid_denom=False, gate_a_pass=False, n_nonpos_u1_boot=int(boot_w.shape[0]))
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

    if F_p is None or S_p is None or Q_p is None or St_p is None:
        return dict(valid_denom=False, gate_a_pass=False, n_nonpos_u1_boot=int(boot_w.shape[0]))

    fs_p, fq_p, qs_p, fst_p = F_p - S_p, F_p - Q_p, Q_p - S_p, F_p - St_p
    valid_boot = (np_f == 0 and F_b is not None and S_b is not None and Q_b is not None and St_b is not None)
    fs_ci = ci95_linear(F_b - S_b) if valid_boot else [None, None]
    fq_ci = ci95_linear(F_b - Q_b) if valid_boot else [None, None]
    qs_ci = ci95_linear(Q_b - S_b) if valid_boot else [None, None]
    fst_ci = ci95_linear(F_b - St_b) if valid_boot else [None, None]

    # Per-seed cal-frozen positivity check (exact R28 rule!)
    seeds_pos = 0
    per_seed = {}
    for si, sd in enumerate(SEEDS):
        cms = cal_5[si].mean(axis=0)
        u1s = float(cms[[1, 2, 4]].mean())
        if u1s <= DENOM_TOL:
            per_seed[str(sd)] = dict(F_minus_S=None)
            continue
        fcs, _ = action_diffs(cms / u1s, w_val, plabel)
        rs_s = exact_policy_rates(h16, P_ENV @ fcs)
        fp_s, _, _ = eval_norm_policy_boot(ev_5[si], rs_s["full"], w_val, boot_w, plabel)
        sp_s, _, _ = eval_norm_policy_boot(ev_5[si], rs_s["six"], w_val, boot_w, plabel)
        diff_s = None if (fp_s is None or sp_s is None) else (fp_s - sp_s)
        if diff_s is not None and diff_s > STRICT_TOL:
            seeds_pos += 1
        per_seed[str(sd)] = dict(F_minus_S=diff_s)

    zero_gain = bool(abs(fs_p) <= 1e-14)
    shuf_rem = None if zero_gain else float(fq_p / fs_p)

    c1 = bool(fs_p >= 0.001)
    c2 = bool(valid_boot and fs_ci[0] > STRICT_TOL)
    c3 = bool(seeds_pos == len(SEEDS))
    c4 = bool(valid_boot and fq_ci[0] > STRICT_TOL)
    c5 = bool((not zero_gain) and (fs_p > 0.0) and (qs_p <= 0.10 * fs_p))
    c6 = bool(valid_boot and fst_ci[0] > STRICT_TOL)
    return dict(
        valid_denom=True, n_nonpos_u1_boot=np_f, w=w_val, pair=plabel,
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
        gate_a_pass=bool(c1 and c2 and c3 and c4 and c5 and c6),
    )


def evaluate_track1_gate_b(u_dict_lvl: dict, boot_w: np.ndarray) -> dict:
    """
    Exact R28 Gate B (8 conjunctive criteria + ALL reversed CIs + <=1e-12 telescoping + u1>1e-12 guard).
    u_dict_lvl maps (spacing, receiver, cal_mode) -> (5, 100, 8) eval utility array.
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
    if any(v is None for v in pts.values()):
        return dict(valid_denom=False, max_nonpos_u1_boot=max_np, classification="GATE_B_NONPOS_POINT_U1", gate_b_pass=False)

    R_pt, A_pt, B_pt = pts["I0"] - pts["W0"], pts["W0"] - pts["C0"], pts["C0"] - pts["C1"]
    Rp_pt, Ap_pt, Bp_pt = pts["I1"] - pts["W1"], pts["W1"] - pts["C1"], pts["I0"] - pts["I1"]
    T_pt, J_pt = pts["I0"] - pts["C1"], Bp_pt - B_pt
    err_ord = abs((R_pt + A_pt + B_pt) - T_pt)
    err_rev = abs((Rp_pt + Ap_pt + Bp_pt) - T_pt)
    err_J = abs(J_pt - ((R_pt + A_pt) - (Rp_pt + Ap_pt)))
    tel_err = max(err_ord, err_rev, err_J)
    abs_sup_pt = abs(pts["FA1"]) - abs(pts["C1"])
    T0D_pt, T0I_pt = pts["I0_0D"] - pts["C1_0D"], pts["I0_0I"] - pts["C1_0I"]
    Tm0D_pt, Tm0I_pt = T_pt - T0D_pt, T_pt - T0I_pt

    if max_np == 0:
        T_b = bs["I0"] - bs["C1"]
        R_b, A_b, B_b = bs["I0"] - bs["W0"], bs["W0"] - bs["C0"], bs["C0"] - bs["C1"]
        Rp_b, Ap_b, Bp_b = bs["I1"] - bs["W1"], bs["W1"] - bs["C1"], bs["I0"] - bs["I1"]
        J_b = Bp_b - B_b
        abs_sup_b = np.abs(bs["FA1"]) - np.abs(bs["C1"])
        T0D_b, T0I_b = bs["I0_0D"] - bs["C1_0D"], bs["I0_0I"] - bs["C1_0I"]
        Tm0D_b, Tm0I_b = T_b - T0D_b, T_b - T0I_b

        cis = {
            "T": ci95_linear(T_b), "R": ci95_linear(R_b), "A": ci95_linear(A_b), "B": ci95_linear(B_b),
            "R_prime": ci95_linear(Rp_b), "A_prime": ci95_linear(Ap_b), "B_prime": ci95_linear(Bp_b),
            "J": ci95_linear(J_b), "abs_sup": ci95_linear(abs_sup_b),
            "T_0D": ci95_linear(T0D_b), "T_0I": ci95_linear(T0I_b),
            "T_60_minus_T_0D": ci95_linear(Tm0D_b), "T_60_minus_T_0I": ci95_linear(Tm0I_b),
        }
        c_T = bool(T_pt >= 0.10 and cis["T"][0] > STRICT_TOL)
        c_R = bool(cis["R"][0] > STRICT_TOL)
        c_A = bool(cis["A"][0] > STRICT_TOL)
        c_B = bool(cis["B"][0] > STRICT_TOL)
        c_J = bool(cis["J"][1] < -STRICT_TOL)
        c_asup = bool(abs_sup_pt >= 0.05 and cis["abs_sup"][0] > STRICT_TOL)
        c_0D = bool(cis["T_60_minus_T_0D"][0] > STRICT_TOL)
        c_0I = bool(cis["T_60_minus_T_0I"][0] > STRICT_TOL)
        c_tel = bool(tel_err <= 1e-12)
        sup_ok = bool(c_T and c_asup and c_0D and c_0I and c_tel)
        mech_ok = bool(c_R and c_A and c_B and c_J)
        gb_class = (
            "GATE_B_FULL_MECHANISM_PASS" if (sup_ok and mech_ok)
            else ("SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED" if sup_ok else "GATE_B_FAILED")
        )
    else:
        cis = {k: [None, None] for k in ("T", "R", "A", "B", "R_prime", "A_prime", "B_prime", "J", "abs_sup", "T_0D", "T_0I", "T_60_minus_T_0D", "T_60_minus_T_0I")}
        c_T = c_R = c_A = c_B = c_J = c_asup = c_0D = c_0I = sup_ok = mech_ok = False
        c_tel = bool(tel_err <= 1e-12)
        gb_class = f"NORM_BOOT_UNDEFINED_NONPOS_U1_{max_np}"

    return dict(
        valid_denom=True, max_nonpos_u1_boot=max_np,
        K={f"K_{k}": float(v) for k, v in pts.items()},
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
    """
    Exact R28 Gate C codec test (Patch 8):
      1. Matched INT8 fidelity uses IDENTICAL FP32-derived Full-policy decisions (rf_fp) on both INT8 and FP32,
         normalized by common FP32 u1!
      2. Retained INT8 Full-Six uses INT8-calibrated Full and Six policies (rf_i8, rs_i8), normalized by common FP32 u1!
    """
    cm_f = cal_fp.mean(axis=0)
    u1_cf = float(cm_f[[1, 2, 4]].mean())
    cm_i = cal_i8.mean(axis=0)
    u1_ci = float(cm_i[[1, 2, 4]].mean())
    if u1_cf <= DENOM_TOL or u1_ci <= DENOM_TOL:
        return dict(valid_denom=False, gate_c_codec_pass=False, n_nonpos_u1_boot=int(boot_w.shape[0]))

    fc_f, _ = action_diffs(cm_f / u1_cf, w_val, plabel)
    rates_f = exact_policy_rates(h16, P_ENV @ fc_f)
    fc_i, _ = action_diffs(cm_i / u1_ci, w_val, plabel)
    rates_i = exact_policy_rates(h16, P_ENV @ fc_i)

    # 1. Matched FP32-decision fidelity on common FP32 u1 scale
    U_i8_matched_p, U_i8_matched_b, np1 = eval_norm_policy_boot(ev_i8, rates_f["full"], w_val, boot_w, plabel, norm_u_obj=ev_fp)
    U_fp_p, U_fp_b, np2 = eval_norm_policy_boot(ev_fp, rates_f["full"], w_val, boot_w, plabel, norm_u_obj=ev_fp)

    # 2. INT8-calibrated Full vs Six on common FP32 u1 scale
    Fi_p, Fi_b, np3 = eval_norm_policy_boot(ev_i8, rates_i["full"], w_val, boot_w, plabel, norm_u_obj=ev_fp)
    Si_p, Si_b, np4 = eval_norm_policy_boot(ev_i8, rates_i["six"], w_val, boot_w, plabel, norm_u_obj=ev_fp)
    max_np = max(np1, np2, np3, np4)
    if max_np > 0 or any(v is None for v in (U_i8_matched_p, U_fp_p, Fi_p, Si_p)):
        return dict(valid_denom=False, gate_c_codec_pass=False, n_nonpos_u1_boot=max_np)

    fid_p = U_i8_matched_p - U_fp_p
    fid_ci = ci95_linear(U_i8_matched_b - U_fp_b)
    fs_p = Fi_p - Si_p
    fs_ci = ci95_linear(Fi_b - Si_b)
    c_fid = bool(fid_ci[0] > -0.005)
    c_fs = bool(fs_ci[0] > STRICT_TOL)
    return dict(
        valid_denom=True, n_nonpos_u1_boot=0, w=w_val, pair=plabel,
        U_INT8_matched_fp32policy=U_i8_matched_p, U_FP32_fp32policy=U_fp_p,
        U_INT8_minus_U_FP32=fid_p, U_INT8_minus_U_FP32_ci95=fid_ci,
        INT8_Full_minus_Six=fs_p, INT8_Full_minus_Six_ci95=fs_ci,
        c_fidelity_gt_m0005=c_fid, c_int8_fs_gt_0=c_fs,
        gate_c_codec_pass=bool(c_fid and c_fs),
    )


def classify_track1_total(gate_a_pass: bool, gate_b_class: str, gate_c_codec_pass: bool) -> str:
    """Total 7-branch Track 1 decision table (Patch 9): exhaustive over all valid outcomes!"""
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
    """
    Complete Track 2 evaluation (Patches 10–12):
      - T2-P1: ALL SIX strict switching-interval inequalities at (L2, 60 deg, subset_beta, pair=110)
      - T2-P2: Positive policy gains at (L2, 60 deg, subset_beta, frozen FFCFFCC, pair=110, w=0.20)
      - T2-P3: 1D D=N1-N2 uncapped r_D >= 0.95 & linear paired NI L95 > 0 (Delta > 1e-12 guard)
      - T2-P4: Corrected L2 base-receiver (T, A, J, T-T_0D, T-T_0I) + telescoping & singleton invariants
    """
    cal_sr_5 = np.where(frozen_route_bool8[None, None, :], cal_cp_5, cal_fa_5)
    ev_sr_5 = np.where(frozen_route_bool8[None, None, :], ev_cp_5, ev_fa_5)

    ev_fa_m = ev_fa_5.mean(axis=(0, 1))
    ev_sr_m = ev_sr_5.mean(axis=(0, 1))
    ev_cp_m = ev_cp_5.mean(axis=(0, 1))

    # T2-P1: ALL SIX strict inequalities (Patch 11)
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

    # T2-P2 & T2-P3: Pooled 5-seed cal policy -> eval raw nats + per-seed 5/5 check + linear NI (Patch 12)
    cal_sr_m = cal_sr_5.mean(axis=(0, 1))
    fc, _ = action_diffs(cal_sr_m, w_primary, pair_primary)
    dc = P_ENV @ fc
    rates = exact_policy_rates(h16, dc)

    ev_sr_obj = ev_sr_5.mean(axis=0)  # (100, 8)
    fe, aab_e = action_diffs(ev_sr_m, w_primary, pair_primary)
    de, base_e = P_ENV @ fe, P_ENV @ aab_e
    u_st = float((base_e + rates["static"] * de).mean())
    u_six = float((base_e + rates["six"] * de).mean())
    u_d = float((base_e + rates["d"] * de).mean())
    u_fl = float((base_e + rates["full"] * de).mean())

    fl_st = u_fl - u_st
    fl_six = u_fl - u_six
    d_st = u_d - u_st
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

    # Per-seed cal-frozen Full - Six > 0 check (5/5)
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

    # T2-P4: Corrected L2 base-receiver suppression & synergy (Patch 7)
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
# 7. Master Precedence-Ordered Total Decision Function (Patch 13)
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
    """
    Single total precedence-ordered decision function (Patch 13):
      Priority 1: Firewall, custody, or resource breach -> INVALID_OR_KILL_STOP
      Priority 2: Missing evidence, failed fits, unexpected nonfinite required values,
                  parity < 0.995, invariant breach, L2 nonpos u1, or replay > 1e-12 -> INVALID_EXECUTION_FAILURE
      Priority 3: Valid execution with failed optical eligibility -> OUT_OF_REGIME_INCONCLUSIVE
      Priority 4: Valid eligible execution -> Independent Track 1 (7-branch) + Track 2 + Interleaver,
                  strictly capped at PENDING_INDEPENDENT_AUDIT until external xhigh sign-off!
    """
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
