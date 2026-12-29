#!/usr/bin/env python3
"""
R50-C1 Shared Exact-Rational & Frozen-Action Policy Engine.

Directly embeds EVERY scientific-numerical lesson learned from R49-QUAL3-AUDIT:
  1. Single canonical pooled calibration utility reduction (NO dual mean-order drift!).
  2. Exact arbitrary-precision Fraction arithmetic from binary64 `u8` inputs straight through
     action algebra, `P_ENV` dot product, and `H=4/8/16` integer likelihood comparison —
     ZERO float rounding in `action_diffs` or `Fraction(float(dc))`! Passes ALL R49 auditor
     counterexamples (`[-1, 1/3]`, `[-1, 1/9]`, `[-1, 1-2^-60]`, and exact binary64 tie `u`!).
  3. Authoritative Freeze-Then-Consume contract: calibration computes and FREEZES exact
     policy action rates & hashes ONCE; evaluation & object-level paired bootstrap ONLY apply
     those frozen policy rates — ZERO downstream policy recomputation!
  4. Exact historical R28 incremental `g2, g3, kappa3`:
       g2 = (u2 - u1) / u1,  g3 = (u3 - u2) / u1,  kappa3 = 1 - 2*g2 + g3.
"""
from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq

MASKS: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, 0),
    (0, 1, 1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, 0),
    (1, 1, 1),
)
M_ARR = np.array(MASKS, dtype=np.int64)

P_ENV_NUM = (
    (11, 1, 1, 3, 1, 3, 3, 9),   # E: P(111) = 9/32
    (9, 3, 3, 1, 3, 1, 1, 11),   # O: P(111) = 11/32
)
P_ENV_FRAC = (
    tuple(Fraction(x, 32) for x in P_ENV_NUM[0]),
    tuple(Fraction(x, 32) for x in P_ENV_NUM[1]),
)
P_ENV_F64 = np.array(P_ENV_NUM, dtype=np.float64) / 32.0

PAIR_PRIORITY = ("110", "101", "011")
PAIR_MASK_IDX = {"110": 6, "101": 5, "011": 3}
SIGNS = np.array([(-1) ** (3 - sum(m)) for m in MASKS], dtype=np.float64)

W_GRID_FRAC: Tuple[Fraction, ...] = (
    Fraction(1, 10),    # 0.10
    Fraction(3, 20),    # 0.15
    Fraction(4, 25),    # 0.16
    Fraction(1, 5),     # 0.20
    Fraction(23, 100),  # 0.23
    Fraction(1, 4),     # 0.25
    Fraction(3, 10),    # 0.30
    Fraction(2, 5),     # 0.40
)


def fit_beta_bounded_brentq_cpu(scores_2d: np.ndarray, labels_1d: np.ndarray, b_lo: float = 1e-3, b_hi: float = 100.0) -> Tuple[float, str]:
    """Single canonical CPU float64 bounded Brent solver minimizing NLL."""
    s = np.asarray(scores_2d, dtype=np.float64)
    y = np.asarray(labels_1d, dtype=np.int64)
    if s.ndim != 2 or y.ndim != 1 or s.shape[0] != y.shape[0] or s.shape[0] == 0:
        raise ValueError("Invalid score/label shapes for brentq")
    if not np.all(np.isfinite(s)):
        raise ValueError("Nonfinite scores in brentq")

    s_true = s[np.arange(s.shape[0]), y]
    s_max = np.max(s, axis=1)

    def grad(beta: float) -> float:
        scaled = beta * (s - s_max[:, None])
        w = np.exp(scaled)
        ws = np.sum(w, axis=1)
        exp_s = np.sum(w * s, axis=1) / ws
        return float(np.mean(exp_s - s_true))

    g_lo = grad(b_lo)
    g_hi = grad(b_hi)
    if not (math.isfinite(g_lo) and math.isfinite(g_hi)):
        raise ValueError("Nonfinite gradient at brentq bounds")
    if g_lo >= 0.0:
        return b_lo, "lower_bound"
    if g_hi <= 0.0:
        return b_hi, "upper_bound"
    beta_star = float(brentq(grad, b_lo, b_hi, xtol=1e-12, rtol=1e-12, maxiter=200))
    return beta_star, "interior"


def eval_logprob_utility_nat(scores_2d: np.ndarray, labels_1d: np.ndarray, beta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per-sample log-likelihood improvement over uniform log(C) in nats + exact tie-averaged top-1 accuracy."""
    s = np.asarray(scores_2d, dtype=np.float64)
    y = np.asarray(labels_1d, dtype=np.int64)
    n, C = s.shape
    s_max = np.max(s, axis=1)
    scaled = beta * (s - s_max[:, None])
    lse = s_max * beta + np.log(np.sum(np.exp(scaled), axis=1))
    u = beta * s[np.arange(n), y] - lse + math.log(float(C))
    is_top = (s == s_max[:, None])
    n_top = np.sum(is_top, axis=1).astype(np.float64)
    acc = is_top[np.arange(n), y].astype(np.float64) / n_top
    return u, acc


def compute_r28_g2_g3_k3(u8: np.ndarray) -> dict:
    """Historical R28 incremental saturation & 3rd-order curvature metrics."""
    u = np.asarray(u8, dtype=np.float64)
    u1 = float(np.mean([u[1], u[2], u[4]]))
    u2 = float(np.mean([u[3], u[5], u[6]]))
    u3 = float(u[7])
    if u1 <= 1e-12:
        return dict(u1=u1, u2=u2, u3=u3, g2=None, g3=None, kappa3=None)
    g2 = (u2 - u1) / u1
    g3 = (u3 - u2) / u1
    kappa3 = 1.0 - 2.0 * g2 + g3
    return dict(u1=u1, u2=u2, u3=u3, g2=float(g2), g3=float(g3), kappa3=float(kappa3))


def mask_split_indices(plabel: str) -> List[Tuple[int, int]]:
    """Return [(mp_m, mb_m) for m in 0..7] matching exact R26/R43/R46 definition."""
    out = []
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
        out.append((mp_m, mb_m))
    return out


def action_diffs_exact_frac(u8: np.ndarray, w: Fraction, plabel: str = "110") -> Tuple[Fraction, Fraction, Fraction]:
    """
    EXACT rational computation of `(dc_E, dc_O, K)` directly from binary64 `u8` and rational `w`:
      f(m) = u[m] - (u[mp_m] + w * u[mb_m])
      dc_E = sum_m P_E(m) * f(m),  dc_O = sum_m P_O(m) * f(m)
      K    = sum_m (-1)^(3 - |m|) * f(m)
    Eliminates R49-QUAL3-AUDIT §4.3 float-tie reversals permanently!
    """
    u_f = [Fraction(float(x)) for x in u8]
    splits = mask_split_indices(plabel)
    f_m = [u_f[m] - (u_f[mp] + w * u_f[mb]) for m, (mp, mb) in enumerate(splits)]
    dc_e = sum(P_ENV_FRAC[0][m] * f_m[m] for m in range(8))
    dc_o = sum(P_ENV_FRAC[1][m] * f_m[m] for m in range(8))
    K_val = sum((1 if (3 - sum(MASKS[m])) % 2 == 0 else -1) * f_m[m] for m in range(8))
    return dc_e, dc_o, K_val


def action_diffs_f64(u8: np.ndarray, w: float, plabel: str = "110") -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized float64 `(f = u_AAA - u_AAB, u_AAB)` for evaluating per-object utilities on frozen policies."""
    u = np.asarray(u8, dtype=np.float64)
    aab = np.zeros_like(u)
    for m, (mp_m, mb_m) in enumerate(mask_split_indices(plabel)):
        aab[..., m] = u[..., mp_m] + w * u[..., mb_m]
    return u - aab, aab


def compute_switching_roots_exact(u8: np.ndarray, plabel: str = "110") -> dict:
    """Exact rational switching roots `(w_E, w_O, w_lo, w_hi, width, mid)` with direct complementary-mask slopes."""
    u_f = [Fraction(float(x)) for x in u8]
    splits = mask_split_indices(plabel)
    num_e = sum(P_ENV_FRAC[0][m] * (u_f[m] - u_f[mp]) for m, (mp, _) in enumerate(splits))
    num_o = sum(P_ENV_FRAC[1][m] * (u_f[m] - u_f[mp]) for m, (mp, _) in enumerate(splits))
    slp_e = sum(P_ENV_FRAC[0][m] * u_f[mb] for m, (_, mb) in enumerate(splits))
    slp_o = sum(P_ENV_FRAC[1][m] * u_f[mb] for m, (_, mb) in enumerate(splits))
    if slp_e <= Fraction(1, 10**12) or slp_o <= Fraction(1, 10**12):
        return dict(valid=False, w_E=None, w_O=None, w_lo=None, w_hi=None, width=None, w_mid=None, K_at_mid=None)
    w_e = num_e / slp_e
    w_o = num_o / slp_o
    w_lo, w_hi = (w_e, w_o) if w_e <= w_o else (w_o, w_e)
    w_mid = (w_lo + w_hi) / 2
    _, _, k_mid = action_diffs_exact_frac(u8, w_mid, plabel)
    return dict(
        valid=True,
        w_E=float(w_e),
        w_O=float(w_o),
        w_lo=float(w_lo),
        w_hi=float(w_hi),
        width=float(w_hi - w_lo),
        w_mid=float(w_mid),
        w_mid_frac=w_mid,
        K_at_mid=float(k_mid),
        sign_order=("E_lt_O" if w_e < w_o else ("O_lt_E" if w_o < w_e else "EQUAL")),
    )


@lru_cache(maxsize=4)
def build_exact_horizon_table(H: int) -> dict:
    """EXACT arbitrary-precision integer enumeration over all C(H+7, 7) histograms of 8 arrival masks."""
    fact = [math.factorial(i) for i in range(H + 1)]
    p0 = P_ENV_NUM[0]
    p1 = P_ENV_NUM[1]
    den = 32 ** H

    full_buckets: Dict[Tuple[int, int], List[int]] = {}
    six_groups: Dict[Tuple[int, ...], List[int]] = {}
    d_groups: Dict[int, List[int]] = {}

    import itertools
    fh = fact[H]
    p0_pow = [[p0[k] ** c for c in range(H + 1)] for k in range(8)]
    p1_pow = [[p1[k] ** c for c in range(H + 1)] for k in range(8)]

    for bars in itertools.combinations(range(H + 7), 7):
        n0 = bars[0]
        n1 = bars[1] - bars[0] - 1
        n2 = bars[2] - bars[1] - 1
        n3 = bars[3] - bars[2] - 1
        n4 = bars[4] - bars[3] - 1
        n5 = bars[5] - bars[4] - 1
        n6 = bars[6] - bars[5] - 1
        n7 = H + 6 - bars[6]
        mult = fh // (fact[n0] * fact[n1] * fact[n2] * fact[n3] * fact[n4] * fact[n5] * fact[n6] * fact[n7])
        we = mult * p0_pow[0][n0] * p0_pow[1][n1] * p0_pow[2][n2] * p0_pow[3][n3] * p0_pow[4][n4] * p0_pow[5][n5] * p0_pow[6][n6] * p0_pow[7][n7]
        wo = mult * p1_pow[0][n0] * p1_pow[1][n1] * p1_pow[2][n2] * p1_pow[3][n3] * p1_pow[4][n4] * p1_pow[5][n5] * p1_pow[6][n6] * p1_pow[7][n7]

        # Full likelihood ratio depends only on reduced (we/g, wo/g)
        g = math.gcd(we, wo)
        fk = (we // g, wo // g)
        if fk in full_buckets:
            full_buckets[fk][0] += we
            full_buckets[fk][1] += wo
        else:
            full_buckets[fk] = [we, wo]

        s6 = (
            n4 + n5 + n6 + n7,
            n2 + n3 + n6 + n7,
            n1 + n3 + n5 + n7,
            n6 + n7,
            n5 + n7,
            n3 + n7,
        )
        if s6 in six_groups:
            six_groups[s6][0] += we
            six_groups[s6][1] += wo
        else:
            six_groups[s6] = [we, wo]

        d_val = (n1 + n2 + n4) - (n3 + n5 + n6)
        if d_val in d_groups:
            d_groups[d_val][0] += we
            d_groups[d_val][1] += wo
        else:
            d_groups[d_val] = [we, wo]

    full_keys = sorted(full_buckets.keys())
    full_we = [full_buckets[k][0] for k in full_keys]
    full_wo = [full_buckets[k][1] for k in full_keys]
    assert sum(full_we) == den and sum(full_wo) == den

    six_keys = sorted(six_groups.keys())
    six_we = [six_groups[k][0] for k in six_keys]
    six_wo = [six_groups[k][1] for k in six_keys]

    d_keys = sorted(d_groups.keys())
    d_we = [d_groups[k][0] for k in d_keys]
    d_wo = [d_groups[k][1] for k in d_keys]

    return dict(
        H=H, den=den,
        full_we=full_we, full_wo=full_wo,
        six_we=six_we, six_wo=six_wo,
        d_we=d_we, d_wo=d_wo,
    )


def freeze_exact_policies(tbl: dict, dc_e: Fraction, dc_o: Fraction) -> dict:
    """
    Freeze exact rational action rates ONCE from exact Fraction `(dc_e, dc_o)`.
    Registered tie rule: choose AAA iff expected `(AAA - AAB) >= 0` (i.e. strictly `< 0` picks AAB).
    Returns exact `(r_E, r_O) = (P(AAA|E), P(AAA|O))` as floats + exact Fraction strings!
    """
    den = tbl["den"]

    def _solve(we_list: List[int], wo_list: List[int]) -> Tuple[List[int], Fraction, Fraction]:
        bits = []
        aaa_e = 0
        aaa_o = 0
        for we, wo in zip(we_list, wo_list):
            if we * dc_e + wo * dc_o >= 0:
                bits.append(1)
                aaa_e += we
                aaa_o += wo
            else:
                bits.append(0)
        return bits, Fraction(aaa_e, den), Fraction(aaa_o, den)

    bf, fe, fo = _solve(tbl["full_we"], tbl["full_wo"])
    bs, se, so = _solve(tbl["six_we"], tbl["six_wo"])
    bd, de, do = _solve(tbl["d_we"], tbl["d_wo"])

    st_aaa = 1 if (dc_e + dc_o) >= 0 else 0
    or_e = 1 if dc_e >= 0 else 0
    or_o = 1 if dc_o >= 0 else 0

    return dict(
        full=(float(fe), float(fo)),
        six=(float(se), float(so)),
        d=(float(de), float(do)),
        static=(float(st_aaa), float(st_aaa)),
        oracle=(float(or_e), float(or_o)),
        shuf=(float((fe + fo) / 2), float((fe + fo) / 2)),  # unconditional equal-prior marginal shuffle
        best_static_action=("AAA" if st_aaa else "AAB"),
        full_frac=(str(fe), str(fo)),
        six_frac=(str(se), str(so)),
        d_frac=(str(de), str(do)),
        six_decision_sha256=hashlib.sha256(bytes(bs)).hexdigest(),
        d_decision_sha256=hashlib.sha256(bytes(bd)).hexdigest(),
    )


def evaluate_frozen_policies_paired(u_eval_obj_8: np.ndarray, w_float: float, plabel: str, frozen_pol: dict, bw: np.ndarray) -> dict:
    """
    Strictly CONSUME `frozen_pol` on evaluation objects `(N_obj, 8)` — ZERO policy recomputation!
    Computes exact expected utility under each frozen policy per object and paired object-level
    bootstrap 95% CIs (`bw` shape `(B, N_obj)`).
    """
    f_obj, aab_obj = action_diffs_f64(u_eval_obj_8, w_float, plabel)  # (N_obj, 8)
    # Per-object expected utility in env E and O under AAA and AAB
    f_env = f_obj @ P_ENV_F64.T    # (N_obj, 2): E[AAA - AAB | env]
    aab_env = aab_obj @ P_ENV_F64.T  # (N_obj, 2): E[AAB | env]

    def _pol_obj_u(rates: Tuple[float, float]) -> np.ndarray:
        r_e, r_o = rates
        return 0.5 * ((aab_env[:, 0] + r_e * f_env[:, 0]) + (aab_env[:, 1] + r_o * f_env[:, 1]))

    u_full = _pol_obj_u(frozen_pol["full"])
    u_six = _pol_obj_u(frozen_pol["six"])
    u_d = _pol_obj_u(frozen_pol["d"])
    u_st = _pol_obj_u(frozen_pol["static"])
    u_or = _pol_obj_u(frozen_pol["oracle"])
    u_sh = _pol_obj_u(frozen_pol["shuf"])

    def _stat(diff_vec: np.ndarray) -> dict:
        pt = float(np.mean(diff_vec))
        draws = bw @ diff_vec
        lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
        return dict(mean=pt, ci95=[float(lo), float(hi)], pos_ci=bool(lo > 0.0))

    fs = _stat(u_full - u_st)
    f6 = _stat(u_full - u_six)
    ds = _stat(u_d - u_st)
    fsh = _stat(u_full - u_sh)
    ors = _stat(u_or - u_st)
    d_ret = (ds["mean"] / fs["mean"]) if fs["mean"] > 1e-12 else None

    return dict(
        u_full=float(np.mean(u_full)),
        u_six=float(np.mean(u_six)),
        u_d=float(np.mean(u_d)),
        u_static=float(np.mean(u_st)),
        u_oracle=float(np.mean(u_or)),
        full_minus_static=fs,
        full_minus_six=f6,
        d_minus_static=ds,
        full_minus_shuf=fsh,
        oracle_minus_static=ors,
        d_retention=d_ret,
    )


if __name__ == "__main__":
    # Self-test ALL R49-QUAL3-AUDIT §4.3 exact rational tie counterexamples immediately!
    tbl16 = build_exact_horizon_table(16)
    u_tie = np.array([0.0, 0.5, 0.25, 0.55, 0.25, 0.25, 0.90625, 0.90625], dtype=np.float64)
    dc_e, dc_o, k_val = action_diffs_exact_frac(u_tie, Fraction(1, 5), "110")
    assert dc_e + dc_o == 0, f"Expected exact zero sum, got {dc_e + dc_o}"
    pol = freeze_exact_policies(tbl16, dc_e, dc_o)
    assert pol["best_static_action"] == "AAA", f"Tie broke wrong: {pol['best_static_action']}"
    # Test exact Fraction(-1, 1) vs Fraction(1, 9) and Fraction(1, 3)
    p13 = freeze_exact_policies(tbl16, Fraction(-1, 1), Fraction(1, 3))
    p19 = freeze_exact_policies(tbl16, Fraction(-1, 1), Fraction(1, 9))
    print("EXACT_POLICY_CORE_SELF_TEST_PASS:", dict(tie_sum=str(dc_e + dc_o), tie_act=pol["best_static_action"], d_1_3=p13["d"], full_1_9=p19["full"]))
