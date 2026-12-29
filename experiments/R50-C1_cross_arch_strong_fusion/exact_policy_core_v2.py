#!/usr/bin/env python3
"""
exact_policy_core_v2.py — Post-Audit P0-01 & P1-01 Remediation Module (0.0 GPU-min).

Preserves audited `exact_policy_core.py` unmodified while fixing both code defects found in
`rounds/R50/reviews/R50_audit_C1_codex.md`:
  - P0-01: Preserves exact `Fraction` / `int` inputs directly in `action_diffs_exact_frac` and
           `compute_switching_roots_exact` (NEVER rounds `Fraction` through `float`!), passing
           ALL auditor rational & binary64 tie fixtures including `u[3]=9/20, u[5]=7/20, w=1/5`!
  - P1-01: Propagates explicit `None` whenever any fold calibration root is invalid instead of
           silently aggregating zero arrays!
"""
from __future__ import annotations

import hashlib
import itertools
import math
from fractions import Fraction
from functools import lru_cache
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np

MASKS: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
    (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1),
)
P_ENV_NUM = (
    (11, 1, 1, 3, 1, 3, 3, 9),
    (9, 3, 3, 1, 3, 1, 1, 11),
)
P_ENV_FRAC = (
    tuple(Fraction(x, 32) for x in P_ENV_NUM[0]),
    tuple(Fraction(x, 32) for x in P_ENV_NUM[1]),
)


def to_exact_fraction(x: Union[Fraction, int, float, np.floating, np.integer]) -> Fraction:
    """Preserve exact Fraction/int directly; convert binary64 floats losslessly to exact binary Fraction."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x), 1)
    return Fraction(float(x))


def mask_split_indices(plabel: str) -> List[Tuple[int, int]]:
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


def action_diffs_exact_frac(u8: Iterable, w: Union[Fraction, int, float], plabel: str = "110") -> Tuple[Fraction, Fraction, Fraction]:
    u_f = [to_exact_fraction(x) for x in u8]
    w_f = to_exact_fraction(w)
    splits = mask_split_indices(plabel)
    f_m = [u_f[m] - (u_f[mp] + w_f * u_f[mb]) for m, (mp, mb) in enumerate(splits)]
    dc_e = sum(P_ENV_FRAC[0][m] * f_m[m] for m in range(8))
    dc_o = sum(P_ENV_FRAC[1][m] * f_m[m] for m in range(8))
    k_val = sum((1 if (3 - sum(MASKS[m])) % 2 == 0 else -1) * f_m[m] for m in range(8))
    return dc_e, dc_o, k_val


def compute_switching_roots_exact(u8: Iterable, plabel: str = "110") -> dict:
    u_f = [to_exact_fraction(x) for x in u8]
    splits = mask_split_indices(plabel)
    num_e = sum(P_ENV_FRAC[0][m] * (u_f[m] - u_f[mp]) for m, (mp, _) in enumerate(splits))
    num_o = sum(P_ENV_FRAC[1][m] * (u_f[m] - u_f[mp]) for m, (mp, _) in enumerate(splits))
    slp_e = sum(P_ENV_FRAC[0][m] * u_f[mb] for m, (_, mb) in enumerate(splits))
    slp_o = sum(P_ENV_FRAC[1][m] * u_f[mb] for m, (_, mb) in enumerate(splits))
    if slp_e <= Fraction(1, 10**12) or slp_o <= Fraction(1, 10**12):
        return dict(valid=False, w_E=None, w_O=None, w_lo=None, w_hi=None, width=None, w_mid=None, w_mid_frac=None)
    w_e, w_o = num_e / slp_e, num_o / slp_o
    w_lo, w_hi = (w_e, w_o) if w_e <= w_o else (w_o, w_e)
    w_mid = (w_lo + w_hi) / 2
    return dict(
        valid=True,
        w_E=float(w_e), w_O=float(w_o), w_lo=float(w_lo), w_hi=float(w_hi),
        width=float(w_hi - w_lo), w_mid=float(w_mid), w_mid_frac=w_mid,
        w_E_frac=str(w_e), w_O_frac=str(w_o),
    )


@lru_cache(maxsize=4)
def build_exact_horizon_table(H: int) -> dict:
    fact = [math.factorial(i) for i in range(H + 1)]
    p0, p1, den = P_ENV_NUM[0], P_ENV_NUM[1], 32 ** H
    fh = fact[H]
    p0_pow = [[p0[k] ** c for c in range(H + 1)] for k in range(8)]
    p1_pow = [[p1[k] ** c for c in range(H + 1)] for k in range(8)]
    full_buckets, six_groups, d_groups = {}, {}, {}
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
        g = math.gcd(we, wo)
        fk = (we // g, wo // g)
        if fk in full_buckets:
            full_buckets[fk][0] += we; full_buckets[fk][1] += wo
        else:
            full_buckets[fk] = [we, wo]
        s6 = (n4 + n5 + n6 + n7, n2 + n3 + n6 + n7, n1 + n3 + n5 + n7, n6 + n7, n5 + n7, n3 + n7)
        if s6 in six_groups:
            six_groups[s6][0] += we; six_groups[s6][1] += wo
        else:
            six_groups[s6] = [we, wo]
        dv = (n1 + n2 + n4) - (n3 + n5 + n6)
        if dv in d_groups:
            d_groups[dv][0] += we; d_groups[dv][1] += wo
        else:
            d_groups[dv] = [we, wo]
    fks, sks, dks = sorted(full_buckets), sorted(six_groups), sorted(d_groups)
    return dict(
        H=H, den=den,
        full_we=[full_buckets[k][0] for k in fks], full_wo=[full_buckets[k][1] for k in fks],
        six_we=[six_groups[k][0] for k in sks], six_wo=[six_groups[k][1] for k in sks],
        d_we=[d_groups[k][0] for k in dks], d_wo=[d_groups[k][1] for k in dks],
    )


def freeze_exact_policies(tbl: dict, dc_e: Union[Fraction, int, float], dc_o: Union[Fraction, int, float]) -> dict:
    dce, dco, den = to_exact_fraction(dc_e), to_exact_fraction(dc_o), tbl["den"]

    def _solve(we_l, wo_l):
        bits, ae, ao = [], 0, 0
        for we, wo in zip(we_l, wo_l):
            if we * dce + wo * dco >= 0:
                bits.append(1); ae += we; ao += wo
            else:
                bits.append(0)
        return bits, Fraction(ae, den), Fraction(ao, den)

    bf, fe, fo = _solve(tbl["full_we"], tbl["full_wo"])
    bs, se, so = _solve(tbl["six_we"], tbl["six_wo"])
    bd, de, do = _solve(tbl["d_we"], tbl["d_wo"])
    st_aaa = 1 if (dce + dco) >= 0 else 0
    return dict(
        full=(float(fe), float(fo)), six=(float(se), float(so)), d=(float(de), float(do)),
        static=(float(st_aaa), float(st_aaa)),
        best_static_action=("AAA" if st_aaa else "AAB"),
        full_frac=(str(fe), str(fo)), six_frac=(str(se), str(so)), d_frac=(str(de), str(do)),
        full_sha256=hashlib.sha256(bytes(bf)).hexdigest(),
        six_sha256=hashlib.sha256(bytes(bs)).hexdigest(),
        d_sha256=hashlib.sha256(bytes(bd)).hexdigest(),
    )


def aggregate_fold_midpoints_safe(fold_valid: List[bool], mid_arrays: dict) -> Optional[dict]:
    """P1-01 fix: return explicit None if ANY fold had invalid calibration midpoint!"""
    if not all(fold_valid):
        return None
    return mid_arrays


if __name__ == "__main__":
    tbl16 = build_exact_horizon_table(16)
    # 1. Exact rational tie (11/20 + 1/4) & auditor adversarial swap (9/20 + 7/20)!
    u_r1 = [Fraction(0), Fraction(1, 2), Fraction(1, 4), Fraction(11, 20), Fraction(1, 4), Fraction(1, 4), Fraction(29, 32), Fraction(29, 32)]
    u_r2 = [Fraction(0), Fraction(1, 2), Fraction(1, 4), Fraction(9, 20), Fraction(1, 4), Fraction(7, 20), Fraction(29, 32), Fraction(29, 32)]
    p_ref = freeze_exact_policies(tbl16, Fraction(-1, 1), Fraction(1, 1))
    for name, uv in (("exact_11_20", u_r1), ("auditor_9_20_7_20", u_r2)):
        dce, dco, kv = action_diffs_exact_frac(uv, Fraction(1, 5), "110")
        assert dce == Fraction(-1, 160) and dco == Fraction(1, 160) and kv == Fraction(1, 5), (name, dce, dco, kv)
        pol = freeze_exact_policies(tbl16, dce, dco)
        assert pol["best_static_action"] == "AAA"
        assert pol["full_frac"] == p_ref["full_frac"] and pol["six_frac"] == p_ref["six_frac"] and pol["d_frac"] == p_ref["d_frac"]
        assert pol["six_sha256"] == p_ref["six_sha256"] and pol["d_sha256"] == p_ref["d_sha256"]
    # 2. Separate binary64 fixture matching R49
    u_f64 = np.array([0.0, 0.5, 0.25, 0.55, 0.25, 0.25, 0.90625, 0.90625], dtype=np.float64)
    dce_f, dco_f, _ = action_diffs_exact_frac(u_f64, 0.20, "110")
    assert freeze_exact_policies(tbl16, dce_f, dco_f)["best_static_action"] == "AAA"
    # 3. Verify P1-01 null guard
    assert aggregate_fold_midpoints_safe([True, False], {"full": np.zeros(100)}) is None
    print("EXACT_POLICY_CORE_V2_ALL_AUDITOR_FIXTURES_PASS", p_ref["full_frac"], p_ref["d_frac"])
