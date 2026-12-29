#!/usr/bin/env python3
"""
R53-C1 v2 — Versioned Post-Audit Remediation (0.0 GPU-min, Pure CPU).

Preserves all original audited v1 artifacts (`run_r53_c1.py`, `r53_c1_*.csv`, `r53_c1_summary.json`)
100% UNMODIFIED as forensic evidence while fixing ALL P0 and P1 findings from
`rounds/R53/reviews/R53_audit_C1_codex.md`:
  - P0-01 & P0-02: Corrects exact centered-midpoint finite-horizon and Oracle expected-utility gain
    laws to `|K| * TV / 64` and `|K| / 64` (preserving `dO = -dE = K / 32`), adds exhaustive
    expected-utility gain assertions across all 231 valid cases x 37 settings + nonempty unit-utility
    counterexample (`u_0=0, u_m=1 => K=1, w_mid=1/8, G_Oracle=1/64`).
  - P1-01: Replaces floating-point cumulative LLR sliding-window tie decisions with 100% EXACT
    integer `(E = N3-N0, D = N1-N2)` window counts and exact integer likelihood ratio comparison
    `(11/9)^E * 3^D >= 1`, eliminating all 193 floating-point tie flips!
  - P1-02: Harmonizes validity tolerance with `exact_policy_core_v2.py` (`slp = u_aux / 2 > 1e-12`,
    i.e. `u_aux > 2e-12`), enforces `os.environ["CUDA_VISIBLE_DEVICES"] = ""`, and records exact
    iso-`u3` pair-symmetry discrepancy `|u_{mp} - 0.5*(u_{s1|mb} + u_{s2|mb})|` per receiver.
  - P1-03: Adds the auditor's Direct Environment-Information-Value Diagnostic (`U_Full - U_MargMatchedRandom`)
    and fold-calibrated `Full - Static(cal)` / `Full - BestFixedEval` counts across all 97 weights
    so QualityGate's nuanced behavior (0/97 vs BestFixedEval yet positive DINO info-value & 2-7/97 vs Static(cal))
    is completely quantified without overstatement.
  - P1-04: Evaluates exact `Six` TV across ALL integers `H in {1..16}` (confirming exact integer peak at `H = 9`, `0.575187`).
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

sys.path.insert(0, "<PRIVATE_CACHE>/py_overlay_r19")

import numpy as np

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT / "experiments/R50-C1_cross_arch_strong_fusion"))
import exact_policy_core_v2 as epc2

OUT_DIR = WT / "experiments/R53-C1_bifurcation_theory_horizon_synthesis/v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
R52_NPZ = WT / "experiments/R52-C1_unbounded_beta_score_forensics/r52_c1_beta_sweep_utilities.npz"

RECEIVERS = [
    "DINOv2-B_Frozen_FA",
    "DINOv2-B_QualityGate_3Way",
    "DINOv2-B_QualityGate_COILtoALOI",
    "DINOv2-B_LearnedAttn_3Way",
    "DINOv2-B_LearnedAttn_COILtoALOI",
    "VGGT-DINOv2-L_Frozen_FA",
    "VGGT-DINOv2-L_QualityGate_3Way",
    "VGGT-DINOv2-L_QualityGate_COILtoALOI",
    "VGGT-DINOv2-L_LearnedAttn_3Way",
    "VGGT-DINOv2-L_LearnedAttn_COILtoALOI",
]
HORIZONS_ALL = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64]
HORIZONS_SIX = list(range(1, 17))
HORIZONS_RX = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
BSC_EPSILONS = [0.0, 0.01, 0.05, 0.10, 0.20]
MARKOV_RHO_STAY = [0.99, 0.98, 0.95, 0.90, 0.80]
W_GRID = [round(0.02 + 0.005 * i, 4) for i in range(97)]
BOOT_SEED = 20261234
BOOT_DRAWS = 20000

PK_NUM = ((11, 3, 9, 9), (9, 9, 3, 11))
P_ENV_F64 = np.array(
    [[x / 32.0 for x in epc2.P_ENV_NUM[0]], [x / 32.0 for x in epc2.P_ENV_NUM[1]]],
    dtype=np.float64,
)
PK_F64 = np.array([[x / 32.0 for x in PK_NUM[0]], [x / 32.0 for x in PK_NUM[1]]], dtype=np.float64)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def npz_key(rx: str, suffix: str) -> str:
    return f"{rx.replace('-', '_')}__bcap5000__{suffix}"


def build_bootstrap_indices(n_obj: int = 100) -> np.ndarray:
    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, n_obj, size=(BOOT_DRAWS, n_obj), dtype=np.int32)


def boot_mean_ci(vals: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    m = float(np.mean(vals))
    bs = vals[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return m, float(lo), float(hi)


def pair_aligned_marginals_exact(u8, plabel: str = "110") -> dict:
    """
    Exact zero-symmetry-assumption pair-aligned marginals for arbitrary u in R^8 (with u[0]=0).
    Validity harmonized with `exact_policy_core_v2.py`: `slp = u_aux / 2 > 1e-12` (u_aux > 2e-12).
    """
    u = [epc2.to_exact_fraction(x) for x in u8]
    if u[0] != 0:
        raise ValueError(f"Normalized utility assumption u[0]==0 violated: u[0]={u[0]}")
    if plabel == "110":
        mb, s1, s2, pb = 1, 2, 4, 6
    elif plabel == "101":
        mb, s1, s2, pb = 2, 1, 4, 5
    elif plabel == "011":
        mb, s1, s2, pb = 4, 1, 2, 3
    else:
        raise ValueError(plabel)
    u_aux = u[mb]
    d2_a = u[s1 | mb] - u[s1]
    d2_b = u[s2 | mb] - u[s2]
    d2_bar = (d2_a + d2_b) / 2
    d3 = u[7] - u[pb]
    K = u_aux - 2 * d2_bar + d3
    # Pair-symmetry discrepancy relevant strictly to the iso-u3 corollary
    pair_sym_gap = abs(u[pb] - (u[s1 | mb] + u[s2 | mb]) / 2)
    slp = u_aux / 2
    if slp <= Fraction(1, 10**12):
        return dict(valid=False, u_aux=u_aux, d2_bar=d2_bar, d3=d3, K=K, pair_sym_gap=pair_sym_gap)
    w_E = (u_aux + 6 * d2_bar + 9 * d3) / (16 * u_aux)
    w_O = (3 * u_aux + 2 * d2_bar + 11 * d3) / (16 * u_aux)
    W_signed = K / (8 * u_aux)
    w_mid = (u_aux + 2 * d2_bar + 5 * d3) / (8 * u_aux)
    # P0-01 / P0-02 FIX: exact equal-prior centered-midpoint Oracle gain is |K| / 64!
    oracle_mid_gain = abs(K) / 64
    dW_duaux = (2 * d2_bar - d3) / (8 * u_aux * u_aux)
    dW_dd2 = Fraction(-1, 4) / u_aux
    dW_dd3 = Fraction(1, 8) / u_aux
    dwmid_duaux = -(2 * d2_bar + 5 * d3) / (8 * u_aux * u_aux)
    dwmid_dd2 = Fraction(1, 4) / u_aux
    dwmid_dd3 = Fraction(5, 8) / u_aux
    return dict(
        valid=True, u_aux=u_aux, d2_bar=d2_bar, d3=d3, K=K,
        pair_sym_gap=pair_sym_gap,
        oracle_mid_gain=oracle_mid_gain,
        w_E=w_E, w_O=w_O, W_signed=W_signed, W_abs=abs(W_signed), w_mid=w_mid,
        dW_duaux=dW_duaux, dW_dd2=dW_dd2, dW_dd3=dW_dd3,
        dwmid_duaux=dwmid_duaux, dwmid_dd2=dwmid_dd2, dwmid_dd3=dwmid_dd3,
    )


def build_weight_horizon_table_exact(H: int) -> dict:
    """Exact 4-category weight multinomial (N0, N1, N2, N3); lossless sufficient stat (N3-N0, N1-N2)."""
    fact = [math.factorial(i) for i in range(H + 1)]
    fh = fact[H]
    den = 32 ** H
    p0_pow = [[PK_NUM[0][k] ** c for c in range(H + 1)] for k in range(4)]
    p1_pow = [[PK_NUM[1][k] ** c for c in range(H + 1)] for k in range(4)]

    full_buckets, d_groups, e_groups = {}, {}, {}
    for n0 in range(H + 1):
        f0 = fact[n0]
        w0_e, w0_o = p0_pow[0][n0], p1_pow[0][n0]
        rem0 = H - n0
        for n1 in range(rem0 + 1):
            f01 = f0 * fact[n1]
            w01_e, w01_o = w0_e * p0_pow[1][n1], w0_o * p1_pow[1][n1]
            rem1 = rem0 - n1
            for n2 in range(rem1 + 1):
                n3 = rem1 - n2
                mult = fh // (f01 * fact[n2] * fact[n3])
                we = mult * w01_e * p0_pow[2][n2] * p0_pow[3][n3]
                wo = mult * w01_o * p1_pow[2][n2] * p1_pow[3][n3]
                fk = (n3 - n0, n1 - n2)
                if fk in full_buckets:
                    full_buckets[fk][0] += we; full_buckets[fk][1] += wo
                else:
                    full_buckets[fk] = [we, wo]
                dv = n1 - n2
                if dv in d_groups:
                    d_groups[dv][0] += we; d_groups[dv][1] += wo
                else:
                    d_groups[dv] = [we, wo]
                ev = n3 - n0
                if ev in e_groups:
                    e_groups[ev][0] += we; e_groups[ev][1] += wo
                else:
                    e_groups[ev] = [we, wo]

    fks, dks, eks = sorted(full_buckets), sorted(d_groups), sorted(e_groups)
    return dict(
        H=H, den=den,
        full_we=[full_buckets[k][0] for k in fks], full_wo=[full_buckets[k][1] for k in fks],
        d_we=[d_groups[k][0] for k in dks], d_wo=[d_groups[k][1] for k in dks],
        e_we=[e_groups[k][0] for k in eks], e_wo=[e_groups[k][1] for k in eks],
    )


def exact_tv_from_weights(we_list, wo_list, den: int) -> Fraction:
    return Fraction(sum(abs(we - wo) for we, wo in zip(we_list, wo_list)), 2 * den)


def prepare_sorted_exact_index(we_list, wo_list, den: int) -> dict:
    finite = []
    inf_we = 0
    inf_wo = 0
    for we, wo in zip(we_list, wo_list):
        if we == 0:
            inf_we += we; inf_wo += wo
        else:
            finite.append((Fraction(wo, we), we, wo))
    finite.sort(key=lambda t: t[0])
    ratios, m_we, m_wo = [], [], []
    for r, we, wo in finite:
        if ratios and ratios[-1] == r:
            m_we[-1] += we; m_wo[-1] += wo
        else:
            ratios.append(r); m_we.append(we); m_wo.append(wo)
    pref_we, pref_wo = [0], [0]
    for we, wo in zip(m_we, m_wo):
        pref_we.append(pref_we[-1] + we)
        pref_wo.append(pref_wo[-1] + wo)
    return dict(
        den=den, ratios=ratios, pref_we=pref_we, pref_wo=pref_wo,
        tot_fin_we=pref_we[-1], tot_fin_wo=pref_wo[-1],
        inf_we=inf_we, inf_wo=inf_wo,
    )


def solve_exact_rates_fast(idx_tbl: dict, dc_e: Fraction, dc_o: Fraction) -> tuple[Fraction, Fraction]:
    den = idx_tbl["den"]
    if dc_e >= 0 and dc_o >= 0:
        return Fraction(1, 1), Fraction(1, 1)
    if dc_e < 0 and dc_o < 0:
        return Fraction(0, 1), Fraction(0, 1)
    if dc_e == 0 and dc_o < 0:
        k = bisect.bisect_right(idx_tbl["ratios"], Fraction(0, 1))
        return Fraction(idx_tbl["pref_we"][k], den), Fraction(idx_tbl["pref_wo"][k], den)
    if dc_e < 0 and dc_o == 0:
        return Fraction(idx_tbl["inf_we"], den), Fraction(idx_tbl["inf_wo"], den)
    if dc_e < 0 and dc_o > 0:
        k = bisect.bisect_left(idx_tbl["ratios"], (-dc_e) / dc_o)
        return (
            Fraction((idx_tbl["tot_fin_we"] - idx_tbl["pref_we"][k]) + idx_tbl["inf_we"], den),
            Fraction((idx_tbl["tot_fin_wo"] - idx_tbl["pref_wo"][k]) + idx_tbl["inf_wo"], den),
        )
    k = bisect.bisect_right(idx_tbl["ratios"], dc_e / (-dc_o))
    return Fraction(idx_tbl["pref_we"][k], den), Fraction(idx_tbl["pref_wo"][k], den)


def solve_exact_rates_bruteforce(we_list, wo_list, den: int, dc_e: Fraction, dc_o: Fraction) -> tuple[Fraction, Fraction]:
    lcm_d = math.lcm(dc_e.denominator, dc_o.denominator)
    ce = dc_e.numerator * (lcm_d // dc_e.denominator)
    co = dc_o.numerator * (lcm_d // dc_o.denominator)
    ae = ao = 0
    for we, wo in zip(we_list, wo_list):
        if we * ce + wo * co >= 0:
            ae += we; ao += wo
    return Fraction(ae, den), Fraction(ao, den)


def exact_expected_utility_frac(u8, w_frac: Fraction, r_e: Fraction, r_o: Fraction, plabel: str = "110") -> Fraction:
    """Exact rational equal-prior expected utility for theorem assertions (P0-02)."""
    u_f = [epc2.to_exact_fraction(x) for x in u8]
    splits = epc2.mask_split_indices(plabel)
    aab_f = [u_f[mp] + w_frac * u_f[mb] for mp, mb in splits]
    u_aaa_e = sum(epc2.P_ENV_FRAC[0][m] * u_f[m] for m in range(8))
    u_aaa_o = sum(epc2.P_ENV_FRAC[1][m] * u_f[m] for m in range(8))
    u_aab_e = sum(epc2.P_ENV_FRAC[0][m] * aab_f[m] for m in range(8))
    u_aab_o = sum(epc2.P_ENV_FRAC[1][m] * aab_f[m] for m in range(8))
    return Fraction(1, 2) * (r_e * u_aaa_e + (1 - r_e) * u_aab_e) + Fraction(1, 2) * (r_o * u_aaa_o + (1 - r_o) * u_aab_o)


def eval_action_rates_on_objects(u_obj_8: np.ndarray, w_val: float, r_e: float, r_o: float, plabel: str = "110") -> np.ndarray:
    splits = epc2.mask_split_indices(plabel)
    aab = np.zeros_like(u_obj_8)
    for m, (mp, mb) in enumerate(splits):
        aab[:, m] = u_obj_8[:, mp] + w_val * u_obj_8[:, mb]
    u_aaa_e = u_obj_8 @ P_ENV_F64[0]
    u_aaa_o = u_obj_8 @ P_ENV_F64[1]
    u_aab_e = aab @ P_ENV_F64[0]
    u_aab_o = aab @ P_ENV_F64[1]
    return 0.5 * (r_e * u_aaa_e + (1.0 - r_e) * u_aab_e) + 0.5 * (r_o * u_aaa_o + (1.0 - r_o) * u_aab_o)


def exact_full_llr_ge_one(e_val: int, d_val: int) -> bool:
    """
    P1-01 FIX: Exact integer test for (11/9)^e_val * 3^d_val >= 1 (zero floating-point rounding!).
    Equivalent to:
      11^max(e,0) * 9^max(-e,0) * 3^max(d,0) >= 9^max(e,0) * 11^max(-e,0) * 3^max(-d,0)
    """
    lhs = (11 ** max(e_val, 0)) * (9 ** max(-e_val, 0)) * (3 ** max(d_val, 0))
    rhs = (9 ** max(e_val, 0)) * (11 ** max(-e_val, 0)) * (3 ** max(-d_val, 0))
    return lhs >= rhs


def simulate_causal_hmm_rates_exact_ties(rho_stay: float, n_steps: int = 200000, burn_in: int = 5000, seed: int = 5302) -> dict:
    """
    Causal 1D HMM posterior filtering + EXACT integer-tie sliding-window H=16 Full & D comparators.
    Uses exact precomputed boolean LUT over all (e, d) in [-16..16]^2 so ZERO floating-point tie flips occur!
    """
    rng = np.random.default_rng(seed)
    total = burn_in + n_steps
    env = np.empty(total, dtype=np.int8)
    s = int(rng.integers(0, 2))
    flips = rng.random(total) > rho_stay
    for t in range(total):
        if flips[t]:
            s ^= 1
        env[t] = s

    u = rng.random(total)
    cdf0 = np.cumsum(PK_F64[0])
    cdf1 = np.cumsum(PK_F64[1])
    k = np.empty(total, dtype=np.int8)
    m0 = (env == 0)
    k[m0] = np.searchsorted(cdf0, u[m0])
    k[~m0] = np.searchsorted(cdf1, u[~m0])

    p0, p1 = PK_F64[0], PK_F64[1]
    pi = 0.5
    act_hmm = np.empty(n_steps, dtype=np.int8)
    for t in range(total):
        if t >= burn_in:
            act_hmm[t - burn_in] = 1 if pi >= 0.5 else 0
        kt = k[t]
        num1 = pi * p1[kt]
        num0 = (1.0 - pi) * p0[kt]
        post1 = num1 / (num0 + num1)
        pi = post1 * rho_stay + (1.0 - post1) * (1.0 - rho_stay)

    # Exact integer prefix sums for E = N3 - N0 and D = N1 - N2
    e_step = np.where(k == 3, 1, np.where(k == 0, -1, 0)).astype(np.int64)
    d_step = np.where(k == 1, 1, np.where(k == 2, -1, 0)).astype(np.int64)
    cs_e = np.concatenate([[0], np.cumsum(e_step)])
    cs_d = np.concatenate([[0], np.cumsum(d_step)])
    win_e = cs_e[burn_in:total] - cs_e[burn_in - 16:total - 16]
    win_d = cs_d[burn_in:total] - cs_d[burn_in - 16:total - 16]

    # Precompute exact LUT over [-16..16] x [-16..16] (1089 entries)
    lut = np.zeros((33, 33), dtype=np.int8)
    for ev in range(-16, 17):
        for dv in range(-16, 17):
            lut[ev + 16, dv + 16] = 1 if exact_full_llr_ge_one(ev, dv) else 0
    act_wfull = lut[win_e + 16, win_d + 16]
    act_wd = (win_d >= 0).astype(np.int8)
    exact_zero_ties = int(np.sum((win_e == 0) & (win_d == 0)))
    assert int(np.sum((win_e == 0) & (win_d == 0) & (act_wfull != 1))) == 0, "Zero tie failed!"

    env_ev = env[burn_in:]
    def rates(act):
        e0 = (env_ev == 0)
        e1 = ~e0
        re = float(act[e0].mean())
        ro = float(act[e1].mean())
        return re, ro, ro - re

    h_re, h_ro, h_disc = rates(act_hmm)
    f_re, f_ro, f_disc = rates(act_wfull)
    d_re, d_ro, d_disc = rates(act_wd)
    return dict(
        rho_stay=rho_stay, seed=seed, n_steps=n_steps, burn_in=burn_in,
        exact_zero_ties=exact_zero_ties,
        hmm_r_e=h_re, hmm_r_o=h_ro, hmm_achieved_disc=h_disc,
        win16_full_r_e=f_re, win16_full_r_o=f_ro, win16_full_achieved_disc=f_disc,
        win16_d_r_e=d_re, win16_d_r_o=d_ro, win16_d_achieved_disc=d_disc,
    )


def main():
    t0 = time.perf_counter()
    assert R52_NPZ.exists(), f"Missing {R52_NPZ}"
    npz_sha = sha256_file(R52_NPZ)
    npz = np.load(R52_NPZ)
    boot_idx = build_bootstrap_indices(100)
    boot_sha = hashlib.sha256(boot_idx.tobytes()).hexdigest()

    # =========================================================================
    # PART 0: P0-02 MANDATORY COUNTEREXAMPLE & EXACT EXPECTED-GAIN LAW PROOF
    # Nonempty unit-utility counterexample: u_0 = 0, u_m = 1 for m=1..7
    # => K = 1, w_mid = 1/8, U_Static = 22/32, U_Oracle = 45/64, G_Oracle = 1/64 = |K|/64!
    # =========================================================================
    u_unit = [Fraction(0)] + [Fraction(1)] * 7
    th_unit = pair_aligned_marginals_exact(u_unit, "110")
    assert th_unit["K"] == Fraction(1, 1) and th_unit["w_mid"] == Fraction(1, 8)
    assert th_unit["oracle_mid_gain"] == Fraction(1, 64)
    u_st_unit = exact_expected_utility_frac(u_unit, Fraction(1, 8), Fraction(0), Fraction(0), "110")
    u_ora_unit = exact_expected_utility_frac(u_unit, Fraction(1, 8), Fraction(0), Fraction(1), "110")
    assert u_st_unit == Fraction(22, 32) and u_ora_unit == Fraction(45, 64)
    assert (u_ora_unit - u_st_unit) == Fraction(1, 64)

    # Harmonized validity tolerance check (auditor boundary u_aux = 1.5e-12 -> invalid in BOTH!)
    u_tiny = [0.0, 1.5e-12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert pair_aligned_marginals_exact(u_tiny, "110")["valid"] is False
    assert epc2.compute_switching_roots_exact(u_tiny, "110")["valid"] is False

    # =========================================================================
    # PART 1: BUILD EXACT CHANNEL TV TABLES (H=1..16 ALL INTEGERS + 24, 32, 48, 64)
    # =========================================================================
    horizon_tables_wt = {}
    horizon_tables_six = {}
    tv_rows = []
    exact_tv_map = {}

    for H in HORIZONS_ALL:
        tw = build_weight_horizon_table_exact(H)
        horizon_tables_wt[H] = tw
        tv_full = exact_tv_from_weights(tw["full_we"], tw["full_wo"], tw["den"])
        tv_d = exact_tv_from_weights(tw["d_we"], tw["d_wo"], tw["den"])
        tv_e = exact_tv_from_weights(tw["e_we"], tw["e_wo"], tw["den"])
        exact_tv_map[(H, "Full")] = tv_full
        exact_tv_map[(H, "D")] = tv_d
        exact_tv_map[(H, "E")] = tv_e

        tv_six_f = None
        if H in HORIZONS_SIX:
            ts = epc2.build_exact_horizon_table(H)
            horizon_tables_six[H] = ts
            assert tv_full == exact_tv_from_weights(ts["full_we"], ts["full_wo"], ts["den"])
            assert tv_d == exact_tv_from_weights(ts["d_we"], ts["d_wo"], ts["den"])
            tv_six = exact_tv_from_weights(ts["six_we"], ts["six_wo"], ts["den"])
            exact_tv_map[(H, "Six")] = tv_six
            tv_six_f = float(tv_six)

        tv_rows.append(dict(
            H=H,
            n_full_states=len(tw["full_we"]),
            n_d_states=len(tw["d_we"]),
            n_e_states=len(tw["e_we"]),
            d_bits=math.ceil(math.log2(2 * H + 1)),
            full_bits=math.ceil(math.log2(len(tw["full_we"]))),
            tv_full=float(tv_full),
            tv_d=float(tv_d),
            tv_e=float(tv_e),
            tv_six=tv_six_f,
            d_over_full=float(tv_d / tv_full),
            e_over_full=float(tv_e / tv_full),
            six_over_full=(float(tv_six / tv_full) if tv_six_f is not None else None),
            tv_full_minus_six=(float(tv_full - tv_six) if tv_six_f is not None else None),
            tv_d_minus_six=(float(tv_d - tv_six) if tv_six_f is not None else None),
        ))

    six_peak_row = max((r for r in tv_rows if r["tv_six"] is not None), key=lambda r: r["tv_six"])
    print(f"[Part 1] Exact TV built for {len(HORIZONS_ALL)} horizons; exact Six peak over H=1..16 at H={six_peak_row['H']} ({six_peak_row['tv_six']:.9f})")

    # =========================================================================
    # PART 2: EXHAUSTIVE EXACT THEOREM + EXPECTED-GAIN IDENTITY VERIFICATION
    # Verifies ALL 231 valid cases x 37 (H, stat) settings = 8,547 EXACT Fraction matches!
    # =========================================================================
    theorem_checks = 0
    theorem_valid = 0
    theorem_invalid = 0
    theorem_exact_matches = 0
    gain_law_checks = 0
    max_float_diff = 0.0
    receiver_geometry_rows = []

    # Pre-index exact sorted tables for fast exact rational checks across 37 settings
    gain_check_settings = [("Oracle", 0, None)]
    for H in HORIZONS_RX:
        tw = horizon_tables_wt[H]
        gain_check_settings.append((f"Full_H{H}", H, prepare_sorted_exact_index(tw["full_we"], tw["full_wo"], tw["den"])))
        gain_check_settings.append((f"D_H{H}", H, prepare_sorted_exact_index(tw["d_we"], tw["d_wo"], tw["den"])))
        gain_check_settings.append((f"E_H{H}", H, prepare_sorted_exact_index(tw["e_we"], tw["e_wo"], tw["den"])))
    for H in (1, 2, 4, 8, 12, 16):
        ts = horizon_tables_six[H]
        gain_check_settings.append((f"Six_H{H}", H, prepare_sorted_exact_index(ts["six_we"], ts["six_wo"], ts["den"])))
    assert len(gain_check_settings) == 37

    for rx in RECEIVERS:
        u_eval = np.asarray(npz[npz_key(rx, "u_eval_obj_8")], dtype=np.float64)
        u_cal = np.asarray(npz[npz_key(rx, "u_cal_folds_8")], dtype=np.float64)
        for plabel in ("110", "101", "011"):
            for fi in range(4):
                sl = slice(fi * 25, (fi + 1) * 25)
                for split_name, uvec in (("cal", u_cal[fi]), ("eval", u_eval[sl].mean(axis=0))):
                    theorem_checks += 1
                    th = pair_aligned_marginals_exact(uvec, plabel)
                    ref = epc2.compute_switching_roots_exact(uvec, plabel)
                    assert th["valid"] == ref["valid"]
                    if not th["valid"]:
                        theorem_invalid += 1
                        continue
                    theorem_valid += 1
                    assert str(th["w_E"]) == ref["w_E_frac"]
                    assert str(th["w_O"]) == ref["w_O_frac"]
                    assert th["w_mid"] == ref["w_mid_frac"]
                    dce, dco, kv = epc2.action_diffs_exact_frac(uvec, th["w_mid"], plabel)
                    assert kv == th["K"] and dco == kv / 32 and dce == -kv / 32
                    # Exhaustively verify G_S*(H) == |K| * TV_S(H) / 64 across all 37 settings!
                    u_st_f = exact_expected_utility_frac(uvec, th["w_mid"], Fraction(0), Fraction(0), plabel)
                    u_st_aaa = exact_expected_utility_frac(uvec, th["w_mid"], Fraction(1), Fraction(1), plabel)
                    assert u_st_f == u_st_aaa
                    for sname, sh, itbl in gain_check_settings:
                        if sname == "Oracle":
                            re_f = Fraction(1) if dce >= 0 else Fraction(0)
                            ro_f = Fraction(1) if dco >= 0 else Fraction(0)
                            tv_f = Fraction(1)
                        else:
                            re_f, ro_f = solve_exact_rates_fast(itbl, dce, dco)
                            stat_kind = sname.split("_")[0]
                            tv_f = exact_tv_map[(sh, stat_kind)]
                        u_pol_f = exact_expected_utility_frac(uvec, th["w_mid"], re_f, ro_f, plabel)
                        assert (u_pol_f - u_st_f) == abs(kv) * tv_f / 64, f"Gain law failed {rx} {plabel} {sname}"
                        gain_law_checks += 1
                    theorem_exact_matches += 1
                    max_float_diff = max(max_float_diff, abs(float(th["W_abs"]) - ref["width"]), abs(float(th["w_mid"]) - ref["w_mid"]))

        u_mean = u_eval.mean(axis=0)
        th110 = pair_aligned_marginals_exact(u_mean, "110")
        th110_cal = pair_aligned_marginals_exact(u_cal.mean(axis=0), "110")
        receiver_geometry_rows.append(dict(
            receiver=rx,
            u_aux=float(th110["u_aux"]),
            d2_bar=float(th110["d2_bar"]),
            d3=float(th110["d3"]),
            u3=float(u_mean[7]),
            pair_sym_gap_nat=float(th110["pair_sym_gap"]),
            K=float(th110["K"]),
            oracle_mid_gain_nat=float(th110["oracle_mid_gain"]),
            w_E=float(th110["w_E"]),
            w_O=float(th110["w_O"]),
            eval_width=float(th110["W_abs"]),
            eval_w_mid=float(th110["w_mid"]),
            cal_w_mid_pooled=float(th110_cal["w_mid"]),
            dW_duaux=float(th110["dW_duaux"]),
            dW_dd2=float(th110["dW_dd2"]),
            dW_dd3=float(th110["dW_dd3"]),
            dwmid_duaux=float(th110["dwmid_duaux"]),
            dwmid_dd2=float(th110["dwmid_dd2"]),
            dwmid_dd3=float(th110["dwmid_dd3"]),
        ))
    print(f"[Part 2] Theorem + Gain Law verified: {theorem_exact_matches}/{theorem_valid} geometry & {gain_law_checks}/8547 exact Fraction gain identities (max_float_diff={max_float_diff:.3e})")

    # =========================================================================
    # PART 3: OUT-OF-FOLD HORIZON SYNTHESIS + DIRECT INFO-VALUE DIAGNOSTIC (P1-03)
    # =========================================================================
    horizon_rx_rows = []
    obj_gains_by_rx_h = {}
    info_value_rows = []

    for rx in RECEIVERS:
        u_eval = np.asarray(npz[npz_key(rx, "u_eval_obj_8")], dtype=np.float64)
        u_cal = np.asarray(npz[npz_key(rx, "u_cal_folds_8")], dtype=np.float64)
        fold_wmid, fold_dc = [], []
        for fi in range(4):
            rt = epc2.compute_switching_roots_exact(u_cal[fi], "110")
            assert rt["valid"]
            wf = rt["w_mid_frac"]
            dce, dco, _ = epc2.action_diffs_exact_frac(u_cal[fi], wf, "110")
            fold_wmid.append(float(wf))
            fold_dc.append((dce, dco))

        u_st_obj = np.zeros(100); u_aaa_obj = np.zeros(100); u_aab_obj = np.zeros(100); u_ora_obj = np.zeros(100)
        for fi in range(4):
            sl = slice(fi * 25, (fi + 1) * 25)
            wf = fold_wmid[fi]; dce, dco = fold_dc[fi]
            st_bit = 1.0 if (dce + dco) >= 0 else 0.0
            ora_re = 1.0 if dce >= 0 else 0.0; ora_ro = 1.0 if dco >= 0 else 0.0
            u_st_obj[sl] = eval_action_rates_on_objects(u_eval[sl], wf, st_bit, st_bit, "110")
            u_aaa_obj[sl] = eval_action_rates_on_objects(u_eval[sl], wf, 1.0, 1.0, "110")
            u_aab_obj[sl] = eval_action_rates_on_objects(u_eval[sl], wf, 0.0, 0.0, "110")
            u_ora_obj[sl] = eval_action_rates_on_objects(u_eval[sl], wf, ora_re, ora_ro, "110")

        best_ev_obj = u_aaa_obj if u_aaa_obj.mean() >= u_aab_obj.mean() else u_aab_obj
        ora_fs_obj = u_ora_obj - u_st_obj
        ora_fbe_obj = u_ora_obj - best_ev_obj
        obj_gains_by_rx_h[(rx, "Oracle")] = dict(full_st=ora_fs_obj, full_be=ora_fbe_obj)

        for H in HORIZONS_RX:
            tw = horizon_tables_wt[H]
            ts = horizon_tables_six.get(H)
            u_full = np.zeros(100); u_d = np.zeros(100); u_e = np.zeros(100)
            u_marg_rand = np.zeros(100)
            u_six = np.zeros(100) if ts is not None else None

            for fi in range(4):
                sl = slice(fi * 25, (fi + 1) * 25)
                wf = fold_wmid[fi]; dce, dco = fold_dc[fi]
                fe, fo = solve_exact_rates_bruteforce(tw["full_we"], tw["full_wo"], tw["den"], dce, dco)
                de, do = solve_exact_rates_bruteforce(tw["d_we"], tw["d_wo"], tw["den"], dce, dco)
                ee, eo = solve_exact_rates_bruteforce(tw["e_we"], tw["e_wo"], tw["den"], dce, dco)
                fe_f, fo_f = float(fe), float(fo)
                p_marg = 0.5 * (fe_f + fo_f)
                u_full[sl] = eval_action_rates_on_objects(u_eval[sl], wf, fe_f, fo_f, "110")
                u_marg_rand[sl] = eval_action_rates_on_objects(u_eval[sl], wf, p_marg, p_marg, "110")
                u_d[sl] = eval_action_rates_on_objects(u_eval[sl], wf, float(de), float(do), "110")
                u_e[sl] = eval_action_rates_on_objects(u_eval[sl], wf, float(ee), float(eo), "110")
                if ts is not None:
                    se, so = solve_exact_rates_bruteforce(ts["six_we"], ts["six_wo"], ts["den"], dce, dco)
                    u_six[sl] = eval_action_rates_on_objects(u_eval[sl], wf, float(se), float(so), "110")

            fs_obj = u_full - u_st_obj; fbe_obj = u_full - best_ev_obj
            ds_obj = u_d - u_st_obj; es_obj = u_e - u_st_obj
            info_obj = u_full - u_marg_rand

            fs_m, fs_lo, fs_hi = boot_mean_ci(fs_obj, boot_idx)
            fbe_m, fbe_lo, fbe_hi = boot_mean_ci(fbe_obj, boot_idx)
            ds_m, ds_lo, ds_hi = boot_mean_ci(ds_obj, boot_idx)
            es_m, _, _ = boot_mean_ci(es_obj, boot_idx)
            im, ilo, ihi = boot_mean_ci(info_obj, boot_idx)

            if H == 16:
                info_value_rows.append(dict(
                    receiver=rx, H=16,
                    h16_info_gain_nat=im, info_ci_lo=ilo, info_ci_hi=ihi, info_pos_ci=int(ilo > 0),
                    cal_wmid_pop_sd=float(np.std(fold_wmid, ddof=0)),
                ))

            if u_six is not None:
                f6_obj = u_full - u_six; d6_obj = u_d - u_six
                f6_m, f6_lo, f6_hi = boot_mean_ci(f6_obj, boot_idx)
                d6_m, d6_lo, d6_hi = boot_mean_ci(d6_obj, boot_idx)
            else:
                f6_obj = d6_obj = None
                f6_m = f6_lo = f6_hi = d6_m = d6_lo = d6_hi = None

            d_bits = math.ceil(math.log2(2 * H + 1))
            full_bits = math.ceil(math.log2(len(tw["full_we"])))
            obj_gains_by_rx_h[(rx, H)] = dict(full_st=fs_obj, full_be=fbe_obj, d_st=ds_obj, f6=f6_obj, d6=d6_obj)

            horizon_rx_rows.append(dict(
                receiver=rx, H=H,
                full_minus_static=fs_m, fs_ci_lo=fs_lo, fs_ci_hi=fs_hi, fs_pos_ci=int(fs_lo > 0),
                full_minus_best_ev=fbe_m, fbe_ci_lo=fbe_lo, fbe_ci_hi=fbe_hi, fbe_pos_ci=int(fbe_lo > 0),
                full_minus_marg_rand=im, info_ci_lo=ilo, info_ci_hi=ihi, info_pos_ci=int(ilo > 0),
                d_minus_static=ds_m, ds_ci_lo=ds_lo, ds_ci_hi=ds_hi,
                e_minus_static=es_m,
                full_minus_six=f6_m, f6_ci_lo=f6_lo, f6_ci_hi=f6_hi,
                d_minus_six=d6_m, d6_ci_lo=d6_lo, d6_ci_hi=d6_hi,
                d_retention_over_full=(ds_m / fs_m if abs(fs_m) > 1e-12 else None),
                c_fb_1bit_action_mnat_per_bit=fs_m * 1000.0,
                c_fb_1bit_ci_lo=fs_lo * 1000.0,
                c_fb_d_raw_mnat_per_bit=(ds_m * 1000.0 / d_bits),
                c_fb_full_raw_mnat_per_bit=(fs_m * 1000.0 / full_bits),
            ))

        om, olo, ohi = boot_mean_ci(ora_fs_obj, boot_idx)
        obm, oblo, obhi = boot_mean_ci(ora_fbe_obj, boot_idx)
        horizon_rx_rows.append(dict(
            receiver=rx, H=999999,
            full_minus_static=om, fs_ci_lo=olo, fs_ci_hi=ohi, fs_pos_ci=int(olo > 0),
            full_minus_best_ev=obm, fbe_ci_lo=oblo, fbe_ci_hi=obhi, fbe_pos_ci=int(oblo > 0),
            full_minus_marg_rand=None, info_ci_lo=None, info_ci_hi=None, info_pos_ci=None,
            d_minus_static=om, ds_ci_lo=olo, ds_ci_hi=ohi, e_minus_static=om,
            full_minus_six=None, f6_ci_lo=None, f6_ci_hi=None, d_minus_six=None, d6_ci_lo=None, d6_ci_hi=None,
            d_retention_over_full=1.0,
            c_fb_1bit_action_mnat_per_bit=om * 1000.0, c_fb_1bit_ci_lo=olo * 1000.0,
            c_fb_d_raw_mnat_per_bit=None, c_fb_full_raw_mnat_per_bit=None,
        ))

    paired_horizon_rows = []
    contrast_specs = [
        ("VGGT-DINOv2-L", "VGGT-DINOv2-L_LearnedAttn_COILtoALOI", "VGGT-DINOv2-L_QualityGate_COILtoALOI", "LA_COIL - QG_COIL"),
        ("VGGT-DINOv2-L", "VGGT-DINOv2-L_LearnedAttn_COILtoALOI", "VGGT-DINOv2-L_Frozen_FA", "LA_COIL - FA"),
        ("VGGT-DINOv2-L", "VGGT-DINOv2-L_LearnedAttn_3Way", "VGGT-DINOv2-L_QualityGate_3Way", "LA_3Way - QG_3Way"),
        ("DINOv2-B", "DINOv2-B_LearnedAttn_COILtoALOI", "DINOv2-B_QualityGate_COILtoALOI", "LA_COIL - QG_COIL"),
        ("DINOv2-B", "DINOv2-B_LearnedAttn_COILtoALOI", "DINOv2-B_Frozen_FA", "LA_COIL - FA"),
    ]
    for bb, rxA, rxB, label in contrast_specs:
        for H in [4, 8, 16, 32, 64, "Oracle"]:
            gA, gB = obj_gains_by_rx_h[(rxA, H)], obj_gains_by_rx_h[(rxB, H)]
            dm, dlo, dhi = boot_mean_ci(gA["full_st"] - gB["full_st"], boot_idx)
            bm, blo, bhi = boot_mean_ci(gA["full_be"] - gB["full_be"], boot_idx)
            f6m = f6lo = f6hi = None
            if gA.get("f6") is not None and gB.get("f6") is not None:
                f6m, f6lo, f6hi = boot_mean_ci(gA["f6"] - gB["f6"], boot_idx)
            paired_horizon_rows.append(dict(
                backbone=bb, contrast=label, H=(999999 if H == "Oracle" else H),
                d_full_st=dm, d_full_st_lo=dlo, d_full_st_hi=dhi, d_full_st_pos=int(dlo > 0),
                d_full_be=bm, d_full_be_lo=blo, d_full_be_hi=bhi, d_full_be_pos=int(blo > 0),
                d_full_six=f6m, d_full_six_lo=f6lo, d_full_six_hi=f6hi,
                d_full_six_pos=(int(f6lo > 0) if f6lo is not None else None),
            ))

    # =========================================================================
    # PART 4: NOISY 1-BIT BSC DECISION FEEDBACK & EXACT-TIE MARKOV HMM (P1-01)
    # =========================================================================
    bsc_rows = []
    tw16 = horizon_tables_wt[16]
    for rx in RECEIVERS:
        u_eval = np.asarray(npz[npz_key(rx, "u_eval_obj_8")], dtype=np.float64)
        u_cal = np.asarray(npz[npz_key(rx, "u_cal_folds_8")], dtype=np.float64)
        fold_info = []
        for fi in range(4):
            rt = epc2.compute_switching_roots_exact(u_cal[fi], "110")
            wf = rt["w_mid_frac"]
            dce, dco, _ = epc2.action_diffs_exact_frac(u_cal[fi], wf, "110")
            fe, fo = solve_exact_rates_bruteforce(tw16["full_we"], tw16["full_wo"], tw16["den"], dce, dco)
            de, do = solve_exact_rates_bruteforce(tw16["d_we"], tw16["d_wo"], tw16["den"], dce, dco)
            st_bit = 1.0 if (dce + dco) >= 0 else 0.0
            fold_info.append((float(wf), float(fe), float(fo), float(de), float(do), st_bit))
        for eps in BSC_EPSILONS:
            u_fb = np.zeros(100); u_db = np.zeros(100); u_st = np.zeros(100)
            for fi, (wf, fe, fo, de, do, st_bit) in enumerate(fold_info):
                sl = slice(fi * 25, (fi + 1) * 25)
                u_fb[sl] = eval_action_rates_on_objects(u_eval[sl], wf, (1-eps)*fe + eps*(1-fe), (1-eps)*fo + eps*(1-fo), "110")
                u_db[sl] = eval_action_rates_on_objects(u_eval[sl], wf, (1-eps)*de + eps*(1-de), (1-eps)*do + eps*(1-do), "110")
                u_st[sl] = eval_action_rates_on_objects(u_eval[sl], wf, st_bit, st_bit, "110")
            fm, flo, fhi = boot_mean_ci(u_fb - u_st, boot_idx)
            dm, dlo, dhi = boot_mean_ci(u_db - u_st, boot_idx)
            bsc_rows.append(dict(
                receiver=rx, H=16, bsc_eps=eps,
                full_bsc_minus_static=fm, full_bsc_lo=flo, full_bsc_hi=fhi, full_bsc_pos=int(flo > 0),
                d_bsc_minus_static=dm, d_bsc_lo=dlo, d_bsc_hi=dhi,
            ))

    # P1-01 FIX: Exact-integer-tie Markov trajectories (seeds 5302..5306 matching the 5 stochastic rhos!)
    hmm_channel_stats = [
        simulate_causal_hmm_rates_exact_ties(rho, n_steps=200000, burn_in=5000, seed=5302 + i)
        for i, rho in enumerate(MARKOV_RHO_STAY)
    ]
    markov_rx_rows = []
    key_rxs = [
        "DINOv2-B_Frozen_FA", "DINOv2-B_QualityGate_COILtoALOI", "DINOv2-B_LearnedAttn_COILtoALOI",
        "VGGT-DINOv2-L_Frozen_FA", "VGGT-DINOv2-L_QualityGate_COILtoALOI", "VGGT-DINOv2-L_LearnedAttn_COILtoALOI",
    ]
    for rx in key_rxs:
        u_eval = np.asarray(npz[npz_key(rx, "u_eval_obj_8")], dtype=np.float64)
        u_cal = np.asarray(npz[npz_key(rx, "u_cal_folds_8")], dtype=np.float64)
        fold_wf = []
        for fi in range(4):
            rt = epc2.compute_switching_roots_exact(u_cal[fi], "110")
            dce, dco, _ = epc2.action_diffs_exact_frac(u_cal[fi], rt["w_mid_frac"], "110")
            orient = 1 if dco >= dce else -1
            st_bit = 1.0 if (dce + dco) >= 0 else 0.0
            fold_wf.append((float(rt["w_mid_frac"]), orient, st_bit))
        for hs in hmm_channel_stats:
            u_hmm = np.zeros(100); u_wf16 = np.zeros(100); u_wd16 = np.zeros(100); u_st = np.zeros(100)
            for fi, (wf, orient, st_bit) in enumerate(fold_wf):
                sl = slice(fi * 25, (fi + 1) * 25)
                if orient == 1:
                    hre, hro = hs["hmm_r_e"], hs["hmm_r_o"]
                    fre, fro = hs["win16_full_r_e"], hs["win16_full_r_o"]
                    dre, dro = hs["win16_d_r_e"], hs["win16_d_r_o"]
                else:
                    hre, hro = 1.0 - hs["hmm_r_e"], 1.0 - hs["hmm_r_o"]
                    fre, fro = 1.0 - hs["win16_full_r_e"], 1.0 - hs["win16_full_r_o"]
                    dre, dro = 1.0 - hs["win16_d_r_e"], 1.0 - hs["win16_d_r_o"]
                u_hmm[sl] = eval_action_rates_on_objects(u_eval[sl], wf, hre, hro, "110")
                u_wf16[sl] = eval_action_rates_on_objects(u_eval[sl], wf, fre, fro, "110")
                u_wd16[sl] = eval_action_rates_on_objects(u_eval[sl], wf, dre, dro, "110")
                u_st[sl] = eval_action_rates_on_objects(u_eval[sl], wf, st_bit, st_bit, "110")
            hm, hlo, hhi = boot_mean_ci(u_hmm - u_st, boot_idx)
            fm, flo, fhi = boot_mean_ci(u_wf16 - u_st, boot_idx)
            dm, dlo, dhi = boot_mean_ci(u_wd16 - u_st, boot_idx)
            markov_rx_rows.append(dict(
                receiver=rx, rho_stay=hs["rho_stay"],
                hmm_minus_static=hm, hmm_lo=hlo, hmm_hi=hhi, hmm_pos=int(hlo > 0),
                win16_full_minus_static=fm, win16_full_lo=flo, win16_full_hi=fhi,
                win16_d_minus_static=dm, win16_d_lo=dlo, win16_d_hi=dhi,
            ))

    # =========================================================================
    # PART 5: FULL OPERATING-WEIGHT PHASE DIAGRAM (97 POINTS, H=16)
    # Records BOTH Full-BestFixedEval AND fold-calibrated Full-Static(cal) AND D-Six runs!
    # =========================================================================
    ts16 = horizon_tables_six[16]
    idx16_full = prepare_sorted_exact_index(ts16["full_we"], ts16["full_wo"], ts16["den"])
    idx16_d = prepare_sorted_exact_index(ts16["d_we"], ts16["d_wo"], ts16["den"])
    idx16_six = prepare_sorted_exact_index(ts16["six_we"], ts16["six_wo"], ts16["den"])
    w_sweep_rows = []
    w_band_summary = {}

    def contiguous_runs(ws_list):
        if not ws_list:
            return []
        runs = []
        s = prev = ws_list[0]
        for wv in ws_list[1:]:
            if round(wv - prev, 4) <= 0.0051:
                prev = wv
            else:
                runs.append([s, prev])
                s = prev = wv
        runs.append([s, prev])
        return runs

    for rx in RECEIVERS:
        u_eval = np.asarray(npz[npz_key(rx, "u_eval_obj_8")], dtype=np.float64)
        u_cal = np.asarray(npz[npz_key(rx, "u_cal_folds_8")], dtype=np.float64)
        pos_fbe_ws, pos_fs_ws, pos_d6_ws = [], [], []
        best_fbe_row = None

        for w_val in W_GRID:
            w_frac = Fraction(str(w_val))
            u_full = np.zeros(100); u_d = np.zeros(100); u_six = np.zeros(100)
            u_st = np.zeros(100); u_aaa = np.zeros(100); u_aab = np.zeros(100)
            for fi in range(4):
                sl = slice(fi * 25, (fi + 1) * 25)
                dce, dco, _ = epc2.action_diffs_exact_frac(u_cal[fi], w_frac, "110")
                fe, fo = solve_exact_rates_fast(idx16_full, dce, dco)
                de, do = solve_exact_rates_fast(idx16_d, dce, dco)
                se, so = solve_exact_rates_fast(idx16_six, dce, dco)
                st_bit = 1.0 if (dce + dco) >= 0 else 0.0
                u_full[sl] = eval_action_rates_on_objects(u_eval[sl], w_val, float(fe), float(fo), "110")
                u_d[sl] = eval_action_rates_on_objects(u_eval[sl], w_val, float(de), float(do), "110")
                u_six[sl] = eval_action_rates_on_objects(u_eval[sl], w_val, float(se), float(so), "110")
                u_st[sl] = eval_action_rates_on_objects(u_eval[sl], w_val, st_bit, st_bit, "110")
                u_aaa[sl] = eval_action_rates_on_objects(u_eval[sl], w_val, 1.0, 1.0, "110")
                u_aab[sl] = eval_action_rates_on_objects(u_eval[sl], w_val, 0.0, 0.0, "110")

            best_ev = u_aaa if u_aaa.mean() >= u_aab.mean() else u_aab
            fbe_m, fbe_lo, fbe_hi = boot_mean_ci(u_full - best_ev, boot_idx)
            f6_m, f6_lo, f6_hi = boot_mean_ci(u_full - u_six, boot_idx)
            d6_m, d6_lo, d6_hi = boot_mean_ci(u_d - u_six, boot_idx)
            fs_m, fs_lo, fs_hi = boot_mean_ci(u_full - u_st, boot_idx)

            row = dict(
                receiver=rx, w=w_val,
                full_minus_static=fs_m, fs_lo=fs_lo, fs_hi=fs_hi, fs_pos=int(fs_lo > 0),
                full_minus_best_ev=fbe_m, fbe_lo=fbe_lo, fbe_hi=fbe_hi, fbe_pos=int(fbe_lo > 0),
                full_minus_six=f6_m, f6_lo=f6_lo, f6_hi=f6_hi, f6_pos=int(f6_lo > 0),
                d_minus_six=d6_m, d6_lo=d6_lo, d6_hi=d6_hi, d6_pos=int(d6_lo > 0),
            )
            w_sweep_rows.append(row)
            if fbe_lo > 0: pos_fbe_ws.append(w_val)
            if fs_lo > 0: pos_fs_ws.append(w_val)
            if d6_lo > 0: pos_d6_ws.append(w_val)
            if best_fbe_row is None or fbe_m > best_fbe_row["full_minus_best_ev"]:
                best_fbe_row = row

        w_band_summary[rx] = dict(
            n_w_fbe_pos_ci=len(pos_fbe_ws),
            w_fbe_pos_runs=contiguous_runs(pos_fbe_ws),
            n_w_fs_pos_ci=len(pos_fs_ws),
            w_fs_pos_runs=contiguous_runs(pos_fs_ws),
            n_w_d6_pos_ci=len(pos_d6_ws),
            w_d6_pos_runs=contiguous_runs(pos_d6_ws),
            peak_w=best_fbe_row["w"],
            peak_fbe_nat=best_fbe_row["full_minus_best_ev"],
            peak_fbe_ci=[best_fbe_row["fbe_lo"], best_fbe_row["fbe_hi"]],
        )

    def write_csv(path: Path, rows: list[dict]):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT_DIR / "r53_c1_v2_theorem_geometry.csv", receiver_geometry_rows)
    write_csv(OUT_DIR / "r53_c1_v2_exact_tv_horizons.csv", tv_rows)
    write_csv(OUT_DIR / "r53_c1_v2_horizon_rx_synthesis.csv", horizon_rx_rows)
    write_csv(OUT_DIR / "r53_c1_v2_paired_horizon_contrasts.csv", paired_horizon_rows)
    write_csv(OUT_DIR / "r53_c1_v2_bsc_feedback.csv", bsc_rows)
    write_csv(OUT_DIR / "r53_c1_v2_markov_hmm.csv", markov_rx_rows)
    write_csv(OUT_DIR / "r53_c1_v2_w_phase_diagram.csv", w_sweep_rows)
    write_csv(OUT_DIR / "r53_c1_v2_info_value_diagnostic.csv", info_value_rows)

    elapsed = time.perf_counter() - t0
    summary = dict(
        experiment="R53-C1_v2_remediated",
        status="COMPLETED",
        gpu_minutes=0.0,
        wall_seconds=round(elapsed, 3),
        input_npz_sha256=npz_sha,
        boot_seed=BOOT_SEED,
        boot_draws=BOOT_DRAWS,
        boot_indices_sha256=boot_sha,
        unit_counterexample_verified=dict(K="1", w_mid="1/8", U_static="11/16", U_oracle="45/64", G_oracle="1/64"),
        theorem_verification=dict(
            total_checks=theorem_checks, valid_checks=theorem_valid, invalid_checks=theorem_invalid,
            exact_fraction_matches=theorem_exact_matches, gain_law_exact_matches=gain_law_checks,
            max_float_diff=max_float_diff,
        ),
        six_exact_peak_1_to_16=dict(H=six_peak_row["H"], tv_six=six_peak_row["tv_six"]),
        hmm_channel_stats=hmm_channel_stats,
        info_value_h16=info_value_rows,
        w_band_summary=w_band_summary,
    )
    (OUT_DIR / "r53_c1_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"R53_C1_V2_COMPLETE in {elapsed:.2f}s (0.0 GPU-min)")
    for r in info_value_rows:
        if "QualityGate" in r["receiver"] or "COIL" in r["receiver"]:
            print(f"  INFO {r['receiver']:36s} | H16 InfoGain={r['h16_info_gain_nat']:+.6f} [{r['info_ci_lo']:+.6f},{r['info_ci_hi']:+.6f}] | calMidSD={r['cal_wmid_pop_sd']:.5f}")


if __name__ == "__main__":
    main()
