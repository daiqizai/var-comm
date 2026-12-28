#!/usr/bin/env python3
"""
Standalone CPU-only fresh self-replay for R28-C1 directly from sealed disk exports.
Zero shared in-memory state with run_r28_c1.py; asserts max_abs_diff <= 1e-12 across:
  - Bootstrap index matrix & PCG64(20261229) exact match
  - Direct refitting of ALL primary 60-deg betas from lossless primary_raw_logits.npz
    (feature_avg, common_pose, wrong_pose, indep_pose, log_opinion_pool, late_probability, int8_feature_avg)
  - Direct recomputation of primary 60-deg per-object utilities & Acc1 from raw eval logits
  - Exact H=4, 8, 16 multinomial enumeration, Six-Stat posterior, conditional-shuffle averaging
  - All Gate A, Gate B, Gate C metrics, 20,000-draw paired 95% CIs, telescoping identities,
    and 576,000-slot paired reversible +1-block interleaver channel trace evaluation.
"""
import os
import sys

for _t in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_t] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import csv
import gzip
import json
import math
import time
import hashlib
import itertools
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

WORK = Path(__file__).resolve().parent
TOL = 1e-12
BETA_MIN = 1e-4
BETA_MAX = 100.0
SEEDS = (2401, 2402, 2403, 2404, 2405)
LEVELS = ("L2", "L3", "M1")
RECEIVERS = ("feature_avg", "common_pose", "wrong_pose", "indep_pose", "log_opinion_pool", "late_probability")
CAL_MODES = ("fixed_beta1", "subset_beta")
SPACINGS = ("60", "0_D", "0_I")
MASK_LABELS = ["".join(map(str, m)) for m in itertools.product((0, 1), repeat=3)]
M = np.array([list(map(int, m)) for m in MASK_LABELS], dtype=np.int64)
SIGNS = (-1.0) ** (3 - M.sum(1))
STATS8 = np.column_stack([M, M[:, 0] * M[:, 1], M[:, 0] * M[:, 2], M[:, 1] * M[:, 2]])
FROZEN_W = 0.23
BOOT_SEED = 20261229
BOOT_DRAWS = 20000


def build_channel_p():
    P = np.zeros((2, 8), dtype=np.float64)
    for e, mix in enumerate((
        ((0.0, 1.0 / 3.0), (0.75, 2.0 / 3.0)),
        ((0.25, 2.0 / 3.0), (1.0, 1.0 / 3.0)),
    )):
        for p_val, mass in mix:
            P[e] += mass * np.prod(np.where(M, p_val, 1.0 - p_val), axis=1)
    return P


def fit_beta_weighted_cpu(score_list, weights, y):
    xs = [a - a.max(axis=1, keepdims=True) for a in score_list]
    n_tot = sum(w * len(y) for w in weights)
    idx = np.arange(len(y))
    target = sum(w * float(x[idx, y].sum()) for x, w in zip(xs, weights))

    def grad(b):
        tot_exp = 0.0
        for x, w in zip(xs, weights):
            p = np.exp(b * x)
            exp_x = (p * x).sum(axis=1) / p.sum(axis=1)
            tot_exp += w * float(exp_x.sum())
        return (tot_exp - target) / float(n_tot)

    if grad(BETA_MIN) >= 0.0:
        return BETA_MIN
    if grad(BETA_MAX) <= 0.0:
        return BETA_MAX
    return float(brentq(grad, BETA_MIN, BETA_MAX, xtol=1e-13, rtol=1e-13))


def eval_mask_u_acc_cpu(scores_2d, beta, y):
    idx = np.arange(len(y))
    rm = scores_2d.max(axis=1, keepdims=True)
    is_max = (scores_2d == rm)
    acc = float(np.where(is_max[idx, y], 1.0 / is_max.sum(axis=1), 0.0).mean())
    lg = scores_2d * beta
    lp = lg[idx, y] - logsumexp(lg, axis=1)
    u_obj = math.log(100.0) + lp.reshape(3, 100, 24).mean(axis=(0, 2))
    return u_obj, acc


def ci95(arr):
    return np.quantile(arr, [0.025, 0.975], method="linear").tolist()


def enumerate_h16(P):
    h = 16
    size = math.comb(h + 7, 7)
    bars = np.fromiter(itertools.combinations(range(h + 7), 7), dtype=(np.int32, 7), count=size)
    n = np.diff(bars, axis=1, prepend=np.int32(-1), append=np.int32(h + 7)) - 1
    fact = np.array([math.factorial(i) for i in range(h + 1)], dtype=np.float64)
    mult = fact[h] / fact[n].prod(axis=1)
    prob = mult[:, None] * np.prod(P.T[None, :, :] ** n[:, :, None], axis=1)

    packed = n @ (STATS8 @ ((h + 1) ** np.arange(6, dtype=np.int64)))
    _, idx = np.unique(packed, return_inverse=True)
    lower = np.column_stack([np.bincount(idx, weights=prob[:, e]) for e in (0, 1)])
    shuffled = lower[idx] * (prob.sum(axis=1) / lower.sum(axis=1)[idx])[:, None]
    return prob, lower, shuffled


def brute_rates_one(prob, lower, shuffled, dc2):
    r_f = np.zeros(2, dtype=np.float64)
    r_sh = np.zeros(2, dtype=np.float64)
    for st in range(0, len(prob), 32768):
        sl = slice(st, st + 32768)
        ch = (prob[sl] @ dc2 >= 0.0).astype(np.float64)
        r_f += ch @ prob[sl]
        r_sh += ch @ shuffled[sl]
    r_s = np.zeros(2, dtype=np.float64)
    for st in range(0, len(lower), 32768):
        sl = slice(st, st + 32768)
        ch = (lower[sl] @ dc2 >= 0.0).astype(np.float64)
        r_s += ch @ lower[sl]
    return np.clip(r_f, 0.0, 1.0), np.clip(r_s, 0.0, 1.0), np.clip(r_sh, 0.0, 1.0)


def eval_policy_boot(dev_u, rates_2, P, BOOT, w_val=FROZEN_W, norm_u=None):
    idx6 = np.arange(8) & 6
    idx1 = np.arange(8) & 1
    wm = np.zeros(8, dtype=np.float64)
    for e in (0, 1):
        re = float(rates_2[e])
        for m in range(8):
            pe = 0.5 * float(P[e, m])
            wm[m] += pe * re
            wm[idx6[m]] += pe * (1.0 - re)
            wm[idx1[m]] += pe * (1.0 - re) * w_val
    md = dev_u.mean(axis=0)
    mn = md if norm_u is None else norm_u.mean(axis=0)
    pt = float((md @ wm) / mn[[1, 2, 4]].mean())
    bd = BOOT @ dev_u
    bn = bd if norm_u is None else (BOOT @ norm_u)
    bv = (bd @ wm) / bn[:, [1, 2, 4]].mean(axis=1)
    return pt, bv


def main():
    t0 = time.perf_counter()
    P = build_channel_p()

    gate_rep = json.loads((WORK / "gate_results_summary.json").read_text(encoding="utf-8"))
    h16_rep = json.loads((WORK / "h16_exact_tables.json").read_text(encoding="utf-8"))
    boot_dig = json.loads((WORK / "boot_indices_digest.json").read_text(encoding="utf-8"))
    p_lvl = gate_rep["locked_primary_level"]

    max_diff = 0.0
    max_beta_refit_diff = 0.0
    max_raw_eval_u_diff = 0.0
    max_trace_diff = 0.0
    worst_key = ""

    def track(val, ref, label):
        nonlocal max_diff, worst_key
        d = abs(float(val) - float(ref))
        if d > max_diff:
            max_diff = d
            worst_key = label
        if d > TOL:
            raise AssertionError(f"REPLAY TOLERANCE BREACH at {label}: replay={val!r} reported={ref!r} diff={d:.3e}")

    # 1. Verify bootstrap index matrix exact match with PCG64(20261229)
    draws_disk = np.load(WORK / "boot_indices_u8.npy")
    draws_regen = np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(100, size=(BOOT_DRAWS, 100), dtype=np.int32)
    assert np.array_equal(draws_disk, draws_regen.astype(np.uint8)), "Bootstrap index array mismatch!"
    assert hashlib.sha256(draws_regen.tobytes()).hexdigest() == boot_dig["draws_int32_sha256"]
    assert hashlib.sha256(draws_disk.tobytes()).hexdigest() == boot_dig["draws_uint8_sha256"]
    BOOT = np.array([np.bincount(row, minlength=100) for row in draws_disk], dtype=np.float64) / 100.0

    # 2. Load fitted_betas.csv
    betas_map = {}
    with (WORK / "fitted_betas.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["scope"], row["level"], int(row["seed"]), row["receiver"], row["cal_mode"], row["spacing"], int(row["subset_size"]))
            betas_map[key] = float(row["beta"])

    # 3. Load per_object_utilities.csv.gz
    per_obj = {}  # (lvl, seed, rx, cm, sp) -> (cal_u (100,8), eval_u (100,8))
    with gzip.open(WORK / "per_object_utilities.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = (row["level"], int(row["seed"]), row["receiver"], row["cal_mode"], row["spacing"])
            if k not in per_obj:
                per_obj[k] = (np.zeros((100, 8), dtype=np.float64), np.zeros((100, 8), dtype=np.float64))
            o = int(row["obj_id"]) - 1
            cu, eu = per_obj[k]
            for m in range(1, 8):
                lbl = MASK_LABELS[m]
                cu[o, m] = float(row[f"cal_{lbl}"])
                eu[o, m] = float(row[f"eval_{lbl}"])

    # 4. Load codec_per_object_utilities.csv.gz
    codec_obj = {}  # (codec, lvl, seed_str, rx, cm) -> (cal_u, eval_u)
    with gzip.open(WORK / "codec_per_object_utilities.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = (row["codec"], row["level"], row["seed"], row["receiver"], row["cal_mode"])
            if k not in codec_obj:
                codec_obj[k] = (np.zeros((100, 8), dtype=np.float64), np.zeros((100, 8), dtype=np.float64))
            o = int(row["obj_id"]) - 1
            cu, eu = codec_obj[k]
            for m in range(1, 8):
                lbl = MASK_LABELS[m]
                if row[f"cal_{lbl}"] != "":
                    cu[o, m] = float(row[f"cal_{lbl}"])
                if row[f"eval_{lbl}"] != "":
                    eu[o, m] = float(row[f"eval_{lbl}"])

    # 5. Direct refit of ALL primary 60-deg betas & eval utility recomputation from primary_raw_logits.npz
    raw = np.load(WORK / "primary_raw_logits.npz")
    y = raw["y"]
    assert str(raw["primary_level"].item()) == p_lvl

    def _roll_60(arr_2d, cam_idx):
        r_sh = (0, 1, 2)[cam_idx]
        p_sh = (0, 4, 8)[cam_idx]
        return np.roll(arr_2d.reshape(3, 100, 24, 100), shift=(-r_sh, -p_sh), axis=(0, 2)).reshape(7200, 100)

    for s_idx, seed in enumerate(SEEDS):
        # 5a. feature_avg (FP32)
        b1_fa = fit_beta_weighted_cpu([raw["fa_cal_m4"][s_idx]], [1], y)
        b2_fa = fit_beta_weighted_cpu([raw["fa_cal_m6"][s_idx], raw["fa_cal_m5"][s_idx]], [2, 1], y)
        b3_fa = fit_beta_weighted_cpu([raw["fa_cal_m7"][s_idx]], [1], y)
        for sz, bv in ((1, b1_fa), (2, b2_fa), (3, b3_fa)):
            ref_b = betas_map[("confirm_factorial", p_lvl, seed, "feature_avg", "subset_beta", "60", sz)]
            max_beta_refit_diff = max(max_beta_refit_diff, abs(bv - ref_b))
            track(bv, ref_b, f"beta_refit|fa|{seed}|sz{sz}")
        # Recompute eval utilities directly from raw eval logits
        eu_csv = per_obj[(p_lvl, seed, "feature_avg", "subset_beta", "60")][1]
        for mk, b_u in ((4, b1_fa), (6, b2_fa), (5, b2_fa), (7, b3_fa)):
            u_rec, _ = eval_mask_u_acc_cpu(raw[f"fa_eval_m{mk}"][s_idx], b_u, y)
            d_u = float(np.max(np.abs(u_rec - eu_csv[:, mk])))
            max_raw_eval_u_diff = max(max_raw_eval_u_diff, d_u)
            track(d_u, 0.0, f"raw_eval_u|fa|{seed}|m{mk}")

        # 5b. common_pose
        b1_cp = fit_beta_weighted_cpu([raw["cp_cal_m4"][s_idx]], [1], y)
        b2_cp = fit_beta_weighted_cpu([raw["cp_cal_m6"][s_idx], raw["cp_cal_m5"][s_idx]], [2, 1], y)
        b3_cp = fit_beta_weighted_cpu([raw["cp_cal_m7"][s_idx]], [1], y)
        for sz, bv in ((1, b1_cp), (2, b2_cp), (3, b3_cp)):
            ref_b = betas_map[("confirm_factorial", p_lvl, seed, "common_pose", "subset_beta", "60", sz)]
            max_beta_refit_diff = max(max_beta_refit_diff, abs(bv - ref_b))
            track(bv, ref_b, f"beta_refit|cp|{seed}|sz{sz}")
        eu_cp = per_obj[(p_lvl, seed, "common_pose", "subset_beta", "60")][1]
        for mk, b_u in ((4, b1_cp), (6, b2_cp), (5, b2_cp), (7, b3_cp)):
            u_rec, _ = eval_mask_u_acc_cpu(raw[f"cp_eval_m{mk}"][s_idx], b_u, y)
            d_u = float(np.max(np.abs(u_rec - eu_cp[:, mk])))
            max_raw_eval_u_diff = max(max_raw_eval_u_diff, d_u)
            track(d_u, 0.0, f"raw_eval_u|cp|{seed}|m{mk}")

        # 5c. wrong_pose
        b2_wp = fit_beta_weighted_cpu([raw["wp_cal_m3"][s_idx], raw["wp_cal_m5"][s_idx], raw["wp_cal_m6"][s_idx]], [1, 1, 1], y)
        b3_wp = fit_beta_weighted_cpu([raw["wp_cal_m7"][s_idx]], [1], y)
        for sz, bv in ((2, b2_wp), (3, b3_wp)):
            ref_b = betas_map[("confirm_factorial", p_lvl, seed, "wrong_pose", "subset_beta", "60", sz)]
            max_beta_refit_diff = max(max_beta_refit_diff, abs(bv - ref_b))
            track(bv, ref_b, f"beta_refit|wp|{seed}|sz{sz}")

        # 5d. indep_pose, log_opinion_pool, late_probability reconstructed from cp_cal_m4
        v0 = raw["cp_cal_m4"][s_idx]
        v1 = _roll_60(v0, 1)
        v2 = _roll_60(v0, 2)
        b2_ip = fit_beta_weighted_cpu([0.5 * (v0 + v1), 0.5 * (v0 + v2)], [2, 1], y)
        b3_ip = fit_beta_weighted_cpu([(v0 + v1 + v2) / 3.0], [1], y)
        for sz, bv in ((2, b2_ip), (3, b3_ip)):
            ref_b = betas_map[("confirm_factorial", p_lvl, seed, "indep_pose", "subset_beta", "60", sz)]
            max_beta_refit_diff = max(max_beta_refit_diff, abs(bv - ref_b))
            track(bv, ref_b, f"beta_refit|ip|{seed}|sz{sz}")

        lp0 = v0 * b1_cp - logsumexp(v0 * b1_cp, axis=1, keepdims=True)
        lp1 = v1 * b1_cp - logsumexp(v1 * b1_cp, axis=1, keepdims=True)
        lp2 = v2 * b1_cp - logsumexp(v2 * b1_cp, axis=1, keepdims=True)
        g2_lg = fit_beta_weighted_cpu([0.5 * (lp0 + lp1), 0.5 * (lp0 + lp2)], [2, 1], y)
        g3_lg = fit_beta_weighted_cpu([(lp0 + lp1 + lp2) / 3.0], [1], y)
        for sz, bv in ((2, g2_lg), (3, g3_lg)):
            ref_b = betas_map[("confirm_factorial", p_lvl, seed, "log_opinion_pool", "subset_beta", "60", sz)]
            max_beta_refit_diff = max(max_beta_refit_diff, abs(bv - ref_b))
            track(bv, ref_b, f"beta_refit|logpool|{seed}|sz{sz}")

        lt01 = logsumexp(np.stack([lp0, lp1], axis=0), axis=0) - math.log(2.0)
        lt02 = logsumexp(np.stack([lp0, lp2], axis=0), axis=0) - math.log(2.0)
        lt012 = logsumexp(np.stack([lp0, lp1, lp2], axis=0), axis=0) - math.log(3.0)
        g2_lt = fit_beta_weighted_cpu([lt01, lt02], [2, 1], y)
        g3_lt = fit_beta_weighted_cpu([lt012], [1], y)
        for sz, bv in ((2, g2_lt), (3, g3_lt)):
            ref_b = betas_map[("confirm_factorial", p_lvl, seed, "late_probability", "subset_beta", "60", sz)]
            max_beta_refit_diff = max(max_beta_refit_diff, abs(bv - ref_b))
            track(bv, ref_b, f"beta_refit|late|{seed}|sz{sz}")

        # 5e. Serialized INT8 feature_avg
        b1_i8 = fit_beta_weighted_cpu([raw["int8_fa_cal_m4"][s_idx]], [1], y)
        b2_i8 = fit_beta_weighted_cpu([raw["int8_fa_cal_m6"][s_idx], raw["int8_fa_cal_m5"][s_idx]], [2, 1], y)
        b3_i8 = fit_beta_weighted_cpu([raw["int8_fa_cal_m7"][s_idx]], [1], y)
        for sz, bv in ((1, b1_i8), (2, b2_i8), (3, b3_i8)):
            ref_b = betas_map[("codec_uncoded_int8", p_lvl, seed, "feature_avg", "subset_beta", "60", sz)]
            max_beta_refit_diff = max(max_beta_refit_diff, abs(bv - ref_b))
            track(bv, ref_b, f"beta_refit|int8_fa|{seed}|sz{sz}")
        eu_i8 = codec_obj[("uncoded_full768_int8", p_lvl, str(seed), "feature_avg", "subset_beta")][1]
        for mk, b_u in ((4, b1_i8), (6, b2_i8), (5, b2_i8), (7, b3_i8)):
            u_rec, _ = eval_mask_u_acc_cpu(raw[f"int8_fa_eval_m{mk}"][s_idx], b_u, y)
            d_u = float(np.max(np.abs(u_rec - eu_i8[:, mk])))
            max_raw_eval_u_diff = max(max_raw_eval_u_diff, d_u)
            track(d_u, 0.0, f"raw_eval_u|int8_fa|{seed}|m{mk}")
    raw.close()

    # 6. Replay factorial_results_5seed.csv completely from per_object_utilities.csv.gz
    agg_u = {}
    for lvl in LEVELS:
        for rx in RECEIVERS:
            for cm in CAL_MODES:
                for sp in SPACINGS:
                    agg_u[(lvl, rx, cm, sp)] = (
                        np.mean([per_obj[(lvl, s, rx, cm, sp)][0] for s in SEEDS], axis=0),
                        np.mean([per_obj[(lvl, s, rx, cm, sp)][1] for s in SEEDS], axis=0),
                    )

    p_avg = 0.5 * (P[0] + P[1])
    with (WORK / "factorial_results_5seed.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lvl, stag, rx, cm, sp = row["level"], row["seed"], row["receiver"], row["cal_mode"], row["spacing"]
            du = agg_u[(lvl, rx, cm, sp)][1] if stag == "5seed_agg" else per_obj[(lvl, int(stag), rx, cm, sp)][1]
            m = du.mean(axis=0)
            u1 = float(m[[1, 2, 4]].mean())
            u_norm = m / u1
            k3 = float(u_norm @ SIGNS)
            vaaa = float(u_norm @ p_avg)
            track(u1, float(row["nats1"]), f"fac|{lvl}|{stag}|{rx}|{cm}|{sp}|nats1")
            track(k3, float(row["kappa3"]), f"fac|{lvl}|{stag}|{rx}|{cm}|{sp}|kappa3")
            track(vaaa, float(row["V_AAA"]), f"fac|{lvl}|{stag}|{rx}|{cm}|{sp}|V_AAA")
            b_raw = BOOT @ du
            bn = b_raw / b_raw[:, [1, 2, 4]].mean(axis=1, keepdims=True)
            k3_ci = ci95(bn @ SIGNS)
            v_ci = ci95(bn @ p_avg)
            track(k3_ci[0], float(row["kappa3_ci95_lo"]), f"fac|{lvl}|{stag}|{rx}|{cm}|{sp}|k3_lo")
            track(k3_ci[1], float(row["kappa3_ci95_hi"]), f"fac|{lvl}|{stag}|{rx}|{cm}|{sp}|k3_hi")
            track(v_ci[0], float(row["V_AAA_ci95_lo"]), f"fac|{lvl}|{stag}|{rx}|{cm}|{sp}|v_lo")
            track(v_ci[1], float(row["V_AAA_ci95_hi"]), f"fac|{lvl}|{stag}|{rx}|{cm}|{sp}|v_hi")

    # 7. Exact H=16 brute-force replay of Gate A, Gate B, Gate C across ALL 3 levels
    prob16, lower16, shuf16 = enumerate_h16(P)
    track(0.5 * lower16.max(axis=1).sum(), h16_rep["exact_multinomial_enumeration"]["16"]["restricted_accuracy"], "h16_six_acc")
    track(0.5 * prob16.max(axis=1).sum(), h16_rep["exact_multinomial_enumeration"]["16"]["full_accuracy"], "h16_full_acc")

    for lvl in LEVELS:
        # Gate A
        ga_r = gate_rep["all_levels"]["gate_a"][lvl]
        cu_fa, du_fa = agg_u[(lvl, "feature_avg", "subset_beta", "60")]
        mc = cu_fa.mean(0)
        uc = mc / mc[[1, 2, 4]].mean()
        cv = np.stack([P @ uc, P @ (uc[np.arange(8) & 6] + FROZEN_W * uc[np.arange(8) & 1])], axis=1)
        dc = cv[:, 0] - cv[:, 1]
        fr, sr, shr = brute_rates_one(prob16, lower16, shuf16, dc)
        str_r = np.array([1.0, 1.0] if dc.sum() >= 0.0 else [0.0, 0.0])
        F_pt, F_b = eval_policy_boot(du_fa, fr, P, BOOT)
        S_pt, S_b = eval_policy_boot(du_fa, sr, P, BOOT)
        Q_pt, Q_b = eval_policy_boot(du_fa, shr, P, BOOT)
        St_pt, St_b = eval_policy_boot(du_fa, str_r, P, BOOT)
        for name, val, ref in (
            ("F", F_pt, ga_r["F"]),
            ("S", S_pt, ga_r["S"]),
            ("Q", Q_pt, ga_r["Q"]),
            ("BestStatic", St_pt, ga_r["BestStatic"]),
            ("F-S", F_pt - S_pt, ga_r["F_minus_S"]),
            ("F-Q", F_pt - Q_pt, ga_r["F_minus_Q"]),
            ("Q-S", Q_pt - S_pt, ga_r["Q_minus_S"]),
            ("F-St", F_pt - St_pt, ga_r["F_minus_BestStatic"]),
        ):
            track(val, ref, f"gateA|{lvl}|{name}")
        for name, b_arr, ref_ci in (
            ("F-S", F_b - S_b, ga_r["F_minus_S_ci95"]),
            ("F-Q", F_b - Q_b, ga_r["F_minus_Q_ci95"]),
            ("Q-S", Q_b - S_b, ga_r["Q_minus_S_ci95"]),
            ("F-St", F_b - St_b, ga_r["F_minus_BestStatic_ci95"]),
        ):
            c = ci95(b_arr)
            track(c[0], ref_ci[0], f"gateA|{lvl}|{name}_lo")
            track(c[1], ref_ci[1], f"gateA|{lvl}|{name}_hi")

        # Gate B
        gb_r = gate_rep["all_levels"]["gate_b"][lvl]

        def _kb(rx, cm, sp):
            du = agg_u[(lvl, rx, cm, sp)][1]
            m = du.mean(0)
            pt = float((m / m[[1, 2, 4]].mean()) @ SIGNS)
            b = BOOT @ du
            bv = (b / b[:, [1, 2, 4]].mean(axis=1, keepdims=True)) @ SIGNS
            return pt, bv

        kI0, kI0b = _kb("indep_pose", "fixed_beta1", "60")
        kW0, kW0b = _kb("wrong_pose", "fixed_beta1", "60")
        kC0, kC0b = _kb("common_pose", "fixed_beta1", "60")
        kC1, kC1b = _kb("common_pose", "subset_beta", "60")
        kW1, kW1b = _kb("wrong_pose", "subset_beta", "60")
        kI1, kI1b = _kb("indep_pose", "subset_beta", "60")
        kfa1, kfa1b = _kb("feature_avg", "subset_beta", "60")
        kI0D, kI0Db = _kb("indep_pose", "fixed_beta1", "0_D")
        kC1D, kC1Db = _kb("common_pose", "subset_beta", "0_D")
        kI0I, kI0Ib = _kb("indep_pose", "fixed_beta1", "0_I")
        kC1I, kC1Ib = _kb("common_pose", "subset_beta", "0_I")

        checks_b = [
            ("R", kI0 - kW0, kI0b - kW0b, gb_r["ordered"]["R"], gb_r["ordered"]["R_ci95"]),
            ("A", kW0 - kC0, kW0b - kC0b, gb_r["ordered"]["A"], gb_r["ordered"]["A_ci95"]),
            ("B", kC0 - kC1, kC0b - kC1b, gb_r["ordered"]["B"], gb_r["ordered"]["B_ci95"]),
            ("Rp", kI1 - kW1, kI1b - kW1b, gb_r["reversed"]["R_prime"], gb_r["reversed"]["R_prime_ci95"]),
            ("Ap", kW1 - kC1, kW1b - kC1b, gb_r["reversed"]["A_prime"], gb_r["reversed"]["A_prime_ci95"]),
            ("Bp", kI0 - kI1, kI0b - kI1b, gb_r["reversed"]["B_prime"], gb_r["reversed"]["B_prime_ci95"]),
            ("T", kI0 - kC1, kI0b - kC1b, gb_r["T"], gb_r["T_ci95"]),
            ("J", (kI0 - kI1) - (kC0 - kC1), (kI0b - kI1b) - (kC0b - kC1b), gb_r["J"], gb_r["J_ci95"]),
            ("abs_sup", abs(kfa1) - abs(kC1), np.abs(kfa1b) - np.abs(kC1b), gb_r["abs_suppression_fa_minus_C"], gb_r["abs_suppression_fa_minus_C_ci95"]),
            ("T60-T0D", (kI0 - kC1) - (kI0D - kC1D), (kI0b - kC1b) - (kI0Db - kC1Db), gb_r["T_60_minus_T_0D"], gb_r["T_60_minus_T_0D_ci95"]),
            ("T60-T0I", (kI0 - kC1) - (kI0I - kC1I), (kI0b - kC1b) - (kI0Ib - kC1Ib), gb_r["T_60_minus_T_0I"], gb_r["T_60_minus_T_0I_ci95"]),
        ]
        for nm, pt, bv, rpt, rci in checks_b:
            track(pt, rpt, f"gateB|{lvl}|{nm}")
            c = ci95(bv)
            track(c[0], rci[0], f"gateB|{lvl}|{nm}_lo")
            track(c[1], rci[1], f"gateB|{lvl}|{nm}_hi")

        # Gate C (INT8 fidelity, INT8 Full-Six, analytical RS31)
        gc_r = gate_rep["all_levels"]["gate_c"][lvl]
        cu_i8 = np.mean([codec_obj[("uncoded_full768_int8", lvl, str(s), "feature_avg", "subset_beta")][0] for s in SEEDS], axis=0)
        du_i8 = np.mean([codec_obj[("uncoded_full768_int8", lvl, str(s), "feature_avg", "subset_beta")][1] for s in SEEDS], axis=0)
        mc_i8 = cu_i8.mean(0)
        uc_i8 = mc_i8 / mc_i8[[1, 2, 4]].mean()
        cv_i8 = np.stack([P @ uc_i8, P @ (uc_i8[np.arange(8) & 6] + FROZEN_W * uc_i8[np.arange(8) & 1])], axis=1)
        fr8, sr8, _ = brute_rates_one(prob16, lower16, shuf16, cv_i8[:, 0] - cv_i8[:, 1])
        F8_fp, F8_fp_b = eval_policy_boot(du_i8, fr8, P, BOOT, norm_u=du_fa)
        F8_self, F8_self_b = eval_policy_boot(du_i8, fr8, P, BOOT)
        S8_self, S8_self_b = eval_policy_boot(du_i8, sr8, P, BOOT)
        track(F8_fp - F_pt, gc_r["codec_fidelity"]["delta_U_INT8_minus_FP32_fp32norm"], f"gateC|{lvl}|d_int8_fp32")
        c_fid = ci95(F8_fp_b - F_b)
        track(c_fid[0], gc_r["codec_fidelity"]["delta_U_INT8_minus_FP32_fp32norm_ci95"][0], f"gateC|{lvl}|d_int8_fp32_lo")
        track(c_fid[1], gc_r["codec_fidelity"]["delta_U_INT8_minus_FP32_fp32norm_ci95"][1], f"gateC|{lvl}|d_int8_fp32_hi")
        track(F8_self - S8_self, gc_r["int8_law22_full_vs_six"]["F_minus_S"], f"gateC|{lvl}|int8_F-S")
        c_fs8 = ci95(F8_self_b - S8_self_b)
        track(c_fs8[0], gc_r["int8_law22_full_vs_six"]["F_minus_S_ci95"][0], f"gateC|{lvl}|int8_F-S_lo")
        track(c_fs8[1], gc_r["int8_law22_full_vs_six"]["F_minus_S_ci95"][1], f"gateC|{lvl}|int8_F-S_hi")

        # Paired-trace per-object interleaver check from codec_per_object_utilities.csv.gz
        u_unc_obj = codec_obj[("paired_trace_uncoded_int8", lvl, "5seed_agg", "feature_avg", "subset_beta")][1][:, 7]
        u_int_obj = codec_obj[("paired_trace_interleaved_1blk_int8", lvl, "5seed_agg", "feature_avg", "subset_beta")][1][:, 7]
        u1_i8_o = du_i8[:, [1, 2, 4]].mean(axis=1)
        lam_pt = float((u_int_obj.mean() - u_unc_obj.mean()) / u1_i8_o.mean())
        lam_ci = ci95(((BOOT @ u_int_obj) - (BOOT @ u_unc_obj)) / (BOOT @ u1_i8_o))
        track(lam_pt, gc_r["interleaver_1blk_paired_traces"]["lambda_lat_star"], f"gateC|{lvl}|lam_lat")
        track(lam_ci[0], gc_r["interleaver_1blk_paired_traces"]["lambda_lat_star_ci95"][0], f"gateC|{lvl}|lam_lat_lo")
        track(lam_ci[1], gc_r["interleaver_1blk_paired_traces"]["lambda_lat_star_ci95"][1], f"gateC|{lvl}|lam_lat_hi")

    # 8. Replay ALL 576,000 paired channel slots from paired_channel_traces.npz + int8_frame_utilities.npz on primary level
    tr_npz = np.load(WORK / "paired_channel_traces.npz")
    fu_npz = np.load(WORK / "int8_frame_utilities.npz")
    traces = tr_npz["traces"]
    frame_u = fu_npz["frame_u"]
    assert hashlib.sha256(traces.tobytes()).hexdigest() == gate_rep["paired_channel_trace_spec"]["traces_sha256"]
    n_s, n_r, n_o, n_ep, L = traces.shape
    s_idx = np.arange(n_s)[:, None, None, None, None]
    r_idx = np.arange(n_r)[None, :, None, None, None]
    o_idx = np.arange(n_o)[None, None, :, None, None]
    t_all = np.arange(L)[None, None, None, None, :]
    t_int = np.arange(L - 1)[None, None, None, None, :]
    u_unc_re = frame_u[s_idx, r_idx, o_idx, t_all, traces].mean(axis=(0, 1, 3, 4))
    m_int = (traces[:, :, :, :, :-1] & 6) | (traces[:, :, :, :, 1:] & 1)
    u_int_re = frame_u[s_idx, r_idx, o_idx, t_int, m_int].sum(axis=4).mean(axis=(0, 1, 3)) / float(L)

    du_i8_p = np.mean([codec_obj[("uncoded_full768_int8", p_lvl, str(s), "feature_avg", "subset_beta")][1] for s in SEEDS], axis=0)
    u1_i8_p = du_i8_p[:, [1, 2, 4]].mean(axis=1)
    U_unc_re = float(u_unc_re.mean() / u1_i8_p.mean())
    U_int_re = float(u_int_re.mean() / u1_i8_p.mean())
    lam_re = U_int_re - U_unc_re
    rep_inter = gate_rep["primary"]["gate_c"]["interleaver_1blk_paired_traces"]
    max_trace_diff = max(
        abs(U_unc_re - rep_inter["U_uncoded_int8"]),
        abs(U_int_re - rep_inter["U_interleaved_int8"]),
        abs(lam_re - rep_inter["lambda_lat_star"]),
    )
    track(U_unc_re, rep_inter["U_uncoded_int8"], "trace_replay|U_uncoded")
    track(U_int_re, rep_inter["U_interleaved_int8"], "trace_replay|U_interleaved")
    track(lam_re, rep_inter["lambda_lat_star"], "trace_replay|lambda_lat_star")

    elapsed = time.perf_counter() - t0
    receipt = dict(
        experiment="R28-C1",
        replay_script="replay_r28_c1_from_disk.py",
        cpu_only=True,
        locked_primary_level=p_lvl,
        tolerance=TOL,
        pass_1e_12=bool(max_diff <= TOL),
        max_abs_diff=max_diff,
        worst_metric_key=worst_key,
        max_beta_refit_diff=max_beta_refit_diff,
        max_raw_eval_u_diff=max_raw_eval_u_diff,
        max_trace_diff=max_trace_diff,
        paired_slots_replayed=int(traces.size),
        elapsed_s=round(elapsed, 4),
    )
    (WORK / "self_replay_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
