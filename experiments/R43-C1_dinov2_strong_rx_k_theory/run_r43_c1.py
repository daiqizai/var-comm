#!/usr/bin/env python3
"""
R43-C1: Instance C New Mission Round 1 — DINOv2 3-View Full Recomputation,
Calibration-Frozen Per-Subset Strong Fusion Receiver Control, View-Pair Freedom
({110, 101, 011}), FP32 vs Serialized INT8 Comparison, and Exact 3rd-Order
Finite-Difference (K) Falsifiable Theory.

Reads ONLY unlocked COIL-100 development outputs from R26-C1-P1FIX:
  - experiments/R26-C1_dinov2_s3a_p1fix/per_object_utilities.csv.gz
  - experiments/R26-C1_dinov2_s3a_p1fix/codec_per_object_utilities.csv.gz
  - experiments/R26-C1_dinov2_s3a_p1fix/factorial_results_5seed.csv
  - experiments/R26-C1_dinov2_s3a_p1fix/fitted_betas.csv
  - experiments/R26-C1_dinov2_s3a_p1fix/sha256_ledger.json

Strictly CPU-only, single-threaded, 0.0 GPU-min, 0/18 historical holdouts opened,
ALOI-CONFIRM 100% sealed.
"""

import os
import sys
import csv
import gzip
import json
import math
import time
import hashlib
import resource
import itertools
from pathlib import Path

START_WALL = time.perf_counter()

THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
for _t in THREADS:
    os.environ[_t] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

WT = Path(__file__).resolve().parents[2]
R26_DIR = WT / "experiments/R26-C1_dinov2_s3a_p1fix"
OUT_DIR = WT / "experiments/R43-C1_dinov2_strong_rx_k_theory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEVELS = ("L1", "L2", "L3", "M1")
SEEDS = (2401, 2402, 2403, 2404, 2405)
RECEIVERS = ("common_pose", "wrong_pose", "indep_pose", "feature_avg")
CAL_MODES = ("fixed_beta1", "subset_beta")
SPACINGS = ("0_D", "0_I", "60")

MASK_LABELS = ["".join(map(str, m)) for m in itertools.product((0, 1), repeat=3)]
M = np.array([list(map(int, m)) for m in MASK_LABELS], dtype=np.int64)
SIGNS = (-1.0) ** (3 - M.sum(1))  # (-1)^(3-|S|): [-1,+1,+1,-1,+1,-1,-1,+1]
W_GRID = np.arange(1, 101, dtype=np.float64) / 100.0
W_SWEEP = np.arange(1, 51, dtype=np.float64) / 100.0
STATS8 = np.column_stack([M, M[:, 0] * M[:, 1], M[:, 0] * M[:, 2], M[:, 1] * M[:, 2]])

# Exact Env L & Env H channel laws (matched 1-pkt=0.5, 2-pkt=0.375; P(111): 9/32 -> 11/32)
P = np.zeros((2, 8), dtype=np.float64)
for _e, _mix in enumerate(
    (((0.0, 1.0 / 3.0), (0.75, 2.0 / 3.0)), ((0.25, 2.0 / 3.0), (1.0, 1.0 / 3.0)))
):
    for _pv, _mass in _mix:
        P[_e] += _mass * np.prod(np.where(M, _pv, 1.0 - _pv), axis=1)

# Pair definitions: (pair_label, pair_bitmask, aux_bitmask, spacing_desc)
# Bit 2 = view 0 (0 deg), Bit 1 = view 1 (+60 deg), Bit 0 = view 2 (+120 deg)
PAIR_SPECS = {
    "110": (6, 1, "adj_60deg_views01"),
    "101": (5, 2, "wide_120deg_views02"),
    "011": (3, 4, "adj_60deg_views12"),
}

FROZEN_W_GLOBAL = 0.23
FROZEN_W_TIERED = {"L1": 0.16, "L2": 0.16, "L3": 0.23, "M1": 0.23}

BOOT_SEED = 2501
BOOT_DRAWS = 10000
EXPECTED_BOOT_DRAWS_SHA256 = (
    "084076b498da5f28fcf5865559e88fc96cd9e09aaece11c54daefba98d95e87f"
)


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vmhwm_mib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def proc_cpu_s():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return float(u.ru_utime + u.ru_stime)


def build_bootstrap():
    draws = np.random.default_rng(BOOT_SEED).integers(
        100, size=(BOOT_DRAWS, 100), dtype=np.int32
    )
    digest = hashlib.sha256(draws.tobytes()).hexdigest()
    check(
        digest == EXPECTED_BOOT_DRAWS_SHA256,
        f"Bootstrap draws SHA mismatch: {digest} vs {EXPECTED_BOOT_DRAWS_SHA256}",
    )
    boot = np.array(
        [np.bincount(row, minlength=100) for row in draws], dtype=np.float64
    ) / 100.0
    return boot, digest


def build_h16_exact():
    h = 16
    size = math.comb(h + 7, 7)
    check(size == 245157, f"Unexpected H=16 vector count: {size}")
    bars = np.fromiter(
        itertools.combinations(range(h + 7), 7), dtype=(np.int32, 7), count=size
    )
    n = np.diff(bars, axis=1, prepend=np.int32(-1), append=np.int32(h + 7)) - 1
    check(n.min() == 0 and np.all(n.sum(1) == h), "Invalid multinomial counts")

    fact = np.array([math.factorial(i) for i in range(h + 1)], dtype=np.float64)
    mult = fact[h] / fact[n].prod(axis=1)
    prob = mult[:, None] * np.prod(P.T[None, :, :] ** n[:, :, None], axis=1)
    check(np.all(np.abs(prob.sum(axis=0) - 1.0) <= 1e-10), "Multinomial mass error")

    # 6 low-order sufficient statistics (3 single counts + 3 pair counts)
    packed = n @ (STATS8 @ ((h + 1) ** np.arange(6, dtype=np.int64)))
    _, idx = np.unique(packed, return_inverse=True)
    lower = np.column_stack([np.bincount(idx, weights=prob[:, e]) for e in (0, 1)])

    # Conditional shuffle preserving exact 6-count class
    mix_full = prob.sum(axis=1)
    mix_low = lower.sum(axis=1)[idx]
    shuffled = lower[idx] * (mix_full / mix_low)[:, None]
    check(np.all(np.abs(shuffled.sum(axis=0) - 1.0) <= 1e-10), "Shuffle mass error")

    # Full LLR sufficient-statistic grouping: (N3 - N0, N1 - N2)
    n0 = n[:, 0]
    n1 = n[:, [1, 2, 4]].sum(axis=1)
    n2 = n[:, [3, 5, 6]].sum(axis=1)
    n3 = n[:, 7]
    lr_key = (n3 - n0 + h) * (2 * h + 1) + (n1 - n2 + h)
    _, f_inv = np.unique(lr_key, return_inverse=True)
    prob_grp = np.column_stack([np.bincount(f_inv, weights=prob[:, e]) for e in (0, 1)])
    shuf_grp = np.column_stack(
        [np.bincount(f_inv, weights=shuffled[:, e]) for e in (0, 1)]
    )

    # Sorted unique posterior thresholds for fast exact Six rates
    l_sum = lower.sum(axis=1)
    q6 = lower[:, 1] / l_sum
    order6 = np.argsort(q6, kind="mergesort")
    q6_s = q6[order6]
    low_s = lower[order6]
    uniq_mask = np.empty(len(q6_s), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = q6_s[1:] != q6_s[:-1]
    u_starts = np.flatnonzero(uniq_mask)
    q6_u = q6_s[u_starts]
    low_u = np.column_stack(
        [
            np.add.reduceat(low_s[:, 0], u_starts),
            np.add.reduceat(low_s[:, 1], u_starts),
        ]
    )
    low_pref = np.vstack([np.zeros((1, 2)), np.cumsum(low_u, axis=0)])

    return dict(
        H=h,
        prob_grp=prob_grp,
        shuf_grp=shuf_grp,
        q6_u=q6_u,
        low_u=low_u,
        low_pref=low_pref,
        full_state_acc=float(0.5 * prob.max(axis=1).sum()),
        six_state_acc=float(0.5 * lower.max(axis=1).sum()),
        six_classes=int(len(lower)),
        full_lr_classes=int(len(prob_grp)),
    )


TIE_TOL = 1e-12


def fast_exact_rates(h16, dc):
    """Exact H=16 choice probabilities P(choose AAA | Env e) for array dc of shape (N, 2).
    Strictly scale-invariant deterministic AAA-on-tie rule (tolerance TIE_TOL * row_mass * max(|dc|))
    eliminating floating-point jitter on analytical midpoint ties and equal-likelihood history classes.
    """
    dc = np.atleast_2d(np.asarray(dc, dtype=np.float64))
    prob_grp = h16["prob_grp"]
    shuf_grp = h16["shuf_grp"]
    row_mass_f = prob_grp.sum(axis=1, keepdims=True)
    dc_mag = np.abs(dc).max(axis=1, keepdims=True)  # (N, 1)
    choose_f = (prob_grp @ dc.T >= -TIE_TOL * (row_mass_f @ dc_mag.T)).astype(np.float64)
    full_r = np.clip(choose_f.T @ prob_grp, 0.0, 1.0)
    shuf_r = np.clip(choose_f.T @ shuf_grp, 0.0, 1.0)

    q6_u = h16["q6_u"]
    low_u = h16["low_u"]
    low_mass = low_u.sum(axis=1)
    low_pref = h16["low_pref"]
    total_low = low_pref[-1]
    six_r = np.zeros((len(dc), 2), dtype=np.float64)
    for i in range(len(dc)):
        dl, dh = float(dc[i, 0]), float(dc[i, 1])
        mag = max(abs(dl), abs(dh))
        if dl >= -TIE_TOL * mag and dh >= -TIE_TOL * mag:
            six_r[i] = total_low
        elif dl < -TIE_TOL * mag and dh < -TIE_TOL * mag:
            six_r[i] = 0.0
        elif dh > dl:
            t = -dl / (dh - dl)
            idx = int(np.searchsorted(q6_u, t, side="left"))
            while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) >= -TIE_TOL * low_mass[idx - 1] * mag:
                idx -= 1
            while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) < -TIE_TOL * low_mass[idx] * mag:
                idx += 1
            six_r[i] = total_low - low_pref[idx]
        else:
            t = dl / (dl - dh)
            idx = int(np.searchsorted(q6_u, t, side="right"))
            while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) >= -TIE_TOL * low_mass[idx] * mag:
                idx += 1
            while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) < -TIE_TOL * low_mass[idx - 1] * mag:
                idx -= 1
            six_r[i] = low_pref[idx]
    six_r = np.clip(six_r, 0.0, 1.0)
    return full_r, six_r, shuf_r


def action_utilities_vec(u_vec, w, pair_label="110"):
    """Return (u_aaa, u_aab, f_diff) for utility vector u_vec of shape (..., 8)."""
    pmask, amask, _ = PAIR_SPECS[pair_label]
    idx_p = np.arange(8) & pmask
    idx_a = np.arange(8) & amask
    u_aaa = u_vec
    u_aab = u_vec[..., idx_p] + w * u_vec[..., idx_a]
    return u_aaa, u_aab, u_aaa - u_aab


def load_r26_data():
    ledger = json.loads((R26_DIR / "sha256_ledger.json").read_text())
    input_shas = {}
    for fname in (
        "per_object_utilities.csv.gz",
        "codec_per_object_utilities.csv.gz",
        "factorial_results_5seed.csv",
        "fitted_betas.csv",
    ):
        actual = sha256_file(R26_DIR / fname)
        expected = ledger["files"][fname]["sha256"]
        check(actual == expected, f"Input SHA mismatch for {fname}: {actual} vs {expected}")
        input_shas[fname] = actual

    # 1. Load per_object_utilities.csv.gz: (level, seed, rx, cm, sp) -> (cal_100x8, dev_100x8)
    per_obj = {}
    with gzip.open(R26_DIR / "per_object_utilities.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            key = (
                row["level"],
                int(row["seed"]),
                row["receiver"],
                row["cal_mode"],
                row["spacing"],
            )
            if key not in per_obj:
                per_obj[key] = (
                    np.zeros((100, 8), dtype=np.float64),
                    np.zeros((100, 8), dtype=np.float64),
                )
            oi = int(row["obj_id"]) - 1
            for m in range(1, 8):
                lbl = MASK_LABELS[m]
                per_obj[key][0][oi, m] = float(row[f"cal_{lbl}"])
                per_obj[key][1][oi, m] = float(row[f"dev_{lbl}"])
    check(len(per_obj) == 4 * 5 * 4 * 2 * 3, f"Unexpected per_obj key count: {len(per_obj)}")

    # 2. Load codec_per_object_utilities.csv.gz for uncoded_fp32 & uncoded_full768_int8
    codec_obj = {}
    with gzip.open(R26_DIR / "codec_per_object_utilities.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            codec = row["codec"]
            if codec not in ("uncoded_fp32", "uncoded_full768_int8"):
                continue
            key = (
                codec,
                row["level"],
                int(row["seed"]),
                row["receiver"],
                row["cal_mode"],
                row["spacing"],
            )
            if key not in codec_obj:
                codec_obj[key] = (
                    np.zeros((100, 8), dtype=np.float64),
                    np.zeros((100, 8), dtype=np.float64),
                )
            oi = int(row["obj_id"]) - 1
            for m in range(1, 8):
                lbl = MASK_LABELS[m]
                codec_obj[key][0][oi, m] = float(row[f"cal_{lbl}"])
                codec_obj[key][1][oi, m] = float(row[f"dev_{lbl}"])

    # Cross-check uncoded_fp32 in codec_per_object_utilities vs per_object_utilities
    max_fp32_cross_diff = 0.0
    for (codec, lvl, seed, rx, cm, sp), (cc, cd) in codec_obj.items():
        if codec == "uncoded_fp32":
            pc, pd = per_obj[(lvl, seed, rx, cm, sp)]
            max_fp32_cross_diff = max(
                max_fp32_cross_diff,
                float(np.max(np.abs(cc - pc))),
                float(np.max(np.abs(cd - pd))),
            )
    check(
        max_fp32_cross_diff <= 1e-12,
        f"FP32 cross-file mismatch: {max_fp32_cross_diff}",
    )

    # 3. Load factorial_results_5seed.csv for accuracy + exact parity verification
    r26_fact = {}
    with (R26_DIR / "factorial_results_5seed.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            seed_k = "5seed_agg" if row["seed"] == "5seed_agg" else int(row["seed"])
            key = (row["level"], seed_k, row["receiver"], row["cal_mode"], row["spacing"])
            r26_fact[key] = row
    check(len(r26_fact) == 576, f"Unexpected factorial row count: {len(r26_fact)}")

    return per_obj, codec_obj, r26_fact, input_shas, max_fp32_cross_diff


def run_step1_repro_parity(per_obj, r26_fact, h16, boot):
    """Step A (Section 3.1): Full 576-row exact recomputation & parity verification + raw nat / accuracy export."""
    rows_out = []
    max_diffs = {
        "nats1": 0.0,
        "nats2": 0.0,
        "nats3": 0.0,
        "kappa3": 0.0,
        "V_AAA": 0.0,
        "frozen_global_full_minus_six": 0.0,
        "frozen_global_full_minus_static": 0.0,
        "frozen_level_full_minus_six": 0.0,
        "frozen_level_full_minus_static": 0.0,
    }

    for lvl in LEVELS:
        w_lvl = FROZEN_W_TIERED[lvl]
        for rx in RECEIVERS:
            for cm in CAL_MODES:
                for sp in SPACINGS:
                    # Per-seed + 5seed_agg
                    seed_items = [
                        (s, per_obj[(lvl, s, rx, cm, sp)][0], per_obj[(lvl, s, rx, cm, sp)][1])
                        for s in SEEDS
                    ]
                    cal_agg = np.mean([x[1] for x in seed_items], axis=0)
                    dev_agg = np.mean([x[2] for x in seed_items], axis=0)
                    seed_items.append(("5seed_agg", cal_agg, dev_agg))

                    for seed_tag, cal_u_obj, dev_u_obj in seed_items:
                        ref = r26_fact[(lvl, seed_tag, rx, cm, sp)]
                        cal_m = cal_u_obj.mean(axis=0)
                        dev_m = dev_u_obj.mean(axis=0)
                        u1_c = float(cal_m[[1, 2, 4]].mean())
                        u1_d = float(dev_m[[1, 2, 4]].mean())
                        u2_d = float(dev_m[[3, 5, 6]].mean())
                        u3_d = float(dev_m[7])
                        k_raw_d = float(dev_m @ SIGNS)
                        u_norm_c = cal_m / u1_c
                        u_norm_d = dev_m / u1_d
                        k3_d = float(u_norm_d @ SIGNS)
                        p_avg = 0.5 * (P[0] + P[1])
                        v_aaa = float(u_norm_d @ p_avg)

                        # Evaluate both frozen global w=0.23 and frozen level w
                        evals = {}
                        for tag, w_val in (("global", FROZEN_W_GLOBAL), ("level", w_lvl)):
                            _, _, fc_n = action_utilities_vec(u_norm_c, w_val, "110")
                            _, aab_d_n, fd_n = action_utilities_vec(u_norm_d, w_val, "110")
                            dc_n = P @ fc_n
                            dv_n = P @ fd_n
                            st_r = np.full(2, 1.0 if dc_n.sum() >= 0.0 else 0.0)
                            fl_r, sx_r, sh_r = fast_exact_rates(h16, dc_n[None, :])
                            fl_r, sx_r, sh_r = fl_r[0], sx_r[0], sh_r[0]
                            or_r = (dv_n >= 0.0).astype(np.float64)

                            base_n = P @ aab_d_n
                            v_st = float((base_n + st_r * dv_n).mean())
                            v_sx = float((base_n + sx_r * dv_n).mean())
                            v_fl = float((base_n + fl_r * dv_n).mean())
                            v_or = float((base_n + or_r * dv_n).mean())

                            # Raw nat direct evaluation (verify exact u1_d scaling!)
                            _, _, fc_r = action_utilities_vec(cal_m, w_val, "110")
                            _, aab_d_r, fd_r = action_utilities_vec(dev_m, w_val, "110")
                            dc_r = P @ fc_r
                            dv_r = P @ fd_r
                            st_r_nat = np.full(2, 1.0 if dc_r.sum() >= 0.0 else 0.0)
                            fl_r_nat, sx_r_nat, _ = fast_exact_rates(h16, dc_r[None, :])
                            fl_r_nat, sx_r_nat = fl_r_nat[0], sx_r_nat[0]
                            or_r_nat = (dv_r >= 0.0).astype(np.float64)
                            base_r = P @ aab_d_r
                            u_st_nat = float((base_r + st_r_nat * dv_r).mean())
                            u_sx_nat = float((base_r + sx_r_nat * dv_r).mean())
                            u_fl_nat = float((base_r + fl_r_nat * dv_r).mean())
                            u_or_nat = float((base_r + or_r_nat * dv_r).mean())

                            check(
                                abs((u_fl_nat - u_st_nat) - u1_d * (v_fl - v_st)) <= 1e-12,
                                "Raw nat vs u1 * norm mismatch",
                            )
                            evals[tag] = dict(
                                fmsx_norm=v_fl - v_sx,
                                fmst_norm=v_fl - v_st,
                                omst_norm=v_or - v_st,
                                fmsx_nat=u_fl_nat - u_sx_nat,
                                fmst_nat=u_fl_nat - u_st_nat,
                                omst_nat=u_or_nat - u_st_nat,
                            )

                        # Compare against R26 factorial_results_5seed.csv
                        max_diffs["nats1"] = max(max_diffs["nats1"], abs(u1_d - float(ref["nats1"])))
                        max_diffs["nats2"] = max(max_diffs["nats2"], abs(u2_d - float(ref["nats2"])))
                        max_diffs["nats3"] = max(max_diffs["nats3"], abs(u3_d - float(ref["nats3"])))
                        max_diffs["kappa3"] = max(max_diffs["kappa3"], abs(k3_d - float(ref["kappa3"])))
                        max_diffs["V_AAA"] = max(max_diffs["V_AAA"], abs(v_aaa - float(ref["V_AAA"])))
                        max_diffs["frozen_global_full_minus_six"] = max(
                            max_diffs["frozen_global_full_minus_six"],
                            abs(evals["global"]["fmsx_norm"] - float(ref["frozen_w_global_full_minus_six"])),
                        )
                        max_diffs["frozen_global_full_minus_static"] = max(
                            max_diffs["frozen_global_full_minus_static"],
                            abs(evals["global"]["fmst_norm"] - float(ref["frozen_w_global_full_minus_static"])),
                        )
                        max_diffs["frozen_level_full_minus_six"] = max(
                            max_diffs["frozen_level_full_minus_six"],
                            abs(evals["level"]["fmsx_norm"] - float(ref["frozen_w_level_full_minus_six"])),
                        )
                        max_diffs["frozen_level_full_minus_static"] = max(
                            max_diffs["frozen_level_full_minus_static"],
                            abs(evals["level"]["fmst_norm"] - float(ref["frozen_w_level_full_minus_static"])),
                        )

                        rows_out.append(
                            dict(
                                level=lvl,
                                seed=str(seed_tag),
                                receiver=rx,
                                cal_mode=cm,
                                spacing=sp,
                                acc1=float(ref["acc1"]),
                                acc2=float(ref["acc2"]),
                                acc3=float(ref["acc3"]),
                                nats1=u1_d,
                                nats2=u2_d,
                                nats3=u3_d,
                                K_raw_nat=k_raw_d,
                                kappa3=k3_d,
                                V_AAA=v_aaa,
                                w_global=FROZEN_W_GLOBAL,
                                global_full_minus_static_norm=evals["global"]["fmst_norm"],
                                global_full_minus_six_norm=evals["global"]["fmsx_norm"],
                                global_oracle_minus_static_norm=evals["global"]["omst_norm"],
                                global_full_minus_static_nat=evals["global"]["fmst_nat"],
                                global_full_minus_six_nat=evals["global"]["fmsx_nat"],
                                global_oracle_minus_static_nat=evals["global"]["omst_nat"],
                                w_tiered=w_lvl,
                                tiered_full_minus_static_norm=evals["level"]["fmst_norm"],
                                tiered_full_minus_six_norm=evals["level"]["fmsx_norm"],
                                tiered_oracle_minus_static_norm=evals["level"]["omst_norm"],
                                tiered_full_minus_static_nat=evals["level"]["fmst_nat"],
                                tiered_full_minus_six_nat=evals["level"]["fmsx_nat"],
                                tiered_oracle_minus_static_nat=evals["level"]["omst_nat"],
                            )
                        )

    overall_max = max(max_diffs.values())
    # per_object_utilities.csv.gz was exported at %.10g (10 sig figs -> ~5e-10 rounding floor)
    check(overall_max <= 1e-9, f"R26 reproduction parity failed: max_diff={overall_max}")
    return rows_out, max_diffs


def evaluate_policy_cell(cal_u_obj, dev_u_obj, w_val, pair_label, h16, boot):
    """
    Evaluate a single (cal_u_obj, dev_u_obj, w_val, pair_label) cell in BOTH raw nats
    and u1-normalized units with exact K-theory checks and 10,000-draw paired object-clustered CIs.
    """
    cal_m = cal_u_obj.mean(axis=0)
    dev_m = dev_u_obj.mean(axis=0)

    u1_c = float(cal_m[[1, 2, 4]].mean())
    u1_d = float(dev_m[[1, 2, 4]].mean())
    check(u1_c > 0.0 and u1_d > 0.0, "Non-positive singleton utility")
    check(float(np.ptp(cal_m[[1, 2, 4]])) <= 1e-10, "Cal singleton symmetry broken")
    check(float(np.ptp(dev_m[[1, 2, 4]])) <= 1e-10, "Dev singleton symmetry broken")

    # Verify K(f) == K(u) identically (independent of w and pair_label)
    aaa_c, aab_c, f_c = action_utilities_vec(cal_m, w_val, pair_label)
    aaa_d, aab_d, f_d = action_utilities_vec(dev_m, w_val, pair_label)
    k_u_cal = float(cal_m @ SIGNS)
    k_f_cal = float(f_c @ SIGNS)
    k_u_dev = float(dev_m @ SIGNS)
    k_f_dev = float(f_d @ SIGNS)
    k_aab_dev = float(aab_d @ SIGNS)
    check(abs(k_aab_dev) <= 1e-13, f"AAB 3rd-order interaction non-zero: {k_aab_dev}")
    check(abs(k_f_dev - k_u_dev) <= 1e-13, f"K(f) != K(u): {k_f_dev} vs {k_u_dev}")

    # Exact Delta_L, Delta_H in raw nats
    dc = P @ f_c  # (2,)
    dv = P @ f_d  # (2,)
    id_err_nat = abs((dv[1] - dv[0]) - k_f_dev / 16.0)
    id_err_cal = abs((dc[1] - dc[0]) - k_f_cal / 16.0)
    check(id_err_nat <= 1e-13 and id_err_cal <= 1e-13, f"K/16 identity error: {id_err_nat}")

    # Normalized quantities
    u_norm_c = cal_m / u1_c
    u_norm_d = dev_m / u1_d
    k3_cal = k_u_cal / u1_c
    k3_dev = k_u_dev / u1_d
    dc_n = dc / u1_c
    dv_n = dv / u1_d
    id_err_norm = abs((dv_n[1] - dv_n[0]) - k3_dev / 16.0)
    check(id_err_norm <= 1e-13, f"Normalized K/16 error: {id_err_norm}")

    # Calibration-only switching interval prediction (exact closed form)
    pmask, amask, _ = PAIR_SPECS[pair_label]
    idx_p = np.arange(8) & pmask
    idx_a = np.arange(8) & amask
    b_cal = P @ (cal_m - cal_m[idx_p])  # base_e on cal
    s_cal = P @ cal_m[idx_a]            # slope_e = 0.5 * u1_c on cal
    check(abs(s_cal[0] - 0.5 * u1_c) <= 1e-13 and abs(s_cal[1] - 0.5 * u1_c) <= 1e-13, "Cal slope mismatch")
    w_L_cal, w_H_cal = float(b_cal[0] / s_cal[0]), float(b_cal[1] / s_cal[1])
    w_lo_cal, w_hi_cal = min(w_L_cal, w_H_cal), max(w_L_cal, w_H_cal)
    w_width_cal = w_hi_cal - w_lo_cal
    check(abs(w_width_cal - abs(k3_cal) / 8.0) <= 1e-13, "Cal interval width != |kappa3|/8")

    # Dev realized switching interval
    b_dev = P @ (dev_m - dev_m[idx_p])
    s_dev = P @ dev_m[idx_a]
    w_L_dev, w_H_dev = float(b_dev[0] / s_dev[0]), float(b_dev[1] / s_dev[1])
    w_lo_dev, w_hi_dev = min(w_L_dev, w_H_dev), max(w_L_dev, w_H_dev)
    w_width_dev = w_hi_dev - w_lo_dev
    check(abs(w_width_dev - abs(k3_dev) / 8.0) <= 1e-13, "Dev interval width != |kappa3|/8")

    # Verify exact AAB invariance across Env L & Env H
    aab_e_dev = P @ aab_d
    aab_inv_err = abs(aab_e_dev[1] - aab_e_dev[0])
    check(aab_inv_err <= 1e-13, f"AAB expected utility differed across Env L/H: {aab_inv_err}")

    # Policies frozen strictly on calibration dc (scale-invariant deterministic AAA-on-tie)
    dc_tol = TIE_TOL * float(np.abs(dc).max())
    dv_tol = TIE_TOL * float(np.abs(dv).max())
    static_cal_is_aaa = bool(dc.sum() >= -dc_tol)
    static_dev_is_aaa = bool(dv.sum() >= -dv_tol)
    static_r = np.full(2, 1.0 if static_cal_is_aaa else 0.0)
    best_fixed_dev_r = np.full(2, 1.0 if static_dev_is_aaa else 0.0)
    full_r, six_r, shuf_r = fast_exact_rates(h16, dc[None, :])
    full_r, six_r, shuf_r = full_r[0], six_r[0], shuf_r[0]
    oracle_r = (dv >= -dv_tol).astype(np.float64)

    # Expected utilities in raw nats
    base_dev = P @ aab_d
    u_static_nat = float((base_dev + static_r * dv).mean())
    u_bestfixed_dev_nat = float((base_dev + best_fixed_dev_r * dv).mean())
    u_six_nat = float((base_dev + six_r * dv).mean())
    u_full_nat = float((base_dev + full_r * dv).mean())
    u_shuf_nat = float((base_dev + shuf_r * dv).mean())
    u_oracle_nat = float((base_dev + oracle_r * dv).mean())

    # Exact gross ceiling theorem check (against Dev Best Fixed!)
    same_sign_dev = bool(dv[0] * dv[1] >= 0.0)
    ceiling_theory_nat = 0.0 if same_sign_dev else 0.5 * min(abs(float(dv[0])), abs(float(dv[1])))
    ceiling_actual_nat = u_oracle_nat - u_bestfixed_dev_nat
    ceiling_err_nat = abs(ceiling_actual_nat - ceiling_theory_nat)
    check(ceiling_err_nat <= 1e-13, f"Ceiling theorem error: {ceiling_err_nat}")

    fmst_nat = u_full_nat - u_static_nat
    fmbf_nat = u_full_nat - u_bestfixed_dev_nat
    fmsx_nat = u_full_nat - u_six_nat
    omst_nat = u_oracle_nat - u_static_nat
    fmsh_nat = u_full_nat - u_shuf_nat
    shuf_rem_pct = (100.0 * fmsh_nat / fmsx_nat) if fmsx_nat > 1e-14 else None
    full_over_oracle = (fmbf_nat / ceiling_actual_nat) if ceiling_actual_nat > 1e-14 else None

    # Normalized expected utilities
    v_static = u_static_nat / u1_d
    v_bestfixed_dev = u_bestfixed_dev_nat / u1_d
    v_six = u_six_nat / u1_d
    v_full = u_full_nat / u1_d
    v_shuf = u_shuf_nat / u1_d
    v_oracle = u_oracle_nat / u1_d
    v_aaa = float(u_norm_d @ (0.5 * (P[0] + P[1])))

    # Paired 10,000-draw object-clustered bootstrap on dev_u_obj (frozen cal policies!)
    b_raw = boot @ dev_u_obj  # (10000, 8)
    b_u1 = b_raw[:, [1, 2, 4]].mean(axis=1)
    ok = b_u1 > 1e-12
    b_raw_ok = b_raw[ok]
    b_u1_ok = b_u1[ok]
    b_norm = b_raw_ok / b_u1_ok[:, None]

    b_k_raw = b_raw_ok @ SIGNS
    b_k3 = b_norm @ SIGNS
    _, b_aab, b_f = action_utilities_vec(b_raw_ok, w_val, pair_label)
    b_dv = b_f @ P.T  # (B, 2)
    b_base = b_aab @ P.T

    b_u_st = (b_base + b_dv * static_r[None, :]).mean(axis=1)
    b_u_bf = (b_base + b_dv * (b_dv.sum(axis=1, keepdims=True) >= 0.0)).mean(axis=1)
    b_u_sx = (b_base + b_dv * six_r[None, :]).mean(axis=1)
    b_u_fl = (b_base + b_dv * full_r[None, :]).mean(axis=1)
    b_u_or = (b_base + b_dv * (b_dv >= 0.0)).mean(axis=1)

    b_fmst_nat = b_u_fl - b_u_st
    b_fmbf_nat = b_u_fl - b_u_bf
    b_fmsx_nat = b_u_fl - b_u_sx
    b_ombf_nat = b_u_or - b_u_bf

    b_fmst_norm = b_fmst_nat / b_u1_ok
    b_fmsx_norm = b_fmsx_nat / b_u1_ok
    b_ombf_norm = b_ombf_nat / b_u1_ok

    # Bootstrap switching interval endpoints w_L_dev, w_H_dev
    b_base_p = (b_raw_ok - b_raw_ok[:, idx_p]) @ P.T  # (B, 2)
    b_slope_a = b_raw_ok[:, idx_a] @ P.T              # (B, 2)
    b_wL = b_base_p[:, 0] / b_slope_a[:, 0]
    b_wH = b_base_p[:, 1] / b_slope_a[:, 1]

    def _ci(arr):
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return float(lo), float(hi)

    k_raw_ci = _ci(b_k_raw)
    k3_ci = _ci(b_k3)
    fmst_nat_ci = _ci(b_fmst_nat)
    fmbf_nat_ci = _ci(b_fmbf_nat)
    fmsx_nat_ci = _ci(b_fmsx_nat)
    ombf_nat_ci = _ci(b_ombf_nat)
    fmst_norm_ci = _ci(b_fmst_norm)
    fmsx_norm_ci = _ci(b_fmsx_norm)
    ombf_norm_ci = _ci(b_ombf_norm)
    wL_ci = _ci(b_wL)
    wH_ci = _ci(b_wH)

    pred_dir_cal = "L:AAB,H:AAA" if k_f_cal > 0 else ("L:AAA,H:AAB" if k_f_cal < 0 else "flat")
    real_dir_dev = "L:AAB,H:AAA" if k_f_dev > 0 else ("L:AAA,H:AAB" if k_f_dev < 0 else "flat")

    return dict(
        pair_chosen=pair_label,
        w=float(w_val),
        nats1=u1_d,
        nats2_adj=float(0.5 * (dev_m[6] + dev_m[3])),
        nats2_wide=float(dev_m[5]),
        nats2=float(dev_m[[3, 5, 6]].mean()),
        nats3=float(dev_m[7]),
        K_raw_nat=k_u_dev,
        K_raw_ci95_lo=k_raw_ci[0],
        K_raw_ci95_hi=k_raw_ci[1],
        kappa3=k3_dev,
        kappa3_ci95_lo=k3_ci[0],
        kappa3_ci95_hi=k3_ci[1],
        V_AAA=v_aaa,
        Delta_L_cal_nat=float(dc[0]),
        Delta_H_cal_nat=float(dc[1]),
        Delta_L_dev_nat=float(dv[0]),
        Delta_H_dev_nat=float(dv[1]),
        Delta_L_dev_norm=float(dv_n[0]),
        Delta_H_dev_norm=float(dv_n[1]),
        same_sign_dev=same_sign_dev,
        static_cal_is_aaa=static_cal_is_aaa,
        static_dev_is_aaa=static_dev_is_aaa,
        static_cal_matches_dev=(static_cal_is_aaa == static_dev_is_aaa),
        U_Static_nat=u_static_nat,
        U_BestFixedDev_nat=u_bestfixed_dev_nat,
        U_Six_nat=u_six_nat,
        U_Full_nat=u_full_nat,
        U_Shuffled_nat=u_shuf_nat,
        U_Oracle_nat=u_oracle_nat,
        Full_minus_Static_nat=fmst_nat,
        Full_minus_Static_nat_ci95_lo=fmst_nat_ci[0],
        Full_minus_Static_nat_ci95_hi=fmst_nat_ci[1],
        Full_minus_BestFixedDev_nat=fmbf_nat,
        Full_minus_BestFixedDev_nat_ci95_lo=fmbf_nat_ci[0],
        Full_minus_BestFixedDev_nat_ci95_hi=fmbf_nat_ci[1],
        Full_minus_Six_nat=fmsx_nat,
        Full_minus_Six_nat_ci95_lo=fmsx_nat_ci[0],
        Full_minus_Six_nat_ci95_hi=fmsx_nat_ci[1],
        Oracle_minus_Static_nat=omst_nat,
        Oracle_minus_BestFixedDev_nat=ceiling_actual_nat,
        Oracle_minus_BestFixedDev_nat_ci95_lo=ombf_nat_ci[0],
        Oracle_minus_BestFixedDev_nat_ci95_hi=ombf_nat_ci[1],
        Peak_Oracle_K64_nat=abs(k_u_dev) / 64.0,
        Full_over_Oracle_eff=full_over_oracle,
        Shuffle_removed_pct=shuf_rem_pct,
        V_Static_norm=v_static,
        V_Six_norm=v_six,
        V_Full_norm=v_full,
        V_Oracle_norm=v_oracle,
        Full_minus_Static_norm=v_full - v_static,
        Full_minus_Static_norm_ci95_lo=fmst_norm_ci[0],
        Full_minus_Static_norm_ci95_hi=fmst_norm_ci[1],
        Full_minus_Six_norm=v_full - v_six,
        Full_minus_Six_norm_ci95_lo=fmsx_norm_ci[0],
        Full_minus_Six_norm_ci95_hi=fmsx_norm_ci[1],
        Oracle_minus_BestFixedDev_norm=v_oracle - v_bestfixed_dev,
        Oracle_minus_BestFixedDev_norm_ci95_lo=ombf_norm_ci[0],
        Oracle_minus_BestFixedDev_norm_ci95_hi=ombf_norm_ci[1],
        w_L_cal=w_L_cal,
        w_H_cal=w_H_cal,
        w_lo_cal=w_lo_cal,
        w_hi_cal=w_hi_cal,
        w_width_cal=w_width_cal,
        w_mid_cal=0.5 * (w_lo_cal + w_hi_cal),
        pred_dir_cal=pred_dir_cal,
        w_in_cal_interval=bool(w_lo_cal < w_val < w_hi_cal),
        w_L_dev=w_L_dev,
        w_H_dev=w_H_dev,
        w_L_dev_ci95_lo=wL_ci[0],
        w_L_dev_ci95_hi=wL_ci[1],
        w_H_dev_ci95_lo=wH_ci[0],
        w_H_dev_ci95_hi=wH_ci[1],
        w_lo_dev=w_lo_dev,
        w_hi_dev=w_hi_dev,
        w_width_dev=w_width_dev,
        real_dir_dev=real_dir_dev,
        w_in_dev_interval=bool(w_lo_dev < w_val < w_hi_dev),
        pred_sign_match_L=bool((dc[0] >= 0.0) == (dv[0] >= 0.0)),
        pred_sign_match_H=bool((dc[1] >= 0.0) == (dv[1] >= 0.0)),
        id_err_nat=id_err_nat,
        id_err_norm=id_err_norm,
        ceiling_err_nat=ceiling_err_nat,
        aab_inv_err_nat=aab_inv_err,
        k_aab_err=abs(k_aab_dev),
    )


def build_per_subset_receiver(cand_dict):
    """
    Strictly on calibration mean (raw nats across 100 objects), pick best receiver
    for each non-empty mask m in 1..7. Apply identical frozen choice to cal and dev.
    cand_dict: {rx_name: (cal_100x8, dev_100x8)}
    """
    rx_names = list(cand_dict.keys())
    cal_out = np.zeros((100, 8), dtype=np.float64)
    dev_out = np.zeros((100, 8), dtype=np.float64)
    chosen = []
    cal_margins = {}
    code_map = {"feature_avg": "F", "common_pose": "C", "indep_pose": "I", "wrong_pose": "W"}
    for m in range(1, 8):
        means = [(float(cand_dict[r][0][:, m].mean()), r) for r in rx_names]
        means.sort(key=lambda x: (-x[0], x[1]))
        best_r = means[0][1]
        chosen.append(code_map[best_r])
        cal_out[:, m] = cand_dict[best_r][0][:, m]
        dev_out[:, m] = cand_dict[best_r][1][:, m]
        if len(means) >= 2:
            cal_margins[MASK_LABELS[m]] = dict(
                chosen=best_r,
                best_cal_nat=means[0][0],
                runner_up=means[1][1],
                margin_cal_nat=means[0][0] - means[1][0],
            )
    return cal_out, dev_out, "".join(chosen), cal_margins


def choose_best_pair_on_cal(cal_u_obj):
    """
    Strictly on calibration data, choose optimal view pair p* in {110, 101, 011}
    maximizing expected AAB utility (equivalently maximizing u_cal(p), since
    P_e(p) = 0.375 and u_cal(singletons) are identical across all 3 pairs in both envs).
    Also verify directly for all w in W_SWEEP that AAB(p*) dominates all other pairs in both Env L & Env H.
    """
    cal_m = cal_u_obj.mean(axis=0)
    scores = []
    for plabel in ("110", "101", "011"):
        pmask, amask, _ = PAIR_SPECS[plabel]
        # Expected AAB at w=0 (since w * E[u(aux)] is identical across pairs)
        e_aab = P @ cal_m[np.arange(8) & pmask]
        check(abs(e_aab[0] - e_aab[1]) <= 1e-13, f"Pair {plabel} env dependence")
        scores.append((float(e_aab[0]), plabel))
    scores.sort(key=lambda x: (-x[0], x[1]))
    best_p = scores[0][1]
    # Direct 4-action dominance check on cal across all w in [0.01, 0.50]
    best_pmask, best_amask, _ = PAIR_SPECS[best_p]
    for plabel in ("110", "101", "011"):
        if plabel == best_p:
            continue
        pm, am, _ = PAIR_SPECS[plabel]
        diff_e = P @ (cal_m[np.arange(8) & best_pmask] - cal_m[np.arange(8) & pm])
        check(np.all(diff_e >= -1e-12), f"Pair {best_p} failed dominance over {plabel}")
    return best_p, {lbl: sc for sc, lbl in scores}


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    boot, boot_sha = build_bootstrap()
    h16 = build_h16_exact()
    per_obj, codec_obj, r26_fact, input_shas, max_fp32_cross_diff = load_r26_data()

    # Step 1: Full 576-row exact recomputation & parity verification
    repro_rows, parity_diffs = run_step1_repro_parity(per_obj, r26_fact, h16, boot)
    write_csv(OUT_DIR / "r43_repro_parity.csv", repro_rows)

    # Step 2 & 3: Strong Per-Subset Receiver Control, Pair Freedom, FP32 vs INT8, & Exact K Theory
    main_rows = []
    per_seed_rows = []
    w_sweep_rows = []
    selection_audit = {}
    max_theory_errs = {
        "id_err_nat": 0.0,
        "id_err_norm": 0.0,
        "ceiling_err_nat": 0.0,
        "aab_inv_err_nat": 0.0,
        "k_aab_err": 0.0,
    }

    for codec in ("uncoded_fp32", "uncoded_full768_int8"):
        for lvl in LEVELS:
            for cm in CAL_MODES:
                # Gather 5-seed pooled and per-seed (cal, dev) arrays
                seed_cands_2 = []
                for s in SEEDS:
                    c2 = {
                        "feature_avg": codec_obj[(codec, lvl, s, "feature_avg", cm, "60")],
                        "common_pose": codec_obj[(codec, lvl, s, "common_pose", cm, "60")],
                    }
                    seed_cands_2.append((s, c2))

                agg_cands_2 = {
                    rx: (
                        np.mean([c2[rx][0] for _, c2 in seed_cands_2], axis=0),
                        np.mean([c2[rx][1] for _, c2 in seed_cands_2], axis=0),
                    )
                    for rx in ("feature_avg", "common_pose")
                }
                str2_cal, str2_dev, pick2_str, margins2 = build_per_subset_receiver(agg_cands_2)

                rx_suite = [
                    ("feature_avg", agg_cands_2["feature_avg"][0], agg_cands_2["feature_avg"][1], "FFFFFFF"),
                    ("common_pose", agg_cands_2["common_pose"][0], agg_cands_2["common_pose"][1], "CCCCCCC"),
                    ("strong_rx_fa_cp", str2_cal, str2_dev, pick2_str),
                ]

                # On FP32, also add 4-way sensitivity receiver {feature_avg, common_pose, indep_pose, wrong_pose}
                if codec == "uncoded_fp32":
                    agg_cands_4 = {
                        rx: (
                            np.mean([per_obj[(lvl, s, rx, cm, "60")][0] for s in SEEDS], axis=0),
                            np.mean([per_obj[(lvl, s, rx, cm, "60")][1] for s in SEEDS], axis=0),
                        )
                        for rx in RECEIVERS
                    }
                    str4_cal, str4_dev, pick4_str, margins4 = build_per_subset_receiver(agg_cands_4)
                    rx_suite.append(("strong_rx_all4", str4_cal, str4_dev, pick4_str))
                    selection_audit[f"{codec}|{lvl}|{cm}|all4"] = dict(
                        pick_mask=pick4_str, margins=margins4
                    )

                selection_audit[f"{codec}|{lvl}|{cm}|fa_cp"] = dict(
                    pick_mask=pick2_str, margins=margins2
                )

                for rx_name, cal_agg, dev_agg, pick_mask in rx_suite:
                    best_p, pair_scores = choose_best_pair_on_cal(cal_agg)

                    # Accuracy metadata from R26 (pure receivers on FP32; N/A for mixed or INT8)
                    if codec == "uncoded_fp32" and rx_name in ("feature_avg", "common_pose"):
                        ref_r = r26_fact[(lvl, "5seed_agg", rx_name, cm, "60")]
                        acc1_v, acc2_v, acc3_v = float(ref_r["acc1"]), float(ref_r["acc2"]), float(ref_r["acc3"])
                    else:
                        acc1_v = acc2_v = acc3_v = None

                    for pair_mode, plabel in (("adj_110", "110"), ("opt_pair_cal", best_p)):
                        # Compute exact cal midpoint first for diagnostic row
                        tmp0 = evaluate_policy_cell(cal_agg, dev_agg, FROZEN_W_GLOBAL, plabel, h16, boot)
                        w_mid_cal = tmp0["w_mid_cal"]

                        w_regimes = [
                            ("global_w023", FROZEN_W_GLOBAL),
                            ("tiered_w016_023", FROZEN_W_TIERED[lvl]),
                            ("diag_cal_mid", w_mid_cal),
                        ]
                        for w_regime, w_val in w_regimes:
                            ev = evaluate_policy_cell(cal_agg, dev_agg, w_val, plabel, h16, boot)
                            for ek in max_theory_errs:
                                max_theory_errs[ek] = max(max_theory_errs[ek], ev[ek])

                            # Per-seed robustness check (strictly within-seed cal selection!)
                            seed_fmst_list = []
                            seed_fmsx_list = []
                            seed_pick_match = 0
                            seed_pair_match = 0
                            for s, c2 in seed_cands_2:
                                if rx_name == "feature_avg":
                                    sc_s, sd_s, pk_s = c2["feature_avg"][0], c2["feature_avg"][1], "FFFFFFF"
                                elif rx_name == "common_pose":
                                    sc_s, sd_s, pk_s = c2["common_pose"][0], c2["common_pose"][1], "CCCCCCC"
                                elif rx_name == "strong_rx_fa_cp":
                                    sc_s, sd_s, pk_s, _ = build_per_subset_receiver(c2)
                                else:
                                    c4_s = {r: per_obj[(lvl, s, r, cm, "60")] for r in RECEIVERS}
                                    sc_s, sd_s, pk_s, _ = build_per_subset_receiver(c4_s)
                                bp_s, _ = choose_best_pair_on_cal(sc_s)
                                pl_s = "110" if pair_mode == "adj_110" else bp_s
                                if pk_s == pick_mask:
                                    seed_pick_match += 1
                                if pl_s == plabel:
                                    seed_pair_match += 1
                                # Evaluate exact point values for this seed
                                cal_ms = sc_s.mean(axis=0)
                                dev_ms = sd_s.mean(axis=0)
                                if w_regime == "diag_cal_mid":
                                    pm_s, am_s, _ = PAIR_SPECS[pl_s]
                                    bs = P @ (cal_ms - cal_ms[np.arange(8) & pm_s])
                                    ss = P @ cal_ms[np.arange(8) & am_s]
                                    w_s = float(0.5 * (bs[0] / ss[0] + bs[1] / ss[1]))
                                else:
                                    w_s = w_val
                                _, _, fcs = action_utilities_vec(cal_ms, w_s, pl_s)
                                _, aab_ds, fds = action_utilities_vec(dev_ms, w_s, pl_s)
                                dcs = P @ fcs
                                dvs = P @ fds
                                dcs_tol = TIE_TOL * float(np.abs(dcs).max())
                                str_s = np.full(2, 1.0 if dcs.sum() >= -dcs_tol else 0.0)
                                flr_s, sxr_s, _ = fast_exact_rates(h16, dcs[None, :])
                                flr_s, sxr_s = flr_s[0], sxr_s[0]
                                base_ds = P @ aab_ds
                                u_st_s = float((base_ds + str_s * dvs).mean())
                                u_sx_s = float((base_ds + sxr_s * dvs).mean())
                                u_fl_s = float((base_ds + flr_s * dvs).mean())
                                fmst_s = u_fl_s - u_st_s
                                fmsx_s = u_fl_s - u_sx_s
                                seed_fmst_list.append(fmst_s)
                                seed_fmsx_list.append(fmsx_s)
                                if w_regime in ("global_w023", "tiered_w016_023"):
                                    per_seed_rows.append(
                                        dict(
                                            codec=codec,
                                            level=lvl,
                                            cal_mode=cm,
                                            receiver=rx_name,
                                            pair_mode=pair_mode,
                                            w_regime=w_regime,
                                            seed=s,
                                            pick_mask=pk_s,
                                            pair_chosen=pl_s,
                                            w=w_s,
                                            K_raw_nat=float(dev_ms @ SIGNS),
                                            Full_minus_Static_nat=fmst_s,
                                            Full_minus_Six_nat=fmsx_s,
                                            Oracle_minus_BestFixedDev_nat=(
                                                0.0
                                                if dvs[0] * dvs[1] >= 0.0
                                                else 0.5 * min(abs(float(dvs[0])), abs(float(dvs[1])))
                                            ),
                                        )
                                    )

                            row = dict(
                                codec=codec,
                                level=lvl,
                                cal_mode=cm,
                                receiver=rx_name,
                                pick_mask=pick_mask,
                                pair_mode=pair_mode,
                                w_regime=w_regime,
                                acc1=acc1_v,
                                acc2=acc2_v,
                                acc3=acc3_v,
                                seeds_pick_match=seed_pick_match,
                                seeds_pair_match=seed_pair_match,
                                seeds_full_gt_static=int(sum(x > 1e-12 for x in seed_fmst_list)),
                                seeds_full_gt_six=int(sum(x > 1e-12 for x in seed_fmsx_list)),
                                seed_fmst_nat_min=float(min(seed_fmst_list)),
                                seed_fmst_nat_max=float(max(seed_fmst_list)),
                                seed_fmst_nat_mean=float(np.mean(seed_fmst_list)),
                                seed_fmst_nat_std=float(np.std(seed_fmst_list, ddof=1)),
                            )
                            row.update(ev)
                            main_rows.append(row)

                        # Fine w-sweep (0.01..0.50) for FP32 & INT8 primary receivers
                        if rx_name in ("feature_avg", "common_pose", "strong_rx_fa_cp"):
                            cal_m = cal_agg.mean(axis=0)
                            dev_m = dev_agg.mean(axis=0)
                            pm, am, _ = PAIR_SPECS[plabel]
                            idx_p = np.arange(8) & pm
                            idx_a = np.arange(8) & am
                            fc_arr = cal_m[None, :] - (cal_m[idx_p][None, :] + W_SWEEP[:, None] * cal_m[idx_a][None, :])
                            fd_arr = dev_m[None, :] - (dev_m[idx_p][None, :] + W_SWEEP[:, None] * dev_m[idx_a][None, :])
                            aab_d_arr = dev_m[idx_p][None, :] + W_SWEEP[:, None] * dev_m[idx_a][None, :]
                            dc_arr = fc_arr @ P.T
                            dv_arr = fd_arr @ P.T
                            st_arr = np.broadcast_to((dc_arr.sum(axis=1) >= 0.0)[:, None].astype(np.float64), dc_arr.shape)
                            bf_arr = np.broadcast_to((dv_arr.sum(axis=1) >= 0.0)[:, None].astype(np.float64), dv_arr.shape)
                            fl_arr, sx_arr, sh_arr = fast_exact_rates(h16, dc_arr)
                            or_arr = (dv_arr >= 0.0).astype(np.float64)
                            base_arr = aab_d_arr @ P.T
                            u_st = (base_arr + st_arr * dv_arr).mean(axis=1)
                            u_bf = (base_arr + bf_arr * dv_arr).mean(axis=1)
                            u_sx = (base_arr + sx_arr * dv_arr).mean(axis=1)
                            u_fl = (base_arr + fl_arr * dv_arr).mean(axis=1)
                            u_or = (base_arr + or_arr * dv_arr).mean(axis=1)
                            for wi, wv in enumerate(W_SWEEP):
                                w_sweep_rows.append(
                                    dict(
                                        codec=codec,
                                        level=lvl,
                                        cal_mode=cm,
                                        receiver=rx_name,
                                        pick_mask=pick_mask,
                                        pair_mode=pair_mode,
                                        pair_chosen=plabel,
                                        w=round(float(wv), 2),
                                        Delta_L_nat=float(dv_arr[wi, 0]),
                                        Delta_H_nat=float(dv_arr[wi, 1]),
                                        Oracle_ceiling_nat=float(u_or[wi] - u_bf[wi]),
                                        Full_minus_Static_nat=float(u_fl[wi] - u_st[wi]),
                                        Full_minus_BestFixed_nat=float(u_fl[wi] - u_bf[wi]),
                                        Six_minus_Static_nat=float(u_sx[wi] - u_st[wi]),
                                        Full_minus_Six_nat=float(u_fl[wi] - u_sx[wi]),
                                    )
                                )

    write_csv(OUT_DIR / "r43_strong_rx_main.csv", main_rows)
    write_csv(OUT_DIR / "r43_per_seed_strong_rx.csv", per_seed_rows)
    write_csv(OUT_DIR / "r43_w_sweep_profiles.csv", w_sweep_rows)

    # Index helper for concise reporting & verification
    idx_main = {
        (r["codec"], r["level"], r["cal_mode"], r["receiver"], r["pair_mode"], r["w_regime"]): r
        for r in main_rows
    }

    # Verify post-hoc clues explicitly (purely as observational checks, ZERO parameter tuning!)
    m1_sub_fa = idx_main[("uncoded_fp32", "M1", "subset_beta", "feature_avg", "adj_110", "global_w023")]
    m1_sub_str = idx_main[("uncoded_fp32", "M1", "subset_beta", "strong_rx_fa_cp", "adj_110", "global_w023")]
    m1_sub_str_opt = idx_main[("uncoded_fp32", "M1", "subset_beta", "strong_rx_fa_cp", "opt_pair_cal", "global_w023")]
    l3_sub_fa = idx_main[("uncoded_fp32", "L3", "subset_beta", "feature_avg", "adj_110", "global_w023")]
    l3_sub_str = idx_main[("uncoded_fp32", "L3", "subset_beta", "strong_rx_fa_cp", "adj_110", "global_w023")]
    l3_sub_str_opt = idx_main[("uncoded_fp32", "L3", "subset_beta", "strong_rx_fa_cp", "opt_pair_cal", "global_w023")]

    clue_check = dict(
        M1_subset_adj110_w023=dict(
            FA_full_minus_static_nat=m1_sub_fa["Full_minus_Static_nat"],
            STR_full_minus_static_nat=m1_sub_str["Full_minus_Static_nat"],
            FA_K_raw_nat=m1_sub_fa["K_raw_nat"],
            STR_K_raw_nat=m1_sub_str["K_raw_nat"],
            STR_pick_mask=m1_sub_str["pick_mask"],
            STR_opt_pair_chosen=m1_sub_str_opt["pair_chosen"],
            STR_opt_pair_full_minus_static_nat=m1_sub_str_opt["Full_minus_Static_nat"],
        ),
        L3_subset_adj110_w023=dict(
            FA_full_minus_static_nat=l3_sub_fa["Full_minus_Static_nat"],
            STR_full_minus_static_nat=l3_sub_str["Full_minus_Static_nat"],
            FA_K_raw_nat=l3_sub_fa["K_raw_nat"],
            STR_K_raw_nat=l3_sub_str["K_raw_nat"],
            STR_pick_mask=l3_sub_str["pick_mask"],
            STR_opt_pair_chosen=l3_sub_str_opt["pair_chosen"],
            STR_opt_pair_full_minus_static_nat=l3_sub_str_opt["Full_minus_Static_nat"],
        ),
    )

    # Deployment Observability Audit (verified directly from run_r26_c1_p1fix.py lines 381-460)
    deployment_audit = {
        "feature_avg": {
            "gallery_required": "100 class mean prototypes (100 x 768 FP32 = 307.2 KB); NO 24-pose gallery",
            "relative_camera_pose_required": False,
            "slot_indexed_arrival_mask_required": False,
            "arrival_set_size_required": "Only set of received packet vectors (permutation-invariant; subset_beta needs |S| in {1,2,3})",
            "calibration_params": "fixed_beta1: 1 scalar; subset_beta: 3 scalars (beta_1, beta_2, beta_3)",
        },
        "indep_pose": {
            "gallery_required": "Full 24-pose gallery per object (100 x 24 x 768 FP32 = 7.37 MB, 24x prototype)",
            "relative_camera_pose_required": False,
            "slot_indexed_arrival_mask_required": False,
            "arrival_set_size_required": "Permutation-invariant set of arrived vectors (+ |S| for subset_beta)",
            "calibration_params": "fixed_beta1: 1 scalar; subset_beta: 3 scalars",
        },
        "common_pose": {
            "gallery_required": "Full 24-pose gallery per object (100 x 24 x 768 FP32 = 7.37 MB)",
            "relative_camera_pose_required": True,
            "relative_camera_pose_detail": "Exact relative azimuth offsets (0, +60, +120 deg) mapped to gallery step shifts (0, +4, +8) mod 24; chirality matters (rev60 loses 0.0024-0.0036 norm)",
            "slot_indexed_arrival_mask_required": True,
            "slot_indexed_detail": "Must know exact bitmask S in {0,1}^3 identifying which camera view index each arriving packet came from",
            "calibration_params": "fixed_beta1: 1 scalar; subset_beta: 3 scalars",
        },
        "strong_rx_fa_cp": {
            "gallery_required": "24-pose gallery (7.37 MB; prototypes derivable by averaging over 24 poses)",
            "relative_camera_pose_required": True,
            "slot_indexed_arrival_mask_required": True,
            "extra_lookup_table": "7-bit cal-frozen mask selector r*(S) in {feature_avg, common_pose} (0 online feedback bits)",
            "calibration_params": "Both receivers' betas (2 scalars for fixed_beta1; 6 scalars for subset_beta) + 7-bit mask table",
        },
    }

    wall_s = time.perf_counter() - START_WALL
    cpu_s = proc_cpu_s()
    vmhwm_mib = read_vmhwm_mib()

    summary = dict(
        experiment="R43-C1",
        title="DINOv2 3-View Full Recomputation, Cal-Frozen Per-Subset Strong Fusion Receiver Control, View-Pair Freedom, FP32 vs INT8, and Exact K Theory",
        locked_holdouts_opened=0,
        aloi_confirm_sealed=True,
        independent_units_N=100,
        repeated_measurements="5 seeds x 3 realizations x 24 poses per object (pooled per physical object ID 1..100)",
        bootstrap_spec=dict(generator="PCG64", seed=BOOT_SEED, draws=BOOT_DRAWS, draws_sha256=boot_sha),
        h16_exact_stats=dict(
            full_state_acc=h16["full_state_acc"],
            six_state_acc=h16["six_state_acc"],
            six_classes=h16["six_classes"],
            full_lr_classes=h16["full_lr_classes"],
        ),
        r26_input_sha256=input_shas,
        max_fp32_cross_file_diff=max_fp32_cross_diff,
        r26_repro_max_diffs=parity_diffs,
        max_k_theory_errors=max_theory_errs,
        posthoc_clue_verification=clue_check,
        selection_audit=selection_audit,
        deployment_observability_audit=deployment_audit,
        compute=dict(
            gpu_minutes=0.0,
            wall_seconds=round(wall_s, 3),
            cpu_seconds=round(cpu_s, 3),
            vmhwm_mib=round(vmhwm_mib, 2) if vmhwm_mib is not None else None,
        ),
    )

    # Save JSON summary and compute output SHA-256 ledger
    (OUT_DIR / "r43_summary.json").write_text(json.dumps(summary, indent=2))
    out_shas = {}
    for fname in (
        "run_r43_c1.py",
        "r43_repro_parity.csv",
        "r43_strong_rx_main.csv",
        "r43_per_seed_strong_rx.csv",
        "r43_w_sweep_profiles.csv",
        "r43_summary.json",
    ):
        p = OUT_DIR / fname
        out_shas[fname] = dict(bytes=p.stat().st_size, sha256=sha256_file(p))
    (OUT_DIR / "sha256_ledger.json").write_text(json.dumps(out_shas, indent=2))

    # Print crisp console summary for lead inspection
    print("=== R43-C1 COMPLETED SUCCESSFULLY ===")
    print(f"Wall={wall_s:.2f}s | CPU={cpu_s:.2f}s | VmHWM={vmhwm_mib:.1f} MiB | GPU=0.0 min")
    print(f"R26 576-row max parity diff = {max(parity_diffs.values()):.3e}")
    print(f"Max K-theory identity error = {max(max_theory_errs.values()):.3e}")
    print("\n--- POST-HOC CLUE VERIFICATION (FP32, w=0.23) ---")
    print(json.dumps(clue_check, indent=2))
    print("\n--- KEY COMPARISON TABLE: FP32 vs INT8, adj_110 vs opt_pair_cal ---")
    for codec in ("uncoded_fp32", "uncoded_full768_int8"):
        print(f"\n[CODEC: {codec}]")
        for w_reg in ("global_w023", "tiered_w016_023"):
            print(f"  -- Regime: {w_reg} --")
            for lvl in LEVELS:
                for cm in CAL_MODES:
                    for pm in ("adj_110", "opt_pair_cal"):
                        for rx in ("feature_avg", "common_pose", "strong_rx_fa_cp"):
                            r = idx_main[(codec, lvl, cm, rx, pm, w_reg)]
                            print(
                                f"  {lvl} {cm:11s} {pm:12s} {rx:15s} pk={r['pick_mask']} p={r['pair_chosen']} w={r['w']:.2f} | "
                                f"K_nat={r['K_raw_nat']:.4f} k3={r['kappa3']:.4f} | "
                                f"F-St={r['Full_minus_Static_nat']:+.5f} [{r['Full_minus_Static_nat_ci95_lo']:+.5f},{r['Full_minus_Static_nat_ci95_hi']:+.5f}] "
                                f"F-6={r['Full_minus_Six_nat']:+.5f} Or={r['Oracle_minus_BestFixedDev_nat']:.5f} | "
                                f"cal_w=[{r['w_lo_cal']:.3f},{r['w_hi_cal']:.3f}] dev_w=[{r['w_lo_dev']:.3f},{r['w_hi_dev']:.3f}] "
                                f"inC={int(r['w_in_cal_interval'])} inD={int(r['w_in_dev_interval'])} s5={r['seeds_full_gt_static']}/5"
                            )


if __name__ == "__main__":
    main()
