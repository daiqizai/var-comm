#!/usr/bin/env python3
"""Core mathematical, cycle-extraction, 4D VQ, and continuous R^4 global lower-bound solver for EXP-R14-01.

Implements Stage 3 (`R14_adversarial_review.md` Section 3) and closes `R13-F01..F20`:
1. Exact rational & Fourier characteristic-function verification for complementary equal-entropy jitter
   states (`q_L = 1/5`, `q_H = 4/5`) and zero-mean equal-variance integer jitter pair (`E_C`, `E_D`).
2. Exhaustive 2,795-partition verification of the 8-phase deterministic phase-locked 4D 4-codeword theorem
   `Delta_D_locked(c) = [16 - (1 + 1/sqrt(2)) c]_+ / 150` (`c_lock = 32 - 16*sqrt(2)`).
3. Gravity-invariant physical-`g` locomotion cycle extraction (`50Hz` MotionSense & `64Hz` Daphnet ankle),
   preserving raw fundamental-to-second-harmonic energy ratio `c_i = ||X_1i||^2 / ||X_2i||^2` and phase locking.
4. Weighted 4D k-means++ + Lloyd vector quantization (`K=4`, `K=5` tag-compensated, `K=2` 1-bit) and split-band
   2D baselines (`(1,1)` fixed vs `(0,2)/(2,0)` adaptive).
5. Deterministic Global Continuous `R^4` 4-Center Lower-Bound Certificate (`certify_4d_4center_global_lb`):
   uses HiGHS sparse dual LP + mean-shift cutting planes ONLY to propose a non-negative dual potential vector
   `beta >= 0`, and certifies `B_UB(beta) >= sup_{z in R^4} sum_i p_i [beta_i - ||v_i - z||^2]_+` via a 100%
   pure-NumPy Secant-Paraboloid 4D Branch-and-Bound over `R^4` (zero solver-optimality trust assumption!).
6. Exact finite-distribution indirect MSE integration over `Z_12 x E` + paired shared-uniform `U_i` MC check,
   exact all-`2^N` paired subject sign-flip test, and subject-cluster bootstrap.
"""
from __future__ import annotations

import csv
import heapq
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from scipy import sparse
    from scipy.optimize import linprog

    _HAS_SCIPY_LP = True
except Exception:
    _HAS_SCIPY_LP = False


def build_complementary_jitter_pmf(q: Fraction) -> dict[int, Fraction]:
    """Return exact rational PMF of E(q) on Z: 0 (3/18), 1 (6/18), -3 (3/18), 2s (4/18), -4s (2/18)."""
    if not (Fraction(0, 1) <= q <= Fraction(1, 1)):
        raise ValueError(f"q out of [0,1]: {q}")
    pmf: dict[int, Fraction] = {
        0: Fraction(3, 18),
        1: Fraction(6, 18),
        -3: Fraction(3, 18),
    }
    for k, p_pos in ((2, q * Fraction(4, 18)), (-2, (1 - q) * Fraction(4, 18)), (-4, q * Fraction(2, 18)), (4, (1 - q) * Fraction(2, 18))):
        if p_pos > 0:
            pmf[k] = pmf.get(k, Fraction(0, 1)) + p_pos
    if sum(pmf.values(), Fraction(0, 1)) != Fraction(1, 1):
        raise RuntimeError("Jitter PMF does not sum to 1")
    return pmf


def build_integer_jitter_pair_pmfs() -> tuple[dict[int, Fraction], dict[int, Fraction]]:
    """Return Stage 3 Sec 2.6 zero-mean equal-variance (Var=2) integer jitter pair (E_C, E_D)."""
    pmf_c = {-1: Fraction(2, 3), 2: Fraction(1, 3)}
    pmf_d = {-1: Fraction(2, 5), 0: Fraction(1, 2), 4: Fraction(1, 10)}
    return pmf_c, pmf_d


def verify_jitter_algebra_and_theorems(consts: Mapping[str, Any]) -> dict[str, Any]:
    """Verify exact moments, equal entropy, Fourier weights, and all 2,795 8-phase locked partitions."""
    q_l = consts["q_low"]
    q_h = consts["q_high"]
    assert isinstance(q_l, Fraction) and isinstance(q_h, Fraction)

    pmf_l = build_complementary_jitter_pmf(q_l)
    pmf_h = build_complementary_jitter_pmf(q_h)

    for tag, pmf, q_val, w1_exp, w2_exp in (
        ("low", pmf_l, q_l, consts["w1_q_low"], consts["w2_q_low"]),
        ("high", pmf_h, q_h, consts["w1_q_high"], consts["w2_q_high"]),
    ):
        m1 = sum((Fraction(k, 1) * p for k, p in pmf.items()), Fraction(0, 1))
        m2 = sum((Fraction(k * k, 1) * p for k, p in pmf.items()), Fraction(0, 1))
        if m1 != consts["expected_jitter_mean"] or m2 != consts["expected_jitter_second_moment"]:
            raise RuntimeError(f"Moment mismatch on {tag}: m1={m1}, m2={m2}")
        abs_law: dict[int, Fraction] = {}
        for k, p in pmf.items():
            abs_law[abs(k)] = abs_law.get(abs(k), Fraction(0, 1)) + p
        if abs_law != {0: Fraction(3, 18), 1: Fraction(6, 18), 2: Fraction(4, 18), 3: Fraction(3, 18), 4: Fraction(2, 18)}:
            raise RuntimeError(f"|E| distribution mismatch on {tag}: {abs_law}")

        phi1 = sum(float(p) * np.exp(1j * 1.0 * math.pi * k / 3.0) for k, p in pmf.items())
        phi2 = sum(float(p) * np.exp(1j * 2.0 * math.pi * k / 3.0) for k, p in pmf.items())
        w1_num = float(abs(phi1) ** 2)
        w2_num = float(abs(phi2) ** 2)
        if abs(w1_num - float(w1_exp)) > 1e-13 or abs(w2_num - float(w2_exp)) > 1e-13:
            raise RuntimeError(f"Fourier weight mismatch on {tag}: ({w1_num}, {w2_num}) != ({w1_exp}, {w2_exp})")
        if abs(phi1.real) > 1e-13 or abs(phi1.imag - float(q_val) / math.sqrt(3.0)) > 1e-13:
            raise RuntimeError(f"phi1 mismatch on {tag}: {phi1}")

    h_l = -sum(float(p) * math.log2(float(p)) for p in pmf_l.values())
    h_h = -sum(float(p) * math.log2(float(p)) for p in pmf_h.values())
    if abs(h_l - h_h) > 1e-15:
        raise RuntimeError(f"Entropy mismatch between q_L and q_H: {h_l} vs {h_h}")

    # Verify integer jitter pair E_C, E_D
    pmf_c, pmf_d = build_integer_jitter_pair_pmfs()
    for tag, pmf, w1_e, w2_e in (
        ("E_C", pmf_c, consts["int_jitter_w1_c"], consts["int_jitter_w2_c"]),
        ("E_D", pmf_d, consts["int_jitter_w1_d"], consts["int_jitter_w2_d"]),
    ):
        m1 = sum((Fraction(k, 1) * p for k, p in pmf.items()), Fraction(0, 1))
        m2 = sum((Fraction(k * k, 1) * p for k, p in pmf.items()), Fraction(0, 1))
        if m1 != Fraction(0, 1) or m2 != Fraction(2, 1):
            raise RuntimeError(f"Integer jitter {tag} moment mismatch: m1={m1}, m2={m2}")
        w1_n = float(abs(sum(float(p) * np.exp(1j * 1.0 * math.pi * k / 3.0) for k, p in pmf.items())) ** 2)
        w2_n = float(abs(sum(float(p) * np.exp(1j * 2.0 * math.pi * k / 3.0) for k, p in pmf.items())) ** 2)
        if abs(w1_n - float(w1_e)) > 1e-13 or abs(w2_n - float(w2_e)) > 1e-13:
            raise RuntimeError(f"Integer jitter {tag} weight mismatch: ({w1_n}, {w2_n})")

    # Exhaustively verify ALL 2,795 partitions of the 8-phase deterministic phase-locked 4D source
    def gen_rgs(n: int, k_max: int) -> list[tuple[int, ...]]:
        out: list[tuple[int, ...]] = []

        def rec(idx: int, max_u: int, cur: tuple[int, ...]) -> None:
            if idx == n:
                out.append(cur)
                return
            for c_idx in range(min(max_u + 2, k_max)):
                rec(idx + 1, max(max_u, c_idx), cur + (c_idx,))

        rec(0, -1, ())
        return out

    all_2795 = gen_rgs(8, 4)
    if len(all_2795) != 2795:
        raise RuntimeError(f"Expected 2795 4-partitions of 8 states, got {len(all_2795)}")

    thetas = np.arange(8, dtype=np.float64) * (math.pi / 4.0)
    w_l = (float(consts["w1_q_low"]), float(consts["w2_q_low"]))
    w_h = (float(consts["w1_q_high"]), float(consts["w2_q_high"]))
    w_b = (float(consts["w1_bar"]), float(consts["w2_bar"]))
    c_lock = 32.0 - 16.0 * math.sqrt(2.0)

    locked_checks: list[dict[str, float]] = []
    for c_val in (1.0, 4.0, 8.0, c_lock, 10.0, 20.0):
        x1 = math.sqrt(2.0 * c_val) * np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
        x2 = math.sqrt(2.0) * np.stack([np.cos(2.0 * thetas), np.sin(2.0 * thetas)], axis=1)
        best_gl, best_gh, best_gs = -1.0, -1.0, -1.0
        for part in all_2795:
            g1, g2 = 0.0, 0.0
            for m_id in range(max(part) + 1):
                idxs = [ii for ii, vv in enumerate(part) if vv == m_id]
                pr = len(idxs) / 8.0
                mu1 = np.mean(x1[idxs], axis=0)
                mu2 = np.mean(x2[idxs], axis=0)
                g1 += pr * float(np.dot(mu1, mu1))
                g2 += pr * float(np.dot(mu2, mu2))
            best_gl = max(best_gl, w_l[0] * g1 + w_l[1] * g2)
            best_gh = max(best_gh, w_h[0] * g1 + w_h[1] * g2)
            best_gs = max(best_gs, w_b[0] * g1 + w_b[1] * g2)
        exact_gain = 0.5 * (best_gl + best_gh) - best_gs
        closed_form = max(0.0, 16.0 - (1.0 + 1.0 / math.sqrt(2.0)) * c_val) / 150.0
        if abs(exact_gain - closed_form) > 1e-12:
            raise RuntimeError(f"8-phase theorem mismatch at c={c_val}: {exact_gain} != {closed_form}")
        locked_checks.append(
            {
                "energy_ratio_c": float(c_val),
                "exact_2795_delta_d": float(exact_gain),
                "closed_form_delta_d": float(closed_form),
                "normalized_delta_norm": float(exact_gain / (2.0 * c_val + 2.0)),
            }
        )

    return {
        "complementary_entropy_bits": float(h_l),
        "reference_mutual_info_bits": float(math.log2(12.0) - h_l),
        "entropy_exact_match_diff": abs(h_l - h_h),
        "c_lock_critical_energy_ratio": float(c_lock),
        "num_partitions_enumerated_8phase": len(all_2795),
        "phase_locked_8state_curve": locked_checks,
        "all_analytic_theorems_verified": True,
    }


def rot2d(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def compute_jitter_shrinkage_matrices(pmf: Mapping[int, Fraction]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact B_j = E[R(-j * pi * E / 3)] in R^{2x2} for j=1, 2."""
    b1 = np.zeros((2, 2), dtype=np.float64)
    b2 = np.zeros((2, 2), dtype=np.float64)
    for e_val, prob in pmf.items():
        pf = float(prob)
        b1 += pf * rot2d(-1.0 * math.pi * float(e_val) / 3.0)
        b2 += pf * rot2d(-2.0 * math.pi * float(e_val) / 3.0)
    return b1, b2


def estimate_autocorr_period(
    u_centered: np.ndarray,
    min_lag: int,
    max_lag: int,
) -> tuple[int, float]:
    """Deterministically estimate dominant cycle period tau* in [min_lag, max_lag] via normalized ACF."""
    n = int(u_centered.size)
    hi = min(int(max_lag), n // 2)
    lo = int(min_lag)
    if hi <= lo or float(np.dot(u_centered, u_centered)) <= 1e-18:
        return lo, 0.0
    var_total = float(np.dot(u_centered, u_centered)) / float(n)
    best_lag = lo
    best_r = -2.0
    for lag in range(lo, hi + 1):
        cov = float(np.dot(u_centered[:-lag], u_centered[lag:])) / float(n - lag)
        r_val = cov / max(var_total, 1e-18)
        if r_val > best_r:
            best_r = r_val
            best_lag = lag
    return int(best_lag), float(max(-1.0, min(1.0, best_r)))


def extract_cycles_from_3axis_stream(
    xyz_g: np.ndarray,
    *,
    min_period_samples: int,
    max_period_samples: int,
    min_acf_threshold: float,
    fallback_period_samples: int | None = None,
    segment_id: str = "seg",
) -> dict[str, Any]:
    """Extract non-overlapping physical-`g` harmonic cycles `(X_1i, X_2i)` without whitening or amplitude distortion."""
    if xyz_g.ndim != 2 or xyz_g.shape[1] != 3 or not np.all(np.isfinite(xyz_g)):
        raise RuntimeError(f"Invalid 3-axis stream shape on {segment_id}: {xyz_g.shape}")
    mag = np.linalg.norm(xyz_g, axis=1)
    u = mag - float(np.mean(mag))
    est_lag, acf_peak = estimate_autocorr_period(u, min_period_samples, max_period_samples)
    if acf_peak >= min_acf_threshold or fallback_period_samples is None:
        period_l = int(est_lag)
    else:
        period_l = int(fallback_period_samples)

    n_cycles = int(u.size) // period_l
    if n_cycles <= 0:
        return {
            "segment_id": segment_id,
            "est_lag": int(est_lag),
            "used_period_samples": int(period_l),
            "acf_peak": float(acf_peak),
            "num_cycles": 0,
            "X1": np.empty((0, 2), dtype=np.float64),
            "X2": np.empty((0, 2), dtype=np.float64),
            "cycle_total_var": np.empty((0,), dtype=np.float64),
        }

    u_trim = u[: n_cycles * period_l].reshape(n_cycles, period_l)
    # Center each cycle's local DC offset (j=0) without touching j=1 or j=2 amplitudes or phases
    u_cyc = u_trim - np.mean(u_trim, axis=1, keepdims=True)
    t_grid = np.arange(period_l, dtype=np.float64)
    scale = math.sqrt(2.0) / float(period_l)
    basis_c1 = scale * np.cos(2.0 * math.pi * 1.0 * t_grid / float(period_l))
    basis_s1 = scale * np.sin(2.0 * math.pi * 1.0 * t_grid / float(period_l))
    basis_c2 = scale * np.cos(2.0 * math.pi * 2.0 * t_grid / float(period_l))
    basis_s2 = scale * np.sin(2.0 * math.pi * 2.0 * t_grid / float(period_l))

    x1 = np.stack([u_cyc @ basis_c1, u_cyc @ basis_s1], axis=1)
    x2 = np.stack([u_cyc @ basis_c2, u_cyc @ basis_s2], axis=1)
    cyc_var = np.mean(u_cyc ** 2, axis=1)  # exact physical time-averaged AC power in g^2
    return {
        "segment_id": segment_id,
        "est_lag": int(est_lag),
        "used_period_samples": int(period_l),
        "acf_peak": float(acf_peak),
        "num_cycles": int(n_cycles),
        "X1": x1,
        "X2": x2,
        "cycle_total_var": cyc_var,
    }


def load_motionsense_trial_xyz(csv_path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None or len(header) < 4:
            raise RuntimeError(f"Malformed MotionSense CSV header in {csv_path}")
        for rw in reader:
            if len(rw) >= 4:
                rows.append([float(rw[1]), float(rw[2]), float(rw[3])])
    return np.asarray(rows, dtype=np.float64)


def load_daphnet_subject_contiguous_bouts(
    run_paths: Sequence[Path],
    target_annot: int,
    min_bout_rows: int = 128,
) -> list[tuple[str, np.ndarray]]:
    """Extract contiguous ankle 3-axis acceleration bouts (converted mg -> g) for annotation `target_annot` (1 or 2)."""
    bouts: list[tuple[str, np.ndarray]] = []
    for rp in run_paths:
        arr = np.loadtxt(rp, dtype=np.float64)
        ann = arr[:, 10].astype(np.int64)
        ankle_g = arr[:, 1:4] / 1000.0
        n = len(ann)
        idx = 0
        bout_i = 0
        while idx < n:
            if ann[idx] == target_annot and np.any(arr[idx, 1:4] != 0):
                end = idx + 1
                while end < n and ann[end] == target_annot and np.any(arr[end, 1:4] != 0):
                    end += 1
                if (end - idx) >= min_bout_rows:
                    bouts.append((f"{rp.stem}_a{target_annot}_b{bout_i}", ankle_g[idx:end]))
                    bout_i += 1
                idx = end
            else:
                idx += 1
    return bouts


def fit_weighted_vq_kmeanspp(
    X1: np.ndarray,
    X2: np.ndarray,
    w1: float,
    w2: float,
    k_centers: int,
    *,
    n_restarts: int,
    max_iter: int,
    rng: np.random.Generator,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit weighted 4D k-means++ + Lloyd quantizer in V = (sqrt(w1) X1, sqrt(w2) X2) and return raw (C1, C2) centers."""
    n = X1.shape[0]
    if n < k_centers or X2.shape != (n, 2) or w1 < 0.0 or w2 < 0.0 or (w1 + w2) <= 0.0:
        raise RuntimeError("Invalid inputs to fit_weighted_vq_kmeanspp")
    p = np.full(n, 1.0 / float(n), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    p = p / float(np.sum(p))
    sw1 = math.sqrt(w1)
    sw2 = math.sqrt(w2)
    V = np.hstack([sw1 * X1, sw2 * X2])

    best_obj = float("inf")
    best_v_centers: np.ndarray | None = None
    best_labels: np.ndarray | None = None

    for _ in range(int(n_restarts)):
        c = np.empty((k_centers, 4), dtype=np.float64)
        first = int(rng.choice(n, p=p))
        c[0] = V[first]
        d2 = np.sum((V - c[0]) ** 2, axis=1)
        for k in range(1, k_centers):
            pw = p * d2
            s_pw = float(np.sum(pw))
            if s_pw <= 1e-24:
                nxt = int(rng.integers(n))
            else:
                nxt = int(rng.choice(n, p=pw / s_pw))
            c[k] = V[nxt]
            d2 = np.minimum(d2, np.sum((V - c[k]) ** 2, axis=1))

        labels = np.zeros(n, dtype=np.int64)
        for _ in range(int(max_iter)):
            dist2 = np.sum((V[:, None, :] - c[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dist2, axis=1)
            new_c = c.copy()
            for k in range(k_centers):
                mk = labels == k
                if np.any(mk):
                    pk = p[mk]
                    new_c[k] = (pk[:, None] * V[mk]).sum(axis=0) / float(np.sum(pk))
                else:
                    # Deterministically split highest-distortion point
                    far_i = int(np.argmax(p * np.min(dist2, axis=1)))
                    new_c[k] = V[far_i]
            if float(np.max(np.abs(new_c - c))) <= 1e-13:
                c = new_c
                dist2 = np.sum((V[:, None, :] - c[None, :, :]) ** 2, axis=2)
                labels = np.argmin(dist2, axis=1)
                break
            c = new_c

        dist2 = np.sum((V[:, None, :] - c[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dist2, axis=1)
        obj = float(np.sum(p * dist2[np.arange(n), labels]))
        if obj < best_obj:
            best_obj = obj
            best_v_centers = c.copy()
            best_labels = labels.copy()

    assert best_v_centers is not None and best_labels is not None
    # Canonical ordering by first non-trivial coordinate norm so codeword indices 0..K-1 are deterministic
    order = np.lexsort((best_v_centers[:, 3], best_v_centers[:, 2], best_v_centers[:, 1], best_v_centers[:, 0]))
    v_ord = best_v_centers[order]
    inv_order = np.empty(k_centers, dtype=np.int64)
    inv_order[order] = np.arange(k_centers, dtype=np.int64)
    lab_ord = inv_order[best_labels]

    # Compute exact conditional-mean raw harmonic reconstruction vectors E[X_j | M=m] on training set
    rec_x1 = np.zeros((k_centers, 2), dtype=np.float64)
    rec_x2 = np.zeros((k_centers, 2), dtype=np.float64)
    counts = np.zeros(k_centers, dtype=np.int64)
    probs = np.zeros(k_centers, dtype=np.float64)
    for m in range(k_centers):
        mk = lab_ord == m
        counts[m] = int(np.sum(mk))
        probs[m] = float(np.sum(p[mk]))
        if counts[m] > 0:
            pm = p[mk]
            rec_x1[m] = (pm[:, None] * X1[mk]).sum(axis=0) / float(np.sum(pm))
            rec_x2[m] = (pm[:, None] * X2[mk]).sum(axis=0) / float(np.sum(pm))
        else:
            rec_x1[m] = v_ord[m, :2] / sw1 if sw1 > 0 else np.zeros(2)
            rec_x2[m] = v_ord[m, 2:] / sw2 if sw2 > 0 else np.zeros(2)

    return {
        "k_centers": int(k_centers),
        "encoder_w1": float(w1),
        "encoder_w2": float(w2),
        "v_centers": v_ord,
        "recon_x1": rec_x1,
        "recon_x2": rec_x2,
        "train_counts": counts,
        "train_probs": probs,
        "weighted_c_ub": float(best_obj),
    }


def fit_split_band_quantizer(
    X1: np.ndarray,
    X2: np.ndarray,
    bits_band1: int,
    bits_band2: int,
    *,
    n_restarts: int,
    max_iter: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Fit independent per-band quantizers with `bits_band1 + bits_band2 == 2` (total 4 product codewords)."""
    if bits_band1 + bits_band2 != 2 or bits_band1 < 0 or bits_band2 < 0:
        raise ValueError("Invalid split-band bit allocation")
    k1 = 1 << bits_band1
    k2 = 1 << bits_band2

    def fit_2d(X: np.ndarray, k_sub: int) -> np.ndarray:
        if k_sub == 1:
            return np.mean(X, axis=0, keepdims=True)
        q_res = fit_weighted_vq_kmeanspp(
            X, np.zeros_like(X), 1.0, 0.0, k_sub, n_restarts=n_restarts, max_iter=max_iter, rng=rng
        )
        return q_res["recon_x1"]

    c1 = fit_2d(X1, k1)
    c2 = fit_2d(X2, k2)
    # Materialize all k1 * k2 = 4 product centers in 4D
    prod_x1 = np.zeros((4, 2), dtype=np.float64)
    prod_x2 = np.zeros((4, 2), dtype=np.float64)
    idx = 0
    for i1 in range(k1):
        for i2 in range(k2):
            prod_x1[idx] = c1[i1]
            prod_x2[idx] = c2[i2]
            idx += 1
    return {
        "bits_band1": int(bits_band1),
        "bits_band2": int(bits_band2),
        "centers_band1": c1,
        "centers_band2": c2,
        "recon_x1": prod_x1,
        "recon_x2": prod_x2,
    }


def encode_joint_vq(X1: np.ndarray, X2: np.ndarray, model: Mapping[str, Any]) -> np.ndarray:
    """Causal encoder M = f(X1, X2) using ONLY encoder weights and v_centers (blind to S, E, Z)."""
    sw1 = math.sqrt(float(model["encoder_w1"]))
    sw2 = math.sqrt(float(model["encoder_w2"]))
    V = np.hstack([sw1 * X1, sw2 * X2])
    vc = np.asarray(model["v_centers"], dtype=np.float64)
    dist2 = np.sum((V[:, None, :] - vc[None, :, :]) ** 2, axis=2)
    return np.argmin(dist2, axis=1).astype(np.int64)


def encode_split_band(X1: np.ndarray, X2: np.ndarray, model: Mapping[str, Any]) -> np.ndarray:
    c1 = np.asarray(model["centers_band1"], dtype=np.float64)
    c2 = np.asarray(model["centers_band2"], dtype=np.float64)
    i1 = np.argmin(np.sum((X1[:, None, :] - c1[None, :, :]) ** 2, axis=2), axis=1)
    i2 = np.argmin(np.sum((X2[:, None, :] - c2[None, :, :]) ** 2, axis=2), axis=1)
    return (i1 * c2.shape[0] + i2).astype(np.int64)


def decode_conditional_mean_given_Z(
    codewords: np.ndarray,
    z_ref_mod12: np.ndarray,
    recon_x1: np.ndarray,
    recon_x2: np.ndarray,
    b1_shrink: np.ndarray,
    b2_shrink: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal decoder Y_hat_j = R(j*pi*Z/3) * E[R(-j*pi*E/3)] * X_hat_j(M) (blind to true S and E!)."""
    n = codewords.shape[0]
    xh1 = recon_x1[codewords] @ b1_shrink.T  # since (B1 @ x)^T = x^T B1^T
    xh2 = recon_x2[codewords] @ b2_shrink.T
    yh1 = np.empty((n, 2), dtype=np.float64)
    yh2 = np.empty((n, 2), dtype=np.float64)
    for z_val in range(12):
        mk = z_ref_mod12 == z_val
        if np.any(mk):
            r1 = rot2d(1.0 * math.pi * float(z_val) / 3.0)
            r2 = rot2d(2.0 * math.pi * float(z_val) / 3.0)
            yh1[mk] = xh1[mk] @ r1.T
            yh2[mk] = xh2[mk] @ r2.T
    return yh1, yh2


def exact_cycle_indirect_distortion(
    X1: np.ndarray,
    X2: np.ndarray,
    codewords: np.ndarray,
    recon_x1: np.ndarray,
    recon_x2: np.ndarray,
    w1_state: float,
    w2_state: float,
) -> np.ndarray:
    """Exact analytical expectation over S ~ Unif(Z_12) and E ~ E(q) for each cycle i (`0` MC variance!).

    Derivation: For each cycle i with encoded index m_i and decoder table vector xhat_{j, m_i}:
    E_{S, E}[ || R(j*pi*S/3) X_{ji} - R(j*pi*Z/3) B_j xhat_{j, m_i} ||^2 ]
    = ||X_{ji}||^2 - 2 <X_{ji}, E[R(j*pi*E/3)] B_j xhat_{j, m_i}> + ||B_j xhat_{j, m_i}||^2.
    Since E[R(-j*pi*E/3)] = phi_j(-1)... wait: R(-theta)^T = R(theta), and B_j^T B_j = w_j I_2!
    Specifically, for any rotation average B_j = sum_e p_e R(-theta_e):
    R(theta_e)^T R(-theta_{e'}) = R(-(theta_e + theta_{e'}))? Wait: Z = S + E => R(Z) B_j xhat = R(S) R(E) B_j xhat!
    Then <R(S) X, R(S) R(E) B_j xhat> = <X, R(E) B_j xhat>, whose expectation over E is <X, E[R(E)] B_j xhat>.
    Since R(E) = R(-E)^T, E[R(E)] = B_j^T, and for 2D rotations B_j = a I + b J (where J = [[0,-1],[1,0]]),
    B_j^T B_j = (a^2 + b^2) I_2 = |E[e^{i j pi E / 3}]|^2 I_2 = w_j I_2, AND ||B_j xhat||^2 = xhat^T (B_j^T B_j) xhat = w_j ||xhat||^2!
    Hence for ANY (even imprecise fit-frozen!) reconstruction vector xhat_{j, m_i}:
      E_{S,E}[||Y_{ji} - Yhat_{ji}||^2] = ||X_{ji}||^2 - w_j * (2 <X_{ji}, xhat_{j, m_i}> - ||xhat_{j, m_i}||^2)
      = (1 - w_j) ||X_{ji}||^2 + w_j ||X_{ji} - xhat_{j, m_i}||^2!
    """
    xh1 = recon_x1[codewords]
    xh2 = recon_x2[codewords]
    p1_i = np.sum(X1 ** 2, axis=1)
    p2_i = np.sum(X2 ** 2, axis=1)
    e1_i = np.sum((X1 - xh1) ** 2, axis=1)
    e2_i = np.sum((X2 - xh2) ** 2, axis=1)
    return (1.0 - w1_state) * p1_i + w1_state * e1_i + (1.0 - w2_state) * p2_i + w2_state * e2_i


def certify_B_secant_paraboloid_bnb_pure_numpy(
    V_pts: np.ndarray,
    beta: np.ndarray,
    p_weights: np.ndarray,
    *,
    tol_abs: float = 1e-8,
    max_iters: int = 4500,
) -> dict[str, Any]:
    """100% Pure-NumPy deterministic global upper bound on `B(beta) = sup_{z in R^4} sum_i p_i [beta_i - ||v_i - z||^2]_+`.

    Soundness relies ONLY on:
    1. Outside the compact bounding box `[min_i(v_i - sqrt(beta_i)), max_i(v_i + sqrt(beta_i))]`, every term is 0.
    2. On any sub-box `[lo, hi]`, `t = ||v_i - z||^2` lies in `[d2_min_i, d2_max_i]`, where `psi_i(t) = [beta_i - t]_+`
       is convex in `t`, hence upper-bounded by its secant chord `alpha_i (d2_max_i - t)` for `d2_min_i < beta_i < d2_max_i`
       (and exact `beta_i - t` when `d2_max_i <= beta_i`).
    3. Summing the quadratic chords over active `i` yields a single concave isotropic paraboloid
       `C - W ||z - mu||^2`, whose exact maximum on `[lo, hi]` is attained at `z* = clip(mu, lo, hi)`.
    """
    if V_pts.ndim != 2 or V_pts.shape[1] != 4 or beta.shape != (V_pts.shape[0],) or p_weights.shape != beta.shape:
        raise RuntimeError("Dimension mismatch in certify_B_secant_paraboloid_bnb_pure_numpy")
    if np.any(beta < 0.0) or np.any(p_weights < 0.0) or abs(float(np.sum(p_weights)) - 1.0) > 1e-10:
        raise RuntimeError("Invalid negative beta or unnormalized weights")

    pos = beta > 0.0
    if not np.any(pos):
        return {"b_upper_bound": 0.0, "b_lower_bound": 0.0, "bnb_gap": 0.0, "bnb_iters": 0}

    Vp = V_pts[pos]
    bp = beta[pos]
    pp = p_weights[pos]
    rad = np.sqrt(bp)
    lo0 = np.min(Vp - rad[:, None], axis=0)
    hi0 = np.max(Vp + rad[:, None], axis=0)

    def eval_box(lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
        d_min_v = np.maximum(0.0, np.maximum(lo[None, :] - Vp, Vp - hi[None, :]))
        d2_min = np.sum(d_min_v ** 2, axis=1)
        act = d2_min < bp
        if not np.any(act):
            return 0.0, 0.0
        Va = Vp[act]
        ba = bp[act]
        pa = pp[act]
        d2_mi = d2_min[act]
        d2_ma = np.sum(np.maximum(np.abs(Va - lo[None, :]), np.abs(hi[None, :] - Va)) ** 2, axis=1)

        bnd = d2_ma > ba
        alpha = np.ones_like(ba)
        const = ba.copy()
        denom = np.maximum(d2_ma[bnd] - d2_mi[bnd], 1e-30)
        ab = (ba[bnd] - d2_mi[bnd]) / denom
        alpha[bnd] = ab
        const[bnd] = ab * d2_ma[bnd]

        w = pa * alpha
        W = float(np.sum(w))
        if W <= 0.0:
            return 0.0, 0.0
        z_star = np.clip((w[:, None] * Va).sum(axis=0) / W, lo, hi)
        ub_parab = float(np.dot(pa, const) - np.sum(w * np.sum((Va - z_star[None, :]) ** 2, axis=1)))
        ub_triv = float(np.dot(pa, ba - d2_mi))
        ub = min(ub_parab, ub_triv)

        d2_z = np.sum((Va - z_star[None, :]) ** 2, axis=1)
        lb = float(np.dot(pa, np.maximum(0.0, ba - d2_z)))
        t_act = ba > d2_z
        if np.any(t_act):
            zc = np.clip((pa[t_act, None] * Va[t_act]).sum(axis=0) / float(np.sum(pa[t_act])), lo, hi)
            lb = max(lb, float(np.dot(pa, np.maximum(0.0, ba - np.sum((Va - zc[None, :]) ** 2, axis=1)))))
        return ub, lb

    ub0, lb0 = eval_box(lo0, hi0)
    best_lb = lb0
    heap: list[tuple[float, int, np.ndarray, np.ndarray]] = [(-ub0, 0, lo0, hi0)]
    uid = 1
    it = 0
    for it in range(1, int(max_iters) + 1):
        if not heap:
            break
        neg_ub, _, lo, hi = heapq.heappop(heap)
        if (-neg_ub) - best_lb <= tol_abs:
            heapq.heappush(heap, (neg_ub, 0, lo, hi))
            break
        sd = int(np.argmax(hi - lo))
        mv = 0.5 * (lo[sd] + hi[sd])
        for h_idx in (0, 1):
            n_lo = lo.copy()
            n_hi = hi.copy()
            if h_idx == 0:
                n_hi[sd] = mv
            else:
                n_lo[sd] = mv
            uc, lc = eval_box(n_lo, n_hi)
            if lc > best_lb:
                best_lb = lc
            if uc > best_lb + tol_abs:
                heapq.heappush(heap, (-uc, uid, n_lo, n_hi))
                uid += 1
    final_ub = max(best_lb, -heap[0][0]) if heap else best_lb
    return {
        "b_upper_bound": float(final_ub),
        "b_lower_bound": float(best_lb),
        "bnb_gap": float(final_ub - best_lb),
        "bnb_iters": int(it),
    }


def certify_4d_4center_global_lb(
    X1: np.ndarray,
    X2: np.ndarray,
    w1: float,
    w2: float,
    feasible_v_centers: np.ndarray,
    feasible_c4_ub: float,
    *,
    bnb_max_iters: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute a rigorous continuous R^4 global lower bound on 4-center weighted 4D k-means objective `C_4^*`."""
    n = X1.shape[0]
    p = np.full(n, 1.0 / float(n), dtype=np.float64)
    V = np.hstack([math.sqrt(w1) * X1, math.sqrt(w2) * X2])
    d2_c = np.sort(np.sum((V[:, None, :] - feasible_v_centers[None, :, :]) ** 2, axis=2), axis=1)
    beta_cap = d2_c[:, 1] * 1.5 + 1e-4

    # Subsample candidate initial grid if N is huge so LP runs in <1s while V itself remains full N in dual!
    if n <= 450:
        z_init = V.copy()
    else:
        sub_idx = rng.choice(n, size=400, replace=False)
        z_init = V[sub_idx]
    Z_pool = np.vstack([feasible_v_centers, z_init])

    best_ms_lb = -float("inf")
    best_beta = d2_c[:, 0].copy()

    if _HAS_SCIPY_LP:
        for _ in range(7):
            m_cand = Z_pool.shape[0]
            D = np.sum((V[:, None, :] - Z_pool[None, :, :]) ** 2, axis=2)
            mask = D < beta_cap[:, None]
            mask[:, :4] = True
            ii, mm = np.nonzero(mask)
            n_edges = len(ii)
            n_vars = n + 1 + n_edges
            c_obj = np.zeros(n_vars, dtype=np.float64)
            c_obj[:n] = -(1.0 - 1e-7) * p
            c_obj[n] = 4.00005
            r_b1 = np.concatenate([np.arange(n_edges), np.arange(n_edges)])
            c_b1 = np.concatenate([ii, n + 1 + np.arange(n_edges)])
            v_b1 = np.concatenate([p[ii], -np.ones(n_edges)])
            rhs_b1 = p[ii] * D[ii, mm]
            r_b2 = np.concatenate([n_edges + mm, n_edges + np.arange(m_cand)])
            c_b2 = np.concatenate([n + 1 + np.arange(n_edges), np.full(m_cand, n)])
            v_b2 = np.concatenate([np.ones(n_edges), -np.ones(m_cand)])
            A_ub = sparse.csr_matrix(
                (np.concatenate([v_b1, v_b2]), (np.concatenate([r_b1, r_b2]), np.concatenate([c_b1, c_b2]))),
                shape=(n_edges + m_cand, n_vars),
            )
            b_ub = np.concatenate([rhs_b1, np.zeros(m_cand)])
            bounds = [(0.0, float(beta_cap[i])) for i in range(n)] + [(0.0, None)] * (1 + n_edges)
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res.success:
                break
            beta_cur = np.maximum(0.0, res.x[:n])
            gamma_lp = float(res.x[n])

            # Fast mean-shift stationary-point search to find continuous violators between grid points
            pos = beta_cur > 0.0
            if not np.any(pos):
                break
            Vp, bp, pp = V[pos], beta_cur[pos], p[pos]
            jit = feasible_v_centers[rng.integers(4, size=96)] + 0.12 * math.sqrt(max(feasible_c4_ub, 1e-8)) * rng.normal(size=(96, 4))
            mid = 0.5 * (z_init[rng.integers(len(z_init), size=96)] + z_init[rng.integers(len(z_init), size=96)])
            Z_ms = np.vstack([feasible_v_centers, z_init[: min(200, len(z_init))], jit, mid])
            for _ in range(16):
                d2_m = np.sum((Z_ms[:, None, :] - Vp[None, :, :]) ** 2, axis=2)
                w_m = (d2_m < bp[None, :]) * pp[None, :]
                ws = np.sum(w_m, axis=1, keepdims=True)
                val_m = ws[:, 0] > 0.0
                Z_next = Z_ms.copy()
                Z_next[val_m] = (w_m[val_m] @ Vp) / ws[val_m]
                if float(np.max(np.abs(Z_next - Z_ms))) <= 1e-12:
                    Z_ms = Z_next
                    break
                Z_ms = Z_next
            d2_m = np.sum((Z_ms[:, None, :] - Vp[None, :, :]) ** 2, axis=2)
            g_vals = np.maximum(0.0, bp[None, :] - d2_m) @ pp
            g_ms_max = float(np.max(g_vals))
            ms_lb = float(np.dot(p, beta_cur)) - 4.0 * g_ms_max
            if ms_lb > best_ms_lb:
                best_ms_lb = ms_lb
                best_beta = beta_cur.copy()
            if (feasible_c4_ub - ms_lb) <= 2e-4 * max(feasible_c4_ub, 1e-12):
                break
            ord_idx = np.argsort(g_vals)[::-1]
            viol: list[np.ndarray] = []
            for idx_v in ord_idx:
                if g_vals[idx_v] <= gamma_lp + 1e-9:
                    break
                zv = Z_ms[idx_v]
                if all(float(np.linalg.norm(zv - prev)) > 1e-4 for prev in viol):
                    viol.append(zv)
                    if len(viol) >= 20:
                        break
            if not viol:
                break
            Z_pool = np.vstack([Z_pool, np.asarray(viol, dtype=np.float64)])

    # Rigorous pure-NumPy Secant-Paraboloid 4D Branch-and-Bound certification over ALL of R^4
    bnb = certify_B_secant_paraboloid_bnb_pure_numpy(
        V, best_beta, p, tol_abs=1e-8 * max(1.0, feasible_c4_ub), max_iters=bnb_max_iters
    )
    c4_lb = max(0.0, float(np.dot(p, best_beta)) - 4.0 * bnb["b_upper_bound"])
    if c4_lb > feasible_c4_ub + 1e-9:
        raise RuntimeError(f"Impossible lower bound > feasible UB: {c4_lb} > {feasible_c4_ub}")
    c4_lb = min(c4_lb, feasible_c4_ub)

    p1_mean = float(np.mean(np.sum(X1 ** 2, axis=1)))
    p2_mean = float(np.mean(np.sum(X2 ** 2, axis=1)))
    base_unrec = (1.0 - w1) * p1_mean + (1.0 - w2) * p2_mean
    return {
        "c4_ub": float(feasible_c4_ub),
        "c4_certified_lb": float(c4_lb),
        "c4_abs_gap": float(feasible_c4_ub - c4_lb),
        "c4_rel_gap": float((feasible_c4_ub - c4_lb) / max(feasible_c4_ub, 1e-15)),
        "c4_norm_gap_vs_total_power": float((feasible_c4_ub - c4_lb) / max(p1_mean + p2_mean, 1e-15)),
        "d_static_ub": float(base_unrec + feasible_c4_ub),
        "d_static_certified_lb": float(base_unrec + c4_lb),
        "bnb_iters": int(bnb["bnb_iters"]),
        "bnb_residual_gap": float(bnb["bnb_gap"]),
    }


def verify_1bit_universal_spectral_converse(
    X1: np.ndarray,
    X2: np.ndarray,
    w1: float,
    w2: float,
    codewords_1bit: np.ndarray,
) -> dict[str, Any]:
    """Verify Stage 3 Sec 4.3 distribution-free 1-bit bound: tr Cov(E[V | M]) <= lambda_max(Cov(V))."""
    V = np.hstack([math.sqrt(w1) * X1, math.sqrt(w2) * X2])
    mu = np.mean(V, axis=0)
    Vc = V - mu[None, :]
    cov_v = (Vc.T @ Vc) / float(V.shape[0])
    lam_max = float(np.max(np.linalg.eigvalsh(cov_v)))

    tr_cond = 0.0
    for b_val in (0, 1):
        mk = codewords_1bit == b_val
        if np.any(mk):
            pr = float(np.mean(mk))
            diff = np.mean(V[mk], axis=0) - mu
            tr_cond += pr * float(np.dot(diff, diff))
    if tr_cond > lam_max + 1e-11:
        raise RuntimeError(f"1-bit spectral converse violated: {tr_cond} > {lam_max}")
    return {
        "lambda_max_cov_v": lam_max,
        "achieved_1bit_explained_cov_trace": tr_cond,
        "spectral_converse_slack": float(lam_max - tr_cond),
        "universal_1bit_converse_verified": True,
    }


def exact_paired_sign_flip_one_sided(diffs: Sequence[float], *, threshold: float = 0.0) -> dict[str, Any]:
    """Exact all-2^N one-sided paired sign-flip test on independent subjects (no capping, exact enumeration for N<=20)."""
    arr = np.asarray([float(v) - float(threshold) for v in diffs], dtype=np.float64)
    n = int(arr.size)
    if n <= 0 or n > 20:
        raise ValueError(f"Exact all-2^N sign-flip requires 1 <= N <= 20, got {n}")
    obs_mean = float(np.mean(arr))
    total_flips = 1 << n
    ge_count = 0
    for mask in range(total_flips):
        s_val = 0.0
        for i in range(n):
            s_val += -arr[i] if ((mask >> i) & 1) else arr[i]
        if (s_val / float(n)) >= obs_mean - 1e-15:
            ge_count += 1
    n_pos = int(np.sum(arr > 0.0))
    # Exact one-sided binomial sign test P(Bin(n, 1/2) >= n_pos)
    binom_ge = sum(math.comb(n, k) for k in range(n_pos, n + 1)) / float(total_flips)
    return {
        "n_subjects": n,
        "threshold_tested": float(threshold),
        "observed_mean_excess": obs_mean,
        "num_positive_subjects": n_pos,
        "exact_sign_flip_ge_count": int(ge_count),
        "exact_sign_flip_total": int(total_flips),
        "p_sign_flip_one_sided": float(ge_count) / float(total_flips),
        "p_binomial_sign_one_sided": float(binom_ge),
    }


def subject_cluster_bootstrap_one_sided(
    diffs: Sequence[float],
    *,
    n_boot: int,
    alpha_one_sided: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    arr = np.asarray([float(v) for v in diffs], dtype=np.float64)
    n = int(arr.size)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = np.mean(arr[idx], axis=1)
    return {
        "n_subjects": n,
        "n_boot": int(n_boot),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std_across_subjects": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "lcb_one_sided": float(np.quantile(means, float(alpha_one_sided))),
        "ci95_two_sided": [
            float(np.quantile(means, float(alpha_one_sided))),
            float(np.quantile(means, 1.0 - float(alpha_one_sided))),
        ],
        "positive_resample_fraction": float(np.mean(means > 0.0)),
    }
