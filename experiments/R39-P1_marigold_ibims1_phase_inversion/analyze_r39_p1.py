#!/usr/bin/env python3
"""Standalone pure-CPU statistical evaluator & report generator for R39-P1.

Reads ONLY immutable raw per-fact CSVs and prereg_config.json.
Fits all calibrators, selectors, and split-conformal quantiles STRICTLY on the 8 calibration scenes.
Evaluates P1-P8 on the 16 sealed evaluation scenes using ONE shared 20,000x16 scene-cluster
bootstrap index matrix (G07) and ONE 10,000-replicate phase-label permutation test.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


EXP_DIR = Path(__file__).resolve().parent
PREREG_PATH = EXP_DIR / "prereg_config.json"


def parse_vote_str(s: str) -> np.ndarray:
    return np.fromiter((2 if ch == "T" else int(ch) for ch in s), dtype=np.int8, count=len(s))


def ensemble_stats_from_votes(votes: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Given votes [..., M] in {0,1,2=tie} and gt [...] in {0,1}, compute:
    - conf: max(n0, n1) / M
    - err: 0.0 (correct majority), 1.0 (wrong majority), 0.5 (exact tie)
    - is_tie: bool
    - p_pos: n1 / M (empirical vote probability for label 1)
    """
    m = votes.shape[-1]
    n1 = np.sum(votes == 1, axis=-1).astype(np.float64) + 0.5 * np.sum(votes == 2, axis=-1).astype(np.float64)
    n0 = float(m) - n1
    conf = np.maximum(n0, n1) / float(m)
    is_tie = np.isclose(n1, n0)
    pred_pos = n1 > n0
    err = np.where(is_tie, 0.5, (pred_pos.astype(np.int64) != gt).astype(np.float64))
    p_pos = n1 / float(m)
    return conf, err, is_tie, p_pos


def make_tie_hash_array(scene_ids: List[str], n_facts: int, salt: str) -> np.ndarray:
    """Deterministic tie-breaking key per (scene, fact) strictly independent of ground truth."""
    out = np.empty((len(scene_ids), n_facts), dtype=np.float64)
    for si, sid in enumerate(scene_ids):
        for fi in range(n_facts):
            h = hashlib.sha256(f"{salt}|{sid}|{fi}".encode("utf-8")).digest()
            out[si, fi] = int.from_bytes(h[:8], "big") / float(1 << 64)
    return out


def selective_risk_exact_single(
    scores_sf: np.ndarray,
    err_sf: np.ndarray,
    tie_sf: np.ndarray,
    coverage: float,
) -> float:
    """Exact selective risk at coverage gamma over (S, F) array with deterministic hash tie-breaking."""
    sc = scores_sf.reshape(-1)
    er = err_sf.reshape(-1)
    tb = tie_sf.reshape(-1)
    n = sc.size
    k = int(math.floor(coverage * n))
    # Sort descending by (score, tie_hash)
    order = np.lexsort((-tb, -sc))
    return float(np.mean(er[order[:k]]))


def selective_risk_bootstrap_single(
    scores_sf: np.ndarray,
    err_sf: np.ndarray,
    tie_sf: np.ndarray,
    boot_weights: np.ndarray,
    coverage: float,
) -> np.ndarray:
    """Exact vectorized selective risk across B bootstrap draws (boot_weights: [B, S] integer scene counts).

    Mathematically identical to replicating each scene w[b, s] times, stably sorting all N facts by
    descending (score, tie_hash), and taking the mean error of the top floor(coverage * N) facts.
    """
    n_scenes, n_facts = scores_sf.shape
    n_total = n_scenes * n_facts
    k_keep = int(math.floor(coverage * n_total))

    sc = scores_sf.reshape(-1)
    er = err_sf.reshape(-1)
    tb = tie_sf.reshape(-1)
    scene_of = np.repeat(np.arange(n_scenes, dtype=np.int32), n_facts)

    order = np.lexsort((-tb, -sc))
    er_ord = er[order].astype(np.float64)
    scn_ord = scene_of[order]

    n_boot = boot_weights.shape[0]
    out = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        bw = boot_weights[start:end]  # [C, S]
        w_ord = bw[:, scn_ord]  # [C, N]
        cum_w = np.cumsum(w_ord, axis=1)
        idx = np.argmax(cum_w >= k_keep, axis=1)  # [C], first index reaching >= k_keep
        # Exact weighted sum of errors strictly before idx, plus exact remainder at idx
        cum_err = np.cumsum(w_ord * er_ord[None, :], axis=1)
        rows = np.arange(end - start)
        prev_w = np.where(idx > 0, cum_w[rows, np.maximum(idx - 1, 0)], 0)
        prev_err = np.where(idx > 0, cum_err[rows, np.maximum(idx - 1, 0)], 0.0)
        rem = k_keep - prev_w
        total_err = prev_err + rem * er_ord[idx]
        out[start:end] = total_err / float(k_keep)
    return out


def selective_risk_bootstrap_family(
    scores_msf: np.ndarray,
    err_msf: np.ndarray,
    tie_sf: np.ndarray,
    boot_weights: np.ndarray,
    coverage: float,
) -> Tuple[float, np.ndarray]:
    """Average selective risk over M ensembles (e.g. j=0..7 or g=0..7) on observed data and across B bootstraps."""
    m = scores_msf.shape[0]
    obs_list = []
    boot_sum = np.zeros(boot_weights.shape[0], dtype=np.float64)
    for idx in range(m):
        obs_list.append(selective_risk_exact_single(scores_msf[idx], err_msf[idx], tie_sf, coverage))
        boot_sum += selective_risk_bootstrap_single(scores_msf[idx], err_msf[idx], tie_sf, boot_weights, coverage)
    return float(np.mean(obs_list)), boot_sum / float(m)


def fit_isotonic_calibrator(conf_arr: np.ndarray, err_arr: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(conf_arr.reshape(-1), 1.0 - err_arr.reshape(-1))
    return iso


def fit_margin_calibrator(conf_arr: np.ndarray, abs_margin_arr: np.ndarray, err_arr: np.ndarray, c_reg: float):
    """Fit logistic regression predicting P(correct | conf, abs_margin), handling 0.5 ties via exact half-weights."""
    x_raw = np.column_stack([conf_arr.reshape(-1), abs_margin_arr.reshape(-1)])
    mu = x_raw.mean(axis=0)
    sd = x_raw.std(axis=0) + 1e-6
    x_std = (x_raw - mu) / sd
    err_flat = err_arr.reshape(-1)

    xs, ys, ws = [], [], []
    non_tie = ~np.isclose(err_flat, 0.5)
    if np.any(non_tie):
        xs.append(x_std[non_tie])
        ys.append((err_flat[non_tie] < 0.5).astype(np.int64))
        ws.append(np.ones(int(np.sum(non_tie)), dtype=np.float64))
    ties = np.isclose(err_flat, 0.5)
    if np.any(ties):
        xt = x_std[ties]
        nt = xt.shape[0]
        xs.extend([xt, xt])
        ys.extend([np.ones(nt, dtype=np.int64), np.zeros(nt, dtype=np.int64)])
        ws.extend([np.full(nt, 0.5), np.full(nt, 0.5)])

    x_fit = np.concatenate(xs, axis=0)
    y_fit = np.concatenate(ys, axis=0)
    w_fit = np.concatenate(ws, axis=0)
    clf = LogisticRegression(C=c_reg, solver="lbfgs", max_iter=1000)
    clf.fit(x_fit, y_fit, sample_weight=w_fit)
    return clf, mu, sd


def predict_margin_calibrator(clf, mu: np.ndarray, sd: np.ndarray, conf_arr: np.ndarray, abs_margin_arr: np.ndarray) -> np.ndarray:
    x_raw = np.column_stack([conf_arr.reshape(-1), abs_margin_arr.reshape(-1)])
    x_std = (x_raw - mu) / sd
    probs = clf.predict_proba(x_std)[:, 1]
    return probs.reshape(conf_arr.shape)


def compute_within_fact_concordance(
    conf_jsf: np.ndarray,
    err_jsf: np.ndarray,
    tie_jsf: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-scene concordance C_s and per-scene count of facts with both non-tied correct & wrong phases.

    Inputs have shape [8, S, F].
    Returns:
      scene_mixed_counts: [S] number of facts with >=1 non-tied correct phase AND >=1 non-tied wrong phase
      scene_concordance: [S] mean C_f over eligible facts in scene s (NaN if 0 eligible facts)
      fact_concordance: [S, F] C_f (NaN if not eligible)
    """
    _, n_scenes, n_facts = conf_jsf.shape
    fact_c = np.full((n_scenes, n_facts), np.nan, dtype=np.float64)
    scene_counts = np.zeros(n_scenes, dtype=np.int64)
    scene_c = np.full(n_scenes, np.nan, dtype=np.float64)

    for s in range(n_scenes):
        vals = []
        for f in range(n_facts):
            c_col = conf_jsf[:, s, f]
            e_col = err_jsf[:, s, f]
            t_col = tie_jsf[:, s, f]
            corr_c = c_col[(~t_col) & (e_col == 0.0)]
            wrong_c = c_col[(~t_col) & (e_col == 1.0)]
            if corr_c.size > 0 and wrong_c.size > 0:
                diff = corr_c[:, None] - wrong_c[None, :]
                cf = float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))
                fact_c[s, f] = cf
                vals.append(cf)
        scene_counts[s] = len(vals)
        if vals:
            scene_c[s] = float(np.mean(vals))
    return scene_counts, scene_c, fact_c


def phase_label_permutation_null(
    votes_sfjk: np.ndarray,
    gt_sf: np.ndarray,
    n_reps: int,
    seed: int,
    hc_thresh: float = 0.875,
) -> Dict[str, float]:
    """10,000-replicate phase-label permutation preserving individual maps and seed-column assignments.

    votes_sfjk: [S, F, 8, 8] in {0, 1, 2=tie}.
    For each replicate, each fact, and each seed column k=0..7 independently, permute the 8 phase rows j=0..7.
    """
    n_s, n_f, _, _ = votes_sfjk.shape
    n_tot = n_s * n_f
    v_flat = votes_sfjk.reshape(n_tot, 8, 8)
    gt_flat = gt_sf.reshape(n_tot, 1, 1)
    # Correctness per map: 1.0 correct, 0.0 wrong, 0.5 tie
    corr_map = np.where(v_flat == 2, 0.5, (v_flat == gt_flat).astype(np.float32))  # [N, 8, 8]

    # Observed recoverable rate
    row_sum_obs = np.sum(corr_map, axis=2)  # [N, 8]
    has_hc_corr_obs = np.any(row_sum_obs >= 8.0 * hc_thresh - 1e-6, axis=1)
    has_hc_wrong_obs = np.any(row_sum_obs <= 8.0 * (1.0 - hc_thresh) + 1e-6, axis=1)
    obs_recov = float(np.mean(has_hc_corr_obs & has_hc_wrong_obs))

    # Fast exact column-wise permutation: pre-sample random permutations of 0..7
    rng = np.random.default_rng(seed)
    # Note: facts where total correct count < 7 or > 57 can NEVER have both hc_wrong (<=1) and hc_correct (>=7),
    # wait: sum of one row >=7 and another row <=1 requires total correct >=7 and total wrong >=7 (total <=57).
    # Filtering trivially impossible facts speeds up permutation by ~5x with ZERO approximation!
    tot_corr = np.sum(corr_map, axis=(1, 2))
    active_mask = (tot_corr >= 7.0 - 1e-6) & (tot_corr <= 57.0 + 1e-6)
    active_corr = corr_map[active_mask]  # [M, 8, 8]
    m_act = active_corr.shape[0]

    null_rates = np.empty(n_reps, dtype=np.float64)
    if m_act == 0:
        null_rates.fill(0.0)
    else:
        # Process in chunks of replicates to keep RAM tiny
        # Generate random permutations of 0..7 via argsort of random floats
        chunk = 100
        k_idx = np.arange(8, dtype=np.int32)[None, None, None, :]
        m_idx = np.arange(m_act, dtype=np.int32)[None, :, None, None]
        for start in range(0, n_reps, chunk):
            end = min(start + chunk, n_reps)
            c = end - start
            # Shape [C, M, 8, 8]: permute axis 2 independently for each (rep, fact, col k)
            u = rng.random((c, m_act, 8, 8), dtype=np.float32)
            perm = np.argsort(u, axis=2)  # [C, M, 8, 8]
            permuted = active_corr[m_idx, perm, k_idx]  # [C, M, 8, 8]
            rsum = np.sum(permuted, axis=3)  # [C, M, 8]
            hc_c = np.any(rsum >= 7.0 - 1e-6, axis=2)
            hc_w = np.any(rsum <= 1.0 + 1e-6, axis=2)
            null_rates[start:end] = np.sum(hc_c & hc_w, axis=1) / float(n_tot)

    return {
        "obs_recoverable_rate": obs_recov,
        "perm_null_mean": float(np.mean(null_rates)),
        "perm_null_std": float(np.std(null_rates)),
        "perm_null_p95": float(np.quantile(null_rates, 0.95)),
        "perm_null_max": float(np.max(null_rates)),
        "excess_over_null": obs_recov - float(np.mean(null_rates)),
        "perm_p_value": float((1 + np.sum(null_rates >= obs_recov)) / (n_reps + 1)),
    }


def split_conformal_eval(
    cal_p_pos: np.ndarray,
    cal_gt: np.ndarray,
    eval_p_pos: np.ndarray,
    eval_gt: np.ndarray,
    alphas: List[float],
) -> Dict[str, Dict[str, float]]:
    """Calibration-only split-conformal binary ordering sets evaluated at scene level."""
    # cal_p_pos: [M, S_cal, F], cal_gt: [S_cal, F]
    cal_p_true = np.where(cal_gt[None, :, :] == 1, cal_p_pos, 1.0 - cal_p_pos)
    cal_scores = (1.0 - cal_p_true).reshape(-1)
    n_cal = cal_scores.size

    eval_s0 = eval_p_pos  # nonconformity for label 0 is 1 - (1 - p_pos) = p_pos
    eval_s1 = 1.0 - eval_p_pos  # nonconformity for label 1 is 1 - p_pos

    out: Dict[str, Dict[str, float]] = {}
    for alpha in alphas:
        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / float(n_cal))
        q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
        in0 = eval_s0 <= q_hat + 1e-12
        in1 = eval_s1 <= q_hat + 1e-12
        set_size = in0.astype(np.float64) + in1.astype(np.float64)
        covered = np.where(eval_gt[None, :, :] == 1, in1, in0).astype(np.float64)
        # Scene-averaged over M ensembles and F facts
        scene_cov = np.mean(covered, axis=(0, 2))
        scene_sz = np.mean(set_size, axis=(0, 2))
        out[f"alpha_{alpha:.2f}"] = {
            "q_hat": q_hat,
            "nominal_coverage": 1.0 - alpha,
            "eval_scene_mean_coverage": float(np.mean(scene_cov)),
            "eval_scene_min_coverage": float(np.min(scene_cov)),
            "eval_scene_mean_set_size": float(np.mean(scene_sz)),
            "eval_singleton_rate": float(np.mean(set_size == 1.0)),
            "eval_empty_rate": float(np.mean(set_size == 0.0)),
        }
    return out


def self_test_analyzer() -> None:
    """Synthetic self-test (no dataset access) verifying fast bootstrap selective risk & concordance algebra."""
    rng = np.random.default_rng(999)
    n_s, n_f = 16, 128
    scores = rng.choice([0.5, 0.625, 0.75, 0.875, 1.0], size=(n_s, n_f))
    err = rng.choice([0.0, 0.5, 1.0], size=(n_s, n_f))
    tie = rng.random((n_s, n_f))
    boot_idx = rng.integers(0, n_s, size=(50, n_s))
    boot_w = np.zeros((50, n_s), dtype=np.int32)
    for b in range(50):
        boot_w[b] = np.bincount(boot_idx[b], minlength=n_s)

    fast = selective_risk_bootstrap_single(scores, err, tie, boot_w, 0.80)
    # Compare against explicit naive resampling
    for b in range(50):
        sc_b = scores[boot_idx[b]]
        er_b = err[boot_idx[b]]
        tb_b = tie[boot_idx[b]]
        naive = selective_risk_exact_single(sc_b, er_b, tb_b, 0.80)
        assert abs(fast[b] - naive) < 1e-12, f"Bootstrap mismatch at b={b}: fast={fast[b]} naive={naive}"

    # Verify Latin-square exact map conservation
    used = set()
    for g in range(8):
        pairs = [(j, (j + g) % 8) for j in range(8)]
        assert len({p[0] for p in pairs}) == 8 and len({p[1] for p in pairs}) == 8
        for p in pairs:
            assert p not in used
            used.add(p)
    assert len(used) == 64

    # Verify phase_label_permutation_null runs cleanly and preserves exact bounds
    synth_v = rng.integers(0, 2, size=(4, 16, 8, 8), dtype=np.int8)
    synth_gt = np.ones((4, 16), dtype=np.int8)
    # Construct 1 guaranteed recoverable fact: row 0 all 1s, row 1 all 0s
    synth_v[0, 0, 0, :] = 1
    synth_v[0, 0, 1, :] = 0
    perm_out = phase_label_permutation_null(synth_v, synth_gt, n_reps=100, seed=42)
    assert 0.0 <= perm_out["obs_recoverable_rate"] <= 1.0
    assert 0.0 <= perm_out["perm_null_mean"] <= 1.0
    assert perm_out["obs_recoverable_rate"] >= 1.0 / 64.0 - 1e-12


def run_analysis() -> None:
    cfg = json.loads(PREREG_PATH.read_text())
    intake = json.loads((EXP_DIR / "intake_manifest.json").read_text())
    compute = json.loads((EXP_DIR / "compute_ledger.json").read_text())
    gates = cfg["gates"]
    st = cfg["statistics"]

    if compute["status"] != "COMPLETED":
        raise RuntimeError(f"Cannot run final evaluation: compute_ledger status is {compute['status']}")

    cal_sids = intake["cal_scene_ids"]
    eval_sids = intake["eval_scene_ids"]
    n_cal, n_eval, n_facts = len(cal_sids), len(eval_sids), int(cfg["population"]["facts_per_scene"])
    cal_idx_map = {s: i for i, s in enumerate(cal_sids)}
    eval_idx_map = {s: i for i, s in enumerate(eval_sids)}

    # Load Intervention A raw votes & margins
    arms_a = cfg["interventions"]["A_phase_mixing"]["arms"]
    votes_a_cal = {a: np.zeros((n_cal, n_facts, 8, 8), dtype=np.int8) for a in arms_a}
    votes_a_eval = {a: np.zeros((n_eval, n_facts, 8, 8), dtype=np.int8) for a in arms_a}
    gt_cal = np.zeros((n_cal, n_facts), dtype=np.int8)
    gt_eval = np.zeros((n_eval, n_facts), dtype=np.int8)

    with (EXP_DIR / "raw_intervention_a_votes.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            arm = row["arm"]
            fi = int(row["fact_idx"])
            v64 = parse_vote_str(row["votes_64"]).reshape(8, 8)
            gt = int(row["gt_label"])
            if row["split"] == "calibration":
                si = cal_idx_map[row["scene_id"]]
                votes_a_cal[arm][si, fi] = v64
                gt_cal[si, fi] = gt
            else:
                si = eval_idx_map[row["scene_id"]]
                votes_a_eval[arm][si, fi] = v64
                gt_eval[si, fi] = gt

    margins_F_cal = {a: np.zeros((8, n_cal, n_facts), dtype=np.float64) for a in arms_a}
    margins_M_cal = {a: np.zeros((8, n_cal, n_facts), dtype=np.float64) for a in arms_a}
    margins_F_eval = {a: np.zeros((8, n_eval, n_facts), dtype=np.float64) for a in arms_a}
    margins_M_eval = {a: np.zeros((8, n_eval, n_facts), dtype=np.float64) for a in arms_a}

    with (EXP_DIR / "raw_intervention_a_margins.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            arm = row["arm"]
            fi = int(row["fact_idx"])
            if row["split"] == "calibration":
                si = cal_idx_map[row["scene_id"]]
                for j in range(8):
                    margins_F_cal[arm][j, si, fi] = abs(float(row[f"m_F{j}"]))
                    margins_M_cal[arm][j, si, fi] = abs(float(row[f"m_M{j}"]))
            else:
                si = eval_idx_map[row["scene_id"]]
                for j in range(8):
                    margins_F_eval[arm][j, si, fi] = abs(float(row[f"m_F{j}"]))
                    margins_M_eval[arm][j, si, fi] = abs(float(row[f"m_M{j}"]))

    # Load Intervention B cells
    arms_b = cfg["interventions"]["B_codec_origin"]["arms"]
    p_b_eval = {a: {ab: np.zeros((n_eval, n_facts), dtype=np.float64) for ab in [(0, 0), (0, 4), (0, 8), (0, 12), (4, 0), (4, 4), (4, 8), (4, 12)]} for a in arms_b}
    p_b_cal = {a: {ab: np.zeros((n_cal, n_facts), dtype=np.float64) for ab in [(0, 0), (0, 4), (0, 8), (0, 12), (4, 0), (4, 4), (4, 8), (4, 12)]} for a in arms_b}
    with (EXP_DIR / "raw_intervention_b_cells.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            arm = row["arm"]
            fi = int(row["fact_idx"])
            target = p_b_cal if row["split"] == "calibration" else p_b_eval
            si = cal_idx_map[row["scene_id"]] if row["split"] == "calibration" else eval_idx_map[row["scene_id"]]
            for a in (0, 4):
                for b in (0, 4, 8, 12):
                    target[arm][(a, b)][si, fi] = float(row[f"p_a{a}_b{b}"])

    # Load Intervention C controls
    c_cal = {
        "flip_v": np.zeros((n_cal, n_facts, 8), dtype=np.int8),
        "flip_mg": np.zeros((n_cal, n_facts), dtype=np.float64),
        "s2_v": np.zeros((n_cal, n_facts, 4), dtype=np.int8),
        "s2_mg": np.zeros((n_cal, n_facts), dtype=np.float64),
        "s4_v": np.zeros((n_cal, n_facts, 2), dtype=np.int8),
        "s4_mg": np.zeros((n_cal, n_facts), dtype=np.float64),
        "vert": {k: np.zeros((n_cal, n_facts, 4), dtype=np.int8) for k in ("JPEG_4", "JPEG_8", "RGB_4", "RGB_8")},
        "dav2_v": {a: np.zeros((n_cal, n_facts, 1), dtype=np.int8) for a in arms_a},
        "dav2_mg": {a: np.zeros((n_cal, n_facts), dtype=np.float64) for a in arms_a},
    }
    c_eval = {
        "flip_v": np.zeros((n_eval, n_facts, 8), dtype=np.int8),
        "flip_mg": np.zeros((n_eval, n_facts), dtype=np.float64),
        "s2_v": np.zeros((n_eval, n_facts, 4), dtype=np.int8),
        "s2_mg": np.zeros((n_eval, n_facts), dtype=np.float64),
        "s4_v": np.zeros((n_eval, n_facts, 2), dtype=np.int8),
        "s4_mg": np.zeros((n_eval, n_facts), dtype=np.float64),
        "vert": {k: np.zeros((n_eval, n_facts, 4), dtype=np.int8) for k in ("JPEG_4", "JPEG_8", "RGB_4", "RGB_8")},
        "dav2_v": {a: np.zeros((n_eval, n_facts, 1), dtype=np.int8) for a in arms_a},
        "dav2_mg": {a: np.zeros((n_eval, n_facts), dtype=np.float64) for a in arms_a},
    }
    with (EXP_DIR / "raw_intervention_c_controls.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            fi = int(row["fact_idx"])
            tgt = c_cal if row["split"] == "calibration" else c_eval
            si = cal_idx_map[row["scene_id"]] if row["split"] == "calibration" else eval_idx_map[row["scene_id"]]
            tgt["flip_v"][si, fi] = parse_vote_str(row["flip_tta_8v"])
            tgt["flip_mg"][si, fi] = abs(float(row["flip_tta_margin"]))
            tgt["s2_v"][si, fi] = parse_vote_str(row["ddim2s_4v"])
            tgt["s2_mg"][si, fi] = abs(float(row["ddim2s_margin"]))
            tgt["s4_v"][si, fi] = parse_vote_str(row["ddim4s_2v"])
            tgt["s4_mg"][si, fi] = abs(float(row["ddim4s_margin"]))
            tgt["vert"]["JPEG_4"][si, fi] = parse_vote_str(row["vert_JPEG_dy4"])
            tgt["vert"]["JPEG_8"][si, fi] = parse_vote_str(row["vert_JPEG_dy8"])
            tgt["vert"]["RGB_4"][si, fi] = parse_vote_str(row["vert_RGB_dy4"])
            tgt["vert"]["RGB_8"][si, fi] = parse_vote_str(row["vert_RGB_dy8"])
            for arm in arms_a:
                tgt["dav2_v"][arm][si, fi, 0] = 2 if row[f"dav2_{arm}_vote"] == "T" else int(row[f"dav2_{arm}_vote"])
                tgt["dav2_mg"][arm][si, fi] = abs(float(row[f"dav2_{arm}_margin"]))

    # Shared deterministic tie-break arrays (independent of ground truth)
    tie_cal = make_tie_hash_array(cal_sids, n_facts, st["tie_break_salt"])
    tie_eval = make_tie_hash_array(eval_sids, n_facts, st["tie_break_salt"])

    # Shared 20,000 x 16 scene-cluster bootstrap index matrix (G07)
    n_boot = int(st["bootstrap_replicates"])
    rng_boot = np.random.default_rng(int(st["bootstrap_seed"]))
    boot_indices = rng_boot.integers(0, n_eval, size=(n_boot, n_eval), dtype=np.int32)
    boot_index_sha256 = hashlib.sha256(boot_indices.tobytes()).hexdigest()
    boot_weights = np.zeros((n_boot, n_eval), dtype=np.int32)
    for b in range(n_boot):
        boot_weights[b] = np.bincount(boot_indices[b], minlength=n_eval)

    # Helper to extract fixed F_0..7 and Latin-square mixed M_0..7 arrays from votes [S, F, 8, 8]
    def extract_FM(v_sfjk: np.ndarray, gt_sf: np.ndarray):
        # F_j: [8, S, F, 8] where axis 0 is j=0..7 and axis -1 is k=0..7
        f_votes = np.transpose(v_sfjk, (2, 0, 1, 3))
        # M_g: [8, S, F, 8] where M_g = {D_{j, (j+g)%8} : j=0..7}
        m_votes = np.empty_like(f_votes)
        for g in range(8):
            for j in range(8):
                m_votes[g, :, :, j] = v_sfjk[:, :, j, (j + g) % 8]
        f_conf, f_err, f_tie, f_p1 = ensemble_stats_from_votes(f_votes, gt_sf[None, :, :])
        m_conf, m_err, m_tie, m_p1 = ensemble_stats_from_votes(m_votes, gt_sf[None, :, :])
        return (f_conf, f_err, f_tie, f_p1), (m_conf, m_err, m_tie, m_p1)

    # =========================================================================
    # CALIBRATION-ONLY FITTING & BASELINE SELECTION (8 scenes ONLY — zero eval peeking!)
    # =========================================================================
    cov = float(st["selective_coverage_primary"])
    c_reg = float(st["cal_margin_l2_C"])

    (f_conf_cal_j, f_err_cal_j, f_tie_cal_j, f_p1_cal_j), (m_conf_cal_j, m_err_cal_j, m_tie_cal_j, m_p1_cal_j) = extract_FM(
        votes_a_cal["JPEG"], gt_cal
    )
    f_mg_cal_j = margins_F_cal["JPEG"]

    # Leave-one-scene-out CV on cal8 to select strongest fixed-phase baseline without overfitting
    loso_iso_scores = np.zeros_like(f_conf_cal_j)
    loso_mg_scores = np.zeros_like(f_conf_cal_j)
    for hold in range(n_cal):
        tr = [i for i in range(n_cal) if i != hold]
        iso_h = fit_isotonic_calibrator(f_conf_cal_j[:, tr, :], f_err_cal_j[:, tr, :])
        loso_iso_scores[:, hold, :] = iso_h.predict(f_conf_cal_j[:, hold, :].reshape(-1)).reshape(8, n_facts)
        clf_h, mu_h, sd_h = fit_margin_calibrator(f_conf_cal_j[:, tr, :], f_mg_cal_j[:, tr, :], f_err_cal_j[:, tr, :], c_reg)
        loso_mg_scores[:, hold, :] = predict_margin_calibrator(
            clf_h, mu_h, sd_h, f_conf_cal_j[:, hold, :], f_mg_cal_j[:, hold, :]
        )

    cal_fixed_r80 = {
        "fixed_raw": float(np.mean([selective_risk_exact_single(f_conf_cal_j[j], f_err_cal_j[j], tie_cal, cov) for j in range(8)])),
        "fixed_cal_iso": float(np.mean([selective_risk_exact_single(loso_iso_scores[j], f_err_cal_j[j], tie_cal, cov) for j in range(8)])),
        "fixed_cal_margin": float(np.mean([selective_risk_exact_single(loso_mg_scores[j], f_err_cal_j[j], tie_cal, cov) for j in range(8)])),
    }
    best_cal_fixed_name = min(cal_fixed_r80.keys(), key=lambda k: (cal_fixed_r80[k], k))

    # Fit final frozen fixed-phase calibrators on all 8 calibration scenes
    iso_final = fit_isotonic_calibrator(f_conf_cal_j, f_err_cal_j)
    clf_margin_final, mu_margin_final, sd_margin_final = fit_margin_calibrator(f_conf_cal_j, f_mg_cal_j, f_err_cal_j, c_reg)

    # Calibration-only selection of best multistep strategy (2-step vs 4-step, raw vs cal-margin)
    s2_conf_cal, s2_err_cal, _, _ = ensemble_stats_from_votes(c_cal["s2_v"], gt_cal)
    s4_conf_cal, s4_err_cal, _, _ = ensemble_stats_from_votes(c_cal["s4_v"], gt_cal)
    loso_s2_mg = np.zeros_like(s2_conf_cal)
    loso_s4_mg = np.zeros_like(s4_conf_cal)
    for hold in range(n_cal):
        tr = [i for i in range(n_cal) if i != hold]
        c2, m2, d2 = fit_margin_calibrator(s2_conf_cal[tr], c_cal["s2_mg"][tr], s2_err_cal[tr], c_reg)
        loso_s2_mg[hold] = predict_margin_calibrator(c2, m2, d2, s2_conf_cal[hold], c_cal["s2_mg"][hold])
        c4, m4, d4 = fit_margin_calibrator(s4_conf_cal[tr], c_cal["s4_mg"][tr], s4_err_cal[tr], c_reg)
        loso_s4_mg[hold] = predict_margin_calibrator(c4, m4, d4, s4_conf_cal[hold], c_cal["s4_mg"][hold])

    cal_multistep_r80 = {
        "ddim2s_raw": selective_risk_exact_single(s2_conf_cal, s2_err_cal, tie_cal, cov),
        "ddim2s_cal_margin": selective_risk_exact_single(loso_s2_mg, s2_err_cal, tie_cal, cov),
        "ddim4s_raw": selective_risk_exact_single(s4_conf_cal, s4_err_cal, tie_cal, cov),
        "ddim4s_cal_margin": selective_risk_exact_single(loso_s4_mg, s4_err_cal, tie_cal, cov),
    }
    best_cal_multistep_name = min(cal_multistep_r80.keys(), key=lambda k: (cal_multistep_r80[k], k))

    clf_s2_final, mu_s2_final, sd_s2_final = fit_margin_calibrator(s2_conf_cal, c_cal["s2_mg"], s2_err_cal, c_reg)
    clf_s4_final, mu_s4_final, sd_s4_final = fit_margin_calibrator(s4_conf_cal, c_cal["s4_mg"], s4_err_cal, c_reg)

    # Also fit diagnostic margin calibrator for Flip TTA (reported alongside raw Flip TTA)
    flip_conf_cal, flip_err_cal, _, _ = ensemble_stats_from_votes(c_cal["flip_v"], gt_cal)
    clf_flip_final, mu_flip_final, sd_flip_final = fit_margin_calibrator(flip_conf_cal, c_cal["flip_mg"], flip_err_cal, c_reg)

    # =========================================================================
    # SEALED EVALUATION ON 16 SCENES (2,048 PHYSICAL FACTS)
    # =========================================================================
    per_arm_summary: Dict[str, Dict] = {}
    arm_eval_FM = {}
    for arm in arms_a:
        f_tup, m_tup = extract_FM(votes_a_eval[arm], gt_eval)
        arm_eval_FM[arm] = (f_tup, m_tup)
        f_conf, f_err, f_tie, f_p1 = f_tup
        m_conf, m_err, m_tie, m_p1 = m_tup

        sc_cnt, sc_conc, _ = compute_within_fact_concordance(f_conf, f_err, f_tie)
        hc_thr = float(cfg["interventions"]["A_phase_mixing"]["high_conf_threshold"])
        hcw_f = (f_conf >= hc_thr - 1e-9) & (f_err == 1.0)
        hcw_m = (m_conf >= hc_thr - 1e-9) & (m_err == 1.0)
        hcc_f = (f_conf >= hc_thr - 1e-9) & (f_err == 0.0)

        recov_rate = float(np.mean(np.any(hcw_f, axis=0) & np.any(hcc_f, axis=0)))
        r80_f_obs, _ = selective_risk_bootstrap_family(f_conf, f_err, tie_eval, boot_weights[:1], cov)
        r80_m_obs, _ = selective_risk_bootstrap_family(m_conf, m_err, tie_eval, boot_weights[:1], cov)

        # Within-fact variance decomposition (law of total variance across 8x8 maps)
        v_map = votes_a_eval[arm]
        corr_map = np.where(v_map == 2, 0.5, (v_map == gt_eval[:, :, None, None]).astype(np.float64))
        p_phi = np.mean(corr_map, axis=3)  # [S, F, 8]
        within_var = float(np.mean(p_phi * (1.0 - p_phi)))
        between_var = float(np.mean(np.var(p_phi, axis=2)))
        total_var = within_var + between_var

        # DAV2 on same arm
        d2_conf, d2_err, _, _ = ensemble_stats_from_votes(c_eval["dav2_v"][arm], gt_eval)
        d2_r80 = selective_risk_exact_single(c_eval["dav2_mg"][arm], d2_err, tie_eval, cov)

        per_arm_summary[arm] = {
            "fixed_full_err": float(np.mean(f_err)),
            "fixed_j0_full_err": float(np.mean(f_err[0])),
            "mixed_full_err": float(np.mean(m_err)),
            "fixed_tie_rate": float(np.mean(f_tie)),
            "mixed_tie_rate": float(np.mean(m_tie)),
            "fixed_hcw_rate": float(np.mean(hcw_f)),
            "mixed_hcw_rate": float(np.mean(hcw_m)),
            "fixed_r80": r80_f_obs,
            "fixed_j0_r80": selective_risk_exact_single(f_conf[0], f_err[0], tie_eval, cov),
            "mixed_r80": r80_m_obs,
            "scenes_ge8_mixed_facts": int(np.sum(sc_cnt >= 8)),
            "total_mixed_facts": int(np.sum(sc_cnt)),
            "concordance_scene_mean": float(np.nanmean(sc_conc)) if np.any(~np.isnan(sc_conc)) else float("nan"),
            "recoverable_hc_rate": recov_rate,
            "var_within_phase": within_var,
            "var_between_phase": between_var,
            "var_total": total_var,
            "between_var_share": between_var / (total_var + 1e-12),
            "dav2_full_err": float(np.mean(d2_err)),
            "dav2_r80_by_margin": d2_r80,
        }

    # Detailed Primary JPEG Evaluation (P1-P8) with FULL 20,000 paired scene-cluster bootstrap
    (f_conf_j, f_err_j, f_tie_j, f_p1_j), (m_conf_j, m_err_j, m_tie_j, m_p1_j) = arm_eval_FM["JPEG"]
    f_mg_j = margins_F_eval["JPEG"]

    # P1 & P2: Support and within-fact confidence concordance
    p1_scene_counts, p2_scene_conc, _ = compute_within_fact_concordance(f_conf_j, f_err_j, f_tie_j)
    p1_n_scenes = int(np.sum(p1_scene_counts >= int(gates["P1_min_mixed_facts_per_scene"])))
    p1_pass = p1_n_scenes >= int(gates["P1_min_scenes_ge8_mixed_facts"])

    p2_obs = float(np.nanmean(p2_scene_conc)) if np.any(~np.isnan(p2_scene_conc)) else float("nan")
    p2_boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        vals = p2_scene_conc[boot_indices[b]]
        valid = vals[~np.isnan(vals)]
        p2_boot[b] = float(np.mean(valid)) if valid.size > 0 else np.nan
    p2_upper95 = float(np.nanquantile(p2_boot, 0.95))
    p2_lower95 = float(np.nanquantile(p2_boot, 0.05))
    p2_pass = (not math.isnan(p2_obs)) and (p2_obs < float(gates["P2_max_concordance"])) and (p2_upper95 < float(gates["P2_max_upper95_concordance"]))

    # P3: Recoverable confident errors vs 10,000-rep phase-label permutation null
    p3_perm = phase_label_permutation_null(
        votes_a_eval["JPEG"],
        gt_eval,
        n_reps=int(st["permutation_replicates"]),
        seed=int(st["permutation_seed"]),
        hc_thresh=float(cfg["interventions"]["A_phase_mixing"]["high_conf_threshold"]),
    )
    p3_pass = (p3_perm["obs_recoverable_rate"] >= float(gates["P3_min_recoverable_rate"])) and (
        p3_perm["excess_over_null"] >= float(gates["P3_min_excess_over_perm_null"])
    )

    # P4: High-confidence failure reduction (fixed vs mixed)
    hc_thr = float(cfg["interventions"]["A_phase_mixing"]["high_conf_threshold"])
    hcw_f_scene = np.mean((f_conf_j >= hc_thr - 1e-9) & (f_err_j == 1.0), axis=(0, 2))  # [S]
    hcw_m_scene = np.mean((m_conf_j >= hc_thr - 1e-9) & (m_err_j == 1.0), axis=(0, 2))  # [S]
    hcw_f_obs = float(np.mean(hcw_f_scene))
    hcw_m_obs = float(np.mean(hcw_m_scene))
    p4_abs_red = hcw_f_obs - hcw_m_obs
    p4_rel_red = (p4_abs_red / hcw_f_obs) if hcw_f_obs > 0.0 else 0.0
    hcw_f_boot = np.mean(hcw_f_scene[boot_indices], axis=1)
    hcw_m_boot = np.mean(hcw_m_scene[boot_indices], axis=1)
    p4_abs_boot = hcw_f_boot - hcw_m_boot
    p4_rel_boot = np.where(hcw_f_boot > 0.0, p4_abs_boot / np.maximum(hcw_f_boot, 1e-12), 0.0)
    p4_pass = (p4_rel_red >= float(gates["P4_min_relative_hcw_reduction"])) and (
        p4_abs_red >= float(gates["P4_min_absolute_hcw_reduction"])
    )

    # P5: Selective risk at 80% coverage vs strongest calibration-selected fixed-phase baseline
    f_iso_eval = iso_final.predict(f_conf_j.reshape(-1)).reshape(f_conf_j.shape)
    f_mg_eval = predict_margin_calibrator(clf_margin_final, mu_margin_final, sd_margin_final, f_conf_j, f_mg_j)

    r80_mixed_obs, r80_mixed_boot = selective_risk_bootstrap_family(m_conf_j, m_err_j, tie_eval, boot_weights, cov)
    r80_fraw_obs, r80_fraw_boot = selective_risk_bootstrap_family(f_conf_j, f_err_j, tie_eval, boot_weights, cov)
    r80_fiso_obs, r80_fiso_boot = selective_risk_bootstrap_family(f_iso_eval, f_err_j, tie_eval, boot_weights, cov)
    r80_fmg_obs, r80_fmg_boot = selective_risk_bootstrap_family(f_mg_eval, f_err_j, tie_eval, boot_weights, cov)

    fixed_eval_map = {
        "fixed_raw": (r80_fraw_obs, r80_fraw_boot),
        "fixed_cal_iso": (r80_fiso_obs, r80_fiso_boot),
        "fixed_cal_margin": (r80_fmg_obs, r80_fmg_boot),
    }
    best_fixed_obs, best_fixed_boot = fixed_eval_map[best_cal_fixed_name]
    p5_gain_obs = best_fixed_obs - r80_mixed_obs
    p5_gain_boot = best_fixed_boot - r80_mixed_boot
    p5_lower95 = float(np.quantile(p5_gain_boot, 0.05))
    p5_upper95 = float(np.quantile(p5_gain_boot, 0.95))
    p5_pass = (p5_gain_obs >= float(gates["P5_min_selective80_gain_over_best_cal_fixed"])) and (p5_lower95 > 0.0)

    # Randomized 8-member shift TTA baselines from the EXACT SAME 64 maps
    rng_rtta = np.random.default_rng(int(cfg["interventions"]["C_controls"]["rand_shift_tta_seed"]))
    v_j_eval = votes_a_eval["JPEG"]  # [S, F, 8, 8]
    # Variant 1: Uniform random partition of the 64 maps into 8 groups of 8 (zero map duplication)
    perm64 = rng_rtta.permutation(64).reshape(8, 8)
    v_flat64 = v_j_eval.reshape(n_eval, n_facts, 64)
    r_part_votes = np.transpose(v_flat64[:, :, perm64], (2, 0, 1, 3))  # [8, S, F, 8]
    r_part_conf, r_part_err, _, _ = ensemble_stats_from_votes(r_part_votes, gt_eval[None, :, :])
    r80_rpart_obs, r80_rpart_boot = selective_risk_bootstrap_family(r_part_conf, r_part_err, tie_eval, boot_weights, cov)

    # Variant 2: 8 i.i.d. uniform random phase choices j ~ Uniform(0..7) paired with seeds k=0..7 (8 independent reps)
    r_iid_votes = np.empty((8, n_eval, n_facts, 8), dtype=np.int8)
    for g in range(8):
        js = rng_rtta.integers(0, 8, size=(n_eval, n_facts, 8))
        for k in range(8):
            r_iid_votes[g, :, :, k] = v_j_eval[
                np.arange(n_eval)[:, None], np.arange(n_facts)[None, :], js[:, :, k], k
            ]
    r_iid_conf, r_iid_err, _, _ = ensemble_stats_from_votes(r_iid_votes, gt_eval[None, :, :])
    r80_riid_obs, r80_riid_boot = selective_risk_bootstrap_family(r_iid_conf, r_iid_err, tie_eval, boot_weights, cov)

    # P6: No concealed full-coverage accuracy deterioration (mixed <= fixed, upper 95% deterioration < 1 pp)
    err_f_scene = np.mean(f_err_j, axis=(0, 2))  # [S]
    err_m_scene = np.mean(m_err_j, axis=(0, 2))  # [S]
    p6_det_obs = float(np.mean(err_m_scene - err_f_scene))
    p6_det_boot = np.mean((err_m_scene - err_f_scene)[boot_indices], axis=1)
    p6_upper95 = float(np.quantile(p6_det_boot, 0.95))
    p6_lower95 = float(np.quantile(p6_det_boot, 0.05))
    p6_pass = (p6_det_obs <= float(gates["P6_max_full_error_deterioration"]) + 1e-12) and (
        p6_upper95 < float(gates["P6_max_upper95_deterioration"])
    )

    # P7: Independent codec-origin interaction S_c = E_facts[d_0 * d_8]
    s_scene: Dict[str, np.ndarray] = {}
    s_obs: Dict[str, float] = {}
    s_boot: Dict[str, np.ndarray] = {}
    d_stats: Dict[str, Dict[str, float]] = {}
    for arm in arms_b:
        p = p_b_eval[arm]
        d0 = 0.5 * (p[(0, 0)] + p[(4, 4)] - p[(0, 4)] - p[(4, 0)])
        d8 = 0.5 * (p[(0, 8)] + p[(4, 12)] - p[(0, 12)] - p[(4, 8)])
        prod = d0 * d8  # [S, F]
        sc_s = np.mean(prod, axis=1)  # [S]
        s_scene[arm] = sc_s
        s_obs[arm] = float(np.mean(sc_s))
        s_boot[arm] = np.mean(sc_s[boot_indices], axis=1)
        d_stats[arm] = {
            "S_obs": s_obs[arm],
            "S_boot_lower95": float(np.quantile(s_boot[arm], 0.05)),
            "S_boot_upper95": float(np.quantile(s_boot[arm], 0.95)),
            "mean_abs_d0": float(np.mean(np.abs(d0))),
            "mean_abs_d8": float(np.mean(np.abs(d8))),
            "corr_d0_d8": float(np.corrcoef(d0.reshape(-1), d8.reshape(-1))[0, 1])
            if (np.std(d0) > 0 and np.std(d8) > 0)
            else 0.0,
        }
    diff_jp2_obs = s_obs["JPEG"] - s_obs["JPEG2000"]
    diff_rgb_obs = s_obs["JPEG"] - s_obs["RGB"]
    diff_jp2_boot = s_boot["JPEG"] - s_boot["JPEG2000"]
    diff_rgb_boot = s_boot["JPEG"] - s_boot["RGB"]
    diff_jp2_l95 = float(np.quantile(diff_jp2_boot, 0.05))
    diff_rgb_l95 = float(np.quantile(diff_rgb_boot, 0.05))
    p7_pass = (
        (s_obs["JPEG"] >= float(gates["P7_min_S_JPEG"]))
        and (diff_jp2_obs >= float(gates["P7_min_excess_over_JP2"]))
        and (diff_rgb_obs >= float(gates["P7_min_excess_over_RGB"]))
        and (diff_jp2_l95 > 0.0)
        and (diff_rgb_l95 > 0.0)
    )

    # P8: Practical nontriviality at 80% coverage vs stronger of Flip TTA or best cal-selected multistep
    flip_conf_e, flip_err_e, _, _ = ensemble_stats_from_votes(c_eval["flip_v"], gt_eval)
    flip_mg_cal_e = predict_margin_calibrator(clf_flip_final, mu_flip_final, sd_flip_final, flip_conf_e, c_eval["flip_mg"])
    r80_flip_raw_obs = selective_risk_exact_single(flip_conf_e, flip_err_e, tie_eval, cov)
    r80_flip_raw_boot = selective_risk_bootstrap_single(flip_conf_e, flip_err_e, tie_eval, boot_weights, cov)
    r80_flip_mg_obs = selective_risk_exact_single(flip_mg_cal_e, flip_err_e, tie_eval, cov)
    r80_flip_mg_boot = selective_risk_bootstrap_single(flip_mg_cal_e, flip_err_e, tie_eval, boot_weights, cov)

    s2_conf_e, s2_err_e, _, _ = ensemble_stats_from_votes(c_eval["s2_v"], gt_eval)
    s4_conf_e, s4_err_e, _, _ = ensemble_stats_from_votes(c_eval["s4_v"], gt_eval)
    s2_mg_cal_e = predict_margin_calibrator(clf_s2_final, mu_s2_final, sd_s2_final, s2_conf_e, c_eval["s2_mg"])
    s4_mg_cal_e = predict_margin_calibrator(clf_s4_final, mu_s4_final, sd_s4_final, s4_conf_e, c_eval["s4_mg"])

    multistep_eval_map = {
        "ddim2s_raw": (
            selective_risk_exact_single(s2_conf_e, s2_err_e, tie_eval, cov),
            selective_risk_bootstrap_single(s2_conf_e, s2_err_e, tie_eval, boot_weights, cov),
            float(np.mean(s2_err_e)),
        ),
        "ddim2s_cal_margin": (
            selective_risk_exact_single(s2_mg_cal_e, s2_err_e, tie_eval, cov),
            selective_risk_bootstrap_single(s2_mg_cal_e, s2_err_e, tie_eval, boot_weights, cov),
            float(np.mean(s2_err_e)),
        ),
        "ddim4s_raw": (
            selective_risk_exact_single(s4_conf_e, s4_err_e, tie_eval, cov),
            selective_risk_bootstrap_single(s4_conf_e, s4_err_e, tie_eval, boot_weights, cov),
            float(np.mean(s4_err_e)),
        ),
        "ddim4s_cal_margin": (
            selective_risk_exact_single(s4_mg_cal_e, s4_err_e, tie_eval, cov),
            selective_risk_bootstrap_single(s4_mg_cal_e, s4_err_e, tie_eval, boot_weights, cov),
            float(np.mean(s4_err_e)),
        ),
    }
    best_ms_obs, best_ms_boot, best_ms_full = multistep_eval_map[best_cal_multistep_name]
    stronger_p8_name = "flip_tta_raw" if r80_flip_raw_obs <= best_ms_obs else best_cal_multistep_name
    stronger_p8_obs = min(r80_flip_raw_obs, best_ms_obs)
    stronger_p8_boot = np.minimum(r80_flip_raw_boot, best_ms_boot)
    p8_gain_obs = stronger_p8_obs - r80_mixed_obs
    p8_gain_boot = stronger_p8_boot - r80_mixed_boot
    p8_lower95 = float(np.quantile(p8_gain_boot, 0.05))
    p8_pass = p8_gain_obs >= float(gates["P8_min_selective80_gain_over_stronger_flip_or_multistep"])

    # Vertical shift negative control summary (comparing dy=4 vs dy=8 disagreement with dy=0)
    vert_summary = {}
    for arm in ("JPEG", "RGB"):
        v0 = votes_a_eval[arm][:, :, 0, :4]
        p0 = np.mean(np.where(v0 == 2, 0.5, (v0 == gt_eval[:, :, None]).astype(np.float64)), axis=2)
        for dy in (4, 8):
            vd = c_eval["vert"][f"{arm}_{dy}"]
            pd = np.mean(np.where(vd == 2, 0.5, (vd == gt_eval[:, :, None]).astype(np.float64)), axis=2)
            vert_summary[f"{arm}_dy{dy}"] = {
                "mean_abs_p_shift_from_dy0": float(np.mean(np.abs(pd - p0))),
                "mean_acc": float(np.mean(pd)),
                "flip_majority_rate_vs_dy0": float(np.mean((pd > 0.5) != (p0 > 0.5))),
            }

    # Split-conformal sets (calibration-only fitting, eval scene-level coverage & set size)
    conformal_fixed = split_conformal_eval(f_p1_cal_j, gt_cal, f_p1_j, gt_eval, st["conformal_alphas"])
    conformal_mixed = split_conformal_eval(m_p1_cal_j, gt_cal, m_p1_j, gt_eval, st["conformal_alphas"])

    # VAE encode-decode diagnostic summary (if present)
    vae_summary = {}
    vae_csv = EXP_DIR / "raw_vae_diagnostic.csv"
    if vae_csv.exists() and vae_csv.stat().st_size > 0:
        vae_by_arm_eval: Dict[str, List[Dict]] = {}
        with vae_csv.open("r", newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] == "evaluation":
                    vae_by_arm_eval.setdefault(row["arm"], []).append(row)
        for arm, rows in vae_by_arm_eval.items():
            mat_j = np.array([[float(r[f"vae_l1_j{j}"]) for j in range(8)] for r in rows], dtype=np.float64)
            # Codec-origin interaction on VAE pixel L1 error
            e00 = np.array([float(r["vae_l1_a0_b0"]) for r in rows])
            e04 = np.array([float(r["vae_l1_a0_b4"]) for r in rows])
            e08 = np.array([float(r["vae_l1_a0_b8"]) for r in rows])
            e012 = np.array([float(r["vae_l1_a0_b12"]) for r in rows])
            e40 = np.array([float(r["vae_l1_a4_b0"]) for r in rows])
            e44 = np.array([float(r["vae_l1_a4_b4"]) for r in rows])
            e48 = np.array([float(r["vae_l1_a4_b8"]) for r in rows])
            e412 = np.array([float(r["vae_l1_a4_b12"]) for r in rows])
            vd0 = 0.5 * (e00 + e44 - e04 - e40)
            vd8 = 0.5 * (e08 + e412 - e012 - e48)
            vae_summary[arm] = {
                "mean_l1_by_phase_j0_to_j7": [round(float(x), 4) for x in np.mean(mat_j, axis=0)],
                "aligned_j0_minus_halfstride_j4_l1": float(np.mean(mat_j[:, 0] - mat_j[:, 4])),
                "vae_mean_d0": float(np.mean(vd0)),
                "vae_mean_d8": float(np.mean(vd8)),
                "vae_S_l1_d0_times_d8": float(np.mean(vd0 * vd8)),
            }

    # Per-scene summary CSV for complete audit transparency (G07/G08)
    scene_rows = []
    for si, sid in enumerate(eval_sids):
        scene_rows.append(
            {
                "scene_id": sid,
                "mixed_facts_count": int(p1_scene_counts[si]),
                "concordance_C_s": "" if math.isnan(p2_scene_conc[si]) else f"{p2_scene_conc[si]:.6f}",
                "fixed_full_err": f"{err_f_scene[si]:.6f}",
                "mixed_full_err": f"{err_m_scene[si]:.6f}",
                "fixed_hcw": f"{hcw_f_scene[si]:.6f}",
                "mixed_hcw": f"{hcw_m_scene[si]:.6f}",
                "S_JPEG": f"{s_scene['JPEG'][si]:.6f}",
                "S_JP2": f"{s_scene['JPEG2000'][si]:.6f}",
                "S_RGB": f"{s_scene['RGB'][si]:.6f}",
                "dav2_JPEG_err": f"{float(np.mean(ensemble_stats_from_votes(c_eval['dav2_v']['JPEG'][si], gt_eval[si])[1])):.6f}",
            }
        )
    with (EXP_DIR / "eval_scene_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()))
        w.writeheader()
        w.writerows(scene_rows)

    all_gates = {
        "P1_adequate_support": {
            "pass": bool(p1_pass),
            "scenes_ge8_mixed_facts": p1_n_scenes,
            "threshold": int(gates["P1_min_scenes_ge8_mixed_facts"]),
            "total_mixed_facts_eval": int(np.sum(p1_scene_counts)),
            "per_scene_counts": [int(x) for x in p1_scene_counts],
        },
        "P2_confidence_inversion": {
            "pass": bool(p2_pass),
            "C_obs": p2_obs,
            "C_boot_lower95": p2_lower95,
            "C_boot_upper95": p2_upper95,
            "threshold_obs": float(gates["P2_max_concordance"]),
            "threshold_upper95": float(gates["P2_max_upper95_concordance"]),
        },
        "P3_recoverable_confident_errors": {
            "pass": bool(p3_pass),
            **p3_perm,
            "threshold_rate": float(gates["P3_min_recoverable_rate"]),
            "threshold_excess": float(gates["P3_min_excess_over_perm_null"]),
        },
        "P4_hcw_reduction": {
            "pass": bool(p4_pass),
            "hcw_fixed": hcw_f_obs,
            "hcw_mixed": hcw_m_obs,
            "abs_reduction": p4_abs_red,
            "rel_reduction": p4_rel_red,
            "abs_reduction_boot_lower95": float(np.quantile(p4_abs_boot, 0.05)),
            "rel_reduction_boot_lower95": float(np.quantile(p4_rel_boot, 0.05)),
            "threshold_rel": float(gates["P4_min_relative_hcw_reduction"]),
            "threshold_abs": float(gates["P4_min_absolute_hcw_reduction"]),
        },
        "P5_selective80_decision_benefit": {
            "pass": bool(p5_pass),
            "cal8_selected_best_fixed": best_cal_fixed_name,
            "cal8_loso_fixed_r80": cal_fixed_r80,
            "eval_r80_mixed": r80_mixed_obs,
            "eval_r80_fixed_raw": r80_fraw_obs,
            "eval_r80_fixed_cal_iso": r80_fiso_obs,
            "eval_r80_fixed_cal_margin": r80_fmg_obs,
            "eval_r80_best_cal_fixed": best_fixed_obs,
            "gain_vs_best_cal_fixed": p5_gain_obs,
            "gain_boot_lower95": p5_lower95,
            "gain_boot_upper95": p5_upper95,
            "threshold_gain": float(gates["P5_min_selective80_gain_over_best_cal_fixed"]),
        },
        "P6_no_concealed_deterioration": {
            "pass": bool(p6_pass),
            "fixed_full_err": float(np.mean(err_f_scene)),
            "mixed_full_err": float(np.mean(err_m_scene)),
            "deterioration_mixed_minus_fixed": p6_det_obs,
            "deterioration_boot_lower95": p6_lower95,
            "deterioration_boot_upper95": p6_upper95,
            "threshold_obs": float(gates["P6_max_full_error_deterioration"]),
            "threshold_upper95": float(gates["P6_max_upper95_deterioration"]),
        },
        "P7_codec_origin_interaction": {
            "pass": bool(p7_pass),
            "per_arm": d_stats,
            "diff_JPEG_minus_JP2": diff_jp2_obs,
            "diff_JPEG_minus_JP2_lower95": diff_jp2_l95,
            "diff_JPEG_minus_RGB": diff_rgb_obs,
            "diff_JPEG_minus_RGB_lower95": diff_rgb_l95,
            "threshold_S_JPEG": float(gates["P7_min_S_JPEG"]),
            "threshold_diff": float(gates["P7_min_excess_over_JP2"]),
        },
        "P8_practical_nontriviality": {
            "pass": bool(p8_pass),
            "cal8_selected_best_multistep": best_cal_multistep_name,
            "cal8_loso_multistep_r80": cal_multistep_r80,
            "eval_r80_mixed": r80_mixed_obs,
            "eval_r80_flip_tta_raw": r80_flip_raw_obs,
            "eval_full_err_flip_tta": float(np.mean(flip_err_e)),
            "eval_r80_flip_tta_cal_margin_diag": r80_flip_mg_obs,
            "eval_r80_best_cal_multistep": best_ms_obs,
            "eval_full_err_best_cal_multistep": best_ms_full,
            "eval_multistep_all": {k: {"r80": v[0], "full_err": v[2]} for k, v in multistep_eval_map.items()},
            "stronger_competitor": stronger_p8_name,
            "stronger_competitor_r80": stronger_p8_obs,
            "gain_vs_stronger": p8_gain_obs,
            "gain_vs_stronger_boot_lower95": p8_lower95,
            "gain_vs_flip_raw": r80_flip_raw_obs - r80_mixed_obs,
            "gain_vs_best_multistep": best_ms_obs - r80_mixed_obs,
            "threshold_gain": float(gates["P8_min_selective80_gain_over_stronger_flip_or_multistep"]),
        },
    }

    n_passed = sum(1 for v in all_gates.values() if v["pass"])
    overall_pass = n_passed == 8

    # Check randomized shift TTA proximity note from R39-REV Section 3.5
    rand_shift_summary = {
        "rand_partition64_r80": r80_rpart_obs,
        "rand_partition64_full_err": float(np.mean(r_part_err)),
        "rand_iid_shift_r80": r80_riid_obs,
        "rand_iid_shift_full_err": float(np.mean(r_iid_err)),
        "mixed_latin_minus_rand_part64_r80": r80_mixed_obs - r80_rpart_obs,
        "mixed_latin_minus_rand_iid_r80": r80_mixed_obs - r80_riid_obs,
        "rand_tta_matches_latin_within_1pp": abs(r80_mixed_obs - r80_riid_obs) <= 0.01,
    }

    # Codec byte ledger summary
    codec_summary: Dict[str, Dict] = {}
    with (EXP_DIR / "codec_byte_ledger.csv").open("r", newline="") as f:
        by_arm: Dict[str, List[Dict]] = {}
        for row in csv.DictReader(f):
            if int(row["codec_origin_a"]) == 0:
                by_arm.setdefault(row["arm"], []).append(row)
        for arm, rows in by_arm.items():
            tot = [int(r["total_bytes"]) for r in rows]
            use = [int(r["useful_payload_bytes"]) for r in rows]
            pad = [int(r["padding_bytes"]) for r in rows]
            psnr = [float(r["psnr_db"]) for r in rows]
            codec_summary[arm] = {
                "n_scenes": len(rows),
                "total_bytes_min": min(tot),
                "total_bytes_max": max(tot),
                "useful_bytes_mean": float(np.mean(use)),
                "padding_bytes_mean": float(np.mean(pad)),
                "psnr_db_mean": float(np.mean(psnr)),
            }

    summary = {
        "experiment_id": cfg["experiment_id"],
        "overall_verdict": "PASS_ALL_8_GATES" if overall_pass else f"FAIL_PREREG_GATES ({n_passed}/8 PASSED)",
        "gates_passed_count": n_passed,
        "gates_total": 8,
        "bootstrap_replicates": n_boot,
        "bootstrap_index_matrix_sha256": boot_index_sha256,
        "permutation_replicates": int(st["permutation_replicates"]),
        "gates": all_gates,
        "per_arm_summary_eval16": per_arm_summary,
        "randomized_shift_tta_eval16": rand_shift_summary,
        "vertical_controls_eval16": vert_summary,
        "split_conformal_jpeg_eval16": {"fixed_phase": conformal_fixed, "mixed_phase": conformal_mixed},
        "vae_roundtrip_diagnostic_eval16": vae_summary,
        "codec_byte_summary_a0": codec_summary,
        "compute_ledger_ref": {
            "effective_gpu_sec": compute["effective_gpu_sec"],
            "effective_gpu_minutes": compute["effective_gpu_minutes"],
            "hard_cap_gpu_seconds": compute["hard_cap_gpu_seconds"],
            "within_cap": compute["within_cap"],
            "peak_vram_torch_allocated_mib": compute["peak_vram_torch_allocated_mib"],
            "peak_vram_nvsmi_pid_mib": compute["peak_vram_nvsmi_pid_mib"],
            "marigold_unet_evals": compute["counters"]["marigold_unet_evals"],
            "marigold_vae_encodes": compute["counters"]["marigold_vae_encodes"],
            "marigold_vae_decodes": compute["counters"]["marigold_vae_decodes"],
            "dav2_forward_calls": compute["counters"]["dav2_forward_calls"],
        },
    }
    (EXP_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Generate concise auditable REPORT.md
    lines = [
        f"# R39-P1 Pilot Report — Frozen Marigold Depth v1.1 on iBims-1 ({summary['overall_verdict']})",
        "",
        "## 1. Binding Gate Scorecard (16 Sealed Evaluation Scenes, 2,048 Physical Facts)",
        "",
        f"- **Overall Binding Verdict**: **`{summary['overall_verdict']}`**",
        f"- **Shared Paired Scene-Cluster Bootstrap**: `{n_boot:,}` replicates (SHA-256: `{boot_index_sha256[:16]}...`)",
        f"- **Phase-Label Permutation Null**: `{st['permutation_replicates']:,}` replicates",
        f"- **Actual Compute**: `{compute['effective_gpu_sec']:.2f}` GPU-s (`{compute['effective_gpu_minutes']:.3f}` A800 GPU-min / `30.0` cap, `within_cap={compute['within_cap']}`), peak VRAM `{compute['peak_vram_torch_allocated_mib']:.1f}` MiB (PyTorch alloc) / `{compute['peak_vram_nvsmi_pid_mib']}` MiB (`nvidia-smi` PID), `{compute['counters']['marigold_unet_evals']}` Marigold UNet evals, `{compute['counters']['dav2_forward_calls']}` DAV2 calls.",
        "",
        "| Gate | Description | Observed | 95% Bound / Null | Pre-Registered Threshold | Verdict |",
        "|---|---|---:|---:|---|:---:|",
        f"| **P1** | Scenes with >=8 mixed-outcome facts | `{p1_n_scenes}/16` (`{int(np.sum(p1_scene_counts))}` facts) | — | `>= 12/16` | **{'PASS' if p1_pass else 'FAIL'}** |",
        f"| **P2** | Within-fact confidence concordance `C` | `{p2_obs:.4f}` | upper95=`{p2_upper95:.4f}` | `C < 0.45` & upper95 `< 0.50` | **{'PASS' if p2_pass else 'FAIL'}** |",
        f"| **P3** | Recoverable HC errors vs perm null | `{100*p3_perm['obs_recoverable_rate']:.2f}%` | null=`{100*p3_perm['perm_null_mean']:.2f}%` (`+{100*p3_perm['excess_over_null']:.2f} pp`) | `>= 10%` & excess `>= 3 pp` | **{'PASS' if p3_pass else 'FAIL'}** |",
        f"| **P4** | HC wrong reduction (mixed vs fixed) | `{100*hcw_f_obs:.2f}% -> {100*hcw_m_obs:.2f}%` (`-{100*p4_abs_red:.2f} pp`, `{100*p4_rel_red:.1f}%` rel) | lower95=`{100*all_gates['P4_hcw_reduction']['abs_reduction_boot_lower95']:.2f} pp` | `>= 25%` rel & `>= 1 pp` abs | **{'PASS' if p4_pass else 'FAIL'}** |",
        f"| **P5** | 80%-cov error gain vs best cal fixed (`{best_cal_fixed_name}`) | `+{100*p5_gain_obs:.2f} pp` (`{100*best_fixed_obs:.2f}% -> {100*r80_mixed_obs:.2f}%`) | lower95=`{100*p5_lower95:+.2f} pp` | `>= 2.00 pp` & lower95 `> 0` | **{'PASS' if p5_pass else 'FAIL'}** |",
        f"| **P6** | Full-coverage deterioration (`mixed - fixed`) | `{100*p6_det_obs:+.2f} pp` (`{100*float(np.mean(err_f_scene)):.2f}% -> {100*float(np.mean(err_m_scene)):.2f}%`) | upper95=`{100*p6_upper95:+.2f} pp` | `<= 0.00 pp` & upper95 `< 1.00 pp` | **{'PASS' if p6_pass else 'FAIL'}** |",
        f"| **P7** | Codec-origin replication `S_JPEG` vs `JP2`, `RGB` | `S_JPEG={s_obs['JPEG']:+.5f}` (`S_JP2={s_obs['JPEG2000']:+.5f}`, `S_RGB={s_obs['RGB']:+.5f}`) | L95(J-J2)=`{diff_jp2_l95:+.5f}`, L95(J-R)=`{diff_rgb_l95:+.5f}` | `S_J>=0.010`, both diffs `>=0.005` & L95 `>0` | **{'PASS' if p7_pass else 'FAIL'}** |",
        f"| **P8** | 80%-cov gain vs stronger of Flip TTA / `{best_cal_multistep_name}` | `+{100*p8_gain_obs:.2f} pp` vs `{stronger_p8_name}` (`{100*stronger_p8_obs:.2f}%`) | lower95=`{100*p8_lower95:+.2f} pp` | `>= 1.00 pp` | **{'PASS' if p8_pass else 'FAIL'}** |",
        "",
        "## 2. Cross-Codec, Deterministic Model, and Equal-Byte Comparison (16 Eval Scenes)",
        "",
        "| Arm | Transmitted Bytes | Mean Useful Bytes | Fixed Full Err | Mixed Full Err | Fixed R80 | Mixed R80 | Fixed HCW | Mixed HCW | Conc `C` | Between-Phase Var Share | DAV2 Full Err | DAV2 R80 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms_a:
        s = per_arm_summary[arm]
        tb = "Uncompressed" if arm == "RGB" else f"{codec_summary[arm]['total_bytes_max']}"
        ub = "—" if arm == "RGB" else f"{codec_summary[arm]['useful_bytes_mean']:.1f}"
        lines.append(
            f"| **{arm}** | {tb} | {ub} | `{100*s['fixed_full_err']:.2f}%` | `{100*s['mixed_full_err']:.2f}%` | "
            f"`{100*s['fixed_r80']:.2f}%` | `{100*s['mixed_r80']:.2f}%` | `{100*s['fixed_hcw_rate']:.2f}%` | "
            f"`{100*s['mixed_hcw_rate']:.2f}%` | `{s['concordance_scene_mean']:.4f}` | `{100*s['between_var_share']:.1f}%` | "
            f"`{100*s['dav2_full_err']:.2f}%` | `{100*s['dav2_r80_by_margin']:.2f}%` |"
        )

    lines += [
        "",
        "## 3. Lethal Baselines on Primary JPEG Arm (16 Eval Scenes)",
        "",
        "| Baseline | Full-Coverage Err | 80%-Coverage Err (`R_0.80`) | Notes |",
        "|---|---:|---:|---|",
        f"| Fixed-phase raw vote (`F_avg`, 8×1-step) | `{100*float(np.mean(err_f_scene)):.2f}%` | `{100*r80_fraw_obs:.2f}%` | Unshifted `F_0` R80=`{100*per_arm_summary['JPEG']['fixed_j0_r80']:.2f}%` |",
        f"| Fixed-phase isotonic (`Cal-Iso`, cal8-fitted) | `{100*float(np.mean(err_f_scene)):.2f}%` | `{100*r80_fiso_obs:.2f}%` | cal8 LOSO R80=`{100*cal_fixed_r80['fixed_cal_iso']:.2f}%` |",
        f"| Fixed-phase vote+margin (`Cal-Margin`, cal8-fitted) | `{100*float(np.mean(err_f_scene)):.2f}%` | `{100*r80_fmg_obs:.2f}%` | cal8 selected `{best_cal_fixed_name}` |",
        f"| **Mixed-phase Latin-square (`M_avg`, 8×1-step)** | **`{100*float(np.mean(err_m_scene)):.2f}%`** | **`{100*r80_mixed_obs:.2f}%`** | Exact same 64 maps as `F_avg` |",
        f"| Randomized shift TTA (partition of 64 maps) | `{100*rand_shift_summary['rand_partition64_full_err']:.2f}%` | `{100*rand_shift_summary['rand_partition64_r80']:.2f}%` | Diff vs Latin=`{100*rand_shift_summary['mixed_latin_minus_rand_part64_r80']:+.2f} pp` |",
        f"| Randomized shift TTA (i.i.d. uniform shifts) | `{100*rand_shift_summary['rand_iid_shift_full_err']:.2f}%` | `{100*rand_shift_summary['rand_iid_shift_r80']:.2f}%` | Diff vs Latin=`{100*rand_shift_summary['mixed_latin_minus_rand_iid_r80']:+.2f} pp` |",
        f"| Flip TTA (4 unflipped + 4 flipped, raw vote) | `{100*float(np.mean(flip_err_e)):.2f}%` | `{100*r80_flip_raw_obs:.2f}%` | Diag cal-margin Flip R80=`{100*r80_flip_mg_obs:.2f}%` |",
        f"| 2-step DDIM (4 samples = 8 UNet evals, raw / cal-margin) | `{100*multistep_eval_map['ddim2s_raw'][2]:.2f}%` | `{100*multistep_eval_map['ddim2s_raw'][0]:.2f}%` / `{100*multistep_eval_map['ddim2s_cal_margin'][0]:.2f}%` | 1 VAE enc, 4 VAE dec/scene |",
        f"| 4-step DDIM (2 samples = 8 UNet evals, raw / cal-margin) | `{100*multistep_eval_map['ddim4s_raw'][2]:.2f}%` | `{100*multistep_eval_map['ddim4s_raw'][0]:.2f}%` / `{100*multistep_eval_map['ddim4s_cal_margin'][0]:.2f}%` | 1 VAE enc, 2 VAE dec/scene; cal8 selected `{best_cal_multistep_name}` |",
        f"| Frozen Depth Anything V2 Small (deterministic) | `{100*per_arm_summary['JPEG']['dav2_full_err']:.2f}%` | `{100*per_arm_summary['JPEG']['dav2_r80_by_margin']:.2f}%` | Single forward pass, ranked by predicted depth margin |",
        "",
        "## 4. Split-Conformal Ordering Sets, Measured Latency, & VAE / Vertical Controls",
        "",
        (
            f"- **Measured Per-Scene GPU Latency (eval16, JPEG)**: "
            f"`1-step Fixed (8 samples, 1 VAE enc + 8 UNet + 8 VAE dec)` = `{compute['breakdown_cuda_sec'].get('intA_evaluation_JPEG', 0.0) / (16.0 * 8.0):.4f} s/scene` "
            f"(Mixed 8 phases uses 8 VAE enc + 8 UNet + 8 VAE dec), "
            f"`2-step (4 samples, 1 VAE enc + 8 UNet + 4 VAE dec)` = `{compute['breakdown_cuda_sec'].get('intC_2step_evaluation_JPEG', 0.0) / 16.0:.4f} s/scene`, "
            f"`4-step (2 samples, 1 VAE enc + 8 UNet + 2 VAE dec)` = `{compute['breakdown_cuda_sec'].get('intC_4step_evaluation_JPEG', 0.0) / 16.0:.4f} s/scene`, "
            f"`Flip TTA (4 extra flipped maps)` = `{compute['breakdown_cuda_sec'].get('intC_flip_evaluation_JPEG', 0.0) / 16.0:.4f} s/scene` extra, "
            f"`Depth Anything V2 Small (1 forward)` = `{compute['breakdown_cuda_sec'].get('dav2_small', 0.0) / 96.0:.4f} s/image`."
        ),
        f"- **Split-Conformal (alpha=0.10, 90% nominal)**: Fixed cov=`{100*conformal_fixed['alpha_0.10']['eval_scene_mean_coverage']:.2f}%` (size=`{conformal_fixed['alpha_0.10']['eval_scene_mean_set_size']:.3f}`) vs Mixed cov=`{100*conformal_mixed['alpha_0.10']['eval_scene_mean_coverage']:.2f}%` (size=`{conformal_mixed['alpha_0.10']['eval_scene_mean_set_size']:.3f}`).",
        f"- **Split-Conformal (alpha=0.20, 80% nominal)**: Fixed cov=`{100*conformal_fixed['alpha_0.20']['eval_scene_mean_coverage']:.2f}%` (size=`{conformal_fixed['alpha_0.20']['eval_scene_mean_set_size']:.3f}`) vs Mixed cov=`{100*conformal_mixed['alpha_0.20']['eval_scene_mean_coverage']:.2f}%` (size=`{conformal_mixed['alpha_0.20']['eval_scene_mean_set_size']:.3f}`).",
        f"- **Vertical Controls (`mean |p(dy) - p(0)|`)**: JPEG `dy=4`: `{vert_summary['JPEG_dy4']['mean_abs_p_shift_from_dy0']:.4f}`, JPEG `dy=8`: `{vert_summary['JPEG_dy8']['mean_abs_p_shift_from_dy0']:.4f}`, RGB `dy=4`: `{vert_summary['RGB_dy4']['mean_abs_p_shift_from_dy0']:.4f}`, RGB `dy=8`: `{vert_summary['RGB_dy8']['mean_abs_p_shift_from_dy0']:.4f}`.",
    ]
    if vae_summary:
        lines.append("- **Frozen VAE Encode-Decode Diagnostic (pixel L1 at fact 3x3 patches, eval16)**:")
        for arm, vs in vae_summary.items():
            lines.append(
                f"  - `{arm}`: `L1(j=0) - L1(j=4) = {vs['aligned_j0_minus_halfstride_j4_l1']:+.4f}`, "
                f"`VAE_S(d0*d8) = {vs['vae_S_l1_d0_times_d8']:+.6f}`, "
                f"phase profile `j=0..7` = `{vs['mean_l1_by_phase_j0_to_j7']}`"
            )

    (EXP_DIR / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[analyze_r39_p1] COMPLETE: {summary['overall_verdict']}")
    for gname, gval in all_gates.items():
        print(f"  - {gname}: {'PASS' if gval['pass'] else 'FAIL'}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        self_test_analyzer()
        print("analyze_r39_p1.py synthetic self-test PASSED.")
    else:
        run_analysis()
