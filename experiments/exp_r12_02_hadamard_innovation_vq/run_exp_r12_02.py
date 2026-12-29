#!/usr/bin/env python3
"""Stage 4 & Stage 5 runner for Round 12 EXP-R12-02 (E2: Physical Noise Generative Innovation Kernel on Real Geometry).

Evaluates the Hadamard-Whitened Physical Noise Generative Innovation Kernel (`P2`, m=8 BSC(p_0)
uses at h_2(p_0)=1/2, K=16 equivalent digital budget, R_c=0, 2^8=256 cells) against:
  - `P1` (unrotated PCA whitening), `P3` (degree-7 parity bijection `L = I + 1*1^T`), `P4` (32 random
    label bijections, PCG64 seeds 0..31);
  - `D1..D3` (errorless 4-bit digital index group, including 32-restart raw-space 16-center k-means++
    and the covariance rank global lower bound `2 * sum_{r>=16} lambda_r`);
  - `D4..D7` (actual 8-use BSC(p_0) same-channel group: `[3,1,1,1,1,1,0,0]` unequal repetition,
    `fit`-selected optimal odd-repetition allocation, `[8,4,4]` first-order Reed-Muller soft-posterior
    `0-TV` decoding, and `[8,4,4]` Reed-Muller + exact HiGHS Optimal-Transport `0-TV` decoding);
across BOTH Level A (known per-subject empirical source with exact fractional boundary atom splitting
and Walsh-vs-256x256-matrix cross-check <= 1e-8) and Level B (frozen cross-subject deployment with
partition TV audit against tau = 1/200 = 0.005), on `har240_cont` (primary, 18 eval subjects) and
`gasdrift224_cont` (zero-overlap 128-dim sensor-drift companion).
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r12_exact_stats import (
    CallLevelSeedLedgerR12,
    collect_runtime_environment_r12,
    collect_watched_file_digests_r12,
    enforce_r12_pre_holdout_gate,
    exact_rational_weighted_signflip_test_r12,
    sha256_file,
    verify_manifest_descriptor_r12,
    verify_protocol_rational_constants_r12,
    write_lossless_csv_r12,
)
from experiments.exp_r12_01_continuous_fact_forgetting.cont_vq_core import (
    assign_nearest_centroid,
    exact_one_sided_binomial_sign_test,
    fit_multistart_vq,
    fit_standardizer_and_logistic_scorer,
)
from experiments.exp_r12_01_continuous_fact_forgetting.run_exp_r12_01 import (
    load_gas224_arrays_from_manifest,
    load_har240_arrays_from_manifest,
)
from experiments.exp_r12_02_hadamard_innovation_vq.hadamard_phy_core import (
    build_bsc_transition_matrix,
    build_independent_bit_transition_matrix,
    build_parity7_permutation_256,
    build_reed_muller_8_4_4_codewords,
    encode_frozen_median_tree,
    enumerate_odd_repetition_allocations,
    evaluate_frozen_channel_deployment_level_b,
    evaluate_physical_kernel_level_a,
    fit_frozen_median_tree_on_fit,
    fit_pca8_whitener,
    odd_repetition_bit_ber,
    project_whitened_8d,
    solve_bsc_p0_half_entropy,
    solve_rm844_soft_and_ot_decoders,
    split_empirical_equal_mass_tree,
    verify_theoretical_separation_and_bernstein_certificates,
)

EXPECTED_CONSTANTS_E2: dict[str, Fraction | int | str] = {
    "m_channel_uses": 8,
    "k_digital_bits": 4,
    "K_digital_levels": 16,
    "num_phy_cells": 256,
    "bsc_capacity_half_bit": Fraction(1, 2),
    "sesoi_delta_phy": Fraction(1, 50),
    "partition_tv_tol_level_b": Fraction(1, 200),
    "walsh_matrix_max_tol_g2": "1e-8",
    "alpha_bonferroni_one_sided": Fraction(1, 60),
    "vq_num_restarts": 32,
    "vq_max_iter": 300,
    "min_qualifying_subjects_g1": 18,
}

WATCHED_REL_PATHS_E2: tuple[str, ...] = (
    "rounds/round12/protocols/R12_S4_PREREGISTERED_PROTOCOL.md",
    "scripts/prepare_and_verify_r12_datasets.py",
    "experiments/exp_r12_01_continuous_fact_forgetting/cont_vq_core.py",
    "experiments/exp_r12_02_hadamard_innovation_vq/hadamard_phy_core.py",
    "experiments/exp_r12_02_hadamard_innovation_vq/run_exp_r12_02.py",
)

FROZEN_SCHEMA_E2: dict[str, Any] = {
    "type": "dict",
    "required": {
        "experiment_id": {"type": "string", "allowed": ["EXP-R12-02"]},
        "p0_float": {"type": "number", "min_val": 0.10, "max_val": 0.12},
        "har240_selected_baselines": {"type": "dict", "allow_extra_keys": True},
        "gas224_selected_baselines": {"type": "dict", "allow_extra_keys": True},
    },
}


def build_seed_spec_e2(har_unit_ids: list[int], gas_unit_ids: list[int]) -> dict[str, dict[str, Any]]:
    """Register literal PCG64 seeds 0..31 for P4 random label bijections and paired D3 k-means++ restarts."""
    spec: dict[str, dict[str, Any]] = {}
    for r in range(32):
        prim = f"p4_perm256_r{r:02d}"
        spec[prim] = {
            "seed": r,
            "role": f"p4_random_bijection_256_seed_{r:02d}",
            "paired_with": None,
        }
        spec[f"har_fit_d3_r{r:02d}"] = {
            "seed": r,
            "role": f"har_fit_D3_kmeans16_restart_{r:02d}",
            "paired_with": prim,
        }
        spec[f"gas_fit_d3_r{r:02d}"] = {
            "seed": r,
            "role": f"gas_fit_D3_kmeans16_restart_{r:02d}",
            "paired_with": prim,
        }
        for uid in har_unit_ids:
            spec[f"har_lvlA_u{uid:02d}_d3_r{r:02d}"] = {
                "seed": r,
                "role": f"har_levelA_subj_{uid:02d}_D3_kmeans16_restart_{r:02d}",
                "paired_with": prim,
            }
        for bid in gas_unit_ids:
            spec[f"gas_lvlA_b{bid:02d}_d3_r{r:02d}"] = {
                "seed": r,
                "role": f"gas_levelA_batch_{bid:02d}_D3_kmeans16_restart_{r:02d}",
                "paired_with": prim,
            }
    return spec


def evaluate_cohort_e2(
    x_fit_raw: np.ndarray,
    f_fit: np.ndarray,
    x_eval_raw: np.ndarray,
    unit_eval: np.ndarray,
    unit_ids: list[int],
    cohort_prefix: str,
    seed_ledger: CallLevelSeedLedgerR12,
    perms_p4: list[np.ndarray],
    p0: float,
    r0: float,
    w_bsc_256: np.ndarray,
    perm_parity7: np.ndarray,
    cws_rm844: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run full Level A and Level B audit across P1..P4 and D1..D7 on a continuous cohort."""
    # Standardize using `fit` ONLY (identical zero-variance drop rule to E1.2)
    prep = fit_standardizer_and_logistic_scorer(x_fit_raw, f_fit, lambda_reg_q=Fraction(1, 200))
    keep = np.asarray(prep["keep_indices"], dtype=np.int64)
    mu_raw = np.asarray(prep["mu_raw_active"], dtype=np.float64)
    sd_raw = np.asarray(prep["std_raw_active"], dtype=np.float64)

    x_fit = (x_fit_raw[:, keep] - mu_raw) / sd_raw
    x_eval = (x_eval_raw[:, keep] - mu_raw) / sd_raw

    pca_model = fit_pca8_whitener(x_fit)
    z_fit_pca = project_whitened_8d(x_fit, pca_model, use_hadamard=False)
    z_fit_had = project_whitened_8d(x_fit, pca_model, use_hadamard=True)
    z_eval_pca = project_whitened_8d(x_eval, pca_model, use_hadamard=False)
    z_eval_had = project_whitened_8d(x_eval, pca_model, use_hadamard=True)

    v_fit = float(np.mean(np.sum((x_fit - np.mean(x_fit, axis=0)) ** 2, axis=1)))

    # Select D5 optimal odd-repetition allocation strictly on `fit`
    odd_allocs = enumerate_odd_repetition_allocations(total_uses=8, max_axes=8)
    best_d5_alloc: tuple[int, ...] | None = None
    best_d5_fit_dv = float("inf")
    for alloc in odd_allocs:
        r_axes = len(alloc)
        sp_a = split_empirical_equal_mass_tree(x_fit, z_fit_pca, tuple(range(r_axes)))
        bers = [odd_repetition_bit_ber(c, p0) for c in alloc]
        w_tr = build_independent_bit_transition_matrix(bers)
        gc = sp_a["g_cells"] - np.mean(x_fit, axis=0)[None, :]
        dv = 2.0 * (1.0 - (float(np.sum(w_tr * (gc @ gc.T))) / float(1 << r_axes)) / v_fit)
        if dv < best_d5_fit_dv:
            best_d5_fit_dv = dv
            best_d5_alloc = alloc
    assert best_d5_alloc is not None

    # Select best 4-layer equal-mass 16-cell PCA coordinate schedule strictly on `fit` for RM(1,3) D6 & D7
    cand_4bit_schedules: list[tuple[int, ...]] = [
        (0, 0, 0, 0),
        (0, 0, 1, 1),
        (0, 0, 0, 1),
        (0, 0, 1, 2),
        (0, 1, 2, 3),
    ]
    best_rm_sched = cand_4bit_schedules[-1]
    best_rm_fit_d7 = float("inf")
    for sched in cand_4bit_schedules:
        sp16 = split_empirical_equal_mass_tree(x_fit, z_fit_pca, sched)
        rm_res = solve_rm844_soft_and_ot_decoders(sp16["g_cells"], v_fit, cws_rm844, w_bsc_256)
        if rm_res["D7_ot_over_V"] < best_rm_fit_d7:
            best_rm_fit_d7 = rm_res["D7_ot_over_V"]
            best_rm_sched = sched

    # Fit frozen Level B models on `fit`:
    tree_p1_fit = fit_frozen_median_tree_on_fit(x_fit, z_fit_pca, tuple(range(8)))
    tree_p2_fit = fit_frozen_median_tree_on_fit(x_fit, z_fit_had, tuple(range(8)))
    tree_d1_fit = fit_frozen_median_tree_on_fit(x_fit, z_fit_pca, (0, 0, 0, 0))
    tree_d2_fit = fit_frozen_median_tree_on_fit(x_fit, z_fit_pca, (0, 0, 1, 1))
    tree_d4_fit = fit_frozen_median_tree_on_fit(x_fit, z_fit_pca, tuple(range(6)))
    tree_d5_fit = fit_frozen_median_tree_on_fit(x_fit, z_fit_pca, tuple(range(len(best_d5_alloc))))
    tree_rm_fit = fit_frozen_median_tree_on_fit(x_fit, z_fit_pca, best_rm_sched)

    # Fit D3 16-center k-means++ on `fit` (32 restarts)
    d3_fit_rngs = [seed_ledger.spawn_pcg64(f"{cohort_prefix}_fit_d3_r{r:02d}") for r in range(32)]
    d3_fit_vq = fit_multistart_vq(x_fit, 16, d3_fit_rngs, max_iter=300)
    d3_fit_centers = d3_fit_vq["best"]["centers"]
    d3_fit_labels = d3_fit_vq["best"]["fit_labels"]
    d3_fit_dv = 2.0 * float(d3_fit_vq["best_fit_mse"]) / v_fit

    # Precompute frozen transition matrices for Level B:
    w_eye_16 = np.eye(16, dtype=np.float64)
    w_d4_64 = build_independent_bit_transition_matrix([odd_repetition_bit_ber(3, p0)] + [p0] * 5)
    w_d5 = build_independent_bit_transition_matrix([odd_repetition_bit_ber(c, p0) for c in best_d5_alloc])
    rm_fit_dec = solve_rm844_soft_and_ot_decoders(tree_rm_fit["g_cells_fit"], v_fit, cws_rm844, w_bsc_256)

    # Compute `fit` D/V of all D1..D7 to freeze the single training-best digital competitor `b*_fit` (§E2.4)!
    def level_a_eye_dv(g_c: np.ndarray, x_ref: np.ndarray, v_ref: float) -> float:
        gc = g_c - np.mean(x_ref, axis=0)[None, :]
        return 2.0 * (1.0 - float(np.mean(np.sum(gc ** 2, axis=1))) / v_ref)

    d4_gc_fit = tree_d4_fit["g_cells_fit"] - np.mean(x_fit, axis=0)[None, :]
    d4_fit_dv = 2.0 * (1.0 - (float(np.sum(w_d4_64 * (d4_gc_fit @ d4_gc_fit.T))) / 64.0) / v_fit)

    fit_dv_all_d = {
        "D1_pc1_16lvl": level_a_eye_dv(tree_d1_fit["g_cells_fit"], x_fit, v_fit),
        "D2_pc12_4x4": level_a_eye_dv(tree_d2_fit["g_cells_fit"], x_fit, v_fit),
        "D3_raw_kmeans16": d3_fit_dv,
        "D4_rep_3_1_1_1_1_1": d4_fit_dv,
        "D5_opt_odd_rep": best_d5_fit_dv,
        "D6_rm844_soft": rm_fit_dec["D6_soft_over_V"],
        "D7_rm844_ot": rm_fit_dec["D7_ot_over_V"],
    }
    frozen_best_d_name = min(fit_dv_all_d.items(), key=lambda kv: kv[1])[0]
    frozen_best_same_bsc_name = min(
        ((k, fit_dv_all_d[k]) for k in ("D4_rep_3_1_1_1_1_1", "D5_opt_odd_rep", "D6_rm844_soft", "D7_rm844_ot")),
        key=lambda kv: kv[1],
    )[0]

    # Precompute D3 frozen cluster second moments & training weights for Level B
    d3_fit_w = np.bincount(d3_fit_labels, minlength=16).astype(np.float64) / float(x_fit.shape[0])
    d3_fit_g = np.zeros((16, x_fit.shape[1]), dtype=np.float64)
    d3_fit_s2 = np.zeros(16, dtype=np.float64)
    xf_n2 = np.sum(x_fit ** 2, axis=1)
    for m in range(16):
        mk = d3_fit_labels == m
        if np.any(mk):
            d3_fit_g[m] = np.mean(x_fit[mk], axis=0)
            d3_fit_s2[m] = float(np.mean(xf_n2[mk]))

    # Parity-7 channel matrix on 256 cells: W_p3[u, y] = W_bsc[perm[u], perm[y]]
    inv_parity7 = np.argsort(perm_parity7)
    w_p3_256 = w_bsc_256[perm_parity7[:, None], perm_parity7[None, :]]

    unit_tag = "u" if cohort_prefix == "har" else "b"
    rows: list[dict[str, Any]] = []
    max_walsh_diff = 0.0
    max_level_a_tv = 0.0

    for uid in unit_ids:
        idx = np.flatnonzero(unit_eval == uid)
        xu = x_eval[idx]
        zu_pca = z_eval_pca[idx]
        zu_had = z_eval_had[idx]
        mu_u = np.mean(xu, axis=0)
        v_u = float(np.mean(np.sum((xu - mu_u[None, :]) ** 2, axis=1)))

        # Subject covariance eigenvalues for global rank lower bound 2 * sum_{r>=16} lambda_r / V_u (§E2.7)
        xuc = xu - mu_u[None, :]
        # SVD singular values squared / N gives non-zero eigenvalues cleanly in O(N^2 D) when N < D!
        gram_u = (xuc @ xuc.T) / float(xu.shape[0])
        eigs_u = np.sort(np.maximum(0.0, np.linalg.eigvalsh(gram_u)))[::-1]
        rank16_lb_over_v = (2.0 * float(np.sum(eigs_u[15:]))) / v_u if eigs_u.size > 15 else 0.0
        top8_var_share = float(np.sum(np.var(xuc @ pca_model["u8"], axis=0))) / v_u

        # ---------------- LEVEL A: Known Subject Empirical Source ----------------
        sp_p1_a = split_empirical_equal_mass_tree(xu, zu_pca, tuple(range(8)))
        ev_p1_a = evaluate_physical_kernel_level_a(xu, sp_p1_a["g_cells"], w_bsc_256, r0)

        sp_p2_a = split_empirical_equal_mass_tree(xu, zu_had, tuple(range(8)))
        ev_p2_a = evaluate_physical_kernel_level_a(xu, sp_p2_a["g_cells"], w_bsc_256, r0)
        max_walsh_diff = max(max_walsh_diff, ev_p2_a["walsh_vs_matrix_abs_diff"], ev_p1_a["walsh_vs_matrix_abs_diff"])
        max_level_a_tv = max(max_level_a_tv, sp_p2_a["tv_source_exact"], sp_p1_a["tv_source_exact"])

        # P3: permute labels by parity-7 bijection `u -> perm_parity7[u]`, so label `c` holds `g_cells[inv_parity7[c]]`
        ev_p3_a = evaluate_physical_kernel_level_a(xu, sp_p2_a["g_cells"][inv_parity7], w_bsc_256, r0)

        # P4: average over 32 fixed random permutations
        p4_dvs: list[float] = []
        for perm_r in perms_p4:
            inv_r = np.argsort(perm_r)
            p4_dvs.append(evaluate_physical_kernel_level_a(xu, sp_p2_a["g_cells"][inv_r], w_bsc_256, r0)["D_over_V_walsh"])
        p4_mean_a = float(np.mean(p4_dvs))

        # D1..D3 (Level A errorless 4-bit digital group, exact 0-TV posterior resampling)
        sp_d1_a = split_empirical_equal_mass_tree(xu, zu_pca, (0, 0, 0, 0))
        d1_a = level_a_eye_dv(sp_d1_a["g_cells"], xu, v_u)

        sp_d2_a = split_empirical_equal_mass_tree(xu, zu_pca, (0, 0, 1, 1))
        d2_a = level_a_eye_dv(sp_d2_a["g_cells"], xu, v_u)

        d3_u_rngs = [seed_ledger.spawn_pcg64(f"{cohort_prefix}_lvlA_{unit_tag}{uid:02d}_d3_r{r:02d}") for r in range(32)]
        d3_u_vq = fit_multistart_vq(xu, 16, d3_u_rngs, max_iter=300)
        d3_a = 2.0 * float(d3_u_vq["best_fit_mse"]) / v_u

        # D4..D7 (Level A actual 8-use BSC(p_0) group, exact 0-TV)
        sp_d4_a = split_empirical_equal_mass_tree(xu, zu_pca, tuple(range(6)))
        gc_d4 = sp_d4_a["g_cells"] - mu_u[None, :]
        d4_a = 2.0 * (1.0 - (float(np.sum(w_d4_64 * (gc_d4 @ gc_d4.T))) / 64.0) / v_u)

        sp_d5_a = split_empirical_equal_mass_tree(xu, zu_pca, tuple(range(len(best_d5_alloc))))
        gc_d5 = sp_d5_a["g_cells"] - mu_u[None, :]
        d5_a = 2.0 * (1.0 - (float(np.sum(w_d5 * (gc_d5 @ gc_d5.T))) / float(1 << len(best_d5_alloc))) / v_u)

        sp_rm_a = split_empirical_equal_mass_tree(xu, zu_pca, best_rm_sched)
        rm_u_res = solve_rm844_soft_and_ot_decoders(sp_rm_a["g_cells"], v_u, cws_rm844, w_bsc_256)
        d6_a = rm_u_res["D6_soft_over_V"]
        d7_a = rm_u_res["D7_ot_over_V"]
        max_level_a_tv = max(max_level_a_tv, rm_u_res["ot_tv_error"])

        lvl_a_d_map = {
            "D1_pc1_16lvl": d1_a,
            "D2_pc12_4x4": d2_a,
            "D3_raw_kmeans16": d3_a,
            "D4_rep_3_1_1_1_1_1": d4_a,
            "D5_opt_odd_rep": d5_a,
            "D6_rm844_soft": d6_a,
            "D7_rm844_ot": d7_a,
        }
        min_all_d_a = min(lvl_a_d_map.values())
        min_ideal_d13_a = min(d1_a, d2_a, d3_a)
        min_same_bsc_d47_a = min(d4_a, d5_a, d6_a, d7_a)
        frozen_comp_a = lvl_a_d_map[frozen_best_d_name]
        frozen_same_bsc_a = lvl_a_d_map[frozen_best_same_bsc_name]

        # ---------------- LEVEL B: Frozen Cross-Subject Deployment ----------------
        u_p1_b = encode_frozen_median_tree(zu_pca, tree_p1_fit)
        ev_p1_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_p1_b, tree_p1_fit["g_cells_fit"], tree_p1_fit["cell_second_moment_fit"], w_bsc_256
        )

        u_p2_b = encode_frozen_median_tree(zu_had, tree_p2_fit)
        ev_p2_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_p2_b, tree_p2_fit["g_cells_fit"], tree_p2_fit["cell_second_moment_fit"], w_bsc_256
        )

        ev_p3_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_p2_b, tree_p2_fit["g_cells_fit"], tree_p2_fit["cell_second_moment_fit"], w_p3_256
        )

        u_d1_b = encode_frozen_median_tree(zu_pca, tree_d1_fit)
        ev_d1_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_d1_b, tree_d1_fit["g_cells_fit"], tree_d1_fit["cell_second_moment_fit"], w_eye_16
        )
        u_d2_b = encode_frozen_median_tree(zu_pca, tree_d2_fit)
        ev_d2_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_d2_b, tree_d2_fit["g_cells_fit"], tree_d2_fit["cell_second_moment_fit"], w_eye_16
        )

        # D3 frozen k-means16 deployment
        u_d3_b = assign_nearest_centroid(xu, d3_fit_centers)
        p_d3_u = np.bincount(u_d3_b, minlength=16).astype(np.float64) / float(xu.shape[0])
        tv_d3_b = 0.5 * float(np.sum(np.abs(p_d3_u - d3_fit_w)))
        d3_err_b = np.sum(xu ** 2, axis=1) + d3_fit_s2[u_d3_b] - 2.0 * np.sum(xu * d3_fit_g[u_d3_b], axis=1)
        d3_b = float(np.mean(d3_err_b)) / v_u

        u_d4_b = encode_frozen_median_tree(zu_pca, tree_d4_fit)
        ev_d4_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_d4_b, tree_d4_fit["g_cells_fit"], tree_d4_fit["cell_second_moment_fit"], w_d4_64
        )
        u_d5_b = encode_frozen_median_tree(zu_pca, tree_d5_fit)
        ev_d5_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_d5_b, tree_d5_fit["g_cells_fit"], tree_d5_fit["cell_second_moment_fit"], w_d5
        )
        u_rm_b = encode_frozen_median_tree(zu_pca, tree_rm_fit)
        ev_d6_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_rm_b, tree_rm_fit["g_cells_fit"], tree_rm_fit["cell_second_moment_fit"], rm_fit_dec["T_soft_16x16"]
        )
        ev_d7_b = evaluate_frozen_channel_deployment_level_b(
            xu, u_rm_b, tree_rm_fit["g_cells_fit"], tree_rm_fit["cell_second_moment_fit"], rm_fit_dec["T_ot_16x16"]
        )

        lvl_b_d_map = {
            "D1_pc1_16lvl": ev_d1_b["D_over_V_deploy"],
            "D2_pc12_4x4": ev_d2_b["D_over_V_deploy"],
            "D3_raw_kmeans16": d3_b,
            "D4_rep_3_1_1_1_1_1": ev_d4_b["D_over_V_deploy"],
            "D5_opt_odd_rep": ev_d5_b["D_over_V_deploy"],
            "D6_rm844_soft": ev_d6_b["D_over_V_deploy"],
            "D7_rm844_ot": ev_d7_b["D_over_V_deploy"],
        }
        frozen_comp_b = lvl_b_d_map[frozen_best_d_name]
        frozen_same_bsc_b = lvl_b_d_map[frozen_best_same_bsc_name]

        p2_a = ev_p2_a["D_over_V_walsh"]
        p2_b = ev_p2_b["D_over_V_deploy"]

        rows.append(
            {
                "unit_id": int(uid),
                "n_samples": int(xu.shape[0]),
                "V_full_space": v_u,
                "top8_pca_var_share": top8_var_share,
                "rank16_cov_global_lb_over_V": rank16_lb_over_v,
                "P2_beats_rank16_global_lb": int(p2_a < rank16_lb_over_v),
                "zeta1_P1_pca": ev_p1_a["zeta_1_degree1_ratio"],
                "zeta1_P2_hadamard": ev_p2_a["zeta_1_degree1_ratio"],
                "lvlA_P1_pca": ev_p1_a["D_over_V_walsh"],
                "lvlA_P2_hadamard": p2_a,
                "lvlA_P2_matrix_crosscheck_diff": ev_p2_a["walsh_vs_matrix_abs_diff"],
                "lvlA_P3_parity7": ev_p3_a["D_over_V_walsh"],
                "lvlA_P4_rand32_mean": p4_mean_a,
                "lvlA_D1_pc1_16lvl": d1_a,
                "lvlA_D2_pc12_4x4": d2_a,
                "lvlA_D3_raw_kmeans16": d3_a,
                "lvlA_D4_rep_311111": d4_a,
                "lvlA_D5_opt_odd_rep": d5_a,
                "lvlA_D6_rm844_soft": d6_a,
                "lvlA_D7_rm844_ot": d7_a,
                "lvlA_Delta_phy_vs_frozen_best_D": frozen_comp_a - p2_a,
                "lvlA_Delta_phy_vs_oracle_min_D1_D7": min_all_d_a - p2_a,
                "lvlA_Delta_phy_vs_ideal_D1_D3": min_ideal_d13_a - p2_a,
                "lvlA_Delta_phy_vs_same_bsc_D4_D7": min_same_bsc_d47_a - p2_a,
                "lvlA_Delta_phy_vs_frozen_same_bsc": frozen_same_bsc_a - p2_a,
                "lvlB_P1_deploy": ev_p1_b["D_over_V_deploy"],
                "lvlB_P2_deploy": p2_b,
                "lvlB_P3_parity7_deploy": ev_p3_b["D_over_V_deploy"],
                "lvlB_D3_raw_kmeans16_deploy": d3_b,
                "lvlB_D5_opt_odd_rep_deploy": ev_d5_b["D_over_V_deploy"],
                "lvlB_D7_rm844_ot_deploy": ev_d7_b["D_over_V_deploy"],
                "lvlB_Delta_phy_vs_frozen_best_D": frozen_comp_b - p2_b,
                "lvlB_Delta_phy_vs_frozen_same_bsc": frozen_same_bsc_b - p2_b,
                "lvlB_P2_partition_input_tv": ev_p2_b["partition_input_tv"],
                "lvlB_P2_partition_output_tv": ev_p2_b["partition_output_tv"],
                "lvlB_D3_cluster_tv": tv_d3_b,
                "lvlB_D7_partition_input_tv": ev_d7_b["partition_input_tv"],
            }
        )

    # Convert primary deltas to exact rational Fractions (`Fraction.from_float` preserves exact IEEE-754 value!)
    delta_frozen_q = [Fraction(r["lvlA_Delta_phy_vs_frozen_best_D"]) for r in rows]
    delta_oracle_q = [Fraction(r["lvlA_Delta_phy_vs_oracle_min_D1_D7"]) for r in rows]
    delta_same_bsc_q = [Fraction(r["lvlA_Delta_phy_vs_same_bsc_D4_D7"]) for r in rows]

    sign_frozen_0p02 = exact_one_sided_binomial_sign_test(delta_frozen_q, Fraction(1, 50))
    sign_oracle_0p02 = exact_one_sided_binomial_sign_test(delta_oracle_q, Fraction(1, 50))
    sign_same_bsc_0p02 = exact_one_sided_binomial_sign_test(delta_same_bsc_q, Fraction(1, 50))
    wsf_frozen_0p02 = exact_rational_weighted_signflip_test_r12(
        delta_frozen_q, delta_q=Fraction(1, 50), scale_factor=10000, cap=None, forbid_capping=True
    )

    cohort_summary = {
        "n_units": len(rows),
        "frozen_best_digital_from_fit": frozen_best_d_name,
        "frozen_best_same_bsc_from_fit": frozen_best_same_bsc_name,
        "selected_D5_odd_rep_allocation": list(best_d5_alloc),
        "selected_RM844_4bit_schedule": list(best_rm_sched),
        "fit_D_over_V_baselines": fit_dv_all_d,
        "max_walsh_vs_matrix_abs_diff": max_walsh_diff,
        "max_level_a_tv": max_level_a_tv,
        "median_top8_pca_var_share": float(np.median([r["top8_pca_var_share"] for r in rows])),
        "median_rank16_cov_global_lb_over_V": float(np.median([r["rank16_cov_global_lb_over_V"] for r in rows])),
        "num_units_P2_beats_rank16_global_lb": sum(r["P2_beats_rank16_global_lb"] for r in rows),
        "median_zeta1_P1_pca": float(np.median([r["zeta1_P1_pca"] for r in rows])),
        "median_zeta1_P2_hadamard": float(np.median([r["zeta1_P2_hadamard"] for r in rows])),
        "level_A_medians_D_over_V": {
            "P1_pca_whitened": float(np.median([r["lvlA_P1_pca"] for r in rows])),
            "P2_hadamard_whitened": float(np.median([r["lvlA_P2_hadamard"] for r in rows])),
            "P3_parity7_neg_ctrl": float(np.median([r["lvlA_P3_parity7"] for r in rows])),
            "P4_random_bijection_mean": float(np.median([r["lvlA_P4_rand32_mean"] for r in rows])),
            "D1_pc1_16lvl": float(np.median([r["lvlA_D1_pc1_16lvl"] for r in rows])),
            "D2_pc12_4x4": float(np.median([r["lvlA_D2_pc12_4x4"] for r in rows])),
            "D3_raw_kmeans16": float(np.median([r["lvlA_D3_raw_kmeans16"] for r in rows])),
            "D4_rep_311111": float(np.median([r["lvlA_D4_rep_311111"] for r in rows])),
            "D5_opt_odd_rep": float(np.median([r["lvlA_D5_opt_odd_rep"] for r in rows])),
            "D6_rm844_soft": float(np.median([r["lvlA_D6_rm844_soft"] for r in rows])),
            "D7_rm844_ot": float(np.median([r["lvlA_D7_rm844_ot"] for r in rows])),
        },
        "level_A_advantage_medians": {
            "median_Delta_vs_frozen_best_D": float(np.median([r["lvlA_Delta_phy_vs_frozen_best_D"] for r in rows])),
            "median_Delta_vs_oracle_min_D1_D7": float(
                np.median([r["lvlA_Delta_phy_vs_oracle_min_D1_D7"] for r in rows])
            ),
            "median_Delta_vs_ideal_D1_D3": float(np.median([r["lvlA_Delta_phy_vs_ideal_D1_D3"] for r in rows])),
            "median_Delta_vs_same_bsc_D4_D7": float(np.median([r["lvlA_Delta_phy_vs_same_bsc_D4_D7"] for r in rows])),
            "median_Delta_vs_D3_raw_kmeans16": float(
                np.median([r["lvlA_D3_raw_kmeans16"] - r["lvlA_P2_hadamard"] for r in rows])
            ),
            "median_Delta_vs_P3_parity7": float(
                np.median([r["lvlA_P3_parity7"] - r["lvlA_P2_hadamard"] for r in rows])
            ),
        },
        "level_B_frozen_deployment_medians": {
            "P1_deploy_D_over_V": float(np.median([r["lvlB_P1_deploy"] for r in rows])),
            "P2_deploy_D_over_V": float(np.median([r["lvlB_P2_deploy"] for r in rows])),
            "P3_parity7_deploy_D_over_V": float(np.median([r["lvlB_P3_parity7_deploy"] for r in rows])),
            "D3_raw_kmeans16_deploy_D_over_V": float(np.median([r["lvlB_D3_raw_kmeans16_deploy"] for r in rows])),
            "D5_opt_odd_rep_deploy_D_over_V": float(np.median([r["lvlB_D5_opt_odd_rep_deploy"] for r in rows])),
            "D7_rm844_ot_deploy_D_over_V": float(np.median([r["lvlB_D7_rm844_ot_deploy"] for r in rows])),
            "median_Delta_deploy_vs_frozen_best_D": float(
                np.median([r["lvlB_Delta_phy_vs_frozen_best_D"] for r in rows])
            ),
            "median_Delta_deploy_vs_frozen_same_bsc": float(
                np.median([r["lvlB_Delta_phy_vs_frozen_same_bsc"] for r in rows])
            ),
            "median_P2_partition_input_tv": float(np.median([r["lvlB_P2_partition_input_tv"] for r in rows])),
            "median_P2_partition_output_tv": float(np.median([r["lvlB_P2_partition_output_tv"] for r in rows])),
            "median_D3_cluster_tv": float(np.median([r["lvlB_D3_cluster_tv"] for r in rows])),
        },
        "sign_test_frozen_best_D_vs_0p02": sign_frozen_0p02,
        "sign_test_oracle_min_D1_D7_vs_0p02": sign_oracle_0p02,
        "sign_test_same_bsc_D4_D7_vs_0p02": sign_same_bsc_0p02,
        "weighted_signflip_frozen_best_D_vs_0p02": wsf_frozen_0p02,
    }

    frozen_meta = {
        "frozen_best_digital_from_fit": frozen_best_d_name,
        "frozen_best_same_bsc_from_fit": frozen_best_same_bsc_name,
        "selected_D5_odd_rep_allocation": list(best_d5_alloc),
        "selected_RM844_4bit_schedule": list(best_rm_sched),
    }
    return cohort_summary, rows, frozen_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "confirm_holdout"], required=True)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    args = parser.parse_args()

    t0 = time.time()
    protocol_path = REPO_ROOT / "rounds" / "round12" / "protocols" / "R12_S4_PREREGISTERED_PROTOCOL.md"
    verified_consts = verify_protocol_rational_constants_r12(protocol_path, "EXP_R12_02", EXPECTED_CONSTANTS_E2)
    theory_cert = verify_theoretical_separation_and_bernstein_certificates()
    p0, r0 = solve_bsc_p0_half_entropy()

    cert_rel = "rounds/round12/audits/R12_split_verification_report.json"
    cert = json.loads((REPO_ROOT / cert_rel).read_text(encoding="utf-8"))
    man_dir = REPO_ROOT / "rounds" / "round12" / "manifests"
    out_dir = REPO_ROOT / "rounds" / "round12" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_summary_path = out_dir / "exp_r12_02_dev_summary.json"
    frozen_params_path = out_dir / "exp_r12_02_frozen_params_dev.json"
    har_csv_path = out_dir / f"exp_r12_02_har240_{args.mode}_per_subject.csv"
    gas_csv_path = out_dir / f"exp_r12_02_gas224_{args.mode}_per_batch.csv"

    gate_receipt = enforce_r12_pre_holdout_gate(
        repo_root=REPO_ROOT,
        split=args.mode,
        experiment_id="EXP-R12-02",
        expected_family_experiment_ids=("EXP-R12-01", "EXP-R12-02", "EXP-R12-03"),
        family_dev_summary_paths={
            "EXP-R12-01": out_dir / "exp_r12_01_dev_summary.json",
            "EXP-R12-02": out_dir / "exp_r12_02_dev_summary.json",
            "EXP-R12-03": out_dir / "exp_r12_03_dev_summary.json",
        },
        cert_rel_path=cert_rel,
        dev_summary_path=dev_summary_path,
        required_gate_keys=(
            "G1_min18_subjects_valid_8d_uniform256",
            "G2_walsh_matrix_match_1e8_and_tv_1e8",
            "G3_sign_test_delta_phy_0p02_bonf_1_over_60",
            "G4_beats_raw_kmeans16_and_same_bsc_and_parity7",
            "G5_frozen_deploy_positive_adv_and_partition_tv_le_0p005",
        ),
        frozen_params_path=frozen_params_path,
        frozen_schema=FROZEN_SCHEMA_E2,
        frozen_cross_validator=None,
        dev_provenance_files={
            "har240_cont_dev_sha256": man_dir / "har240_cont_dev.json",
            "gasdrift224_cont_dev_sha256": man_dir / "gasdrift224_cont_dev.json",
            "har240_per_subject_csv_sha256": out_dir / "exp_r12_02_har240_dev_per_subject.csv",
            "gas224_per_batch_csv_sha256": out_dir / "exp_r12_02_gas224_dev_per_batch.csv",
        },
        dev_manifest_cert_keys={
            "har240_cont_dev_sha256": "har240_cont_dev",
            "gasdrift224_cont_dev_sha256": "gasdrift224_cont_dev",
        },
        experiment_consumption_lock_path=out_dir / "exp_r12_02_confirm_holdout.lock",
        holdout_targets=(
            {
                "anchor_key_in_cert": "har240_cont_confirm_holdout",
                "expected_holdout_sha256": cert["pre_anchored_confirm_holdout_sha256"]["har240_cont_confirm_holdout"],
                "shared_dataset_lock_path": out_dir / "shared_dataset_har240_cont_confirm_holdout.lock",
                "holdout_manifest_path": man_dir / "har240_cont_confirm_holdout.json",
            },
            {
                "anchor_key_in_cert": "gasdrift224_cont_confirm_holdout",
                "expected_holdout_sha256": cert["pre_anchored_confirm_holdout_sha256"]["gasdrift224_cont_confirm_holdout"],
                "shared_dataset_lock_path": out_dir / "shared_dataset_gasdrift224_cont_confirm_holdout.lock",
                "holdout_manifest_path": man_dir / "gasdrift224_cont_confirm_holdout.json",
            },
        ),
        watched_rel_paths=WATCHED_REL_PATHS_E2,
        audit_clearance_path=REPO_ROOT / "rounds" / "round12" / "confirmation" / "R12_S5_holdout_clearance_EXP_R12_02.json",
        expected_git_commit=args.expected_git_commit,
        expected_frozen_sha256=args.expected_frozen_sha256,
        family_p_extractor=lambda obj: float(obj["holm_primary_p_one_sided"]),
        alpha_one_sided=0.05 / 1.0,
    )

    har_dev_man = json.loads((man_dir / "har240_cont_dev.json").read_text(encoding="utf-8"))
    gas_dev_man = json.loads((man_dir / "gasdrift224_cont_dev.json").read_text(encoding="utf-8"))
    verify_manifest_descriptor_r12(
        har_dev_man,
        {
            "dataset_id": "DS-EXT-UCI-HAR-240",
            "manifest_role": "dev",
            "n_fit_subjects": 6,
            "n_val_subjects": 18,
            "n_fit": int(cert["datasets"]["har240_cont"]["n_fit"]),
            "n_val": int(cert["datasets"]["har240_cont"]["n_val"]),
        },
        dataset_label="har240_cont_dev",
        split_list_count_keys={"fit": "n_fit", "val": "n_val"},
    )
    verify_manifest_descriptor_r12(
        gas_dev_man,
        {
            "dataset_id": "DS-EXT-UCI-GAS-DRIFT-224",
            "manifest_role": "dev",
            "n_fit_batches": 2,
            "n_val_batches": 6,
            "n_fit": int(cert["datasets"]["gasdrift224_cont"]["n_fit"]),
            "n_val": int(cert["datasets"]["gasdrift224_cont"]["n_val"]),
        },
        dataset_label="gasdrift224_cont_dev",
        split_list_count_keys={"fit": "n_fit", "val": "n_val"},
    )

    if args.mode == "dev":
        har_data = load_har240_arrays_from_manifest(har_dev_man, ("fit", "val"))
        gas_data = load_gas224_arrays_from_manifest(gas_dev_man, ("fit", "val"))
        eval_key = "val"
    else:
        har_fit = load_har240_arrays_from_manifest(har_dev_man, ("fit",))["fit"]
        har_hold_man = json.loads((man_dir / "har240_cont_confirm_holdout.json").read_text(encoding="utf-8"))
        har_hold = load_har240_arrays_from_manifest(har_hold_man, ("confirm_holdout",))["confirm_holdout"]
        har_data = {"fit": har_fit, "confirm_holdout": har_hold}

        gas_fit = load_gas224_arrays_from_manifest(gas_dev_man, ("fit",))["fit"]
        gas_hold_man = json.loads((man_dir / "gasdrift224_cont_confirm_holdout.json").read_text(encoding="utf-8"))
        gas_hold = load_gas224_arrays_from_manifest(gas_hold_man, ("confirm_holdout",))["confirm_holdout"]
        gas_data = {"fit": gas_fit, "confirm_holdout": gas_hold}
        eval_key = "confirm_holdout"

    har_units = sorted(set(har_data[eval_key]["subject"].tolist()))
    gas_units = sorted(set(gas_data[eval_key]["unit"].tolist()))
    seed_ledger = CallLevelSeedLedgerR12(build_seed_spec_e2(har_units, gas_units))

    perms_p4 = [seed_ledger.spawn_pcg64(f"p4_perm256_r{r:02d}").permutation(256) for r in range(32)]
    w_bsc_256 = build_bsc_transition_matrix(8, p0)
    perm_parity7 = build_parity7_permutation_256()
    cws_rm844 = build_reed_muller_8_4_4_codewords()

    har_sum, har_rows, har_fmeta = evaluate_cohort_e2(
        har_data["fit"]["X"],
        har_data["fit"]["F"],
        har_data[eval_key]["X"],
        har_data[eval_key]["subject"],
        har_units,
        "har",
        seed_ledger,
        perms_p4,
        p0,
        r0,
        w_bsc_256,
        perm_parity7,
        cws_rm844,
    )
    gas_sum, gas_rows, gas_fmeta = evaluate_cohort_e2(
        gas_data["fit"]["X"],
        gas_data["fit"]["F"],
        gas_data[eval_key]["X"],
        gas_data[eval_key]["unit"],
        gas_units,
        "gas",
        seed_ledger,
        perms_p4,
        p0,
        r0,
        w_bsc_256,
        perm_parity7,
        cws_rm844,
    )

    rng_receipt = seed_ledger.finalize_and_export()
    csv_har_sha = write_lossless_csv_r12(har_csv_path, har_rows)
    csv_gas_sha = write_lossless_csv_r12(gas_csv_path, gas_rows)

    # Evaluate exact pre-registered gates G1..G5 on primary HAR cohort (`E2.6`)
    g1_pass = bool(har_sum["n_units"] >= 18)
    g2_pass = bool(har_sum["max_walsh_vs_matrix_abs_diff"] <= 1e-8 and har_sum["max_level_a_tv"] <= 1e-8)

    p_str = har_sum["sign_test_frozen_best_D_vs_0p02"]["p_sign_exact_str"]
    p_sign_q = Fraction(int(p_str.split("/")[0]), int(p_str.split("/")[1]))
    med_delta_frozen = float(har_sum["level_A_advantage_medians"]["median_Delta_vs_frozen_best_D"])
    g3_pass = bool(p_sign_q <= Fraction(1, 60) and med_delta_frozen >= 0.02)

    adv_med = har_sum["level_A_advantage_medians"]
    g4_pass = bool(
        adv_med["median_Delta_vs_D3_raw_kmeans16"] > 0.0
        and adv_med["median_Delta_vs_same_bsc_D4_D7"] > 0.0
        and adv_med["median_Delta_vs_P3_parity7"] > 0.20
    )

    lvlb = har_sum["level_B_frozen_deployment_medians"]
    g5_pass = bool(
        lvlb["median_Delta_deploy_vs_frozen_best_D"] > 0.0
        and lvlb["median_P2_partition_input_tv"] <= 0.005
    )
    all_gates = bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass)

    if all_gates:
        verdict = "FLAGSHIP_PHYSICAL_INNOVATION_KERNEL_SURVIVES_REAL_GEOMETRY"
    elif med_delta_frozen > 0.0 or adv_med["median_Delta_vs_same_bsc_D4_D7"] > 0.0:
        verdict = "SHORT_THEORY_PAPER_PRODUCT_SEPARATION_HOLDS_DEPLOYMENT_BOUNDED"
    else:
        verdict = "ENGINEERING_ELIMINATED_THEORY_SEPARATION_RETAINED"

    if args.mode == "dev":
        frozen_payload = {
            "experiment_id": "EXP-R12-02",
            "p0_float": p0,
            "har240_selected_baselines": har_fmeta,
            "gas224_selected_baselines": gas_fmeta,
        }
        frozen_params_path.write_text(json.dumps(frozen_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        frozen_sha = sha256_file(frozen_params_path)
    else:
        frozen_sha = sha256_file(frozen_params_path)

    watched_digests = collect_watched_file_digests_r12(
        REPO_ROOT, [cert_rel, "experiments/r12_exact_stats.py"] + list(WATCHED_REL_PATHS_E2)
    )

    summary_obj = {
        "experiment_id": "EXP-R12-02",
        "mode": args.mode,
        "gate_receipt": gate_receipt,
        "protocol_constants_verified": verified_consts,
        "theoretical_certificates_verified": theory_cert,
        "runtime_environment": collect_runtime_environment_r12(),
        "elapsed_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "holm_primary_p_one_sided": float(p_sign_q),
        "gates": {
            "G1_min18_subjects_valid_8d_uniform256": g1_pass,
            "G2_walsh_matrix_match_1e8_and_tv_1e8": g2_pass,
            "G3_sign_test_delta_phy_0p02_bonf_1_over_60": g3_pass,
            "G4_beats_raw_kmeans16_and_same_bsc_and_parity7": g4_pass,
            "G5_frozen_deploy_positive_adv_and_partition_tv_le_0p005": g5_pass,
        },
        "holdout_eligible": bool(all_gates and (float(p_sign_q) < (1.0 / 60.0))),
        "pre_registered_verdict": verdict,
        "har240_primary_eval": har_sum,
        "gasdrift224_companion_eval": gas_sum,
        "seed_ledger_call_trace": {
            "num_registered_endpoints": rng_receipt["num_registered_endpoints"],
            "num_actual_rng_calls": rng_receipt["num_actual_rng_calls"],
            "zero_unregistered_reuse": rng_receipt["zero_unregistered_reuse"],
        },
        "provenance": {
            "split_certificate_sha256": sha256_file(REPO_ROOT / cert_rel),
            "frozen_params_sha256": frozen_sha,
            "har240_cont_dev_sha256": sha256_file(man_dir / "har240_cont_dev.json"),
            "gasdrift224_cont_dev_sha256": sha256_file(man_dir / "gasdrift224_cont_dev.json"),
            "har240_per_subject_csv_sha256": csv_har_sha,
            "gas224_per_batch_csv_sha256": csv_gas_sha,
            "watched_source_sha256": watched_digests,
        },
    }

    out_summary_p = out_dir / f"exp_r12_02_{args.mode}_summary.json"
    out_summary_p.write_text(json.dumps(summary_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[EXP-R12-02] Completed mode={args.mode} verdict={verdict} median_Delta_A={med_delta_frozen:.4f}")


if __name__ == "__main__":
    main()
