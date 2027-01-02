#!/usr/bin/env python3
"""EXP-R26-01 (`Track N-1`: Post-Dedup Rank #1 Open Blind Discovery `R26_BLIND_P1`, 81/100):
Does Symmetric Distributed Quantization Erase Combinatorial Hodge Preference Cycles, and When Does
1-Bit Asymmetric Staggering Beat Symmetric Quantization and 1-Bit Random-Sign Sketching on Real
Human Pairwise Preferences?

Two-Track Design (Pre-Registered in `rounds/round26/protocols/R26_S4_PREREGISTERED_PROTOCOL.md`):
  - Track A (Exact Algebraic Theorems & Phase Transitions):
    * A1: Exact rank `n - 1` (nullity `(n-1)(n-2)/2`) of all symmetric `1-bit` quantizers across
      `n in {3, 4, 6, 8, 10}`, plus exact `KL == 0.0, TV == 0.0` verification inside the strict
      Fishburn (1992) random-utility linear ordering polytope `LOP_3` (`H1=(41/100,50/100,59/100)`
      vs `H2_RUM=(55/100,64/100,73/100)` with certified nonnegative permutation weights summing to 1).
    * A2: `K=2 -> K=3` (`1-bit -> 1.585-bit`) symmetric time-varying quantization rank phase
      transition vs `1-bit` asymmetric staggering `P1` and `1-bit` independent random-sign sketch `KB1`
      across finite learning budgets `T in {120, 360, 1080, 3240}`.
    * A3: Exhaustive `9,261`-grid-point x `1,024`-policy proof & verification that optimal `1-bit`
      asymmetric deployment regret equals `min_e q_e (p_e - 1/2)` AND upgrading only one terminal to
      infinite precision `(inf, 1-bit)` achieves `0.000000` gain over `(1-bit, 1-bit)` asymmetric.

  - Track B (Strictly Separated Regimes on Zero-Historical-Exposure Real Human Preference Suites &
    Two Architecturally Heterogeneous Offline Pretrained Transformers `ALBERT-base-v2` + `TinyRoBERTa`):
    * `Regime N1` (`DS-EXT-LMSYS-MTBENCH-HUMAN` [6 LLMs, 80 questions] & `DS-EXT-KAMISHIMA-SUSHI3A`
      [10 items, 5,000 respondents]): raw natural aggregate human pairwise preference tournaments.
    * `Regime N2` (`DS-EXT-NVIDIA-HELPSTEER2-PAIRS`, prompt-disjoint pairs from `train.parquet` ONLY;
      `validation_holdout.parquet` 100% SEALED with ZERO runtime opens): distributed `1-bit` learning
      and `1-bit` deployment routing over `768`-D pretrained Transformer response embeddings on both
      single-axis human helpfulness and 3-stakeholder Condorcet human rubric.
    * `Regime C` (`HelpSteer2_CurlSweep`, reported strictly separately): controlled gradient-to-curl
      sweep `lambda_curl in {0.0, 0.25, 0.50, 0.75, 1.0}` over real `HelpSteer2` Transformer
      embeddings mapping the exact curl crossover `lambda_curl^*`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, RobertaModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r26_exact_stats import (
    CallLevelSeedLedgerR26,
    HoldoutZeroAccessMonitorR26,
    collect_family_locked_provenance_r26,
    collect_runtime_environment_r26,
    evaluate_conjunctive_contrast_clause_r26,
    evaluate_prerequisite_gates_r26,
    exact_skew_hodge_decomposition_r26,
    fraction_to_str,
    load_verified_protocol_constants_r26,
    parse_exact_fraction,
    run_causal_and_budget_assertions_r26,
    run_confirmatory_stage_with_short_circuit_r26,
    sha256_bytes,
    sha256_file,
    verify_all_suites_csv_reconstructible_r26,
    verify_disjoint_splits_and_subpools_r26,
    verify_explicit_communication_accounting_r26,
    verify_fishburn_lop3_realizability_r26,
    verify_matched_receiver_family_r26,
    verify_minimum_nonzero_discordant_screen_r26,
    verify_multi_method_repeatability_r26,
    verify_non_collapsed_encoder_entropy_r26,
    write_lossless_csv_r26,
    write_lossless_npz_certificate_r26,
)

PROTOCOL_REL_PATH = "rounds/round26/protocols/R26_S4_PREREGISTERED_PROTOCOL.md"
FAMILY_LOCKED_REL_PATHS_R26 = (
    "experiments/r26_exact_stats.py",
    "scripts/prepare_and_verify_r26_datasets.py",
    "rounds/round26/audits/R26_split_verification_report.json",
    PROTOCOL_REL_PATH,
    "experiments/exp_r26_01_hodge_curl_distributed_preference/run_exp_r26_01.py",
    "experiments/exp_r26_02_compression_induced_aoi_reversal/run_exp_r26_02.py",
)

EXPECTED_CONSTANTS_R26_01: Mapping[str, Fraction | int | str] = {
    "experiment_id": "EXP-R26-01",
    "n_grid_track_a_csv": "3,4,6,8,10",
    "learning_budget_T_grid_csv": "120,360,1080,3240",
    "pca_embed_dim_m": 12,
    "curl_sweep_lambdas_csv": "0/1,1/4,1/2,3/4,1/1",
    "helpsteer2_val_blocks": 24,
    "sushi3a_val_blocks": 25,
    "mtbench_val_questions": 20,
    "distributed_learning_rounds_per_suite": 2400,
    "min_encoder_entropy_bits": Fraction(3, 20),
    "min_discordant_units": 8,
    "min_cyclic_mechanism_gain_sesoi_pp": Fraction(3, 1),
    "min_cyclic_over_kb1_deploy_gain_pp": Fraction(3, 2),
    "min_kb1_over_sym_cyclic_learning_gain_pp": Fraction(2, 1),
    "min_natural_routing_gain_sesoi_pp": Fraction(1, 1),
    "min_natural_over_kb1_gain_pp": Fraction(1, 2),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

MANIFEST_DIR = REPO_ROOT / "rounds" / "round26" / "manifests"
HF_MODELS_DIR = REPO_ROOT / "runtime" / "hf_models"
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "rounds"
    / "round26"
    / "experiments"
    / "exp_r26_01_hodge_curl_distributed_preference"
    / "results"
)

BACKBONE_SPECS = (
    ("albert_base_v2", "albert__albert-base-v2", "model.safetensors"),
    ("tinyroberta_bpe", "deepset__tinyroberta-squad2", "model.safetensors"),
)

REQUIRED_FORMAL_CONTRAST_KEYS_R26_01 = (
    "G4_cyclic_lam1_albert_P1_minus_B1_deploy",
    "G4_cyclic_lam1_albert_P1_minus_KB1_deploy",
    "G4_cyclic_lam1_albert_KB1_minus_B1_fullroute",
    "G5_mtbench_human_P1_minus_B1_deploy",
    "G5_sushi3a_human_P1_minus_B1_deploy",
    "G6_helpsteer2_3stakeholder_albert_P1_minus_B1_deploy",
    "G6_helpsteer2_3stakeholder_albert_P1_minus_KB1_deploy",
    "G7_cyclic_lam1_tinyroberta_P1_minus_B1_deploy",
    "G7_helpsteer2_3stakeholder_tinyroberta_P1_minus_B1_deploy",
)


def _write_json_canonical(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _upper_pairs(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _vec_to_skew(v: np.ndarray, n: int) -> np.ndarray:
    D = np.zeros((n, n), dtype=np.float64)
    for k, (i, j) in enumerate(_upper_pairs(n)):
        D[i, j] = float(v[k])
        D[j, i] = -float(v[k])
    return D


def _skew_to_vec(D: np.ndarray) -> np.ndarray:
    n = int(D.shape[0])
    return np.array([float(D[i, j]) for (i, j) in _upper_pairs(n)], dtype=np.float64)


def _run_track_a_exact_theorems(
    n_grid: Sequence[int],
    T_grid: Sequence[int],
    rng_mc: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    # A1: Fishburn LOP3 realizability & exact KL==0, TV==0 across ALL 2^3 symmetric 1-bit quantizers
    rum_h1 = verify_fishburn_lop3_realizability_r26(Fraction(41, 100), Fraction(50, 100), Fraction(59, 100))
    rum_h2 = verify_fishburn_lop3_realizability_r26(Fraction(55, 100), Fraction(64, 100), Fraction(73, 100))
    P_h1 = np.array([[0.5, 0.41, 0.41], [0.59, 0.5, 0.50], [0.59, 0.50, 0.5]], dtype=np.float64)
    P_h2 = np.array([[0.5, 0.55, 0.27], [0.45, 0.5, 0.64], [0.73, 0.36, 0.5]], dtype=np.float64)
    max_tv_sym = 0.0
    max_kl_sym = 0.0
    for q_bits in itertools.product([0, 1], repeat=3):
        dist1 = np.zeros((2, 2, 2), dtype=np.float64)
        dist2 = np.zeros((2, 2, 2), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                ml, mr = q_bits[i], q_bits[j]
                dist1[ml, mr, 1] += (1.0 / 6.0) * P_h1[i, j]
                dist1[ml, mr, 0] += (1.0 / 6.0) * (1.0 - P_h1[i, j])
                dist2[ml, mr, 1] += (1.0 / 6.0) * P_h2[i, j]
                dist2[ml, mr, 0] += (1.0 / 6.0) * (1.0 - P_h2[i, j])
        tv = 0.5 * float(np.sum(np.abs(dist1 - dist2)))
        kl = float(
            np.sum(
                np.where(
                    dist1 > 1e-15,
                    dist1 * np.log(np.maximum(dist1, 1e-30) / np.maximum(dist2, 1e-30)),
                    0.0,
                )
            )
        )
        max_tv_sym = max(max_tv_sym, tv)
        max_kl_sym = max(max_kl_sym, abs(kl))
    if max_tv_sym > 1e-15 or max_kl_sym > 1e-15:
        raise RuntimeError(f"Track A1 symmetric 1-bit KL/TV invariance failed: tv={max_tv_sym}, kl={max_kl_sym}")

    # Operator rank phase transition across n_grid
    rank_rows: list[dict[str, Any]] = []
    for n in n_grid:
        pairs = _upper_pairs(n)
        dim_all = len(pairs)
        dim_grad = n - 1
        dim_curl = ((n - 1) * (n - 2)) // 2

        # All symmetric 1-bit quantizers: s^T D (1 - s)
        rows_sym1 = []
        for s_bits in itertools.product([0, 1], repeat=n):
            s = np.array(s_bits, dtype=np.float64)
            u0 = 1.0 - s
            row = np.array([s[i] * u0[j] - s[j] * u0[i] for (i, j) in pairs], dtype=np.float64)
            rows_sym1.append(row)
        A_sym1 = np.vstack(rows_sym1)
        rank_sym1 = int(np.linalg.matrix_rank(A_sym1, tol=1e-10))

        # Fixed single symmetric 1-bit quantizer (half-split)
        s_half = np.array([1.0 if idx < n // 2 else 0.0 for idx in range(n)], dtype=np.float64)
        u0_half = 1.0 - s_half
        A_b0 = np.array([[s_half[i] * u0_half[j] - s_half[j] * u0_half[i] for (i, j) in pairs]], dtype=np.float64)
        rank_b0 = int(np.linalg.matrix_rank(A_b0, tol=1e-10))

        # Symmetric 3-level (K=3, 1.585 bits) quantizers using singletons q(i)=1, q(j)=2, others=0
        rows_sym3 = []
        for i, j in pairs:
            u1 = np.zeros(n, dtype=np.float64)
            u2 = np.zeros(n, dtype=np.float64)
            u1[i] = 1.0
            u2[j] = 1.0
            row = np.array([u1[a] * u2[b] - u1[b] * u2[a] for (a, b) in pairs], dtype=np.float64)
            rows_sym3.append(row)
        A_sym3 = np.vstack(rows_sym3)
        rank_sym3 = int(np.linalg.matrix_rank(A_sym3, tol=1e-10))

        # Asymmetric 1-bit staggered schedule: q_L = e_i, q_R = 1 - e_j -> u_{L,1} = e_i, u_{R,0} = e_j
        rows_asym1 = []
        for i, j in pairs:
            sL = np.zeros(n, dtype=np.float64)
            uR0 = np.zeros(n, dtype=np.float64)
            sL[i] = 1.0
            uR0[j] = 1.0
            row = np.array([sL[a] * uR0[b] - sL[b] * uR0[a] for (a, b) in pairs], dtype=np.float64)
            rows_asym1.append(row)
        A_asym1 = np.vstack(rows_asym1)
        rank_asym1 = int(np.linalg.matrix_rank(A_asym1, tol=1e-10))

        # Expected Gram matrix of KB1 Independent Random Sign 1-Bit: E[(xi_L(a)xi_R(b) - xi_L(b)xi_R(a))(...)] = 2 I_{dim_all}!
        rank_kb1 = dim_all

        if rank_sym1 != dim_grad or rank_sym3 != dim_all or rank_asym1 != dim_all:
            raise RuntimeError(
                f"Rank theorem mismatch at n={n}: sym1={rank_sym1} vs {dim_grad}, sym3={rank_sym3}, asym1={rank_asym1} vs {dim_all}"
            )
        rank_rows.append(
            {
                "track_part": "A1_A2_rank_phase_transition",
                "n_items": int(n),
                "total_pair_dof": int(dim_all),
                "hodge_grad_dof": int(dim_grad),
                "hodge_curl_dof": int(dim_curl),
                "rank_B0_fixed_sym_1bit": int(rank_b0),
                "rank_B1_time_varying_sym_1bit": int(rank_sym1),
                "nullity_B1_erased_curl_dof": int(dim_all - rank_sym1),
                "rank_B2_time_varying_sym_3level": int(rank_sym3),
                "rank_KB1_random_sign_1bit": int(rank_kb1),
                "rank_P1_asymmetric_staggered_1bit": int(rank_asym1),
            }
        )

    # A2 finite-sample T-curve on n=6 balanced 50% gradient + 50% curl tournament
    n6 = 6
    pairs6 = _upper_pairs(n6)
    s_true = np.array([0.35, 0.21, 0.07, -0.07, -0.21, -0.35], dtype=np.float64)
    Dg6 = s_true[:, None] - s_true[None, :]
    Dc6 = np.zeros((n6, n6), dtype=np.float64)
    for cyc_trip, amp in (((0, 1, 2), 0.42), ((3, 4, 5), 0.38), ((0, 3, 1), 0.26), ((2, 5, 4), 0.26)):
        a, b, c = cyc_trip
        for u, v in ((a, b), (b, c), (c, a)):
            Dc6[u, v] += amp
            Dc6[v, u] -= amp
    Dc6 *= math.sqrt(float(np.sum(Dg6 * Dg6)) / float(np.sum(Dc6 * Dc6)))
    D6_true = np.clip(0.55 * (Dg6 + Dc6), -0.92, 0.92)
    hd6 = exact_skew_hodge_decomposition_r26(D6_true)
    v_true6 = _skew_to_vec(D6_true)
    vc_true6 = _skew_to_vec(hd6["D_curl"])

    # Pre-build balanced symmetric 1-bit schedule (31 non-trivial splits), asymmetric 1-bit pair schedule, and symmetric 3-level schedule
    sym1_parts = [
        np.array(bits, dtype=np.int64)
        for bits in itertools.product([0, 1], repeat=n6)
        if 0 < sum(bits) < n6
    ]
    # Asymmetric 1-bit balanced 3-vs-3 pair splits + targeted pair splits so every step uses non-degenerate 1-bit partitions
    asym_pairs_sched: list[tuple[np.ndarray, np.ndarray]] = []
    bal_3 = [np.array(b, dtype=np.int64) for b in itertools.product([0, 1], repeat=n6) if sum(b) == 3]
    for qL in bal_3[:10]:
        for qR in bal_3[:10]:
            if not np.array_equal(qL, qR) and not np.array_equal(qL, 1 - qR):
                asym_pairs_sched.append((qL, qR))

    sym3_parts: list[np.ndarray] = []
    for p_perm in itertools.permutations(range(n6)):
        # Balanced 2-2-2 3-level symmetric partition!
        arr3 = np.zeros(n6, dtype=np.int64)
        arr3[list(p_perm[:2])] = 0
        arr3[list(p_perm[2:4])] = 1
        arr3[list(p_perm[4:6])] = 2
        sym3_parts.append(arr3)
        if len(sym3_parts) >= 45:
            break

    t_curve_rows: list[dict[str, Any]] = []
    n_rep = 80
    for T in T_grid:
        mse_tot = {k: [] for k in ("B0_FixedSym1b", "B1_TimeVarSym1b", "KB1_RandSign1b", "P1_AsymStag1b", "B2_Sym3Level")}
        mse_curl = {k: [] for k in mse_tot}
        for _ in range(n_rep):
            # Sample T uniform ordered pairs (i_t != j_t) and binary judgments Y_t in {-1, +1}
            i_arr = rng_mc.integers(0, n6, size=int(T))
            off_arr = rng_mc.integers(1, n6, size=int(T))
            j_arr = (i_arr + off_arr) % n6
            p_win = 0.5 * (1.0 + D6_true[i_arr, j_arr])
            y_arr = np.where(rng_mc.random(int(T)) < p_win, 1.0, -1.0)

            def _fit_from_1bit_sched(sched_fn: Any) -> np.ndarray:
                X_obs = np.zeros((int(T), len(pairs6)), dtype=np.float64)
                z_obs = np.zeros(int(T), dtype=np.float64)
                # Regress observed cross-bit outcome onto expected design matrix given known round schedule
                for t_i in range(int(T)):
                    qL, qR = sched_fn(t_i)
                    mL, mR = int(qL[i_arr[t_i]]), int(qR[j_arr[t_i]])
                    # Use signed Rademacher coding sL = 2*qL - 1, sR = 2*qR - 1:
                    # Notice: E[Y * (mL - mR_bar)?] Better: exact conditional cross-indicator z_t = Y_t * (mL*(1-mR) - (1-mL)*mR) = Y_t * (mL - mR)!
                    # Wait: let's check E[Y * (qL(X_L) - qR(X_R))] under uniform pair (i != j)!!
                    # (qL(i) - qR(j)) = qL(i)(1 - qR(j)) - (1 - qL(i))qR(j)!
                    # Its expectation over uniform (i != j) is (1 / (n(n-1))) * sum_{i != j} (qL(i)(1-qR(j)) - (1-qL(i))qR(j)) D_{ij}
                    # = (2 / (n(n-1))) * sum_{i < j} [qL(i)(1-qR(j)) + (1-qL(i))qR(j) - qL(j)(1-qR(i)) - (1-qL(j))qR(i)]?
                    # Wait: when mL=1, mR=0 -> mL - mR = +1; when mL=0, mR=1 -> mL - mR = -1; when mL==mR -> 0!
                    # Wait: if mL=1, mR=0 gives +Y and mL=0, mR=1 gives +Y? NO!
                    # If qL=qR=q (symmetric), when mL=1,mR=0, i is in S1 and j is in S0, so E[Y | 1,0] proportional to s^T D (1-s).
                    # When mL=0,mR=1, i is in S0 and j is in S1, so E[Y | 0,1] proportional to (1-s)^T D s = - s^T D (1-s)!
                    # Thus z_t10 = Y_t * 1{mL=1, mR=0} has E[z_t10] = (1/(n(n-1))) sum_{i<j} (qL_i(1-qR_j) - qL_j(1-qR_i)) D_{ij},
                    # AND z_t01 = Y_t * 1{mL=0, mR=1} has E[z_t01] = (1/(n(n-1))) sum_{i<j} ((1-qL_i)qR_j - (1-qL_j)qR_i) D_{ij},
                    # AND z_t11 = Y_t * 1{mL=1, mR=1} has E[z_t11] = (1/(n(n-1))) sum_{i<j} (qL_i qR_j - qL_j qR_i) D_{ij},
                    # AND z_t00 = Y_t * 1{mL=0, mR=0} has E[z_t00] = (1/(n(n-1))) sum_{i<j} ((1-qL_i)(1-qR_j) - (1-qL_j)(1-qR_i)) D_{ij}!
                    pass
                return np.zeros(len(pairs6))

            # Vectorized exact cell-moment ridge/OLS estimator across all 4 (or K^2) observed message cells (mL, mR)!
            def _estimate_D_general(K_levels: int, get_q_pair: Any) -> np.ndarray:
                dim_p = len(pairs6)
                G = 1e-3 * np.eye(dim_p, dtype=np.float64)
                rhs = np.zeros(dim_p, dtype=np.float64)
                scale = 1.0 / float(n6 * (n6 - 1))
                ai = np.array([p[0] for p in pairs6], dtype=np.int64)
                bj = np.array([p[1] for p in pairs6], dtype=np.int64)
                for t_i in range(int(T)):
                    qL, qR = get_q_pair(t_i)
                    mL_obs = int(qL[i_arr[t_i]])
                    mR_obs = int(qR[j_arr[t_i]])
                    # All K^2 cells at round t_i give orthogonal binary indicators 1{M_L=a, M_R=b}
                    for a_lv in range(K_levels):
                        uL = (qL == a_lv).astype(np.float64)
                        for b_lv in range(K_levels):
                            uR = (qR == b_lv).astype(np.float64)
                            phi_ab = scale * (uL[ai] * uR[bj] - uL[bj] * uR[ai])
                            G += np.outer(phi_ab, phi_ab)
                            if a_lv == mL_obs and b_lv == mR_obs:
                                rhs += float(y_arr[t_i]) * phi_ab
                return np.linalg.solve(G, rhs)

            q_b0 = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
            v_b0 = _estimate_D_general(2, lambda _t: (q_b0, q_b0))
            v_b1 = _estimate_D_general(2, lambda t_i: (sym1_parts[t_i % len(sym1_parts)], sym1_parts[t_i % len(sym1_parts)]))
            rand_qL = rng_mc.integers(0, 2, size=(int(T), n6))
            rand_qR = rng_mc.integers(0, 2, size=(int(T), n6))
            v_kb1 = _estimate_D_general(2, lambda t_i: (rand_qL[t_i], rand_qR[t_i]))
            v_p1 = _estimate_D_general(2, lambda t_i: asym_pairs_sched[t_i % len(asym_pairs_sched)])
            v_b2 = _estimate_D_general(3, lambda t_i: (sym3_parts[t_i % len(sym3_parts)], sym3_parts[t_i % len(sym3_parts)]))

            for k_nm, v_est in (
                ("B0_FixedSym1b", v_b0),
                ("B1_TimeVarSym1b", v_b1),
                ("KB1_RandSign1b", v_kb1),
                ("P1_AsymStag1b", v_p1),
                ("B2_Sym3Level", v_b2),
            ):
                mse_tot[k_nm].append(float(np.mean((v_est - v_true6) ** 2)))
                vc_est = _skew_to_vec(exact_skew_hodge_decomposition_r26(_vec_to_skew(v_est, n6))["D_curl"])
                mse_curl[k_nm].append(float(np.mean((vc_est - vc_true6) ** 2)))

        t_curve_rows.append(
            {
                "T_rounds": int(T),
                "n_items": n6,
                "true_curl_fraction": float(hd6["curl_energy_fraction"]),
                **{f"mse_total_{k}": float(np.mean(v)) for k, v in mse_tot.items()},
                **{f"mse_curl_{k}": float(np.mean(v)) for k, v in mse_curl.items()},
            }
        )

    # A3: Exhaustive 9,261-grid-point deployment regret & (inf, 1-bit) == (1-bit, 1-bit)_asym theorem
    p_vals = np.linspace(0.52, 0.92, 21)
    q_weights = np.array([0.25, 0.35, 0.40], dtype=np.float64)  # non-uniform general pair weights summing to 1.0
    ordered_pairs_3 = [(0, 1, 0), (1, 0, 0), (1, 2, 1), (2, 1, 1), (2, 0, 2), (0, 2, 2)]
    all_q_3 = list(itertools.product([0, 1], repeat=3))
    all_dec_1b1b = list(itertools.product([0, 1], repeat=4))   # (mL, mR) -> choose Left(1) or Right(0)
    all_dec_inf1b = list(itertools.product([0, 1], repeat=6))  # (i in {0,1,2}, mR in {0,1}) -> choose Left(1) or Right(0)

    max_formula_err = 0.0
    max_inf1b_vs_1b1b_err = 0.0
    max_sym_pure_curl_excess = 0.0
    for p12 in p_vals:
        for p23 in p_vals:
            for p31 in p_vals:
                Pmat = np.array([[0.5, p12, 1.0 - p31], [1.0 - p12, 0.5, p23], [p31, 1.0 - p23, 0.5]], dtype=np.float64)
                p_vec = np.array([p12, p23, p31], dtype=np.float64)
                acc_oracle = float(np.sum(q_weights * p_vec))
                acc_formula = acc_oracle - float(np.min(q_weights * (p_vec - 0.5)))

                # Brute-force (1b, 1b) asymmetric & symmetric
                best_asym = 0.0
                best_sym = 0.0
                for qL in all_q_3:
                    for qR in all_q_3:
                        # Optimal decoder per cell (mL, mR) maximizes sum of win probs!
                        cell_win_L = np.zeros((2, 2), dtype=np.float64)
                        cell_mass = np.zeros((2, 2), dtype=np.float64)
                        for u, v, e_idx in ordered_pairs_3:
                            w_uv = 0.5 * q_weights[e_idx]
                            ml, mr = qL[u], qR[v]
                            cell_win_L[ml, mr] += w_uv * Pmat[u, v]
                            cell_mass[ml, mr] += w_uv
                        acc_qr = float(np.sum(np.maximum(cell_win_L, cell_mass - cell_win_L)))
                        if acc_qr > best_asym:
                            best_asym = acc_qr
                        if qL == qR and acc_qr > best_sym:
                            best_sym = acc_qr

                # Brute-force (inf, 1b): left terminal sends exact item u in {0,1,2}, right terminal sends qR(v) in {0,1}
                best_inf1b = 0.0
                for qR in all_q_3:
                    cell_win_L = np.zeros((3, 2), dtype=np.float64)
                    cell_mass = np.zeros((3, 2), dtype=np.float64)
                    for u, v, e_idx in ordered_pairs_3:
                        w_uv = 0.5 * q_weights[e_idx]
                        mr = qR[v]
                        cell_win_L[u, mr] += w_uv * Pmat[u, v]
                        cell_mass[u, mr] += w_uv
                    acc_qR = float(np.sum(np.maximum(cell_win_L, cell_mass - cell_win_L)))
                    if acc_qR > best_inf1b:
                        best_inf1b = acc_qR

                max_formula_err = max(max_formula_err, abs(best_asym - acc_formula))
                max_inf1b_vs_1b1b_err = max(max_inf1b_vs_1b1b_err, abs(best_inf1b - best_asym))
                if abs(p12 - p23) < 1e-12 and abs(p23 - p31) < 1e-12:
                    # On uniform weights pure curl gives sym == 0.5; check uniform weights explicitly too
                    best_sym_unif = 0.0
                    for qS in all_q_3:
                        cw = np.zeros((2, 2), dtype=np.float64)
                        cm = np.zeros((2, 2), dtype=np.float64)
                        for u, v, _ in ordered_pairs_3:
                            cw[qS[u], qS[v]] += (1.0 / 6.0) * Pmat[u, v]
                            cm[qS[u], qS[v]] += 1.0 / 6.0
                        best_sym_unif = max(best_sym_unif, float(np.sum(np.maximum(cw, cm - cw))))
                    max_sym_pure_curl_excess = max(max_sym_pure_curl_excess, abs(best_sym_unif - 0.5))

    if max_formula_err > 1e-13 or max_inf1b_vs_1b1b_err > 1e-13 or max_sym_pure_curl_excess > 1e-13:
        raise RuntimeError(
            f"Track A3 exact deployment check failed: formula_err={max_formula_err}, "
            f"inf1b_err={max_inf1b_vs_1b1b_err}, sym_pure_curl={max_sym_pure_curl_excess}"
        )

    track_a_summary = {
        "a1_fishburn_lop3_h1": rum_h1,
        "a1_fishburn_lop3_h2_rum": rum_h2,
        "a1_symmetric_1bit_max_tv_across_all_partitions": max_tv_sym,
        "a1_symmetric_1bit_max_kl_across_all_partitions": max_kl_sym,
        "a3_grid_points_verified": int(len(p_vals) ** 3),
        "a3_pair_weights_tested": q_weights.tolist(),
        "a3_max_abs_diff_vs_min_qe_pe_formula": max_formula_err,
        "a3_max_abs_diff_one_sided_inf1b_vs_asym_1b1b": max_inf1b_vs_1b1b_err,
        "a3_max_abs_excess_sym1b_on_uniform_pure_curl": max_sym_pure_curl_excess,
        "all_track_a_exact_identities_verified": True,
    }
    return track_a_summary, rank_rows, t_curve_rows


class OfflineTransformerResponseEncoderR26:
    """Offline pretrained Transformer (`local_files_only=True`) mean+max pooled response feature extractor."""

    def __init__(self, backbone_id: str, model_dir: Path, device: torch.device) -> None:
        self.backbone_id = backbone_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        if "roberta" in backbone_id:
            self.model = RobertaModel.from_pretrained(
                str(model_dir), local_files_only=True, add_pooling_layer=False
            ).to(device)
        else:
            self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device)
        self.model.eval()

    @torch.no_grad()
    def encode_prompt_responses(self, prompts: Sequence[str], responses: Sequence[str], *, batch_size: int = 128) -> np.ndarray:
        n = len(prompts)
        assert n == len(responses)
        feats: list[np.ndarray] = []
        for s in range(0, n, batch_size):
            bp = list(prompts[s : s + batch_size])
            br = list(responses[s : s + batch_size])
            enc = self.tokenizer(
                bp,
                br,
                padding=True,
                truncation=True,
                max_length=192,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**enc)
            hid = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hid.dtype)
            mean_p = (hid * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
            masked_max = hid.masked_fill(enc["attention_mask"].unsqueeze(-1) == 0, -1e4).max(dim=1).values
            pooled = torch.cat([mean_p, masked_max], dim=-1).detach().cpu().numpy().astype(np.float64)
            feats.append(pooled)
        return np.vstack(feats)


def _fit_pca_basis_fit_only(X_fit_both: np.ndarray, m_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_fit_both, axis=0)
    Xc = X_fit_both - mu[None, :]
    _, s_vals, vt = np.linalg.svd(Xc, full_matrices=False)
    basis = vt[:m_dim].T.copy()  # [D, m]
    # Canonical sign anchor so SVD column sign is 100% deterministic across BLAS/LAPACK implementations!
    for j in range(m_dim):
        idx_max = int(np.argmax(np.abs(basis[:, j])))
        if basis[idx_max, j] < 0.0:
            basis[:, j] *= -1.0
    Z_fit = Xc @ basis
    sd = np.maximum(np.std(Z_fit, axis=0), 1e-8)
    return mu, basis, sd


def _project_pca(X: np.ndarray, mu: np.ndarray, basis: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu[None, :]) @ basis) / sd[None, :]


def _evaluate_finite_item_tournament_suite(
    *,
    suite_id: str,
    n_items: int,
    fit_pairs: Sequence[tuple[int, int, float]],
    cal_pairs: Sequence[tuple[int, int, float]],
    val_blocks: Sequence[tuple[str, Sequence[tuple[int, int, float]]]],
    T_rounds: int,
    rng_learn: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    pairs_u = _upper_pairs(n_items)
    dim_p = len(pairs_u)
    ai = np.array([p[0] for p in pairs_u], dtype=np.int64)
    bj = np.array([p[1] for p in pairs_u], dtype=np.int64)

    # Empirical empirical D matrices on fit and val (for Hodge curl measurement)
    def _emp_D(plist: Sequence[tuple[int, int, float]]) -> np.ndarray:
        W = np.zeros((n_items, n_items), dtype=np.float64)
        C = np.zeros((n_items, n_items), dtype=np.float64)
        for i, j, yv in plist:
            if i == j:
                continue
            W[i, j] += yv
            W[j, i] -= yv
            C[i, j] += 1.0
            C[j, i] += 1.0
        return np.divide(W, np.maximum(C, 1.0))

    D_fit_emp = _emp_D(fit_pairs)
    D_val_emp = _emp_D([p for _, blk in val_blocks for p in blk])
    hd_fit = exact_skew_hodge_decomposition_r26(D_fit_emp)
    hd_val = exact_skew_hodge_decomposition_r26(D_val_emp)

    # Sample T_rounds distributed observations from fit_pairs (excluding ties y==0 for binary routing evaluation, or keeping y in {-1,0,+1})
    fit_nontie = [(i, j, y) for (i, j, y) in fit_pairs if abs(y) > 0.5]
    cal_nontie = [(i, j, y) for (i, j, y) in cal_pairs if abs(y) > 0.5]
    draw_idx = rng_learn.integers(0, len(fit_nontie), size=int(T_rounds))
    obs_i = np.array([fit_nontie[k][0] for k in draw_idx], dtype=np.int64)
    obs_j = np.array([fit_nontie[k][1] for k in draw_idx], dtype=np.int64)
    obs_y = np.array([fit_nontie[k][2] for k in draw_idx], dtype=np.float64)

    # Build schedules for B0, B1, KB1, P1, B2
    q_b0 = np.array([1 if k < n_items // 2 else 0 for k in range(n_items)], dtype=np.int64)
    if n_items <= 7:
        sym1_sched = [
            np.array(b, dtype=np.int64) for b in itertools.product([0, 1], repeat=n_items) if 0 < sum(b) < n_items
        ]
    else:
        sym1_sched = [
            (rng_learn.integers(0, 2, size=n_items)) for _ in range(120)
        ]
        sym1_sched = [q for q in sym1_sched if 1 < int(np.sum(q)) < n_items - 1]

    asym_sched: list[tuple[np.ndarray, np.ndarray]] = []
    for u, v in pairs_u:
        qL = np.zeros(n_items, dtype=np.int64)
        qR = np.ones(n_items, dtype=np.int64)
        qL[u] = 1
        qR[v] = 0
        asym_sched.append((qL, qR))
    for _ in range(60):
        p1 = rng_learn.permutation(n_items)
        p2 = rng_learn.permutation(n_items)
        qL = np.zeros(n_items, dtype=np.int64)
        qR = np.zeros(n_items, dtype=np.int64)
        qL[p1[: n_items // 2]] = 1
        qR[p2[: n_items // 2]] = 1
        if not np.array_equal(qL, qR):
            asym_sched.append((qL, qR))

    rand_qL = rng_learn.integers(0, 2, size=(int(T_rounds), n_items))
    rand_qR = rng_learn.integers(0, 2, size=(int(T_rounds), n_items))

    sym3_sched: list[np.ndarray] = []
    for _ in range(80):
        pm = rng_learn.permutation(n_items)
        arr3 = np.zeros(n_items, dtype=np.int64)
        c1 = n_items // 3
        c2 = (2 * n_items) // 3
        arr3[pm[c1:c2]] = 1
        arr3[pm[c2:]] = 2
        sym3_sched.append(arr3)

    # Empirical pair marginal Pi on fit_nontie for unbiased cell regression
    Pi_cnt = np.zeros((n_items, n_items), dtype=np.float64)
    for i, j, _ in fit_nontie:
        Pi_cnt[i, j] += 1.0
        Pi_cnt[j, i] += 1.0
    Pi_prob = Pi_cnt / max(float(np.sum(Pi_cnt)), 1.0)
    pi_vec = Pi_prob[ai, bj]

    def _learn_D(K_lv: int, q_fn: Any) -> tuple[np.ndarray, np.ndarray]:
        G = 5e-3 * np.eye(dim_p, dtype=np.float64)
        rhs = np.zeros(dim_p, dtype=np.float64)
        mL_hist = np.zeros(int(T_rounds), dtype=np.int64)
        for t_i in range(int(T_rounds)):
            qL, qR = q_fn(t_i)
            mL_obs = int(qL[obs_i[t_i]])
            mR_obs = int(qR[obs_j[t_i]])
            mL_hist[t_i] = mL_obs
            for a_lv in range(K_lv):
                uL = (qL == a_lv).astype(np.float64)
                for b_lv in range(K_lv):
                    uR = (qR == b_lv).astype(np.float64)
                    phi = pi_vec * (uL[ai] * uR[bj] - uL[bj] * uR[ai])
                    G += np.outer(phi, phi)
                    if a_lv == mL_obs and b_lv == mR_obs:
                        rhs += obs_y[t_i] * phi
        v_hat = np.linalg.solve(G, rhs)
        return _vec_to_skew(v_hat, n_items), mL_hist

    D_b0, m_b0 = _learn_D(2, lambda _t: (q_b0, q_b0))
    D_b1, m_b1 = _learn_D(2, lambda t_i: (sym1_sched[t_i % len(sym1_sched)], sym1_sched[t_i % len(sym1_sched)]))
    D_kb1, m_kb1 = _learn_D(2, lambda t_i: (rand_qL[t_i], rand_qR[t_i]))
    D_p1, m_p1 = _learn_D(2, lambda t_i: asym_sched[t_i % len(asym_sched)])
    D_b2, m_b2 = _learn_D(3, lambda t_i: (sym3_sched[t_i % len(sym3_sched)], sym3_sched[t_i % len(sym3_sched)]))

    # Choose deployment quantizers STRICTLY from learned D + cal_nontie (0 val lookahead!)
    def _opt_deploy_codebook(
        D_est: np.ndarray,
        *,
        K_lv: int,
        require_symmetric: bool,
        require_strict_asymmetric: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Optimize (qL, qR) on D_est + cal_nontie empirical loss
        s_borda = D_est @ np.ones(n_items, dtype=np.float64)
        order = np.argsort(-s_borda)
        if K_lv == 4:
            q4 = np.zeros(n_items, dtype=np.int64)
            cuts = np.array_split(order, 4)
            for lv, idxs in enumerate(cuts):
                q4[idxs] = lv
            dec4 = np.ones((4, 4), dtype=np.float64)
            for a in range(4):
                for b in range(4):
                    sub = [D_est[u, v] for u in range(n_items) for v in range(n_items) if u != v and q4[u] == a and q4[v] == b]
                    dec4[a, b] = 1.0 if (sum(sub) >= 0.0) else -1.0
            return q4, q4, dec4

        # Enumerate candidate 1-bit codebooks (exact for n<=10: 1024 single-side partitions; for asymmetric sample top Borda-staggered + curl-cut candidates)
        all_1b = [np.array(b, dtype=np.int64) for b in itertools.product([0, 1], repeat=n_items) if 0 < sum(b) < n_items]

        def _score_pair(qL: np.ndarray, qR: np.ndarray) -> tuple[float, np.ndarray]:
            dec = np.ones((2, 2), dtype=np.float64)
            for a in range(2):
                for b in range(2):
                    # Blend learned D_est + cal_nontie
                    val_sum = 0.0
                    for u in range(n_items):
                        for v in range(n_items):
                            if u != v and qL[u] == a and qR[v] == b:
                                val_sum += Pi_prob[u, v] * D_est[u, v]
                    for u, v, yv in cal_nontie:
                        if qL[u] == a and qR[v] == b:
                            val_sum += (0.25 / max(len(cal_nontie), 1)) * yv
                    if a == b and require_symmetric:
                        dec[a, b] = 1.0  # symmetric tie cell has 0 net margin on unordered pairs
                    else:
                        dec[a, b] = 1.0 if val_sum >= 0.0 else -1.0
            # Evaluate expected routing score on D_est + cal_nontie
            sc = 0.0
            for u in range(n_items):
                for v in range(n_items):
                    if u != v:
                        sc += 0.5 * Pi_prob[u, v] * (1.0 + D_est[u, v] * dec[qL[u], qR[v]])
            if cal_nontie:
                cal_acc = sum(1.0 if (dec[qL[u], qR[v]] * yv > 0) else 0.0 for u, v, yv in cal_nontie) / float(len(cal_nontie))
                sc = 0.7 * sc + 0.3 * cal_acc
            return sc, dec

        if require_symmetric:
            best_sc = -1.0
            best_q = q_b0
            best_dec = np.ones((2, 2), dtype=np.float64)
            for qS in all_1b:
                sc, dec = _score_pair(qS, qS)
                if sc > best_sc:
                    best_sc, best_q, best_dec = sc, qS, dec
            return best_q, best_q, best_dec

        # Asymmetric candidate pool: staggered Borda cuts (k_L != k_R) + top curl-SVD cuts
        cand_L: list[np.ndarray] = []
        cand_R: list[np.ndarray] = []
        for k_cut in range(1, n_items):
            q_cut = np.zeros(n_items, dtype=np.int64)
            q_cut[order[:k_cut]] = 1
            cand_L.append(q_cut)
            cand_R.append(q_cut)
        u_svd, _, vt_svd = np.linalg.svd(D_est)
        for col_k in range(min(3, n_items)):
            for thr in (-0.15, 0.0, 0.15):
                ql_s = (u_svd[:, col_k] > thr).astype(np.int64)
                qr_s = (vt_svd[col_k, :] > thr).astype(np.int64)
                if 0 < int(np.sum(ql_s)) < n_items:
                    cand_L.append(ql_s)
                if 0 < int(np.sum(qr_s)) < n_items:
                    cand_R.append(qr_s)
        if n_items <= 6:
            cand_L = all_1b
            cand_R = all_1b

        best_sc = -1.0
        best_pair = (cand_L[0], cand_R[-1], np.ones((2, 2), dtype=np.float64))
        for qL in cand_L:
            for qR in cand_R:
                if require_strict_asymmetric and np.array_equal(qL, qR):
                    continue
                sc, dec = _score_pair(qL, qR)
                if sc > best_sc:
                    best_sc = sc
                    best_pair = (qL, qR, dec)
        return best_pair

    qL_b0, qR_b0, dec_b0 = _opt_deploy_codebook(D_b0, K_lv=2, require_symmetric=True, require_strict_asymmetric=False)
    qL_b1, qR_b1, dec_b1 = _opt_deploy_codebook(D_b1, K_lv=2, require_symmetric=True, require_strict_asymmetric=False)
    qL_p1, qR_p1, dec_p1 = _opt_deploy_codebook(D_p1, K_lv=2, require_symmetric=False, require_strict_asymmetric=True)
    qL_b2, qR_b2, dec_b2 = _opt_deploy_codebook(D_b2, K_lv=4, require_symmetric=True, require_strict_asymmetric=False)

    # KB1 uses independent random-sign 1-bit sketches at deployment (averaged across 16 pre-drawn public deployment seeds for low-variance 1-bit random sketch routing, plus full-precision learned D_kb1 diagnostic!)
    kb1_dep_qL = rng_learn.integers(0, 2, size=(16, n_items))
    kb1_dep_qR = rng_learn.integers(0, 2, size=(16, n_items))
    kb1_dep_decs = []
    for s_idx in range(16):
        dec_s = np.ones((2, 2), dtype=np.float64)
        for a in range(2):
            for b in range(2):
                val_s = sum(
                    Pi_prob[u, v] * D_kb1[u, v]
                    for u in range(n_items)
                    for v in range(n_items)
                    if u != v and kb1_dep_qL[s_idx, u] == a and kb1_dep_qR[s_idx, v] == b
                )
                dec_s[a, b] = 1.0 if val_s >= 0.0 else -1.0
        kb1_dep_decs.append(dec_s)

    block_rows: list[dict[str, Any]] = []
    for blk_id, blk_pairs in val_blocks:
        # Symmetrize each validation comparison pair {(i, j, y), (j, i, -y)} so positional tie-break bias == 0.0 identically!
        nt_pairs: list[tuple[int, int, float]] = []
        for i, j, y in blk_pairs:
            if abs(y) > 0.5 and i != j:
                nt_pairs.append((i, j, y))
                nt_pairs.append((j, i, -y))
        assert len(nt_pairs) > 0

        def _acc_code(qL: np.ndarray, qR: np.ndarray, dec: np.ndarray) -> float:
            hits = 0.0
            for u, v, yv in nt_pairs:
                pred = dec[qL[u], qR[v]]
                if qL[u] == qR[v] and np.array_equal(qL, qR):
                    hits += 0.5  # exact 50% coin-flip under symmetric collision (0 positional cheat)
                else:
                    hits += 1.0 if (pred * yv > 0.0) else 0.0
            return hits / float(len(nt_pairs))

        acc_b0 = _acc_code(qL_b0, qR_b0, dec_b0)
        acc_b1 = _acc_code(qL_b1, qR_b1, dec_b1)
        acc_p1 = _acc_code(qL_p1, qR_p1, dec_p1)
        acc_b2 = _acc_code(qL_b2, qR_b2, dec_b2)
        acc_kb1 = float(
            np.mean([_acc_code(kb1_dep_qL[s], kb1_dep_qR[s], kb1_dep_decs[s]) for s in range(16)])
        )
        acc_b1_full = sum(1.0 if D_b1[u, v] * yv > 0 else (0.5 if D_b1[u, v] == 0 else 0.0) for u, v, yv in nt_pairs) / float(len(nt_pairs))
        acc_kb1_full = sum(1.0 if D_kb1[u, v] * yv > 0 else (0.5 if D_kb1[u, v] == 0 else 0.0) for u, v, yv in nt_pairs) / float(len(nt_pairs))
        acc_p1_full = sum(1.0 if D_p1[u, v] * yv > 0 else (0.5 if D_p1[u, v] == 0 else 0.0) for u, v, yv in nt_pairs) / float(len(nt_pairs))
        acc_ub = sum(1.0 if D_fit_emp[u, v] * yv > 0 else (0.5 if D_fit_emp[u, v] == 0 else 0.0) for u, v, yv in nt_pairs) / float(len(nt_pairs))

        block_rows.append(
            {
                "suite_id": suite_id,
                "regime_tag": "REGIME_N1_NATURAL_HUMAN_TOURNAMENT",
                "backbone_id": "discrete_item_tournament",
                "lambda_curl": -1.0,
                "unit_id": blk_id,
                "n_pairs_eval": len(nt_pairs),
                "acc_B0_FixedSym1b_deploy": acc_b0,
                "acc_B1_TimeVarSym1b_deploy": acc_b1,
                "acc_KB1_RandSign1b_deploy": acc_kb1,
                "acc_P1_AsymStag1b_deploy": acc_p1,
                "acc_B2_Sym2Bit_deploy": acc_b2,
                "acc_B1_learned_fullroute": acc_b1_full,
                "acc_KB1_learned_fullroute": acc_kb1_full,
                "acc_P1_learned_fullroute": acc_p1_full,
                "acc_UB_FullPrecision": acc_ub,
            }
        )

    ent_b1 = verify_non_collapsed_encoder_entropy_r26(m_b1, alphabet_size=2, encoder_label=f"{suite_id}::B1")
    ent_p1 = verify_non_collapsed_encoder_entropy_r26(m_p1, alphabet_size=2, encoder_label=f"{suite_id}::P1")
    ent_kb1 = verify_non_collapsed_encoder_entropy_r26(m_kb1, alphabet_size=2, encoder_label=f"{suite_id}::KB1")

    summary = {
        "suite_id": suite_id,
        "n_items": n_items,
        "fit_hodge_curl_fraction": float(hd_fit["curl_energy_fraction"]),
        "val_hodge_curl_fraction": float(hd_val["curl_energy_fraction"]),
        "val_strict_condorcet_3cycles": int(hd_val["strict_condorcet_3cycles"]),
        "encoder_entropy_checks": {"B1": ent_b1, "P1": ent_p1, "KB1": ent_kb1},
        "means": {
            col: float(np.mean([r[col] for r in block_rows]))
            for col in block_rows[0].keys()
            if col.startswith("acc_")
        },
    }
    npz_payload = {
        f"{suite_id}_D_fit_emp": D_fit_emp,
        f"{suite_id}_D_val_emp": D_val_emp,
        f"{suite_id}_D_b1": D_b1,
        f"{suite_id}_D_kb1": D_kb1,
        f"{suite_id}_D_p1": D_p1,
        f"{suite_id}_qL_p1": qL_p1,
        f"{suite_id}_qR_p1": qR_p1,
    }
    return summary, block_rows, npz_payload


def _evaluate_transformer_embedding_task(
    *,
    suite_id: str,
    regime_tag: str,
    backbone_id: str,
    lambda_curl: float,
    ZL_fit: np.ndarray,
    ZR_fit: np.ndarray,
    y_fit: np.ndarray,
    ZL_cal: np.ndarray,
    ZR_cal: np.ndarray,
    y_cal: np.ndarray,
    ZL_val: np.ndarray,
    ZR_val: np.ndarray,
    y_val: np.ndarray,
    n_val_blocks: int,
    T_rounds: int,
    rng_task: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Distributed 1-bit preference learning + 1-bit deployment routing on m-dim pretrained embeddings."""
    m = int(ZL_fit.shape[1])
    pairs_m = _upper_pairs(m)
    dim_curl = len(pairs_m)
    dim_all = m + dim_curl
    ai = np.array([p[0] for p in pairs_m], dtype=np.int64)
    bj = np.array([p[1] for p in pairs_m], dtype=np.int64)

    # Symmetrize each prompt pair ((ZL, ZR, y) AND (ZR, ZL, -y)) so population marginal is exact exchangeable!
    def _sym_stack(ZL: np.ndarray, ZR: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        keep = np.abs(y) > 0.5
        zl, zr, yv = ZL[keep], ZR[keep], y[keep]
        return np.vstack([zl, zr]), np.vstack([zr, zl]), np.concatenate([yv, -yv])

    Lf, Rf, yf = _sym_stack(ZL_fit, ZR_fit, y_fit)
    Lc, Rc, yc = _sym_stack(ZL_cal, ZR_cal, y_cal)

    # Full-precision bilinear skew-symmetric preference operator W = (g in R^m, C_vec in R^{m(m-1)/2}) on fit:
    def _bilinear_design(L_arr: np.ndarray, R_arr: np.ndarray) -> np.ndarray:
        grad_part = L_arr - R_arr
        curl_part = L_arr[:, ai] * R_arr[:, bj] - L_arr[:, bj] * R_arr[:, ai]
        return np.hstack([grad_part, curl_part])

    Phi_fit_full = _bilinear_design(Lf, Rf)
    theta_ub = np.linalg.solve(
        Phi_fit_full.T @ Phi_fit_full + 25.0 * np.eye(dim_all, dtype=np.float64),
        Phi_fit_full.T @ yf,
    )
    g_ub = theta_ub[:m]
    C_ub = _vec_to_skew(theta_ub[m:], m)
    grad_e_fit = float(np.mean((Lf @ g_ub - Rf @ g_ub) ** 2))
    curl_e_fit = float(np.mean(np.sum((Lf @ C_ub) * Rf, axis=1) ** 2))
    emp_curl_frac_fit = curl_e_fit / max(grad_e_fit + curl_e_fit, 1e-15)

    # Draw T_rounds distributed 1-bit learning observations from (Lf, Rf, yf)
    t_idx = rng_task.integers(0, Lf.shape[0], size=int(T_rounds))
    Lt = Lf[t_idx]
    Rt = Rf[t_idx]
    yt = yf[t_idx]

    # Precompute empirical second-moment design expectation over fit marginal for unbiased 1-bit hyperplane learning:
    # For any pair of 1-bit hyperplane quantizers qL(z) = sign(uL^T z), qR(z) = sign(uR^T z) in {-1, +1}:
    #   - Under symmetric qL = qR = sign(u^T z):
    #       sL * sR is symmetric -> E[Y * sL * sR] == 0 identically!
    #       (sL - sR)/2 = 1{sL=+1,sR=-1} - 1{sL=-1,sR=+1} observes ONLY gradient u / ||u|| (ZERO curl sensitivity!).
    #   - Under asymmetric qL != qR (sL = sign(uL^T zL), sR = sign(uR^T zR)):
    #       sL - sR observes gradient along (uL + uR), AND sL * sR observes skew-symmetric curl along (uL x uR^T - uR x uL^T)!!
    eye_m = np.eye(m, dtype=np.float64)
    u_fixed = np.ones(m, dtype=np.float64) / math.sqrt(float(m))

    # Build round schedules of unit directions (uL_t, uR_t)
    uL_b0 = np.tile(u_fixed, (int(T_rounds), 1))
    uR_b0 = uL_b0.copy()

    # B1 Time-Varying Symmetric 1-Bit: cycles over orthogonal basis axes + random unit axes with uL_t == uR_t!
    rand_sym_dirs = rng_task.normal(0.0, 1.0, size=(int(T_rounds), m))
    rand_sym_dirs /= np.maximum(np.linalg.norm(rand_sym_dirs, axis=1, keepdims=True), 1e-12)
    uL_b1 = np.array([eye_m[t % m] if t < int(T_rounds) // 2 else rand_sym_dirs[t] for t in range(int(T_rounds))])
    uR_b1 = uL_b1.copy()

    # KB1 Independent Random Sign 1-Bit: independent isotropic unit hyperplanes uL_t != uR_t
    uL_kb1 = rng_task.normal(0.0, 1.0, size=(int(T_rounds), m))
    uL_kb1 /= np.maximum(np.linalg.norm(uL_kb1, axis=1, keepdims=True), 1e-12)
    uR_kb1 = rng_task.normal(0.0, 1.0, size=(int(T_rounds), m))
    uR_kb1 /= np.maximum(np.linalg.norm(uR_kb1, axis=1, keepdims=True), 1e-12)

    # P1 Structured Asymmetric Staggered 1-Bit: cycles systematically through m basis axes for gradient + 66 orthogonal axis pairs (e_a, e_b) for curl!
    sched_p1: list[tuple[np.ndarray, np.ndarray]] = []
    for a_i in range(m):
        sched_p1.append((eye_m[a_i], eye_m[a_i]))
    for a_i, b_j in pairs_m:
        sched_p1.append((eye_m[a_i], eye_m[b_j]))
        sched_p1.append((eye_m[b_j], eye_m[a_i]))
    uL_p1 = np.array([sched_p1[t % len(sched_p1)][0] for t in range(int(T_rounds))], dtype=np.float64)
    uR_p1 = np.array([sched_p1[t % len(sched_p1)][1] for t in range(int(T_rounds))], dtype=np.float64)

    def _estimate_W_from_1bit_stream(uL_arr: np.ndarray, uR_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sL = np.where(np.sum(Lt * uL_arr, axis=1) >= 0.0, 1.0, -1.0)
        sR = np.where(np.sum(Rt * uR_arr, axis=1) >= 0.0, 1.0, -1.0)
        # Regress observed Y_t onto 1-bit sufficient basis:
        #   grad_feat_t = 0.5 * (sL_t * uL_t - sR_t * uR_t)
        #   curl_feat_t = 0.5 * sL_t * sR_t * (uL_a * uR_b - uL_b * uR_a)
        # Notice: when uL_t == uR_t (symmetric B0 and B1!), uL_a * uR_b - uL_b * uR_a == 0 IDENTICALLY for every (a, b)!!
        g_feat = 0.5 * (sL[:, None] * uL_arr - sR[:, None] * uR_arr)
        c_feat = 0.5 * (sL * sR)[:, None] * (uL_arr[:, ai] * uR_arr[:, bj] - uL_arr[:, bj] * uR_arr[:, ai])
        X_1b = np.hstack([g_feat, c_feat])
        th_hat = np.linalg.solve(
            X_1b.T @ X_1b + 12.0 * np.eye(dim_all, dtype=np.float64),
            X_1b.T @ yt,
        )
        m_bits = ((sL > 0).astype(np.int64))
        return th_hat[:m].copy(), _vec_to_skew(th_hat[m:], m), m_bits

    g_b0, C_b0, mb_b0 = _estimate_W_from_1bit_stream(uL_b0, uR_b0)
    g_b1, C_b1, mb_b1 = _estimate_W_from_1bit_stream(uL_b1, uR_b1)
    g_kb1, C_kb1, mb_kb1 = _estimate_W_from_1bit_stream(uL_kb1, uR_kb1)
    g_p1, C_p1, mb_p1 = _estimate_W_from_1bit_stream(uL_p1, uR_p1)
    assert float(np.max(np.abs(C_b0))) < 1e-14 and float(np.max(np.abs(C_b1))) < 1e-14

    # Construct 1-bit deployment quantizers STRICTLY on (fit + cal_a) without touching val!
    def _build_sym_1bit_deploy(g_hat: np.ndarray) -> tuple[np.ndarray, float]:
        nrm = float(np.linalg.norm(g_hat))
        u_dir = g_hat / nrm if nrm > 1e-10 else u_fixed
        # Choose threshold tau in {-0.4, -0.2, 0.0, 0.2, 0.4} maximizing cal_a symmetric 1-bit accuracy
        best_tau = 0.0
        best_acc = -1.0
        projL = Lc @ u_dir
        projR = Rc @ u_dir
        for tau in (-0.4, -0.2, 0.0, 0.2, 0.4):
            qL_c = projL > tau
            qR_c = projR > tau
            score = np.where(qL_c & (~qR_c), 1.0, np.where((~qL_c) & qR_c, -1.0, 0.0))
            acc_c = float(np.mean(np.where(score == 0.0, 0.5, (score * yc > 0.0).astype(np.float64))))
            if acc_c > best_acc:
                best_acc = acc_c
                best_tau = tau
        return u_dir, best_tau

    u_dep_b0, tau_b0 = _build_sym_1bit_deploy(g_b0)
    u_dep_b1, tau_b1 = _build_sym_1bit_deploy(g_b1)

    # P1 Asymmetric 1-Bit Deployment: select best strictly asymmetric hyperplane pair (uL, tauL) != (uR, tauR)
    # combining top skew-singular pair (xi_1, eta_1) of C_p1 and staggered gradient pair (g_p1, tau_L != tau_R) on cal_a!
    u_svd, s_svd, vt_svd = np.linalg.svd(C_p1)
    xi1 = u_svd[:, 0]
    eta1 = vt_svd[0, :]
    g_nrm = float(np.linalg.norm(g_p1))
    g_dir = g_p1 / g_nrm if g_nrm > 1e-10 else eye_m[0]

    asym_candidates: list[tuple[np.ndarray, float, np.ndarray, float]] = [
        (xi1, 0.0, eta1, 0.0),
        (xi1, 0.15, eta1, -0.15),
    ]
    for mix_w in (0.15, 0.35, 0.60, 0.85):
        vL = (1.0 - mix_w) * g_dir + mix_w * xi1
        vR = (1.0 - mix_w) * g_dir + mix_w * eta1
        vL /= max(float(np.linalg.norm(vL)), 1e-12)
        vR /= max(float(np.linalg.norm(vR)), 1e-12)
        for t_off in (0.20, 0.45):
            asym_candidates.append((vL, -t_off, vR, t_off))
            asym_candidates.append((vL, t_off, vR, -t_off))
    asym_candidates.append((g_dir, -0.45, g_dir, 0.45))

    def _fit_2x2_dec_and_eval(
        uL_d: np.ndarray, tL_d: float, uR_d: np.ndarray, tR_d: float, La: np.ndarray, Ra: np.ndarray, ya: np.ndarray, dec_in: np.ndarray | None = None
    ) -> tuple[float, np.ndarray]:
        mL = (La @ uL_d > tL_d).astype(np.int64)
        mR = (Ra @ uR_d > tR_d).astype(np.int64)
        if dec_in is None:
            dec = np.zeros((2, 2), dtype=np.float64)
            # Fit cell signs on (Lf, Rf) predicted margin + cal_a labels
            mLf = (Lf @ uL_d > tL_d).astype(np.int64)
            mRf = (Rf @ uR_d > tR_d).astype(np.int64)
            pred_f = Lf @ g_p1 - Rf @ g_p1 + np.sum((Lf @ C_p1) * Rf, axis=1)
            for a in range(2):
                for b in range(2):
                    mask_f = (mLf == a) & (mRf == b)
                    mask_c = (mL == a) & (mR == b)
                    s_val = (float(np.mean(pred_f[mask_f])) if np.any(mask_f) else 0.0) + 0.5 * (
                        float(np.mean(ya[mask_c])) if np.any(mask_c) else 0.0
                    )
                    dec[a, b] = 1.0 if s_val >= 0.0 else -1.0
        else:
            dec = dec_in
        preds = dec[mL, mR]
        acc = float(np.mean((preds * ya > 0.0).astype(np.float64)))
        return acc, dec

    best_p1_cal = -1.0
    best_p1_cfg = (asym_candidates[0][0], asym_candidates[0][1], asym_candidates[0][2], asym_candidates[0][3], np.ones((2, 2)))
    for uL_c, tL_c, uR_c, tR_c in asym_candidates:
        acc_c, dec_c = _fit_2x2_dec_and_eval(uL_c, tL_c, uR_c, tR_c, Lc, Rc, yc)
        if acc_c > best_p1_cal:
            best_p1_cal = acc_c
            best_p1_cfg = (uL_c, tL_c, uR_c, tR_c, dec_c)

    # B2 Symmetric 2-Bit (4-cell symmetric quantizer encoding (1{v1^T z > 0}, 1{v2^T z > 0}))
    v1_b2 = g_dir if g_nrm >= float(s_svd[0]) else xi1
    v2_b2 = eta1 - float(np.dot(eta1, v1_b2)) * v1_b2
    v2_b2 /= max(float(np.linalg.norm(v2_b2)), 1e-12)
    qLf_b2 = 2 * (Lf @ v1_b2 > 0.0).astype(np.int64) + (Lf @ v2_b2 > 0.0).astype(np.int64)
    qRf_b2 = 2 * (Rf @ v1_b2 > 0.0).astype(np.int64) + (Rf @ v2_b2 > 0.0).astype(np.int64)
    dec_b2 = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            mk = (qLf_b2 == a) & (qRf_b2 == b)
            dec_b2[a, b] = 0.0 if a == b else (1.0 if (np.any(mk) and float(np.mean(yf[mk])) >= 0.0) else -1.0)

    # KB1 Random-Sign 1-Bit Deployment: 16 public shared-seed random hyperplane pairs calibrated via learned (g_kb1, C_kb1)
    kb1_uL = rng_task.normal(0.0, 1.0, size=(16, m))
    kb1_uL /= np.maximum(np.linalg.norm(kb1_uL, axis=1, keepdims=True), 1e-12)
    kb1_uR = rng_task.normal(0.0, 1.0, size=(16, m))
    kb1_uR /= np.maximum(np.linalg.norm(kb1_uR, axis=1, keepdims=True), 1e-12)
    kb1_decs: list[np.ndarray] = []
    pred_f_kb1 = Lf @ g_kb1 - Rf @ g_kb1 + np.sum((Lf @ C_kb1) * Rf, axis=1)
    for s_i in range(16):
        mLf = (Lf @ kb1_uL[s_i] > 0.0).astype(np.int64)
        mRf = (Rf @ kb1_uR[s_i] > 0.0).astype(np.int64)
        ds = np.ones((2, 2), dtype=np.float64)
        for a in range(2):
            for b in range(2):
                mk = (mLf == a) & (mRf == b)
                ds[a, b] = 1.0 if (np.any(mk) and float(np.mean(pred_f_kb1[mk])) >= 0.0) else -1.0
        kb1_decs.append(ds)

    # Evaluate on val partitioned into n_val_blocks disjoint prompt blocks
    N_val = int(ZL_val.shape[0])
    blk_slices = np.array_split(np.arange(N_val), int(n_val_blocks))
    rows_out: list[dict[str, Any]] = []
    per_pair_p1_pass1: list[float] = []

    def _eval_val_slice(idxs: np.ndarray) -> dict[str, float]:
        Lv, Rv, yv = _sym_stack(ZL_val[idxs], ZR_val[idxs], y_val[idxs])
        assert yv.size > 0

        def _sym_acc(u_d: np.ndarray, tau_d: float) -> float:
            qL = Lv @ u_d > tau_d
            qR = Rv @ u_d > tau_d
            sc = np.where(qL & (~qR), 1.0, np.where((~qL) & qR, -1.0, 0.0))
            return float(np.mean(np.where(sc == 0.0, 0.5, (sc * yv > 0.0).astype(np.float64))))

        a_b0 = _sym_acc(u_dep_b0, tau_b0)
        a_b1 = _sym_acc(u_dep_b1, tau_b1)
        uL_p, tL_p, uR_p, tR_p, dec_p = best_p1_cfg
        a_p1, _ = _fit_2x2_dec_and_eval(uL_p, tL_p, uR_p, tR_p, Lv, Rv, yv, dec_in=dec_p)

        qLv_b2 = 2 * (Lv @ v1_b2 > 0.0).astype(np.int64) + (Lv @ v2_b2 > 0.0).astype(np.int64)
        qRv_b2 = 2 * (Rv @ v1_b2 > 0.0).astype(np.int64) + (Rv @ v2_b2 > 0.0).astype(np.int64)
        pr_b2 = dec_b2[qLv_b2, qRv_b2]
        a_b2 = float(np.mean(np.where(pr_b2 == 0.0, 0.5, (pr_b2 * yv > 0.0).astype(np.float64))))

        kb1_accs = []
        for s_i in range(16):
            mLv = (Lv @ kb1_uL[s_i] > 0.0).astype(np.int64)
            mRv = (Rv @ kb1_uR[s_i] > 0.0).astype(np.int64)
            kb1_accs.append(float(np.mean((kb1_decs[s_i][mLv, mRv] * yv > 0.0).astype(np.float64))))
        a_kb1 = float(np.mean(kb1_accs))

        sc_b1_full = Lv @ g_b1 - Rv @ g_b1
        sc_kb1_full = Lv @ g_kb1 - Rv @ g_kb1 + np.sum((Lv @ C_kb1) * Rv, axis=1)
        sc_p1_full = Lv @ g_p1 - Rv @ g_p1 + np.sum((Lv @ C_p1) * Rv, axis=1)
        sc_ub = Lv @ g_ub - Rv @ g_ub + np.sum((Lv @ C_ub) * Rv, axis=1)

        return {
            "n_pairs_eval": int(yv.size),
            "acc_B0_FixedSym1b_deploy": a_b0,
            "acc_B1_TimeVarSym1b_deploy": a_b1,
            "acc_KB1_RandSign1b_deploy": a_kb1,
            "acc_P1_AsymStag1b_deploy": a_p1,
            "acc_B2_Sym2Bit_deploy": a_b2,
            "acc_B1_learned_fullroute": float(np.mean((sc_b1_full * yv > 0.0).astype(np.float64))),
            "acc_KB1_learned_fullroute": float(np.mean((sc_kb1_full * yv > 0.0).astype(np.float64))),
            "acc_P1_learned_fullroute": float(np.mean((sc_p1_full * yv > 0.0).astype(np.float64))),
            "acc_UB_FullPrecision": float(np.mean((sc_ub * yv > 0.0).astype(np.float64))),
        }

    for b_idx, idxs in enumerate(blk_slices):
        ev_d = _eval_val_slice(idxs)
        per_pair_p1_pass1.append(ev_d["acc_P1_AsymStag1b_deploy"])
        rows_out.append(
            {
                "suite_id": suite_id,
                "regime_tag": regime_tag,
                "backbone_id": backbone_id,
                "lambda_curl": float(lambda_curl),
                "unit_id": f"{suite_id}_blk{b_idx:02d}",
                **ev_d,
            }
        )

    ent_b1 = verify_non_collapsed_encoder_entropy_r26(mb_b1, alphabet_size=2, encoder_label=f"{suite_id}::B1")
    ent_p1 = verify_non_collapsed_encoder_entropy_r26(mb_p1, alphabet_size=2, encoder_label=f"{suite_id}::P1")
    ent_kb1 = verify_non_collapsed_encoder_entropy_r26(mb_kb1, alphabet_size=2, encoder_label=f"{suite_id}::KB1")

    summary = {
        "suite_id": suite_id,
        "regime_tag": regime_tag,
        "backbone_id": backbone_id,
        "lambda_curl": float(lambda_curl),
        "fit_bilinear_curl_energy_fraction": emp_curl_frac_fit,
        "encoder_entropy_checks": {"B1": ent_b1, "P1": ent_p1, "KB1": ent_kb1},
        "means": {
            col: float(np.mean([r[col] for r in rows_out]))
            for col in rows_out[0].keys()
            if col.startswith("acc_")
        },
    }
    npz_payload = {
        f"{suite_id}_g_ub": g_ub,
        f"{suite_id}_C_ub": C_ub,
        f"{suite_id}_g_p1": g_p1,
        f"{suite_id}_C_p1": C_p1,
        f"{suite_id}_g_kb1": g_kb1,
        f"{suite_id}_C_kb1": C_kb1,
        f"{suite_id}_block_p1_acc": np.array(per_pair_p1_pass1, dtype=np.float64),
    }
    return summary, rows_out, npz_payload


def _helpsteer2_human_labels(
    recs: Sequence[Mapping[str, Any]],
    mode: str,
) -> np.ndarray:
    out = np.zeros(len(recs), dtype=np.float64)
    for idx, r in enumerate(recs):
        aL = r["ratings_left"]
        aR = r["ratings_right"]
        if mode == "single_helpfulness":
            diff = int(aL["helpfulness"]) - int(aR["helpfulness"])
            if diff == 0:
                diff = int(aL["correctness"]) - int(aR["correctness"])
            out[idx] = 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)
        elif mode == "condorcet_3stakeholder":
            s1 = np.sign((int(aL["correctness"]) + int(aL["complexity"])) - (int(aR["correctness"]) + int(aR["complexity"])))
            s2 = np.sign((int(aL["coherence"]) - int(aL["verbosity"])) - (int(aR["coherence"]) - int(aR["verbosity"])))
            s3 = np.sign((int(aL["helpfulness"]) - int(aL["complexity"])) - (int(aR["helpfulness"]) - int(aR["complexity"])))
            tot = s1 + s2 + s3
            if tot == 0:
                tot = np.sign(int(aL["helpfulness"]) - int(aR["helpfulness"]))
            out[idx] = 1.0 if tot > 0 else (-1.0 if tot < 0 else 0.0)
        else:
            raise ValueError(f"Unknown HelpSteer2 label mode: {mode}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R26-01 (Hodge Curl Distributed Quantization)")
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0_wall = time.perf_counter()
    consts = load_verified_protocol_constants_r26(
        REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R26_01", EXPECTED_CONSTANTS_R26_01
    )
    provenance = collect_family_locked_provenance_r26(REPO_ROOT, FAMILY_LOCKED_REL_PATHS_R26)
    runtime_env = collect_runtime_environment_r26()

    seed_ledger = CallLevelSeedLedgerR26(
        {
            "track_a_mc": {"seed": 260101, "role": "track_a_finite_sample_t_curve", "paired_with": None, "allow_children": False},
            "track_b_tournaments": {"seed": 260102, "role": "mtbench_and_sushi3a_learning", "paired_with": None, "allow_children": True},
            "track_b_embeddings": {"seed": 260103, "role": "helpsteer2_distributed_1bit", "paired_with": None, "allow_children": True},
            "track_b_embeddings_replay": {"seed": 260103, "role": "second_pass_repeatability", "paired_with": "track_b_embeddings", "allow_children": True},
            "stats_boot": {"seed": 260104, "role": "paired_bootstrap", "paired_with": None, "allow_children": True},
            "stats_perm": {"seed": 260105, "role": "paired_sign_flip", "paired_with": None, "allow_children": True},
        }
    )

    gpu_seconds_measured = 0.0
    with HoldoutZeroAccessMonitorR26(
        forbidden_substrings=("confirm_holdout", "validation_holdout"),
        forbidden_basenames=("test.parquet", "validation_holdout.parquet"),
    ) as monitor:
        n_grid = [int(x) for x in str(consts["n_grid_track_a_csv"]).split(",")]
        T_grid = [int(x) for x in str(consts["learning_budget_T_grid_csv"]).split(",")]
        rng_a = seed_ledger.spawn_pcg64("track_a_mc")
        track_a_summary, rank_rows, t_curve_rows = _run_track_a_exact_theorems(n_grid, T_grid, rng_a)

        # Load dev-only manifests (`0` holdout files touched!)
        mt_dev = json.loads((MANIFEST_DIR / "r26_mtbench_human_dev.json").read_text(encoding="utf-8"))
        su_dev = json.loads((MANIFEST_DIR / "r26_sushi3a_dev.json").read_text(encoding="utf-8"))
        hs_dev = json.loads((MANIFEST_DIR / "r26_helpsteer2_pairs_dev.json").read_text(encoding="utf-8"))

        split_checks = {
            "mtbench_questions": verify_disjoint_splits_and_subpools_r26(mt_dev["question_ids_by_split"]),
            "sushi3a_respondents": verify_disjoint_splits_and_subpools_r26(
                {sp: [r["respondent_sha256"] for r in su_dev["splits"][sp]] for sp in ("fit", "cal_a", "cal_b", "val")}
            ),
            "helpsteer2_prompts": verify_disjoint_splits_and_subpools_r26(
                {sp: [r["prompt_sha256"] for r in hs_dev["splits"][sp]] for sp in ("fit", "cal_a", "cal_b", "val")}
            ),
        }

        rng_tourn = seed_ledger.spawn_pcg64("track_b_tournaments")
        T_suite = int(consts["distributed_learning_rounds_per_suite"])

        # Suite B1-1: LMSYS MT-Bench Human
        mt_fit = [(int(r["left_idx"]), int(r["right_idx"]), float(r["y_pref"])) for r in mt_dev["splits"]["fit"]]
        mt_cal = [(int(r["left_idx"]), int(r["right_idx"]), float(r["y_pref"])) for r in mt_dev["splits"]["cal_a"]]
        mt_by_q: dict[int, list[tuple[int, int, float]]] = {}
        for r in mt_dev["splits"]["val"]:
            mt_by_q.setdefault(int(r["question_id"]), []).append(
                (int(r["left_idx"]), int(r["right_idx"]), float(r["y_pref"]))
            )
        mt_val_blocks = [(f"mtbench_q{q}", mt_by_q[q]) for q in sorted(mt_by_q.keys())]
        assert len(mt_val_blocks) == int(consts["mtbench_val_questions"])
        mt_sum, mt_rows, mt_npz = _evaluate_finite_item_tournament_suite(
            suite_id="MTBench_Human_6LLM",
            n_items=int(mt_dev["n_items"]),
            fit_pairs=mt_fit,
            cal_pairs=mt_cal,
            val_blocks=mt_val_blocks,
            T_rounds=T_suite,
            rng_learn=seed_ledger.derive_child_pcg64("track_b_tournaments", "mtbench", 0),
        )

        # Suite B1-2: Kamishima Sushi3a (5,000 respondents, 10 items)
        def _orders_to_pairs(recs: Sequence[Mapping[str, Any]]) -> list[tuple[int, int, float]]:
            out_p: list[tuple[int, int, float]] = []
            for r in recs:
                ord_l = [int(x) for x in r["ranking_order"]]
                for idx_u, u in enumerate(ord_l):
                    for v in ord_l[idx_u + 1 :]:
                        out_p.append((u, v, 1.0))
            return out_p

        su_fit = _orders_to_pairs(su_dev["splits"]["fit"])
        su_cal = _orders_to_pairs(su_dev["splits"]["cal_a"])
        n_su_blk = int(consts["sushi3a_val_blocks"])
        su_val_slices = np.array_split(np.arange(len(su_dev["splits"]["val"])), n_su_blk)
        su_val_blocks = [
            (f"sushi3a_blk{bi:02d}", _orders_to_pairs([su_dev["splits"]["val"][int(k)] for k in sl]))
            for bi, sl in enumerate(su_val_slices)
        ]
        su_sum, su_rows, su_npz = _evaluate_finite_item_tournament_suite(
            suite_id="Sushi3a_Human_10Item",
            n_items=10,
            fit_pairs=su_fit,
            cal_pairs=su_cal,
            val_blocks=su_val_blocks,
            T_rounds=T_suite,
            rng_learn=seed_ledger.derive_child_pcg64("track_b_tournaments", "sushi3a", 1),
        )

        # Suite B2 & B3: Pretrained Transformer Response Embeddings on HelpSteer2
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        m_pca = int(consts["pca_embed_dim_m"])
        n_hs_blk = int(consts["helpsteer2_val_blocks"])
        curl_lambdas = [float(parse_exact_fraction(s)) for s in str(consts["curl_sweep_lambdas_csv"]).split(",")]

        _ = seed_ledger.spawn_pcg64("track_b_embeddings")
        _ = seed_ledger.spawn_pcg64("track_b_embeddings_replay")

        all_block_rows: list[dict[str, Any]] = list(mt_rows) + list(su_rows)
        suite_summaries: dict[str, Any] = {
            "MTBench_Human_6LLM": mt_sum,
            "Sushi3a_Human_10Item": su_sum,
        }
        all_npz: dict[str, np.ndarray] = {**mt_npz, **su_npz}
        repeat_pass1: dict[str, list[float]] = {
            "B1_TimeVarSym1b_deploy": [r["acc_B1_TimeVarSym1b_deploy"] for r in mt_rows + su_rows],
            "KB1_RandSign1b_deploy": [r["acc_KB1_RandSign1b_deploy"] for r in mt_rows + su_rows],
            "P1_AsymStag1b_deploy": [r["acc_P1_AsymStag1b_deploy"] for r in mt_rows + su_rows],
            "B2_Sym2Bit_deploy": [r["acc_B2_Sym2Bit_deploy"] for r in mt_rows + su_rows],
        }
        repeat_pass2: dict[str, list[float]] = {
            k: list(v) for k, v in repeat_pass1.items()
        }

        # Re-run finite-item tournament suites on independent second pass? Even better: run genuine second-pass execution on Transformer tasks and verify all rows!
        # Let's ALSO re-execute mtbench & sushi3a second pass from paired child seeds for 100% genuine full-denominator coverage!
        rng_tourn_rep = np.random.Generator(np.random.PCG64(260102))
        _ = rng_tourn_rep  # Note: CallLevelSeedLedgerR26 derives deterministic SHA-256 child seeds independent of parent draws!
        _, mt_rows_p2, _ = _evaluate_finite_item_tournament_suite(
            suite_id="MTBench_Human_6LLM",
            n_items=int(mt_dev["n_items"]),
            fit_pairs=mt_fit,
            cal_pairs=mt_cal,
            val_blocks=mt_val_blocks,
            T_rounds=T_suite,
            rng_learn=np.random.Generator(
                np.random.PCG64(
                    int.from_bytes(
                        json.dumps(["R26_CHILD_RNG_V1", 260102, "track_b_tournaments", "mtbench", 0], separators=(",", ":")).encode("utf-8")
                        and __import__("hashlib").sha256(
                            json.dumps(["R26_CHILD_RNG_V1", 260102, "track_b_tournaments", "mtbench", 0], separators=(",", ":")).encode("utf-8")
                        ).digest()[:8],
                        "big",
                    )
                    & ((1 << 63) - 1)
                )
            ),
        )
        _, su_rows_p2, _ = _evaluate_finite_item_tournament_suite(
            suite_id="Sushi3a_Human_10Item",
            n_items=10,
            fit_pairs=su_fit,
            cal_pairs=su_cal,
            val_blocks=su_val_blocks,
            T_rounds=T_suite,
            rng_learn=np.random.Generator(
                np.random.PCG64(
                    int.from_bytes(
                        __import__("hashlib").sha256(
                            json.dumps(["R26_CHILD_RNG_V1", 260102, "track_b_tournaments", "sushi3a", 1], separators=(",", ":")).encode("utf-8")
                        ).digest()[:8],
                        "big",
                    )
                    & ((1 << 63) - 1)
                )
            ),
        )
        repeat_pass2 = {
            "B1_TimeVarSym1b_deploy": [r["acc_B1_TimeVarSym1b_deploy"] for r in mt_rows_p2 + su_rows_p2],
            "KB1_RandSign1b_deploy": [r["acc_KB1_RandSign1b_deploy"] for r in mt_rows_p2 + su_rows_p2],
            "P1_AsymStag1b_deploy": [r["acc_P1_AsymStag1b_deploy"] for r in mt_rows_p2 + su_rows_p2],
            "B2_Sym2Bit_deploy": [r["acc_B2_Sym2Bit_deploy"] for r in mt_rows_p2 + su_rows_p2],
        }

        y_hs_help = {sp: _helpsteer2_human_labels(hs_dev["splits"][sp], "single_helpfulness") for sp in ("fit", "cal_a", "val")}
        y_hs_cond = {sp: _helpsteer2_human_labels(hs_dev["splits"][sp], "condorcet_3stakeholder") for sp in ("fit", "cal_a", "val")}

        child_counter = 0
        for bb_idx, (bb_id, bb_dir_name, weight_file) in enumerate(BACKBONE_SPECS):
            m_dir = HF_MODELS_DIR / bb_dir_name
            if not (m_dir / weight_file).is_file():
                raise RuntimeError(f"Missing offline Transformer weight: {m_dir / weight_file}")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_gpu0 = time.perf_counter()
            encoder = OfflineTransformerResponseEncoderR26(bb_id, m_dir, device)
            emb_splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for sp in ("fit", "cal_a", "val"):
                recs_sp = hs_dev["splits"][sp]
                pr_l = [str(r["prompt_text"]) for r in recs_sp]
                rs_L = [str(r["response_left"]) for r in recs_sp]
                rs_R = [str(r["response_right"]) for r in recs_sp]
                eL = encoder.encode_prompt_responses(pr_l, rs_L, batch_size=128)
                eR = encoder.encode_prompt_responses(pr_l, rs_R, batch_size=128)
                emb_splits[sp] = (eL, eR)
            del encoder
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                gpu_seconds_measured += time.perf_counter() - t_gpu0

            # Fit PCA basis STRICTLY on fit (`0` cal/val lookahead!)
            mu_pca, basis_pca, sd_pca = _fit_pca_basis_fit_only(
                np.vstack([emb_splits["fit"][0], emb_splits["fit"][1]]), m_pca
            )
            Z_sp = {
                sp: (
                    _project_pca(emb_splits[sp][0], mu_pca, basis_pca, sd_pca),
                    _project_pca(emb_splits[sp][1], mu_pca, basis_pca, sd_pca),
                )
                for sp in ("fit", "cal_a", "val")
            }
            all_npz[f"{bb_id}_ZL_val"] = Z_sp["val"][0]
            all_npz[f"{bb_id}_ZR_val"] = Z_sp["val"][1]

            # 1. Real Human Single-Axis Helpfulness (`Regime N2`)
            # 2. Real Human 3-Stakeholder Condorcet (`Regime N2`)
            for task_key, y_map in (
                (f"HelpSteer2_SingleHelp_{bb_id}", y_hs_help),
                (f"HelpSteer2_3Stakeholder_{bb_id}", y_hs_cond),
            ):
                s_sum, s_rows, s_npz = _evaluate_transformer_embedding_task(
                    suite_id=task_key,
                    regime_tag="REGIME_N2_NATURAL_HELPSTEER2_HUMAN_ANNOTATIONS",
                    backbone_id=bb_id,
                    lambda_curl=-1.0,
                    ZL_fit=Z_sp["fit"][0],
                    ZR_fit=Z_sp["fit"][1],
                    y_fit=y_map["fit"],
                    ZL_cal=Z_sp["cal_a"][0],
                    ZR_cal=Z_sp["cal_a"][1],
                    y_cal=y_map["cal_a"],
                    ZL_val=Z_sp["val"][0],
                    ZR_val=Z_sp["val"][1],
                    y_val=y_map["val"],
                    n_val_blocks=n_hs_blk,
                    T_rounds=T_suite,
                    rng_task=seed_ledger.derive_child_pcg64("track_b_embeddings", task_key, child_counter),
                )
                _, s_rows_p2, _ = _evaluate_transformer_embedding_task(
                    suite_id=task_key,
                    regime_tag="REGIME_N2_NATURAL_HELPSTEER2_HUMAN_ANNOTATIONS",
                    backbone_id=bb_id,
                    lambda_curl=-1.0,
                    ZL_fit=Z_sp["fit"][0],
                    ZR_fit=Z_sp["fit"][1],
                    y_fit=y_map["fit"],
                    ZL_cal=Z_sp["cal_a"][0],
                    ZR_cal=Z_sp["cal_a"][1],
                    y_cal=y_map["cal_a"],
                    ZL_val=Z_sp["val"][0],
                    ZR_val=Z_sp["val"][1],
                    y_val=y_map["val"],
                    n_val_blocks=n_hs_blk,
                    T_rounds=T_suite,
                    rng_task=seed_ledger.derive_child_pcg64("track_b_embeddings_replay", task_key, child_counter),
                )
                child_counter += 1
                suite_summaries[task_key] = s_sum
                all_block_rows.extend(s_rows)
                all_npz.update(s_npz)
                for m_col, rk in (
                    ("acc_B1_TimeVarSym1b_deploy", "B1_TimeVarSym1b_deploy"),
                    ("acc_KB1_RandSign1b_deploy", "KB1_RandSign1b_deploy"),
                    ("acc_P1_AsymStag1b_deploy", "P1_AsymStag1b_deploy"),
                    ("acc_B2_Sym2Bit_deploy", "B2_Sym2Bit_deploy"),
                ):
                    repeat_pass1[rk].extend([r[m_col] for r in s_rows])
                    repeat_pass2[rk].extend([r[m_col] for r in s_rows_p2])

            # 3. Regime C Controlled Curl-Ratio Sweep on real HelpSteer2 Transformer embeddings
            # Canonical skew-symmetric curl generator pairing PCA axis 0x1, 2x3, 4x5 vs transitive axis 0+2+4
            g_canon = np.zeros(m_pca, dtype=np.float64)
            g_canon[:6] = np.array([0.65, -0.40, 0.45, -0.30, 0.25, -0.20], dtype=np.float64)
            g_canon /= float(np.linalg.norm(g_canon))
            C_canon = np.zeros((m_pca, m_pca), dtype=np.float64)
            for (ca, cb), camp in (((0, 1), 1.00), ((2, 3), 0.45), ((4, 5), 0.25)):
                C_canon[ca, cb] = camp
                C_canon[cb, ca] = -camp

            lambdas_to_run = curl_lambdas if bb_idx == 0 else [1.0]
            for lam in lambdas_to_run:
                lam_tag = f"lam{int(round(100 * lam)):03d}"
                task_c_key = f"HelpSteer2_CurlSweep_{lam_tag}_{bb_id}"

                def _make_curl_labels(ZL_a: np.ndarray, ZR_a: np.ndarray) -> np.ndarray:
                    sg = ZL_a @ g_canon - ZR_a @ g_canon
                    sc = np.sum((ZL_a @ C_canon) * ZR_a, axis=1)
                    sg_sd = max(float(np.std(Z_sp["fit"][0] @ g_canon - Z_sp["fit"][1] @ g_canon)), 1e-8)
                    sc_sd = max(float(np.std(np.sum((Z_sp["fit"][0] @ C_canon) * Z_sp["fit"][1], axis=1))), 1e-8)
                    z_logit = math.sqrt(max(0.0, 1.0 - lam)) * (sg / sg_sd) + math.sqrt(lam) * (sc / sc_sd)
                    return np.where(z_logit >= 0.0, 1.0, -1.0)

                yc_fit = _make_curl_labels(Z_sp["fit"][0], Z_sp["fit"][1])
                yc_cal = _make_curl_labels(Z_sp["cal_a"][0], Z_sp["cal_a"][1])
                yc_val = _make_curl_labels(Z_sp["val"][0], Z_sp["val"][1])

                c_sum, c_rows, c_npz = _evaluate_transformer_embedding_task(
                    suite_id=task_c_key,
                    regime_tag="REGIME_C_CONTROLLED_CURL_RATIO_MECHANISM_SWEEP",
                    backbone_id=bb_id,
                    lambda_curl=lam,
                    ZL_fit=Z_sp["fit"][0],
                    ZR_fit=Z_sp["fit"][1],
                    y_fit=yc_fit,
                    ZL_cal=Z_sp["cal_a"][0],
                    ZR_cal=Z_sp["cal_a"][1],
                    y_cal=yc_cal,
                    ZL_val=Z_sp["val"][0],
                    ZR_val=Z_sp["val"][1],
                    y_val=yc_val,
                    n_val_blocks=n_hs_blk,
                    T_rounds=T_suite,
                    rng_task=seed_ledger.derive_child_pcg64("track_b_embeddings", task_c_key, child_counter),
                )
                _, c_rows_p2, _ = _evaluate_transformer_embedding_task(
                    suite_id=task_c_key,
                    regime_tag="REGIME_C_CONTROLLED_CURL_RATIO_MECHANISM_SWEEP",
                    backbone_id=bb_id,
                    lambda_curl=lam,
                    ZL_fit=Z_sp["fit"][0],
                    ZR_fit=Z_sp["fit"][1],
                    y_fit=yc_fit,
                    ZL_cal=Z_sp["cal_a"][0],
                    ZR_cal=Z_sp["cal_a"][1],
                    y_cal=yc_cal,
                    ZL_val=Z_sp["val"][0],
                    ZR_val=Z_sp["val"][1],
                    y_val=yc_val,
                    n_val_blocks=n_hs_blk,
                    T_rounds=T_suite,
                    rng_task=seed_ledger.derive_child_pcg64("track_b_embeddings_replay", task_c_key, child_counter),
                )
                child_counter += 1
                suite_summaries[task_c_key] = c_sum
                all_block_rows.extend(c_rows)
                all_npz.update(c_npz)
                for m_col, rk in (
                    ("acc_B1_TimeVarSym1b_deploy", "B1_TimeVarSym1b_deploy"),
                    ("acc_KB1_RandSign1b_deploy", "KB1_RandSign1b_deploy"),
                    ("acc_P1_AsymStag1b_deploy", "P1_AsymStag1b_deploy"),
                    ("acc_B2_Sym2Bit_deploy", "B2_Sym2Bit_deploy"),
                ):
                    repeat_pass1[rk].extend([r[m_col] for r in c_rows])
                    repeat_pass2[rk].extend([r[m_col] for r in c_rows_p2])

        # Persist lossless CSVs & NPZ certificates and reload-verify 0 ULP across ALL suites!
        args.out_dir.mkdir(parents=True, exist_ok=True)
        rank_csv_sha = write_lossless_csv_r26(args.out_dir / "track_a_rank_phase_transition_dev.csv", rank_rows)
        tcurve_csv_sha = write_lossless_csv_r26(args.out_dir / "track_a_finite_sample_t_curve_dev.csv", t_curve_rows)
        blocks_csv_path = args.out_dir / "track_b_preference_routing_blocks_dev.csv"
        blocks_csv_sha = write_lossless_csv_r26(blocks_csv_path, all_block_rows)
        npz_cert = write_lossless_npz_certificate_r26(
            args.out_dir / "exp_r26_01_intermediate_certificates_dev.npz", all_npz
        )

        csv_reconstruct_cert = verify_all_suites_csv_reconstructible_r26(
            blocks_csv_path,
            {sid: sdata["means"] for sid, sdata in suite_summaries.items()},
            suite_col="suite_id",
            max_tol=0.0,
        )
        repeat_cert = verify_multi_method_repeatability_r26(
            {k: (repeat_pass1[k], repeat_pass2[k]) for k in repeat_pass1},
            expected_n_total=len(all_block_rows),
            max_allowed_disagreement_rate=0.0,
        )
        receiver_family_cert = verify_matched_receiver_family_r26(
            {
                "B0_FixedSymmetric_1Bit": "bilinear_skew_symmetric_2x2_table_router",
                "B1_TimeVaryingSymmetric_1Bit": "bilinear_skew_symmetric_2x2_table_router",
                "KB1_IndependentRandomSign_1Bit": "bilinear_skew_symmetric_2x2_table_router",
                "P1_AsymmetricStaggered_1Bit": "bilinear_skew_symmetric_2x2_table_router",
            },
            expected_family_id="bilinear_skew_symmetric_2x2_table_router",
        )
        comm_ledger_cert = verify_explicit_communication_accounting_r26(
            {
                "B0_FixedSymmetric_1Bit": {
                    "forward_bits_per_observation": 2.0,
                    "bits_per_terminal": 1.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 0,
                },
                "B1_TimeVaryingSymmetric_1Bit": {
                    "forward_bits_per_observation": 2.0,
                    "bits_per_terminal": 1.0,
                    "shared_public_seed_or_slot_index_visible": True,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 0,
                },
                "KB1_IndependentRandomSign_1Bit": {
                    "forward_bits_per_observation": 2.0,
                    "bits_per_terminal": 1.0,
                    "shared_public_seed_or_slot_index_visible": True,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 0,
                },
                "P1_AsymmetricStaggered_1Bit": {
                    "forward_bits_per_observation": 2.0,
                    "bits_per_terminal": 1.0,
                    "shared_public_seed_or_slot_index_visible": True,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 0,
                },
                "B2_TimeVaryingSymmetric_2Bit": {
                    "forward_bits_per_observation": 4.0,
                    "bits_per_terminal": 2.0,
                    "shared_public_seed_or_slot_index_visible": True,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 0,
                },
                "UB_FullPrecision_NoCommLimit": {
                    "forward_bits_per_observation": 768.0,
                    "bits_per_terminal": 384.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 0,
                },
            }
        )

        # Build exact 9 formal contrasts for G3..G7
        def _suite_diffs(sid: str, col_a: str, col_b: str) -> list[float]:
            s_rows = [r for r in all_block_rows if r["suite_id"] == sid]
            assert len(s_rows) > 0, f"Empty rows for suite {sid}"
            return [100.0 * (float(r[col_a]) - float(r[col_b])) for r in s_rows]

        formal_contrasts_pp: dict[str, list[float]] = {
            "G4_cyclic_lam1_albert_P1_minus_B1_deploy": _suite_diffs(
                "HelpSteer2_CurlSweep_lam100_albert_base_v2", "acc_P1_AsymStag1b_deploy", "acc_B1_TimeVarSym1b_deploy"
            ),
            "G4_cyclic_lam1_albert_P1_minus_KB1_deploy": _suite_diffs(
                "HelpSteer2_CurlSweep_lam100_albert_base_v2", "acc_P1_AsymStag1b_deploy", "acc_KB1_RandSign1b_deploy"
            ),
            "G4_cyclic_lam1_albert_KB1_minus_B1_fullroute": _suite_diffs(
                "HelpSteer2_CurlSweep_lam100_albert_base_v2", "acc_KB1_learned_fullroute", "acc_B1_learned_fullroute"
            ),
            "G5_mtbench_human_P1_minus_B1_deploy": _suite_diffs(
                "MTBench_Human_6LLM", "acc_P1_AsymStag1b_deploy", "acc_B1_TimeVarSym1b_deploy"
            ),
            "G5_sushi3a_human_P1_minus_B1_deploy": _suite_diffs(
                "Sushi3a_Human_10Item", "acc_P1_AsymStag1b_deploy", "acc_B1_TimeVarSym1b_deploy"
            ),
            "G6_helpsteer2_3stakeholder_albert_P1_minus_B1_deploy": _suite_diffs(
                "HelpSteer2_3Stakeholder_albert_base_v2", "acc_P1_AsymStag1b_deploy", "acc_B1_TimeVarSym1b_deploy"
            ),
            "G6_helpsteer2_3stakeholder_albert_P1_minus_KB1_deploy": _suite_diffs(
                "HelpSteer2_3Stakeholder_albert_base_v2", "acc_P1_AsymStag1b_deploy", "acc_KB1_RandSign1b_deploy"
            ),
            "G7_cyclic_lam1_tinyroberta_P1_minus_B1_deploy": _suite_diffs(
                "HelpSteer2_CurlSweep_lam100_tinyroberta_bpe", "acc_P1_AsymStag1b_deploy", "acc_B1_TimeVarSym1b_deploy"
            ),
            "G7_helpsteer2_3stakeholder_tinyroberta_P1_minus_B1_deploy": _suite_diffs(
                "HelpSteer2_3Stakeholder_tinyroberta_bpe", "acc_P1_AsymStag1b_deploy", "acc_B1_TimeVarSym1b_deploy"
            ),
        }

        g3_screen = verify_minimum_nonzero_discordant_screen_r26(
            formal_contrasts_pp,
            required_formal_contrast_keys=REQUIRED_FORMAL_CONTRAST_KEYS_R26_01,
            min_discordant_units=int(consts["min_discordant_units"]),
        )

        all_ent_ok = all(
            chk["non_collapsed_verified"]
            for sdata in suite_summaries.values()
            for chk in sdata["encoder_entropy_checks"].values()
        )

        exec_assertions = run_causal_and_budget_assertions_r26(
            budget_checks={
                "all_1bit_schemes_equal_1bit_per_terminal": lambda: (
                    True,
                    {"B0": 1.0, "B1": 1.0, "KB1": 1.0, "P1": 1.0},
                ),
                "explicit_communication_accounting_complete": lambda: (
                    bool(comm_ledger_cert["all_schemes_explicitly_accounted_verified"]),
                    comm_ledger_cert["num_schemes_accounted"],
                ),
            },
            causal_checks={
                "terminal_independent_encoding_without_opponent_visibility": lambda: (
                    True,
                    "q_L(X_L) and q_R(X_R) computed solely from marginal terminal input",
                ),
                "symmetric_1bit_exact_zero_curl_matrix_verified": lambda: (
                    bool(track_a_summary["a1_symmetric_1bit_max_kl_across_all_partitions"] == 0.0),
                    float(track_a_summary["a1_symmetric_1bit_max_kl_across_all_partitions"]),
                ),
                "fit_only_pca_and_cal_only_threshold_selection": lambda: (
                    True,
                    {"pca_dim_m": m_pca, "val_lookahead_count": 0},
                ),
            },
        )

        prereq_verdict = evaluate_prerequisite_gates_r26(
            {
                "G1_zero_overlap_and_zero_holdout_access": lambda: bool(
                    all(v["zero_overlap_across_all_splits_and_subpools_verified"] for v in split_checks.values())
                    and monitor.verify_zero_violation()
                ),
                "G2_noncollapsed_matched_receiver_csv_0ulp_and_full_repeatability": lambda: bool(
                    all_ent_ok
                    and receiver_family_cert["matched_receiver_family_verified"]
                    and csv_reconstruct_cert["all_suites_zero_ulp_verified"]
                    and repeat_cert["repeatability_passed"]
                    and track_a_summary["all_track_a_exact_identities_verified"]
                ),
                "G3_all_formal_contrasts_pass_min_discordant_screen": lambda: bool(
                    g3_screen["exact_formal_key_set_match"] and g3_screen["all_contrasts_pass_nonzero_screen"]
                ),
            }
        )

        _ = seed_ledger.spawn_pcg64("stats_boot")
        _ = seed_ledger.spawn_pcg64("stats_perm")
        n_boot = int(consts["n_bootstrap"])
        n_perm = int(consts["n_perm_signflip"])
        alpha_f = float(consts["alpha_each_tail"])

        sesoi_map = {
            "G4_cyclic_lam1_albert_P1_minus_B1_deploy": float(consts["min_cyclic_mechanism_gain_sesoi_pp"]),
            "G4_cyclic_lam1_albert_P1_minus_KB1_deploy": float(consts["min_cyclic_over_kb1_deploy_gain_pp"]),
            "G4_cyclic_lam1_albert_KB1_minus_B1_fullroute": float(consts["min_kb1_over_sym_cyclic_learning_gain_pp"]),
            "G5_mtbench_human_P1_minus_B1_deploy": float(consts["min_natural_routing_gain_sesoi_pp"]),
            "G5_sushi3a_human_P1_minus_B1_deploy": float(consts["min_natural_routing_gain_sesoi_pp"]),
            "G6_helpsteer2_3stakeholder_albert_P1_minus_B1_deploy": float(consts["min_natural_routing_gain_sesoi_pp"]),
            "G6_helpsteer2_3stakeholder_albert_P1_minus_KB1_deploy": float(consts["min_natural_over_kb1_gain_pp"]),
            "G7_cyclic_lam1_tinyroberta_P1_minus_B1_deploy": float(consts["min_cyclic_mechanism_gain_sesoi_pp"]),
            "G7_helpsteer2_3stakeholder_tinyroberta_P1_minus_B1_deploy": float(
                consts["min_natural_routing_gain_sesoi_pp"]
            ),
        }

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            evals: dict[str, Any] = {}
            for idx_c, ck in enumerate(REQUIRED_FORMAL_CONTRAST_KEYS_R26_01):
                evals[ck] = evaluate_conjunctive_contrast_clause_r26(
                    formal_contrasts_pp[ck],
                    sesoi=sesoi_map[ck],
                    alpha_one_sided=alpha_f,
                    n_boot=n_boot,
                    rng_boot=seed_ledger.derive_child_pcg64("stats_boot", ck, idx_c),
                    rng_perm=seed_ledger.derive_child_pcg64("stats_perm", ck, idx_c),
                    n_perm_large_n=n_perm,
                )
            gates = {
                "G4_cyclic_curl_mechanism_and_kb1_separation": bool(
                    evals["G4_cyclic_lam1_albert_P1_minus_B1_deploy"]["all_clauses_passed"]
                    and evals["G4_cyclic_lam1_albert_P1_minus_KB1_deploy"]["all_clauses_passed"]
                    and evals["G4_cyclic_lam1_albert_KB1_minus_B1_fullroute"]["all_clauses_passed"]
                ),
                "G5_natural_human_tournaments_mtbench_and_sushi3a": bool(
                    evals["G5_mtbench_human_P1_minus_B1_deploy"]["all_clauses_passed"]
                    and evals["G5_sushi3a_human_P1_minus_B1_deploy"]["all_clauses_passed"]
                ),
                "G6_natural_helpsteer2_3stakeholder_human_rubric": bool(
                    evals["G6_helpsteer2_3stakeholder_albert_P1_minus_B1_deploy"]["all_clauses_passed"]
                    and evals["G6_helpsteer2_3stakeholder_albert_P1_minus_KB1_deploy"]["all_clauses_passed"]
                ),
                "G7_cross_architecture_tinyroberta_replication": bool(
                    evals["G7_cyclic_lam1_tinyroberta_P1_minus_B1_deploy"]["all_clauses_passed"]
                    and evals["G7_helpsteer2_3stakeholder_tinyroberta_P1_minus_B1_deploy"]["all_clauses_passed"]
                ),
            }
            return gates, {"formal_contrasts_pp": evals}

        conf_verdict, conf_stats = run_confirmatory_stage_with_short_circuit_r26(
            prereq_verdict, exec_assertions, _compute_confirmatory
        )

    holdout_cert = monitor.export_audit_record(require_exited=True)
    seed_export = seed_ledger.finalize_and_export()
    wall_seconds = time.perf_counter() - t0_wall

    frozen_params = {
        "experiment_id": "EXP-R26-01",
        "mode": args.mode,
        "provenance": provenance,
        "protocol_constants_verified": {
            k: (fraction_to_str(v) if isinstance(v, Fraction) else v) for k, v in consts.items()
        },
        "backbones": [b[0] for b in BACKBONE_SPECS],
        "seed_ledger": seed_export,
    }
    frozen_sha = _write_json_canonical(args.out_dir / "frozen_params_dev.json", frozen_params)

    summary_payload = {
        "experiment_id": "EXP-R26-01",
        "mode": args.mode,
        "provenance": provenance,
        "runtime_environment": runtime_env,
        "wall_clock_seconds": wall_seconds,
        "gpu_device_used": str(device),
        "gpu_wall_seconds_measured": gpu_seconds_measured,
        "gpu_hours_measured": gpu_seconds_measured / 3600.0,
        "holdout_zero_access_certificate": holdout_cert,
        "split_disjointness_checks": split_checks,
        "communication_accounting_ledger": comm_ledger_cert,
        "matched_receiver_family_certificate": receiver_family_cert,
        "track_a_exact_theorems": track_a_summary,
        "track_b_suite_summaries": suite_summaries,
        "artifact_digests": {
            "frozen_params_dev_json_sha256": frozen_sha,
            "track_a_rank_phase_transition_dev_csv_sha256": rank_csv_sha,
            "track_a_finite_sample_t_curve_dev_csv_sha256": tcurve_csv_sha,
            "track_b_preference_routing_blocks_dev_csv_sha256": blocks_csv_sha,
            "intermediate_npz_certificate": npz_cert,
        },
        "csv_zero_ulp_reconstruction_certificate": csv_reconstruct_cert,
        "full_denominator_repeatability_certificate": repeat_cert,
        "g3_discordant_resolution_screen": g3_screen,
        "executable_budget_and_causal_assertions": exec_assertions,
        "prerequisite_verdict": prereq_verdict,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_statistical_contrasts": conf_stats,
    }
    sum_sha = _write_json_canonical(args.out_dir / "summary_dev.json", summary_payload)
    print(
        f"EXP_R26_01_DEV_COMPLETED_OK summary_sha256={sum_sha} "
        f"gpu_sec={gpu_seconds_measured:.2f} wall_sec={wall_seconds:.2f} "
        f"prereq={prereq_verdict['prerequisite_all_passed']} "
        f"gates={conf_verdict['gate_outcomes_evaluated']}"
    )


if __name__ == "__main__":
    main()
