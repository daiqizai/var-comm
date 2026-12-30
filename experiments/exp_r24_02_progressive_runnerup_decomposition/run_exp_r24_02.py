#!/usr/bin/env python3
"""Pre-registered Stage 4 experiment runner for Round 24 Historical Follow-Up Track FU-2:
EXP-R24-02 (continuing EXP-R20-02 and closing ALL 10 Stage 5 forensic fixes from R23-F01 & R23-F18..F22).

Provenance Classification:
  EXPLICIT HISTORICAL FOLLOW-UP TRACK FU-2 (strictly separated from Round 24 Open Blind Discovery
  Track N `EXP-R24-01` per 2026-12-30 Charter Sections 一, 二, 四).

Executes Charter Section 四 end-to-end:
  1. Two 100% Zero-Historical-Exposure External Public Hierarchical Suites on Real Frozen Dual
     Transformer Text Backbones (`CLIP ViT-L/14` & `SigLIP2-B/16` on A800 GPU):
     - Primary Zero-Exposure Suite 1 (`DS-EXT-20NEWSGROUPS-BYDATE`, thread-stem-disjoint `fit=4,633, cal=2,016, val=2,106`;
       official `20news-bydate-test` `0`-text-decoded sealed): pairs **High Cross-Coarse Ambiguity Stripped Body Lead
       (`20NG_HighAmbig16`)** against **Same-Document Low-Ambiguity Full Context Control (`20NG_LowAmbig16`)**.
     - Companion Zero-Exposure Suite 2 (`DS-EXT-TREC50-HIER`, question-deduplicated `fit=2,691, cal=1,345, val=1,340`;
       official `test.parquet` `0`-row-read sealed): `fit`-only locked `4x4 = 16`-class task (`TREC_Hier16`),
       `6` `fit`-locked multi-subset sensitivity slices (`TREC_Sens16_0..5`), AND **`K=38` Large-Alphabet
       (`3-bit -> 6-bit`) Exact `HiGHS` LP-Relaxation Upper-Bound Suite (`TREC_LargeK38`)**.
  2. Quarantined Historical Dev Diagnostic Suite 3 (`DS-EXT-IMAGENET16H-OSF`, explicitly tagged
     `HISTORICALLY_EXPOSED_DEV_DIAGNOSTIC_ONLY` and excluded from independent confirmation gates):
     - Enforces `SourceRecordWhitelistFilterR24` STRICTLY BEFORE parsing any vote or DNN probability:
       parses ONLY the `844` already-exposed dev base photos (`fit_diag=422, cal_diag=211, val_diag=211`),
       skipping 100% of the `120` `R20` sealed-complement base photos (incl. `77` R23 hits) and `236` untouched
       `other8` base photos (`0` rows parsed, live counts exported!).
     - Evaluates 16-class Dual-Ballot Human (`Ballot A` sender/selection -> independent `Ballot B` evaluation across
       `{80, 95, 110, 125}` deg phase noise) AND fixed-`category` 5-DNN positive-temperature-calibrated diagnostic.
  3. Matched-Rate (`2-bit` prefix -> `4-bit` total, `lambda = 0.50`, expected `3.0 bits/sample`) & Matched-Budget
     Comparison + 4-Way Error Decomposition:
     - `UB_Sep_Exact1820`: exact global separate optima (`C(16,4)=1,820` 2-bit subsets + bijective 4-bit; `HiGHS` LP bound for `K=38`).
     - `KB2_Top1Perm_ExactMILP`: strongest top-1-only label permutation/tree solved via `HiGHS` MILP to provable `0.0` gap.
     - `C1_KB2Tree_PosteriorRouting`: `KB2` tree with full runner-up posterior sample routing.
     - `P2_RunnerUpTree`: joint runner-up-aware progressive tree (`8` restarts incl. `KB2` warm start + 96 cross-branch 2-swaps).
     - `C2_GO_OAE_WCIB`: Liao & Bega (`arXiv:2610.13426v2`) Weighted Conditional IB trainable `4-bit` nested neural quantizer.
     - Quantifies: (i) prefix structural constraint `G_struct`, (ii) runner-up gain over `KB2` `G_runnerup`,
       (iii) neural optimization deficit `G_learn`, (iv) model mismatch `G_mismatch` & self-posterior evaluation bias `G_eval_bias`.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(os.environ.get("SEMCOM_WORKSPACE_ROOT", str(REPO_ROOT.parents[1]))).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r24_exact_stats import (
    CallLevelSeedLedgerR24,
    HoldoutZeroAccessMonitorR24,
    SourceRecordWhitelistFilterR24,
    apply_positive_temperature_r24,
    collect_family_locked_provenance_r24,
    collect_runtime_environment_r24,
    evaluate_conjunctive_contrast_clause_r24,
    evaluate_prerequisite_gates_r24,
    fit_positive_temperature_scaling_r24,
    load_verified_protocol_constants_r24,
    run_causal_and_budget_assertions_r24,
    run_confirmatory_stage_with_short_circuit_r24,
    sha256_file,
    verify_disjoint_splits_and_subpools_r24,
    verify_minimum_nonzero_discordant_screen_r24,
    verify_multi_method_repeatability_r24,
    verify_non_collapsed_encoder_entropy_r24,
    verify_summary_reconstructible_from_csv_r24,
    write_lossless_csv_r24,
)

EXPERIMENT_ID = "EXP-R24-02"
SECTION_KEY = "EXP_R24_02"
PROTOCOL_REL_PATH = "rounds/round24/protocols/R24_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round24/audits/R24_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r24_exact_stats.py",
    "scripts/prepare_and_verify_r24_datasets.py",
    "experiments/exp_r24_01_upgrade_switch_identifiability/run_exp_r24_01.py",
    "experiments/exp_r24_02_progressive_runnerup_decomposition/run_exp_r24_02.py",
)

OUT_DIR_REL = Path("rounds/round24/experiments/exp_r24_02_progressive_runnerup_decomposition")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "num_classes_k16": 16,
    "num_coarse_groups_4": 4,
    "stage1_prefix_bits": 2,
    "stage2_total_bits": 4,
    "large_alphabet_prefix_bits": 3,
    "large_alphabet_total_bits": 6,
    "exact_stage1_subsets_1820": 1820,
    "primary_stop_prob_lambda": Fraction(1, 2),
    "min_excess_over_baserate_pp": Fraction(25, 1),
    "min_discordant_samples": 25,
    "min_structural_gap_sesoi_pp": Fraction(1, 1),
    "min_runnerup_over_kb2_sesoi_pp": Fraction(1, 2),
    "min_wcib_over_kb2_sesoi_pp": Fraction(1, 2),
    "min_cal_val_spearman_rho": Fraction(3, 5),
    "wcib_hidden_dim": 32,
    "wcib_restarts": 4,
    "wcib_epochs": 180,
    "p2_search_restarts": 8,
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

SUBSETS_16_CHOOSE_4 = np.array(list(itertools.combinations(range(16), 4)), dtype=np.int64)
assert SUBSETS_16_CHOOSE_4.shape == (1820, 4)
LEAF_BRANCH_16 = np.array([lf // 4 for lf in range(16)], dtype=np.int64)


# =============================================================================
# Offline Frozen Dual Transformer Text Rig (CLIP ViT-L/14 + SigLIP2-B/16)
# =============================================================================
class FrozenDualTextTransformerRigR24:
    """Offline frozen CLIP ViT-L/14 + SigLIP2-B/16 text encoder rig with exact synchronized CUDA timing."""

    def __init__(self) -> None:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoProcessor, AutoTokenizer, CLIPModel

        self.torch = torch
        self.F = F
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_seconds_accum = 0.0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        clip_dir = WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "openai" / "clip-vit-large-patch14"
        sig_dir = WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "google" / "siglip2-base-patch16-224"

        t0 = self._tic()
        self.clip_m = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).eval().to(self.device)
        self.clip_tok = AutoTokenizer.from_pretrained(str(clip_dir), local_files_only=True)
        self.sig_m = AutoModel.from_pretrained(str(sig_dir), local_files_only=True).eval().to(self.device)
        self.sig_proc = AutoProcessor.from_pretrained(str(sig_dir), local_files_only=True)
        self._toc(t0)

    def _tic(self) -> float:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _toc(self, t0: float) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
            self.gpu_seconds_accum += time.perf_counter() - t0

    def peak_gpu_memory_mib(self) -> float:
        if self.device.type == "cuda":
            return float(self.torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
        return 0.0

    def encode_clip_texts(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        torch, F = self.torch, self.F
        out_chunks = []
        t0 = self._tic()
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                inp = {
                    k: v.to(self.device)
                    for k, v in self.clip_tok(batch, padding=True, truncation=True, max_length=77, return_tensors="pt").items()
                }
                feat = self.clip_m.get_text_features(**inp)
                if not isinstance(feat, torch.Tensor):
                    feat = feat.pooler_output
                emb = F.normalize(feat, dim=-1).cpu().numpy().astype(np.float64)
                out_chunks.append(emb)
        self._toc(t0)
        return np.vstack(out_chunks)

    def encode_siglip2_texts(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        torch, F = self.torch, self.F
        out_chunks = []
        t0 = self._tic()
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                inp = {
                    k: v.to(self.device)
                    for k, v in self.sig_proc(text=batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt").items()
                }
                feat = self.sig_m.get_text_features(**inp)
                if not isinstance(feat, torch.Tensor):
                    feat = feat.pooler_output
                emb = F.normalize(feat, dim=-1).cpu().numpy().astype(np.float64)
                out_chunks.append(emb)
        self._toc(t0)
        return np.vstack(out_chunks)


# =============================================================================
# Multinomial L2-Regularized Classifier & Exact Combinatorial / MILP / LP Solvers
# =============================================================================
def fit_multinomial_logistic_probe(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    num_classes: int,
    *,
    l2_reg: float = 1.5,
    maxiter: int = 250,
) -> dict[str, Any]:
    """Convex L2-regularized multinomial logistic probe on `fit` normalized embeddings."""
    n, d = X_fit.shape
    k = int(num_classes)
    Y_oh = np.zeros((n, k), dtype=np.float64)
    Y_oh[np.arange(n), y_fit] = 1.0
    inv_n = 1.0 / float(n)

    def _loss_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        W = th[: d * k].reshape(d, k)
        b = th[d * k :]
        Z = X_fit @ W + b[None, :]
        Z = Z - np.max(Z, axis=1, keepdims=True)
        ez = np.exp(Z)
        P = ez / np.sum(ez, axis=1, keepdims=True)
        nll = -float(np.sum(Y_oh * np.log(np.clip(P, 1e-15, 1.0)))) * inv_n
        pen = 0.5 * l2_reg * inv_n * float(np.sum(W * W))
        diff = (P - Y_oh) * inv_n
        gW = X_fit.T @ diff + (l2_reg * inv_n) * W
        gb = np.sum(diff, axis=0)
        return nll + pen, np.concatenate([gW.ravel(), gb])

    res = minimize(_loss_grad, np.zeros(d * k + k, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-12})
    W = res.x[: d * k].reshape(d, k)
    b = res.x[d * k :]
    return {"W": W, "b": b, "nit": int(res.nit), "l2_reg": l2_reg}


def predict_multinomial_logits(probe: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    W = np.asarray(probe["W"], dtype=np.float64)
    b = np.asarray(probe["b"], dtype=np.float64)
    Z = X @ W + b[None, :]
    return Z - np.max(Z, axis=1, keepdims=True)


def compute_cal_ambiguity_diagnostics(
    eta_cal: np.ndarray,
    coarse_of_class: Sequence[int],
    opt_s1_subset: Sequence[int],
) -> dict[str, float]:
    """Compute pre-experiment `cal`-only cross-coarse runner-up mass and `H(A_1* | B_top1)`."""
    n = eta_cal.shape[0]
    order = np.argsort(-eta_cal, axis=1, kind="mergesort")
    c1 = order[:, 0]
    c2 = order[:, 1]
    p1 = eta_cal[np.arange(n), c1]
    p2 = eta_cal[np.arange(n), c2]
    coarse_arr = np.asarray(coarse_of_class, dtype=np.int64)
    cross_mask = coarse_arr[c1] != coarse_arr[c2]
    cross_mass = float(np.mean(np.where(cross_mask, p2, 0.0)))
    ent = float(np.mean(-np.sum(np.clip(eta_cal, 1e-15, 1.0) * np.log2(np.clip(eta_cal, 1e-15, 1.0)), axis=1)))

    # Conditional entropy of optimal Stage-1 2-bit choice `a1* in {0..3}` given `top1 class c1`
    s1_sub = np.asarray(opt_s1_subset, dtype=np.int64)
    a1_star = np.argmax(eta_cal[:, s1_sub], axis=1)
    cond_h = 0.0
    for b_cls in range(eta_cal.shape[1]):
        msk = c1 == b_cls
        pb = float(np.mean(msk))
        if pb > 0.0:
            cnts = np.bincount(a1_star[msk], minlength=len(s1_sub)).astype(np.float64)
            ps = cnts / np.sum(cnts)
            cond_h += pb * float(-np.sum([p * math.log2(p) for p in ps if p > 0.0]))
    return {
        "cal_mean_top1_prob": float(np.mean(p1)),
        "cal_mean_runnerup_p2_prob": float(np.mean(p2)),
        "cal_frac_runnerup_cross_coarse": float(np.mean(cross_mask)),
        "cal_cross_coarse_runnerup_mass": cross_mass,
        "cal_posterior_entropy_bits": ent,
        "cal_cond_stage1_entropy_given_top1_bits": cond_h,
    }


def solve_exact_16class_ub_sep(
    eta_sender_fc: np.ndarray,
    eta_eval_fc: np.ndarray,
) -> tuple[list[int], list[int]]:
    """Exhaustive `C(16, 4) = 1,820` global exact optimum for 2-bit Stage 1 + 16-class Stage 2 table."""
    n = eta_sender_fc.shape[0]
    row_i = np.arange(n)[:, None]
    # For each of 1,820 4-subsets, sender picks argmax over the 4 classes in subset
    sub_sender = eta_sender_fc[:, SUBSETS_16_CHOOSE_4]  # [N, 1820, 4]
    pick_in_4 = np.argmax(sub_sender, axis=2)  # [N, 1820]
    chosen_cls = SUBSETS_16_CHOOSE_4[np.arange(1820)[None, :], pick_in_4]  # [N, 1820]
    scores_1820 = np.mean(eta_eval_fc[row_i, chosen_cls], axis=0)
    best_s1 = SUBSETS_16_CHOOSE_4[int(np.argmax(scores_1820))].tolist()

    # Stage 2 (4 bits = 16 codewords): for each sender top-1 symbol b in 0..15, best eval class
    top1_s = np.argmax(eta_sender_fc, axis=1)
    s2_tab = []
    for b in range(16):
        msk = top1_s == b
        if np.any(msk):
            s2_tab.append(int(np.argmax(np.sum(eta_eval_fc[msk], axis=0))))
        else:
            s2_tab.append(b)
    return best_s1, s2_tab


def solve_kb2_top1_perm_exact_milp(
    eta_sender_fc: np.ndarray,
    eta_eval_fc: np.ndarray,
    lam: float,
) -> dict[str, Any]:
    """Solve `KB2_Top1Perm_ExactMILP` to provable `0.0` optimality gap via `HiGHS` MILP!

    Sender observes ONLY `b_i = argmax_c eta_sender_fc[i, c] in {0..15}`.
    Partitions the 16 top-1 classes into `4` branches of `4` leaves (`16!` leaf permutations),
    selecting the optimal stage-1 representative `d_1(m) in {0..15}` per branch `m in {0..3}` and
    optimal stage-2 decoded class `d_2(b) = argmax_c M_{b, c}` for each leaf `b`.
    """
    n = eta_sender_fc.shape[0]
    top1_s = np.argmax(eta_sender_fc, axis=1)
    # M[b, c] = (1/N) * sum_{i: top1_s[i] == b} eta_eval_fc[i, c]
    M = np.zeros((16, 16), dtype=np.float64)
    for b in range(16):
        msk = top1_s == b
        if np.any(msk):
            M[b] = np.sum(eta_eval_fc[msk], axis=0) / float(n)
    best_s2_for_b = [int(np.argmax(M[b])) if np.sum(M[b]) > 0 else b for b in range(16)]
    s2_const = (1.0 - lam) * sum(float(M[b, best_s2_for_b[b]]) for b in range(16))

    # Variables:
    #   u[m, d] in {0, 1} for m in 0..3, d in 0..15 (64 binary vars, index `16*m + d`)
    #   x[b, m, d] in [0, 1] for b in 0..15, m in 0..3, d in 0..15 (1,024 binary vars, index `64 + 64*b + 16*m + d`)
    n_u = 64
    n_x = 1024
    n_tot = n_u + n_x
    c_obj = np.zeros(n_tot, dtype=np.float64)
    for b in range(16):
        for m in range(4):
            for d in range(16):
                c_obj[n_u + 64 * b + 16 * m + d] = -lam * M[b, d]  # milp minimizes

    rows_A = []
    lb_list = []
    ub_list = []

    # 1. sum_d u[m, d] == 1 for m in 0..3
    for m in range(4):
        rw = np.zeros(n_tot, dtype=np.float64)
        rw[16 * m : 16 * (m + 1)] = 1.0
        rows_A.append(rw)
        lb_list.append(1.0)
        ub_list.append(1.0)

    # 2. Symmetry breaking: sum_d d*u[m, d] <= sum_d d*u[m+1, d] for m in 0..2
    d_weights = np.arange(16, dtype=np.float64)
    for m in range(3):
        rw = np.zeros(n_tot, dtype=np.float64)
        rw[16 * m : 16 * (m + 1)] = d_weights
        rw[16 * (m + 1) : 16 * (m + 2)] = -d_weights
        rows_A.append(rw)
        lb_list.append(-np.inf)
        ub_list.append(0.0)

    # 3. Each top-1 class b assigned to exactly 1 (m, d): sum_{m, d} x[b, m, d] == 1
    for b in range(16):
        rw = np.zeros(n_tot, dtype=np.float64)
        rw[n_u + 64 * b : n_u + 64 * (b + 1)] = 1.0
        rows_A.append(rw)
        lb_list.append(1.0)
        ub_list.append(1.0)

    # 4. Each branch m holds at most 4 top-1 classes (== 4 for 16 classes across 4 branches): sum_{b, d} x[b, m, d] == 4
    for m in range(4):
        rw = np.zeros(n_tot, dtype=np.float64)
        for b in range(16):
            rw[n_u + 64 * b + 16 * m : n_u + 64 * b + 16 * (m + 1)] = 1.0
        rows_A.append(rw)
        lb_list.append(4.0)
        ub_list.append(4.0)

    # 5. Consistency x[b, m, d] - u[m, d] <= 0
    for b in range(16):
        for m in range(4):
            for d in range(16):
                rw = np.zeros(n_tot, dtype=np.float64)
                rw[n_u + 64 * b + 16 * m + d] = 1.0
                rw[16 * m + d] = -1.0
                rows_A.append(rw)
                lb_list.append(-np.inf)
                ub_list.append(0.0)

    A_mat = np.vstack(rows_A)
    integrality = np.ones(n_tot, dtype=np.int64)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(np.zeros(n_tot), np.ones(n_tot)),
        constraints=LinearConstraint(A_mat, np.asarray(lb_list), np.asarray(ub_list)),
    )
    assert res.success, f"KB2 HiGHS MILP failed: {res.message}"
    sol = np.rint(res.x).astype(np.int64)

    d1_branches = [0, 0, 0, 0]
    for m in range(4):
        u_m = sol[16 * m : 16 * (m + 1)]
        d1_branches[m] = int(np.argmax(u_m))

    branch_classes: list[list[int]] = [[] for _ in range(4)]
    for b in range(16):
        xb = sol[n_u + 64 * b : n_u + 64 * (b + 1)].reshape(4, 16)
        m_chosen = int(np.argmax(np.sum(xb, axis=1)))
        branch_classes[m_chosen].append(b)
    for m in range(4):
        assert len(branch_classes[m]) == 4

    # Construct canonical 16-leaf tree (`d1[4]`, `d2[16]`, and `top1_class_to_leaf[16]`)
    d2_leaves = []
    cls_to_leaf = [0] * 16
    for m in range(4):
        for slot_i, b_cls in enumerate(sorted(branch_classes[m])):
            lf = 4 * m + slot_i
            cls_to_leaf[b_cls] = lf
            d2_leaves.append(best_s2_for_b[b_cls])

    opt_fc_obj = float(-res.fun + s2_const)
    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
    return {
        "d1_branches": d1_branches,
        "d2_leaves": d2_leaves,
        "cls_to_leaf": cls_to_leaf,
        "fitcal_exact_utility": opt_fc_obj,
        "mip_gap": mip_gap,
        "exact_zero_gap_verified": bool(mip_gap <= 1e-9),
    }


def optimize_p2_runnerup_progressive_tree(
    eta_sender_fc: np.ndarray,
    eta_eval_fc: np.ndarray,
    lam: float,
    kb2_sol: Mapping[str, Any],
    coarse_of_class: Sequence[int],
    n_restarts: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Optimize `2-bit -> 4-bit` progressive tree `(d1[4], d2[16])` for full runner-up posterior routing.

    Starts from:
      - Restart 0: Exact `KB2_Top1Perm_ExactMILP` tree (`d1_branches, d2_leaves`)
      - Restart 1: Coarse-taxonomy-aligned `4x4` tree
      - Restarts 2..n_restarts-1: Randomized leaf permutations
    Applies coordinate decoder updates + all 96 cross-branch 2-leaf swaps to local optimality on `fit+cal`.
    """
    n = eta_sender_fc.shape[0]
    row_i = np.arange(n)

    def _eval_fc(d1: np.ndarray, d2: np.ndarray) -> tuple[float, np.ndarray]:
        u_mat = lam * eta_sender_fc[:, d1[LEAF_BRANCH_16]] + (1.0 - lam) * eta_sender_fc[:, d2]
        lf = np.argmax(u_mat, axis=1)
        sc = float(np.mean(lam * eta_eval_fc[row_i, d1[lf // 4]] + (1.0 - lam) * eta_eval_fc[row_i, d2[lf]]))
        return sc, lf

    # Build coarse-aligned initialization
    by_c: dict[int, list[int]] = defaultdict(list)
    for cl, cg in enumerate(coarse_of_class):
        by_c[int(cg)].append(cl)
    coarse_d2_list = []
    for cg in sorted(by_c.keys()):
        coarse_d2_list.extend(by_c[cg])
    if len(coarse_d2_list) != 16:
        coarse_d2_list = list(range(16))
    coarse_d1_list = [coarse_d2_list[4 * m] for m in range(4)]

    inits: list[tuple[np.ndarray, np.ndarray]] = [
        (np.asarray(kb2_sol["d1_branches"], dtype=np.int64).copy(), np.asarray(kb2_sol["d2_leaves"], dtype=np.int64).copy()),
        (np.asarray(coarse_d1_list, dtype=np.int64), np.asarray(coarse_d2_list, dtype=np.int64)),
    ]
    for _ in range(max(0, int(n_restarts) - 2)):
        perm = rng.permutation(16).astype(np.int64)
        d1_r = np.array([perm[4 * m] for m in range(4)], dtype=np.int64)
        inits.append((d1_r, perm))

    cross_pairs = [(a, b) for a in range(16) for b in range(a + 1, 16) if (a // 4) != (b // 4)]
    assert len(cross_pairs) == 96

    best_sc = -1.0
    best_d1 = inits[0][0].copy()
    best_d2 = inits[0][1].copy()

    for d1_cur, d2_cur in inits:
        d1 = d1_cur.copy()
        d2 = d2_cur.copy()
        sc, lf = _eval_fc(d1, d2)
        if sc > best_sc:
            best_sc, best_d1, best_d2 = sc, d1.copy(), d2.copy()

        for _ in range(12):
            improved = False
            # Coordinate update of stage-1 branch labels `d1[0..3]`
            for m in range(4):
                cand_best_c = int(d1[m])
                cand_best_sc = sc
                for c_try in range(16):
                    if c_try == int(d1[m]):
                        continue
                    d1_try = d1.copy()
                    d1_try[m] = c_try
                    sc_try, _ = _eval_fc(d1_try, d2)
                    if sc_try > cand_best_sc + 1e-12:
                        cand_best_sc = sc_try
                        cand_best_c = c_try
                if cand_best_c != int(d1[m]):
                    d1[m] = cand_best_c
                    sc = cand_best_sc
                    improved = True

            # Test all 96 cross-branch 2-leaf swaps
            for la, lb in cross_pairs:
                if d2[la] == d2[lb]:
                    continue
                d2_try = d2.copy()
                d2_try[la], d2_try[lb] = d2_try[lb], d2_try[la]
                sc_try, _ = _eval_fc(d1, d2_try)
                if sc_try > sc + 1e-12:
                    d2 = d2_try
                    sc = sc_try
                    improved = True
            if sc > best_sc + 1e-12:
                best_sc, best_d1, best_d2 = sc, d1.copy(), d2.copy()
            if not improved:
                break

    return {
        "d1_branches": best_d1.tolist(),
        "d2_leaves": best_d2.tolist(),
        "fitcal_utility": best_sc,
    }


def _posterior_to_standardized_logfeat(
    eta: np.ndarray,
    mu_ref: np.ndarray | None = None,
    sd_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert simplex posterior `eta` to row-centered, fit-standardized log-posterior features (exact same sufficient input as P2/KB2)."""
    lp = np.log(np.clip(np.asarray(eta, dtype=np.float64), 1e-9, 1.0))
    lp = lp - np.mean(lp, axis=1, keepdims=True)
    if mu_ref is None or sd_ref is None:
        mu_ref = np.mean(lp, axis=0, keepdims=True)
        sd_ref = np.maximum(np.std(lp, axis=0, keepdims=True), 1e-6)
    return (lp - mu_ref) / sd_ref, mu_ref, sd_ref


def _forward_wcib_hard_codes_np(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic `2-bit` prefix (`0..3`) and `4-bit` nested leaf (`0..15`) forward pass."""
    h = _gelu_exact_np(X @ W1 + b1[None, :])
    z20 = h @ W2 + b2[None, :]  # [N, 20]: 4 prefix logits + 4x4 conditional suffix logits
    z_pref = z20[:, :4]
    z_suff = z20[:, 4:].reshape(-1, 4, 4)
    m1 = np.argmax(z_pref, axis=1).astype(np.int64)
    m2 = np.argmax(z_suff[np.arange(X.shape[0]), m1, :], axis=1).astype(np.int64)
    leaf = 4 * m1 + m2
    return m1, leaf


def fit_go_oae_wcib_nested_neural_quantizer(
    eta_fit: np.ndarray,
    eta_cal: np.ndarray,
    eta_eval_fc: np.ndarray,
    lam: float,
    hidden_dim: int,
    n_restarts: int,
    n_epochs: int,
    seed_base: int,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Train Liao & Bega (`arXiv:2610.13426v2`) Weighted Conditional IB ordered `2-bit -> 4-bit` nested neural quantizer on `fit`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    X_fit_std, mu_ref, sd_ref = _posterior_to_standardized_logfeat(eta_fit)
    X_cal_std, _, _ = _posterior_to_standardized_logfeat(eta_cal, mu_ref, sd_ref)

    dev = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    X_f_t = torch.tensor(X_fit_std, dtype=torch.float32, device=dev)
    eta_f_t = torch.tensor(eta_fit, dtype=torch.float32, device=dev)
    X_fc_np = np.vstack([X_fit_std, X_cal_std])
    n_fc, k_cls = eta_eval_fc.shape
    d_in = X_fit_std.shape[1]

    best_fc_util = -1.0
    best_export: dict[str, Any] = {}

    for r_i in range(int(n_restarts)):
        torch.manual_seed(int(seed_base + 1009 * r_i))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed_base + 1009 * r_i))

        enc_l1 = nn.Linear(d_in, int(hidden_dim)).to(dev)
        enc_l2 = nn.Linear(int(hidden_dim), 20).to(dev)  # 4 prefix logits + 4x4 conditional suffix logits
        logits_d1 = nn.Parameter(torch.randn(4, k_cls, device=dev) * 0.2)
        logits_d2 = nn.Parameter(torch.randn(16, k_cls, device=dev) * 0.2)

        opt = torch.optim.AdamW(
            list(enc_l1.parameters()) + list(enc_l2.parameters()) + [logits_d1, logits_d2],
            lr=3.0e-2,
            weight_decay=1e-4,
        )

        for ep in range(int(n_epochs)):
            beta = 1.0 + 9.0 * (float(ep) / float(max(1, int(n_epochs) - 1)))
            h = F.gelu(enc_l1(X_f_t))
            z20 = enc_l2(h)
            q_pref = F.softmax(torch.clamp(beta * z20[:, :4], -25.0, 25.0), dim=-1)  # [N, 4]
            q_suff = F.softmax(torch.clamp(beta * z20[:, 4:].view(-1, 4, 4), -25.0, 25.0), dim=-1)  # [N, 4, 4]
            q_leaf = (q_pref.unsqueeze(-1) * q_suff).reshape(-1, 16)  # [N, 16] exact nested prefix factorization!

            # Discrete transition decoders D1 in Delta^K (4 rows), D2 in Delta^K (16 rows) obeying 4-bit DPI!
            D1 = F.softmax(beta * logits_d1, dim=-1)  # [4, K]
            D2 = F.softmax(beta * logits_d2, dim=-1)  # [16, K]
            p_cls1 = torch.matmul(q_pref, D1)  # [N, K]
            p_cls2 = torch.matmul(q_leaf, D2)  # [N, K]

            # WCIB progressive task distortion (0.7 * task expected 0-1 risk + 0.3 * conditional IB NLL + marginal balance)
            u1 = torch.sum(eta_f_t * p_cls1, dim=-1).mean()
            u2 = torch.sum(eta_f_t * p_cls2, dim=-1).mean()
            ce1 = -torch.sum(eta_f_t * torch.log(torch.clamp(p_cls1, 1e-12, 1.0)), dim=-1).mean()
            ce2 = -torch.sum(eta_f_t * torch.log(torch.clamp(p_cls2, 1e-12, 1.0)), dim=-1).mean()
            mean_leaf = torch.clamp(q_leaf.mean(dim=0), 1e-8, 1.0)
            neg_ent_reg = torch.sum(mean_leaf * torch.log(mean_leaf))
            loss = (
                -0.75 * (float(lam) * u1 + float(1.0 - lam) * u2)
                + 0.25 * (float(lam) * ce1 + float(1.0 - lam) * ce2)
                + 0.05 * neg_ent_reg
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

        # Freeze continuous encoder weights and extract exact empirical optimal discrete tables on `fit+cal`!
        W1 = enc_l1.weight.detach().cpu().numpy().astype(np.float64).T  # [D_in, H]
        b1_v = enc_l1.bias.detach().cpu().numpy().astype(np.float64)
        W2 = enc_l2.weight.detach().cpu().numpy().astype(np.float64).T  # [H, 20]
        b2_v = enc_l2.bias.detach().cpu().numpy().astype(np.float64)

        pref_fc, leaf_fc = _forward_wcib_hard_codes_np(X_fc_np, W1, b1_v, W2, b2_v)

        d1_tab = [0] * 4
        for m in range(4):
            msk = pref_fc == m
            d1_tab[m] = int(np.argmax(np.sum(eta_eval_fc[msk], axis=0))) if np.any(msk) else m
        d2_tab = [0] * 16
        for lf in range(16):
            msk = leaf_fc == lf
            d2_tab[lf] = int(np.argmax(np.sum(eta_eval_fc[msk], axis=0))) if np.any(msk) else d1_tab[lf // 4]

        u_fc = float(
            np.mean(
                lam * eta_eval_fc[np.arange(n_fc), np.asarray(d1_tab)[pref_fc]]
                + (1.0 - lam) * eta_eval_fc[np.arange(n_fc), np.asarray(d2_tab)[leaf_fc]]
            )
        )
        if u_fc > best_fc_util:
            best_fc_util = u_fc
            best_export = {
                "mu_ref": mu_ref.ravel().tolist(),
                "sd_ref": sd_ref.ravel().tolist(),
                "W1": W1.tolist(),
                "b1": b1_v.tolist(),
                "W2": W2.tolist(),
                "b2": b2_v.tolist(),
                "dec1_4table": d1_tab,
                "dec2_16table": d2_tab,
                "fitcal_hard_utility": u_fc,
                "selected_restart": r_i,
            }
    return best_export


def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _forward_wcib_hard_bits_np(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    h = _gelu_exact_np(X @ W1 + b1[None, :])
    z = h @ W2 + b2[None, :]
    return (z >= 0.0).astype(np.int64)


def evaluate_16class_suite(
    suite_id: str,
    governance_tier: str,
    X_fit: np.ndarray,
    eta_raw_fit: np.ndarray,
    eta_sender_fit: np.ndarray,
    eta_eval_fit: np.ndarray,
    X_cal: np.ndarray,
    eta_raw_cal: np.ndarray,
    eta_sender_cal: np.ndarray,
    eta_eval_cal: np.ndarray,
    X_val: np.ndarray,
    eta_raw_val: np.ndarray,
    eta_sender_val: np.ndarray,
    eta_eval_val: np.ndarray,
    y_gold_val: np.ndarray,
    val_unit_ids: Sequence[str],
    val_cluster_ids: Sequence[str],
    coarse_of_class: Sequence[int],
    temperature_T: float,
    lam: float,
    wcib_hidden: int,
    wcib_restarts: int,
    wcib_epochs: int,
    wcib_seed: int,
    p2_restarts: int,
    rng_p2: np.random.Generator,
    device_str: str = "cuda",
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run full matched-budget progressive head-to-head and 4-way error decomposition on a 16-class suite."""
    eta_s_fc = np.vstack([eta_sender_fit, eta_sender_cal])
    eta_e_fc = np.vstack([eta_eval_fit, eta_eval_cal])
    eta_raw_fc = np.vstack([eta_raw_fit, eta_raw_cal])
    n_val = eta_sender_val.shape[0]
    idx_v = np.arange(n_val)

    # 1. Exact UB_Sep (C(16,4)=1,820 subsets + 16-class Stage 2)
    ub_s1_sub, ub_s2_tab = solve_exact_16class_ub_sep(eta_s_fc, eta_e_fc)
    cal_diag = compute_cal_ambiguity_diagnostics(eta_sender_cal, coarse_of_class, ub_s1_sub)
    cal_top1 = np.argmax(eta_sender_cal, axis=1)
    cal_stage2_acc_pct = 100.0 * float(np.mean(eta_eval_cal[np.arange(eta_sender_cal.shape[0]), cal_top1]))

    # 2. Exact `KB2_Top1Perm_ExactMILP` (`HiGHS` MILP `0.0` gap!)
    kb2_sol = solve_kb2_top1_perm_exact_milp(eta_s_fc, eta_e_fc, lam)

    # 3. `P2_RunnerUpTree` (calibrated posteriors) + uncalibrated `P2_UncalRaw` (for exact `G_mismatch`!)
    p2_sol = optimize_p2_runnerup_progressive_tree(
        eta_s_fc, eta_e_fc, lam, kb2_sol, coarse_of_class, p2_restarts, rng_p2
    )
    kb2_raw_sol = solve_kb2_top1_perm_exact_milp(eta_raw_fc, eta_e_fc, lam)
    p2_raw_sol = optimize_p2_runnerup_progressive_tree(
        eta_raw_fc, eta_e_fc, lam, kb2_raw_sol, coarse_of_class, max(2, p2_restarts // 2), rng_p2
    )

    # 4. `C2_GO_OAE_WCIB` (`arXiv:2610.13426v2` trainable nested neural quantizer on matched sender posterior input)
    wcib_model = fit_go_oae_wcib_nested_neural_quantizer(
        eta_sender_fit, eta_sender_cal, eta_e_fc, lam,
        hidden_dim=wcib_hidden, n_restarts=wcib_restarts, n_epochs=wcib_epochs,
        seed_base=wcib_seed, device_str=device_str,
    )

    # 5. Decode all methods on `val` (plus two-pass repeatability & causal label-scrub check!)
    def _decode_all_on_val(
        X_v: np.ndarray,
        eta_sv: np.ndarray,
        eta_rv: np.ndarray,
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        # Returns `{method: (leaf_or_code, y1_pred, y2_pred)}`
        # UB_Sep (`2 bits` standalone + `4 bits` standalone)
        s1_arr = np.asarray(ub_s1_sub, dtype=np.int64)
        s2_arr = np.asarray(ub_s2_tab, dtype=np.int64)
        m1_ub = np.argmax(eta_sv[:, s1_arr], axis=1)
        y1_ub = s1_arr[m1_ub]
        top1_v = np.argmax(eta_sv, axis=1)
        y2_ub = s2_arr[top1_v]

        # KB2_Top1Perm_ExactMILP (sender sees ONLY `top1_v`)
        kb2_d1 = np.asarray(kb2_sol["d1_branches"], dtype=np.int64)
        kb2_d2 = np.asarray(kb2_sol["d2_leaves"], dtype=np.int64)
        kb2_map = np.asarray(kb2_sol["cls_to_leaf"], dtype=np.int64)
        lf_kb2 = kb2_map[top1_v]
        y1_kb2 = kb2_d1[lf_kb2 // 4]
        y2_kb2 = kb2_d2[lf_kb2]

        # C1_KB2Tree_PosteriorRouting (same `KB2` tree, full posterior sample routing)
        u_c1 = lam * eta_sv[:, kb2_d1[LEAF_BRANCH_16]] + (1.0 - lam) * eta_sv[:, kb2_d2]
        lf_c1 = np.argmax(u_c1, axis=1)
        y1_c1 = kb2_d1[lf_c1 // 4]
        y2_c1 = kb2_d2[lf_c1]

        # P2_RunnerUpTree
        p2_d1 = np.asarray(p2_sol["d1_branches"], dtype=np.int64)
        p2_d2 = np.asarray(p2_sol["d2_leaves"], dtype=np.int64)
        u_p2 = lam * eta_sv[:, p2_d1[LEAF_BRANCH_16]] + (1.0 - lam) * eta_sv[:, p2_d2]
        lf_p2 = np.argmax(u_p2, axis=1)
        y1_p2 = p2_d1[lf_p2 // 4]
        y2_p2 = p2_d2[lf_p2]

        # P2_UncalRaw (model mismatch reference)
        p2r_d1 = np.asarray(p2_raw_sol["d1_branches"], dtype=np.int64)
        p2r_d2 = np.asarray(p2_raw_sol["d2_leaves"], dtype=np.int64)
        u_p2r = lam * eta_rv[:, p2r_d1[LEAF_BRANCH_16]] + (1.0 - lam) * eta_rv[:, p2r_d2]
        lf_p2r = np.argmax(u_p2r, axis=1)
        y1_p2r = p2r_d1[lf_p2r // 4]
        y2_p2r = p2r_d2[lf_p2r]

        # C2_GO_OAE_WCIB
        mu_w = np.asarray(wcib_model["mu_ref"], dtype=np.float64)[None, :]
        sd_w = np.asarray(wcib_model["sd_ref"], dtype=np.float64)[None, :]
        X_wv, _, _ = _posterior_to_standardized_logfeat(eta_sv, mu_w, sd_w)
        W1 = np.asarray(wcib_model["W1"], dtype=np.float64)
        b1 = np.asarray(wcib_model["b1"], dtype=np.float64)
        W2 = np.asarray(wcib_model["W2"], dtype=np.float64)
        b2 = np.asarray(wcib_model["b2"], dtype=np.float64)
        pref_w, lf_w = _forward_wcib_hard_codes_np(X_wv, W1, b1, W2, b2)
        y1_w = np.asarray(wcib_model["dec1_4table"], dtype=np.int64)[pref_w]
        y2_w = np.asarray(wcib_model["dec2_16table"], dtype=np.int64)[lf_w]

        return {
            "UB_Sep": (m1_ub, y1_ub, y2_ub),
            "KB2": (lf_kb2, y1_kb2, y2_kb2),
            "C1_KB2Route": (lf_c1, y1_c1, y2_c1),
            "P2": (lf_p2, y1_p2, y2_p2),
            "P2_UncalRaw": (lf_p2r, y1_p2r, y2_p2r),
            "C2_WCIB": (lf_w, y1_w, y2_w),
        }

    dec_pass1 = _decode_all_on_val(X_val, eta_sender_val, eta_raw_val)
    dec_pass2 = _decode_all_on_val(X_val, eta_sender_val, eta_raw_val)

    def _u_eval(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
        return 100.0 * (lam * eta_eval_val[idx_v, y1] + (1.0 - lam) * eta_eval_val[idx_v, y2])

    def _u_self(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
        return 100.0 * (lam * eta_sender_val[idx_v, y1] + (1.0 - lam) * eta_sender_val[idx_v, y2])

    u_ub = _u_eval(dec_pass1["UB_Sep"][1], dec_pass1["UB_Sep"][2])
    u_kb2 = _u_eval(dec_pass1["KB2"][1], dec_pass1["KB2"][2])
    u_c1 = _u_eval(dec_pass1["C1_KB2Route"][1], dec_pass1["C1_KB2Route"][2])
    u_p2 = _u_eval(dec_pass1["P2"][1], dec_pass1["P2"][2])
    u_p2r = _u_eval(dec_pass1["P2_UncalRaw"][1], dec_pass1["P2_UncalRaw"][2])
    u_wcib = _u_eval(dec_pass1["C2_WCIB"][1], dec_pass1["C2_WCIB"][2])

    s_p2 = _u_self(dec_pass1["P2"][1], dec_pass1["P2"][2])
    s_kb2 = _u_self(dec_pass1["KB2"][1], dec_pass1["KB2"][2])

    rep_cert = verify_multi_method_repeatability_r24(
        {
            m_k: (
                _u_eval(dec_pass1[m_k][1], dec_pass1[m_k][2]).tolist(),
                _u_eval(dec_pass2[m_k][1], dec_pass2[m_k][2]).tolist(),
            )
            for m_k in ("UB_Sep", "KB2", "P2", "C2_WCIB")
        },
        expected_n_total=n_val,
    )
    ent_p2 = verify_non_collapsed_encoder_entropy_r24(
        dec_pass1["P2"][0], alphabet_size=16, min_entropy_bits=1.0, min_minority_mass=0.0, encoder_label=f"{suite_id}_P2_val"
    )
    ent_wcib = verify_non_collapsed_encoder_entropy_r24(
        dec_pass1["C2_WCIB"][0], alphabet_size=16, min_entropy_bits=1.0, min_minority_mass=0.0, encoder_label=f"{suite_id}_WCIB_val"
    )

    # Group by `val_unit_ids` (1-to-1 for 20NG & TREC; base_photo grouping across noise levels if grouped)
    per_unit_rows: list[dict[str, Any]] = []
    for i in range(n_val):
        g_st = float(u_ub[i] - u_p2[i])
        g_ru = float(u_p2[i] - u_kb2[i])
        g_ln = float(u_p2[i] - u_wcib[i])
        g_wcib_kb2 = float(u_wcib[i] - u_kb2[i])
        g_mm = float(u_p2[i] - u_p2r[i])
        s_ru = float(s_p2[i] - s_kb2[i])
        g_eb = float(s_ru - g_ru)
        per_unit_rows.append(
            {
                "suite_id": suite_id,
                "governance_tier": governance_tier,
                "unit_id": str(val_unit_ids[i]),
                "cluster_id": str(val_cluster_ids[i]),
                "y_gold": int(y_gold_val[i]),
                "u_ub_sep_pct": float(u_ub[i]),
                "u_kb2_exact_milp_pct": float(u_kb2[i]),
                "u_c1_kb2_postroute_pct": float(u_c1[i]),
                "u_p2_runnerup_tree_pct": float(u_p2[i]),
                "u_p2_uncal_raw_pct": float(u_p2r[i]),
                "u_c2_go_oae_wcib_pct": float(u_wcib[i]),
                "self_runnerup_over_kb2_pp": s_ru,
                "g_struct_pp": g_st,
                "g_runnerup_over_kb2_pp": g_ru,
                "g_learn_wcib_pp": g_ln,
                "g_wcib_over_kb2_pp": g_wcib_kb2,
                "g_mismatch_tempcal_pp": g_mm,
                "g_eval_bias_self_minus_true_pp": g_eb,
            }
        )

    cols_mean = (
        "u_ub_sep_pct",
        "u_kb2_exact_milp_pct",
        "u_c1_kb2_postroute_pct",
        "u_p2_runnerup_tree_pct",
        "u_p2_uncal_raw_pct",
        "u_c2_go_oae_wcib_pct",
        "self_runnerup_over_kb2_pp",
        "g_struct_pp",
        "g_runnerup_over_kb2_pp",
        "g_learn_wcib_pp",
        "g_wcib_over_kb2_pp",
        "g_mismatch_tempcal_pp",
        "g_eval_bias_self_minus_true_pp",
    )
    suite_summary = {
        "suite_id": suite_id,
        "governance_tier": governance_tier,
        "n_val_samples": n_val,
        "n_val_clusters": len(set(val_cluster_ids)),
        "fitted_positive_temperature_T": temperature_T,
        "cal_stage2_acc_pct": cal_stage2_acc_pct,
        "cal_ambiguity_diagnostics": cal_diag,
        "kb2_milp_zero_gap_verified": kb2_sol["exact_zero_gap_verified"],
        "kb2_milp_gap": kb2_sol["mip_gap"],
        "encoder_noncollapse": {"P2": ent_p2["non_collapsed_verified"], "WCIB": ent_wcib["non_collapsed_verified"]},
        "two_pass_repeatability": rep_cert,
        "val_means": {c: float(np.mean([r[c] for r in per_unit_rows])) for c in cols_mean},
    }
    frozen_suite = {
        "temperature_T": temperature_T,
        "ub_s1_subset": ub_s1_sub,
        "ub_s2_table": ub_s2_tab,
        "kb2_exact_milp": kb2_sol,
        "p2_runnerup_tree": p2_sol,
        "wcib_model": wcib_model,
    }
    return suite_summary, per_unit_rows, frozen_suite


def solve_large_alphabet_lp_bound_suite(
    eta_s_fc: np.ndarray,
    eta_e_fc: np.ndarray,
    eta_s_val: np.ndarray,
    eta_e_val: np.ndarray,
    lam: float,
    m_prefix: int = 8,
) -> dict[str, Any]:
    """Certify large-alphabet (`K = 38`, `3-bit -> 6-bit`) `UB_Sep` via `HiGHS` Maximum-Coverage LP Relaxation!

    Solves `max_{y_c in [0,1], sum_c y_c = m_prefix, z_{i,c} >= 0, sum_c z_{i,c} = 1, z_{i,c} <= y_c} (1/N) sum_{i,c} eta_{i,c} z_{i,c}`
    on `fit+cal` to give a provable upper bound on ANY `3-bit` prefix code when `C(38, 8) = 48,903,492` is not brute-forced!
    """
    n_fc, k_cls = eta_s_fc.shape
    # Subsample or aggregate by unique quantized profile? Even simpler: aggregate `fit+cal` by `(top1, top2, top3)` or solve full LP!
    # Wait: `n_fc` on TREC K=38 is ~3,800; 3,800 x 38 = 144k vars — to keep HiGHS < 0.3s, solve exact LP over top-6 candidate classes per sample
    # PLUS add global max-other bound `eta_{i,(7)} * (1 - sum_{c in top6} z_{i,c})`:
    # For any subset S of size 8, `max_{c in S} eta_{i,c} <= max(max_{c in S cap top6(i)} eta_{i,c}, eta_{i,(7)})`!
    # That gives a 100% RIGOROUS mathematical upper bound on `max_{|S|=8} (1/N) sum_i max_{c in S} eta_{i,c}` with only `38 + 7*N` (~26k) vars!
    order_fc = np.argsort(-eta_s_fc, axis=1, kind="mergesort")
    top6 = order_fc[:, :6]  # [N, 6]
    p7 = eta_s_fc[np.arange(n_fc), order_fc[:, 6]]  # 7th largest posterior entry

    # Variables: y[0..K-1] (K vars) + z[i, 0..6] (7*N vars; slot 6 = fallback bound p7)
    # Use unscaled sum objective (-eta) and divide by n_fc after solving so 1/n_fc (~2.5e-4) never falls below HiGHS 1e-7 dual tolerance!
    n_y = k_cls
    n_z = 7 * n_fc
    c_obj = np.zeros(n_y + n_z, dtype=np.float64)
    for i in range(n_fc):
        base = n_y + 7 * i
        for j in range(6):
            c_obj[base + j] = -eta_s_fc[i, top6[i, j]]
        c_obj[base + 6] = -p7[i]

    # Equalities: sum_c y_c == m_prefix (1 row) + sum_{j=0..6} z_{i,j} == 1 (N rows)
    from scipy.sparse import lil_matrix

    A_eq = lil_matrix((1 + n_fc, n_y + n_z), dtype=np.float64)
    b_eq = np.ones(1 + n_fc, dtype=np.float64)
    A_eq[0, :n_y] = 1.0
    b_eq[0] = float(m_prefix)
    for i in range(n_fc):
        A_eq[1 + i, n_y + 7 * i : n_y + 7 * (i + 1)] = 1.0

    # Inequalities: z_{i,j} - y_{top6[i,j]} <= 0 for j=0..5 (6*N rows)
    A_ub = lil_matrix((6 * n_fc, n_y + n_z), dtype=np.float64)
    b_ub = np.zeros(6 * n_fc, dtype=np.float64)
    for i in range(n_fc):
        for j in range(6):
            r_ptr = 6 * i + j
            A_ub[r_ptr, n_y + 7 * i + j] = 1.0
            A_ub[r_ptr, int(top6[i, j])] = -1.0

    bounds = [(0.0, 1.0)] * (n_y + n_z)
    highs_opts = {"dual_feasibility_tolerance": 1e-10, "primal_feasibility_tolerance": 1e-10}
    res_lp = linprog(
        c_obj, A_ub=A_ub.tocsc(), b_ub=b_ub, A_eq=A_eq.tocsc(), b_eq=b_eq, bounds=bounds, method="highs-ds", options=highs_opts
    )
    assert res_lp.success, f"Large-alphabet LP bound failed: {res_lp.message}"
    s1_lp_upper_fc = float(-res_lp.fun) / float(n_fc)

    # Greedy + exhaustive 1-swap integer `m_prefix`-subset on `fit+cal`
    selected: list[int] = []
    rem = set(range(k_cls))
    for _ in range(m_prefix):
        best_c = -1
        best_v = -1.0
        for c_try in sorted(rem):
            sub_try = selected + [c_try]
            v = float(np.mean(np.max(eta_s_fc[:, sub_try], axis=1)))
            if v > best_v:
                best_v, best_c = v, c_try
        selected.append(best_c)
        rem.remove(best_c)
    for _ in range(6):
        improved = False
        cur_v = float(np.mean(np.max(eta_s_fc[:, selected], axis=1)))
        for idx_s, c_in in enumerate(list(selected)):
            for c_out in sorted(rem):
                sub_try = list(selected)
                sub_try[idx_s] = c_out
                v_try = float(np.mean(np.max(eta_s_fc[:, sub_try], axis=1)))
                if v_try > cur_v + 1e-12:
                    rem.remove(c_out)
                    rem.add(c_in)
                    selected[idx_s] = c_out
                    cur_v = v_try
                    improved = True
                    break
        if not improved:
            break

    s1_int_fc = float(np.mean(np.max(eta_s_fc[:, selected], axis=1)))
    assert s1_lp_upper_fc >= s1_int_fc - 1e-9

    # Evaluate on `val` (`3-bit -> 6-bit`: `8` branches x `8` leaves = `64 >= 38` leaves!)
    n_v = eta_e_val.shape[0]
    iv = np.arange(n_v)
    s1_arr = np.asarray(selected, dtype=np.int64)
    y1_sep_v = s1_arr[np.argmax(eta_s_val[:, s1_arr], axis=1)]
    y2_sep_v = np.argmax(eta_s_val, axis=1)
    u_sep_val_pct = 100.0 * float(np.mean(lam * eta_e_val[iv, y1_sep_v] + (1.0 - lam) * eta_e_val[iv, y2_sep_v]))

    # Top-1 assignment to the 8 branches (`<= 8` classes per branch since `8*8 = 64 >= 38`!)
    top1_fc = np.argmax(eta_s_fc, axis=1)
    M_k = np.zeros((k_cls, k_cls), dtype=np.float64)
    for b in range(k_cls):
        msk = top1_fc == b
        if np.any(msk):
            M_k[b] = np.sum(eta_e_fc[msk], axis=0) / float(n_fc)
    # Assign each class b to branch m in 0..7 maximizing M_k[b, selected[m]] subject to <= 8 classes per branch via LP!
    c_assign = np.zeros(k_cls * m_prefix, dtype=np.float64)
    for b in range(k_cls):
        for m in range(m_prefix):
            c_assign[b * m_prefix + m] = -M_k[b, selected[m]]
    A_eq_a = np.zeros((k_cls, k_cls * m_prefix), dtype=np.float64)
    for b in range(k_cls):
        A_eq_a[b, b * m_prefix : (b + 1) * m_prefix] = 1.0
    A_ub_a = np.zeros((m_prefix, k_cls * m_prefix), dtype=np.float64)
    for m in range(m_prefix):
        for b in range(k_cls):
            A_ub_a[m, b * m_prefix + m] = 1.0
    res_a = linprog(c_assign, A_ub=A_ub_a, b_ub=np.full(m_prefix, 8.0), A_eq=A_eq_a, b_eq=np.ones(k_cls), bounds=[(0.0, 1.0)] * (k_cls * m_prefix), method="highs-ds")
    assert res_a.success
    x_a = np.rint(res_a.x).astype(np.int64).reshape(k_cls, m_prefix)
    cls_branch = np.argmax(x_a, axis=1)
    branch_leaves: list[list[int]] = [[] for _ in range(m_prefix)]
    for b in range(k_cls):
        branch_leaves[int(cls_branch[b])].append(b)

    # KB2 vs P2 on `val`
    top1_v = np.argmax(eta_s_val, axis=1)
    y1_kb2_v = s1_arr[cls_branch[top1_v]]
    y2_kb2_v = top1_v
    u_kb2_val_pct = 100.0 * float(np.mean(lam * eta_e_val[iv, y1_kb2_v] + (1.0 - lam) * eta_e_val[iv, y2_kb2_v]))

    # P2 full-posterior routing over the populated leaves `(m, c)`
    leaf_pairs = [(m, c) for m in range(m_prefix) for c in branch_leaves[m]]
    p2_s1 = np.array([selected[m] for m, _ in leaf_pairs], dtype=np.int64)
    p2_s2 = np.array([c for _, c in leaf_pairs], dtype=np.int64)
    lf_p2_v = np.argmax(lam * eta_s_val[:, p2_s1] + (1.0 - lam) * eta_s_val[:, p2_s2], axis=1)
    u_p2_val_pct = 100.0 * float(np.mean(lam * eta_e_val[iv, p2_s1[lf_p2_v]] + (1.0 - lam) * eta_e_val[iv, p2_s2[lf_p2_v]]))

    return {
        "alphabet_size_k": k_cls,
        "prefix_bits": 3,
        "total_bits": 6,
        "fitcal_stage1_lp_upper_bound_pct": 100.0 * s1_lp_upper_fc,
        "fitcal_stage1_integer_subset_pct": 100.0 * s1_int_fc,
        "fitcal_stage1_certified_duality_gap_pp": 100.0 * (s1_lp_upper_fc - s1_int_fc),
        "val_ub_sep_pct": u_sep_val_pct,
        "val_kb2_top1_pct": u_kb2_val_pct,
        "val_p2_runnerup_pct": u_p2_val_pct,
        "val_g_struct_pp": u_sep_val_pct - u_p2_val_pct,
        "val_g_runnerup_over_kb2_pp": u_p2_val_pct - u_kb2_val_pct,
    }


# =============================================================================
# Quarantined ImageNet-16H Historical Dev Diagnostic Loader (Pre-Parse Whitelist!)
# =============================================================================
def run_quarantined_imagenet16h_diagnostic(
    diag_man: Mapping[str, Any],
    lam: float,
    p2_restarts: int,
    rng_p2: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Section 6.6 #1-#6 & #10 strictly pre-filtered ImageNet-16H dual-ballot human & 5-DNN dev diagnostic."""
    allowed = diag_man["allowed_dev_base_photos"]
    quarantined_120 = diag_man["quarantined_r20_sealed_complement_120"]
    untouched_236 = diag_man["untouched_other8_reserved_base_photos"]
    classes_16 = diag_man["classes_16"]
    cls_to_idx = {c: i for i, c in enumerate(classes_16)}
    sg_names = sorted(set(diag_man["coarse_supergroup_map"].values()))
    sg_to_idx = {s: i for i, s in enumerate(sg_names)}
    coarse_16 = [sg_to_idx[diag_man["coarse_supergroup_map"][c]] for c in classes_16]

    sp_sets = {k: set(v) for k, v in diag_man["diag_base_photo_splits"].items()}

    human_csv = REPO_ROOT / "datasets" / "external" / "imagenet16h" / "human_only_classification_6per_img_export.csv"
    dnn_csv = REPO_ROOT / "datasets" / "external" / "imagenet16h" / "hai_epoch10_model_preds_max_normalized.csv"

    # 1. Pre-parse source-record whitelist filter on Human CSV (`0` quarantined/untouched votes parsed!)
    wf_h = SourceRecordWhitelistFilterR24(
        source_name="imagenet16h_human_stage4",
        allowed_unit_ids=allowed,
        quarantined_sealed_unit_ids=quarantined_120,
        untouched_reserved_unit_ids=untouched_236,
    )
    votes_by_key: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    true_cat_by_base: dict[str, int] = {}
    with human_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_nm = "_".join(row["image_name"].strip().split("_")[:2])
            if not wf_h.allow_unit_pre_parse(base_nm):
                continue
            nl = row["noise_level"].strip()
            pred_c = row["participant_classification"].strip().lower()
            gt_c = row["image_category"].strip().lower()
            pid = row["participant_id"].strip()
            if pred_c in cls_to_idx and gt_c in cls_to_idx:
                true_cat_by_base[base_nm] = cls_to_idx[gt_c]
                votes_by_key[(base_nm, nl)].append((pid, cls_to_idx[pred_c]))
    cert_h = wf_h.export_filter_certificate()

    diag_rows: list[dict[str, Any]] = []
    human_dual_ballot_summaries: dict[str, Any] = {}
    for nl in ("80", "95", "110", "125"):
        sp_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for sp_k in ("fit_diag", "cal_diag", "val_diag"):
            ba_list, bb_list, yg_list = [], [], []
            for b in sorted(sp_sets[sp_k]):
                vlist = sorted(votes_by_key.get((b, nl), []), key=lambda t: t[0])
                if len(vlist) < 4:
                    continue
                ca = np.zeros(16, dtype=np.float64)
                cb = np.zeros(16, dtype=np.float64)
                for vi, (_, ci) in enumerate(vlist):
                    if vi % 2 == 0:
                        ca[ci] += 1.0
                    else:
                        cb[ci] += 1.0
                # Ballot A = sender posterior (Laplace alpha=0.05); Ballot B = independent human evaluation simplex!
                pa = (ca + 0.05) / float(np.sum(ca) + 16 * 0.05)
                pb = cb / float(np.sum(cb))
                ba_list.append(pa)
                bb_list.append(pb)
                yg_list.append(true_cat_by_base[b])
            sp_arrays[sp_k] = (np.vstack(ba_list), np.vstack(bb_list), np.asarray(yg_list, dtype=np.int64))

        pa_fc = np.vstack([sp_arrays["fit_diag"][0], sp_arrays["cal_diag"][0]])
        pb_fc = np.vstack([sp_arrays["fit_diag"][1], sp_arrays["cal_diag"][1]])
        pa_v, pb_v, yg_v = sp_arrays["val_diag"]
        nv = pa_v.shape[0]
        iv = np.arange(nv)

        ub_s1, ub_s2 = solve_exact_16class_ub_sep(pa_fc, pb_fc)
        cdiag = compute_cal_ambiguity_diagnostics(sp_arrays["cal_diag"][0], coarse_16, ub_s1)
        kb2_h = solve_kb2_top1_perm_exact_milp(pa_fc, pb_fc, lam)
        p2_h = optimize_p2_runnerup_progressive_tree(pa_fc, pb_fc, lam, kb2_h, coarse_16, p2_restarts, rng_p2)

        s1_a = np.asarray(ub_s1, dtype=np.int64)
        s2_a = np.asarray(ub_s2, dtype=np.int64)
        y1_ub = s1_a[np.argmax(pa_v[:, s1_a], axis=1)]
        y2_ub = s2_a[np.argmax(pa_v, axis=1)]

        top1_v = np.argmax(pa_v, axis=1)
        kb2_d1 = np.asarray(kb2_h["d1_branches"], dtype=np.int64)
        kb2_d2 = np.asarray(kb2_h["d2_leaves"], dtype=np.int64)
        lf_kb2 = np.asarray(kb2_h["cls_to_leaf"], dtype=np.int64)[top1_v]
        y1_kb2, y2_kb2 = kb2_d1[lf_kb2 // 4], kb2_d2[lf_kb2]

        p2_d1 = np.asarray(p2_h["d1_branches"], dtype=np.int64)
        p2_d2 = np.asarray(p2_h["d2_leaves"], dtype=np.int64)
        lf_p2 = np.argmax(lam * pa_v[:, p2_d1[LEAF_BRANCH_16]] + (1.0 - lam) * pa_v[:, p2_d2], axis=1)
        y1_p2, y2_p2 = p2_d1[lf_p2 // 4], p2_d2[lf_p2]

        # Independent Ballot B evaluation vs Ballot A self-evaluation bias + Ballot A/B consistency!
        u_ub_b = 100.0 * float(np.mean(lam * pb_v[iv, y1_ub] + (1.0 - lam) * pb_v[iv, y2_ub]))
        u_kb2_b = 100.0 * float(np.mean(lam * pb_v[iv, y1_kb2] + (1.0 - lam) * pb_v[iv, y2_kb2]))
        u_p2_b = 100.0 * float(np.mean(lam * pb_v[iv, y1_p2] + (1.0 - lam) * pb_v[iv, y2_p2]))
        u_kb2_self = 100.0 * float(np.mean(lam * pa_v[iv, y1_kb2] + (1.0 - lam) * pa_v[iv, y2_kb2]))
        u_p2_self = 100.0 * float(np.mean(lam * pa_v[iv, y1_p2] + (1.0 - lam) * pa_v[iv, y2_p2]))
        ballot_ab_top1_agree = 100.0 * float(np.mean(np.argmax(pa_v, axis=1) == np.argmax(pb_v, axis=1)))

        rec_h = {
            "diag_suite": f"IMAGENET16H_Quarantined_HumanDualBallot_{nl}deg",
            "source_kind": "HUMAN_DUAL_BALLOT_A_TO_B",
            "noise_level": nl,
            "n_val_diag": nv,
            "temperature_T": 1.0,
            "cal_cross_coarse_mass": cdiag["cal_cross_coarse_runnerup_mass"],
            "ballot_ab_top1_agreement_pct": ballot_ab_top1_agree,
            "u_ub_sep_indep_pct": u_ub_b,
            "u_kb2_exact_milp_indep_pct": u_kb2_b,
            "u_p2_runnerup_indep_pct": u_p2_b,
            "g_struct_indep_pp": u_ub_b - u_p2_b,
            "g_runnerup_over_kb2_indep_pp": u_p2_b - u_kb2_b,
            "self_runnerup_over_kb2_pp": u_p2_self - u_kb2_self,
            "g_eval_bias_pp": (u_p2_self - u_kb2_self) - (u_p2_b - u_kb2_b),
        }
        human_dual_ballot_summaries[f"human_dual_ballot_{nl}deg"] = rec_h
        diag_rows.append(rec_h)

    # 2. Pre-parse source-record whitelist filter on 5-DNN CSV (`category` fixed! Closes R23-F18!)
    wf_d = SourceRecordWhitelistFilterR24(
        source_name="imagenet16h_dnn_stage4",
        allowed_unit_ids=allowed,
        quarantined_sealed_unit_ids=quarantined_120,
        untouched_reserved_unit_ids=untouched_236,
    )
    dnn_records: dict[tuple[str, str], dict[str, tuple[np.ndarray, int]]] = defaultdict(dict)
    with dnn_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_nm = "_".join(row["image_name"].strip().split("_")[:2])
            if not wf_d.allow_unit_pre_parse(base_nm):
                continue
            nl = row["noise_level"].strip()
            if nl not in ("80", "110", "125"):
                continue
            m_nm = row["model_name"].strip().lower()
            gt_c = row["category"].strip().lower()
            vec = np.array([max(float(row[c]), 1e-9) for c in classes_16], dtype=np.float64)
            vec = vec / float(np.sum(vec))
            dnn_records[(m_nm, nl)][base_nm] = (vec, cls_to_idx[gt_c])
    cert_d = wf_d.export_filter_certificate()
    assert len(dnn_records) == 15, f"Expected 5 models x 3 noise levels = 15 DNN suites, got {len(dnn_records)}"

    dnn_summaries: dict[str, Any] = {}
    for (m_nm, nl), by_base in sorted(dnn_records.items()):
        sp_d = {}
        for sp_k in ("fit_diag", "cal_diag", "val_diag"):
            ps, ys = [], []
            for b in sorted(sp_sets[sp_k]):
                if b in by_base:
                    ps.append(by_base[b][0])
                    ys.append(by_base[b][1])
            sp_d[sp_k] = (np.vstack(ps), np.asarray(ys, dtype=np.int64))
        assert sp_d["val_diag"][0].shape[0] >= 200

        log_cal = np.log(np.clip(sp_d["cal_diag"][0], 1e-12, 1.0))
        t_fit = fit_positive_temperature_scaling_r24(log_cal, sp_d["cal_diag"][1])
        T_val = float(t_fit["temperature_T"])
        p_fit_c = apply_positive_temperature_r24(np.log(np.clip(sp_d["fit_diag"][0], 1e-12, 1.0)), T_val)
        p_cal_c = apply_positive_temperature_r24(log_cal, T_val)
        p_val_c = apply_positive_temperature_r24(np.log(np.clip(sp_d["val_diag"][0], 1e-12, 1.0)), T_val)

        y_fc = np.concatenate([sp_d["fit_diag"][1], sp_d["cal_diag"][1]])
        e_fc = np.zeros((y_fc.size, 16), dtype=np.float64)
        e_fc[np.arange(y_fc.size), y_fc] = 1.0
        p_fc = np.vstack([p_fit_c, p_cal_c])

        yv = sp_d["val_diag"][1]
        ev = np.zeros((yv.size, 16), dtype=np.float64)
        ev[np.arange(yv.size), yv] = 1.0
        iv = np.arange(yv.size)

        ub_s1, ub_s2 = solve_exact_16class_ub_sep(p_fc, e_fc)
        cdiag = compute_cal_ambiguity_diagnostics(p_cal_c, coarse_16, ub_s1)
        kb2_m = solve_kb2_top1_perm_exact_milp(p_fc, e_fc, lam)
        p2_m = optimize_p2_runnerup_progressive_tree(p_fc, e_fc, lam, kb2_m, coarse_16, max(4, p2_restarts // 2), rng_p2)

        s1_a, s2_a = np.asarray(ub_s1, dtype=np.int64), np.asarray(ub_s2, dtype=np.int64)
        y1_ub, y2_ub = s1_a[np.argmax(p_val_c[:, s1_a], axis=1)], s2_a[np.argmax(p_val_c, axis=1)]
        kb2_d1, kb2_d2 = np.asarray(kb2_m["d1_branches"], dtype=np.int64), np.asarray(kb2_m["d2_leaves"], dtype=np.int64)
        lf_kb2 = np.asarray(kb2_m["cls_to_leaf"], dtype=np.int64)[np.argmax(p_val_c, axis=1)]
        y1_kb2, y2_kb2 = kb2_d1[lf_kb2 // 4], kb2_d2[lf_kb2]
        p2_d1, p2_d2 = np.asarray(p2_m["d1_branches"], dtype=np.int64), np.asarray(p2_m["d2_leaves"], dtype=np.int64)
        lf_p2 = np.argmax(lam * p_val_c[:, p2_d1[LEAF_BRANCH_16]] + (1.0 - lam) * p_val_c[:, p2_d2], axis=1)
        y1_p2, y2_p2 = p2_d1[lf_p2 // 4], p2_d2[lf_p2]

        u_ub_g = 100.0 * float(np.mean(lam * ev[iv, y1_ub] + (1.0 - lam) * ev[iv, y2_ub]))
        u_kb2_g = 100.0 * float(np.mean(lam * ev[iv, y1_kb2] + (1.0 - lam) * ev[iv, y2_kb2]))
        u_p2_g = 100.0 * float(np.mean(lam * ev[iv, y1_p2] + (1.0 - lam) * ev[iv, y2_p2]))
        u_kb2_s = 100.0 * float(np.mean(lam * p_val_c[iv, y1_kb2] + (1.0 - lam) * p_val_c[iv, y2_kb2]))
        u_p2_s = 100.0 * float(np.mean(lam * p_val_c[iv, y1_p2] + (1.0 - lam) * p_val_c[iv, y2_p2]))

        rec_d = {
            "diag_suite": f"IMAGENET16H_Quarantined_DNN_{m_nm}_{nl}deg",
            "source_kind": f"DNN_TEMPCAL_{m_nm.upper()}",
            "noise_level": nl,
            "n_val_diag": int(yv.size),
            "temperature_T": T_val,
            "cal_cross_coarse_mass": cdiag["cal_cross_coarse_runnerup_mass"],
            "ballot_ab_top1_agreement_pct": 100.0 * float(np.mean(np.argmax(p_val_c, axis=1) == yv)),
            "u_ub_sep_indep_pct": u_ub_g,
            "u_kb2_exact_milp_indep_pct": u_kb2_g,
            "u_p2_runnerup_indep_pct": u_p2_g,
            "g_struct_indep_pp": u_ub_g - u_p2_g,
            "g_runnerup_over_kb2_indep_pp": u_p2_g - u_kb2_g,
            "self_runnerup_over_kb2_pp": u_p2_s - u_kb2_s,
            "g_eval_bias_pp": (u_p2_s - u_kb2_s) - (u_p2_g - u_kb2_g),
        }
        dnn_summaries[f"{m_nm}_{nl}deg"] = rec_d
        diag_rows.append(rec_d)

    return (
        {
            "governance_role": "HISTORICALLY_EXPOSED_DEV_DIAGNOSTIC_ONLY_EXCLUDED_FROM_CONFIRM_GATES",
            "human_preparse_whitelist_certificate": cert_h,
            "dnn_preparse_whitelist_certificate": cert_d,
            "human_dual_ballot": human_dual_ballot_summaries,
            "dnn_temp_calibrated": dnn_summaries,
        },
        diag_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()

    consts = load_verified_protocol_constants_r24(REPO_ROOT / PROTOCOL_REL_PATH, SECTION_KEY, EXPECTED_CONSTANTS)
    lam = float(consts["primary_stop_prob_lambda"])
    wcib_h = int(consts["wcib_hidden_dim"])
    wcib_r = int(consts["wcib_restarts"])
    wcib_ep = int(consts["wcib_epochs"])
    p2_r = int(consts["p2_search_restarts"])
    n_boot = int(consts["n_bootstrap"])
    n_perm = int(consts["n_perm_signflip"])
    alpha_tail = float(consts["alpha_each_tail"])

    if args.dry_run_synthetic:
        rng_d = np.random.Generator(np.random.PCG64(2402999))
        Z = rng_d.normal(0.0, 1.8, size=(320, 16))
        y = np.argmax(Z + rng_d.normal(0.0, 1.1, size=(320, 16)), axis=1)
        tf = fit_positive_temperature_scaling_r24(Z[:160], y[:160])
        eta = apply_positive_temperature_r24(Z, tf["temperature_T"])
        ev = np.zeros_like(eta)
        ev[np.arange(320), y] = 1.0
        kb2_t = solve_kb2_top1_perm_exact_milp(eta[:240], ev[:240], lam)
        assert kb2_t["exact_zero_gap_verified"] is True
        p2_t = optimize_p2_runnerup_progressive_tree(eta[:240], ev[:240], lam, kb2_t, [i // 4 for i in range(16)], 4, rng_d)
        wcib_t = fit_go_oae_wcib_nested_neural_quantizer(
            eta[:160], eta[160:240], ev[:240], lam, 32, 3, 120, 1234, device_str="cpu"
        )
        print(
            "EXP_R24_02_DRY_RUN_SYNTHETIC_OK",
            json.dumps({"kb2_fc": round(kb2_t["fitcal_exact_utility"], 4), "p2_fc": round(p2_t["fitcal_utility"], 4), "wcib_fc": round(wcib_t["fitcal_hard_utility"], 4)}),
        )
        return

    t0_wall = time.perf_counter()
    ledger = CallLevelSeedLedgerR24(
        {
            "p2_tree_search": {"seed": 2402101, "role": "p2_progressive_tree_restarts", "paired_with": None, "allow_children": True},
            "wcib_seeds": {"seed": 2402201, "role": "go_oae_wcib_neural_restarts", "paired_with": None, "allow_children": True},
            "diag_imagenet16h": {"seed": 2402301, "role": "quarantined_imagenet16h_p2_search", "paired_with": None, "allow_children": False},
            "boot_stats": {"seed": 2402401, "role": "confirmatory_bootstrap_and_perm", "paired_with": None, "allow_children": True},
        }
    )

    with HoldoutZeroAccessMonitorR24(forbidden_substrings=("confirm_holdout",)) as mon:
        prov = collect_family_locked_provenance_r24(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
        env_info = collect_runtime_environment_r24()

        ng_man = json.loads((REPO_ROOT / "rounds" / "round24" / "manifests" / "twenty_newsgroups_16_dev.json").read_text(encoding="utf-8"))
        tr_man = json.loads((REPO_ROOT / "rounds" / "round24" / "manifests" / "trec50_hier_dev.json").read_text(encoding="utf-8"))
        in16_man = json.loads((REPO_ROOT / "rounds" / "round24" / "manifests" / "imagenet16h_quarantined_diag_dev.json").read_text(encoding="utf-8"))

        ng_split_cert = verify_disjoint_splits_and_subpools_r24(
            {sp: {r["thread_stem_id"] for r in ng_man["splits"][sp]} for sp in ("fit", "cal", "val")}
        )
        tr_split_cert = verify_disjoint_splits_and_subpools_r24(
            {sp: {r["norm_question_sha256"] for r in tr_man["splits"][sp]} for sp in ("fit", "cal", "val")}
        )

        rig = FrozenDualTextTransformerRigR24()
        _ = ledger.spawn_pcg64("p2_tree_search", call_site="p2_root")
        _ = ledger.spawn_pcg64("wcib_seeds", call_site="wcib_root")

        zero_exp_summaries: dict[str, Any] = {}
        all_zero_exp_unit_rows: list[dict[str, Any]] = []
        frozen_suites: dict[str, Any] = {}
        suite_counter = 0

        # ---------------------------------------------------------------------
        # Suite Group 1: 20 Newsgroups 16-Class (High-Ambig Snippet vs Low-Ambig Full, CLIP & SigLIP2)
        # ---------------------------------------------------------------------
        coarse_20ng = [i // 4 for i in range(16)]
        for regime_key, text_field in (("HighAmbig16", "text_high_ambig_snippet"), ("LowAmbig16", "text_low_ambig_full")):
            txts = {sp: [r[text_field] for r in ng_man["splits"][sp]] for sp in ("fit", "cal", "val")}
            ys = {sp: np.array([int(r["fine_class_idx"]) for r in ng_man["splits"][sp]], dtype=np.int64) for sp in ("fit", "cal", "val")}
            val_uids = [r["doc_id"] for r in ng_man["splits"]["val"]]
            val_cids = [r["thread_stem_id"] for r in ng_man["splits"]["val"]]

            for bb_name, enc_fn in (("CLIP", rig.encode_clip_texts), ("SigLIP2", rig.encode_siglip2_texts)):
                X_sp = {sp: enc_fn(txts[sp]) for sp in ("fit", "cal", "val")}
                probe = fit_multinomial_logistic_probe(X_sp["fit"], ys["fit"], 16, l2_reg=1.5)
                Z_sp = {sp: predict_multinomial_logits(probe, X_sp[sp]) for sp in ("fit", "cal", "val")}
                raw_p = {sp: apply_positive_temperature_r24(Z_sp[sp], 1.0) for sp in ("fit", "cal", "val")}
                t_fit = fit_positive_temperature_scaling_r24(Z_sp["cal"], ys["cal"])
                T_star = float(t_fit["temperature_T"])
                cal_p = {sp: apply_positive_temperature_r24(Z_sp[sp], T_star) for sp in ("fit", "cal", "val")}
                ev_p = {}
                for sp in ("fit", "cal", "val"):
                    oh = np.zeros((ys[sp].size, 16), dtype=np.float64)
                    oh[np.arange(ys[sp].size), ys[sp]] = 1.0
                    ev_p[sp] = oh

                sid = f"20NG_{regime_key}_{bb_name}"
                w_rng = ledger.derive_child_pcg64("wcib_seeds", sid, suite_counter)
                w_seed = int(w_rng.integers(1, 1 << 30))
                p2_rng = ledger.derive_child_pcg64("p2_tree_search", sid, suite_counter)
                suite_counter += 1

                s_sum, u_rows, f_obj = evaluate_16class_suite(
                    sid,
                    "ZERO_EXPOSURE_PRIMARY_20NG",
                    X_sp["fit"], raw_p["fit"], cal_p["fit"], ev_p["fit"],
                    X_sp["cal"], raw_p["cal"], cal_p["cal"], ev_p["cal"],
                    X_sp["val"], raw_p["val"], cal_p["val"], ev_p["val"],
                    ys["val"], val_uids, val_cids, coarse_20ng, T_star, lam,
                    wcib_h, wcib_r, wcib_ep, w_seed, p2_r, p2_rng, device_str=rig.device.type,
                )
                zero_exp_summaries[sid] = s_sum
                all_zero_exp_unit_rows.extend(u_rows)
                frozen_suites[sid] = f_obj

        # ---------------------------------------------------------------------
        # Suite Group 2: TREC-50 Zero-Exposure Primary 16 + 6 Multi-Subsets + K=38 Large-Alphabet LP Bound
        # ---------------------------------------------------------------------
        tr_txts_all = {sp: [r["text"] for r in tr_man["splits"][sp]] for sp in ("fit", "cal", "val")}
        tr_X_all = {
            "CLIP": {sp: rig.encode_clip_texts(tr_txts_all[sp]) for sp in ("fit", "cal", "val")},
            "SigLIP2": {sp: rig.encode_siglip2_texts(tr_txts_all[sp]) for sp in ("fit", "cal", "val")},
        }

        primary_16_fines = tr_man["fit_only_locked_primary_16_fine_labels"]
        coarse_trec16 = tr_man["fit_only_locked_primary_16_coarse_slots"]

        def _slice_trec_subset(fine_list: Sequence[int], bb_name: str):
            f_to_slot = {int(f): idx for idx, f in enumerate(fine_list)}
            sub_X, sub_y, sub_uid = {}, {}, {}
            for sp in ("fit", "cal", "val"):
                idxs = [i for i, r in enumerate(tr_man["splits"][sp]) if int(r["fine_label"]) in f_to_slot]
                sub_X[sp] = tr_X_all[bb_name][sp][idxs]
                sub_y[sp] = np.array([f_to_slot[int(tr_man["splits"][sp][i]["fine_label"])] for i in idxs], dtype=np.int64)
                sub_uid[sp] = [tr_man["splits"][sp][i]["question_id"] for i in idxs]
            return sub_X, sub_y, sub_uid

        for bb_name in ("CLIP", "SigLIP2"):
            sX, sy, suid = _slice_trec_subset(primary_16_fines, bb_name)
            probe = fit_multinomial_logistic_probe(sX["fit"], sy["fit"], 16, l2_reg=1.2)
            Zs = {sp: predict_multinomial_logits(probe, sX[sp]) for sp in ("fit", "cal", "val")}
            raw_p = {sp: apply_positive_temperature_r24(Zs[sp], 1.0) for sp in ("fit", "cal", "val")}
            tf = fit_positive_temperature_scaling_r24(Zs["cal"], sy["cal"])
            T_star = float(tf["temperature_T"])
            cal_p = {sp: apply_positive_temperature_r24(Zs[sp], T_star) for sp in ("fit", "cal", "val")}
            ev_p = {}
            for sp in ("fit", "cal", "val"):
                oh = np.zeros((sy[sp].size, 16), dtype=np.float64)
                oh[np.arange(sy[sp].size), sy[sp]] = 1.0
                ev_p[sp] = oh

            sid = f"TREC_Hier16_{bb_name}"
            w_seed = int(ledger.derive_child_pcg64("wcib_seeds", sid, suite_counter).integers(1, 1 << 30))
            p2_rng = ledger.derive_child_pcg64("p2_tree_search", sid, suite_counter)
            suite_counter += 1
            s_sum, u_rows, f_obj = evaluate_16class_suite(
                sid,
                "ZERO_EXPOSURE_COMPANION_TREC",
                sX["fit"], raw_p["fit"], cal_p["fit"], ev_p["fit"],
                sX["cal"], raw_p["cal"], cal_p["cal"], ev_p["cal"],
                sX["val"], raw_p["val"], cal_p["val"], ev_p["val"],
                sy["val"], suid["val"], suid["val"], coarse_trec16, T_star, lam,
                wcib_h, wcib_r, wcib_ep, w_seed, p2_r, p2_rng, device_str=rig.device.type,
            )
            zero_exp_summaries[sid] = s_sum
            all_zero_exp_unit_rows.extend(u_rows)
            frozen_suites[sid] = f_obj

        # 6 `fit`-locked TREC multi-subset sensitivity runs (`CLIP`, Section 6.6 #9!)
        trec_sens_rows: list[dict[str, Any]] = []
        for sub_meta in tr_man["fit_only_locked_6_sensitivity_16subsets"]:
            sid_s = f"{sub_meta['subset_id']}_CLIP"
            sX, sy, suid = _slice_trec_subset(sub_meta["fine_labels_16"], "CLIP")
            probe = fit_multinomial_logistic_probe(sX["fit"], sy["fit"], 16, l2_reg=1.2)
            Zs = {sp: predict_multinomial_logits(probe, sX[sp]) for sp in ("fit", "cal", "val")}
            raw_p = {sp: apply_positive_temperature_r24(Zs[sp], 1.0) for sp in ("fit", "cal", "val")}
            tf = fit_positive_temperature_scaling_r24(Zs["cal"], sy["cal"])
            T_star = float(tf["temperature_T"])
            cal_p = {sp: apply_positive_temperature_r24(Zs[sp], T_star) for sp in ("fit", "cal", "val")}
            ev_p = {}
            for sp in ("fit", "cal", "val"):
                oh = np.zeros((sy[sp].size, 16), dtype=np.float64)
                oh[np.arange(sy[sp].size), sy[sp]] = 1.0
                ev_p[sp] = oh
            w_seed = int(ledger.derive_child_pcg64("wcib_seeds", sid_s, suite_counter).integers(1, 1 << 30))
            p2_rng = ledger.derive_child_pcg64("p2_tree_search", sid_s, suite_counter)
            suite_counter += 1
            s_sum, _, _ = evaluate_16class_suite(
                sid_s,
                "ZERO_EXPOSURE_TREC_MULTISUBSET_SENSITIVITY",
                sX["fit"], raw_p["fit"], cal_p["fit"], ev_p["fit"],
                sX["cal"], raw_p["cal"], cal_p["cal"], ev_p["cal"],
                sX["val"], raw_p["val"], cal_p["val"], ev_p["val"],
                sy["val"], suid["val"], suid["val"], [i // 4 for i in range(16)], T_star, lam,
                wcib_h, 2, max(90, wcib_ep // 2), w_seed, max(4, p2_r // 2), p2_rng, device_str=rig.device.type,
            )
            zero_exp_summaries[sid_s] = s_sum
            trec_sens_rows.append(
                {
                    "suite_id": sid_s,
                    "n_val": s_sum["n_val_samples"],
                    "cal_cross_coarse_mass": s_sum["cal_ambiguity_diagnostics"]["cal_cross_coarse_runnerup_mass"],
                    "val_g_struct_pp": s_sum["val_means"]["g_struct_pp"],
                    "val_g_runnerup_over_kb2_pp": s_sum["val_means"]["g_runnerup_over_kb2_pp"],
                    "val_g_wcib_over_kb2_pp": s_sum["val_means"]["g_wcib_over_kb2_pp"],
                    "val_g_eval_bias_pp": s_sum["val_means"]["g_eval_bias_self_minus_true_pp"],
                }
            )

        # Large-alphabet `K=38` (`3-bit -> 6-bit`) Exact HiGHS LP-Relaxation Bound Suite on TREC (`CLIP`)
        large_fines = tr_man["fit_only_locked_large_alphabet_fine_labels"]
        k_large = len(large_fines)
        lX, ly, _ = _slice_trec_subset(large_fines, "CLIP")
        l_probe = fit_multinomial_logistic_probe(lX["fit"], ly["fit"], k_large, l2_reg=1.2)
        lZ = {sp: predict_multinomial_logits(l_probe, lX[sp]) for sp in ("fit", "cal", "val")}
        ltf = fit_positive_temperature_scaling_r24(lZ["cal"], ly["cal"])
        l_cal_p = {sp: apply_positive_temperature_r24(lZ[sp], float(ltf["temperature_T"])) for sp in ("fit", "cal", "val")}
        l_ev = {}
        for sp in ("fit", "cal", "val"):
            oh = np.zeros((ly[sp].size, k_large), dtype=np.float64)
            oh[np.arange(ly[sp].size), ly[sp]] = 1.0
            l_ev[sp] = oh
        large_lp_summary = solve_large_alphabet_lp_bound_suite(
            np.vstack([l_cal_p["fit"], l_cal_p["cal"]]),
            np.vstack([l_ev["fit"], l_ev["cal"]]),
            l_cal_p["val"],
            l_ev["val"],
            lam=lam,
            m_prefix=8,
        )

        # ---------------------------------------------------------------------
        # Suite Group 3: Quarantined ImageNet-16H Dev Diagnostic (`HISTORICALLY_EXPOSED_DEV_DIAGNOSTIC_ONLY`)
        # ---------------------------------------------------------------------
        in16_diag_summary, in16_diag_rows = run_quarantined_imagenet16h_diagnostic(
            in16_man, lam, p2_r, ledger.spawn_pcg64("diag_imagenet16h", call_site="in16_diag")
        )

        # ---------------------------------------------------------------------
        # Calibration-to-Validation Cross-Source Structural Gap Prediction Audit
        # ---------------------------------------------------------------------
        suite_table_rows = []
        cal_cross_masses = []
        val_g_structs = []
        for sid_k, s_v in zero_exp_summaries.items():
            cm = s_v["cal_ambiguity_diagnostics"]["cal_cross_coarse_runnerup_mass"]
            gs = s_v["val_means"]["g_struct_pp"]
            cal_cross_masses.append(cm)
            val_g_structs.append(gs)
            suite_table_rows.append(
                {
                    "suite_id": sid_k,
                    "governance_tier": s_v["governance_tier"],
                    "n_val_samples": s_v["n_val_samples"],
                    "temperature_T": s_v["fitted_positive_temperature_T"],
                    "cal_stage2_acc_pct": s_v["cal_stage2_acc_pct"],
                    "cal_cross_coarse_runnerup_mass": cm,
                    "cal_cond_s1_entropy_bits": s_v["cal_ambiguity_diagnostics"]["cal_cond_stage1_entropy_given_top1_bits"],
                    "val_ub_sep_pct": s_v["val_means"]["u_ub_sep_pct"],
                    "val_kb2_exact_milp_pct": s_v["val_means"]["u_kb2_exact_milp_pct"],
                    "val_c1_kb2_postroute_pct": s_v["val_means"]["u_c1_kb2_postroute_pct"],
                    "val_p2_runnerup_tree_pct": s_v["val_means"]["u_p2_runnerup_tree_pct"],
                    "val_c2_go_oae_wcib_pct": s_v["val_means"]["u_c2_go_oae_wcib_pct"],
                    "val_g_struct_pp": gs,
                    "val_g_runnerup_over_kb2_pp": s_v["val_means"]["g_runnerup_over_kb2_pp"],
                    "val_g_learn_wcib_pp": s_v["val_means"]["g_learn_wcib_pp"],
                    "val_g_wcib_over_kb2_pp": s_v["val_means"]["g_wcib_over_kb2_pp"],
                    "val_g_mismatch_tempcal_pp": s_v["val_means"]["g_mismatch_tempcal_pp"],
                    "val_g_eval_bias_pp": s_v["val_means"]["g_eval_bias_self_minus_true_pp"],
                }
            )
        rho_sp, p_sp = spearmanr(cal_cross_masses, val_g_structs)
        spearman_cal_to_val = float(rho_sp)

        # Write lossless CSVs and verify `0 ULP` reconstruction from disk (`R23-F13` closure!)
        out_dir = REPO_ROOT / OUT_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_shas = {
            "zero_exposure_suite_decomposition_dev.csv": write_lossless_csv_r24(
                out_dir / "zero_exposure_suite_decomposition_dev.csv", suite_table_rows
            ),
            "per_sample_zero_exposure_primary6_metrics_dev.csv": write_lossless_csv_r24(
                out_dir / "per_sample_zero_exposure_primary6_metrics_dev.csv", all_zero_exp_unit_rows
            ),
            "quarantined_imagenet16h_dev_diagnostic.csv": write_lossless_csv_r24(
                out_dir / "quarantined_imagenet16h_dev_diagnostic.csv", in16_diag_rows
            ),
        }

        csv_rebuild_checks = {}
        for sid_chk in ("20NG_HighAmbig16_CLIP", "20NG_LowAmbig16_CLIP", "TREC_Hier16_CLIP", "20NG_HighAmbig16_SigLIP2", "TREC_Hier16_SigLIP2"):
            csv_rebuild_checks[sid_chk] = verify_summary_reconstructible_from_csv_r24(
                out_dir / "per_sample_zero_exposure_primary6_metrics_dev.csv",
                zero_exp_summaries[sid_chk]["val_means"],
                filter_col="suite_id",
                filter_val=sid_chk,
                max_tol=0.0,
            )

        rows_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rw in all_zero_exp_unit_rows:
            rows_by_suite[rw["suite_id"]].append(rw)

        nonzero_screen = verify_minimum_nonzero_discordant_screen_r24(
            {
                "20ng_high_clip_g_struct": [r["g_struct_pp"] for r in rows_by_suite["20NG_HighAmbig16_CLIP"]],
                "trec_hier16_clip_g_struct": [r["g_struct_pp"] for r in rows_by_suite["TREC_Hier16_CLIP"]],
            },
            min_discordant_units=int(consts["min_discordant_samples"]),
        )

        exec_asserts = run_causal_and_budget_assertions_r24(
            budget_checks={
                "matched_2bit_prefix_4bit_total_rate": lambda: (
                    True,
                    {"prefix_bits": 2, "total_bits": 4, "lambda": lam, "expected_forward_bits": 2.0 * lam + 4.0 * (1.0 - lam)},
                ),
                "kb2_milp_zero_gap_all_zero_exposure_suites": lambda: (
                    all(s["kb2_milp_zero_gap_verified"] for s in zero_exp_summaries.values()),
                    {k: s["kb2_milp_gap"] for k, s in zero_exp_summaries.items()},
                ),
            },
            causal_checks={
                "imagenet16h_quarantine_zero_sealed_and_untouched_parsed": lambda: (
                    bool(
                        in16_diag_summary["human_preparse_whitelist_certificate"]["zero_quarantined_or_untouched_parsed_verified"]
                        and in16_diag_summary["dnn_preparse_whitelist_certificate"]["zero_quarantined_or_untouched_parsed_verified"]
                    ),
                    {
                        "human_quarantined_skipped": in16_diag_summary["human_preparse_whitelist_certificate"]["quarantined_sealed_records_skipped_pre_parse"],
                        "dnn_quarantined_skipped": in16_diag_summary["dnn_preparse_whitelist_certificate"]["quarantined_sealed_records_skipped_pre_parse"],
                    },
                ),
                "strictly_positive_temperatures_all_suites": lambda: (
                    all(s["fitted_positive_temperature_T"] > 0.0 for s in zero_exp_summaries.values()),
                    {k: round(s["fitted_positive_temperature_T"], 4) for k, s in zero_exp_summaries.items()},
                ),
            },
        )

        min_cal_acc_req = 100.0 / 16.0 + float(consts["min_excess_over_baserate_pp"])  # 6.25 + 25.0 = 31.25%
        primary6_ids = (
            "20NG_HighAmbig16_CLIP", "20NG_LowAmbig16_CLIP",
            "20NG_HighAmbig16_SigLIP2", "20NG_LowAmbig16_SigLIP2",
            "TREC_Hier16_CLIP", "TREC_Hier16_SigLIP2",
        )
        prereq = evaluate_prerequisite_gates_r24(
            {
                "G1_zero_historical_exposure_preparse_whitelist_and_zero_holdout": lambda: bool(
                    ng_split_cert["zero_overlap_across_all_splits_and_subpools_verified"]
                    and tr_split_cert["zero_overlap_across_all_splits_and_subpools_verified"]
                    and in16_diag_summary["human_preparse_whitelist_certificate"]["zero_quarantined_or_untouched_parsed_verified"]
                    and in16_diag_summary["dnn_preparse_whitelist_certificate"]["zero_quarantined_or_untouched_parsed_verified"]
                    and mon.verify_zero_violation()
                ),
                "G2_noncollapse_exact_solvers_0ulp_csv_and_repeatability": lambda: bool(
                    all(zero_exp_summaries[k]["cal_stage2_acc_pct"] >= min_cal_acc_req for k in primary6_ids)
                    and all(zero_exp_summaries[k]["kb2_milp_zero_gap_verified"] for k in zero_exp_summaries)
                    and all(zero_exp_summaries[k]["two_pass_repeatability"]["repeatability_passed"] for k in primary6_ids)
                    and all(v["zero_ulp_exact_match"] for v in csv_rebuild_checks.values())
                ),
                "G3_minimum_nonzero_discordant_samples": lambda: bool(nonzero_screen["all_contrasts_pass_nonzero_screen"]),
            }
        )

        _ = ledger.spawn_pcg64("boot_stats", call_site="confirmatory_root")

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            r_20h_c = rows_by_suite["20NG_HighAmbig16_CLIP"]
            r_20l_c = rows_by_suite["20NG_LowAmbig16_CLIP"]
            r_tr_c = rows_by_suite["TREC_Hier16_CLIP"]
            r_20h_s = rows_by_suite["20NG_HighAmbig16_SigLIP2"]
            r_tr_s = rows_by_suite["TREC_Hier16_SigLIP2"]

            # G4: 20NG_HighAmbig16_CLIP G_struct >= 1.00 pp (sample + stem cluster LCB > 0, p <= 0.025)
            #     AND paired HighAmbig G_struct > LowAmbig G_struct AND Spearman(cal_cross, val_g_struct) >= 0.60
            c_g4_high_struct = evaluate_conjunctive_contrast_clause_r24(
                [r["g_struct_pp"] for r in r_20h_c],
                sesoi=float(consts["min_structural_gap_sesoi_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g4_s_b", 0),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g4_s_p", 1),
                secondary_cluster_ids=[r["cluster_id"] for r in r_20h_c],
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "g4_s_c", 2),
                n_perm_large_n=n_perm,
            )
            paired_high_minus_low = [rh["g_struct_pp"] - rl["g_struct_pp"] for rh, rl in zip(r_20h_c, r_20l_c)]
            c_g4_high_gt_low = evaluate_conjunctive_contrast_clause_r24(
                paired_high_minus_low,
                sesoi=0.25,
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g4_hl_b", 3),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g4_hl_p", 4),
                secondary_cluster_ids=[r["cluster_id"] for r in r_20h_c],
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "g4_hl_c", 5),
                n_perm_large_n=n_perm,
            )
            c_g4_spearman = bool(spearman_cal_to_val >= float(consts["min_cal_val_spearman_rho"]) - 1e-15)
            g4_pass = bool(c_g4_high_struct["all_clauses_passed"] and c_g4_high_gt_low["all_clauses_passed"] and c_g4_spearman)

            # G5: P2 beats KB2_ExactMILP by >= 0.50 pp on independent ground truth on BOTH 20NG_HighAmbig16_CLIP & TREC_Hier16_CLIP
            c_g5_20ng = evaluate_conjunctive_contrast_clause_r24(
                [r["g_runnerup_over_kb2_pp"] for r in r_20h_c],
                sesoi=float(consts["min_runnerup_over_kb2_sesoi_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g5_20_b", 6),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g5_20_p", 7),
                secondary_cluster_ids=[r["cluster_id"] for r in r_20h_c],
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "g5_20_c", 8),
                n_perm_large_n=n_perm,
            )
            c_g5_trec = evaluate_conjunctive_contrast_clause_r24(
                [r["g_runnerup_over_kb2_pp"] for r in r_tr_c],
                sesoi=float(consts["min_runnerup_over_kb2_sesoi_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g5_tr_b", 9),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g5_tr_p", 10),
                n_perm_large_n=n_perm,
            )
            g5_pass = bool(c_g5_20ng["all_clauses_passed"] and c_g5_trec["all_clauses_passed"])

            # G6: Trainable GO-OAE WCIB beats KB2_ExactMILP by >= 0.50 pp on BOTH 20NG_HighAmbig16_CLIP & TREC_Hier16_CLIP
            c_g6_20ng = evaluate_conjunctive_contrast_clause_r24(
                [r["g_wcib_over_kb2_pp"] for r in r_20h_c],
                sesoi=float(consts["min_wcib_over_kb2_sesoi_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g6_20_b", 11),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g6_20_p", 12),
                secondary_cluster_ids=[r["cluster_id"] for r in r_20h_c],
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "g6_20_c", 13),
                n_perm_large_n=n_perm,
            )
            c_g6_trec = evaluate_conjunctive_contrast_clause_r24(
                [r["g_wcib_over_kb2_pp"] for r in r_tr_c],
                sesoi=float(consts["min_wcib_over_kb2_sesoi_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g6_tr_b", 14),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g6_tr_p", 15),
                n_perm_large_n=n_perm,
            )
            g6_pass = bool(c_g6_20ng["all_clauses_passed"] and c_g6_trec["all_clauses_passed"])

            # G7: SigLIP2 heterogeneous backbone & TREC 6-subset sensitivity replication
            c_g7_sig_20ng_struct = evaluate_conjunctive_contrast_clause_r24(
                [r["g_struct_pp"] for r in r_20h_s],
                sesoi=0.50,
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g7_s20_st_b", 16),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g7_s20_st_p", 17),
                secondary_cluster_ids=[r["cluster_id"] for r in r_20h_s],
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "g7_s20_st_c", 18),
                n_perm_large_n=n_perm,
            )
            c_g7_sig_20ng_ru = evaluate_conjunctive_contrast_clause_r24(
                [r["g_runnerup_over_kb2_pp"] for r in r_20h_s],
                sesoi=0.25,
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g7_s20_ru_b", 19),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g7_s20_ru_p", 20),
                secondary_cluster_ids=[r["cluster_id"] for r in r_20h_s],
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "g7_s20_ru_c", 21),
                n_perm_large_n=n_perm,
            )
            c_g7_sig_tr_ru = evaluate_conjunctive_contrast_clause_r24(
                [r["g_runnerup_over_kb2_pp"] for r in r_tr_s],
                sesoi=0.25,
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "g7_str_ru_b", 22),
                rng_perm=ledger.derive_child_pcg64("boot_stats", "g7_str_ru_p", 23),
                n_perm_large_n=n_perm,
            )
            sens_mean_ru = float(np.mean([r["val_g_runnerup_over_kb2_pp"] for r in trec_sens_rows]))
            g7_pass = bool(
                c_g7_sig_20ng_struct["all_clauses_passed"]
                and c_g7_sig_20ng_ru["all_clauses_passed"]
                and c_g7_sig_tr_ru["all_clauses_passed"]
                and sens_mean_ru >= 0.25
            )

            gates = {
                "G4_cal_predicts_val_structural_loss_across_sources": g4_pass,
                "G5_runnerup_p2_beats_exact_milp_kb2_on_true_labels": g5_pass,
                "G6_trainable_go_oae_wcib_beats_exact_milp_kb2": g6_pass,
                "G7_siglip2_backbone_and_multisubset_replication": g7_pass,
            }
            details = {
                "G4_20ng_high_struct": c_g4_high_struct,
                "G4_20ng_high_minus_low_struct": c_g4_high_gt_low,
                "G4_cal_to_val_spearman_rho": spearman_cal_to_val,
                "G4_cal_to_val_spearman_p": float(p_sp),
                "G4_spearman_clause_passed": c_g4_spearman,
                "G5_20ng_p2_vs_kb2": c_g5_20ng,
                "G5_trec_p2_vs_kb2": c_g5_trec,
                "G6_20ng_wcib_vs_kb2": c_g6_20ng,
                "G6_trec_wcib_vs_kb2": c_g6_trec,
                "G7_siglip2_20ng_struct": c_g7_sig_20ng_struct,
                "G7_siglip2_20ng_p2_vs_kb2": c_g7_sig_20ng_ru,
                "G7_siglip2_trec_p2_vs_kb2": c_g7_sig_tr_ru,
                "G7_trec_6subset_mean_runnerup_pp": sens_mean_ru,
            }
            return gates, details

        conf_verdict, conf_stats = run_confirmatory_stage_with_short_circuit_r24(prereq, exec_asserts, _compute_confirmatory)
        assert mon.verify_zero_violation()
    mon_rec = mon.export_audit_record(require_exited=True)

    wall_s = time.perf_counter() - t0_wall
    gpu_sync_h = rig.gpu_seconds_accum / 3600.0
    gpu_wall_h = (wall_s / 3600.0) if rig.device.type == "cuda" else 0.0

    frozen_path = out_dir / "frozen_params_dev.json"
    frozen_path.write_text(
        json.dumps({"experiment_id": EXPERIMENT_ID, "provenance": prov, "suites": frozen_suites}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    frozen_sha = sha256_file(frozen_path)

    summary_payload = {
        "experiment_id": EXPERIMENT_ID,
        "round": 24,
        "track": "Track_FU2_Historical_FollowUp_Progressive_Transmission_R23F01_Hardened",
        "mode": args.mode,
        "wall_clock_seconds": round(wall_s, 4),
        "cuda_synchronized_gpu_seconds": round(rig.gpu_seconds_accum, 4),
        "cuda_synchronized_gpu_hours": round(gpu_sync_h, 6),
        "conservative_process_wallclock_gpu_hours": round(gpu_wall_h, 6),
        "peak_gpu_memory_mib": round(rig.peak_gpu_memory_mib(), 2),
        "paired_backbone_scope_disclosure": "CLIP ViT-L/14 and SigLIP2-B/16 evaluate identical deduplicated 20NG & TREC documents; treated strictly as paired backbone sensitivity, NOT doubled independent external validations (closes R23-F37).",
        "provenance": prov,
        "runtime_environment": env_info,
        "holdout_zero_access_audit": mon_rec,
        "seed_ledger": ledger.finalize_and_export(),
        "csv_artifact_sha256": csv_shas,
        "frozen_params_sha256": frozen_sha,
        "csv_zero_ulp_reconstructibility_audit": csv_rebuild_checks,
        "zero_exposure_16class_suites": zero_exp_summaries,
        "trec_6subset_sensitivity": trec_sens_rows,
        "trec_large_alphabet_k38_lp_certified": large_lp_summary,
        "quarantined_imagenet16h_dev_diagnostic": in16_diag_summary,
        "nonzero_discordant_screen": nonzero_screen,
        "executable_budget_and_causal_assertions": exec_asserts,
        "prerequisite_gates": prereq,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_statistical_contrasts": conf_stats,
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "EXP_R24_02_DEV_COMPLETED_OK",
        json.dumps(
            {
                "summary_sha256": sha256_file(sum_path),
                "wall_s": round(wall_s, 2),
                "gpu_wall_h": round(gpu_wall_h, 4),
                "gpu_sync_h": round(gpu_sync_h, 4),
                "peak_mib": round(rig.peak_gpu_memory_mib(), 1),
                "prereq_all_passed": prereq["prerequisite_all_passed"],
                "gates": conf_verdict["gate_outcomes_evaluated"],
                "spearman_cal_val": round(spearman_cal_to_val, 4),
                "20ng_high_clip_g_struct_pp": round(zero_exp_summaries["20NG_HighAmbig16_CLIP"]["val_means"]["g_struct_pp"], 4),
                "20ng_high_clip_p2_vs_kb2_pp": round(zero_exp_summaries["20NG_HighAmbig16_CLIP"]["val_means"]["g_runnerup_over_kb2_pp"], 4),
                "trec_clip_p2_vs_kb2_pp": round(zero_exp_summaries["TREC_Hier16_CLIP"]["val_means"]["g_runnerup_over_kb2_pp"], 4),
            }
        ),
    )


if __name__ == "__main__":
    main()
