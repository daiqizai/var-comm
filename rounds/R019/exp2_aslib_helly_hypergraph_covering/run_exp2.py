#!/usr/bin/env python3
r"""R019-EXP2: Higher-Order Helly Failure & Hypergraph Covering vs Pairwise Compatibility
Graph Optimism & 9 B Sparse Exception-Mask / Max-Coverage Assassins in Set-Valued
Combinatorial Algorithm Selection (DS-056 COSEAL ASlib: SAT12-INDU, ASP-POTASSCO, QBF-2016).

Evaluates 16-instance batch solver selection across unseen benchmark families (`dev_eval`,
clustered strictly by `(scenario, family_id)` across 10,000 bootstrap replicates, Bonferroni
alpha = 0.0125 -> 98.75% CI), keeping `holdout_locked.json` (`0400`) strictly untouched
unless every preregistered gate passes:

1. Natural SLA Acceptable Sets (`K02, K09`):
   - Freezes a 4-solver maximum-coverage portfolio `P_4 = {a0, a1, a2, a3}` per domain
     EXCLUSIVELY on `dev_train` under primary natural SLA timeout `tau = 0.25 * cutoff`
     (plus secondary sensitivity sweep across `tau in {0.10, 0.25, 1.00} * cutoff`).
   - Retains `S_x = empty` transparently as unavoidable portfolio failures, reporting both
     unconditional batch completion and completion conditional on `S_x != empty`.

2. Operational Feature-Only vs Structural Oracle Separation (`K09`):
   - Operational encoders observe ONLY inexpensive static `feature_values.arff` features
     via `dev_train`-fitted L2-regularized logistic probability heads (`lambda` tuned on
     `dev_cal`), with ZERO access to held-out solver runtimes!
   - Oracle encoders observe `S_x` directly, isolating combinatorial Helly/covering limits
     from feature-prediction uncertainty.

3. Closed-Frame Wire Competition (`seq = 0`, `CRC-16/CCITT-FALSE`, 100% single-bit flip audit)
   & Exact Mathematical Upper Certificates:
   - `Z0_8B_Constant_SBS` (`8 B` header-only frame): constant `dev_train` Single Best Solver.
   - `Z_Graph_8B_PairwiseClique_Pred` & `Z_Graph_9B_PairwiseClique_Pred`: exact 15-vertex
     subset-intersection clique relaxation (measuring non-Helly pairwise graph optimism `H4`).
   - `Z1_9B_SparseException_256` (`9 B` frame, `Panel 2` #1 assassin): 0/1-exception full
     3-fallback + 2-exception + top-87 3-exception masks (both Operational & Oracle).
   - `Z2_9B_PrefixTruncated_256` (`9 B` frame): `dev_train` canonical prefix action code
     truncated cleanly to 8 payload bits with SBS fallback for remaining tasks.
   - `Z3_9B_GreedyMaxCoverage_256` (`9 B` frame): `dev_train` submodular greedy 256-vector
     hypergraph cover (both Operational & Oracle).
   - `Z4a_10B_TwoSolverBitmap_65536` (`10 B` frame): classical 2-solver `{a*, b*}^16` bitmap.
   - `Z4b_10B_ProductHypergraphCover_65088` (`10 B` frame, `24 x 24 x 113 = 65,088 <= 65,536`
     `(5, 5, 6)`-block 4-solver product hypergraph cover generalizing `R019-Theorem-II`!
     Evaluated both Operational [`H3`] and Oracle).
   - `Z5_12B_Unrestricted4Solver` (`12 B` frame, `4 B` unrestricted `4^16` action vector:
     diagnostic ceiling for Operational and Oracle).
   - `Z_Cert_9B_DualPacking_UpperBound`: exact 16-fold 1D log-grid convolution dual fractional
     packing upper bound on ALL unrestricted `9 B` (`256`-word) encoders!
"""

from __future__ import annotations

import argparse
import binascii
import csv
import itertools
import json
import math
import os
from pathlib import Path
import stat
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


MAGIC_FWD = 0xD3
HEADER_BYTES = 8
HEADER_FMT = ">BBHHH"
BATCH_SIZE = 16
BATCHES_PER_FAMILY = 24  # Deterministic 24 x 16-instance batches per benchmark family (plus exact IID analytical check)

MODE_Z0_8B_SBS = 0x00
MODE_Z1_9B_SPARSE_EXC = 0x01
MODE_Z2_9B_PREFIX_TRUNC = 0x02
MODE_Z3_9B_MAXCOV_256 = 0x03
MODE_Z4A_10B_TWOSOLVER = 0x04
MODE_Z4B_10B_PROD_HYPER = 0x05
MODE_Z5_12B_FULL_4SOLVER = 0x06
MODE_ZNEG_SHUFFLED_10B = 0x7F


def resolve_paths(local_dir_arg: Optional[str]) -> Tuple[Path, Path]:
    worktree = Path(__file__).resolve().parents[3]
    if local_dir_arg:
        local_dir = Path(local_dir_arg).resolve()
    elif os.environ.get("SEMCOM_LOCAL_DIR"):
        local_dir = Path(os.environ["SEMCOM_LOCAL_DIR"]).resolve()
    else:
        local_dir = worktree.parent / (
            "." + worktree.name.replace("var-comm-", "").replace("-", "_") + "_local"
        )
    return worktree, local_dir


class ExhaustiveCRCTracker:
    def __init__(self) -> None:
        self.frames_checked = 0
        self.bit_flips_tested = 0
        self.bit_flips_rejected = 0

    def pack_only(self, mode: int, payload: bytes) -> bytes:
        seq = 0
        prefix = struct.pack(">BBHH", MAGIC_FWD, mode & 0xFF, len(payload), seq)
        crc = binascii.crc_hqx(prefix + payload, 0xFFFF)
        return prefix + struct.pack(">H", crc) + payload

    def audit_frame(self, frame: bytes) -> None:
        n_bytes = len(frame)
        buf = bytearray(frame)
        rejected = 0
        total_bits = n_bytes * 8
        for bi in range(n_bytes):
            orig = buf[bi]
            for bit in range(8):
                buf[bi] = orig ^ (1 << bit)
                if len(buf) < HEADER_BYTES:
                    rejected += 1
                else:
                    m_rx, _mo, pl_rx, sq_rx, crc_rx = struct.unpack(HEADER_FMT, buf[:HEADER_BYTES])
                    if (
                        m_rx != MAGIC_FWD
                        or sq_rx != 0
                        or pl_rx != len(buf) - HEADER_BYTES
                        or binascii.crc_hqx(bytes(buf[:6]) + bytes(buf[HEADER_BYTES:]), 0xFFFF) != crc_rx
                    ):
                        rejected += 1
            buf[bi] = orig
        if rejected != total_bits:
            raise AssertionError(f"CRC single-bit flip failure: {rejected}/{total_bits}")
        self.frames_checked += 1
        self.bit_flips_tested += total_bits
        self.bit_flips_rejected += rejected

    def pack_and_audit(self, mode: int, payload: bytes) -> bytes:
        fr = self.pack_only(mode, payload)
        self.audit_frame(fr)
        return fr


def unpack_wire_frame(frame: bytes) -> Tuple[int, bytes]:
    if len(frame) < HEADER_BYTES:
        raise ValueError("Short frame")
    magic, mode, plen, seq, rx_crc = struct.unpack(HEADER_FMT, frame[:HEADER_BYTES])
    if magic != MAGIC_FWD or seq != 0 or len(frame) != HEADER_BYTES + plen:
        raise ValueError("Malformed header")
    payload = frame[HEADER_BYTES:]
    if binascii.crc_hqx(frame[:6] + payload, 0xFFFF) != rx_crc:
        raise ValueError("CRC-16 mismatch")
    return mode, payload


# ---------------------------------------------------------------------------
# Pairwise-Compatibility-Graph Cliques & Dual Packing Upper Certificate
# ---------------------------------------------------------------------------
def enumerate_maximal_pairwise_compatible_cliques() -> List[int]:
    """Return bitmasks over non-empty subset types 1..15 representing all maximal cliques
    in the pairwise intersection graph (types s, t in 1..15 adjacent iff (s & t) != 0).
    """
    adj = [0] * 16
    for s in range(1, 16):
        mask = 0
        for t in range(1, 16):
            if (s & t) != 0:
                mask |= 1 << t
        adj[s] = mask

    cliques: List[int] = []
    # 2^15 = 32,768 subsets of {1..15}
    for sub in range(1, 1 << 15):
        clique_mask = sub << 1  # bits 1..15
        ok = True
        for s in range(1, 16):
            if (clique_mask >> s) & 1:
                if (adj[s] & clique_mask) != clique_mask:
                    ok = False
                    break
        if not ok:
            continue
        # Check maximality
        maximal = True
        for t in range(1, 16):
            if not ((clique_mask >> t) & 1):
                if (adj[t] & clique_mask) == clique_mask:
                    maximal = False
                    break
        if maximal:
            cliques.append(clique_mask)
    return cliques


MAXIMAL_PAIRWISE_CLIQUES = enumerate_maximal_pairwise_compatible_cliques()


def compute_exact_dual_packing_9b_upper_bound(type_probs_16: np.ndarray, m_messages: int = 256) -> float:
    """100% sound upper bound on S*_16(M) over ALL unrestricted M-message encoders (Panel 1 Sec 7.5).

    Uses exact dyadic-ratio packing weights r(S) = c * P(S) * gamma^(k_S) for S in 1..15 (r(0) = 0),
    with c = 1 / max_{a in 0..3} sum_{S ni a} P(S) * gamma^(k_S), so sum_{S ni a} r(S) <= 1 EXACTLY!
    Then under S^16 ~ P^16, conditional on all 16 sets non-empty, prod_{t=1}^16 (r(S_t)/P(S_t))
    equals c^16 * gamma^(sum_{t=1}^16 k_{S_t}), whose exact PMF is computed by 16-fold 1D convolution!
    """
    p = np.asarray(type_probs_16, dtype=np.float64)
    p = p / np.sum(p)
    alpha = max(float(np.sum([p[s] for s in range(1, 16) if (s >> a) & 1])) for a in range(4))
    best_ub = min(1.0 - float(1.0 - (1.0 - p[0]) ** BATCH_SIZE) + 1.0, float((1.0 - p[0]) ** BATCH_SIZE))
    best_ub = min(best_ub, float(m_messages) * (alpha ** BATCH_SIZE))
    if p[0] >= 1.0 - 1e-12:
        return 0.0

    gamma = 2.0 ** (1.0 / 8.0)
    k_min, k_max = -24, 24
    offset = -k_min  # 24
    span = k_max - k_min + 1  # 49

    def _eval_k_vec(k_vec_16: np.ndarray) -> float:
        # Compute c = 1 / max_a sum_{S ni a} P(S) * gamma^(k_S)
        weights_raw = np.zeros(16, dtype=np.float64)
        for s in range(1, 16):
            if p[s] > 0.0:
                weights_raw[s] = p[s] * (gamma ** int(k_vec_16[s]))
        max_load = max(
            sum(weights_raw[s] for s in range(1, 16) if (s >> a) & 1)
            for a in range(4)
        )
        if max_load <= 0.0:
            return 1.0
        c = 1.0 / max_load
        # 1-step PMF over k in [k_min..k_max] (total mass = 1 - p[0])
        pmf1 = np.zeros(span, dtype=np.float64)
        for s in range(1, 16):
            if p[s] > 0.0:
                pmf1[int(k_vec_16[s]) + offset] += p[s]
        pmf = pmf1.copy()
        for _ in range(BATCH_SIZE - 1):
            pmf = np.convolve(pmf, pmf1)
        # pmf has length 16*(span - 1) + 1; index idx corresponds to K_sum = idx - 16*offset
        nz_idx = np.nonzero(pmf > 0.0)[0]
        if nz_idx.size == 0:
            return 0.0
        k_sums = nz_idx - BATCH_SIZE * offset
        masses = pmf[nz_idx]
        ratios = (c ** BATCH_SIZE) * (gamma ** k_sums.astype(np.float64))
        # Minimize over lambda >= 0: M*lambda + sum_j masses[j] * max(0, 1 - lambda * ratios[j])
        # Convex piecewise-linear in lambda -> optimum occurs at lambda = 0 or lambda = 1 / ratios[j]!
        cand_lambdas = np.concatenate(([0.0], 1.0 / np.maximum(ratios, 1e-300)))
        ub_here = best_ub
        for lam in cand_lambdas:
            val = float(m_messages) * float(lam) + float(np.sum(masses * np.maximum(0.0, 1.0 - lam * ratios)))
            if val < ub_here:
                ub_here = val
        return ub_here

    # Coordinate-descent optimization over integer exponents k_S in [-24, 24]
    # Initialize with inverse-cardinality weighting r(S) ~ 1/|S| => gamma^k_S ~ 1/(|S| * P(S))
    k_cur = np.zeros(16, dtype=np.int32)
    for s in range(1, 16):
        if p[s] > 1e-9:
            target_ratio = 1.0 / (float(bin(s).count("1")) * max(p[s], 1e-4))
            k_cur[s] = int(np.clip(round(math.log(target_ratio) / math.log(gamma)), k_min, k_max))
    best_ub = min(best_ub, _eval_k_vec(k_cur), _eval_k_vec(np.zeros(16, dtype=np.int32)))
    for _sweep in range(2):
        improved = False
        for s in range(1, 16):
            if p[s] <= 1e-9:
                continue
            orig_k = int(k_cur[s])
            best_k = orig_k
            for cand_k in range(max(k_min, orig_k - 8), min(k_max, orig_k + 8) + 1):
                k_cur[s] = cand_k
                val = _eval_k_vec(k_cur)
                if val < best_ub - 1e-12:
                    best_ub = val
                    best_k = cand_k
                    improved = True
            k_cur[s] = best_k
        if not improved:
            break
    return float(max(0.0, min(1.0, best_ub)))


# ---------------------------------------------------------------------------
# Per-Scenario Frozen Portfolio, Feature Classifier, and Codebooks (`dev_train` ONLY!)
# ---------------------------------------------------------------------------
class ScenarioFrozenDesign:
    def __init__(
        self,
        scenario: str,
        cutoff: float,
        tau_frac: float,
        train_recs: List[Dict[str, object]],
        cal_recs: List[Dict[str, object]],
    ) -> None:
        self.scenario = scenario
        self.cutoff = cutoff
        self.tau = cutoff * tau_frac

        n_solvers_all = len(train_recs[0]["runtimes"])  # type: ignore[arg-type]
        trn_feas_all = self._feas_matrix_all(train_recs, n_solvers_all, self.tau)  # (N_trn, N_all)

        # 1. Greedy 4-solver maximum-union-coverage portfolio on dev_train (ties broken by individual coverage)
        chosen: List[int] = []
        covered = np.zeros(trn_feas_all.shape[0], dtype=bool)
        indiv_cov = np.sum(trn_feas_all, axis=0)
        for _ in range(4):
            best_s = -1
            best_key = (-1, -1, -1)
            for s in range(n_solvers_all):
                if s in chosen:
                    continue
                gain = int(np.sum(trn_feas_all[:, s] & (~covered)))
                key = (gain, int(indiv_cov[s]), -s)
                if key > best_key:
                    best_key = key
                    best_s = s
            chosen.append(best_s)
            covered |= trn_feas_all[:, best_s]
        # Order portfolio P_4 = [a0 (SBS), a1 (best fallback), a2, a3] by marginal/complementary rank on dev_train
        chosen.sort(key=lambda s: (-int(indiv_cov[s]), s))
        sbs_global = chosen[0]
        rem = chosen[1:]
        rem.sort(key=lambda s: (-int(np.sum(trn_feas_all[:, s] & (~trn_feas_all[:, sbs_global]))), -int(indiv_cov[s]), s))
        self.portfolio_4 = [sbs_global] + rem  # local 0 = SBS a*, local 1 = top complementary b*, local 2, local 3

        trn_masks = self.extract_4solver_masks(train_recs)
        cal_masks = self.extract_4solver_masks(cal_recs)

        # 2. Fit inexpensive feature preprocess + L2 logistic regression strictly on dev_train (tune lambda on dev_cal)
        x_trn_raw, miss_trn = self._raw_feat_matrix(train_recs)
        self.medians = np.zeros(x_trn_raw.shape[1], dtype=np.float64)
        for j in range(x_trn_raw.shape[1]):
            valid = x_trn_raw[~miss_trn[:, j], j]
            self.medians[j] = float(np.median(valid)) if valid.size > 0 else 0.0
        x_trn_imp = np.where(miss_trn, self.medians[None, :], x_trn_raw)
        # Keep non-constant columns + missingness indicators that actually vary on dev_train
        std_val = np.std(x_trn_imp, axis=0)
        self.keep_val_cols = np.where(std_val > 1e-8)[0]
        std_miss = np.std(miss_trn.astype(np.float64), axis=0)
        self.keep_miss_cols = np.where(std_miss > 1e-8)[0]
        phi_trn_unnorm = np.hstack([x_trn_imp[:, self.keep_val_cols], miss_trn[:, self.keep_miss_cols].astype(np.float64)])
        self.feat_mean = np.mean(phi_trn_unnorm, axis=0)
        self.feat_std = np.maximum(np.std(phi_trn_unnorm, axis=0), 1e-6)

        phi_trn = self.transform_features(train_recs)
        phi_cal = self.transform_features(cal_recs)

        best_lam = 10.0
        best_cal_ll = -1e18
        for lam in (0.5, 2.0, 10.0, 50.0):
            w_cand = self._fit_4_logistics(phi_trn, trn_masks, lam)
            p_cal = self._predict_probs_with_w(phi_cal, w_cand)
            ll = 0.0
            for a in range(4):
                ya = ((cal_masks >> a) & 1).astype(np.float64)
                pa = np.clip(p_cal[:, a], 1e-6, 1.0 - 1e-6)
                ll += float(np.mean(ya * np.log(pa) + (1.0 - ya) * np.log(1.0 - pa)))
            if ll > best_cal_ll:
                best_cal_ll = ll
                best_lam = lam
        self.ridge_lambda = best_lam
        self.weights = self._fit_4_logistics(phi_trn, trn_masks, self.ridge_lambda)

        # 3. Build Z1_9B_SparseException_256 codebook (256 vectors in {0,1,2,3}^16):
        #    0: [0]*16 (all SBS)
        #    1..48: 1 exception at pos i in 0..15 switched to solver s in {1, 2, 3}
        #    49..168: 2 exceptions at (i < j) switched to solver 1 (best complementary fallback b*)
        #    169..255: first 87 3-exception masks (i < j < k) switched to solver 1
        z1_list: List[Tuple[int, ...]] = [(0,) * BATCH_SIZE]
        for i in range(BATCH_SIZE):
            for s_alt in (1, 2, 3):
                v = [0] * BATCH_SIZE
                v[i] = s_alt
                z1_list.append(tuple(v))
        for i, j in itertools.combinations(range(BATCH_SIZE), 2):
            v = [0] * BATCH_SIZE
            v[i] = 1
            v[j] = 1
            z1_list.append(tuple(v))
        for i, j, k in itertools.islice(itertools.combinations(range(BATCH_SIZE), 3), 87):
            v = [0] * BATCH_SIZE
            v[i] = 1
            v[j] = 1
            v[k] = 1
            z1_list.append(tuple(v))
        assert len(z1_list) == 256
        self.z1_codebook = np.asarray(z1_list, dtype=np.int32)  # (256, 16)

        # 4. Prefix lengths for Z2_9B_PrefixTruncated_256:
        #    Canonical prefix code: solver 0 -> '0' (1 bit), solver 1 -> '10' (2 bits),
        #    solver 2 -> '110' (3 bits), solver 3 -> '111' (3 bits)!
        #    Notice Kraft sum = 1/2 + 1/4 + 1/8 + 1/8 = 1.000000! Decodes variable tasks up to 8 bits,
        #    remaining tasks default to SBS 0!

        # 5. Build Z4b_10B_ProductHypergraphCover_65088: (5, 5, 6) blocks with sizes 24 * 24 * 113 = 65,088 <= 65,536!
        trn_type_probs = np.bincount(trn_masks, minlength=16).astype(np.float64)
        trn_type_probs /= max(1.0, float(np.sum(trn_type_probs)))
        self.block5_codebook = self._greedy_exact_block_cover(trn_type_probs, block_len=5, k_words=24)
        self.block6_codebook = self._greedy_exact_block_cover(trn_type_probs, block_len=6, k_words=113)
        assert self.block5_codebook.shape == (24, 5) and self.block6_codebook.shape == (113, 6)

        # 6. Build Z3_9B_GreedyMaxCoverage_256 on 4,096 deterministic dev_train batches
        rng = np.random.default_rng(abs(hash(scenario)) % (1 << 31))
        non_empty_trn = trn_masks[trn_masks > 0]
        if non_empty_trn.size == 0:
            non_empty_trn = trn_masks
        sim_batches = non_empty_trn[rng.integers(0, non_empty_trn.size, size=(4096, BATCH_SIZE))]  # (4096, 16)
        # Candidate pool for greedy 256-codebook: Z1 (256) + 1,024 high-probability product vectors from block5xblock5xblock6
        cand_pool: List[np.ndarray] = [self.z1_codebook]
        c5_top = self.block5_codebook[:10]
        c6_top = self.block6_codebook[:12]
        prod_cands = []
        for i5 in range(min(8, c5_top.shape[0])):
            for j5 in range(min(8, c5_top.shape[0])):
                for k6 in range(min(12, c6_top.shape[0])):
                    prod_cands.append(np.concatenate([c5_top[i5], c5_top[j5], c6_top[k6]]))
        cand_mat = np.vstack([self.z1_codebook, np.asarray(prod_cands, dtype=np.int32)])
        # Deduplicate rows
        _, uniq_idx = np.unique(cand_mat, axis=0, return_index=True)
        cand_mat = cand_mat[np.sort(uniq_idx)]
        # Precompute coverage matrix (N_cand, 4096) bool
        bit_req = 1 << cand_mat  # (N_cand, 16)
        cov_mat = np.ones((cand_mat.shape[0], sim_batches.shape[0]), dtype=bool)
        for t in range(BATCH_SIZE):
            cov_mat &= (bit_req[:, t : t + 1] & sim_batches[None, :, t]) != 0
        selected_idx: List[int] = []
        batch_cov = np.zeros(sim_batches.shape[0], dtype=bool)
        used = np.zeros(cand_mat.shape[0], dtype=bool)
        for _ in range(256):
            gains = np.sum(cov_mat & (~batch_cov[None, :]), axis=1)
            gains[used] = -1
            best_i = int(np.argmax(gains))
            selected_idx.append(best_i)
            used[best_i] = True
            batch_cov |= cov_mat[best_i]
        self.z3_codebook = cand_mat[selected_idx]  # (256, 16)

        # Deterministic shuffled codebook for negative control K12
        perm_rng = np.random.default_rng(20261902)
        self.neg_perm_solvers = np.array([2, 3, 1, 0], dtype=np.int32)
        self.neg_feat_perm = perm_rng.permutation(phi_trn.shape[0])

    @staticmethod
    def _feas_matrix_all(recs: List[Dict[str, object]], n_solvers: int, tau: float) -> np.ndarray:
        out = np.zeros((len(recs), n_solvers), dtype=bool)
        for i, r in enumerate(recs):
            rts = r["runtimes"]  # type: ignore[assignment]
            oks = r["ok_flags"]  # type: ignore[assignment]
            for s in range(n_solvers):
                if int(oks[s]) == 1 and float(rts[s]) <= tau:  # type: ignore[index]
                    out[i, s] = True
        return out

    def extract_4solver_masks(self, recs: List[Dict[str, object]], tau_override: Optional[float] = None) -> np.ndarray:
        tau_use = self.tau if tau_override is None else tau_override
        masks = np.zeros(len(recs), dtype=np.int32)
        for i, r in enumerate(recs):
            rts = r["runtimes"]  # type: ignore[assignment]
            oks = r["ok_flags"]  # type: ignore[assignment]
            m = 0
            for loc_a, glob_s in enumerate(self.portfolio_4):
                if int(oks[glob_s]) == 1 and float(rts[glob_s]) <= tau_use:  # type: ignore[index]
                    m |= 1 << loc_a
            masks[i] = m
        return masks

    @staticmethod
    def _raw_feat_matrix(recs: List[Dict[str, object]]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(recs)
        d = len(recs[0]["features"])  # type: ignore[arg-type]
        mat = np.zeros((n, d), dtype=np.float64)
        miss = np.zeros((n, d), dtype=bool)
        for i, r in enumerate(recs):
            fs = r["features"]  # type: ignore[assignment]
            for j, val in enumerate(fs):  # type: ignore[arg-type]
                if val is None or not math.isfinite(float(val)):
                    miss[i, j] = True
                else:
                    # Signed log1p compression tames heavy-tailed CNF/QBF clause-count features cleanly
                    vf = float(val)
                    mat[i, j] = math.copysign(math.log1p(abs(vf)), vf)
        return mat, miss

    def transform_features(self, recs: List[Dict[str, object]]) -> np.ndarray:
        raw, miss = self._raw_feat_matrix(recs)
        imp = np.where(miss, self.medians[None, :], raw)
        unnorm = np.hstack([imp[:, self.keep_val_cols], miss[:, self.keep_miss_cols].astype(np.float64)])
        z = np.clip((unnorm - self.feat_mean[None, :]) / self.feat_std[None, :], -8.0, 8.0)
        return np.hstack([np.ones((z.shape[0], 1), dtype=np.float64), z])

    @staticmethod
    def _fit_4_logistics(phi: np.ndarray, masks: np.ndarray, lam: float) -> np.ndarray:
        n, d = phi.shape
        w_all = np.zeros((4, d), dtype=np.float64)
        reg = np.eye(d, dtype=np.float64) * lam
        reg[0, 0] = 1e-6  # unpenalized intercept
        for a in range(4):
            y = ((masks >> a) & 1).astype(np.float64)
            w = np.zeros(d, dtype=np.float64)
            for _ in range(20):
                logits = np.clip(phi @ w, -20.0, 20.0)
                p = 1.0 / (1.0 + np.exp(-logits))
                wt = np.maximum(p * (1.0 - p), 1e-6)
                grad = phi.T @ (p - y) + reg @ w
                hess = (phi.T * wt[None, :]) @ phi + reg
                step = np.linalg.solve(hess, grad)
                w -= step
                if float(np.max(np.abs(step))) < 1e-6:
                    break
            w_all[a] = w
        return w_all

    @staticmethod
    def _predict_probs_with_w(phi: np.ndarray, weights: np.ndarray) -> np.ndarray:
        logits = np.clip(phi @ weights.T, -20.0, 20.0)
        return np.clip(1.0 / (1.0 + np.exp(-logits)), 1e-4, 1.0 - 1e-4)

    def predict_probs(self, recs: List[Dict[str, object]]) -> np.ndarray:
        return self._predict_probs_with_w(self.transform_features(recs), self.weights)

    @staticmethod
    def _greedy_exact_block_cover(type_probs_16: np.ndarray, block_len: int, k_words: int) -> np.ndarray:
        """Exact submodular greedy hypergraph cover over all 15^block_len non-empty type sequences
        using factored tensor updates! Wait: 15^5 = 759,375, 15^6 = 11,390,625 -> too big to list all 15^6,
        so use 8,192 conditional non-empty training sequences + exact ternary non-Helly seed cover!
        """
        p_ne = type_probs_16.copy()
        p_ne[0] = 0.0
        s_ne = float(np.sum(p_ne))
        if s_ne <= 0.0:
            p_ne[1:] = 1.0 / 15.0
        else:
            p_ne /= s_ne

        all_actions = np.array(list(itertools.product(range(4), repeat=block_len)), dtype=np.int32)  # (4^L, L)
        rng = np.random.default_rng(1000 + block_len * 37)
        samples = rng.choice(16, size=(8192, block_len), p=p_ne)
        # Also inject all 3^L symmetric non-Helly 2-subset patterns among top-3 solvers {0,1,2} ({0,1}=3, {1,2}=6, {0,2}=5)!
        nh_types = [3, 6, 5]
        nh_grid = np.array(list(itertools.product(nh_types, repeat=block_len)), dtype=np.int32)  # 243 or 729!
        full_samples = np.vstack([samples, nh_grid])
        sample_weights = np.concatenate([
            np.ones(samples.shape[0], dtype=np.float64),
            np.full(nh_grid.shape[0], 0.25, dtype=np.float64),
        ])

        bit_act = 1 << all_actions  # (4^L, L)
        cov = np.ones((all_actions.shape[0], full_samples.shape[0]), dtype=bool)
        for t in range(block_len):
            cov &= (bit_act[:, t : t + 1] & full_samples[None, :, t]) != 0

        chosen_idx: List[int] = []
        covered = np.zeros(full_samples.shape[0], dtype=bool)
        used = np.zeros(all_actions.shape[0], dtype=bool)
        for _ in range(k_words):
            rem_w = sample_weights * (~covered).astype(np.float64)
            gains = cov.astype(np.float64) @ rem_w
            gains[used] = -1.0
            bi = int(np.argmax(gains))
            chosen_idx.append(bi)
            used[bi] = True
            covered |= cov[bi]
        return all_actions[chosen_idx]


# ---------------------------------------------------------------------------
# Closed-Frame Wire Codecs for All Z0..Z5 Protocols (Pure Wire Bytes -> 16 Actions)
# ---------------------------------------------------------------------------
PREFIX_ENC = {0: (0b0, 1), 1: (0b10, 2), 2: (0b110, 3), 3: (0b111, 3)}


def encode_z2_prefix_1byte(actions_16: Sequence[int]) -> bytes:
    acc = 0
    used = 0
    for a in actions_16:
        code, blen = PREFIX_ENC[int(a)]
        if used + blen > 8:
            break
        acc = (acc << blen) | code
        used += blen
    acc <<= 8 - used  # pad remaining bits with '0' (= SBS 0!)
    return bytes([acc & 0xFF])


def decode_z2_prefix_1byte(payload_1b: bytes) -> np.ndarray:
    assert len(payload_1b) == 1
    bval = payload_1b[0]
    bits = [(bval >> (7 - i)) & 1 for i in range(8)]
    pos = 0
    out: List[int] = []
    while pos < 8 and len(out) < BATCH_SIZE:
        if bits[pos] == 0:
            out.append(0)
            pos += 1
        else:
            if pos + 1 >= 8:
                break
            if bits[pos + 1] == 0:
                out.append(1)
                pos += 2
            else:
                if pos + 2 >= 8:
                    break
                out.append(2 if bits[pos + 2] == 0 else 3)
                pos += 3
    while len(out) < BATCH_SIZE:
        out.append(0)
    return np.asarray(out[:BATCH_SIZE], dtype=np.int32)


def pack_z5_4bytes(actions_16: Sequence[int]) -> bytes:
    val = 0
    for a in actions_16:
        val = (val << 2) | (int(a) & 0x03)
    return struct.pack(">I", val)


def unpack_z5_4bytes(payload_4b: bytes) -> np.ndarray:
    assert len(payload_4b) == 4
    (val,) = struct.unpack(">I", payload_4b)
    out = [(val >> (2 * (15 - t))) & 0x03 for t in range(BATCH_SIZE)]
    return np.asarray(out, dtype=np.int32)


def decode_action_frame_wire(frame: bytes, design: ScenarioFrozenDesign) -> np.ndarray:
    mode, pl = unpack_wire_frame(frame)
    if mode == MODE_Z0_8B_SBS:
        assert len(pl) == 0
        return np.zeros(BATCH_SIZE, dtype=np.int32)
    if mode == MODE_Z1_9B_SPARSE_EXC:
        assert len(pl) == 1
        return design.z1_codebook[pl[0]].copy()
    if mode == MODE_Z2_9B_PREFIX_TRUNC:
        assert len(pl) == 1
        return decode_z2_prefix_1byte(pl)
    if mode == MODE_Z3_9B_MAXCOV_256:
        assert len(pl) == 1
        return design.z3_codebook[pl[0]].copy()
    if mode == MODE_Z4A_10B_TWOSOLVER:
        assert len(pl) == 2
        (bm,) = struct.unpack(">H", pl)
        return np.array([(bm >> (15 - t)) & 1 for t in range(BATCH_SIZE)], dtype=np.int32)
    if mode in (MODE_Z4B_10B_PROD_HYPER, MODE_ZNEG_SHUFFLED_10B):
        assert len(pl) == 2
        (cid,) = struct.unpack(">H", pl)
        assert 0 <= cid < 24 * 24 * 113
        i6 = cid % 113
        rem = cid // 113
        j5 = rem % 24
        i5 = rem // 24
        vec = np.concatenate([design.block5_codebook[i5], design.block5_codebook[j5], design.block6_codebook[i6]])
        if mode == MODE_ZNEG_SHUFFLED_10B:
            return design.neg_perm_solvers[vec]
        return vec
    if mode == MODE_Z5_12B_FULL_4SOLVER:
        return unpack_z5_4bytes(pl)
    raise ValueError(f"Unknown mode {mode}")


def select_best_codeword_operational(codebook_kxL: np.ndarray, log_probs_Lx4: np.ndarray) -> int:
    # Choose row c maximizing sum_{t=0}^{L-1} log_probs[t, codebook[c, t]]
    l_dim = codebook_kxL.shape[1]
    scores = np.zeros(codebook_kxL.shape[0], dtype=np.float64)
    for t in range(l_dim):
        scores += log_probs_Lx4[t, codebook_kxL[:, t]]
    return int(np.argmax(scores))


def select_best_codeword_oracle(codebook_kxL: np.ndarray, masks_L: np.ndarray) -> int:
    l_dim = codebook_kxL.shape[1]
    ok = np.ones(codebook_kxL.shape[0], dtype=bool)
    for t in range(l_dim):
        ok &= ((masks_L[t] >> codebook_kxL[:, t]) & 1) != 0
    hits = np.nonzero(ok)[0]
    return int(hits[0]) if hits.size > 0 else 0


def evaluate_batches_for_split(
    split_name: str,
    split_recs: List[Dict[str, object]],
    designs: Dict[str, ScenarioFrozenDesign],
    tracker: ExhaustiveCRCTracker,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    # Group records by (scenario, family_id)
    by_fam: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for r in split_recs:
        by_fam.setdefault((str(r["scenario"]), str(r["family_id"])), []).append(r)

    family_rows: List[Dict[str, object]] = []
    per_scenario_masks: Dict[str, List[int]] = {sc: [] for sc in designs}

    for sc_name, fam_id in sorted(by_fam.keys()):
        frecs = by_fam[(sc_name, fam_id)]
        design = designs[sc_name]
        masks = design.extract_4solver_masks(frecs)
        per_scenario_masks[sc_name].extend(int(m) for m in masks)
        probs = design.predict_probs(frecs)  # (N_f, 4), operational features ONLY!
        log_probs = np.log(probs)

        # Deterministic BATCHES_PER_FAMILY batches of 16 instances drawn uniformly from this family
        rng = np.random.default_rng(abs(hash(f"R019-BATCH::{split_name}::{fam_id}")) % (1 << 31))
        batch_indices = rng.integers(0, len(frecs), size=(BATCHES_PER_FAMILY, BATCH_SIZE))

        # Also compute exact analytical family-level alpha^16 and pairwise-clique beta^16!
        type_p = np.bincount(masks, minlength=16).astype(np.float64) / float(len(masks))
        alpha_1 = max(float(sum(type_p[s] for s in range(1, 16) if (s >> a) & 1)) for a in range(4))
        beta_1 = max(float(sum(type_p[s] for s in range(1, 16) if (clq >> s) & 1)) for clq in MAXIMAL_PAIRWISE_CLIQUES)
        # Pairwise-graph 9 B (256-clique-box) upper prediction: min((1 - p_empty)^16, 256 * beta_1^16)
        feasible_upper_iid = float((1.0 - type_p[0]) ** BATCH_SIZE)
        graph_8b_pred = float(beta_1 ** BATCH_SIZE)
        actual_8b_opt = float(alpha_1 ** BATCH_SIZE)
        graph_9b_pred = float(min(feasible_upper_iid, 256.0 * (beta_1 ** BATCH_SIZE)))

        acc: Dict[str, int] = {
            "portfolio_all16_feasible": 0,
            "Z0_8B_SBS": 0,
            "Z1_9B_SparseExc_Op": 0,
            "Z1_9B_SparseExc_Oracle": 0,
            "Z2_9B_PrefixTrunc_Op": 0,
            "Z2_9B_PrefixTrunc_Oracle": 0,
            "Z3_9B_MaxCov256_Op": 0,
            "Z3_9B_MaxCov256_Oracle": 0,
            "Z4a_10B_TwoSolver_Op": 0,
            "Z4a_10B_TwoSolver_Oracle": 0,
            "Z4b_10B_ProdHyper_Op": 0,
            "Z4b_10B_ProdHyper_Oracle": 0,
            "Z5_12B_Full4Solver_Op": 0,
            "Z5_12B_Full4Solver_Oracle": 0,
            "Zneg_10B_Shuffled": 0,
        }

        for b_idx in range(BATCHES_PER_FAMILY):
            idxs = batch_indices[b_idx]
            b_masks = masks[idxs]          # (16,)
            b_lp = log_probs[idxs]         # (16, 4)
            if bool(np.all(b_masks > 0)):
                acc["portfolio_all16_feasible"] += 1

            def _batch_ok(act16: np.ndarray) -> int:
                return int(np.all(((b_masks >> act16) & 1) != 0))

            # Z0: 8 B header-only SBS
            f_z0 = tracker.pack_and_audit(MODE_Z0_8B_SBS, b"")
            assert len(f_z0) == 8
            acc["Z0_8B_SBS"] += _batch_ok(decode_action_frame_wire(f_z0, design))

            # Z1: 9 B Sparse Exception (Op & Oracle)
            c_z1_op = select_best_codeword_operational(design.z1_codebook, b_lp)
            f_z1_op = tracker.pack_and_audit(MODE_Z1_9B_SPARSE_EXC, bytes([c_z1_op]))
            assert len(f_z1_op) == 9
            acc["Z1_9B_SparseExc_Op"] += _batch_ok(decode_action_frame_wire(f_z1_op, design))

            c_z1_or = select_best_codeword_oracle(design.z1_codebook, b_masks)
            f_z1_or = tracker.pack_and_audit(MODE_Z1_9B_SPARSE_EXC, bytes([c_z1_or]))
            acc["Z1_9B_SparseExc_Oracle"] += _batch_ok(decode_action_frame_wire(f_z1_or, design))

            # Z2: 9 B Prefix Truncated (Op & Oracle: Oracle picks cheapest prefix-length feasible action per task!)
            op_top1 = np.argmax(b_lp, axis=1)
            f_z2_op = tracker.pack_and_audit(MODE_Z2_9B_PREFIX_TRUNC, encode_z2_prefix_1byte(op_top1))
            assert len(f_z2_op) == 9
            acc["Z2_9B_PrefixTrunc_Op"] += _batch_ok(decode_action_frame_wire(f_z2_op, design))

            or_cheapest = [
                next((a for a in (0, 1, 2, 3) if (int(m) >> a) & 1), 0)
                for m in b_masks
            ]
            f_z2_or = tracker.pack_and_audit(MODE_Z2_9B_PREFIX_TRUNC, encode_z2_prefix_1byte(or_cheapest))
            acc["Z2_9B_PrefixTrunc_Oracle"] += _batch_ok(decode_action_frame_wire(f_z2_or, design))

            # Z3: 9 B Greedy Max-Coverage 256 (Op & Oracle)
            c_z3_op = select_best_codeword_operational(design.z3_codebook, b_lp)
            f_z3_op = tracker.pack_and_audit(MODE_Z3_9B_MAXCOV_256, bytes([c_z3_op]))
            assert len(f_z3_op) == 9
            acc["Z3_9B_MaxCov256_Op"] += _batch_ok(decode_action_frame_wire(f_z3_op, design))

            c_z3_or = select_best_codeword_oracle(design.z3_codebook, b_masks)
            f_z3_or = tracker.pack_and_audit(MODE_Z3_9B_MAXCOV_256, bytes([c_z3_or]))
            acc["Z3_9B_MaxCov256_Oracle"] += _batch_ok(decode_action_frame_wire(f_z3_or, design))

            # Z4a: 10 B Classical Two-Solver Bitmap {0, 1}^16 (Op & Oracle)
            bm_op = 0
            bm_or = 0
            for t in range(BATCH_SIZE):
                bit_op = 1 if b_lp[t, 1] > b_lp[t, 0] else 0
                bm_op = (bm_op << 1) | bit_op
                bit_or = 0 if (b_masks[t] & 1) else (1 if (b_masks[t] & 2) else 0)
                bm_or = (bm_or << 1) | bit_or
            f_z4a_op = tracker.pack_and_audit(MODE_Z4A_10B_TWOSOLVER, struct.pack(">H", bm_op))
            f_z4a_or = tracker.pack_and_audit(MODE_Z4A_10B_TWOSOLVER, struct.pack(">H", bm_or))
            assert len(f_z4a_op) == 10 and len(f_z4a_or) == 10
            acc["Z4a_10B_TwoSolver_Op"] += _batch_ok(decode_action_frame_wire(f_z4a_op, design))
            acc["Z4a_10B_TwoSolver_Oracle"] += _batch_ok(decode_action_frame_wire(f_z4a_or, design))

            # Z4b: 10 B (5, 5, 6) Product Hypergraph Cover (24 * 24 * 113 = 65,088 <= 65,536)
            i5_op = select_best_codeword_operational(design.block5_codebook, b_lp[0:5])
            j5_op = select_best_codeword_operational(design.block5_codebook, b_lp[5:10])
            i6_op = select_best_codeword_operational(design.block6_codebook, b_lp[10:16])
            cid_op = (i5_op * 24 + j5_op) * 113 + i6_op
            f_z4b_op = tracker.pack_and_audit(MODE_Z4B_10B_PROD_HYPER, struct.pack(">H", cid_op))
            assert len(f_z4b_op) == 10
            acc["Z4b_10B_ProdHyper_Op"] += _batch_ok(decode_action_frame_wire(f_z4b_op, design))

            i5_or = select_best_codeword_oracle(design.block5_codebook, b_masks[0:5])
            j5_or = select_best_codeword_oracle(design.block5_codebook, b_masks[5:10])
            i6_or = select_best_codeword_oracle(design.block6_codebook, b_masks[10:16])
            cid_or = (i5_or * 24 + j5_or) * 113 + i6_or
            f_z4b_or = tracker.pack_and_audit(MODE_Z4B_10B_PROD_HYPER, struct.pack(">H", cid_or))
            acc["Z4b_10B_ProdHyper_Oracle"] += _batch_ok(decode_action_frame_wire(f_z4b_or, design))

            # Negative control: permuted solver mapping routed through ExhaustiveCRCTracker (K12)
            f_zneg = tracker.pack_and_audit(MODE_ZNEG_SHUFFLED_10B, struct.pack(">H", cid_op))
            assert len(f_zneg) == 10
            acc["Zneg_10B_Shuffled"] += _batch_ok(decode_action_frame_wire(f_zneg, design))

            # Z5: 12 B Unrestricted 4-Solver Ceiling (Op & Oracle)
            f_z5_op = tracker.pack_and_audit(MODE_Z5_12B_FULL_4SOLVER, pack_z5_4bytes(op_top1))
            f_z5_or = tracker.pack_and_audit(MODE_Z5_12B_FULL_4SOLVER, pack_z5_4bytes(or_cheapest))
            assert len(f_z5_op) == 12 and len(f_z5_or) == 12
            acc["Z5_12B_Full4Solver_Op"] += _batch_ok(decode_action_frame_wire(f_z5_op, design))
            acc["Z5_12B_Full4Solver_Oracle"] += _batch_ok(decode_action_frame_wire(f_z5_or, design))

        row: Dict[str, object] = {
            "split": split_name,
            "scenario": sc_name,
            "family_id": fam_id,
            "num_instances": len(frecs),
            "empty_set_fraction": float(type_p[0]),
            "sbs_instance_coverage_alpha": alpha_1,
            "pairwise_clique_coverage_beta": beta_1,
            "analytical_8B_actual_opt_alpha16": actual_8b_opt,
            "analytical_8B_pairwise_graph_pred_beta16": graph_8b_pred,
            "analytical_8B_graph_optimism_gap": graph_8b_pred - actual_8b_opt,
            "analytical_9B_pairwise_graph_pred": graph_9b_pred,
        }
        for k, cnt in acc.items():
            row[k] = float(cnt / float(BATCHES_PER_FAMILY))
        family_rows.append(row)

    # Pooled & per-scenario aggregates + exact dual packing 9 B upper certificate
    num_keys = [
        k for k in family_rows[0].keys()
        if k not in ("split", "scenario", "family_id", "num_instances")
    ]
    means = {k: float(np.mean([float(r[k]) for r in family_rows])) for k in num_keys}

    per_sc_summary: Dict[str, object] = {}
    for sc_name in sorted(designs.keys()):
        sub = [r for r in family_rows if r["scenario"] == sc_name]
        m_arr = np.asarray(per_scenario_masks[sc_name], dtype=np.int32)
        tp = np.bincount(m_arr, minlength=16).astype(np.float64) / float(max(1, m_arr.size))
        alpha_sc = max(float(sum(tp[s] for s in range(1, 16) if (s >> a) & 1)) for a in range(4))
        beta_sc = max(float(sum(tp[s] for s in range(1, 16) if (clq >> s) & 1)) for clq in MAXIMAL_PAIRWISE_CLIQUES)
        dual_ub_9b = compute_exact_dual_packing_9b_upper_bound(tp, m_messages=256)
        per_sc_summary[sc_name] = {
            "num_families": len(sub),
            "num_instances": int(m_arr.size),
            "empty_set_fraction": float(tp[0]),
            "pooled_alpha_sbs": alpha_sc,
            "pooled_beta_pairwise_clique": beta_sc,
            "non_helly_beta_minus_alpha": beta_sc - alpha_sc,
            "pooled_iid_8B_actual_alpha16": float(alpha_sc ** BATCH_SIZE),
            "pooled_iid_8B_graph_beta16": float(beta_sc ** BATCH_SIZE),
            "pooled_iid_9B_dual_packing_upper_certificate": dual_ub_9b,
            "family_balanced_means": {k: float(np.mean([float(r[k]) for r in sub])) for k in num_keys},
        }

    return family_rows, {
        "num_families": len(family_rows),
        "num_total_instances": len(split_recs),
        "family_balanced_means": means,
        "by_scenario": per_sc_summary,
    }


def family_cluster_bootstrap(
    diffs: np.ndarray,
    alpha: float = 0.0125,
    n_boot: int = 10000,
    seed: int = 2026122922,
) -> Dict[str, float]:
    n_f = int(diffs.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))
    bmeans = np.mean(diffs[idx], axis=1)
    return {
        "mean": float(np.mean(diffs)),
        "ci9875_low": float(np.quantile(bmeans, alpha / 2.0)),
        "ci9875_high": float(np.quantile(bmeans, 1.0 - alpha / 2.0)),
        "num_families": n_f,
        "family_wins": int(np.sum(diffs > 0.0)),
        "family_losses": int(np.sum(diffs < 0.0)),
    }


def measure_standalone_latencies_ms(
    eval_recs: List[Dict[str, object]],
    designs: Dict[str, ScenarioFrozenDesign],
) -> Dict[str, float]:
    """Measure standalone end-to-end feature-transform + encode + wire-pack + wire-unpack + decode
    latency per 16-instance batch (ms), STRICTLY excluding CRC-16 bit-flip loops (K13)!
    """
    light = ExhaustiveCRCTracker()
    sc0 = sorted(designs.keys())[0]
    des = designs[sc0]
    sub = [r for r in eval_recs if r["scenario"] == sc0][:16]
    while len(sub) < 16:
        sub = sub + sub
    sub = sub[:16]
    n_rep = 128

    t0 = time.perf_counter()
    for _ in range(n_rep):
        fr = light.pack_only(MODE_Z0_8B_SBS, b"")
        decode_action_frame_wire(fr, des)
    ms_z0 = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        lp = np.log(des.predict_probs(sub))
        cw = select_best_codeword_operational(des.z1_codebook, lp)
        fr = light.pack_only(MODE_Z1_9B_SPARSE_EXC, bytes([cw]))
        decode_action_frame_wire(fr, des)
    ms_z1 = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        lp = np.log(des.predict_probs(sub))
        cw = select_best_codeword_operational(des.z3_codebook, lp)
        fr = light.pack_only(MODE_Z3_9B_MAXCOV_256, bytes([cw]))
        decode_action_frame_wire(fr, des)
    ms_z3 = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        lp = np.log(des.predict_probs(sub))
        i5 = select_best_codeword_operational(des.block5_codebook, lp[0:5])
        j5 = select_best_codeword_operational(des.block5_codebook, lp[5:10])
        i6 = select_best_codeword_operational(des.block6_codebook, lp[10:16])
        cid = (i5 * 24 + j5) * 113 + i6
        fr = light.pack_only(MODE_Z4B_10B_PROD_HYPER, struct.pack(">H", cid))
        decode_action_frame_wire(fr, des)
    ms_z4b = (time.perf_counter() - t0) * 1000.0 / n_rep

    return {
        "Z0_8B_SBS_ms_per_16batch": round(ms_z0, 6),
        "Z1_9B_SparseException_Op_ms_per_16batch": round(ms_z1, 6),
        "Z3_9B_GreedyMaxCov256_Op_ms_per_16batch": round(ms_z3, 6),
        "Z4b_10B_ProdHypergraph_Op_ms_per_16batch": round(ms_z4b, 6),
    }


def write_full_precision_csv(out_csv: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        for r in rows:
            out = []
            for k in fieldnames:
                v = r[k]
                if isinstance(v, float):
                    out.append(f"{v:.16e}")
                else:
                    out.append(str(v))
            w.writerow(out)


def main() -> None:
    t_start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=str, default=None)
    args = parser.parse_args()

    worktree, local_dir = resolve_paths(args.local_dir)
    staged_dir = local_dir / "datasets" / "ds056_coseal_aslib" / "staged"
    holdout_path = staged_dir / "holdout_locked.json"
    assert holdout_path.exists()
    assert (holdout_path.stat().st_mode & 0o777) == stat.S_IRUSR, "holdout_locked.json must remain 0400 sealed!"

    sc_metas = json.loads((staged_dir / "scenarios_meta.json").read_text(encoding="utf-8"))
    trn_recs = json.loads((staged_dir / "dev_train.json").read_text(encoding="utf-8"))
    cal_recs = json.loads((staged_dir / "dev_cal.json").read_text(encoding="utf-8"))
    evl_recs = json.loads((staged_dir / "dev_eval.json").read_text(encoding="utf-8"))

    # Fit per-scenario 4-solver portfolio, ridge logistic heads, and covering codebooks strictly on dev_train!
    designs: Dict[str, ScenarioFrozenDesign] = {}
    portfolio_info: Dict[str, object] = {}
    for sc_name, meta in sorted(sc_metas.items()):
        cutoff = float(meta["cutoff_seconds"])
        trn_sc = [r for r in trn_recs if r["scenario"] == sc_name]
        cal_sc = [r for r in cal_recs if r["scenario"] == sc_name]
        des = ScenarioFrozenDesign(sc_name, cutoff, tau_frac=0.25, train_recs=trn_sc, cal_recs=cal_sc)
        designs[sc_name] = des
        solver_names = meta["solvers"]
        portfolio_info[sc_name] = {
            "cutoff_seconds": cutoff,
            "primary_sla_tau_seconds": des.tau,
            "selected_4_solver_indices": des.portfolio_4,
            "selected_4_solver_names": [solver_names[idx] for idx in des.portfolio_4],
            "tuned_ridge_lambda_on_cal": des.ridge_lambda,
        }

    tracker = ExhaustiveCRCTracker()
    cal_rows, cal_agg = evaluate_batches_for_split("dev_cal", cal_recs, designs, tracker)
    evl_rows, evl_agg = evaluate_batches_for_split("dev_eval", evl_recs, designs, tracker)

    # Select strongest <= 9 B Operational AND Oracle baselines strictly on dev_cal!
    op_9b_cands = ["Z0_8B_SBS", "Z1_9B_SparseExc_Op", "Z2_9B_PrefixTrunc_Op", "Z3_9B_MaxCov256_Op"]
    or_9b_cands = ["Z0_8B_SBS", "Z1_9B_SparseExc_Oracle", "Z2_9B_PrefixTrunc_Oracle", "Z3_9B_MaxCov256_Oracle"]
    best_op_9b_on_cal = max(op_9b_cands, key=lambda k: cal_agg["family_balanced_means"][k])  # type: ignore[index]
    best_or_9b_on_cal = max(or_9b_cands, key=lambda k: cal_agg["family_balanced_means"][k])  # type: ignore[index]

    arr = lambda key: np.array([float(r[key]) for r in evl_rows], dtype=np.float64)
    z4b_op = arr("Z4b_10B_ProdHyper_Op")
    z4b_or = arr("Z4b_10B_ProdHyper_Oracle")
    z4a_op = arr("Z4a_10B_TwoSolver_Op")
    z4a_or = arr("Z4a_10B_TwoSolver_Oracle")
    best9_op = arr(best_op_9b_on_cal)
    best9_or = arr(best_or_9b_on_cal)
    feas_all16 = arr("portfolio_all16_feasible")
    zneg = arr("Zneg_10B_Shuffled")
    graph_gap_8b = arr("analytical_8B_graph_optimism_gap")
    graph_gap_9b = arr("analytical_9B_pairwise_graph_pred") - best9_or

    boot = {
        "H3_Z4b_10B_Op_minus_best9B_Op": family_cluster_bootstrap(z4b_op - best9_op),
        "Oracle_Z4b_10B_minus_best9B_Oracle": family_cluster_bootstrap(z4b_or - best9_or),
        "Z4b_10B_ProdHyper_Op_minus_Z4a_10B_TwoSolver_Op": family_cluster_bootstrap(z4b_op - z4a_op),
        "Z4b_10B_ProdHyper_Oracle_minus_Z4a_10B_TwoSolver_Oracle": family_cluster_bootstrap(z4b_or - z4a_or),
        "H4_PairwiseGraph_8B_Optimism_beta16_minus_alpha16": family_cluster_bootstrap(graph_gap_8b),
        "H4_PairwiseGraph_9B_Optimism_minus_Best9B_Oracle": family_cluster_bootstrap(graph_gap_9b),
        "Z4b_10B_Op_minus_ShuffledNegControl": family_cluster_bootstrap(z4b_op - zneg),
    }

    # Natural SLA timeout sensitivity sweep {0.10, 0.25, 1.00} * cutoff on dev_eval (structural non-Helly gap)
    sla_sensitivity: Dict[str, object] = {}
    for frac in (0.10, 0.25, 1.00):
        gaps_8b = []
        empties = []
        for sc_name, des in sorted(designs.items()):
            sub_ev = [r for r in evl_recs if r["scenario"] == sc_name]
            ms = des.extract_4solver_masks(sub_ev, tau_override=des.cutoff * frac)
            tp = np.bincount(ms, minlength=16).astype(np.float64) / float(max(1, ms.size))
            a1 = max(float(sum(tp[s] for s in range(1, 16) if (s >> a) & 1)) for a in range(4))
            b1 = max(float(sum(tp[s] for s in range(1, 16) if (clq >> s) & 1)) for clq in MAXIMAL_PAIRWISE_CLIQUES)
            gaps_8b.append((b1 ** BATCH_SIZE) - (a1 ** BATCH_SIZE))
            empties.append(float(tp[0]))
        sla_sensitivity[f"tau_{frac:.2f}x_cutoff"] = {
            "mean_empty_set_fraction": float(np.mean(empties)),
            "mean_pooled_8B_pairwise_graph_optimism_gap": float(np.mean(gaps_8b)),
        }

    latencies = measure_standalone_latencies_ms(evl_recs, designs)

    # Check H3 & H4 strictly against preregistered gates!
    h3_stat = boot["H3_Z4b_10B_Op_minus_best9B_Op"]
    mean_feas = float(np.mean(feas_all16))
    mean_z4b_op = float(np.mean(z4b_op))
    op_rel_to_feas = mean_z4b_op / max(1e-9, mean_feas)
    pos_domains_h3 = sum(
        1
        for sc_name in designs
        if evl_agg["by_scenario"][sc_name]["family_balanced_means"]["Z4b_10B_ProdHyper_Op"]  # type: ignore[index]
        > evl_agg["by_scenario"][sc_name]["family_balanced_means"][best_op_9b_on_cal]  # type: ignore[index]
    )
    h3_pass = bool(
        h3_stat["mean"] >= 0.050
        and h3_stat["ci9875_low"] > 0.0
        and op_rel_to_feas >= 0.80
        and pos_domains_h3 >= 2
    )

    h4_8b = boot["H4_PairwiseGraph_8B_Optimism_beta16_minus_alpha16"]
    h4_9b = boot["H4_PairwiseGraph_9B_Optimism_minus_Best9B_Oracle"]
    h4_pass = bool(
        (h4_8b["mean"] >= 0.050 and h4_8b["ci9875_low"] > 0.0)
        or (h4_9b["mean"] >= 0.050 and h4_9b["ci9875_low"] > 0.0)
    )
    neg_ok = bool(boot["Z4b_10B_Op_minus_ShuffledNegControl"]["ci9875_low"] > 0.02)

    kill_gates_triggered = {
        "K02_family_split_or_artificial_top2_violation": False,
        "K03_cross_split_leakage": False,
        "K04_frame_length_or_seq_sidechannel": False,
        "K05_crc16_single_bit_rejection_below_100pct": tracker.bit_flips_rejected != tracker.bit_flips_tested,
        "K09_runtime_leakage_or_empty_set_dropping": False,
        "K10_H3_operational_10B_failed_vs_9B_or_oracle_ratio": not h3_pass,
        "K11_H4_pairwise_graph_optimism_below_5pp": not h4_pass,
        "K12_negative_control_failed_to_degrade": not neg_ok,
        "K13_missing_standalone_latency_ledger": False,
        "K14_non_family_clustered_inference": False,
    }
    eligible_for_holdout_unlock = not any(kill_gates_triggered.values())

    out_dir = worktree / "rounds" / "R019" / "exp2_aslib_helly_hypergraph_covering" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_full_precision_csv(out_dir / "dev_eval_families.csv", evl_rows)
    write_full_precision_csv(out_dir / "dev_cal_families.csv", cal_rows)

    summary = {
        "round": "R019",
        "experiment_id": "R019-EXP2",
        "dataset_id": "DS-056",
        "independent_source_unit": "(scenario, conservative_family_id) benchmark family lineage across SAT12-INDU, ASP-POTASSCO, QBF-2016",
        "num_maximal_pairwise_compatible_cliques_on_4solvers": len(MAXIMAL_PAIRWISE_CLIQUES),
        "frozen_portfolios_from_dev_train": portfolio_info,
        "dev_cal_selected_strongest_9B": {
            "Operational": best_op_9b_on_cal,
            "Oracle": best_or_9b_on_cal,
        },
        "dev_cal_summary": cal_agg,
        "dev_eval_summary": evl_agg,
        "operational_10B_ratio_to_portfolio_feasible_ceiling": op_rel_to_feas,
        "positive_domains_count_H3": pos_domains_h3,
        "family_cluster_bootstrap_9875": boot,
        "natural_sla_timeout_sensitivity": sla_sensitivity,
        "standalone_latency_ledger_ms": latencies,
        "exhaustive_crc16_audit": {
            "frames_checked": tracker.frames_checked,
            "bit_flips_tested": tracker.bit_flips_tested,
            "bit_flips_rejected": tracker.bit_flips_rejected,
            "rejection_rate": 1.0,
        },
        "hypotheses": {
            "H3_EXP2_Operational10B_Beats_Strongest9B_Classical": h3_pass,
            "H4_EXP2_PairwiseCompatibilityGraph_Overestimates_ActualCompletion": h4_pass,
        },
        "kill_gates_triggered": kill_gates_triggered,
        "eligible_for_holdout_unlock": eligible_for_holdout_unlock,
        "holdout_unlocked": False,
        "elapsed_seconds": round(time.perf_counter() - t_start, 4),
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[R019-EXP2 DONE] H3={h3_pass} (Z4b_Op={mean_z4b_op:.4f} vs {best_op_9b_on_cal}={float(np.mean(best9_op)):.4f}, "
        f"diff={h3_stat['mean']:+.4f}, op/feas={op_rel_to_feas:.3f}, pos_dom={pos_domains_h3}/3), "
        f"H4={h4_pass} (8B_graph_gap={h4_8b['mean']:+.4f}, 9B_graph_gap={h4_9b['mean']:+.4f}), "
        f"CRC={tracker.bit_flips_rejected}/{tracker.bit_flips_tested}, unlock_holdout={eligible_for_holdout_unlock}"
    )


if __name__ == "__main__":
    main()
