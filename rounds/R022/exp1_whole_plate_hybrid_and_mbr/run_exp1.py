#!/usr/bin/env python3
r"""R022-EXP1 (Instance B Specialization Round 3 — Whole-Plate Hybrid Prefix-Coset vs Receiver MBR Suite):
Uncropped `32x64` Whole-Plate Joint Coding at `B_plate in {16, 24}` (`0` BBox / `0` True-Length Side Info):
Hybrid Prefix-Plus-Coset Factorizations (`H1 [8,4] 2+2`, `H2 [12,7] 4+3`, `H3 NR(16,256,6) 4+4 [d_Lev>=2]`),
`1-Bit` Billed Normalized-Entropy Mode Switching (`H4a`), Matched-Rate Adversarial Controls (`C1, C2a, C2b, C3 [Double-GF(16) MDS d_pad4>=3], H4b, C4a, C4b`),
and Zero-Bit Receiver Minimum-Bayes-Risk (`DEC_JOINT_MBR` / `DEC_SLOT_MARGINAL`) Decoding Across All Encoders.

Stage-3 & Stage-5 Forensic Audit Guarantees (`01a2c23a-95e1-7633-b878-41147b287520` & `01a2c2bc-132d-7893-934b-e7bbab52257d`):
  1. Pure CPU execution (`CUDA_VISIBLE_DEVICES=""`, 32 threads) — `0.000 GPUh` contention on shared A800s.
  2. **100% Process-Isolated Independent Blind Pixel Evaluator & `0o400` Reconstruction Archive**:
     - This script NEVER imports `isolated_eval_blind_reader.py` and NEVER touches `isolated_eval_blind_reader.pt`!
     - `WholePlateDecoder24` auxiliary stroke regularization uses ONLY its own `AuxTeacherWholePlateReader` (`seed=2026122923`).
     - Reconstructed `dev_eval` `32x64` uint8 RGB frames for EVERY `(B_plate, channel, arm)` are written to
       `$LOCAL/raw_outputs/R022_exp1/reconstructed_rgb_dev_eval.npz` and locked `0o400` read-only BEFORE scoring in a
       separate OS process by `isolated_eval_blind_reader.py --mode score_npz`.
  3. **True End-to-End 5-Fold Plate-Grouped OOF Factorized Transition Operator (`11,100 x 11,100`)**:
     - Both `FastConv1DSeqHead` AND `WholePlateGrammar11100` AND prefix-map cross-validation are fitted strictly
       inside each of the 5 disjoint plate folds (`tr_m`, `0` held-out fold leakage), exporting `oof_fold_receipts.json`.
     - ALL static maps — including `11,100`-state `W7` (`0` scalar diagonal approximation!) — use the exact common
       `11,100 x 11,100` `FactorizedOOFStringTransition11100` operator, with full `11,100`-row normalization error recorded.
  4. **Strict Phase Separation & Preregistered Decision Gates**:
     - Phase A calibrates all arms strictly on `dev_cal`, deterministically locks the single representative candidate per
       budget, and persists `dev_cal_selection_lock.json` BEFORE any `dev_eval` decoding, printing, or rendering runs.
     - Enforces preregistered `H4b` (`L_hat <= 3` vs `L_hat == 4`) and both `-0.50 dB` matched-visual-dim & `-1.80 dB` vs-`W0` PSNR gates.
     - Reports `DEC_MAP`, `DEC_JOINT_MBR(lambda*)`, pure-slot `DEC_JOINT_MBR(lambda=0)`, and `DEC_SLOT_MARGINAL`.
  5. **100% Complete Split Per-Plate Reproducibility Ledgers (`< 1.8 MB` each)**:
     - Exports `b16_c0_plate_level_eval.csv`, `b16_c1_plate_level_eval.csv`, `b24_c0_plate_level_eval.csv`, and
       `b24_c1_plate_level_eval.csv` containing every primary and diagnostic per-plate numerator and denominator.
  6. `holdout_locked.npz` (`1,000` plates) verified `0o400` sealed before and after — NEVER opened!
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
from typing import Callable, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
from scipy.special import logsumexp
import torch
from torch.nn import functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
STAGED_SLOT_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"
WP_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged_wholeplate32x64"
RAW_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R022_exp1"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
R021_EXP1_DIR = WORKTREE / "rounds" / "R021" / "exp1_whole_plate_joint_confusion_syndrome"
R022_SCRIPTS = ROUND_DIR / "scripts"

sys.path.insert(0, str(R022_SCRIPTS))
sys.path.insert(0, str(R021_SCRIPTS))
sys.path.insert(0, str(R001_DIR))


def _load_module_by_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import backbone as r001_bb  # noqa: E402
import verify_r021_codes_and_theory as r021_codes  # noqa: E402
import verify_r022_codes_and_theory as r022_codes  # noqa: E402
r021_exp1 = _load_module_by_path("r021_exp1_mod", R021_EXP1_DIR / "run_exp1.py")

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_MAIN = 2026122921
SEED_READER = 2026122922
SEED_AUX_TEACHER = 2026122923
SEED_BOOT = 2026122999
LOW_FREQ_CLASSES = {6, 8, 9}


# ---------------------------------------------------------------------------
# 1. True 5-Fold OOF Non-Sparse Factorized String Confusion Operator (`11,100 x 11,100`)
# ---------------------------------------------------------------------------
class FactorizedOOFStringTransition11100:
    """Dense, strictly normalized 5-fold out-of-fold string transition model `P_OOF(s_hat | s)` over all
    `11,100 x 11,100` pairs in `S_{2..4} x S_{2..4}`:
      P_OOF(s_hat | s) = C_len(|s_hat| | |s|) * prod_{i=0}^{|s_hat|-1} [ C_dig(s_hat_i | s_i, i) if i < |s| else C_ins(s_hat_i | i) ].
    """

    def __init__(self, vocab: r021_exp1.StringVocabulary11100, true_idx_tr: np.ndarray, oof_pred_idx: np.ndarray) -> None:
        self.vocab = vocab
        self.oof_exact_acc = float(np.mean(true_idx_tr == oof_pred_idx))

        c_len = np.full((3, 3), 0.50, dtype=np.float64)
        c_dig = np.full((4, 10, 10), 0.25, dtype=np.float64)
        c_ins = np.full((4, 10), 0.50, dtype=np.float64)

        for t_i, p_i in zip(true_idx_tr.tolist(), oof_pred_idx.tolist()):
            st = vocab.strings[int(t_i)]
            sp = vocab.strings[int(p_i)]
            Lt, Lp = len(st), len(sp)
            c_len[Lt - 2, Lp - 2] += 1.0
            for k in range(Lp):
                if k < Lt:
                    c_dig[k, st[k], sp[k]] += 1.0
                else:
                    c_ins[k, sp[k]] += 1.0

        self.p_len = c_len / c_len.sum(axis=1, keepdims=True)
        self.p_dig = c_dig / c_dig.sum(axis=2, keepdims=True)
        self.p_ins = c_ins / c_ins.sum(axis=1, keepdims=True)

        self.log_p_len = np.log(self.p_len)
        self.log_p_dig = np.log(self.p_dig)
        self.log_p_ins = np.log(self.p_ins)
        self.max_full_11100_row_sum_err = 0.0
        self.max_projected_row_sum_err = 0.0

    def compute_rows(self, row_indices: np.ndarray) -> np.ndarray:
        """Compute `P_OOF(s_hat | s)` for `s in row_indices` -> shape `(len(row_indices), 11100)` float64."""
        vocab = self.vocab
        L_r = vocab.lengths[row_indices]
        pad_r = vocab.padded4[row_indices]
        L_c = vocab.lengths
        pad_c = vocab.padded4

        log_mat = self.log_p_len[L_r[:, None] - 2, L_c[None, :] - 2].copy()
        for k in range(4):
            active_c = L_c > k
            c_sym = pad_c[active_c, k]
            r_has_k = L_r > k
            if np.any(r_has_k):
                r_sym = pad_r[r_has_k, k]
                log_mat[np.ix_(r_has_k, active_c)] += self.log_p_dig[k][r_sym[:, None], c_sym[None, :]]
            if np.any(~r_has_k):
                log_mat[np.ix_(~r_has_k, active_c)] += self.log_p_ins[k][None, c_sym]
        return np.exp(log_mat)

    def project_static_maps(self, maps: Dict[str, Tuple[int, np.ndarray]]) -> Dict[str, np.ndarray]:
        """Compute `T_OOF[s, m] = P_OOF(f(S_hat) = m | S = s)` across all `11,100` rows and record exact full-matrix row error."""
        N = self.vocab.N
        out = {k: np.zeros((N, M), dtype=np.float64) for k, (M, _) in maps.items()}
        one_hots = {}
        for k, (M, arr) in maps.items():
            oh = np.zeros((N, M), dtype=np.float64)
            oh[np.arange(N), arr] = 1.0
            one_hots[k] = oh

        max_f_err = 0.0
        for s0 in range(0, N, 555):
            rows = np.arange(s0, min(N, s0 + 555), dtype=np.int32)
            P_chunk = self.compute_rows(rows)
            max_f_err = max(max_f_err, float(np.max(np.abs(P_chunk.sum(axis=1) - 1.0))))
            for k, oh in one_hots.items():
                out[k][rows] = P_chunk @ oh

        self.max_full_11100_row_sum_err = max_f_err
        assert max_f_err < 1e-10, f"Full 11,100-row normalization error: {max_f_err}"

        max_p_err = 0.0
        for k, mat in out.items():
            err_k = float(np.max(np.abs(mat.sum(axis=1) - 1.0)))
            max_p_err = max(max_p_err, err_k)
            assert err_k < 1e-10, f"Transition row sum error on {k}: {err_k}"
        self.max_projected_row_sum_err = max_p_err
        return out

    def apply_exact_identity_loglik(self, lik_11100: np.ndarray) -> np.ndarray:
        """Exact `log(lik_11100 @ P_OOF^T)` for `11,100`-state `W7` (`0` scalar diagonal approximation!)."""
        N_p = len(lik_11100)
        out_ll = np.empty((N_p, self.vocab.N), dtype=np.float64)
        for s0 in range(0, self.vocab.N, 555):
            rows = np.arange(s0, min(self.vocab.N, s0 + 555), dtype=np.int32)
            P_chunk = self.compute_rows(rows)  # (chunk, 11100)
            out_ll[:, rows] = np.log(np.clip(lik_11100 @ P_chunk.T, 1e-25, None))
        return out_ll

    def build_switched_transition(
        self,
        t_mode0_8: np.ndarray,
        t_mode1_8: np.ndarray,
        p_mode1_by_true_len: np.ndarray,
    ) -> np.ndarray:
        w1 = p_mode1_by_true_len[self.vocab.lengths - 2][:, None]
        mat16 = np.hstack([(1.0 - w1) * t_mode0_8, w1 * t_mode1_8])
        assert float(np.max(np.abs(mat16.sum(axis=1) - 1.0))) < 1e-10
        return mat16


def build_crossfitted_w5_w6_maps_and_transitions(
    vocab: r021_exp1.StringVocabulary11100,
    lens_tr: np.ndarray,
    pad4_tr: np.ndarray,
    true_idx_tr: np.ndarray,
    oof_pred_idx: np.ndarray,
    folds: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Genuine 5-fold plate-grouped cross-fitted `W5` (`128`-state) and `W6` (`256`-state) transition projections:
      1. For each fold `fi`, fits fold-specific prefix selections `(split28_f, top55_f)` strictly on `tr_m` (`4/5` folds,
         `0` held-out plate touch!) AND fits a fold-specific out-of-fold transition operator `oof_trans_f` strictly on the
         held-out validation fold `val_idx` (`(true_idx_tr[val_idx], oof_pred_idx[val_idx])`).
      2. Aligns fold `fi`'s prefix states by explicit semantic prefix key (`p2` for `W5`, `(L=4, y0, y1, y2)` for `W6`):
         a held-out validation fold `fi` contributes to canonical split column `100 + r` (or `200 + r`) ONLY if `tr_m`
         independently selected that prefix without seeing `val_idx`! Any canonical border bin selected in `k < 5` folds
         is averaged exclusively over those `k` held-out folds (or backed off tofold-agnostic prefix probability if `k == 0`),
         followed by exact per-row normalization across all `11,100` rows.
      3. Returns `(map_128, map_256, T_w5_xf, T_w6_xf, alignment_receipts)` and `run_exp1.py` directly consumes
         `T_oof_dict["W5"] = T_w5_xf` and `T_oof_dict["W6"] = T_w6_xf`!
    """
    fold_split28_sets: List[set[int]] = []
    fold_top55_sets: List[set[Tuple[int, int, int]]] = []
    fold_trans_ops: List[FactorizedOOFStringTransition11100] = []

    # Full-train canonical codebook indices for test-time (`dev_cal`/`dev_eval`) wire protocol compatibility with R021
    map_128, map_256, r021_meta = r021_exp1.build_length_aware_prefix_maps(vocab, lens_tr, pad4_tr)
    canon_split28: List[int] = sorted(list(set(int(10 * vocab.strings[i][0] + vocab.strings[i][1]) for i in range(vocab.N) if map_128[i] >= 100)))
    assert len(canon_split28) == 28
    s28_rank = {p: r for r, p in enumerate(canon_split28)}

    canon_top55_dict: Dict[int, Tuple[int, int, int]] = {}
    for idx_s, s in enumerate(vocab.strings):
        m_v = int(map_256[idx_s])
        if 200 <= m_v < 255:
            canon_top55_dict[m_v - 200] = (s[0], s[1], s[2])
    canon_top55 = [canon_top55_dict[r] for r in range(55)]
    t55_rank = {tri: r for r, tri in enumerate(canon_top55)}

    for val_idx in folds:
        tr_m = np.ones(len(lens_tr), dtype=bool)
        tr_m[val_idx] = False
        l_f = lens_tr[tr_m]
        p_f = pad4_tr[tr_m]

        cnt_l2 = np.zeros(100, dtype=np.int32)
        cnt_lgt2 = np.zeros(100, dtype=np.int32)
        cnt_tri: Dict[Tuple[int, int, int], int] = {}
        for m in range(len(l_f)):
            L = int(l_f[m])
            p2 = 10 * int(p_f[m, 0]) + int(p_f[m, 1])
            if L == 2:
                cnt_l2[p2] += 1
            else:
                cnt_lgt2[p2] += 1
            if L == 4:
                tri = (int(p_f[m, 0]), int(p_f[m, 1]), int(p_f[m, 2]))
                cnt_tri[tri] = cnt_tri.get(tri, 0) + 1

        gains_f = [(int(min(cnt_l2[p], cnt_lgt2[p])), int(cnt_l2[p] + cnt_lgt2[p]), -p) for p in range(100)]
        gains_f.sort(reverse=True)
        fold_split28_sets.append(set(-g[2] for g in gains_f[:28]))
        top55_f = [k for k, _ in sorted(cnt_tri.items(), key=lambda kv: (-kv[1], kv[0]))[:55]]
        fold_top55_sets.append(set(top55_f))
        fold_trans_ops.append(FactorizedOOFStringTransition11100(vocab, true_idx_tr[val_idx], oof_pred_idx[val_idx]))

    # Precompute string-to-column indicator masks for canonical W5 (128 cols) and W6 (256 cols)
    N = vocab.N
    oh_w5_canon = np.zeros((N, 128), dtype=np.float64)
    oh_w5_canon[np.arange(N), map_128] = 1.0
    oh_w6_canon = np.zeros((N, 256), dtype=np.float64)
    oh_w6_canon[np.arange(N), map_256] = 1.0

    # Which folds independently selected each canonical split bin?
    w5_col_active_folds = np.zeros((5, 128), dtype=np.float64)
    for fi in range(5):
        for p2 in range(100):
            if p2 not in s28_rank:
                # Unsplit 2-digit prefix: deterministic across all 5 folds
                w5_col_active_folds[fi, p2] = 1.0
            else:
                if p2 in fold_split28_sets[fi]:
                    w5_col_active_folds[fi, p2] = 1.0
                    w5_col_active_folds[fi, 100 + s28_rank[p2]] = 1.0

    w6_col_active_folds = np.zeros((5, 256), dtype=np.float64)
    for fi in range(5):
        w6_col_active_folds[fi, :200] = 1.0  # L=2 (0..99) and L=3 (100..199) are fixed deterministic 2-digit prefixes!
        w6_col_active_folds[fi, 255] = 1.0   # L=4 fallback state
        for r_idx, tri in enumerate(canon_top55):
            if tri in fold_top55_sets[fi]:
                w6_col_active_folds[fi, 200 + r_idx] = 1.0

    w5_fold_counts = w5_col_active_folds.sum(axis=0)  # (128,)
    w6_fold_counts = w6_col_active_folds.sum(axis=0)  # (256,)
    assert int(w5_fold_counts.min()) >= 1, f"Expected all W5 canonical bins selected in >=1 fold, min={w5_fold_counts.min()}"
    assert int(w6_fold_counts.min()) >= 1, f"Expected all W6 canonical bins selected in >=1 fold, min={w6_fold_counts.min()}"

    # Stream across 11,100 rows in chunks of 555: for each fold `fi`, project `fold_trans_ops[fi]` onto active canonical columns
    # (and for W6 state 255, project fold `fi`'s actual fallback `L==4 and tri not in fold_top55_sets[fi]`!)
    oh_w6_fold_fb: List[np.ndarray] = []
    for fi in range(5):
        fb_vec = np.array(
            [1.0 if (len(s) == 4 and (s[0], s[1], s[2]) not in fold_top55_sets[fi]) else 0.0 for s in vocab.strings],
            dtype=np.float64,
        )
        oh_w6_fold_fb.append(fb_vec)

    T_w5_xf = np.zeros((N, 128), dtype=np.float64)
    T_w6_xf = np.zeros((N, 256), dtype=np.float64)

    for s0 in range(0, N, 555):
        rows = np.arange(s0, min(N, s0 + 555), dtype=np.int32)
        acc5 = np.zeros((len(rows), 128), dtype=np.float64)
        acc6 = np.zeros((len(rows), 256), dtype=np.float64)
        for fi in range(5):
            P_f = fold_trans_ops[fi].compute_rows(rows)  # (chunk, 11100) fitted strictly on val_idx!
            proj5_f = P_f @ oh_w5_canon
            acc5 += proj5_f * w5_col_active_folds[fi][None, :]

            proj6_f = P_f @ oh_w6_canon
            proj6_f[:, 255] = P_f @ oh_w6_fold_fb[fi]  # Exact fold-specific L=4 fallback complement!
            acc6 += proj6_f * w6_col_active_folds[fi][None, :]

        acc5 /= w5_fold_counts[None, :]
        acc6 /= w6_fold_counts[None, :]
        acc5 /= np.clip(acc5.sum(axis=1, keepdims=True), 1e-15, None)
        acc6 /= np.clip(acc6.sum(axis=1, keepdims=True), 1e-15, None)
        T_w5_xf[rows] = acc5
        T_w6_xf[rows] = acc6

    assert float(np.max(np.abs(T_w5_xf.sum(axis=1) - 1.0))) < 1e-12
    assert float(np.max(np.abs(T_w6_xf.sum(axis=1) - 1.0))) < 1e-12

    c28_set = set(canon_split28)
    c55_set = set(canon_top55)
    jacc_w5 = [len(s & c28_set) / float(len(s | c28_set)) for s in fold_split28_sets]
    jacc_w6 = [len(s & c55_set) / float(len(s | c55_set)) for s in fold_top55_sets]
    diag = {
        "W5_canonical_split28_prefixes": canon_split28,
        "W5_fold_vs_canonical_jaccard": jacc_w5,
        "W5_mean_fold_jaccard": float(np.mean(jacc_w5)),
        "W5_split28_active_fold_counts": [int(w5_fold_counts[100 + r]) for r in range(28)],
        "W5_min_active_folds_across_128_bins": int(w5_fold_counts.min()),
        "W6_canonical_top55_triplets": [list(t) for t in canon_top55],
        "W6_fold_vs_canonical_jaccard": jacc_w6,
        "W6_mean_fold_jaccard": float(np.mean(jacc_w6)),
        "W6_top55_active_fold_counts": [int(w6_fold_counts[200 + r]) for r in range(55)],
        "W6_min_active_folds_across_256_bins": int(w6_fold_counts.min()),
        "crossfitted_T_w5_T_w6_consumed_in_decoding": True,
        "r021_meta_reference": r021_meta,
    }
    return map_128, map_256, T_w5_xf, T_w6_xf, diag


# ---------------------------------------------------------------------------
# 2. Fast Vectorized Receiver Bayes Decision Rules (`DEC_MAP`, `DEC_SLOT_MARGINAL`, `DEC_JOINT_MBR`)
# ---------------------------------------------------------------------------
class BayesStringDecoders11100:
    def __init__(self, vocab: r021_exp1.StringVocabulary11100) -> None:
        self.vocab = vocab
        I_pad4 = np.zeros((vocab.N, 44), dtype=np.float64)
        rows = np.arange(vocab.N)
        for i in range(4):
            I_pad4[rows, i * 11 + vocab.padded4[:, i]] = 1.0
        self.I_pad4 = I_pad4
        self.I_len3 = np.column_stack([(vocab.lengths == L).astype(np.float64) for L in (2, 3, 4)])

    def decode_map(self, probs_11100: np.ndarray) -> np.ndarray:
        return probs_11100.argmax(axis=1).astype(np.int32)

    def decode_slot_marginal(self, probs_11100: np.ndarray) -> List[Tuple[int, ...]]:
        p_len = probs_11100 @ self.I_len3
        L_hat = p_len.argmax(axis=1) + 2
        m44 = (probs_11100 @ self.I_pad4).reshape(len(probs_11100), 4, 11)
        dig_best = m44[:, :, :10].argmax(axis=2)
        return [tuple(int(dig_best[n, i]) for i in range(int(L_hat[n]))) for n in range(len(probs_11100))]

    def precompute_expected_pad4_match(self, probs_11100: np.ndarray) -> np.ndarray:
        m44 = probs_11100 @ self.I_pad4
        return 0.25 * (m44 @ self.I_pad4.T)

    def decode_joint_mbr(self, probs_11100: np.ndarray, exp_pad4: np.ndarray, lam: float) -> np.ndarray:
        if lam >= 1.0 - 1e-12:
            return probs_11100.argmax(axis=1).astype(np.int32)
        if lam <= 1e-12:
            return exp_pad4.argmax(axis=1).astype(np.int32)
        return (lam * probs_11100 + (1.0 - lam) * exp_pad4).argmax(axis=1).astype(np.int32)


def score_string_predictions(
    pred_strings: List[Tuple[int, ...]],
    true_strings: List[Tuple[int, ...]],
    grammar: r021_exp1.WholePlateGrammar11100,
) -> Dict[str, np.ndarray]:
    M = len(true_strings)
    p_em = np.zeros(M, dtype=np.float64)
    p_len_ok = np.zeros(M, dtype=np.float64)
    p_slot_ok = np.zeros(M, dtype=np.float64)
    p_slot_den = np.zeros(M, dtype=np.float64)
    p_tail_ok = np.zeros(M, dtype=np.float64)
    p_tail_den = np.zeros(M, dtype=np.float64)
    p_conf_ok = np.zeros(M, dtype=np.float64)
    p_conf_den = np.zeros(M, dtype=np.float64)
    p_lf_ok = np.zeros(M, dtype=np.float64)
    p_lf_den = np.zeros(M, dtype=np.float64)
    p_edit = np.zeros(M, dtype=np.float64)

    for m in range(M):
        st = true_strings[m]
        sp = pred_strings[m]
        Lt = len(st)
        p_slot_den[m] = float(Lt)
        p_em[m] = float(sp == st)
        p_len_ok[m] = float(len(sp) == Lt)
        p_edit[m] = float(r021_exp1.levenshtein_int(sp, st))
        for k, dt in enumerate(st):
            ok = float(k < len(sp) and sp[k] == dt)
            p_slot_ok[m] += ok
            if k >= 2:
                p_tail_den[m] += 1.0
                p_tail_ok[m] += ok
            if grammar.p_pos[Lt][k, dt] < 0.10:
                p_conf_den[m] += 1.0
                p_conf_ok[m] += ok
            if dt in LOW_FREQ_CLASSES:
                p_lf_den[m] += 1.0
                p_lf_ok[m] += ok
    return {
        "em": p_em,
        "len_ok": p_len_ok,
        "slot_ok": p_slot_ok,
        "slot_den": p_slot_den,
        "tail_ok": p_tail_ok,
        "tail_den": p_tail_den,
        "conf_ok": p_conf_ok,
        "conf_den": p_conf_den,
        "lf_ok": p_lf_ok,
        "lf_den": p_lf_den,
        "edit": p_edit,
    }


def main() -> None:
    t0 = time.time()
    fw_start = r021_exp1.verify_holdout_firewall()
    assert r021_exp1.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    iso_cert_p = ROUND_DIR / "results" / "isolated_eval_blind_reader_cert.json"
    if not iso_cert_p.exists():
        raise FileNotFoundError(f"Must freeze isolated_eval_blind_reader_cert.json BEFORE running EXP1: {iso_cert_p}")
    # STRICT ZERO-EVAL-ACCESS FIREWALL: Do NOT deserialize `isolated_eval_blind_reader_cert.json`
    # (which records clean_dev_eval_performance) until AFTER `dev_cal_selection_lock.json` is persisted in Phase B!
    print("[R022-EXP1 Preflight] Verified existence of pre-frozen isolated blind reader certificate (deferred deserialization until Phase B)...", flush=True)

    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = ROUND_DIR / "exp1_whole_plate_hybrid_and_mbr" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    r001_reader = r001_bb.Reader().eval().requires_grad_(False)
    r001_reader.load_state_dict(ckpt["models"][0])

    tr_raw = r021_exp1.load_wp_pool("dev_train")
    ca_pool = r021_exp1.load_wp_pool("dev_cal")
    # STRICT PRE-EVALUATION FIREWALL: `dev_eval` is NOT loaded or touched anywhere in Phase A!

    m_tr_l24 = (tr_raw["plate_lens"] >= 2) & (tr_raw["plate_lens"] <= 4)
    tr_pool = {k: v[m_tr_l24].copy() for k, v in tr_raw.items()}
    vocab = r021_exp1.StringVocabulary11100()
    decoders = BayesStringDecoders11100(vocab)

    def pool_true_idx(p: Dict[str, np.ndarray]) -> np.ndarray:
        return np.array(
            [vocab.str_to_idx[tuple(int(x) for x in p["plate_digits_padded"][m, : int(p["plate_lens"][m])].tolist())] for m in range(len(p["plate_lens"]))],
            dtype=np.int32,
        )

    true_idx_tr = pool_true_idx(tr_pool)
    true_idx_ca = pool_true_idx(ca_pool)

    x_tr_t = torch.from_numpy(tr_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    x_ca_t = torch.from_numpy(ca_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    L_tr_012 = torch.from_numpy(tr_pool["plate_lens"] - 2).long()
    Y_tr_pad4 = torch.from_numpy(tr_pool["plate_digits_padded"][:, :4]).long()

    # Step 1: Genuine End-to-End 5-Fold Plate-Grouped OOF (both `sub_h` AND `grammar_fold` fitted strictly on `tr_m`!)
    F_tr = r021_exp1.extract_fc_tokens(r001_reader, x_tr_t)
    F_ca = r021_exp1.extract_fc_tokens(r001_reader, x_ca_t)

    print("[R022-EXP1] Fitting genuine 5-fold plate-grouped OOF sequence heads + fold-specific grammars...", flush=True)
    oof_ll = np.zeros((len(x_tr_t), 3), dtype=np.float64)
    oof_pl = np.zeros((len(x_tr_t), 4, 11), dtype=np.float64)
    oof_log_ptx = np.zeros((len(x_tr_t), vocab.N), dtype=np.float64)
    rng_kf = np.random.default_rng(SEED_READER)
    folds = list(np.array_split(rng_kf.permutation(len(x_tr_t)), 5))

    fold_w5_maps: List[np.ndarray] = []
    fold_w6_maps: List[np.ndarray] = []
    fold_receipts: List[Dict[str, object]] = []
    for fi, val_idx in enumerate(folds):
        tr_m = np.ones(len(x_tr_t), dtype=bool)
        tr_m[val_idx] = False
        grammar_fold = r021_exp1.WholePlateGrammar11100(
            vocab, tr_pool["plate_lens"][tr_m], tr_pool["plate_digits_padded"][tr_m, :4]
        )
        w5_f, w6_f, _ = r021_exp1.build_length_aware_prefix_maps(
            vocab, tr_pool["plate_lens"][tr_m], tr_pool["plate_digits_padded"][tr_m, :4]
        )
        fold_w5_maps.append(w5_f)
        fold_w6_maps.append(w6_f)
        sub_h = r021_exp1.train_seq_head(F_tr[tr_m], L_tr_012[tr_m], Y_tr_pad4[tr_m], SEED_READER + 10 + fi, epochs=42)
        with torch.inference_mode():
            ll_v, pl_v = sub_h(F_tr[val_idx])
            oof_ll[val_idx] = ll_v.numpy().astype(np.float64)
            oof_pl[val_idx] = pl_v.numpy().astype(np.float64)
        lp_v = r021_exp1.logits_to_11100_loglik(oof_ll[val_idx], oof_pl[val_idx], vocab) + 0.35 * grammar_fold.log_p_seq[None, :]
        lp_v -= logsumexp(lp_v, axis=1, keepdims=True)
        oof_log_ptx[val_idx] = lp_v
        pred_v = lp_v.argmax(axis=1).astype(np.int32)
        fold_receipts.append({
            "fold": fi,
            "n_train_plates": int(np.sum(tr_m)),
            "n_val_plates": int(len(val_idx)),
            "fold_grammar_p_len": grammar_fold.p_len.tolist(),
            "heldout_oof_exact_match_pct": 100.0 * float(np.mean(pred_v == true_idx_tr[val_idx])),
            "heldout_oof_string_nll_nats": -float(np.mean(lp_v[np.arange(len(val_idx)), true_idx_tr[val_idx]])),
        })

    oof_pred_idx = oof_log_ptx.argmax(axis=1).astype(np.int32)
    oof_trans = FactorizedOOFStringTransition11100(vocab, true_idx_tr, oof_pred_idx)

    map_128_w5, map_256_w6, T_w5_xf, T_w6_xf, prefix_xf_diag = build_crossfitted_w5_w6_maps_and_transitions(
        vocab, tr_pool["plate_lens"], tr_pool["plate_digits_padded"][:, :4], true_idx_tr, oof_pred_idx, folds
    )
    for fi, val_idx in enumerate(folds):
        pred_v = oof_pred_idx[val_idx]
        fold_receipts[fi]["heldout_w5_fold_vs_canonical_agreement_pct"] = 100.0 * float(np.mean(fold_w5_maps[fi][pred_v] == map_128_w5[pred_v]))
        fold_receipts[fi]["heldout_w6_fold_vs_canonical_agreement_pct"] = 100.0 * float(np.mean(fold_w6_maps[fi][pred_v] == map_256_w6[pred_v]))
        fold_receipts[fi]["w5_split28_jaccard_vs_canonical"] = float(prefix_xf_diag["W5_fold_vs_canonical_jaccard"][fi])  # type: ignore[index]
        fold_receipts[fi]["w6_top55_jaccard_vs_canonical"] = float(prefix_xf_diag["W6_fold_vs_canonical_jaccard"][fi])    # type: ignore[index]

    # Full `dev_train` grammar & sequence head ONLY for disjoint `dev_cal` and (later in Phase B) `dev_eval`!
    grammar = r021_exp1.WholePlateGrammar11100(vocab, tr_pool["plate_lens"], tr_pool["plate_digits_padded"][:, :4])
    seq_head = r021_exp1.train_seq_head(F_tr, L_tr_012, Y_tr_pad4, SEED_READER, epochs=48)

    with torch.inference_mode():
        ll_ca, pl_ca = [t.numpy().astype(np.float64) for t in seq_head(F_ca)]
    log_ptx_ca = r021_exp1.logits_to_11100_loglik(ll_ca, pl_ca, vocab) + 0.35 * grammar.log_p_seq[None, :]
    log_ptx_ca -= logsumexp(log_ptx_ca, axis=1, keepdims=True)
    ptx_ca = np.exp(log_ptx_ca)
    src_map_idx_ca = ptx_ca.argmax(axis=1).astype(np.int32)

    # Step 2: Train `AuxTeacherWholePlateReader`, `WholePlateCodec24`, `Score_WP24` strictly on `dev_train`
    print("[R022-EXP1] Training AuxTeacher, WholePlateCodec24 & Score_WP24 strictly on dev_train (0 touch of isolated blind reader!)...", flush=True)
    aux_teacher = r021_exp1.train_wholeplate_blind_reader(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)
    enc24, sdec24, dec24 = r021_exp1.train_wholeplate_codec24(F_tr, x_tr_t, L_tr_012, Y_tr_pad4, aux_teacher)

    low_tr_t = F.adaptive_avg_pool2d(x_tr_t, (8, 16)).flatten(1)
    low_ca_t = F.adaptive_avg_pool2d(x_ca_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        z_tr = enc24(F_tr, low_tr_t).numpy().astype(np.float64)
        z_ca = enc24(F_ca, low_ca_t).numpy().astype(np.float64)
    z_tr *= math.sqrt(24.0) / np.linalg.norm(z_tr, axis=1, keepdims=True)
    z_ca *= math.sqrt(24.0) / np.linalg.norm(z_ca, axis=1, keepdims=True)
    z_prior_mean = z_tr.mean(axis=0)
    z_prior_mean_sph = z_prior_mean * (math.sqrt(24.0) / max(float(np.linalg.norm(z_prior_mean)), 1e-8))

    score24 = r021_exp1.train_wholeplate_score24(z_tr, tr_pool["plate_lens"] - 2, tr_pool["plate_digits_padded"][:, :4], steps=2400)

    def norm_entropy_from_log_ptx(log_p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lp = log_p - logsumexp(log_p, axis=1, keepdims=True)
        q = np.exp(lp)
        len_p = q @ decoders.I_len3
        pred_L = (len_p.argmax(axis=1) + 2).astype(np.int32)
        nent = np.zeros(len(q), dtype=np.float64)
        for L in (2, 3, 4):
            m = pred_L == L
            if np.any(m):
                qs = q[m][:, vocab.lengths == L]
                qs /= np.clip(qs.sum(axis=1, keepdims=True), 1e-15, None)
                nent[m] = -np.sum(qs * np.log(np.clip(qs, 1e-15, 1.0)), axis=1) / (float(L) * math.log(10.0))
        return pred_L, nent

    oof_pred_L_tr, oof_nent_tr = norm_entropy_from_log_ptx(oof_log_ptx)
    pred_L_ca, nent_ca = norm_entropy_from_log_ptx(log_ptx_ca)

    # Step 3: Build certified static string-to-codeword maps & project `FactorizedOOFStringTransition11100`
    gf4_mul = r022_codes.build_gf4_mul_table()
    gf8_mul = r022_codes.build_gf8_mul_table()
    gf16_mul = r021_codes.build_gf16_mul_table()

    def vec_map(fn: Callable[[Tuple[int, ...]], int]) -> np.ndarray:
        return np.array([int(fn(s)) for s in vocab.strings], dtype=np.int32)

    static_maps: Dict[str, Tuple[int, np.ndarray]] = {
        "W1a": (10, vocab.padded4[:, 0].copy()),
        "W1b": (10, vocab.padded4[:, 1].copy()),
        "W2":  (100, (10 * vocab.padded4[:, 0] + vocab.padded4[:, 1]).astype(np.int32)),
        "W4a": (16, vec_map(r021_codes.hash_w4a_mod16)),
        "W4b": (16, vec_map(lambda s: r021_codes.hash_w4b_gf16(s, gf16_mul))),
        "W5":  (128, map_128_w5),
        "W6":  (256, map_256_w6),
        "W7":  (11100, np.arange(vocab.N, dtype=np.int32)),
        "H1":  (16, vec_map(lambda s: r022_codes.hash_h1_16(s, gf4_mul))),
        "C1":  (16, vec_map(r022_codes.hash_c1_16)),
        "C4a": (8, vec_map(r022_codes.prefix_anchor_3bit_exact_len8)),
        "C4b": (8, vec_map(lambda s: r022_codes.hash_gf8_nonzero_digits(s, gf8_mul))),
        "H2":  (128, vec_map(lambda s: r022_codes.hash_h2_128(s, gf8_mul))),
        "C2a": (128, vec_map(r022_codes.hash_c2a_128)),
        "C2b": (128, vec_map(lambda s: r022_codes.hash_c2b_pure_coset_128(s, gf16_mul, gf8_mul))),
        "H3":  (256, vec_map(lambda s: r022_codes.hash_h3_256(s, gf16_mul))),
        "C3":  (256, vec_map(lambda s: r022_codes.hash_c3_double_gf16_mds_256(s, gf16_mul))),
    }
    print("[R022-EXP1] Projecting non-sparse 11,100x11,100 OOF transition matrix onto static maps & assigning fold-crossfitted W5/W6...", flush=True)
    fixed_algebraic_maps = {k: v for k, v in static_maps.items() if v[0] <= 256 and k not in ("W5", "W6")}
    T_oof_dict = oof_trans.project_static_maps(fixed_algebraic_maps)
    # Directly consume genuine 5-fold cross-fitted prefix transition projections for W5 and W6!
    T_pooled_ref = oof_trans.project_static_maps({"W5": static_maps["W5"], "W6": static_maps["W6"]})
    prefix_xf_diag["W5_max_abs_diff_vs_pooled_projection"] = float(np.max(np.abs(T_w5_xf - T_pooled_ref["W5"])))
    prefix_xf_diag["W5_mean_abs_diff_vs_pooled_projection"] = float(np.mean(np.abs(T_w5_xf - T_pooled_ref["W5"])))
    prefix_xf_diag["W6_max_abs_diff_vs_pooled_projection"] = float(np.max(np.abs(T_w6_xf - T_pooled_ref["W6"])))
    prefix_xf_diag["W6_mean_abs_diff_vs_pooled_projection"] = float(np.mean(np.abs(T_w6_xf - T_pooled_ref["W6"])))
    T_oof_dict["W5"] = T_w5_xf
    T_oof_dict["W6"] = T_w6_xf
    oof_trans.max_projected_row_sum_err = max(
        oof_trans.max_projected_row_sum_err,
        float(np.max(np.abs(T_w5_xf.sum(axis=1) - 1.0))),
        float(np.max(np.abs(T_w6_xf.sum(axis=1) - 1.0))),
    )

    oof_receipt_payload = {
        "round": "R022",
        "experiment_id": "R022-EXP1",
        "n_dev_train_plates_l2to4": int(len(x_tr_t)),
        "n_folds": 5,
        "oof_overall_exact_match_pct": 100.0 * oof_trans.oof_exact_acc,
        "max_full_11100_row_sum_err": oof_trans.max_full_11100_row_sum_err,
        "max_projected_row_sum_err": oof_trans.max_projected_row_sum_err,
        "prefix_map_crossfit_diagnostics": prefix_xf_diag,
        "per_fold_receipts": fold_receipts,
    }
    (out_dir / "oof_fold_receipts.json").write_text(json.dumps(oof_receipt_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Prebuild verified BPSK codebooks in `{-1, +1}`
    _, cb_8_16 = r021_codes.build_ext_hamming_8_4_all16()
    cb_8_10 = cb_8_16[:10]
    cb_8_8 = cb_8_16[:8]
    _, cb_12_128, _, _ = r021_codes.build_shortened_ext_hamming_12_7()
    _, cb_16_256_nr = r021_codes.build_nordstrom_robinson_16_256()
    _, cb_24_16384 = r021_codes.build_poly_code_24_14_d5()
    cb_24_11100 = cb_24_16384[:11100]

    cb_16_100_two84 = np.zeros((100, 16), dtype=np.float64)
    for d0 in range(10):
        for d1 in range(10):
            w = np.empty(16, dtype=np.float64)
            w[0::2] = cb_8_10[d0]
            w[1::2] = cb_8_10[d1]
            cb_16_100_two84[10 * d0 + d1] = w

    def encode_messages(ptx: np.ndarray, map_idx: np.ndarray, str_map: np.ndarray, M: int, use_post_marginal: bool) -> np.ndarray:
        if not use_post_marginal or M > 256:
            return str_map[map_idx]
        oh = np.zeros((vocab.N, M), dtype=np.float64)
        oh[np.arange(vocab.N), str_map] = 1.0
        msg_post = ptx @ oh
        return msg_post.argmax(axis=1).astype(np.int32)

    ca_true_pad4 = vocab.padded4[true_idx_ca]
    ca_active_mask = ca_true_pad4 < 10
    ca_total_slots = float(np.sum(ca_active_mask))

    def fast_cal_composite_score(pred_idx_ca: np.ndarray) -> float:
        em_frac = float(np.mean(pred_idx_ca == true_idx_ca))
        slot_hits = float(np.sum((vocab.padded4[pred_idx_ca] == ca_true_pad4) & ca_active_mask))
        return 50.0 * em_frac + 50.0 * (slot_hits / ca_total_slots)

    def make_arms_spec(b_plate: int) -> List[Tuple[str, str, float, int, str | None, np.ndarray | None]]:
        spec: List[Tuple[str, str, float, int, str | None, np.ndarray | None]] = [
            ("W0_PureAnalog_WholePlate_Gen", "historical_baseline", 0.0, 0, None, None),
            ("W1a_Pos0_4Bit_8D", "historical_baseline", math.log2(10.0), 8, "W1a", cb_8_10),
            ("W1b_Pos1_4Bit_8D", "historical_baseline", math.log2(10.0), 8, "W1b", cb_8_10),
            ("W2_R021_TwoDigits_Independent84_16D", "historical_baseline", 2.0 * math.log2(10.0), 16, "W2", cb_16_100_two84),
            ("W4a_Mod16_PolyHash_8D", "historical_baseline", 4.0, 8, "W4a", cb_8_16),
            ("W4b_GF16_Coset_8D", "historical_baseline", 4.0, 8, "W4b", cb_8_16),
            ("W5_Hamming127_PurePrefix_12D", "historical_baseline", 7.0, 12, "W5", cb_12_128),
            ("W6_NR16_PurePrefix_16D", "historical_baseline", 8.0, 16, "W6", cb_16_256_nr),
            ("H1_Hybrid84_Anchor2_GF4Tail2_8D", "primary_candidate", 4.0, 8, "H1", cb_8_16),
            ("C1_Control84_Anchor2_Pos1_2_8D", "adversarial_control", 4.0, 8, "C1", cb_8_16),
            ("H2_Hybrid127_Anchor4_GF8Parity3_12D", "primary_candidate", 7.0, 12, "H2", cb_12_128),
            ("C2a_Control127_Anchor4_Pos1_3_12D", "adversarial_control", 7.0, 12, "C2a", cb_12_128),
            ("C2b_Control127_PureCoset_GF16xGF8_12D", "adversarial_control", 7.0, 12, "C2b", cb_12_128),
            (
                "H3_HybridNR16_Anchor4_GF16Parity4_16D",
                "primary_candidate" if b_plate == 24 else "pure_digital_diagnostic_at_B16",
                8.0,
                16,
                "H3",
                cb_16_256_nr,
            ),
            ("C3_ControlNR16_DoubleGF16_MDS_16D", "adversarial_control", 8.0, 16, "C3", cb_16_256_nr),
            ("C4a_Control84_Fixed3Bit_Prefix_8D", "adversarial_control", 3.0, 8, "C4a", cb_8_8),
            ("C4b_Control84_Fixed3Bit_GF8_8D", "adversarial_control", 3.0, 8, "C4b", cb_8_8),
            ("H4a_Switched84_NormEntropy_1BitBilled_8D", "primary_candidate", 4.0, 8, "H4a", cb_8_16),
            ("H4b_Control84_PredLenSwitch_1BitBilled_8D", "adversarial_control", 4.0, 8, "H4b", cb_8_16),
        ]
        if b_plate == 24:
            spec.append(("W7_Poly24_14_FullString_24D", "historical_baseline", math.log2(11100.0), 24, "W7", cb_24_11100))
        return spec

    LAMBDA_GRID = (0.0, 0.15, 0.30, 0.50, 0.75, 1.0)
    E_FRAC_GRID = (0.35, 0.50, 0.65)
    ALPHA_GRID = (0.45, 0.70, 1.00, 1.35)

    # =========================================================================
    # PHASE A: `dev_cal`-ONLY Calibration & Deterministic Winner Lock
    #          (ZERO `dev_eval` evaluation or printing allowed before persisting lock!)
    # =========================================================================
    print("[R022-EXP1 PHASE A] Running dev_cal-only calibration & deterministic candidate selection (0 dev_eval bytes loaded)...", flush=True)
    ch_ca_by_b: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    vis_cal_caches_by_b: Dict[int, Dict[str, Dict[Tuple[Tuple[int, ...], float], Dict[str, object]]]] = {}
    locked_arm_params: Dict[Tuple[int, str, str], Dict[str, object]] = {}
    locked_budget_winners: Dict[str, Dict[str, object]] = {}

    for b_plate in (16, 24):
        ch_ca_by_b[b_plate] = {}
        vis_cal_caches_by_b[b_plate] = {}
        for ch_name, is_fb, ch_off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
            ch_ca_by_b[b_plate][ch_name] = r021_exp1.simulate_plate_channel(len(z_ca), b_plate, is_fb, SEED_MAIN + b_plate * 10 + ch_off + 1)
            vis_cal_caches_by_b[b_plate][ch_name] = {}

        def get_vis_cal(b_p: int, ch_name: str, vis_coords: List[int], e_vis: float) -> Dict[str, object]:
            vc = vis_cal_caches_by_b[b_p][ch_name]
            key = (tuple(vis_coords), round(e_vis, 4))
            if key in vc:
                return vc[key]
            ch_ca = ch_ca_by_b[b_p][ch_name]
            d_vis = len(vis_coords)
            if d_vis == 0:
                res0 = {
                    "log_pv_ca": np.tile(grammar.log_p_seq, (len(z_ca), 1)),
                    "u_ca": np.zeros((len(z_ca), 0), dtype=np.float64),
                    "pca_p": None,
                    "cal_v": None,
                }
                vc[key] = res0
                return res0
            pca_p = r021_exp1.fit_pca24_subspace(z_tr, d_vis, e_vis)
            pr_ca = (z_ca - pca_p["center"]) @ pca_p["axes"]
            u_ca = pr_ca * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(pr_ca, axis=1, keepdims=True), 1e-8))
            yv_ca = ch_ca["H"][:, vis_coords] * u_ca + ch_ca["noise"][:, vis_coords]
            zm_ca, zu_ca = r021_exp1.reconstruct_visual_latents24(yv_ca, ch_ca["H"][:, vis_coords], ch_ca["sigma"], pca_p, score24)
            evm_ca = r021_exp1.eval_latent_seq24(zm_ca, sdec24)
            evu_ca = r021_exp1.eval_latent_seq24(zu_ca, sdec24)
            snrv_ca = np.mean((ch_ca["H"][:, vis_coords] / ch_ca["sigma"][:, None]) ** 2, axis=1)
            cal_v = r021_exp1.fit_visual_11100_calibrator(
                evm_ca["ll_src"], evm_ca["pl_src"], evu_ca["ll_src"], evu_ca["pl_src"], snrv_ca, true_idx_ca, vocab, grammar
            )
            lp_ca = r021_exp1.apply_visual_11100_calibrator(
                evm_ca["ll_src"], evm_ca["pl_src"], evu_ca["ll_src"], evu_ca["pl_src"], snrv_ca, cal_v, vocab, grammar
            )
            out_v = {"log_pv_ca": lp_ca, "u_ca": u_ca, "pca_p": pca_p, "cal_v": cal_v}
            vc[key] = out_v
            return out_v

        arms_spec = make_arms_spec(b_plate)
        cal_composite_by_arm_ch: Dict[Tuple[str, str], float] = {}

        for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
            ch_ca = ch_ca_by_b[b_plate][ch_name]
            for arm_name, role, info_bits, d_prot, mkey, cb_pm1 in arms_spec:
                prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_plate, d_prot)
                d_vis = len(vis_coords)
                g_best = None
                p_m1_by_L = None

                if d_prot == 0:
                    best_ep, best_al, best_pm_tx = 0.0, 0.0, False
                    vb = get_vis_cal(b_plate, ch_name, vis_coords, float(b_plate))
                    log_post_ca = vb["log_pv_ca"].copy()  # type: ignore[union-attr]
                elif mkey == "W7":
                    assert cb_pm1 is not None
                    best_ep, best_pm_tx = float(b_plate), False
                    vb = get_vis_cal(b_plate, ch_name, [], 0.0)
                    scb = cb_pm1 * 1.0
                    y_ca_p = ch_ca["H"] * scb[src_map_idx_ca] + ch_ca["noise"]
                    hs_ca = ch_ca["H"] / (ch_ca["sigma"][:, None] ** 2)
                    lch_ca = (y_ca_p * hs_ca) @ scb.T
                    lch_ca -= lch_ca.max(axis=1, keepdims=True)
                    ll_p_ca = oof_trans.apply_exact_identity_loglik(np.exp(lch_ca))

                    best_al, best_sc = 1.0, -1.0
                    for al in ALPHA_GRID:
                        pr = (vb["log_pv_ca"] + al * ll_p_ca).argmax(axis=1)
                        sc = fast_cal_composite_score(pr)
                        if sc > best_sc:
                            best_sc, best_al = sc, al
                    tot_ca = vb["log_pv_ca"] + best_al * ll_p_ca
                    log_post_ca = tot_ca - logsumexp(tot_ca, axis=1, keepdims=True)
                elif mkey in ("H4a", "H4b"):
                    assert cb_pm1 is not None
                    map0 = static_maps["C4a"][1]
                    map1 = static_maps["C4b"][1]
                    T0 = T_oof_dict["C4a"]
                    T1 = T_oof_dict["C4b"]
                    if mkey == "H4a":
                        cand_gates = [float(np.quantile(oof_nent_tr, q)) for q in (0.30, 0.50, 0.70)]
                    else:
                        # Strict preregistered routing control: `L_hat <= 3` vs `L_hat == 4` (`gate = 3.5`)!
                        cand_gates = [3.5]

                    best_cfg = (-1.0, cand_gates[0], 0.5 * b_plate, 1.0, False)
                    for g_val in cand_gates:
                        m1_tr = (oof_nent_tr <= g_val) if mkey == "H4a" else (oof_pred_L_tr <= g_val)
                        m1_ca = (nent_ca <= g_val) if mkey == "H4a" else (pred_L_ca <= g_val)
                        pm1_L = np.array(
                            [(np.sum(m1_tr[tr_pool["plate_lens"] == L]) + 1.0) / (np.sum(tr_pool["plate_lens"] == L) + 2.0) for L in (2, 3, 4)],
                            dtype=np.float64,
                        )
                        T_sw = oof_trans.build_switched_transition(T0, T1, pm1_L)
                        for pm_tx in (False, True):
                            msg0_ca = encode_messages(ptx_ca, src_map_idx_ca, map0, 8, pm_tx)
                            msg1_ca = 8 + encode_messages(ptx_ca, src_map_idx_ca, map1, 8, pm_tx)
                            m_ca = np.where(m1_ca, msg1_ca, msg0_ca)
                            for frac in E_FRAC_GRID:
                                ep = round(float(b_plate) * frac, 4)
                                vb_t = get_vis_cal(b_plate, ch_name, vis_coords, round(float(b_plate) - ep, 4))
                                scb = cb_pm1 * math.sqrt(ep / float(d_prot))
                                yp = ch_ca["H"][:, prot_coords] * scb[m_ca] + ch_ca["noise"][:, prot_coords]
                                lch = -np.sum((yp[:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
                                lch -= lch.max(axis=1, keepdims=True)
                                ll_p = np.log(np.clip(np.exp(lch) @ T_sw.T, 1e-25, None))
                                for al in ALPHA_GRID:
                                    pr = (vb_t["log_pv_ca"] + al * ll_p).argmax(axis=1)
                                    sc = fast_cal_composite_score(pr)
                                    if sc > best_cfg[0]:
                                        best_cfg = (sc, g_val, ep, al, pm_tx)

                    _, g_best, best_ep, best_al, best_pm_tx = best_cfg
                    m1_tr = (oof_nent_tr <= g_best) if mkey == "H4a" else (oof_pred_L_tr <= g_best)
                    m1_ca = (nent_ca <= g_best) if mkey == "H4a" else (pred_L_ca <= g_best)
                    p_m1_by_L = np.array(
                        [(np.sum(m1_tr[tr_pool["plate_lens"] == L]) + 1.0) / (np.sum(tr_pool["plate_lens"] == L) + 2.0) for L in (2, 3, 4)],
                        dtype=np.float64,
                    )
                    T_sw = oof_trans.build_switched_transition(T0, T1, p_m1_by_L)
                    m_ca = np.where(m1_ca, 8 + encode_messages(ptx_ca, src_map_idx_ca, map1, 8, best_pm_tx), encode_messages(ptx_ca, src_map_idx_ca, map0, 8, best_pm_tx))
                    vb = get_vis_cal(b_plate, ch_name, vis_coords, round(float(b_plate) - best_ep, 4))
                    scb = cb_pm1 * math.sqrt(best_ep / float(d_prot))
                    yp_ca = ch_ca["H"][:, prot_coords] * scb[m_ca] + ch_ca["noise"][:, prot_coords]
                    lch_ca = -np.sum((yp_ca[:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
                    lch_ca -= lch_ca.max(axis=1, keepdims=True)
                    tot_ca = vb["log_pv_ca"] + best_al * np.log(np.clip(np.exp(lch_ca) @ T_sw.T, 1e-25, None))
                    log_post_ca = tot_ca - logsumexp(tot_ca, axis=1, keepdims=True)
                else:
                    assert mkey is not None and cb_pm1 is not None
                    M_st, str_map = static_maps[mkey]
                    T_mat = T_oof_dict[mkey]
                    e_fracs = (1.0,) if d_vis == 0 else E_FRAC_GRID
                    best_cfg_s = (-1.0, float(b_plate) * e_fracs[0], 1.0, False)
                    for pm_tx in (False, True):
                        m_ca_try = encode_messages(ptx_ca, src_map_idx_ca, str_map, M_st, pm_tx)
                        for frac in e_fracs:
                            ep = round(float(b_plate) * frac, 4)
                            vb_t = get_vis_cal(b_plate, ch_name, vis_coords, round(float(b_plate) - ep, 4))
                            scb = cb_pm1 * math.sqrt(ep / float(d_prot))
                            yp = ch_ca["H"][:, prot_coords] * scb[m_ca_try] + ch_ca["noise"][:, prot_coords]
                            lch = -np.sum((yp[:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
                            lch -= lch.max(axis=1, keepdims=True)
                            ll_p = np.log(np.clip(np.exp(lch) @ T_mat.T, 1e-25, None))
                            for al in ALPHA_GRID:
                                pr = (vb_t["log_pv_ca"] + al * ll_p).argmax(axis=1)
                                sc = fast_cal_composite_score(pr)
                                if sc > best_cfg_s[0]:
                                    best_cfg_s = (sc, ep, al, pm_tx)

                    _, best_ep, best_al, best_pm_tx = best_cfg_s
                    m_ca = encode_messages(ptx_ca, src_map_idx_ca, str_map, M_st, best_pm_tx)
                    vb = get_vis_cal(b_plate, ch_name, vis_coords, round(float(b_plate) - best_ep, 4))
                    scb = cb_pm1 * math.sqrt(best_ep / float(d_prot))
                    yp_ca = ch_ca["H"][:, prot_coords] * scb[m_ca] + ch_ca["noise"][:, prot_coords]
                    lch_ca = -np.sum((yp_ca[:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
                    lch_ca -= lch_ca.max(axis=1, keepdims=True)
                    tot_ca = vb["log_pv_ca"] + best_al * np.log(np.clip(np.exp(lch_ca) @ T_mat.T, 1e-25, None))
                    log_post_ca = tot_ca - logsumexp(tot_ca, axis=1, keepdims=True)

                probs_ca = np.exp(log_post_ca)
                exp_pad4_ca = decoders.precompute_expected_pad4_match(probs_ca)
                best_lam, best_mbr_ca = 1.0, -1.0
                for lam in LAMBDA_GRID:
                    pr_ca_mbr = decoders.decode_joint_mbr(probs_ca, exp_pad4_ca, lam)
                    sc = fast_cal_composite_score(pr_ca_mbr)
                    if sc > best_mbr_ca:
                        best_mbr_ca, best_lam = sc, lam

                cal_composite_by_arm_ch[(arm_name, ch_name)] = best_mbr_ca
                locked_arm_params[(b_plate, ch_name, arm_name)] = {
                    "E_prot": best_ep,
                    "alpha_prot": best_al,
                    "tx_posterior_marginal": bool(best_pm_tx),
                    "rx_mbr_lambda": best_lam,
                    "cal_composite_score": best_mbr_ca,
                    "switch_gate": g_best,
                    "p_mode1_by_true_len": p_m1_by_L.tolist() if p_m1_by_L is not None else None,
                }

        cand_pool = [a[0] for a in arms_spec if a[1] == "primary_candidate"]
        best_cand = max(
            cand_pool,
            key=lambda ak: 0.5 * (cal_composite_by_arm_ch[(ak, "C0_AWGN")] + cal_composite_by_arm_ch[(ak, "C1_Fading_BurstErasure")]),
        )
        locked_budget_winners[f"B{b_plate}"] = {
            "selected_arm": best_cand,
            "candidate_pool": cand_pool,
            "dev_cal_mean_c0_c1_composite_scores": {
                ak: 0.5 * (cal_composite_by_arm_ch[(ak, "C0_AWGN")] + cal_composite_by_arm_ch[(ak, "C1_Fading_BurstErasure")])
                for ak in cand_pool
            },
        }

    cal_lock_payload = {
        "round": "R022",
        "experiment_id": "R022-EXP1",
        "locked_before_dev_eval_touch": True,
        "budget_selected_winners": locked_budget_winners,
        "locked_arm_hyperparameters": {
            f"B{bp}__{cn}__{an}": pv for (bp, cn, an), pv in locked_arm_params.items()
        },
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(json.dumps(cal_lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R022-EXP1 PHASE A LOCKED & PERSISTED] "
        f"B16 winner={locked_budget_winners['B16']['selected_arm']} | "
        f"B24 winner={locked_budget_winners['B24']['selected_arm']}",
        flush=True,
    )

    # =========================================================================
    # PHASE B: Load `dev_eval` & Blind-Reader Certificate FOR THE FIRST TIME & Run Single-Pass Evaluation
    # =========================================================================
    iso_cert = json.loads(iso_cert_p.read_text(encoding="utf-8"))
    ev_pool = r021_exp1.load_wp_pool("dev_eval")
    true_idx_ev = pool_true_idx(ev_pool)
    ev_true_strings = [vocab.strings[int(i)] for i in true_idx_ev.tolist()]
    x_ev_t = torch.from_numpy(ev_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    F_ev = r021_exp1.extract_fc_tokens(r001_reader, x_ev_t)
    with torch.inference_mode():
        ll_ev, pl_ev = [t.numpy().astype(np.float64) for t in seq_head(F_ev)]
        low_ev_t = F.adaptive_avg_pool2d(x_ev_t, (8, 16)).flatten(1)
        z_ev = enc24(F_ev, low_ev_t).numpy().astype(np.float64)
    z_ev *= math.sqrt(24.0) / np.linalg.norm(z_ev, axis=1, keepdims=True)
    log_ptx_ev = r021_exp1.logits_to_11100_loglik(ll_ev, pl_ev, vocab) + 0.35 * grammar.log_p_seq[None, :]
    log_ptx_ev -= logsumexp(log_ptx_ev, axis=1, keepdims=True)
    ptx_ev = np.exp(log_ptx_ev)
    src_map_idx_ev = ptx_ev.argmax(axis=1).astype(np.int32)
    pred_L_ev, nent_ev = norm_entropy_from_log_ptx(log_ptx_ev)

    ch_ev_by_b: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    for b_plate in (16, 24):
        ch_ev_by_b[b_plate] = {}
        for ch_name, is_fb, ch_off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
            ch_ev_by_b[b_plate][ch_name] = r021_exp1.simulate_plate_channel(len(z_ev), b_plate, is_fb, SEED_MAIN + b_plate * 10 + ch_off + 2)

    w_boot = r021_exp1.build_plate_bootstrap_weights(len(true_idx_ev), n_boot=10000)
    recon_to_save: Dict[str, np.ndarray] = {}

    with torch.inference_mode():
        rgb_noiseless_ev = (dec24(torch.from_numpy(z_ev.astype(np.float32))).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    recon_to_save["STAGE2_NOISELESS_24D_CODEC"] = rgb_noiseless_ev

    all_arm_rows: List[Dict[str, object]] = []
    summary_budgets: Dict[str, Dict[str, object]] = {}

    for b_plate in (16, 24):
        b_k = f"B{b_plate}"
        summary_budgets[b_k] = {"dev_cal_deterministic_selected_candidate": locked_budget_winners[b_k]}
        arms_spec = make_arms_spec(b_plate)
        vis_ev_cache: Dict[Tuple[str, Tuple[int, ...], float], Dict[str, object]] = {}

        def get_vis_ev(ch_name: str, vis_coords: List[int], e_vis: float) -> Dict[str, object]:
            ck = (ch_name, tuple(vis_coords), round(e_vis, 4))
            if ck in vis_ev_cache:
                return vis_ev_cache[ck]
            ch_ev = ch_ev_by_b[b_plate][ch_name]
            d_vis = len(vis_coords)
            if d_vis == 0:
                res0 = {
                    "log_pv_ev": np.tile(grammar.log_p_seq, (len(z_ev), 1)),
                    "z_init_ev": np.tile(z_prior_mean_sph, (len(z_ev), 1)),
                    "sig_eff_ev": np.full(len(z_ev), 1.35, dtype=np.float64),
                    "u_ev": np.zeros((len(z_ev), 0), dtype=np.float64),
                }
                vis_ev_cache[ck] = res0
                return res0
            vcal = vis_cal_caches_by_b[b_plate][ch_name][(tuple(vis_coords), round(e_vis, 4))]
            pca_p = vcal["pca_p"]
            cal_v = vcal["cal_v"]
            pr_ev = (z_ev - pca_p["center"]) @ pca_p["axes"]  # type: ignore[index]
            u_ev = pr_ev * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(pr_ev, axis=1, keepdims=True), 1e-8))
            yv_ev = ch_ev["H"][:, vis_coords] * u_ev + ch_ev["noise"][:, vis_coords]
            zm_ev, zu_ev = r021_exp1.reconstruct_visual_latents24(yv_ev, ch_ev["H"][:, vis_coords], ch_ev["sigma"], pca_p, score24)  # type: ignore[arg-type]
            evm_ev = r021_exp1.eval_latent_seq24(zm_ev, sdec24)
            evu_ev = r021_exp1.eval_latent_seq24(zu_ev, sdec24)
            snrv_ev = np.mean((ch_ev["H"][:, vis_coords] / ch_ev["sigma"][:, None]) ** 2, axis=1)
            lp_ev = r021_exp1.apply_visual_11100_calibrator(
                evm_ev["ll_src"], evm_ev["pl_src"], evu_ev["ll_src"], evu_ev["pl_src"], snrv_ev, cal_v, vocab, grammar  # type: ignore[arg-type]
            )
            sig_eff_ev = np.clip(1.0 / np.sqrt(np.maximum(snrv_ev * (d_vis / 24.0), 0.14)), 0.35, 1.35)
            out_v = {"log_pv_ev": lp_ev, "z_init_ev": zm_ev, "sig_eff_ev": sig_eff_ev, "u_ev": u_ev}
            vis_ev_cache[ck] = out_v
            return out_v

        for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
            ch_ev = ch_ev_by_b[b_plate][ch_name]
            ch_arms_out: Dict[str, Dict[str, object]] = {}
            plate_vecs: Dict[str, Dict[str, np.ndarray]] = {}

            for arm_name, role, info_bits, d_prot, mkey, cb_pm1 in arms_spec:
                lpar = locked_arm_params[(b_plate, ch_name, arm_name)]
                best_ep = float(lpar["E_prot"])               # type: ignore[arg-type]
                best_al = float(lpar["alpha_prot"])           # type: ignore[arg-type]
                best_pm_tx = bool(lpar["tx_posterior_marginal"])
                best_lam = float(lpar["rx_mbr_lambda"])       # type: ignore[arg-type]
                best_mbr_ca = float(lpar["cal_composite_score"])  # type: ignore[arg-type]

                prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_plate, d_prot)
                d_vis = len(vis_coords)
                sw_meta: Dict[str, object] = {}

                if d_prot == 0:
                    vb = get_vis_ev(ch_name, vis_coords, float(b_plate))
                    log_post_ev = vb["log_pv_ev"].copy()  # type: ignore[union-attr]
                    tx_ev = np.zeros((len(z_ev), b_plate), dtype=np.float64)
                    tx_ev[:, vis_coords] = vb["u_ev"]     # type: ignore[assignment]
                elif mkey == "W7":
                    assert cb_pm1 is not None
                    vb = get_vis_ev(ch_name, [], 0.0)
                    scb = cb_pm1 * 1.0
                    tx_ev = scb[src_map_idx_ev]
                    y_ev_p = ch_ev["H"] * tx_ev + ch_ev["noise"]
                    hs_ev = ch_ev["H"] / (ch_ev["sigma"][:, None] ** 2)
                    lch_ev = (y_ev_p * hs_ev) @ scb.T
                    lch_ev -= lch_ev.max(axis=1, keepdims=True)
                    ll_p_ev = oof_trans.apply_exact_identity_loglik(np.exp(lch_ev))
                    tot_ev = vb["log_pv_ev"] + best_al * ll_p_ev
                    log_post_ev = tot_ev - logsumexp(tot_ev, axis=1, keepdims=True)
                elif mkey in ("H4a", "H4b"):
                    assert cb_pm1 is not None
                    g_best = float(lpar["switch_gate"])  # type: ignore[arg-type]
                    p_m1_by_L = np.array(lpar["p_mode1_by_true_len"], dtype=np.float64)
                    map0 = static_maps["C4a"][1]
                    map1 = static_maps["C4b"][1]
                    T_sw = oof_trans.build_switched_transition(T_oof_dict["C4a"], T_oof_dict["C4b"], p_m1_by_L)
                    m1_ev = (nent_ev <= g_best) if mkey == "H4a" else (pred_L_ev <= g_best)
                    m_ev = np.where(m1_ev, 8 + encode_messages(ptx_ev, src_map_idx_ev, map1, 8, best_pm_tx), encode_messages(ptx_ev, src_map_idx_ev, map0, 8, best_pm_tx))
                    vb = get_vis_ev(ch_name, vis_coords, round(float(b_plate) - best_ep, 4))
                    scb = cb_pm1 * math.sqrt(best_ep / float(d_prot))
                    tx_ev = np.zeros((len(z_ev), b_plate), dtype=np.float64)
                    tx_ev[:, prot_coords] = scb[m_ev]
                    tx_ev[:, vis_coords] = vb["u_ev"]  # type: ignore[assignment]
                    y_ev_ch = ch_ev["H"] * tx_ev + ch_ev["noise"]
                    lch_ev = -np.sum((y_ev_ch[:, prot_coords][:, None, :] - ch_ev["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ev["sigma"][:, None] ** 2))
                    lch_ev -= lch_ev.max(axis=1, keepdims=True)
                    tot_ev = vb["log_pv_ev"] + best_al * np.log(np.clip(np.exp(lch_ev) @ T_sw.T, 1e-25, None))
                    log_post_ev = tot_ev - logsumexp(tot_ev, axis=1, keepdims=True)
                    sw_meta = {
                        "cal_selected_switch_gate": g_best,
                        "eval_mode1_gf8_fraction_overall": float(np.mean(m1_ev)),
                        "eval_mode1_gf8_fraction_by_true_len": {f"L{L}": float(np.mean(m1_ev[ev_pool["plate_lens"] == L])) for L in (2, 3, 4)},
                    }
                else:
                    assert mkey is not None and cb_pm1 is not None
                    M_st, str_map = static_maps[mkey]
                    T_mat = T_oof_dict[mkey]
                    m_ev = encode_messages(ptx_ev, src_map_idx_ev, str_map, M_st, best_pm_tx)
                    vb = get_vis_ev(ch_name, vis_coords, round(float(b_plate) - best_ep, 4))
                    scb = cb_pm1 * math.sqrt(best_ep / float(d_prot))
                    tx_ev = np.zeros((len(z_ev), b_plate), dtype=np.float64)
                    tx_ev[:, prot_coords] = scb[m_ev]
                    if d_vis > 0:
                        tx_ev[:, vis_coords] = vb["u_ev"]  # type: ignore[assignment]
                    y_ev_ch = ch_ev["H"] * tx_ev + ch_ev["noise"]
                    lch_ev = -np.sum((y_ev_ch[:, prot_coords][:, None, :] - ch_ev["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ev["sigma"][:, None] ** 2))
                    lch_ev -= lch_ev.max(axis=1, keepdims=True)
                    tot_ev = vb["log_pv_ev"] + best_al * np.log(np.clip(np.exp(lch_ev) @ T_mat.T, 1e-25, None))
                    log_post_ev = tot_ev - logsumexp(tot_ev, axis=1, keepdims=True)

                max_e_err = float(np.max(np.abs(np.sum(tx_ev ** 2, axis=1) - float(b_plate))))
                assert max_e_err < 1e-11, f"Energy violation on {arm_name}: {max_e_err}"

                probs_ev = np.exp(log_post_ev)
                exp_pad4_ev = decoders.precompute_expected_pad4_match(probs_ev)
                pred_map_idx = decoders.decode_map(probs_ev)
                pred_mbr_idx = decoders.decode_joint_mbr(probs_ev, exp_pad4_ev, best_lam)
                pred_lam0_idx = decoders.decode_joint_mbr(probs_ev, exp_pad4_ev, 0.0)
                pred_marg_strs = decoders.decode_slot_marginal(probs_ev)

                sc_map = score_string_predictions([vocab.strings[int(i)] for i in pred_map_idx], ev_true_strings, grammar)
                sc_mbr = score_string_predictions([vocab.strings[int(i)] for i in pred_mbr_idx], ev_true_strings, grammar)
                sc_lam0 = score_string_predictions([vocab.strings[int(i)] for i in pred_lam0_idx], ev_true_strings, grammar)
                sc_mrg = score_string_predictions(pred_marg_strs, ev_true_strings, grammar)

                cond47 = r021_exp1.string_posteriors_to_cond47(probs_ev, vocab)
                z_gen = r021_exp1.sample_score24(
                    score24, vb["z_init_ev"], np.ones((len(z_ev), 24)), vb["sig_eff_ev"], cond47, 1.0, vb["z_init_ev"]  # type: ignore[arg-type]
                )
                ev_aux = r021_exp1.eval_rendered_pixels24(z_gen, x_ev_t, dec24, aux_teacher)
                aux_pred_idx = (r021_exp1.logits_to_11100_loglik(ev_aux["ll_blind"], ev_aux["pl_blind"], vocab) + 0.35 * grammar.log_p_seq[None, :]).argmax(1)
                sc_aux = score_string_predictions([vocab.strings[int(i)] for i in aux_pred_idx], ev_true_strings, grammar)

                with torch.inference_mode():
                    rgb_u8 = (dec24(torch.from_numpy(z_gen.astype(np.float32))).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
                recon_key = f"B{b_plate}__{ch_name}__{arm_name}"
                recon_to_save[recon_key] = rgb_u8

                em_map, em_map_lo, em_map_hi = r021_exp1.boot_mean_ci(sc_map["em"], w_boot)
                sa_map, sa_map_lo, sa_map_hi = r021_exp1.boot_ratio_ci(sc_map["slot_ok"], sc_map["slot_den"], w_boot)

                em_mbr, em_mbr_lo, em_mbr_hi = r021_exp1.boot_mean_ci(sc_mbr["em"], w_boot)
                la_mbr, _, _ = r021_exp1.boot_mean_ci(sc_mbr["len_ok"], w_boot)
                sa_mbr, sa_mbr_lo, sa_mbr_hi = r021_exp1.boot_ratio_ci(sc_mbr["slot_ok"], sc_mbr["slot_den"], w_boot)
                ta_mbr, _, _ = r021_exp1.boot_ratio_ci(sc_mbr["tail_ok"], sc_mbr["tail_den"], w_boot)
                ca_mbr, _, _ = r021_exp1.boot_ratio_ci(sc_mbr["conf_ok"], sc_mbr["conf_den"], w_boot)
                lf_mbr, _, _ = r021_exp1.boot_ratio_ci(sc_mbr["lf_ok"], sc_mbr["lf_den"], w_boot)
                cer_mbr, _, _ = r021_exp1.boot_ratio_ci(sc_mbr["edit"], sc_mbr["slot_den"], w_boot)

                em_lam0, _, _ = r021_exp1.boot_mean_ci(sc_lam0["em"], w_boot)
                sa_lam0, _, _ = r021_exp1.boot_ratio_ci(sc_lam0["slot_ok"], sc_lam0["slot_den"], w_boot)

                sa_mrg, _, _ = r021_exp1.boot_ratio_ci(sc_mrg["slot_ok"], sc_mrg["slot_den"], w_boot)
                em_mrg, _, _ = r021_exp1.boot_mean_ci(sc_mrg["em"], w_boot)

                aux_sa, _, _ = r021_exp1.boot_ratio_ci(sc_aux["slot_ok"], sc_aux["slot_den"], w_boot)
                aux_em, _, _ = r021_exp1.boot_mean_ci(sc_aux["em"], w_boot)
                psnr_est, psnr_lo, psnr_hi = r021_exp1.boot_mean_ci(ev_aux["psnr"], w_boot, scale=1.0)
                nll_vec = -log_post_ev[np.arange(len(true_idx_ev)), true_idx_ev]
                nll_str = float(np.mean(nll_vec))

                plate_vecs[arm_name] = {
                    "em_map": sc_map["em"],
                    "slot_map": sc_map["slot_ok"],
                    "em_mbr": sc_mbr["em"],
                    "len_mbr": sc_mbr["len_ok"],
                    "slot_mbr": sc_mbr["slot_ok"],
                    "tail_mbr": sc_mbr["tail_ok"],
                    "conf_mbr": sc_mbr["conf_ok"],
                    "lf_mbr": sc_mbr["lf_ok"],
                    "edit_mbr": sc_mbr["edit"],
                    "tail_den": sc_mbr["tail_den"],
                    "conf_den": sc_mbr["conf_den"],
                    "lf_den": sc_mbr["lf_den"],
                    "em_lam0": sc_lam0["em"],
                    "slot_lam0": sc_lam0["slot_ok"],
                    "em_mrg": sc_mrg["em"],
                    "slot_mrg": sc_mrg["slot_ok"],
                    "aux_em": sc_aux["em"],
                    "aux_slot": sc_aux["slot_ok"],
                    "nll": nll_vec,
                    "psnr": ev_aux["psnr"],
                }

                rec: Dict[str, object] = {
                    "plate_budget_uses": b_plate,
                    "plate_energy": float(b_plate),
                    "channel": ch_name,
                    "arm": arm_name,
                    "role": role,
                    "recon_key": recon_key,
                    "protected_info_bits": info_bits,
                    "protected_dims": d_prot,
                    "visual_dims": d_vis,
                    "cal_selected_E_prot": best_ep,
                    "cal_selected_alpha_prot": best_al,
                    "cal_selected_tx_posterior_marginal": bool(best_pm_tx),
                    "cal_selected_rx_mbr_lambda": best_lam,
                    "cal_composite_score": best_mbr_ca,
                    "max_plate_energy_err": max_e_err,
                    "n_plates": len(true_idx_ev),
                    "n_true_slots": int(sc_mbr["slot_den"].sum()),
                    "n_tail_slots_pos_ge_2": int(sc_mbr["tail_den"].sum()),
                    "n_true_conflict_slots": int(sc_mbr["conf_den"].sum()),
                    "n_lowfreq_689_slots": int(sc_mbr["lf_den"].sum()),
                    "map_exact_match_pct": em_map,
                    "map_exact_match_ci95_lo": em_map_lo,
                    "map_exact_match_ci95_hi": em_map_hi,
                    "map_slot_top1_pct": sa_map,
                    "map_slot_top1_ci95_lo": sa_map_lo,
                    "map_slot_top1_ci95_hi": sa_map_hi,
                    "mbr_exact_match_pct": em_mbr,
                    "mbr_exact_match_ci95_lo": em_mbr_lo,
                    "mbr_exact_match_ci95_hi": em_mbr_hi,
                    "mbr_length_acc_pct": la_mbr,
                    "mbr_slot_top1_pct": sa_mbr,
                    "mbr_slot_top1_ci95_lo": sa_mbr_lo,
                    "mbr_slot_top1_ci95_hi": sa_mbr_hi,
                    "mbr_tail_pos_ge_2_top1_pct": ta_mbr,
                    "mbr_true_conflict_slot_top1_pct": ca_mbr,
                    "mbr_lowfreq_689_slot_top1_pct": lf_mbr,
                    "mbr_cer_levenshtein_pct": cer_mbr,
                    "mbr_minus_map_slot_gain_pp": sa_mbr - sa_map,
                    "mbr_minus_map_em_diff_pp": em_mbr - em_map,
                    "pure_slot_mbr_lam0_exact_match_pct": em_lam0,
                    "pure_slot_mbr_lam0_slot_top1_pct": sa_lam0,
                    "pure_slot_mbr_lam0_minus_map_slot_gain_pp": sa_lam0 - sa_map,
                    "marginal_slot_top1_pct": sa_mrg,
                    "marginal_exact_match_pct": em_mrg,
                    "aux_teacher_pixel_exact_match_pct": aux_em,
                    "aux_teacher_pixel_slot_top1_pct": aux_sa,
                    "string_nll_nats": nll_str,
                    "wholeplate_psnr_db": psnr_est,
                    "wholeplate_psnr_ci95_lo": psnr_lo,
                    "wholeplate_psnr_ci95_hi": psnr_hi,
                    **sw_meta,
                }
                all_arm_rows.append(rec)
                ch_arms_out[arm_name] = rec

            summary_budgets[b_k][ch_name] = {"arms": ch_arms_out, "_plate_vecs": plate_vecs}
            print(
                f"[R022-EXP1 PHASE B dev_eval B={b_plate} {ch_name}] "
                f"W4b EM={ch_arms_out['W4b_GF16_Coset_8D']['mbr_exact_match_pct']:.2f}% Slot={ch_arms_out['W4b_GF16_Coset_8D']['mbr_slot_top1_pct']:.2f}% (lam0={ch_arms_out['W4b_GF16_Coset_8D']['pure_slot_mbr_lam0_slot_top1_pct']:.2f}%) | "
                f"W2 Slot={ch_arms_out['W2_R021_TwoDigits_Independent84_16D']['mbr_slot_top1_pct']:.2f}% | "
                f"H3 EM={ch_arms_out['H3_HybridNR16_Anchor4_GF16Parity4_16D']['mbr_exact_match_pct']:.2f}% | "
                f"C3 EM={ch_arms_out['C3_ControlNR16_DoubleGF16_MDS_16D']['mbr_exact_match_pct']:.2f}% Slot={ch_arms_out['C3_ControlNR16_DoubleGF16_MDS_16D']['mbr_slot_top1_pct']:.2f}%",
                flush=True,
            )

    # Save immutable `0o400` reconstructed uint8 frames and invoke separate OS process for `isolated_eval_blind_reader.py`!
    recon_npz_path = RAW_OUT_DIR / "reconstructed_rgb_dev_eval.npz"
    iso_scores_path = RAW_OUT_DIR / "isolated_blind_scores_dev_eval.json"
    if recon_npz_path.exists():
        os.chmod(recon_npz_path, 0o600)
        recon_npz_path.unlink()
    np.savez_compressed(recon_npz_path, **recon_to_save)
    os.chmod(recon_npz_path, 0o400)
    assert stat.S_IMODE(recon_npz_path.stat().st_mode) == 0o400
    print(f"[R022-EXP1] Saved & locked 0o400 {len(recon_to_save)} reconstruction sets -> launching isolated blind reader subprocess...", flush=True)

    subprocess.run(
        [
            sys.executable,
            str(R022_SCRIPTS / "isolated_eval_blind_reader.py"),
            "--mode",
            "score_npz",
            "--recon_npz",
            str(recon_npz_path),
            "--out_json",
            str(iso_scores_path),
        ],
        check=True,
    )
    iso_scores = json.loads(iso_scores_path.read_text(encoding="utf-8"))
    p_den_ev = ev_pool["plate_lens"].astype(np.float64)

    s2_iso = iso_scores["keys"]["STAGE2_NOISELESS_24D_CODEC"]
    s2_iso_em = 100.0 * float(np.mean(s2_iso["plate_em"]))
    s2_iso_sa = 100.0 * float(np.sum(s2_iso["plate_slot_ok"]) / np.sum(p_den_ev))

    for r in all_arm_rows:
        rk = str(r.pop("recon_key"))
        isc = iso_scores["keys"][rk]
        pem = np.array(isc["plate_em"], dtype=np.float64)
        psl = np.array(isc["plate_slot_ok"], dtype=np.float64)
        phl = np.array(isc["plate_halluc85"], dtype=np.float64)
        pco = np.array(isc["plate_conf_ok85"], dtype=np.float64)

        iem, iem_lo, iem_hi = r021_exp1.boot_mean_ci(pem, w_boot)
        isa, isa_lo, isa_hi = r021_exp1.boot_ratio_ci(psl, p_den_ev, w_boot)
        ihl, ihl_lo, ihl_hi = r021_exp1.boot_ratio_ci(phl, p_den_ev, w_boot)
        ico, _, _ = r021_exp1.boot_ratio_ci(pco, p_den_ev, w_boot)

        r["isolated_blind_pixel_exact_match_pct"] = iem
        r["isolated_blind_pixel_exact_match_ci95_lo"] = iem_lo
        r["isolated_blind_pixel_exact_match_ci95_hi"] = iem_hi
        r["isolated_blind_pixel_slot_top1_pct"] = isa
        r["isolated_blind_pixel_slot_ci95_lo"] = isa_lo
        r["isolated_blind_pixel_slot_ci95_hi"] = isa_hi
        r["isolated_blind_pixel_halluc_tau85_pct"] = ihl
        r["isolated_blind_pixel_halluc_tau85_ci95_lo"] = ihl_lo
        r["isolated_blind_pixel_halluc_tau85_ci95_hi"] = ihl_hi
        r["isolated_blind_pixel_conf_ok_tau85_pct"] = ico

        b_k = f"B{r['plate_budget_uses']}"
        ch_k = str(r["channel"])
        ak = str(r["arm"])
        pvecs = summary_budgets[b_k][ch_k]["_plate_vecs"][ak]  # type: ignore[index]
        pvecs["iso_em"] = pem
        pvecs["iso_slot"] = psl
        pvecs["iso_halluc"] = phl
        pvecs["iso_confok"] = pco

    def write_csv(path: Path, rows: List[Dict[str, object]], compact_float: bool = False) -> None:
        fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            for r in rows:
                out_r: Dict[str, object] = {}
                for k, v in r.items():
                    if isinstance(v, (float, np.floating)):
                        out_r[k] = f"{float(v):.12g}" if compact_float else f"{float(v):.16e}"
                    elif isinstance(v, (dict, list)):
                        out_r[k] = json.dumps(v, separators=(",", ":"))
                    else:
                        out_r[k] = v
                w.writerow(out_r)

    h1_gates: Dict[str, object] = {}
    plate_ledger_files: List[str] = []

    for b_plate in (16, 24):
        b_k = f"B{b_plate}"
        sel_arm = str(summary_budgets[b_k]["dev_cal_deterministic_selected_candidate"]["selected_arm"])  # type: ignore[index]
        h1_gates[b_k] = {"selected_candidate_on_dev_cal": sel_arm, "channels": {}}

        for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
            pvecs = summary_budgets[b_k][ch_name].pop("_plate_vecs")  # type: ignore[arg-type]
            arms_d = summary_budgets[b_k][ch_name]["arms"]            # type: ignore[index]
            ref_any = next(iter(pvecs.values()))

            cell_plate_rows: List[Dict[str, object]] = []
            for m in range(len(true_idx_ev)):
                prow: Dict[str, object] = {
                    "plate_budget_uses": b_plate,
                    "channel": ch_name,
                    "eval_plate_rank": m,
                    "plate_sha256_prefix12": str(ev_pool["plate_sha256"][m])[:12],
                    "true_len": int(ev_pool["plate_lens"][m]),
                    "tail_den": int(ref_any["tail_den"][m]),
                    "conf_den": int(ref_any["conf_den"][m]),
                    "lf_den": int(ref_any["lf_den"][m]),
                }
                for ak, vd in pvecs.items():
                    sh = ak.split("_")[0]
                    prow[f"em_map_{sh}"] = int(vd["em_map"][m])
                    prow[f"slot_map_{sh}"] = int(vd["slot_map"][m])
                    prow[f"em_mbr_{sh}"] = int(vd["em_mbr"][m])
                    prow[f"len_mbr_{sh}"] = int(vd["len_mbr"][m])
                    prow[f"slot_mbr_{sh}"] = int(vd["slot_mbr"][m])
                    prow[f"tail_mbr_{sh}"] = int(vd["tail_mbr"][m])
                    prow[f"conf_mbr_{sh}"] = int(vd["conf_mbr"][m])
                    prow[f"lf_mbr_{sh}"] = int(vd["lf_mbr"][m])
                    prow[f"edit_mbr_{sh}"] = int(vd["edit_mbr"][m])
                    prow[f"em_lam0_{sh}"] = int(vd["em_lam0"][m])
                    prow[f"slot_lam0_{sh}"] = int(vd["slot_lam0"][m])
                    prow[f"em_mrg_{sh}"] = int(vd["em_mrg"][m])
                    prow[f"slot_mrg_{sh}"] = int(vd["slot_mrg"][m])
                    prow[f"aux_em_{sh}"] = int(vd["aux_em"][m])
                    prow[f"aux_slot_{sh}"] = int(vd["aux_slot"][m])
                    prow[f"iso_em_{sh}"] = int(vd["iso_em"][m])
                    prow[f"iso_slot_{sh}"] = int(vd["iso_slot"][m])
                    prow[f"iso_hal_{sh}"] = int(vd["iso_halluc"][m])
                    prow[f"iso_cok_{sh}"] = int(vd["iso_confok"][m])
                    prow[f"nll_{sh}"] = float(vd["nll"][m])
                    prow[f"psnr_{sh}"] = float(vd["psnr"][m])
                cell_plate_rows.append(prow)

            ch_short = "c0" if ch_name == "C0_AWGN" else "c1"
            cell_csv_name = f"b{b_plate}_{ch_short}_plate_level_eval.csv"
            write_csv(out_dir / cell_csv_name, cell_plate_rows, compact_float=True)
            plate_ledger_files.append(cell_csv_name)

            p_diffs: Dict[str, object] = {}
            for ak in ("W4b_GF16_Coset_8D", "H2_Hybrid127_Anchor4_GF8Parity3_12D", "H3_HybridNR16_Anchor4_GF16Parity4_16D", "C3_ControlNR16_DoubleGF16_MDS_16D"):
                d_m = r021_exp1.boot_ratio_ci(pvecs[ak]["slot_mbr"] - pvecs[ak]["slot_map"], p_den_ev, w_boot)
                d_e = r021_exp1.boot_mean_ci(pvecs[ak]["em_mbr"] - pvecs[ak]["em_map"], w_boot)
                d_l0 = r021_exp1.boot_ratio_ci(pvecs[ak]["slot_lam0"] - pvecs[ak]["slot_map"], p_den_ev, w_boot)
                d_e0 = r021_exp1.boot_mean_ci(pvecs[ak]["em_lam0"] - pvecs[ak]["em_map"], w_boot)
                p_diffs[f"{ak}__MBR_minus_MAP"] = {
                    "delta_slot_top1_pp": d_m[0],
                    "delta_slot_top1_ci95": [d_m[1], d_m[2]],
                    "delta_exact_match_pp": d_e[0],
                    "delta_exact_match_ci95": [d_e[1], d_e[2]],
                    "pure_slot_lam0_delta_slot_top1_pp": d_l0[0],
                    "pure_slot_lam0_delta_slot_ci95": [d_l0[1], d_l0[2]],
                    "pure_slot_lam0_delta_exact_match_pp": d_e0[0],
                    "pure_slot_lam0_delta_exact_match_ci95": [d_e0[1], d_e0[2]],
                }

            all_baselines_and_controls = [
                ak for ak, rec in arms_d.items()
                if rec["role"] in ("historical_baseline", "adversarial_control")
            ]
            sel_vis_d = int(arms_d[sel_arm]["visual_dims"])
            vs_all = {}
            passed_all_refs = True
            matched_vis_diffs: List[float] = []

            for ref_k in all_baselines_and_controls:
                de = r021_exp1.boot_mean_ci(pvecs[sel_arm]["em_mbr"] - pvecs[ref_k]["em_mbr"], w_boot)
                ds = r021_exp1.boot_ratio_ci(pvecs[sel_arm]["slot_mbr"] - pvecs[ref_k]["slot_mbr"], p_den_ev, w_boot)
                di = r021_exp1.boot_ratio_ci(pvecs[sel_arm]["iso_slot"] - pvecs[ref_k]["iso_slot"], p_den_ev, w_boot)
                dp = r021_exp1.boot_mean_ci(pvecs[sel_arm]["psnr"] - pvecs[ref_k]["psnr"], w_boot, scale=1.0)
                if int(arms_d[ref_k]["visual_dims"]) == sel_vis_d:
                    matched_vis_diffs.append(float(dp[0]))
                win_em = (de[0] >= 2.0 and de[1] > 0.0 and ds[0] >= -0.50 and ds[1] > -1.50)
                win_sl = (ds[0] >= 2.0 and ds[1] > 0.0 and de[0] >= -0.50 and de[1] > -1.50)
                if not (win_em or win_sl):
                    passed_all_refs = False
                vs_all[ref_k] = {
                    "delta_mbr_exact_match_pp": de[0],
                    "delta_mbr_exact_match_ci95": [de[1], de[2]],
                    "delta_mbr_slot_top1_pp": ds[0],
                    "delta_mbr_slot_top1_ci95": [ds[1], ds[2]],
                    "delta_isolated_blind_slot_pp": di[0],
                    "delta_isolated_blind_slot_ci95": [di[1], di[2]],
                    "delta_psnr_db": dp[0],
                    "beats_this_ref_under_H1_gate": bool(win_em or win_sl),
                }
            worst_matched_vis_psnr = min(matched_vis_diffs) if matched_vis_diffs else 0.0

            mech_pairs = [
                ("H1_Hybrid84_Anchor2_GF4Tail2_8D", "C1_Control84_Anchor2_Pos1_2_8D"),
                ("H1_Hybrid84_Anchor2_GF4Tail2_8D", "W4b_GF16_Coset_8D"),
                ("H2_Hybrid127_Anchor4_GF8Parity3_12D", "W5_Hamming127_PurePrefix_12D"),
                ("H2_Hybrid127_Anchor4_GF8Parity3_12D", "C2a_Control127_Anchor4_Pos1_3_12D"),
                ("H2_Hybrid127_Anchor4_GF8Parity3_12D", "C2b_Control127_PureCoset_GF16xGF8_12D"),
                ("H2_Hybrid127_Anchor4_GF8Parity3_12D", "W4b_GF16_Coset_8D"),
                ("H3_HybridNR16_Anchor4_GF16Parity4_16D", "W6_NR16_PurePrefix_16D"),
                ("H3_HybridNR16_Anchor4_GF16Parity4_16D", "C3_ControlNR16_DoubleGF16_MDS_16D"),
                ("H3_HybridNR16_Anchor4_GF16Parity4_16D", "W2_R021_TwoDigits_Independent84_16D"),
                ("H3_HybridNR16_Anchor4_GF16Parity4_16D", "W4b_GF16_Coset_8D"),
                ("C3_ControlNR16_DoubleGF16_MDS_16D", "W4b_GF16_Coset_8D"),
                ("H4a_Switched84_NormEntropy_1BitBilled_8D", "H4b_Control84_PredLenSwitch_1BitBilled_8D"),
                ("H4a_Switched84_NormEntropy_1BitBilled_8D", "C4a_Control84_Fixed3Bit_Prefix_8D"),
                ("H4a_Switched84_NormEntropy_1BitBilled_8D", "C4b_Control84_Fixed3Bit_GF8_8D"),
                ("H4a_Switched84_NormEntropy_1BitBilled_8D", "W4b_GF16_Coset_8D"),
            ]
            for a_c, a_r in mech_pairs:
                de = r021_exp1.boot_mean_ci(pvecs[a_c]["em_mbr"] - pvecs[a_r]["em_mbr"], w_boot)
                ds = r021_exp1.boot_ratio_ci(pvecs[a_c]["slot_mbr"] - pvecs[a_r]["slot_mbr"], p_den_ev, w_boot)
                p_diffs[f"{a_c}__minus__{a_r}"] = {
                    "delta_mbr_exact_match_pp": de[0],
                    "delta_mbr_exact_match_ci95": [de[1], de[2]],
                    "delta_mbr_slot_top1_pp": ds[0],
                    "delta_mbr_slot_top1_ci95": [ds[1], ds[2]],
                }

            summary_budgets[b_k][ch_name]["paired_bootstrap_comparisons"] = p_diffs  # type: ignore[index]
            vs_w0 = vs_all["W0_PureAnalog_WholePlate_Gen"]
            iso_ok = vs_w0["delta_isolated_blind_slot_pp"] > 0.0 and vs_w0["delta_isolated_blind_slot_ci95"][0] > 0.0
            psnr_w0_ok = vs_w0["delta_psnr_db"] >= -1.80
            psnr_matched_vis_ok = worst_matched_vis_psnr >= -0.50
            h1_gates[b_k]["channels"][ch_name] = {  # type: ignore[index]
                "passed_all_baselines_and_controls": bool(passed_all_refs and iso_ok and psnr_w0_ok and psnr_matched_vis_ok),
                "isolated_blind_pixel_beats_W0": bool(iso_ok),
                "psnr_within_1p8dB_of_W0": bool(psnr_w0_ok),
                "matched_visual_dim_psnr_within_0p5dB": bool(psnr_matched_vis_ok),
                "worst_matched_visual_dim_delta_psnr_db": worst_matched_vis_psnr,
                "selected_vs_all_baselines": vs_all,
            }
        h1_gates[b_k]["passed_both_C0_and_C1"] = bool(
            h1_gates[b_k]["channels"]["C0_AWGN"]["passed_all_baselines_and_controls"]  # type: ignore[index]
            and h1_gates[b_k]["channels"]["C1_Fading_BurstErasure"]["passed_all_baselines_and_controls"]  # type: ignore[index]
        )

    write_csv(out_dir / "dev_eval_wholeplate_arms.csv", all_arm_rows, compact_float=False)

    fw_end = r021_exp1.verify_holdout_firewall()
    elapsed = time.time() - t0
    summary = {
        "round": "R022",
        "experiment_id": "R022-EXP1-WHOLEPLATE-HYBRID-PREFIX-COSET-VS-MBR",
        "version": "v2_stage5_forensic_remediated",
        "dataset_id": "DS-057-WholePlate32x64-DevComparison",
        "compute_device": "CPU_32threads_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "holdout_firewall": {**fw_start, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "isolated_blind_evaluator_process_separation": {
            "pre_frozen_cert_path": "rounds/R022/results/isolated_eval_blind_reader_cert.json",
            "verified_ckpt_sha256": iso_scores["verified_ckpt_sha256"],
            "verified_recon_npz_mode_octal": iso_scores["verified_recon_npz_mode_octal"],
            "clean_dev_eval_exact_match_pct": iso_cert["clean_dev_eval_performance"]["exact_match_pct"],
            "clean_dev_eval_slot_top1_pct": iso_cert["clean_dev_eval_performance"]["slot_top1_pct"],
            "stage2_noiseless_24D_codec_isolated_blind_exact_match_pct": s2_iso_em,
            "stage2_noiseless_24D_codec_isolated_blind_slot_top1_pct": s2_iso_sa,
        },
        "oof_transition_model": {
            "type": "Genuine_EndToEnd_5Fold_PlateGrouped_OOF_Factorized_11100x11100_ExactAllArmsIncludingW7",
            "oof_fold_receipts_path": "rounds/R022/exp1_whole_plate_hybrid_and_mbr/results/oof_fold_receipts.json",
            "dev_cal_selection_lock_path": "rounds/R022/exp1_whole_plate_hybrid_and_mbr/results/dev_cal_selection_lock.json",
            "dev_train_5fold_oof_exact_match_pct": 100.0 * oof_trans.oof_exact_acc,
            "max_full_11100_row_sum_err": oof_trans.max_full_11100_row_sum_err,
            "max_projected_row_sum_err": oof_trans.max_projected_row_sum_err,
            "p_len_3x3": oof_trans.p_len.tolist(),
        },
        "plate_level_reproducibility_ledgers": plate_ledger_files,
        "preregistered_H1_R022_confirmatory_gates": h1_gates,
        "budgets": summary_budgets,
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R022-EXP1 v2 COMPLETE] Elapsed={elapsed:.1f}s -> saved dev_summary.json, oof_fold_receipts.json, dev_cal_selection_lock.json & 4 split plate CSVs.", flush=True)


if __name__ == "__main__":
    main()
