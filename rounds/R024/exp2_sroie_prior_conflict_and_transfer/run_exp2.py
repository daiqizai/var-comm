#!/usr/bin/env python3
r"""R024-EXP2 (Instance B Specialization Round 5 — Cross-Source Physical Scanned Retail Receipt Amounts `DS-058`
`ICDAR2019-SROIE`: Economic Round-Cents Prior Conflict, Partition-Normalized Tempering Assassin `beta*`,
Measure-Preserving Suffix Transplant, Format-Shortcut Audit `Gate B2`, Frozen `DS-057` Transfer vs Domain Training,
and 3-Reader Process-Isolated Expected-Tie-Block `Plate_AURC_[0.4, 1.0]`):

Implements every Stage-3 Blind Adversarial Review (`--effort xhigh`, session `01a2c64c-6386-7b02-a609-7a5962360c5d`)
control, mathematical safeguard, and physical-independence requirement:
  1. Dual Sealed Holdout Firewalls (`DS-058 holdout_locked.npz` == `0o400` & `DS-057 holdout_locked.npz` == `0o400`)
     and Strict Phase-A Pre-Evaluation Lock (`dev_cal_selection_lock.json` persisted BEFORE loading `dev_eval.npz`).
  2. Prior-Free Forward Observation Likelihood `ell(Y; s)` over all `9,900` valid `L in {3, 4}` strings (`100..999` U `1000..9999`):
     - Explicitly subtracts `dev_train` empirical slot log-prior from neural visual logits AND uses row-normalized
       5-fold merchant-cluster-grouped OOF forward confusion likelihood `C_tx(m | s) = P_oof(m_tx = m | T = s)`
       (`sum_m C_tx(m | s) === 1.0` for EVERY `s`, ZERO string-prior duplication!).
  3. Exhaustive `9,900`-String Enumeration (`100%` candidate recall, `0` beam pruning) across 7 Prior Decoders:
     `F_beta(s; Y) = ell(Y; s) + log p_0(L) + beta * log pi(s | L) - log Z_L(beta)`
       - `P0a_GlobalUniform9900`
       - `P0_UniformWithinLen_Beta0` (`beta = 0`)
       - `P1_PosIndependent_Beta1`
       - `P2_Suffix2Only_Beta1` (Stage-3 suffix-only assassin)
       - `P3_FullReceiptGrammar_Beta1` (`beta = 1`)
       - `P4_TemperedGrammar_BetaCal` (`beta = beta*` locked on `dev_cal` over `{0, 0.25, 0.5, 0.75, 1, 1.5, 2}`)
       - `P5_TransplantedSuffix_Beta1` (`R_2 = {00, 50} <-> P_2 = {37, 87}` swapped within every `(L, prefix)`,
         preserving exact probability multiset, Shannon entropy, and `Z_L(beta)` to `< 1e-12`!).
  4. `Gate B2` Format-Shortcut Audit (`FullyScrubbed` vs `Native` vs `LayoutOnly` + test-only cross-scrubbing),
     Paired Lower-vs-Higher SNR within `C1` & `C0`, Seen-vs-Unseen Price Strata, Codeword Distance Fairness Audit,
     Frozen `DS-057` Transfer vs `DS-058` Retraining, and `20,000`-Replicate Merchant-Cluster Bootstrap across
     Pooled, Receipt-Equal-Weighted, and Pre-Locked `1-Amount-Per-Receipt` Estimands!
"""

from __future__ import annotations

import collections
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
DS058_STAGED = LOCAL_DIR / "datasets" / "ds058_icdar2019_sroie" / "staged"
DS057_HOLDOUT = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged" / "holdout_locked.npz"
RAW_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R024_exp2"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R021_EXP1_DIR = WORKTREE / "rounds" / "R021" / "exp1_whole_plate_joint_confusion_syndrome"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
R022_SCRIPTS = WORKTREE / "rounds" / "R022" / "scripts"
R023_EXP1_DIR = WORKTREE / "rounds" / "R023" / "exp1_spatial_glyph_canvas_and_teacher_shortcut"
R024_SCRIPTS = ROUND_DIR / "scripts"

for _p in (R024_SCRIPTS, R022_SCRIPTS, R021_SCRIPTS, R001_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load_module_by_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import backbone as r001_bb  # noqa: E402
import verify_r021_codes_and_theory as r021_codes  # noqa: E402
import verify_r022_codes_and_theory as r022_codes  # noqa: E402
from verify_r024_theory_and_tieblock_aurc import (  # noqa: E402
    expected_tieblock_aurc_batch,
    expected_tieblock_rc_and_aurc,
)

r021_exp1 = _load_module_by_path("r021_exp1_mod", R021_EXP1_DIR / "run_exp1.py")
r023_exp1 = _load_module_by_path("r023_exp1_mod", R023_EXP1_DIR / "run_exp1.py")

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_EXP2 = 2026123050
SEED_BOOT_20K = 2026123095
N_BOOT = 20000
BETA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
ROUND_SUFFIX_SET = {"00", "50"}
PLACEBO_SUFFIX_SET = {"37", "87"}


# ---------------------------------------------------------------------------
# 1. Firewalls, 9,900-String Receipt Vocabulary, and Codeword Fairness Audit
# ---------------------------------------------------------------------------
def verify_dual_holdout_firewalls() -> Dict[str, str]:
    m58 = stat.S_IMODE((DS058_STAGED / "holdout_locked.npz").stat().st_mode)
    m57 = stat.S_IMODE(DS057_HOLDOUT.stat().st_mode)
    if m58 != 0o400 or m57 != 0o400:
        raise PermissionError(f"Holdout firewall violation: DS-058={oct(m58)}, DS-057={oct(m57)}")
    return {"ds058_holdout_mode": oct(m58), "ds057_holdout_mode": oct(m57)}


def load_ds058_pool(split: str) -> Dict[str, np.ndarray]:
    assert split in ("dev_train", "dev_cal", "dev_eval"), f"Forbidden split access: {split}"
    with np.load(DS058_STAGED / f"{split}.npz", allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


class ReceiptVocabulary9900:
    """All `9,900` valid decimal receipt digit strings `S_3 U S_4` without leading zero (`100..999` + `1000..9999`)."""

    def __init__(self) -> None:
        self.strings: List[str] = [f"{v:03d}" for v in range(100, 1000)] + [f"{v:04d}" for v in range(1000, 10000)]
        self.tuples: List[Tuple[int, ...]] = [tuple(int(ch) for ch in s) for s in self.strings]
        self.N = len(self.strings)  # 9,900
        assert self.N == 9900
        self.str_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.strings)}
        self.lens = np.array([len(s) for s in self.strings], dtype=np.int32)
        self.is_l3 = self.lens == 3
        self.is_l4 = self.lens == 4
        self.d0 = np.array([int(s[0]) for s in self.strings], dtype=np.int32)
        self.d1 = np.array([int(s[1]) for s in self.strings], dtype=np.int32)
        self.d2 = np.array([int(s[2]) for s in self.strings], dtype=np.int32)
        self.d3 = np.array([int(s[3]) if len(s) == 4 else 10 for s in self.strings], dtype=np.int32)
        self.d3_clamped = np.where(self.is_l4, self.d3, 0)
        self.prefixes = [s[:-2] for s in self.strings]
        self.suffixes = [s[-2:] for s in self.strings]
        self.is_round = np.array([suf in ROUND_SUFFIX_SET for suf in self.suffixes], dtype=bool)
        self.is_placebo = np.array([suf in PLACEBO_SUFFIX_SET for suf in self.suffixes], dtype=bool)
        self.is_elig_nonround_nonplacebo = (~self.is_round) & (~self.is_placebo)

        # Map each index `i` to its same-prefix round indices `(i_p00, i_p50)` and placebo indices `(i_p37, i_p87)`
        self.same_prefix_00 = np.array([self.str_to_idx[p + "00"] for p in self.prefixes], dtype=np.int32)
        self.same_prefix_50 = np.array([self.str_to_idx[p + "50"] for p in self.prefixes], dtype=np.int32)
        self.same_prefix_37 = np.array([self.str_to_idx[p + "37"] for p in self.prefixes], dtype=np.int32)
        self.same_prefix_87 = np.array([self.str_to_idx[p + "87"] for p in self.prefixes], dtype=np.int32)

        # Indicator matrices for soft marginal posteriors `(M_rx [N,4,11], q_len3 [N,3] compatible with L in {2,3,4})`
        self.I_len3 = np.zeros((self.N, 3), dtype=np.float64)
        self.I_len3[:, 1] = self.is_l3.astype(np.float64)  # L=3 -> index 1 in {2,3,4}
        self.I_len3[:, 2] = self.is_l4.astype(np.float64)  # L=4 -> index 2 in {2,3,4}

        self.I_pad4 = np.zeros((self.N, 44), dtype=np.float64)
        rows = np.arange(self.N)
        self.I_pad4[rows, 0 * 11 + self.d0] = 1.0
        self.I_pad4[rows, 1 * 11 + self.d1] = 1.0
        self.I_pad4[rows, 2 * 11 + self.d2] = 1.0
        self.I_pad4[rows, 3 * 11 + self.d3] = 1.0


def audit_codeword_round_vs_nonround_fairness(
    vocab: ReceiptVocabulary9900,
    str_map_c3: np.ndarray,
    cb_16_256: np.ndarray,
) -> Dict[str, float]:
    """Stage-3 Section 2.6: verifies round strings `R_2 = {00, 50}` do NOT receive unusually favorable
    coset occupancy or pairwise Euclidean/Hamming codeword distance under `C3` + `NR(16, 256, d=6)`.
    """
    counts = np.bincount(str_map_c3, minlength=256)
    occ_per_str = counts[str_map_c3]
    # Minimum squared Euclidean distance from each codeword `m` to its nearest distinct codeword in `cb_16_256`
    dist2_cb = np.sum((cb_16_256[:, None, :] - cb_16_256[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(dist2_cb, 1e9)
    min_d_ham = np.min(dist2_cb, axis=1) / 4.0  # +-1 BPSK -> squared dist / 4 == Hamming distance!
    mean_d_ham = np.sum(np.where(dist2_cb < 1e8, dist2_cb / 4.0, 0.0), axis=1) / 255.0

    return {
        "round_mean_coset_size": float(np.mean(occ_per_str[vocab.is_round])),
        "placebo_mean_coset_size": float(np.mean(occ_per_str[vocab.is_placebo])),
        "nonround_mean_coset_size": float(np.mean(occ_per_str[vocab.is_elig_nonround_nonplacebo])),
        "round_min_codeword_hamming_dist": float(np.mean(min_d_ham[str_map_c3[vocab.is_round]])),
        "nonround_min_codeword_hamming_dist": float(np.mean(min_d_ham[str_map_c3[vocab.is_elig_nonround_nonplacebo]])),
        "round_mean_codeword_hamming_dist": float(np.mean(mean_d_ham[str_map_c3[vocab.is_round]])),
        "nonround_mean_codeword_hamming_dist": float(np.mean(mean_d_ham[str_map_c3[vocab.is_elig_nonround_nonplacebo]])),
    }


# ---------------------------------------------------------------------------
# 2. Economic Receipt Prior Hierarchy & Prefix-Matched Suffix Transplant
# ---------------------------------------------------------------------------
class ReceiptPriorSuite9900:
    """Constructs all smoothed training-only priors `pi_k(s | L)` over `S_3` (`900`) and `S_4` (`9,000`)
    with strictly positive mass on every string, exact `Z_L(beta)` partition normalization, and exact
    prefix-matched suffix transplant `R_2 = {00, 50} <-> P_2 = {37, 87}` (`P5`).
    """

    def __init__(self, vocab: ReceiptVocabulary9900, train_strings: List[str]) -> None:
        self.vocab = vocab
        n_l3 = sum(1 for s in train_strings if len(s) == 3)
        n_l4 = sum(1 for s in train_strings if len(s) == 4)
        self.p0_len = {
            3: (n_l3 + 1.0) / (n_l3 + n_l4 + 2.0),
            4: (n_l4 + 1.0) / (n_l3 + n_l4 + 2.0),
        }
        self.log_p0_vec = np.where(vocab.is_l3, math.log(self.p0_len[3]), math.log(self.p0_len[4]))
        self.seen_train_set = set(train_strings)

        # 1) Uniform within length
        pi_unif = np.where(vocab.is_l3, 1.0 / 900.0, 1.0 / 9000.0)

        # 2) Position-independent digit prior within length (`P1`)
        pi_pos = np.zeros(vocab.N, dtype=np.float64)
        for L, mask_L in ((3, vocab.is_l3), (4, vocab.is_l4)):
            sub_tr = [s for s in train_strings if len(s) == L]
            pos_p = []
            for j in range(L):
                valid_d = range(1, 10) if j == 0 else range(0, 10)
                cnt = collections.Counter(int(s[j]) for s in sub_tr)
                tot = sum(cnt[d] + 0.5 for d in valid_d)
                pos_p.append({d: (cnt[d] + 0.5) / tot for d in range(10)})
            for idx in np.flatnonzero(mask_L):
                s = vocab.strings[int(idx)]
                pr = 1.0
                for j in range(L):
                    pr *= pos_p[j][int(s[j])]
                pi_pos[idx] = pr
            pi_pos[mask_L] /= np.sum(pi_pos[mask_L])

        # 3) Suffix-2-only prior within length (`P2_Suffix2Only`)
        pi_suf2 = np.zeros(vocab.N, dtype=np.float64)
        for L, mask_L, n_pref in ((3, vocab.is_l3, 9.0), (4, vocab.is_l4, 90.0)):
            sub_tr = [s for s in train_strings if len(s) == L]
            cnt_suf = collections.Counter(s[-2:] for s in sub_tr)
            tot_suf = len(sub_tr) + 100.0 * 0.25
            for idx in np.flatnonzero(mask_L):
                suf = vocab.suffixes[int(idx)]
                pi_suf2[idx] = ((cnt_suf[suf] + 0.25) / tot_suf) / n_pref
            pi_suf2[mask_L] /= np.sum(pi_suf2[mask_L])

        # 4) Full smoothed economic receipt grammar (`P3_FullReceiptGrammar`):
        #    Hierarchical backoff `P(prefix | L) * [0.65 * P(suffix | prefix, L) + 0.35 * P(suffix | L)]`
        #    so every `(prefix, suffix)` has positive mass, frequent retail price points (`9.90`, `10.00`, `12.50`, etc.)
        #    capture prefix-suffix coupling, AND prefix-conditioned suffix transplant preserves exact `Z_L(beta)`!
        pi_full = np.zeros(vocab.N, dtype=np.float64)
        for L, mask_L, n_pref in ((3, vocab.is_l3, 9), (4, vocab.is_l4, 90)):
            sub_tr = [s for s in train_strings if len(s) == L]
            cnt_pref = collections.Counter(s[:-2] for s in sub_tr)
            cnt_suf = collections.Counter(s[-2:] for s in sub_tr)
            cnt_exact = collections.Counter(sub_tr)
            tot_L = len(sub_tr)
            p_suf_global = {f"{u:02d}": (cnt_suf[f"{u:02d}"] + 0.20) / (tot_L + 20.0) for u in range(100)}
            for idx in np.flatnonzero(mask_L):
                s = vocab.strings[int(idx)]
                pref, suf = s[:-2], s[-2:]
                p_pref = (cnt_pref[pref] + 0.60) / (tot_L + 0.60 * n_pref)
                # Dirichlet interpolation toward global suffix prior within prefix:
                tau_dir = 3.5
                p_suf_cond = (cnt_exact[s] + tau_dir * p_suf_global[suf]) / (cnt_pref[pref] + tau_dir)
                pi_full[idx] = p_pref * p_suf_cond
            pi_full[mask_L] /= np.sum(pi_full[mask_L])

        # 5) Prefix-matched suffix-transplanted grammar (`P5_TransplantedSuffix`):
        #    Within EVERY `(L, prefix)`, swap `prefix + '00' <-> prefix + '37'` and `prefix + '50' <-> prefix + '87'`!
        pi_trans = pi_full.copy()
        visited_prefixes = set(vocab.prefixes)
        for pref in sorted(visited_prefixes):
            for r_s, p_s in (("00", "37"), ("50", "87")):
                ir = vocab.str_to_idx[pref + r_s]
                ip = vocab.str_to_idx[pref + p_s]
                pi_trans[ir], pi_trans[ip] = pi_full[ip], pi_full[ir]

        # Certify exact measure-preserving invariants on `pi_trans` vs `pi_full` for BOTH L=3 and L=4!
        self.transplant_invariants = {}
        for L, mask_L in ((3, vocab.is_l3), (4, vocab.is_l4)):
            pf = pi_full[mask_L]
            pt = pi_trans[mask_L]
            m_err = float(np.max(np.abs(np.sort(pf) - np.sort(pt))))
            hf = float(-np.sum(pf * np.log2(pf)))
            ht = float(-np.sum(pt * np.log2(pt)))
            assert m_err == 0.0 and abs(hf - ht) < 1e-13
            self.transplant_invariants[f"L{L}"] = {
                "multiset_max_abs_err": m_err,
                "entropy_full_bits": hf,
                "entropy_transplant_bits": ht,
                "round_mass_full_pct": 100.0 * float(np.sum(pi_full[mask_L & vocab.is_round])),
                "placebo_mass_full_pct": 100.0 * float(np.sum(pi_full[mask_L & vocab.is_placebo])),
                "round_mass_transplant_pct": 100.0 * float(np.sum(pi_trans[mask_L & vocab.is_round])),
                "placebo_mass_transplant_pct": 100.0 * float(np.sum(pi_trans[mask_L & vocab.is_placebo])),
            }

        self.priors_cond_L = {
            "unif": pi_unif,
            "pos_indep": pi_pos,
            "suffix2": pi_suf2,
            "full": pi_full,
            "transplant": pi_trans,
        }
        self.log_priors_cond_L = {k: np.log(np.clip(v, 1e-30, 1.0)) for k, v in self.priors_cond_L.items()}
        # Empirical slot log-prior (`log p0(L) + log pi_pos(s | L)`) used to strip implicit training prior from neural logits!
        self.log_emp_slot_prior = self.log_p0_vec + self.log_priors_cond_L["pos_indep"]

    def score_strings(self, ell_mat: np.ndarray, prior_key: str, beta: float, use_len_prior: bool = True) -> np.ndarray:
        """Computes normalized posterior probabilities over all `9,900` strings from exact Stage-3 Eq. (2.2):
        `F_beta(s; Y) = ell(Y; s) + log p_0(L) + beta * log pi_k(s | L) - log Z_L(beta)`.
        """
        if not use_len_prior:
            tot = ell_mat.copy()
            return np.exp(tot - logsumexp(tot, axis=1, keepdims=True))

        lp_cond = self.log_priors_cond_L[prior_key]
        z3 = float(logsumexp(beta * lp_cond[self.vocab.is_l3]))
        z4 = float(logsumexp(beta * lp_cond[self.vocab.is_l4]))
        log_z_vec = np.where(self.vocab.is_l3, z3, z4)
        prior_term = self.log_p0_vec + beta * lp_cond - log_z_vec
        tot = ell_mat + prior_term[None, :]
        return np.exp(tot - logsumexp(tot, axis=1, keepdims=True))


# ---------------------------------------------------------------------------
# 3. Prior-Free Forward Source Confusion Operator & Gate B2 Layout Shortcut Probe
# ---------------------------------------------------------------------------
class ForwardOOFConfusion9900:
    """Row-normalized forward transition `P_oof(s_hat | T = s)` (`sum_{s_hat} P(s_hat | s) == 1.0` for EVERY `s`),
    carrying ZERO source string prior `pi(s)`!
    """

    def __init__(self, vocab: ReceiptVocabulary9900, true_idx: np.ndarray, oof_pred_idx: np.ndarray) -> None:
        self.vocab = vocab
        self.oof_exact_acc = float(np.mean(true_idx == oof_pred_idx))
        t_lens = vocab.lens[true_idx]
        p_lens = vocab.lens[oof_pred_idx]

        # 2x2 length confusion `P(L_hat | L_true)`
        self.len_conf = np.full((2, 2), 0.5, dtype=np.float64)
        for t_l, p_l in zip(t_lens.tolist(), p_lens.tolist()):
            self.len_conf[t_l - 3, p_l - 3] += 1.0
        self.len_conf /= np.sum(self.len_conf, axis=1, keepdims=True)

        # Position-wise digit confusion `P(d_hat_j | j, d_true_j)` (`4 x 10 x 10`) + extra slot-3 insertion `P(d_hat_3 | L=3, L_hat=4)`
        self.dig_conf = np.full((4, 10, 10), 0.25, dtype=np.float64)
        self.ins3_emit = np.full(10, 0.5, dtype=np.float64)
        for ti, pi in zip(true_idx.tolist(), oof_pred_idx.tolist()):
            ts = vocab.strings[ti]
            ps = vocab.strings[pi]
            m_len = min(len(ts), len(ps))
            for j in range(m_len):
                self.dig_conf[j, int(ts[j]), int(ps[j])] += 1.0
            if len(ts) == 3 and len(ps) == 4:
                self.ins3_emit[int(ps[3])] += 1.0
        # Enforce zero probability on leading digit `0` at slot 0 (`S_3 U S_4` has `d_0 in 1..9`)
        self.dig_conf[0, :, 0] = 0.0
        self.dig_conf[0, 0, 1:] = 1.0
        self.dig_conf /= np.sum(self.dig_conf, axis=2, keepdims=True)
        self.ins3_emit /= np.sum(self.ins3_emit)

    def project_forward_codeword_likelihood(self, M_states: int, str_map: np.ndarray) -> np.ndarray:
        """Returns `C_tx` of shape `(9900, M_states)` where `C_tx[s, m] = P_oof(h(s_hat) = m | T = s)`
        and `sum_{m=0..M-1} C_tx[s, m] == 1.0` for EVERY `s in 0..9899`!
        """
        v = self.vocab
        # Precompute `9900 x 9900` row-by-row in chunks of `990` (`< 80 MB` RAM, `< 0.5s` CPU!)
        C_tx = np.zeros((v.N, M_states), dtype=np.float64)
        oh_map = np.zeros((v.N, M_states), dtype=np.float64)
        oh_map[np.arange(v.N), str_map] = 1.0

        log_lc = np.log(np.clip(self.len_conf, 1e-15, 1.0))
        log_dc = [np.log(np.clip(self.dig_conf[j], 1e-15, 1.0)) for j in range(4)]
        log_ins3 = np.log(np.clip(self.ins3_emit, 1e-15, 1.0))

        hat_l01 = v.lens - 3  # (9900,)
        for s0 in range(0, v.N, 990):
            s1 = min(v.N, s0 + 990)
            sl = slice(s0, s1)
            tl01 = v.lens[sl] - 3  # (B,)
            lp = (
                log_lc[tl01[:, None], hat_l01[None, :]]
                + log_dc[0][v.d0[sl][:, None], v.d0[None, :]]
                + log_dc[1][v.d1[sl][:, None], v.d1[None, :]]
                + log_dc[2][v.d2[sl][:, None], v.d2[None, :]]
            )
            # Slot 3 term:
            # - If true L=4 & pred L=4: `log_dc[3][d3_true, d3_hat]`
            # - If true L=3 & pred L=4: `log_ins3[d3_hat]`
            # - If pred L=3: `0.0`
            t_is4 = (v.lens[sl] == 4)[:, None]
            p_is4 = (v.lens == 4)[None, :]
            lp_44 = log_dc[3][v.d3_clamped[sl][:, None], v.d3_clamped[None, :]]
            lp_34 = np.broadcast_to(log_ins3[v.d3_clamped][None, :], lp_44.shape)
            lp += np.where(p_is4, np.where(t_is4, lp_44, lp_34), 0.0)

            lp -= logsumexp(lp, axis=1, keepdims=True)
            P_block = np.exp(lp)
            C_tx[sl] = P_block @ oh_map

        max_row_err = float(np.max(np.abs(np.sum(C_tx, axis=1) - 1.0)))
        assert max_row_err < 1e-11, f"C_tx row sum error: {max_row_err}"
        self.last_max_row_err = max_row_err
        return C_tx


class LayoutShortcutProbe(nn.Module):
    """Gate B2 2D CNN probe testing whether layout/border/dot cues predict length `L in {3,4}` or roundness `R_2`."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(64 * 8, 64),
            nn.GELU(),
        )
        self.len_out = nn.Linear(64, 2)
        self.round_out = nn.Linear(64, 2)

    def forward(self, x01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net((x01 - 0.5) * 2.0)
        return self.len_out(h), self.round_out(h)


def roc_auc_binary(y_true01: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true01 == 1]
    neg = scores[y_true01 == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0))


def train_and_eval_gate_b2_probe(
    x_tr_u8: np.ndarray,
    L_tr: np.ndarray,
    is_round_tr: np.ndarray,
    eval_splits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
) -> Dict[str, Dict[str, float]]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x_t = torch.from_numpy(x_tr_u8).permute(0, 3, 1, 2).float() / 255.0
    y_l = torch.from_numpy(L_tr - 3).long()
    y_r = torch.from_numpy(is_round_tr.astype(np.int64)).long()
    # Class-balanced loss for roundness so minority/majority threshold doesn't collapse to trivial all-0!
    pos_frac = max(float(np.mean(is_round_tr)), 0.05)
    w_r = torch.tensor([0.5 / (1.0 - pos_frac), 0.5 / pos_frac], dtype=torch.float32)

    probe = LayoutShortcutProbe()
    opt = torch.optim.AdamW(probe.parameters(), lr=2.0e-3, weight_decay=1e-4)
    for _ in range(20):
        probe.train()
        for idx in torch.randperm(len(x_t), generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            ol, ornd = probe(x_t[idx])
            loss = F.cross_entropy(ol, y_l[idx]) + F.cross_entropy(ornd, y_r[idx], weight=w_r)
            loss.backward()
            opt.step()

    probe.eval().requires_grad_(False)
    maj_len = 3 if np.mean(L_tr == 3) >= 0.5 else 4
    out: Dict[str, Dict[str, float]] = {}
    with torch.inference_mode():
        for sp_name, (x_ev_u8, L_ev, rnd_ev) in eval_splits.items():
            xe = torch.from_numpy(x_ev_u8).permute(0, 3, 1, 2).float() / 255.0
            ol, ornd = probe(xe)
            pl = ol.argmax(1).numpy() + 3
            pr_prob = F.softmax(ornd, dim=1)[:, 1].numpy()
            auc_all = roc_auc_binary(rnd_ev.astype(np.int32), pr_prob)
            auc_l3 = roc_auc_binary(rnd_ev[L_ev == 3].astype(np.int32), pr_prob[L_ev == 3])
            auc_l4 = roc_auc_binary(rnd_ev[L_ev == 4].astype(np.int32), pr_prob[L_ev == 4])
            out[sp_name] = {
                "length_acc_pct": 100.0 * float(np.mean(pl == L_ev)),
                "majority_length_baseline_pct": 100.0 * float(np.mean(L_ev == maj_len)),
                "roundness_roc_auc_overall": auc_all,
                "roundness_roc_auc_within_L3": auc_l3,
                "roundness_roc_auc_within_L4": auc_l4,
            }
    return out


# ---------------------------------------------------------------------------
# 4. Prior-Neutral Logit Conversion, Merchant-Cluster Bootstrap & Metrics
# ---------------------------------------------------------------------------
def raw_11100_logits_to_s34_raw_logprobs(
    ll_len3: np.ndarray,
    pl_slots4: np.ndarray,
    vocab: ReceiptVocabulary9900,
) -> np.ndarray:
    """Converts `(N, 3)` length logits (for `{2,3,4}`) and `(N, 4, 11)` digit logits into normalized raw model
    log-probabilities over `S_3 U S_4` (`9,900` strings).
    """
    ll_34 = ll_len3[:, 1:3]  # indices 1,2 correspond to L=3, L=4
    lp_len = ll_34 - logsumexp(ll_34, axis=1, keepdims=True)
    dig10 = pl_slots4[:, :, :10]
    lp_dig = dig10 - logsumexp(dig10, axis=2, keepdims=True)

    m_l4 = vocab.is_l4.astype(np.float64)[None, :]
    lp = (
        lp_len[:, vocab.lens - 3]
        + lp_dig[:, 0, vocab.d0]
        + lp_dig[:, 1, vocab.d1]
        + lp_dig[:, 2, vocab.d2]
        + m_l4 * lp_dig[:, 3, vocab.d3_clamped]
    )
    lp -= logsumexp(lp, axis=1, keepdims=True)
    return lp


def build_prior_free_visual_loglik(
    ll_len3: np.ndarray,
    pl_slots4: np.ndarray,
    vocab: ReceiptVocabulary9900,
    log_emp_slot_prior: np.ndarray,
    tau_vis: float = 1.0,
) -> np.ndarray:
    """Strips `dev_train` empirical length & positional digit prior from raw model log-posteriors (`Stage-3 Section 2.2`)!"""
    raw_lp = raw_11100_logits_to_s34_raw_logprobs(ll_len3, pl_slots4, vocab)
    ell = (raw_lp - log_emp_slot_prior[None, :]) / tau_vis
    ell -= np.max(ell, axis=1, keepdims=True)
    return ell


def build_merchant_cluster_bootstrap_weights(
    cluster_ids: np.ndarray,
    local_receipt_idx: np.ndarray,
    is_single_per_receipt: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED_BOOT_20K,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Precomputes `20,000` merchant-cluster bootstrap weight matrices `(N_BOOT, N_items)` for:
      1) `w_pooled`: cluster-resampled item weights;
      2) `w_rec_eq`: cluster-resampled receipt-equal weights (`1 / n_items_in_receipt`);
      3) `w_single`: cluster-resampled weights restricted to `is_single_per_receipt == True`;
      4) `cluster_boot_item_indices`: exact item-index arrays for within-replicate `AURC` recomputation on `single_per_receipt` & `pooled`!
    """
    uniq_c = np.unique(cluster_ids)
    n_c = len(uniq_c)
    c_to_pos = {int(c): i for i, c in enumerate(uniq_c.tolist())}
    item_c_pos = np.array([c_to_pos[int(c)] for c in cluster_ids.tolist()], dtype=np.int32)
    items_by_c = [np.flatnonzero(item_c_pos == ci) for ci in range(n_c)]

    rec_counts = np.bincount(local_receipt_idx)
    rec_eq_base = 1.0 / np.maximum(rec_counts[local_receipt_idx].astype(np.float64), 1.0)
    single_base = is_single_per_receipt.astype(np.float64)

    rng = np.random.default_rng(seed)
    c_draws = rng.integers(0, n_c, size=(n_boot, n_c), dtype=np.int32)
    c_mult = np.zeros((n_boot, n_c), dtype=np.float64)
    for b in range(n_boot):
        c_mult[b] = np.bincount(c_draws[b], minlength=n_c).astype(np.float64)

    w_pooled = c_mult[:, item_c_pos]
    w_rec_eq = w_pooled * rec_eq_base[None, :]
    w_single = w_pooled * single_base[None, :]
    return w_pooled, w_rec_eq, w_single, c_draws, items_by_c  # type: ignore[return-value]


def weighted_paired_boot_diff(
    num_vec: np.ndarray,
    den_mask: np.ndarray,
    base_item_w: np.ndarray,
    w_boot: np.ndarray,
    scale: float = 100.0,
    alternative: str = "greater",
) -> Dict[str, object]:
    """Computes cluster-bootstrap ratio estimate, 95% CI, and exact bootstrap p-value over `den_mask`."""
    dm = den_mask.astype(np.float64)
    bw = base_item_w * dm
    pt = float(scale * np.sum(num_vec * bw) / max(np.sum(bw), 1e-12))

    b_num = (w_boot * dm[None, :]) @ num_vec.astype(np.float64)
    b_den = np.maximum((w_boot * dm[None, :]) @ np.ones_like(dm), 1e-12)
    b_vals = scale * (b_num / b_den)
    lo, hi = np.quantile(b_vals, [0.025, 0.975])
    if alternative == "greater":
        pv = float((np.sum(b_vals <= 0.0) + 1.0) / (len(b_vals) + 1.0))
    elif alternative == "less":
        pv = float((np.sum(b_vals >= 0.0) + 1.0) / (len(b_vals) + 1.0))
    else:
        pv = min(
            1.0,
            2.0 * min(
                float((np.sum(b_vals <= 0.0) + 1.0) / (len(b_vals) + 1.0)),
                float((np.sum(b_vals >= 0.0) + 1.0) / (len(b_vals) + 1.0)),
            ),
        )
    return {"est": pt, "ci95": [float(lo), float(hi)], "p_boot": pv}


def cluster_boot_aurc_exact(
    err_01: np.ndarray,
    scores: np.ndarray,
    c_draws: np.ndarray,
    items_by_c: List[np.ndarray],
    sub_mask: np.ndarray | None = None,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Exact cluster-resampled expected-tie-block `AURC_[0.4, 1.0]` recomputed from scratch inside EVERY cluster draw!"""
    if sub_mask is not None:
        items_c_eff = [ np.intersect1d(ic, np.flatnonzero(sub_mask), assume_unique=True) for ic in items_by_c ]
        m_idx = np.flatnonzero(sub_mask)
        _, r_grid, aurc, o_aurc, eaurc = expected_tieblock_rc_and_aurc(err_01[m_idx], scores[m_idx])
    else:
        items_c_eff = items_by_c
        _, r_grid, aurc, o_aurc, eaurc = expected_tieblock_rc_and_aurc(err_01, scores)

    n_b = len(c_draws)
    b_aurc = np.zeros(n_b, dtype=np.float64)
    b_eaurc = np.zeros(n_b, dtype=np.float64)
    for b in range(n_b):
        idx_b = np.concatenate([items_c_eff[ci] for ci in c_draws[b] if len(items_c_eff[ci]) > 0])
        _, _, ab, _, eab = expected_tieblock_rc_and_aurc(err_01[idx_b], scores[idx_b])
        b_aurc[b] = ab
        b_eaurc[b] = eab

    alo, ahi = np.quantile(b_aurc, [0.025, 0.975])
    ealo, eahi = np.quantile(b_eaurc, [0.025, 0.975])
    return (
        {
            "aurc_0p4_1p0_pct": aurc,
            "aurc_ci95": [float(alo), float(ahi)],
            "oracle_aurc_0p4_1p0_pct": o_aurc,
            "eaurc_0p4_1p0_pct": eaurc,
            "eaurc_ci95": [float(ealo), float(eahi)],
            "risk_at_cov40_pct": float(r_grid[0]),
            "risk_at_cov60_pct": float(r_grid[20]),
            "risk_at_cov80_pct": float(r_grid[40]),
            "risk_at_cov100_pct": float(r_grid[60]),
        },
        b_aurc,
    )


def make_merchant_grouped_5folds(cluster_ids: np.ndarray, k_folds: int = 5) -> List[np.ndarray]:
    uniq_c, cnts = np.unique(cluster_ids, return_counts=True)
    order = sorted(range(len(uniq_c)), key=lambda i: (-int(cnts[i]), int(uniq_c[i])))
    fold_bins: List[List[int]] = [[] for _ in range(k_folds)]
    fold_loads = [0] * k_folds
    for oi in order:
        cid = int(uniq_c[oi])
        best_f = min(range(k_folds), key=lambda f: (fold_loads[f], f))
        fold_bins[best_f].append(cid)
        fold_loads[best_f] += int(cnts[oi])

    folds_idx = []
    for f in range(k_folds):
        c_set = set(fold_bins[f])
        m = np.array([int(c) in c_set for c in cluster_ids.tolist()], dtype=bool)
        folds_idx.append(np.flatnonzero(m))
    # Assert ZERO shared merchant cluster across folds!
    for f1 in range(k_folds):
        for f2 in range(f1 + 1, k_folds):
            assert len(set(cluster_ids[folds_idx[f1]]) & set(cluster_ids[folds_idx[f2]])) == 0
    return folds_idx


def holm_step_down_adjust(p_values: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, object]]:
    items = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: Dict[str, Dict[str, object]] = {}
    running_max = 0.0
    still_rejecting = True
    for rank_i, (k, pv) in enumerate(items):
        mult = m - rank_i
        adj = min(1.0, pv * mult)
        running_max = max(running_max, adj)
        thresh = alpha / float(mult)
        if pv > thresh:
            still_rejecting = False
        out[k] = {
            "raw_p": pv,
            "holm_rank": rank_i + 1,
            "holm_multiplier": mult,
            "holm_adjusted_p": running_max,
            "holm_alpha_threshold": thresh,
            "holm_significant_at_0p05": bool(still_rejecting),
        }
    return out


# ---------------------------------------------------------------------------
# 5. Domain Frontend Training & Channel Observation Builder
# ---------------------------------------------------------------------------
def build_view_pipeline_phase_a(
    view: str,
    tr_pool: Dict[str, np.ndarray],
    ca_pool: Dict[str, np.ndarray],
    vocab: ReceiptVocabulary9900,
    priors: ReceiptPriorSuite9900,
    r001_reader: nn.Module,
    static_maps_s34: Dict[str, Tuple[int, np.ndarray]],
    cb_8_16: np.ndarray,
    cb_16_256: np.ndarray,
    train_renderers: bool,
    seed_base: int,
) -> Dict[str, object]:
    """Fits 5-fold merchant-cluster-grouped OOF + domain frontend + calibration strictly on `(dev_train, dev_cal)`."""
    img_key = "scrubbed_rgb32x64" if view == "scrubbed" else "native_rgb32x64"
    x_tr_t = torch.from_numpy(tr_pool[img_key]).permute(0, 3, 1, 2).float() / 255.0
    x_ca_t = torch.from_numpy(ca_pool[img_key]).permute(0, 3, 1, 2).float() / 255.0

    # `L in {3, 4}` -> `L - 2 in {1, 2}` inside 3-class `{2, 3, 4}` head architecture!
    L_tr_012 = torch.from_numpy(tr_pool["amount_lens"] - 2).long()
    Y_tr_pad4 = torch.from_numpy(tr_pool["amount_digits_padded4"]).long()

    tr_strs = ["".join(str(tr_pool["amount_digits_padded4"][i, j]) for j in range(int(tr_pool["amount_lens"][i]))) for i in range(len(tr_pool["amount_lens"]))]
    ca_strs = ["".join(str(ca_pool["amount_digits_padded4"][i, j]) for j in range(int(ca_pool["amount_lens"][i]))) for i in range(len(ca_pool["amount_lens"]))]
    true_idx_tr = np.array([vocab.str_to_idx[s] for s in tr_strs], dtype=np.int32)
    true_idx_ca = np.array([vocab.str_to_idx[s] for s in ca_strs], dtype=np.int32)

    F_tr = r021_exp1.extract_fc_tokens(r001_reader, x_tr_t)
    F_ca = r021_exp1.extract_fc_tokens(r001_reader, x_ca_t)

    # 5-fold merchant-cluster-grouped OOF (`0` merchant cluster shared across folds!)
    folds = make_merchant_grouped_5folds(tr_pool["merchant_cluster_id"], 5)
    oof_ell_tx = np.zeros((len(x_tr_t), vocab.N), dtype=np.float64)
    fold_receipts = []
    for fi, val_idx in enumerate(folds):
        tr_m = np.ones(len(x_tr_t), dtype=bool)
        tr_m[val_idx] = False
        sub_strs = [tr_strs[i] for i in np.flatnonzero(tr_m).tolist()]
        sub_pri = ReceiptPriorSuite9900(vocab, sub_strs)
        sub_h = r021_exp1.train_seq_head(F_tr[tr_m], L_tr_012[tr_m], Y_tr_pad4[tr_m], seed_base + 10 + fi, epochs=44)
        with torch.inference_mode():
            ll_v, pl_v = [t.numpy().astype(np.float64) for t in sub_h(F_tr[val_idx])]
        ell_v = build_prior_free_visual_loglik(ll_v, pl_v, vocab, sub_pri.log_emp_slot_prior, 1.0)
        oof_ell_tx[val_idx] = ell_v
        fold_receipts.append({
            "fold": fi,
            "n_train_items": int(np.sum(tr_m)),
            "n_val_items": int(len(val_idx)),
            "n_val_merchant_clusters": int(len(np.unique(tr_pool["merchant_cluster_id"][val_idx]))),
            "prior_free_ml_oof_exact_match_pct": 100.0 * float(np.mean(ell_v.argmax(1) == true_idx_tr[val_idx])),
        })

    oof_ml_pred_idx = oof_ell_tx.argmax(axis=1).astype(np.int32)
    fwd_oof = ForwardOOFConfusion9900(vocab, true_idx_tr, oof_ml_pred_idx)
    C_tx_dict = {}
    C_tx_row_errs = {}
    for mk, (M_st, smap) in static_maps_s34.items():
        C_tx_dict[mk] = fwd_oof.project_forward_codeword_likelihood(M_st, smap)
        C_tx_row_errs[mk] = float(fwd_oof.last_max_row_err)

    seq_head = r021_exp1.train_seq_head(F_tr, L_tr_012, Y_tr_pad4, seed_base, epochs=48)
    teacher_a = r021_exp1.train_wholeplate_blind_reader(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)
    enc24, sdec24, _ = r021_exp1.train_wholeplate_codec24(F_tr, x_tr_t, L_tr_012, Y_tr_pad4, teacher_a)

    low_tr_t = F.adaptive_avg_pool2d(x_tr_t, (8, 16)).flatten(1)
    low_ca_t = F.adaptive_avg_pool2d(x_ca_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        z_tr = enc24(F_tr, low_tr_t).numpy().astype(np.float64)
        z_ca = enc24(F_ca, low_ca_t).numpy().astype(np.float64)
        ll_ca_tx, pl_ca_tx = [t.numpy().astype(np.float64) for t in seq_head(F_ca)]
    z_tr *= math.sqrt(24.0) / np.linalg.norm(z_tr, axis=1, keepdims=True)
    z_ca *= math.sqrt(24.0) / np.linalg.norm(z_ca, axis=1, keepdims=True)
    score24 = r021_exp1.train_wholeplate_score24(z_tr, tr_pool["amount_lens"] - 2, tr_pool["amount_digits_padded4"], steps=2200)

    ell_tx_ca = build_prior_free_visual_loglik(ll_ca_tx, pl_ca_tx, vocab, priors.log_emp_slot_prior, 1.0)
    tx_ml_idx_ca = ell_tx_ca.argmax(axis=1).astype(np.int32)

    render_bundle = {}
    if train_renderers:
        # Independent `ReceiptOCRScorerB` (`DilatedWholePlateTeacherB`, `0` involvement in renderer training!)
        ocr_scorer_b = r023_exp1.train_wholeplate_teacher_b(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)
        oof_p_unif = priors.score_strings(oof_ell_tx, "unif", 0.0, True)
        M_tr_oof = (oof_p_unif @ vocab.I_pad4).reshape(len(x_tr_t), 4, 11)
        ql_tr_oof = oof_p_unif @ vocab.I_len3
        M_tr_hard = np.zeros_like(M_tr_oof, dtype=np.float32)
        ql_tr_hard = np.zeros_like(ql_tr_oof, dtype=np.float32)
        for ii, idx_p in enumerate(oof_ml_pred_idx.tolist()):
            ds = vocab.tuples[int(idx_p)]
            ql_tr_hard[ii, len(ds) - 2] = 1.0
            for jj in range(4):
                M_tr_hard[ii, jj, ds[jj] if jj < len(ds) else 10] = 1.0

        z_tr_t = torch.from_numpy(z_tr.astype(np.float32))
        theta_gt_tr, fg_tr_t = r023_exp1.extract_self_supervised_ink_moments(x_tr_t)
        layout_net = r023_exp1.train_rx_layout_predictor(
            z_tr_t, torch.from_numpy(ql_tr_oof.astype(np.float32)), theta_gt_tr, seed=seed_base + 70
        )

        # Reuse exact `702,243`-param `ConditionalWholePlateRenderer` architecture across `NoGlyph`, `Glyph_Soft`, `Glyph_Hard`!
        r024_exp1 = _load_module_by_path("r024_exp1_mod", ROUND_DIR / "exp1_posterior_sharpening_and_plate_aurc" / "run_exp1.py")
        palette_ridge = r024_exp1.fit_direct_typesetter_palette_ridge(z_tr, x_tr_t, fg_tr_t)
        r_noglyph = r024_exp1.train_regime_matched_renderer(
            "spatial_noglyph", "hard_mbr", teacher_a, x_tr_t, fg_tr_t, z_tr_t,
            M_tr_oof, ql_tr_oof, M_tr_hard, ql_tr_hard, M_tr_hard, ql_tr_hard,
            L_tr_012, Y_tr_pad4, layout_net, seed_base + 81, epochs=34,
        )
        r_glyph_soft = r024_exp1.train_regime_matched_renderer(
            "glyph_canvas", "soft", teacher_a, x_tr_t, fg_tr_t, z_tr_t,
            M_tr_oof, ql_tr_oof, M_tr_hard, ql_tr_hard, M_tr_hard, ql_tr_hard,
            L_tr_012, Y_tr_pad4, layout_net, seed_base + 82, epochs=34,
        )
        r_glyph_hard = r024_exp1.train_regime_matched_renderer(
            "glyph_canvas", "hard_mbr", teacher_a, x_tr_t, fg_tr_t, z_tr_t,
            M_tr_oof, ql_tr_oof, M_tr_hard, ql_tr_hard, M_tr_hard, ql_tr_hard,
            L_tr_012, Y_tr_pad4, layout_net, seed_base + 83, epochs=34,
        )
        assert {sum(p.numel() for p in m.parameters()) for m in (r_noglyph, r_glyph_soft, r_glyph_hard)} == {702243}
        render_bundle = {
            "ocr_scorer_b": ocr_scorer_b,
            "layout_net": layout_net,
            "palette_ridge": palette_ridge,
            "r_noglyph_hard": r_noglyph,
            "r_glyph_soft": r_glyph_soft,
            "r_glyph_hard": r_glyph_hard,
            "r024_exp1_mod": r024_exp1,
        }

    # Calibrate channel likelihood weights `(gamma_vis, alpha_prot)` under `beta = 0` AND select `beta*` on `dev_cal`!
    def simulate_paired_channel_scaled(n_items: int, b_dim: int, is_fading: bool, noise_mult: float, seed: int) -> Dict[str, np.ndarray]:
        base = r021_exp1.simulate_plate_channel(n_items, b_dim, is_fading, seed)
        base["noise"] = base["noise"] * noise_mult
        base["sigma"] = base["sigma"] * noise_mult
        return base

    channel_specs = [
        ("B24_C3_16p8", 24, "C3", 16, cb_16_256, 10.0, "C1_Primary", True, 1.0, 201),
        ("B24_C3_16p8", 24, "C3", 16, cb_16_256, 10.0, "C1_HighSNR", True, 0.62, 201),  # IDENTICAL seed 201 paired draws!
        ("B24_C3_16p8", 24, "C3", 16, cb_16_256, 10.0, "C0_Matched", False, 1.0, 101),
        ("B24_C3_16p8", 24, "C3", 16, cb_16_256, 10.0, "C0_LowSNR", False, 1.55, 101),  # IDENTICAL seed 101 paired draws!
        ("B24_W4b_8p16", 24, "W4b", 8, cb_8_16, 6.0, "C1_Primary", True, 1.0, 201),
        ("B24_W0_0p24", 24, "W0", 0, np.zeros((1, 0)), 0.0, "C1_Primary", True, 1.0, 201),
        ("B16_C3_16p0", 16, "C3", 16, cb_16_256, 16.0, "C1_Primary", True, 1.0, 301),
        ("B16_W4b_8p8", 16, "W4b", 8, cb_8_16, 7.0, "C1_Primary", True, 1.0, 301),
    ]

    cal_ops: Dict[str, Dict[str, object]] = {}
    for arm_tag, b_dim, mkey, d_prot, cb_pm1, e_prot, ch_tag, is_fb, n_mult, ch_seed_off in channel_specs:
        if view == "native" and not (arm_tag == "B24_C3_16p8" and ch_tag == "C1_Primary"):
            continue
        op_id = f"{arm_tag}__{ch_tag}"
        prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_dim, d_prot)
        d_vis = len(vis_coords)
        e_vis = round(float(b_dim) - e_prot, 4)

        ch_ca = simulate_paired_channel_scaled(len(z_ca), b_dim, is_fb, n_mult, seed_base + ch_seed_off + 11)
        if d_vis > 0:
            pca_p = r021_exp1.fit_pca24_subspace(z_tr, d_vis, e_vis)
            pr_ca = (z_ca - pca_p["center"]) @ pca_p["axes"]
            u_ca = pr_ca * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(pr_ca, axis=1, keepdims=True), 1e-8))
            yv_ca = ch_ca["H"][:, vis_coords] * u_ca + ch_ca["noise"][:, vis_coords]
            zm_ca, _ = r021_exp1.reconstruct_visual_latents24(yv_ca, ch_ca["H"][:, vis_coords], ch_ca["sigma"], pca_p, score24)
            evm_ca = r021_exp1.eval_latent_seq24(zm_ca, sdec24)
            ell_vis_ca = build_prior_free_visual_loglik(evm_ca["ll_src"], evm_ca["pl_src"], vocab, priors.log_emp_slot_prior, 1.0)
            snrv_ca = np.mean((ch_ca["H"][:, vis_coords] / ch_ca["sigma"][:, None]) ** 2, axis=1)
            sige_ca = np.clip(1.0 / np.sqrt(np.maximum(snrv_ca * (float(d_vis) / 24.0), 0.14)), 0.35, 1.35)
        else:
            pca_p = None
            zm_ca = np.zeros_like(z_ca)
            sige_ca = np.ones(len(z_ca), dtype=np.float64)
            ell_vis_ca = np.zeros((len(z_ca), vocab.N), dtype=np.float64)

        if d_prot > 0:
            _, str_map = static_maps_s34[mkey]
            C_tx = C_tx_dict[mkey]
            m_ca = str_map[tx_ml_idx_ca].astype(np.int32)
            scb = cb_pm1 * math.sqrt(e_prot / float(d_prot))
            yp_ca = ch_ca["H"][:, prot_coords] * scb[m_ca] + ch_ca["noise"][:, prot_coords]
            lch_ca = -np.sum((yp_ca[:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (
                2.0 * (ch_ca["sigma"][:, None] ** 2)
            )
            lch_ca -= np.max(lch_ca, axis=1, keepdims=True)
            ell_prot_ca = np.log(np.clip(np.exp(lch_ca) @ C_tx.T, 1e-30, None))
            ell_prot_ca -= np.max(ell_prot_ca, axis=1, keepdims=True)
        else:
            ell_prot_ca = np.zeros((len(z_ca), vocab.N), dtype=np.float64)

        # Calibrate `(gamma_vis, alpha_prot)` on `dev_cal` minimizing uniform-within-length NLL (`beta = 0`)
        def nll_obj(params: np.ndarray) -> float:
            gv = float(np.exp(params[0])) if d_vis > 0 else 0.0
            ap = float(np.exp(params[1])) if d_prot > 0 else 0.0
            pr = priors.score_strings(gv * ell_vis_ca + ap * ell_prot_ca, "unif", 0.0, True)
            return float(-np.mean(np.log(np.clip(pr[np.arange(len(true_idx_ca)), true_idx_ca], 1e-15, 1.0))))

        res_cal = minimize(nll_obj, x0=np.zeros(2), method="Nelder-Mead", options={"maxiter": 100})
        gv_opt = float(np.clip(np.exp(res_cal.x[0]), 0.10, 4.0)) if d_vis > 0 else 0.0
        ap_opt = float(np.clip(np.exp(res_cal.x[1]), 0.10, 4.0)) if d_prot > 0 else 0.0
        ell_tot_ca = gv_opt * ell_vis_ca + ap_opt * ell_prot_ca

        beta_sweep_ca = {}
        for b_cand in BETA_GRID:
            pr_b = priors.score_strings(ell_tot_ca, "full", b_cand, True)
            pred_b = pr_b.argmax(axis=1)
            beta_sweep_ca[str(b_cand)] = {
                "overall_em_pct": 100.0 * float(np.mean(pred_b == true_idx_ca)),
                "nll": float(-np.mean(np.log(np.clip(pr_b[np.arange(len(true_idx_ca)), true_idx_ca], 1e-15, 1.0)))),
            }
        # Select single global `beta*` on `dev_cal` maximizing overall EM (tie-broken by lower NLL)!
        locked_beta_star = max(
            BETA_GRID,
            key=lambda b: (round(beta_sweep_ca[str(b)]["overall_em_pct"], 6), -beta_sweep_ca[str(b)]["nll"]),
        )

        cal_ops[op_id] = {
            "arm_tag": arm_tag,
            "b_dim": b_dim,
            "mkey": mkey,
            "d_prot": d_prot,
            "cb_pm1": cb_pm1,
            "e_prot": e_prot,
            "e_vis": e_vis,
            "ch_tag": ch_tag,
            "is_fb": is_fb,
            "n_mult": n_mult,
            "ch_seed_off": ch_seed_off,
            "pca_p": pca_p,
            "gamma_vis": gv_opt,
            "alpha_prot": ap_opt,
            "locked_beta_star": locked_beta_star,
            "dev_cal_beta_sweep": beta_sweep_ca,
            "ell_tot_ca": ell_tot_ca,
            "zm_ca": zm_ca,
            "sige_ca": sige_ca,
        }

    return {
        "view": view,
        "true_idx_tr": true_idx_tr,
        "true_idx_ca": true_idx_ca,
        "ca_strs": ca_strs,
        "fold_receipts": fold_receipts,
        "oof_ml_exact_acc_pct": 100.0 * fwd_oof.oof_exact_acc,
        "C_tx_max_row_sum_err": C_tx_row_errs,
        "C_tx_dict": C_tx_dict,
        "seq_head": seq_head,
        "teacher_a": teacher_a,
        "enc24": enc24,
        "sdec24": sdec24,
        "score24": score24,
        "cal_ops": cal_ops,
        "render_bundle": render_bundle,
    }


def evaluate_frozen_ds057_transfer_on_sroie(
    tr_sroie: Dict[str, np.ndarray],
    ca_sroie: Dict[str, np.ndarray],
    ev_sroie: Dict[str, np.ndarray],
    vocab9900: ReceiptVocabulary9900,
    priors: ReceiptPriorSuite9900,
    r001_reader: nn.Module,
    static_maps_s34: Dict[str, Tuple[int, np.ndarray]],
    cb_16_256: np.ndarray,
    locked_beta_star: float,
) -> Dict[str, float]:
    """Stage-3 Section 2.6: Frozen `DS-057` House-Plate Frontend (`0` receipt training of `seq_head`, `enc24`, `sdec24`, `score24`!)
    transferred directly onto `DS-058` `FullyScrubbed` `B=24 C3 (16+8) · C1_Primary`!
    """
    tr57_raw = r021_exp1.load_wp_pool("dev_train")
    m_l24 = (tr57_raw["plate_lens"] >= 2) & (tr57_raw["plate_lens"] <= 4)
    tr57 = {k: v[m_l24].copy() for k, v in tr57_raw.items()}
    x57_t = torch.from_numpy(tr57["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    L57_012 = torch.from_numpy(tr57["plate_lens"] - 2).long()
    Y57_pad4 = torch.from_numpy(tr57["plate_digits_padded"][:, :4]).long()
    F57 = r021_exp1.extract_fc_tokens(r001_reader, x57_t)

    seq57 = r021_exp1.train_seq_head(F57, L57_012, Y57_pad4, 2026122922, epochs=48)
    ta57 = r021_exp1.train_wholeplate_blind_reader(x57_t, L57_012, Y57_pad4, epochs=34)
    enc57, sdec57, _ = r021_exp1.train_wholeplate_codec24(F57, x57_t, L57_012, Y57_pad4, ta57)
    low57 = F.adaptive_avg_pool2d(x57_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        z57 = enc57(F57, low57).numpy().astype(np.float64)
    z57 *= math.sqrt(24.0) / np.linalg.norm(z57, axis=1, keepdims=True)
    score57 = r021_exp1.train_wholeplate_score24(z57, tr57["plate_lens"] - 2, tr57["plate_digits_padded"][:, :4], steps=2000)
    pca57 = r021_exp1.fit_pca24_subspace(z57, 8, 14.0)

    # Diagonal-smoothed `DS-057` forward confusion operator (`0` `DS-058` training!)
    _, str_map = static_maps_s34["C3"]
    oh_map = np.zeros((vocab9900.N, 256), dtype=np.float64)
    oh_map[np.arange(vocab9900.N), str_map] = 1.0
    C_tx_57 = 0.72 * oh_map + 0.28 * (1.0 / 256.0)

    x_ev = torch.from_numpy(ev_sroie["scrubbed_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    F_ev = r021_exp1.extract_fc_tokens(r001_reader, x_ev)
    low_ev = F.adaptive_avg_pool2d(x_ev, (8, 16)).flatten(1)
    with torch.inference_mode():
        ll_tx, pl_tx = [t.numpy().astype(np.float64) for t in seq57(F_ev)]
        z_ev = enc57(F_ev, low_ev).numpy().astype(np.float64)
    z_ev *= math.sqrt(24.0) / np.linalg.norm(z_ev, axis=1, keepdims=True)

    # Zero-prior uniform slot log-prior for DS-057 transfer (`log(1/9)` on slot 0, `log(1/10)` on slots 1..3)
    unif_log_prior = np.where(vocab9900.is_l3, math.log(0.5 / 900.0), math.log(0.5 / 9000.0))
    ell_tx = build_prior_free_visual_loglik(ll_tx, pl_tx, vocab9900, unif_log_prior, 1.0)
    tx_idx = ell_tx.argmax(axis=1).astype(np.int32)

    prot_coords, vis_coords = r021_exp1.physical_placement_coords(24, 16)
    ch_ev = r021_exp1.simulate_plate_channel(len(z_ev), 24, True, SEED_EXP2 + 201 + 22)
    pr_ev = (z_ev - pca57["center"]) @ pca57["axes"]
    u_ev = pr_ev * (math.sqrt(14.0) / np.maximum(np.linalg.norm(pr_ev, axis=1, keepdims=True), 1e-8))
    yv_ev = ch_ev["H"][:, vis_coords] * u_ev + ch_ev["noise"][:, vis_coords]
    zm_ev, _ = r021_exp1.reconstruct_visual_latents24(yv_ev, ch_ev["H"][:, vis_coords], ch_ev["sigma"], pca57, score57)
    evm_ev = r021_exp1.eval_latent_seq24(zm_ev, sdec57)
    ell_vis = build_prior_free_visual_loglik(evm_ev["ll_src"], evm_ev["pl_src"], vocab9900, unif_log_prior, 1.0)

    scb = cb_16_256 * math.sqrt(10.0 / 16.0)
    m_ev = str_map[tx_idx].astype(np.int32)
    x_tx_57 = np.zeros((len(z_ev), 24), dtype=np.float64)
    x_tx_57[:, prot_coords] = scb[m_ev]
    x_tx_57[:, vis_coords] = u_ev
    e_tot_57 = np.sum(x_tx_57 ** 2, axis=1)
    e_err_57 = float(np.max(np.abs(e_tot_57 - 24.0)))
    ep_err_57 = float(np.max(np.abs(np.sum(x_tx_57[:, prot_coords] ** 2, axis=1) - 10.0)))
    ev_err_57 = float(np.max(np.abs(np.sum(x_tx_57[:, vis_coords] ** 2, axis=1) - 14.0)))
    assert e_err_57 < 1e-11 and ep_err_57 < 1e-11 and ev_err_57 < 1e-11

    yp_ev = ch_ev["H"][:, prot_coords] * scb[m_ev] + ch_ev["noise"][:, prot_coords]
    lch = -np.sum((yp_ev[:, None, :] - ch_ev["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ev["sigma"][:, None] ** 2))
    lch -= np.max(lch, axis=1, keepdims=True)
    ell_prot = np.log(np.clip(np.exp(lch) @ C_tx_57.T, 1e-30, None))
    ell_tot = 0.75 * ell_vis + 1.0 * ell_prot

    ev_strs = ["".join(str(ev_sroie["amount_digits_padded4"][i, j]) for j in range(int(ev_sroie["amount_lens"][i]))) for i in range(len(ev_sroie["amount_lens"]))]
    true_idx_ev = np.array([vocab9900.str_to_idx[s] for s in ev_strs], dtype=np.int32)

    p0_pred = priors.score_strings(ell_tot, "unif", 0.0, True).argmax(axis=1)
    p4_pred = priors.score_strings(ell_tot, "full", locked_beta_star, True).argmax(axis=1)
    return {
        "tx_clean_source_em_pct": 100.0 * float(np.mean(tx_idx == true_idx_ev)),
        "b24_c3_c1_P0_beta0_em_pct": 100.0 * float(np.mean(p0_pred == true_idx_ev)),
        "b24_c3_c1_P4_tempered_em_pct": 100.0 * float(np.mean(p4_pred == true_idx_ev)),
        "energy_audit": {
            "n_eval_frames": int(len(x_tx_57)),
            "b_dim_symbols": 24,
            "d_prot_symbols": 16,
            "d_vis_symbols": 8,
            "target_E_total": 24.0,
            "target_E_prot": 10.0,
            "target_E_vis": 14.0,
            "measured_mean_frame_energy": float(np.mean(e_tot_57)),
            "max_abs_frame_energy_err": e_err_57,
            "max_abs_prot_subframe_energy_err": ep_err_57,
            "max_abs_vis_subframe_energy_err": ev_err_57,
        },
    }


# ---------------------------------------------------------------------------
# 6. Main Execution (`Phase A` Lock -> `Phase B` Evaluation)
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    fw_start = verify_dual_holdout_firewalls()
    assert r021_exp1.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    judge_cert_p = ROUND_DIR / "results" / "isolated_sroie_blind_judge_cert.json"
    judge_cert = json.loads(judge_cert_p.read_text(encoding="utf-8"))
    assert judge_cert.get("dev_eval_touched_during_train_freeze") is False

    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = ROUND_DIR / "exp2_sroie_prior_conflict_and_transfer" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    r001_reader = r001_bb.Reader().eval().requires_grad_(False)
    r001_reader.load_state_dict(ckpt["models"][0])

    # =========================================================================
    # PHASE A (`dev_train` + `dev_cal` ONLY — `0` `dev_eval` bytes loaded!)
    # =========================================================================
    tr_pool = load_ds058_pool("dev_train")
    ca_pool = load_ds058_pool("dev_cal")
    vocab = ReceiptVocabulary9900()

    tr_strs = ["".join(str(tr_pool["amount_digits_padded4"][i, j]) for j in range(int(tr_pool["amount_lens"][i]))) for i in range(len(tr_pool["amount_lens"]))]
    ca_strs = ["".join(str(ca_pool["amount_digits_padded4"][i, j]) for j in range(int(ca_pool["amount_lens"][i]))) for i in range(len(ca_pool["amount_lens"]))]
    priors = ReceiptPriorSuite9900(vocab, tr_strs)

    gf16_mul = r021_codes.build_gf16_mul_table()
    _, cb_8_16 = r021_codes.build_ext_hamming_8_4_all16()
    _, cb_16_256 = r021_codes.build_nordstrom_robinson_16_256()
    static_maps_s34 = {
        "W4b": (16, np.array([int(r021_codes.hash_w4b_gf16(t, gf16_mul)) for t in vocab.tuples], dtype=np.int32)),
        "C3": (256, np.array([int(r022_codes.hash_c3_double_gf16_mds_256(t, gf16_mul)) for t in vocab.tuples], dtype=np.int32)),
    }
    codeword_fairness = audit_codeword_round_vs_nonround_fairness(vocab, static_maps_s34["C3"][1], cb_16_256)

    # Gate B2 Format-Shortcut Audit on `(dev_train -> dev_cal)` BEFORE touching `dev_eval`!
    tr_is_round = np.array([s[-2:] in ROUND_SUFFIX_SET for s in tr_strs], dtype=bool)
    ca_is_round = np.array([s[-2:] in ROUND_SUFFIX_SET for s in ca_strs], dtype=bool)
    scrub_border_tr = tr_pool["scrubbed_rgb32x64"].copy()
    scrub_border_tr[:, 4:28, 6:58, :] = 236
    scrub_border_ca = ca_pool["scrubbed_rgb32x64"].copy()
    scrub_border_ca[:, 4:28, 6:58, :] = 236

    gate_b2_cal = {
        "LayoutOnly_NativeAspectAndDot": train_and_eval_gate_b2_probe(
            tr_pool["layout_only_rgb32x64"], tr_pool["amount_lens"], tr_is_round,
            {"dev_cal": (ca_pool["layout_only_rgb32x64"], ca_pool["amount_lens"], ca_is_round)},
            SEED_EXP2 + 1,
        )["dev_cal"],
        "ScrubbedBorderOnly_AfterNormalization": train_and_eval_gate_b2_probe(
            scrub_border_tr, tr_pool["amount_lens"], tr_is_round,
            {"dev_cal": (scrub_border_ca, ca_pool["amount_lens"], ca_is_round)},
            SEED_EXP2 + 2,
        )["dev_cal"],
    }

    print("[R024-EXP2 Phase A] Training primary FullyScrubbed & secondary Native pipelines strictly on dev_train...", flush=True)
    pipe_scr = build_view_pipeline_phase_a(
        "scrubbed", tr_pool, ca_pool, vocab, priors, r001_reader, static_maps_s34, cb_8_16, cb_16_256, True, SEED_EXP2
    )
    pipe_nat = build_view_pipeline_phase_a(
        "native", tr_pool, ca_pool, vocab, priors, r001_reader, static_maps_s34, cb_8_16, cb_16_256, False, SEED_EXP2 + 500
    )

    (out_dir / "oof_fold_receipts.json").write_text(
        json.dumps({
            "round": "R024",
            "experiment_id": "R024-EXP2",
            "merchant_cluster_disjoint_folds_verified": True,
            "scrubbed_oof_ml_exact_match_pct": pipe_scr["oof_ml_exact_acc_pct"],
            "scrubbed_C_tx_max_row_sum_err": pipe_scr["C_tx_max_row_sum_err"],
            "scrubbed_per_fold": pipe_scr["fold_receipts"],
            "native_oof_ml_exact_match_pct": pipe_nat["oof_ml_exact_acc_pct"],
            "native_C_tx_max_row_sum_err": pipe_nat["C_tx_max_row_sum_err"],
            "native_per_fold": pipe_nat["fold_receipts"],
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Calibrate `ReceiptOCRScorerB` temperatures & `S_plate_joint` `alpha_disc*` on `dev_cal` (`FullyScrubbed B24 C3 C1_Primary`)!
    rb = pipe_scr["render_bundle"]  # type: ignore[assignment]
    cal_c1_scr = pipe_scr["cal_ops"]["B24_C3_16p8__C1_Primary"]  # type: ignore[index]
    locked_beta_scr = float(cal_c1_scr["locked_beta_star"])
    locked_beta_nat = float(pipe_nat["cal_ops"]["B24_C3_16p8__C1_Primary"]["locked_beta_star"])  # type: ignore[index]

    probs_p4_ca = priors.score_strings(cal_c1_scr["ell_tot_ca"], "full", locked_beta_scr, True)
    dec_p4_ca = probs_p4_ca.argmax(axis=1)
    q_len_ca = probs_p4_ca @ vocab.I_len3
    M_ca = (probs_p4_ca @ vocab.I_pad4).reshape(len(ca_strs), 4, 11)

    vocab11100 = r021_exp1.StringVocabulary11100()
    map_9900_to_11100 = np.array([vocab11100.str_to_idx[t] for t in vocab.tuples], dtype=np.int32)
    probs11100_ca = np.zeros((len(ca_strs), vocab11100.N), dtype=np.float64)
    probs11100_ca[:, map_9900_to_11100] = probs_p4_ca
    cond47_ca = r021_exp1.string_posteriors_to_cond47(probs11100_ca, vocab11100)
    z_den_ca = r021_exp1.sample_score24(
        pipe_scr["score24"], cal_c1_scr["zm_ca"], np.ones((len(ca_strs), 24)), cal_c1_scr["sige_ca"], cond47_ca, 1.0, cal_c1_scr["zm_ca"]
    )

    M_hard_ca = np.zeros((len(ca_strs), 4, 11), dtype=np.float32)
    ql_hard_ca = np.zeros((len(ca_strs), 3), dtype=np.float32)
    for ii, di in enumerate(dec_p4_ca.tolist()):
        ds = vocab.tuples[int(di)]
        ql_hard_ca[ii, len(ds) - 2] = 1.0
        for jj in range(4):
            M_hard_ca[ii, jj, ds[jj] if jj < len(ds) else 10] = 1.0

    @torch.inference_mode()
    def render_sroie_u8(model_r: nn.Module, z_np: np.ndarray, M_np: np.ndarray, ql_np: np.ndarray) -> np.ndarray:
        zt = torch.from_numpy(z_np.astype(np.float32))
        Mt = torch.from_numpy(M_np.astype(np.float32))
        qlt = torch.from_numpy(ql_np.astype(np.float32))
        tht = rb["layout_net"](zt, qlt)
        rgb = model_r(zt, Mt, qlt, tht).clamp(0.0, 1.0)
        return (rgb.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)

    u8_hard_ca = render_sroie_u8(rb["r_glyph_hard"], z_den_ca, M_hard_ca, ql_hard_ca)
    u8_soft_ca = render_sroie_u8(rb["r_glyph_soft"], z_den_ca, M_ca, q_len_ca)

    def ocr_scorer_probs_9900(u8_arr: np.ndarray, t_len: float, t_dig: float) -> np.ndarray:
        x = torch.from_numpy(u8_arr).permute(0, 3, 1, 2).float() / 255.0
        lls, pls = [], []
        with torch.inference_mode():
            for xb in x.split(256):
                ll, pl = rb["ocr_scorer_b"](xb)
                lls.append(ll.numpy().astype(np.float64))
                pls.append(pl.numpy().astype(np.float64))
        ll_all = np.concatenate(lls, axis=0)[:, 1:3] / t_len
        pl_all = np.concatenate(pls, axis=0)[:, :, :10] / t_dig
        lp_l = ll_all - logsumexp(ll_all, axis=1, keepdims=True)
        lp_d = pl_all - logsumexp(pl_all, axis=2, keepdims=True)
        m_l4 = vocab.is_l4.astype(np.float64)[None, :]
        lp = (
            lp_l[:, vocab.lens - 3]
            + lp_d[:, 0, vocab.d0]
            + lp_d[:, 1, vocab.d1]
            + lp_d[:, 2, vocab.d2]
            + m_l4 * lp_d[:, 3, vocab.d3_clamped]
        )
        lp -= logsumexp(lp, axis=1, keepdims=True)
        return np.exp(lp)

    true_idx_ca: np.ndarray = pipe_scr["true_idx_ca"]  # type: ignore[assignment]

    def obj_ocr_t(params: np.ndarray) -> float:
        tl, td = float(np.exp(params[0])), float(np.exp(params[1]))
        ph = ocr_scorer_probs_9900(u8_hard_ca, tl, td)
        ps = ocr_scorer_probs_9900(u8_soft_ca, tl, td)
        nll_h = -np.mean(np.log(np.clip(ph[np.arange(len(true_idx_ca)), true_idx_ca], 1e-15, 1.0)))
        nll_s = -np.mean(np.log(np.clip(ps[np.arange(len(true_idx_ca)), true_idx_ca], 1e-15, 1.0)))
        return float(0.5 * (nll_h + nll_s))

    res_ocr = minimize(obj_ocr_t, x0=np.zeros(2), method="Nelder-Mead", options={"maxiter": 80})
    t_len_ocr = float(np.clip(np.exp(res_ocr.x[0]), 0.35, 4.0))
    t_dig_ocr = float(np.clip(np.exp(res_ocr.x[1]), 0.35, 4.0))

    # Calibrate `alpha_disc*` on `dev_cal` against `teacher_a` proxy error (`0` touch of `isolated_sroie_blind_judge`!)
    pr_ta_ca = r023_exp1.evaluate_dev_teacher_on_u8(pipe_scr["teacher_a"], u8_hard_ca)  # type: ignore[arg-type]
    err_proxy_ca = np.array([float("".join(map(str, pr_ta_ca[i])) != ca_strs[i]) for i in range(len(ca_strs))], dtype=np.float64)
    s_disc_ca = np.clip(probs_p4_ca[np.arange(len(dec_p4_ca)), dec_p4_ca], 1e-12, 1.0)
    p_ocr_hard_ca = ocr_scorer_probs_9900(u8_hard_ca, t_len_ocr, t_dig_ocr)
    s_ocr_ca = np.clip(np.max(p_ocr_hard_ca, axis=1), 1e-12, 1.0)

    best_alpha_joint = 0.50
    best_aurc_ca = 1e9
    for al_cand in np.linspace(0.0, 1.0, 21):
        sj = np.exp(float(al_cand) * np.log(s_disc_ca) + (1.0 - float(al_cand)) * np.log(s_ocr_ca))
        _, _, aurc_c, _, _ = expected_tieblock_rc_and_aurc(err_proxy_ca, sj)
        if aurc_c < best_aurc_ca - 1e-12:
            best_aurc_ca = aurc_c
            best_alpha_joint = round(float(al_cand), 2)

    # Gate P1 Power & Discordance Audit strictly on `dev_cal` BEFORE touching `dev_eval`!
    p0_ca = priors.score_strings(cal_c1_scr["ell_tot_ca"], "unif", 0.0, True).argmax(axis=1)
    p3_ca = priors.score_strings(cal_c1_scr["ell_tot_ca"], "full", 1.0, True).argmax(axis=1)
    p5_ca = priors.score_strings(cal_c1_scr["ell_tot_ca"], "transplant", 1.0, True).argmax(axis=1)
    elig_ca = vocab.is_elig_nonround_nonplacebo[true_idx_ca]
    k_r_p3_ca = 100.0 * float(np.mean((p0_ca[elig_ca] == true_idx_ca[elig_ca]) & ((p3_ca[elig_ca] == vocab.same_prefix_00[true_idx_ca[elig_ca]]) | (p3_ca[elig_ca] == vocab.same_prefix_50[true_idx_ca[elig_ca]]))))
    k_p_p5_ca = 100.0 * float(np.mean((p0_ca[elig_ca] == true_idx_ca[elig_ca]) & ((p5_ca[elig_ca] == vocab.same_prefix_37[true_idx_ca[elig_ca]]) | (p5_ca[elig_ca] == vocab.same_prefix_87[true_idx_ca[elig_ca]]))))

    lock_payload = {
        "round": "R024",
        "experiment_id": "R024-EXP2",
        "dataset_id": "DS-058-ICDAR2019-SROIE",
        "locked_before_dev_eval_touch": True,
        "isolated_blind_judge_touched_during_calibration": False,
        "codeword_round_vs_nonround_fairness_audit": codeword_fairness,
        "transplant_measure_preserving_invariants": priors.transplant_invariants,
        "gate_B2_dev_cal_format_shortcut_audit": gate_b2_cal,
        "gate_P1_dev_cal_power_and_effect_audit": {
            "n_dev_cal_clusters": int(len(np.unique(ca_pool["merchant_cluster_id"]))),
            "n_dev_cal_receipts": int(len(np.unique(ca_pool["local_receipt_idx"]))),
            "n_dev_cal_amounts": int(len(ca_strs)),
            "n_dev_cal_eligible_nonround_nonplacebo": int(np.sum(elig_ca)),
            "dev_cal_K_round_override_under_P3_pct": k_r_p3_ca,
            "dev_cal_K_placebo_override_under_P5_pct": k_p_p5_ca,
        },
        "locked_scrubbed_operating_points": {
            k: {
                "gamma_vis": v["gamma_vis"],
                "alpha_prot": v["alpha_prot"],
                "locked_beta_star": v["locked_beta_star"],
                "dev_cal_beta_sweep": v["dev_cal_beta_sweep"],
            }
            for k, v in pipe_scr["cal_ops"].items()  # type: ignore[attr-defined]
        },
        "locked_native_c1_primary": {
            "gamma_vis": pipe_nat["cal_ops"]["B24_C3_16p8__C1_Primary"]["gamma_vis"],  # type: ignore[index]
            "alpha_prot": pipe_nat["cal_ops"]["B24_C3_16p8__C1_Primary"]["alpha_prot"],  # type: ignore[index]
            "locked_beta_star": locked_beta_nat,
            "dev_cal_beta_sweep": pipe_nat["cal_ops"]["B24_C3_16p8__C1_Primary"]["dev_cal_beta_sweep"],  # type: ignore[index]
        },
        "locked_ocr_scorer_b_temperatures": {"T_len_ocr": t_len_ocr, "T_dig_ocr": t_dig_ocr},
        "locked_S_plate_joint_alpha_disc": best_alpha_joint,
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(json.dumps(lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R024-EXP2 PHASE A LOCKED & PERSISTED BEFORE DEV_EVAL TOUCH] "
        f"beta*_scrub={locked_beta_scr} | beta*_nat={locked_beta_nat} | alpha_joint*={best_alpha_joint}",
        flush=True,
    )

    # =========================================================================
    # PHASE B (`dev_eval` Loaded FOR THE FIRST TIME!)
    # =========================================================================
    ev_pool = load_ds058_pool("dev_eval")
    ev_strs = ["".join(str(ev_pool["amount_digits_padded4"][i, j]) for j in range(int(ev_pool["amount_lens"][i]))) for i in range(len(ev_pool["amount_lens"]))]
    true_idx_ev = np.array([vocab.str_to_idx[s] for s in ev_strs], dtype=np.int32)
    ev_is_round = vocab.is_round[true_idx_ev]
    ev_is_placebo = vocab.is_placebo[true_idx_ev]
    ev_is_elig = vocab.is_elig_nonround_nonplacebo[true_idx_ev]
    ev_is_seen = np.array([s in priors.seen_train_set for s in ev_strs], dtype=bool)
    ev_is_l4 = vocab.is_l4[true_idx_ev]

    w_pooled, w_rec_eq, w_single, c_draws_20k, items_by_c = build_merchant_cluster_bootstrap_weights(
        ev_pool["merchant_cluster_id"],
        ev_pool["local_receipt_idx"],
        ev_pool["is_single_per_receipt"],
        N_BOOT,
        SEED_BOOT_20K,
    )
    rec_counts_ev = np.bincount(ev_pool["local_receipt_idx"])
    base_w_pooled = np.ones(len(ev_strs), dtype=np.float64)
    base_w_rec_eq = 1.0 / np.maximum(rec_counts_ev[ev_pool["local_receipt_idx"]].astype(np.float64), 1.0)
    base_w_single = ev_pool["is_single_per_receipt"].astype(np.float64)

    # Complete Gate B2 Shortcut Evaluation on `dev_eval`
    scrub_border_ev = ev_pool["scrubbed_rgb32x64"].copy()
    scrub_border_ev[:, 4:28, 6:58, :] = 236
    gate_b2_ev = {
        "LayoutOnly_NativeAspectAndDot": train_and_eval_gate_b2_probe(
            tr_pool["layout_only_rgb32x64"], tr_pool["amount_lens"], tr_is_round,
            {"dev_eval": (ev_pool["layout_only_rgb32x64"], ev_pool["amount_lens"], ev_is_round)},
            SEED_EXP2 + 1,
        )["dev_eval"],
        "ScrubbedBorderOnly_AfterNormalization": train_and_eval_gate_b2_probe(
            scrub_border_tr, tr_pool["amount_lens"], tr_is_round,
            {"dev_eval": (scrub_border_ev, ev_pool["amount_lens"], ev_is_round)},
            SEED_EXP2 + 2,
        )["dev_eval"],
    }

    def eval_pipeline_on_dev_eval(pipe: Dict[str, object], input_u8: np.ndarray, seed_base_ev: int) -> Dict[str, Dict[str, object]]:
        x_e = torch.from_numpy(input_u8).permute(0, 3, 1, 2).float() / 255.0
        F_e = r021_exp1.extract_fc_tokens(r001_reader, x_e)
        low_e = F.adaptive_avg_pool2d(x_e, (8, 16)).flatten(1)
        with torch.inference_mode():
            ll_tx, pl_tx = [t.numpy().astype(np.float64) for t in pipe["seq_head"](F_e)]  # type: ignore[operator]
            z_e = pipe["enc24"](F_e, low_e).numpy().astype(np.float64)  # type: ignore[operator]
        z_e *= math.sqrt(24.0) / np.linalg.norm(z_e, axis=1, keepdims=True)
        ell_tx = build_prior_free_visual_loglik(ll_tx, pl_tx, vocab, priors.log_emp_slot_prior, 1.0)
        tx_ml_idx = ell_tx.argmax(axis=1).astype(np.int32)

        out_ops: Dict[str, Dict[str, object]] = {}
        for op_id, cop in pipe["cal_ops"].items():  # type: ignore[attr-defined]
            b_dim = int(cop["b_dim"])
            d_prot = int(cop["d_prot"])
            prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_dim, d_prot)
            d_vis = len(vis_coords)
            ch_e = r021_exp1.simulate_plate_channel(len(z_e), b_dim, bool(cop["is_fb"]), seed_base_ev + int(cop["ch_seed_off"]) + 22)
            ch_e["noise"] = ch_e["noise"] * float(cop["n_mult"])
            ch_e["sigma"] = ch_e["sigma"] * float(cop["n_mult"])

            x_tx_frame = np.zeros((len(z_e), b_dim), dtype=np.float64)
            if d_vis > 0:
                pca_p = cop["pca_p"]
                pr_e = (z_e - pca_p["center"]) @ pca_p["axes"]
                u_e = pr_e * (math.sqrt(float(cop["e_vis"])) / np.maximum(np.linalg.norm(pr_e, axis=1, keepdims=True), 1e-8))
                x_tx_frame[:, vis_coords] = u_e
                yv_e = ch_e["H"][:, vis_coords] * u_e + ch_e["noise"][:, vis_coords]
                zm_e, _ = r021_exp1.reconstruct_visual_latents24(yv_e, ch_e["H"][:, vis_coords], ch_e["sigma"], pca_p, pipe["score24"])
                evm_e = r021_exp1.eval_latent_seq24(zm_e, pipe["sdec24"])
                ell_vis_e = build_prior_free_visual_loglik(evm_e["ll_src"], evm_e["pl_src"], vocab, priors.log_emp_slot_prior, 1.0)
                snrv_e = np.mean((ch_e["H"][:, vis_coords] / ch_e["sigma"][:, None]) ** 2, axis=1)
                sige_e = np.clip(1.0 / np.sqrt(np.maximum(snrv_e * (float(d_vis) / 24.0), 0.14)), 0.35, 1.35)
            else:
                zm_e = np.zeros_like(z_e)
                sige_e = np.ones(len(z_e), dtype=np.float64)
                ell_vis_e = np.zeros((len(z_e), vocab.N), dtype=np.float64)

            if d_prot > 0:
                mkey = str(cop["mkey"])
                _, str_map = static_maps_s34[mkey]
                C_tx = pipe["C_tx_dict"][mkey]  # type: ignore[index]
                m_e = str_map[tx_ml_idx].astype(np.int32)
                scb = cop["cb_pm1"] * math.sqrt(float(cop["e_prot"]) / float(d_prot))
                x_tx_frame[:, prot_coords] = scb[m_e]
                yp_e = ch_e["H"][:, prot_coords] * scb[m_e] + ch_e["noise"][:, prot_coords]
                lch_e = -np.sum((yp_e[:, None, :] - ch_e["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (
                    2.0 * (ch_e["sigma"][:, None] ** 2)
                )
                lch_e -= np.max(lch_e, axis=1, keepdims=True)
                ell_prot_e = np.log(np.clip(np.exp(lch_e) @ C_tx.T, 1e-30, None))
                ell_prot_e -= np.max(ell_prot_e, axis=1, keepdims=True)
            else:
                ell_prot_e = np.zeros((len(z_e), vocab.N), dtype=np.float64)

            frame_e = np.sum(x_tx_frame ** 2, axis=1)
            e_err = float(np.max(np.abs(frame_e - float(b_dim))))
            ep_err = float(np.max(np.abs(np.sum(x_tx_frame[:, prot_coords] ** 2, axis=1) - float(cop["e_prot"])))) if d_prot > 0 else 0.0
            ev_err = float(np.max(np.abs(np.sum(x_tx_frame[:, vis_coords] ** 2, axis=1) - float(cop["e_vis"])))) if d_vis > 0 else 0.0
            assert e_err < 1e-11 and ep_err < 1e-11 and ev_err < 1e-11

            gv = float(cop["gamma_vis"])
            ap = float(cop["alpha_prot"])
            ell_tot = gv * ell_vis_e + ap * ell_prot_e
            b_star = float(cop["locked_beta_star"])

            # Verify `beta = 0` on `"full"` equals `"unif"` within-length to machine precision!
            pr_p0 = priors.score_strings(ell_tot, "unif", 0.0, True)
            pr_b0_check = priors.score_strings(ell_tot, "full", 0.0, True)
            assert float(np.max(np.abs(pr_p0 - pr_b0_check))) < 1e-13

            decoder_probs = {
                "P0a_GlobalUniform9900": priors.score_strings(ell_tot, "unif", 0.0, False),
                "P0_UniformWithinLen_Beta0": pr_p0,
                "P1_PosIndependent_Beta1": priors.score_strings(ell_tot, "pos_indep", 1.0, True),
                "P2_Suffix2Only_Beta1": priors.score_strings(ell_tot, "suffix2", 1.0, True),
                "P3_FullReceiptGrammar_Beta1": priors.score_strings(ell_tot, "full", 1.0, True),
                "P4_TemperedGrammar_BetaCal": priors.score_strings(ell_tot, "full", b_star, True),
                "P5_TransplantedSuffix_Beta1": priors.score_strings(ell_tot, "transplant", 1.0, True),
            }
            if d_vis > 0 and d_prot > 0:
                # Observation-matched syndrome-likelihood ablations (`Stage-3 Section 2.6`) under BOTH `beta=1` (`P3`) and `beta*` (`P4`)!
                decoder_probs["Abl_DropSyndrome_VisOnly_P3"] = priors.score_strings(gv * ell_vis_e, "full", 1.0, True)
                decoder_probs["Abl_DropSyndrome_VisOnly_P4"] = priors.score_strings(gv * ell_vis_e, "full", b_star, True)

            out_ops[op_id] = {
                "tx_ml_clean_em_pct": 100.0 * float(np.mean(tx_ml_idx == true_idx_ev)),
                "max_energy_err": e_err,
                "energy_audit": {
                    "n_eval_frames": int(len(x_tx_frame)),
                    "b_dim_symbols": int(b_dim),
                    "d_prot_symbols": int(d_prot),
                    "d_vis_symbols": int(d_vis),
                    "target_E_total": float(b_dim),
                    "target_E_prot": float(cop["e_prot"]),
                    "target_E_vis": float(cop["e_vis"]),
                    "measured_mean_frame_energy": float(np.mean(frame_e)),
                    "max_abs_frame_energy_err": e_err,
                    "max_abs_prot_subframe_energy_err": ep_err,
                    "max_abs_vis_subframe_energy_err": ev_err,
                },
                "ell_tot": ell_tot,
                "zm_e": zm_e,
                "sige_e": sige_e,
                "decoder_probs": decoder_probs,
                "decoder_preds": {dk: dv.argmax(axis=1).astype(np.int32) for dk, dv in decoder_probs.items()},
            }
        return out_ops

    ev_scr = eval_pipeline_on_dev_eval(pipe_scr, ev_pool["scrubbed_rgb32x64"], SEED_EXP2)
    ev_nat = eval_pipeline_on_dev_eval(pipe_nat, ev_pool["native_rgb32x64"], SEED_EXP2)  # IDENTICAL channel seed `SEED_EXP2`!
    # Test-only cross-scrubbing check (`Native`-trained pipeline evaluated on `FullyScrubbed` images!)
    ev_nat_on_scr = eval_pipeline_on_dev_eval(pipe_nat, ev_pool["scrubbed_rgb32x64"], SEED_EXP2)
    frozen_ds057_transfer = evaluate_frozen_ds057_transfer_on_sroie(
        tr_pool, ca_pool, ev_pool, vocab, priors, r001_reader, static_maps_s34, cb_16_256, locked_beta_scr
    )

    # Summarize all 7 Prior Decoders + Override / Transplant / Mechanistic `0 < g < beta*h` Checks!
    def summarize_op_decoders(op_res: Dict[str, object]) -> Dict[str, object]:
        preds: Dict[str, np.ndarray] = op_res["decoder_preds"]  # type: ignore[assignment]
        ell_tot: np.ndarray = op_res["ell_tot"]  # type: ignore[assignment]
        d_p0 = preds["P0_UniformWithinLen_Beta0"]
        all_mask = np.ones(len(true_idx_ev), dtype=bool)

        def same_pref_round(d_arr: np.ndarray) -> np.ndarray:
            return (d_arr == vocab.same_prefix_00[true_idx_ev]) | (d_arr == vocab.same_prefix_50[true_idx_ev])

        def same_pref_plac(d_arr: np.ndarray) -> np.ndarray:
            return (d_arr == vocab.same_prefix_37[true_idx_ev]) | (d_arr == vocab.same_prefix_87[true_idx_ev])

        dec_table = {}
        for dk, dp in preds.items():
            corr = (dp == true_idx_ev).astype(np.float64)
            kr_vec = ((d_p0 == true_idx_ev) & same_pref_round(dp)).astype(np.float64)
            rr_vec = (same_pref_round(d_p0) & (dp == true_idx_ev)).astype(np.float64)
            kp_vec = ((d_p0 == true_idx_ev) & same_pref_plac(dp)).astype(np.float64)

            dec_table[dk] = {
                "overall_em_pooled_pct": weighted_paired_boot_diff(corr, all_mask, base_w_pooled, w_pooled, 100.0, "greater"),
                "overall_em_receipt_equal_pct": weighted_paired_boot_diff(corr, all_mask, base_w_rec_eq, w_rec_eq, 100.0, "greater"),
                "overall_em_single_per_receipt_pct": weighted_paired_boot_diff(corr, all_mask, base_w_single, w_single, 100.0, "greater"),
                "round_R2_em_pct": float(100.0 * np.mean(corr[ev_is_round])),
                "nonround_elig_em_pct": float(100.0 * np.mean(corr[ev_is_elig])),
                "seen_price_em_pct": float(100.0 * np.mean(corr[ev_is_seen])),
                "unseen_price_em_pct": float(100.0 * np.mean(corr[~ev_is_seen])),
                "L4_only_em_pct": float(100.0 * np.mean(corr[ev_is_l4])),
                "K_round_override_elig_pct": float(100.0 * np.mean(kr_vec[ev_is_elig])),
                "R_round_reverse_rescue_elig_pct": float(100.0 * np.mean(rr_vec[ev_is_elig])),
                "K_round_net_override_elig_pct": float(100.0 * np.mean((kr_vec - rr_vec)[ev_is_elig])),
                "K_placebo_override_elig_pct": float(100.0 * np.mean(kp_vec[ev_is_elig])),
            }

        # Mechanistic inequality audit `0 < g < h` (`Stage-3 Section 2.3`) on eligible items under `P3 (beta=1)`!
        lp_full = priors.log_priors_cond_L["full"]
        pw_ineq_holds = 0
        pw_and_global_override = 0
        d_p3 = preds["P3_FullReceiptGrammar_Beta1"]
        for ii in np.flatnonzero(ev_is_elig).tolist():
            ti = int(true_idx_ev[ii])
            # Stronger of the two same-prefix round competitors `{p00, p50}`:
            r00, r50 = int(vocab.same_prefix_00[ti]), int(vocab.same_prefix_50[ti])
            bi = r00 if (ell_tot[ii, r00] + lp_full[r00]) >= (ell_tot[ii, r50] + lp_full[r50]) else r50
            g_val = float(ell_tot[ii, ti] - ell_tot[ii, bi])
            h_val = float(lp_full[bi] - lp_full[ti])
            if 0.0 < g_val < h_val:
                pw_ineq_holds += 1
                if int(d_p0[ii]) == ti and int(d_p3[ii]) in (r00, r50):
                    pw_and_global_override += 1

        return {
            "tx_ml_clean_em_pct": op_res["tx_ml_clean_em_pct"],
            "energy_audit": op_res["energy_audit"],
            "decoders": dec_table,
            "mechanistic_pairwise_0_lt_g_lt_h_check": {
                "n_eligible_items": int(np.sum(ev_is_elig)),
                "n_pairwise_reversal_window_0_lt_g_lt_h": pw_ineq_holds,
                "n_global_9900_argmax_same_prefix_round_overrides": pw_and_global_override,
            },
        }

    scrub_ops_summary = {op_k: summarize_op_decoders(op_v) for op_k, op_v in ev_scr.items()}
    nat_c1_summary = summarize_op_decoders(ev_nat["B24_C3_16p8__C1_Primary"])
    nat_on_scr_c1_summary = summarize_op_decoders(ev_nat_on_scr["B24_C3_16p8__C1_Primary"])

    # Compute Paired Bootstrap Contrasts for `H2a`, `H2b`, and `H2c` (Codebook + Rendering + 3-Reader `Plate_AURC`)!
    def compute_conflict_and_transplant_contrasts(op_res: Dict[str, object]) -> Dict[str, object]:
        preds: Dict[str, np.ndarray] = op_res["decoder_preds"]  # type: ignore[assignment]
        d0 = preds["P0_UniformWithinLen_Beta0"]
        d3 = preds["P3_FullReceiptGrammar_Beta1"]
        d4 = preds["P4_TemperedGrammar_BetaCal"]
        d2 = preds["P2_Suffix2Only_Beta1"]
        d5 = preds["P5_TransplantedSuffix_Beta1"]

        def sp_r(d_a: np.ndarray) -> np.ndarray:
            return (d_a == vocab.same_prefix_00[true_idx_ev]) | (d_a == vocab.same_prefix_50[true_idx_ev])

        def sp_p(d_a: np.ndarray) -> np.ndarray:
            return (d_a == vocab.same_prefix_37[true_idx_ev]) | (d_a == vocab.same_prefix_87[true_idx_ev])

        kr3 = ((d0 == true_idx_ev) & sp_r(d3)).astype(np.float64)
        rr3 = (sp_r(d0) & (d3 == true_idx_ev)).astype(np.float64)
        net_kr3 = kr3 - rr3

        kr5 = ((d0 == true_idx_ev) & sp_r(d5)).astype(np.float64)
        kp3 = ((d0 == true_idx_ev) & sp_p(d3)).astype(np.float64)
        kp5 = ((d0 == true_idx_ev) & sp_p(d5)).astype(np.float64)
        mig_vec = (kp5 - kp3) + (kr3 - kr5)

        all_m = np.ones(len(true_idx_ev), dtype=bool)
        c3 = (d3 == true_idx_ev).astype(np.float64)
        c4 = (d4 == true_idx_ev).astype(np.float64)
        c2 = (d2 == true_idx_ev).astype(np.float64)
        c0 = (d0 == true_idx_ev).astype(np.float64)

        out_c: Dict[str, object] = {
            "net_round_override_P3_vs_P0_elig_pooled": weighted_paired_boot_diff(net_kr3, ev_is_elig, base_w_pooled, w_pooled, 100.0, "greater"),
            "net_round_override_P3_vs_P0_elig_single_per_rec": weighted_paired_boot_diff(net_kr3, ev_is_elig, base_w_single, w_single, 100.0, "greater"),
            "placebo_override_shift_P5_minus_P3_elig_pooled": weighted_paired_boot_diff(kp5 - kp3, ev_is_elig, base_w_pooled, w_pooled, 100.0, "greater"),
            "round_override_drop_P3_minus_P5_elig_pooled": weighted_paired_boot_diff(kr3 - kr5, ev_is_elig, base_w_pooled, w_pooled, 100.0, "greater"),
            "directional_transplant_migration_elig_pooled": weighted_paired_boot_diff(mig_vec, ev_is_elig, base_w_pooled, w_pooled, 100.0, "greater"),
            "directional_transplant_migration_elig_rec_equal": weighted_paired_boot_diff(mig_vec, ev_is_elig, base_w_rec_eq, w_rec_eq, 100.0, "greater"),
            "directional_transplant_migration_elig_single_per_rec": weighted_paired_boot_diff(mig_vec, ev_is_elig, base_w_single, w_single, 100.0, "greater"),
            "directional_transplant_migration_L4_only_elig": weighted_paired_boot_diff(mig_vec, ev_is_elig & ev_is_l4, base_w_pooled, w_pooled, 100.0, "greater"),
            "round_acc_gain_P3_minus_P0_pooled": weighted_paired_boot_diff(c3 - c0, ev_is_round, base_w_pooled, w_pooled, 100.0, "greater"),
            "nonround_acc_change_P3_minus_P0_pooled": weighted_paired_boot_diff(c3 - c0, ev_is_elig, base_w_pooled, w_pooled, 100.0, "two-sided"),
            "overall_P3_minus_P4_Tempered_pooled": weighted_paired_boot_diff(c3 - c4, all_m, base_w_pooled, w_pooled, 100.0, "greater"),
            "overall_P3_minus_P2_Suffix2Only_pooled": weighted_paired_boot_diff(c3 - c2, all_m, base_w_pooled, w_pooled, 100.0, "greater"),
            "overall_P4_Tempered_minus_P0_pooled": weighted_paired_boot_diff(c4 - c0, all_m, base_w_pooled, w_pooled, 100.0, "greater"),
            "nonround_P4_Tempered_minus_P3_pooled": weighted_paired_boot_diff(c4 - c3, ev_is_elig, base_w_pooled, w_pooled, 100.0, "greater"),
        }
        if "Abl_DropSyndrome_VisOnly_P3" in preds and "Abl_DropSyndrome_VisOnly_P4" in preds:
            kr4 = ((d0 == true_idx_ev) & sp_r(d4)).astype(np.float64)
            kr_dp3 = ((d0 == true_idx_ev) & sp_r(preds["Abl_DropSyndrome_VisOnly_P3"])).astype(np.float64)
            kr_dp4 = ((d0 == true_idx_ev) & sp_r(preds["Abl_DropSyndrome_VisOnly_P4"])).astype(np.float64)
            out_c["syndrome_round_override_reduction_DropP3_minus_C3P3_elig_pooled"] = weighted_paired_boot_diff(
                kr_dp3 - kr3, ev_is_elig, base_w_pooled, w_pooled, 100.0, "greater"
            )
            out_c["syndrome_round_override_reduction_DropP4_minus_C3P4_elig_pooled"] = weighted_paired_boot_diff(
                kr_dp4 - kr4, ev_is_elig, base_w_pooled, w_pooled, 100.0, "greater"
            )
        return out_c

    c1_scr_contrasts = compute_conflict_and_transplant_contrasts(ev_scr["B24_C3_16p8__C1_Primary"])
    c1_hi_scr_contrasts = compute_conflict_and_transplant_contrasts(ev_scr["B24_C3_16p8__C1_HighSNR"])
    c1_nat_contrasts = compute_conflict_and_transplant_contrasts(ev_nat["B24_C3_16p8__C1_Primary"])
    formatting_retention_pct = (
        100.0
        * float(c1_scr_contrasts["directional_transplant_migration_elig_pooled"]["est"])  # type: ignore[index]
        / max(float(c1_nat_contrasts["directional_transplant_migration_elig_pooled"]["est"]), 1e-6)  # type: ignore[index]
    )

    # Render `32x64` Receipt Pixels on `FullyScrubbed B24_C3_16p8__C1_Primary` & Seal `0o400` for Process-Isolated Blind Judge!
    c1_op_ev = ev_scr["B24_C3_16p8__C1_Primary"]
    probs_p4_ev: np.ndarray = c1_op_ev["decoder_probs"]["P4_TemperedGrammar_BetaCal"]  # type: ignore[index]
    dec_p4_ev: np.ndarray = c1_op_ev["decoder_preds"]["P4_TemperedGrammar_BetaCal"]  # type: ignore[index]
    probs_p3_ev: np.ndarray = c1_op_ev["decoder_probs"]["P3_FullReceiptGrammar_Beta1"]  # type: ignore[index]
    dec_p3_ev: np.ndarray = c1_op_ev["decoder_preds"]["P3_FullReceiptGrammar_Beta1"]  # type: ignore[index]

    probs11100_ev = np.zeros((len(ev_strs), vocab11100.N), dtype=np.float64)
    probs11100_ev[:, map_9900_to_11100] = probs_p4_ev
    cond47_ev = r021_exp1.string_posteriors_to_cond47(probs11100_ev, vocab11100)
    z_den_ev = r021_exp1.sample_score24(
        pipe_scr["score24"], c1_op_ev["zm_e"], np.ones((len(ev_strs), 24)), c1_op_ev["sige_e"], cond47_ev, 1.0, c1_op_ev["zm_e"]
    )
    q_len_p4_ev = probs_p4_ev @ vocab.I_len3
    M_soft_p4_ev = (probs_p4_ev @ vocab.I_pad4).reshape(len(ev_strs), 4, 11)

    def idx_to_hard_inputs(d_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, ...]]]:
        Mh = np.zeros((len(d_idx), 4, 11), dtype=np.float32)
        qlh = np.zeros((len(d_idx), 3), dtype=np.float32)
        tups = []
        for ii, di in enumerate(d_idx.tolist()):
            ds = vocab.tuples[int(di)]
            tups.append(ds)
            qlh[ii, len(ds) - 2] = 1.0
            for jj in range(4):
                Mh[ii, jj, ds[jj] if jj < len(ds) else 10] = 1.0
        return Mh, qlh, tups

    M_hard_p4, ql_hard_p4, tups_p4 = idx_to_hard_inputs(dec_p4_ev)
    M_hard_p3, ql_hard_p3, _ = idx_to_hard_inputs(dec_p3_ev)

    r024_exp1_mod = rb["r024_exp1_mod"]
    tmpl10_t = rb["r_glyph_hard"].templates10.clone()
    recon_exp2 = {
        "CLEAN_SCRUBBED_ANCHOR": ev_pool["scrubbed_rgb32x64"],
        "NoGlyph_Hard_P4": render_sroie_u8(rb["r_noglyph_hard"], z_den_ev, M_hard_p4, ql_hard_p4),
        "Glyph_Soft_P4": render_sroie_u8(rb["r_glyph_soft"], z_den_ev, M_soft_p4_ev, q_len_p4_ev),
        "Glyph_Hard_P4": render_sroie_u8(rb["r_glyph_hard"], z_den_ev, M_hard_p4, ql_hard_p4),
        "Glyph_Hard_P3": render_sroie_u8(rb["r_glyph_hard"], z_den_ev, M_hard_p3, ql_hard_p3),
        "DirectTypesetter_AP_P4": r024_exp1_mod.render_direct_template_typesetter_u8(
            z_den_ev, tups_p4, rb["layout_net"], tmpl10_t, rb["palette_ridge"], False
        ),
    }

    recon_npz_p = RAW_OUT_DIR / "reconstructed_rgb_exp2_dev_eval.npz"
    judge_out_p = RAW_OUT_DIR / "isolated_sroie_blind_scores_dev_eval.json"
    if recon_npz_p.exists():
        os.chmod(recon_npz_p, 0o600)
        recon_npz_p.unlink()
    np.savez_compressed(recon_npz_p, **recon_exp2)
    os.chmod(recon_npz_p, 0o400)
    assert stat.S_IMODE(recon_npz_p.stat().st_mode) == 0o400
    recon_sha = r021_exp1.sha256_file(recon_npz_p)

    subprocess.run(
        [
            sys.executable,
            "-B",
            str(R024_SCRIPTS / "isolated_sroie_blind_judge.py"),
            "--mode",
            "score_npz",
            "--recon_npz",
            str(recon_npz_p),
            "--view",
            "scrubbed",
            "--out_json",
            str(judge_out_p),
        ],
        check=True,
    )
    judge_scores = json.loads(judge_out_p.read_text(encoding="utf-8"))

    # Evaluate Rendering Arms & 3-Reader Expected-Tie-Block `Plate_AURC_[0.4, 1.0]` on `Glyph_Hard_P4`!
    _, fg_ev_t = r023_exp1.extract_self_supervised_ink_moments(
        torch.from_numpy(ev_pool["scrubbed_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    )
    fg_ev_np = fg_ev_t.permute(0, 2, 3, 1).numpy()

    render_summary = {}
    blind_em_vecs: Dict[str, np.ndarray] = {}
    for rk_name, u8_r in recon_exp2.items():
        j_preds = judge_scores["keys"][rk_name]["pred_strings"]
        ref_d = dec_p3_ev if rk_name == "Glyph_Hard_P3" else dec_p4_ev
        ref_strs = [vocab.strings[int(i)] for i in ref_d.tolist()]
        rt_vec = np.array([float(j_preds[i] == ev_strs[i]) for i in range(len(ev_strs))], dtype=np.float64)
        rd_vec = np.array([float(j_preds[i] == ref_strs[i]) for i in range(len(ev_strs))], dtype=np.float64)
        dt_vec = np.array([float(ref_strs[i] == ev_strs[i]) for i in range(len(ev_strs))], dtype=np.float64)
        blind_em_vecs[rk_name] = rt_vec
        ps_all, ps_fg = r023_exp1.compute_psnr_and_fg_psnr(u8_r, ev_pool["scrubbed_rgb32x64"], fg_ev_np)
        render_summary[rk_name] = {
            "blind_pixel_em_pooled": weighted_paired_boot_diff(rt_vec, np.ones_like(ev_is_elig), base_w_pooled, w_pooled, 100.0, "greater"),
            "blind_pixel_em_single_per_rec": weighted_paired_boot_diff(rt_vec, np.ones_like(ev_is_elig), base_w_single, w_single, 100.0, "greater"),
            "W_c_correct_repro_pct": 100.0 * float(np.sum(rd_vec * dt_vec) / max(np.sum(dt_vec), 1.0)),
            "W_w_wrong_copy_pct": 100.0 * float(np.sum(rd_vec * (1.0 - dt_vec)) / max(np.sum(1.0 - dt_vec), 1.0)),
            "H_copy_unconditional_pct": 100.0 * float(np.mean(rd_vec * (1.0 - dt_vec))),
            "psnr_db": float(np.mean(ps_all)),
            "fg_psnr_db": float(np.mean(ps_fg)),
        }

    # 3-Reader Selective Risk on Fixed `Glyph_Hard_P4` Pixels (+ Scorer-Judge Error Agreement Audit!)
    err_gh_p4 = 1.0 - blind_em_vecs["Glyph_Hard_P4"]
    p_ocr_gh_p4 = ocr_scorer_probs_9900(recon_exp2["Glyph_Hard_P4"], t_len_ocr, t_dig_ocr)
    ocr_top_idx = np.argmax(p_ocr_gh_p4, axis=1)
    s_disc_ev = np.clip(probs_p4_ev[np.arange(len(ev_strs)), dec_p4_ev], 1e-12, 1.0)
    part_s = np.partition(probs_p4_ev, -2, axis=1)
    s_margin_ev = np.clip(part_s[:, -1] - part_s[:, -2], 0.0, 1.0)
    s_ocr_ev = np.clip(p_ocr_gh_p4[np.arange(len(ev_strs)), ocr_top_idx], 1e-12, 1.0)
    p_ocr_dec_ev = np.clip(p_ocr_gh_p4[np.arange(len(ev_strs)), dec_p4_ev], 1e-12, 1.0)
    s_agree_ev = 0.5 * (ocr_top_idx == dec_p4_ev).astype(np.float64) + 0.5 * s_disc_ev
    s_copy_ev = s_disc_ev * p_ocr_dec_ev
    s_joint_ev = np.exp(best_alpha_joint * np.log(s_disc_ev) + (1.0 - best_alpha_joint) * np.log(s_ocr_ev))

    # Scorer-Judge conditional error agreement (`Stage-3 Section 3.1`)
    ocr_err_01 = np.array([float(vocab.strings[int(ocr_top_idx[i])] != ev_strs[i]) for i in range(len(ev_strs))], dtype=np.float64)
    dt_p4_mask = dec_p4_ev == true_idx_ev
    scorer_judge_agreement = {
        "overall_error_agreement_pct": 100.0 * float(np.mean(ocr_err_01 == err_gh_p4)),
        "given_D_eq_T_both_correct_pct": 100.0 * float(np.mean((ocr_err_01[dt_p4_mask] == 0) & (err_gh_p4[dt_p4_mask] == 0))),
        "given_D_eq_T_error_agreement_pct": 100.0 * float(np.mean(ocr_err_01[dt_p4_mask] == err_gh_p4[dt_p4_mask])),
        "given_D_ne_T_both_err_pct": 100.0 * float(np.mean((ocr_err_01[~dt_p4_mask] == 1) & (err_gh_p4[~dt_p4_mask] == 1))),
    }

    score_map_exp2 = {
        "S_random": np.full(len(ev_strs), 0.5, dtype=np.float64),
        "S_plate_disc": s_disc_ev,
        "S_plate_margin": s_margin_ev,
        "S_plate_ocr": s_ocr_ev,
        "S_agree": s_agree_ev,
        "S_copy_ParamFree": s_copy_ev,
        "S_plate_joint": s_joint_ev,
        "S_plate_disc_cubed_NegCtrl": np.power(s_disc_ev, 3.0),
    }
    aurc_exp2_pooled: Dict[str, Dict[str, object]] = {}
    aurc_exp2_single: Dict[str, Dict[str, object]] = {}
    boot_aurc_p: Dict[str, np.ndarray] = {}
    boot_aurc_s: Dict[str, np.ndarray] = {}
    for sk_name, sv in score_map_exp2.items():
        rp, bp = cluster_boot_aurc_exact(err_gh_p4, sv, c_draws_20k, items_by_c, None)
        rs, bs = cluster_boot_aurc_exact(err_gh_p4, sv, c_draws_20k, items_by_c, ev_pool["is_single_per_receipt"])
        aurc_exp2_pooled[sk_name] = rp
        aurc_exp2_single[sk_name] = rs
        boot_aurc_p[sk_name] = bp
        boot_aurc_s[sk_name] = bs

    assert abs(aurc_exp2_pooled["S_plate_disc"]["aurc_0p4_1p0_pct"] - aurc_exp2_pooled["S_plate_disc_cubed_NegCtrl"]["aurc_0p4_1p0_pct"]) == 0.0  # type: ignore[operator]

    def aurc_diff_summary(b1: np.ndarray, b0: np.ndarray, p1: float, p0: float) -> Dict[str, object]:
        bd = b1 - b0
        lo, hi = np.quantile(bd, [0.025, 0.975])
        pv = float((np.sum(bd >= 0.0) + 1.0) / (len(bd) + 1.0))
        return {"delta_aurc_pp": p1 - p0, "ci95": [float(lo), float(hi)], "p_boot": pv}

    joint_vs_ocr_p = aurc_diff_summary(
        boot_aurc_p["S_plate_joint"], boot_aurc_p["S_plate_ocr"],
        float(aurc_exp2_pooled["S_plate_joint"]["aurc_0p4_1p0_pct"]), float(aurc_exp2_pooled["S_plate_ocr"]["aurc_0p4_1p0_pct"]),  # type: ignore[arg-type]
    )
    joint_vs_ocr_s = aurc_diff_summary(
        boot_aurc_s["S_plate_joint"], boot_aurc_s["S_plate_ocr"],
        float(aurc_exp2_single["S_plate_joint"]["aurc_0p4_1p0_pct"]), float(aurc_exp2_single["S_plate_ocr"]["aurc_0p4_1p0_pct"]),  # type: ignore[arg-type]
    )
    scopy_vs_ocr_p = aurc_diff_summary(
        boot_aurc_p["S_copy_ParamFree"], boot_aurc_p["S_plate_ocr"],
        float(aurc_exp2_pooled["S_copy_ParamFree"]["aurc_0p4_1p0_pct"]), float(aurc_exp2_pooled["S_plate_ocr"]["aurc_0p4_1p0_pct"]),  # type: ignore[arg-type]
    )
    joint_vs_disc_p = aurc_diff_summary(
        boot_aurc_p["S_plate_joint"], boot_aurc_p["S_plate_disc"],
        float(aurc_exp2_pooled["S_plate_joint"]["aurc_0p4_1p0_pct"]), float(aurc_exp2_pooled["S_plate_disc"]["aurc_0p4_1p0_pct"]),  # type: ignore[arg-type]
    )
    joint_vs_scopy_p = aurc_diff_summary(
        boot_aurc_p["S_plate_joint"], boot_aurc_p["S_copy_ParamFree"],
        float(aurc_exp2_pooled["S_plate_joint"]["aurc_0p4_1p0_pct"]), float(aurc_exp2_pooled["S_copy_ParamFree"]["aurc_0p4_1p0_pct"]),  # type: ignore[arg-type]
    )

    # Codebook & Rendering Contrasts for `H2c_R024` on `FullyScrubbed B=24 C1_Primary`
    all_m = np.ones(len(true_idx_ev), dtype=bool)
    c3_p4_corr = (ev_scr["B24_C3_16p8__C1_Primary"]["decoder_preds"]["P4_TemperedGrammar_BetaCal"] == true_idx_ev).astype(np.float64)  # type: ignore[index]
    w4b_p4_corr = (ev_scr["B24_W4b_8p16__C1_Primary"]["decoder_preds"]["P4_TemperedGrammar_BetaCal"] == true_idx_ev).astype(np.float64)  # type: ignore[index]
    w0_p4_corr = (ev_scr["B24_W0_0p24__C1_Primary"]["decoder_preds"]["P4_TemperedGrammar_BetaCal"] == true_idx_ev).astype(np.float64)  # type: ignore[index]

    c3_vs_w4b_p = weighted_paired_boot_diff(c3_p4_corr - w4b_p4_corr, all_m, base_w_pooled, w_pooled, 100.0, "greater")
    c3_vs_w4b_s = weighted_paired_boot_diff(c3_p4_corr - w4b_p4_corr, all_m, base_w_single, w_single, 100.0, "greater")
    c3_vs_w0_p = weighted_paired_boot_diff(c3_p4_corr - w0_p4_corr, all_m, base_w_pooled, w_pooled, 100.0, "greater")
    glyph_vs_noglyph_p = weighted_paired_boot_diff(
        blind_em_vecs["Glyph_Hard_P4"] - blind_em_vecs["NoGlyph_Hard_P4"], all_m, base_w_pooled, w_pooled, 100.0, "greater"
    )
    glyph_vs_noglyph_s = weighted_paired_boot_diff(
        blind_em_vecs["Glyph_Hard_P4"] - blind_em_vecs["NoGlyph_Hard_P4"], all_m, base_w_single, w_single, 100.0, "greater"
    )
    glyph_vs_soft_p = weighted_paired_boot_diff(
        blind_em_vecs["Glyph_Hard_P4"] - blind_em_vecs["Glyph_Soft_P4"], all_m, base_w_pooled, w_pooled, 100.0, "greater"
    )
    glyph_vs_ap_p = weighted_paired_boot_diff(
        blind_em_vecs["Glyph_Hard_P4"] - blind_em_vecs["DirectTypesetter_AP_P4"], all_m, base_w_pooled, w_pooled, 100.0, "two-sided"
    )

    # Evaluate Pre-Registered `H2a_R024` (conjunction across BOTH `FullyScrubbed` AND `Native` per PREREGISTRATION_zh.md:96!),
    # `H2b_R024`, and `H2c_R024` with Holm step-down FWER adjustment
    p_h2a = max(
        float(c1_scr_contrasts["net_round_override_P3_vs_P0_elig_pooled"]["p_boot"]),  # type: ignore[index]
        float(c1_scr_contrasts["directional_transplant_migration_elig_pooled"]["p_boot"]),  # type: ignore[index]
        float(c1_nat_contrasts["net_round_override_P3_vs_P0_elig_pooled"]["p_boot"]),  # type: ignore[index]
        float(c1_nat_contrasts["directional_transplant_migration_elig_pooled"]["p_boot"]),  # type: ignore[index]
    )
    p_h2b = max(
        float(c1_scr_contrasts["overall_P3_minus_P4_Tempered_pooled"]["p_boot"]),  # type: ignore[index]
        float(c1_scr_contrasts["overall_P3_minus_P2_Suffix2Only_pooled"]["p_boot"]),  # type: ignore[index]
    )
    p_h2c = max(
        float(c3_vs_w4b_p["p_boot"]),  # type: ignore[arg-type]
        float(c3_vs_w0_p["p_boot"]),  # type: ignore[arg-type]
        float(glyph_vs_noglyph_p["p_boot"]),  # type: ignore[arg-type]
        float(joint_vs_ocr_p["p_boot"]),  # type: ignore[arg-type]
    )
    holm_exp2 = holm_step_down_adjust({"H2a_R024": p_h2a, "H2b_R024": p_h2b, "H2c_R024": p_h2c}, alpha=0.05)

    h2a_pass = bool(
        holm_exp2["H2a_R024"]["holm_significant_at_0p05"]
        and float(c1_scr_contrasts["net_round_override_P3_vs_P0_elig_pooled"]["ci95"][0]) > 1.00  # type: ignore[index]
        and float(c1_scr_contrasts["directional_transplant_migration_elig_pooled"]["ci95"][0]) > 1.00  # type: ignore[index]
        and float(c1_nat_contrasts["net_round_override_P3_vs_P0_elig_pooled"]["ci95"][0]) > 1.00  # type: ignore[index]
        and float(c1_nat_contrasts["directional_transplant_migration_elig_pooled"]["ci95"][0]) > 1.00  # type: ignore[index]
        and formatting_retention_pct >= 75.0
    )
    h2b_pass = bool(
        holm_exp2["H2b_R024"]["holm_significant_at_0p05"]
        and float(c1_scr_contrasts["overall_P3_minus_P4_Tempered_pooled"]["est"]) >= 1.00  # type: ignore[index]
        and float(c1_scr_contrasts["overall_P3_minus_P2_Suffix2Only_pooled"]["est"]) >= 1.00  # type: ignore[index]
    )
    h2c_pass = bool(
        holm_exp2["H2c_R024"]["holm_significant_at_0p05"]
        and float(c3_vs_w4b_p["ci95"][0]) > 1.00  # type: ignore[index]
        and float(c3_vs_w0_p["ci95"][0]) > 1.00  # type: ignore[index]
        and float(glyph_vs_noglyph_p["ci95"][0]) > 1.00  # type: ignore[index]
        and float(joint_vs_ocr_p["ci95"][1]) < 0.0  # type: ignore[index]
        and float(joint_vs_ocr_s["ci95"][1]) < 0.0  # type: ignore[index]
    )

    # Export public machine-recomputable CSV ledgers (`< 1.5 MB`, `0` private paths)
    def write_csv(path: Path, rows: List[Dict[str, object]], fmt: str = ".14g") -> None:
        fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            for r in rows:
                w.writerow({k: (format(float(v), fmt) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    item_ledger_rows = []
    preds_c1 = c1_op_ev["decoder_preds"]  # type: ignore[assignment]
    preds_nat_c1 = ev_nat["B24_C3_16p8__C1_Primary"]["decoder_preds"]  # type: ignore[index]
    j_clean = judge_scores["keys"]["CLEAN_SCRUBBED_ANCHOR"]["pred_strings"]
    j_gh_p4 = judge_scores["keys"]["Glyph_Hard_P4"]["pred_strings"]
    j_gh_p3 = judge_scores["keys"]["Glyph_Hard_P3"]["pred_strings"]
    j_ng_p4 = judge_scores["keys"]["NoGlyph_Hard_P4"]["pred_strings"]
    j_gs_p4 = judge_scores["keys"]["Glyph_Soft_P4"]["pred_strings"]
    j_ap_p4 = judge_scores["keys"]["DirectTypesetter_AP_P4"]["pred_strings"]
    for i in range(len(ev_strs)):
        row_it: Dict[str, object] = {
            "eval_item_idx": i,
            "merchant_cluster_id": int(ev_pool["merchant_cluster_id"][i]),
            "local_receipt_idx": int(ev_pool["local_receipt_idx"][i]),
            "receipt_sha12": str(ev_pool["receipt_sha16"][i])[:12],
            "is_single_per_receipt": int(ev_pool["is_single_per_receipt"][i]),
            "true_str": ev_strs[i],
            "true_len": len(ev_strs[i]),
            "is_round_R2": int(ev_is_round[i]),
            "is_placebo_P2": int(ev_is_placebo[i]),
            "is_seen_train_price": int(ev_is_seen[i]),
            "pred_P0a": vocab.strings[int(preds_c1["P0a_GlobalUniform9900"][i])],
            "pred_P0": vocab.strings[int(preds_c1["P0_UniformWithinLen_Beta0"][i])],
            "pred_P1": vocab.strings[int(preds_c1["P1_PosIndependent_Beta1"][i])],
            "pred_P2_suf": vocab.strings[int(preds_c1["P2_Suffix2Only_Beta1"][i])],
            "pred_P3_full": vocab.strings[int(preds_c1["P3_FullReceiptGrammar_Beta1"][i])],
            "pred_P4_temp": vocab.strings[int(preds_c1["P4_TemperedGrammar_BetaCal"][i])],
            "pred_P5_trans": vocab.strings[int(preds_c1["P5_TransplantedSuffix_Beta1"][i])],
            "pred_DropSyn_P3": vocab.strings[int(preds_c1["Abl_DropSyndrome_VisOnly_P3"][i])],
            "pred_DropSyn_P4": vocab.strings[int(preds_c1["Abl_DropSyndrome_VisOnly_P4"][i])],
            "pred_W4b_P0": vocab.strings[int(ev_scr["B24_W4b_8p16__C1_Primary"]["decoder_preds"]["P0_UniformWithinLen_Beta0"][i])],  # type: ignore[index]
            "pred_W4b_P4": vocab.strings[int(ev_scr["B24_W4b_8p16__C1_Primary"]["decoder_preds"]["P4_TemperedGrammar_BetaCal"][i])],  # type: ignore[index]
            "pred_W0_P0": vocab.strings[int(ev_scr["B24_W0_0p24__C1_Primary"]["decoder_preds"]["P0_UniformWithinLen_Beta0"][i])],  # type: ignore[index]
            "pred_W0_P4": vocab.strings[int(ev_scr["B24_W0_0p24__C1_Primary"]["decoder_preds"]["P4_TemperedGrammar_BetaCal"][i])],  # type: ignore[index]
            "judge_CLEAN_ANCHOR": j_clean[i],
            "judge_GlyphHard_P4": j_gh_p4[i],
            "judge_GlyphHard_P3": j_gh_p3[i],
            "judge_NoGlyphHard_P4": j_ng_p4[i],
            "judge_GlyphSoft_P4": j_gs_p4[i],
            "judge_DirectTypesetter_P4": j_ap_p4[i],
            "err_GlyphHard_P4": int(err_gh_p4[i]),
            "s_plate_disc": float(s_disc_ev[i]),
            "s_plate_margin": float(s_margin_ev[i]),
            "s_plate_ocr": float(s_ocr_ev[i]),
            "s_agree": float(s_agree_ev[i]),
            "s_copy_paramfree": float(s_copy_ev[i]),
            "s_plate_joint": float(s_joint_ev[i]),
        }
        for dk_n, dp_n in preds_nat_c1.items():  # type: ignore[attr-defined]
            row_it[f"nat_B24_C3_C1__{dk_n}"] = vocab.strings[int(dp_n[i])]
        for op_k_s, op_v_s in ev_scr.items():
            for dk_s, dp_s in op_v_s["decoder_preds"].items():  # type: ignore[attr-defined]
                row_it[f"scr__{op_k_s}__{dk_s}"] = vocab.strings[int(dp_s[i])]
        item_ledger_rows.append(row_it)
    write_csv(out_dir / "sroie_dev_eval_item_level_ledger.csv", item_ledger_rows, ".12g")

    dec_csv_rows = []
    for op_k, op_sum in scrub_ops_summary.items():
        for dk, dv in op_sum["decoders"].items():  # type: ignore[attr-defined]
            dec_csv_rows.append({
                "view": "FullyScrubbed",
                "operating_point": op_k,
                "decoder": dk,
                "overall_em_pooled_pct": dv["overall_em_pooled_pct"]["est"],
                "overall_em_ci95_lo": dv["overall_em_pooled_pct"]["ci95"][0],
                "overall_em_ci95_hi": dv["overall_em_pooled_pct"]["ci95"][1],
                "overall_em_rec_eq_pct": dv["overall_em_receipt_equal_pct"]["est"],
                "overall_em_single_per_rec_pct": dv["overall_em_single_per_receipt_pct"]["est"],
                "round_R2_em_pct": dv["round_R2_em_pct"],
                "nonround_elig_em_pct": dv["nonround_elig_em_pct"],
                "seen_price_em_pct": dv["seen_price_em_pct"],
                "unseen_price_em_pct": dv["unseen_price_em_pct"],
                "K_round_override_elig_pct": dv["K_round_override_elig_pct"],
                "K_round_net_override_elig_pct": dv["K_round_net_override_elig_pct"],
                "K_placebo_override_elig_pct": dv["K_placebo_override_elig_pct"],
            })
    for dk, dv in nat_c1_summary["decoders"].items():  # type: ignore[attr-defined]
        dec_csv_rows.append({
            "view": "Native",
            "operating_point": "B24_C3_16p8__C1_Primary",
            "decoder": dk,
            "overall_em_pooled_pct": dv["overall_em_pooled_pct"]["est"],
            "overall_em_ci95_lo": dv["overall_em_pooled_pct"]["ci95"][0],
            "overall_em_ci95_hi": dv["overall_em_pooled_pct"]["ci95"][1],
            "overall_em_rec_eq_pct": dv["overall_em_receipt_equal_pct"]["est"],
            "overall_em_single_per_rec_pct": dv["overall_em_single_per_receipt_pct"]["est"],
            "round_R2_em_pct": dv["round_R2_em_pct"],
            "nonround_elig_em_pct": dv["nonround_elig_em_pct"],
            "seen_price_em_pct": dv["seen_price_em_pct"],
            "unseen_price_em_pct": dv["unseen_price_em_pct"],
            "K_round_override_elig_pct": dv["K_round_override_elig_pct"],
            "K_round_net_override_elig_pct": dv["K_round_net_override_elig_pct"],
            "K_placebo_override_elig_pct": dv["K_placebo_override_elig_pct"],
        })
    write_csv(out_dir / "sroie_dev_eval_decoder_matrix.csv", dec_csv_rows, ".14g")

    fw_end = verify_dual_holdout_firewalls()
    elapsed = time.time() - t0
    summary = {
        "round": "R024",
        "experiment_id": "R024-EXP2-SROIE-PRIOR-CONFLICT-TEMPERING-TRANSPLANT-AND-AURC",
        "dataset_id": "DS-058-ICDAR2019-SROIE-DevEval",
        "compute_device": "CPU_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "n_bootstrap_replicates": N_BOOT,
        "holdout_firewalls": {**fw_start, "verified_at_exit": fw_end},
        "strict_pre_eval_lock_verified": True,
        "frame_budget_and_energy_audit": {
            "scrubbed_operating_points": {op_k: op_v["energy_audit"] for op_k, op_v in ev_scr.items()},
            "native_b24_c3_c1_primary": ev_nat["B24_C3_16p8__C1_Primary"]["energy_audit"],
            "frozen_ds057_transfer_b24_c3_c1": frozen_ds057_transfer["energy_audit"],
        },
        "dev_eval_cohort": {
            "n_merchant_clusters": int(len(np.unique(ev_pool["merchant_cluster_id"]))),
            "n_unique_physical_receipts": int(len(np.unique(ev_pool["local_receipt_idx"]))),
            "n_receipt_deduped_amounts": len(ev_strs),
            "n_single_per_receipt_amounts": int(np.sum(ev_pool["is_single_per_receipt"])),
            "n_round_R2_00_50": int(np.sum(ev_is_round)),
            "n_placebo_P2_37_87": int(np.sum(ev_is_placebo)),
            "n_eligible_nonround_nonplacebo": int(np.sum(ev_is_elig)),
            "n_seen_train_prices": int(np.sum(ev_is_seen)),
            "n_unseen_novel_prices": int(np.sum(~ev_is_seen)),
        },
        "codeword_round_vs_nonround_fairness_audit": codeword_fairness,
        "gate_B2_format_shortcut_audit": {
            "dev_cal": gate_b2_cal,
            "dev_eval": gate_b2_ev,
            "native_trained_evaluated_on_scrubbed_c1_primary": nat_on_scr_c1_summary,
            "transplant_migration_formatting_retention_pct": formatting_retention_pct,
        },
        "frozen_ds057_transfer_vs_ds058_domain_training": {
            "frozen_ds057_houseplate_transfer_on_scrubbed_sroie": frozen_ds057_transfer,
            "ds058_domain_trained_on_scrubbed_sroie": {
                "tx_clean_source_em_pct": scrub_ops_summary["B24_C3_16p8__C1_Primary"]["tx_ml_clean_em_pct"],
                "b24_c3_c1_P0_beta0_em_pct": scrub_ops_summary["B24_C3_16p8__C1_Primary"]["decoders"]["P0_UniformWithinLen_Beta0"]["overall_em_pooled_pct"]["est"],  # type: ignore[index]
                "b24_c3_c1_P4_tempered_em_pct": scrub_ops_summary["B24_C3_16p8__C1_Primary"]["decoders"]["P4_TemperedGrammar_BetaCal"]["overall_em_pooled_pct"]["est"],  # type: ignore[index]
            },
        },
        "scrubbed_operating_points": scrub_ops_summary,
        "native_b24_c3_c1_primary": nat_c1_summary,
        "primary_c1_paired_contrasts": {
            "FullyScrubbed": c1_scr_contrasts,
            "FullyScrubbed_C1_HighSNR": c1_hi_scr_contrasts,
            "Native": c1_nat_contrasts,
        },
        "rendering_and_3reader_selective_risk_b24_c3_c1": {
            "sealed_recon_npz_sha256": recon_sha,
            "sealed_recon_mode_octal": oct(stat.S_IMODE(recon_npz_p.stat().st_mode)),
            "rendering_arms": render_summary,
            "rendering_contrasts": {
                "Glyph_Hard_P4_minus_NoGlyph_Hard_P4_pooled": glyph_vs_noglyph_p,
                "Glyph_Hard_P4_minus_NoGlyph_Hard_P4_single_per_rec": glyph_vs_noglyph_s,
                "Glyph_Hard_P4_minus_Glyph_Soft_P4_pooled": glyph_vs_soft_p,
                "Glyph_Hard_P4_minus_DirectTypesetter_AP_P4_pooled": glyph_vs_ap_p,
            },
            "scorer_judge_conditional_error_agreement": scorer_judge_agreement,
            "expected_tieblock_aurc_on_Glyph_Hard_P4_pooled": aurc_exp2_pooled,
            "expected_tieblock_aurc_on_Glyph_Hard_P4_single_per_receipt": aurc_exp2_single,
            "selective_risk_contrasts": {
                "S_plate_joint_minus_S_plate_ocr_pooled": joint_vs_ocr_p,
                "S_plate_joint_minus_S_plate_ocr_single_per_rec": joint_vs_ocr_s,
                "S_copy_ParamFree_minus_S_plate_ocr_pooled": scopy_vs_ocr_p,
                "S_plate_joint_minus_S_plate_disc_pooled": joint_vs_disc_p,
                "S_plate_joint_minus_S_copy_ParamFree_pooled": joint_vs_scopy_p,
            },
        },
        "preregistered_H2_R024_gates": {
            "holm_fwer_0p05_within_exp2": holm_exp2,
            "H2a_economic_prior_conflict_and_transplant_migration_passed": h2a_pass,
            "H2b_full_grammar_beats_tempered_beta_cal_and_suffix2_passed": h2b_pass,
            "H2c_cross_domain_double_gf16_glyph_canvas_and_3reader_aurc_passed": h2c_pass,
            "H2c_codebook_contrasts": {
                "C3_minus_W4b_B24_C1_pooled": c3_vs_w4b_p,
                "C3_minus_W4b_B24_C1_single_per_rec": c3_vs_w4b_s,
                "C3_minus_W0_B24_C1_pooled": c3_vs_w0_p,
            },
        },
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R024-EXP2 COMPLETE] Elapsed={elapsed:.1f}s | H2a={h2a_pass} | H2b={h2b_pass} | H2c={h2c_pass}",
        flush=True,
    )


if __name__ == "__main__":
    main()
