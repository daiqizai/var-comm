#!/usr/bin/env python3
r"""R025-EXP2 (Instance B Specialization Round 6 — Equal-Budget `B_bar <= 24.0000` Billed Noisy-Feedback
Selective Incremental Syndrome `HARQ` vs Zero-Feedback Static Interleaving, Two-Slot Time Diversity,
`GenSemHARQ` Latent Combining, `Chase` Repetition, `4-Bit` Random Hash Assassin, and Posterior `VoI` Triggering
Across `DS-058` [`9,900`], `DS-057` [`11,100`], and `DS-059` [`99,900`]):

Implements 100% of `R025` Stage-3 Blind Adversarial Review (`--effort xhigh`, cleanroom read-only blind review)
controls, physical expenditure invariants, and statistical gates:
  1. Triple `0o400` Holdout Firewall Verification (`os.stat()` ONLY on `DS-057`, `DS-058`, `DS-059` `holdout_locked.npz`)
     at entry & exit (`0` opens/reads) + Strict Phase-A Pre-Evaluation Lock (`dev_cal_selection_lock.json` persisted to
     disk BEFORE any byte of `dev_eval` is read across all 3 datasets!).
  2. Strict Physical Expenditure Accounting (`Gate II-0` — Empirical `B_bar_eval <= 24.0000`, `E_bar_eval <= 24.0000`
     asserted on EVERY static and selective arm!):
       - All zero-feedback static / two-slot controls (`II-0..II-5`) use exact `B = 24.0000` symbols, `E = 24.0000`.
       - All selective `HARQ` arms (`II-7..II-14`, plus `II-12b`) transmit:
           * Slot-1 Base Packet: `B_1 = 19` symbols (`16` interleaved `NR(16,256,d=6)` for `(D(a^1), D(a^2))` at
             `E_p1 = 10.0000` + `3` visual PCA symbols at `E_v1 = 9.0000` -> `E_1 = 19.0000`).
           * Reverse `1-Bit` BPSK Feedback Link: `B_fb = 1` symbol, `E_fb = 1.0000` charged to EVERY item `i = 1..N`,
             corrupted by physical reverse Rayleigh block-fading + AWGN (`sigma_fb = 0.62`, empirical effective flip rate
             `12.00%–13.86%`, full `2x2` confusion matrix recorded; also stressed at `sigma_fb = 0.85` [`18.55%` flip]
             and compared to `0.00%` noiseless feedback diagnostic ceiling).
           * Causal Transmitter Hard Quota Cap `K_max = floor(N * (24 - B_1 - B_fb) / B_inc) = floor(0.50 * N)`:
             TX tracks its own cumulative transmitted increments `C_tx` (including False-NACK transmissions!) and transmits
             Slot-2 `B_inc = 8` symbols (`E_inc = 8.0000`) iff `u_tx_hat == 1` and `C_tx < K_max`.
           * Physically Realizable Receiver Decoding (`0` oracle knowledge of `a_i`):
             When RX sends `u_i = 0` (`ACK`), RX sleeps in Slot 2 (`False-NACK` wastes `8` TX symbols for `0` RX gain);
             when RX sends `u_i = 1` (`NACK`), RX marginalizes Slot-2 observation density over `{a_i = 0 (pure noise),
             a_i = 1 (signal + noise)}` using `dev_cal`-estimated feedback reliability (`False-ACK` gracefully detected
             from noise energy without corrupting Slot-1 posterior!).
  3. Complete 16-Arm Paired Evaluation Across Fast Independent Block Fading (`C1_Fast`) & Slow Quasi-Static Continued-Burst
     Fading (`C1_Slow_H2eqH1` where Slot-2 inherits Slot-1 burst regime `H^(2) = H^(1)`), stratified by `dev_cal`-frozen
     Distance-3 Posterior Collision Mass `M_3(Y_1)` (`Gate II-5`), with `20,000`-draw cluster bootstrap (`H2a..H2c`).
"""

from __future__ import annotations

import collections
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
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
WORKTREE = ROUND_DIR.parents[1]
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
RAW_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R025_exp2"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

DS057_HOLDOUT = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged" / "holdout_locked.npz"
DS058_STAGED = LOCAL_DIR / "datasets" / "ds058_icdar2019_sroie" / "staged"
DS059_STAGED = LOCAL_DIR / "datasets" / "ds059_icdar2019_sroie_l3to5" / "staged"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R021_EXP1_DIR = WORKTREE / "rounds" / "R021" / "exp1_whole_plate_joint_confusion_syndrome"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
R022_SCRIPTS = WORKTREE / "rounds" / "R022" / "scripts"
R023_EXP1_DIR = WORKTREE / "rounds" / "R023" / "exp1_spatial_glyph_canvas_and_teacher_shortcut"
R024_EXP1_DIR = WORKTREE / "rounds" / "R024" / "exp1_posterior_sharpening_and_plate_aurc"
R024_EXP2_DIR = WORKTREE / "rounds" / "R024" / "exp2_sroie_prior_conflict_and_transfer"
R025_SCRIPTS = ROUND_DIR / "scripts"

for _p in (R025_SCRIPTS, R022_SCRIPTS, R021_SCRIPTS, R001_DIR):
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
from verify_r025_theory_and_algebraic_voi import (  # noqa: E402
    GF16_MUL,
    eval_gf16_rs_syndromes,
    seeded_balanced_4bit_hash,
)

r021_exp1 = _load_module_by_path("r021_exp1_mod", R021_EXP1_DIR / "run_exp1.py")
r023_exp1 = _load_module_by_path("r023_exp1_mod", R023_EXP1_DIR / "run_exp1.py")
r024_exp1 = _load_module_by_path("r024_exp1_mod", R024_EXP1_DIR / "run_exp1.py")
r024_exp2 = _load_module_by_path("r024_exp2_mod", R024_EXP2_DIR / "run_exp2.py")

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_EXP2_BASE = 2026123210
SEED_BOOT_20K = 2026123295
N_BOOT = 20000

B_BUDGET_CAP = 24.0
B1_SYMBOLS = 19
B_FB_SYMBOLS = 1
B_INC_SYMBOLS = 8
E_PROT1 = 10.0
E_VIS1 = 9.0
E_FB = 1.0
E_INC = 8.0
TARGET_INTENDED_RHO = 0.455  # Leaves safety headroom for False-NACKs inside causal hard cap K_max = floor(0.50*N)!


def verify_triple_holdout_firewalls() -> Dict[str, str]:
    out = {}
    for k, hp in (
        ("ds057_holdout_mode", DS057_HOLDOUT),
        ("ds058_holdout_mode", DS058_STAGED / "holdout_locked.npz"),
        ("ds059_holdout_mode", DS059_STAGED / "holdout_locked.npz"),
    ):
        mode = stat.S_IMODE(hp.stat().st_mode)
        if mode != 0o400:
            raise PermissionError(f"Holdout firewall violation on {k}: observed {oct(mode)}")
        out[k] = oct(mode)
    return out


# ---------------------------------------------------------------------------
# 1. Unified Multi-Length String Vocabulary, Syndromes, Hashes & Priors
# ---------------------------------------------------------------------------
class MultiDigitVocabSpec:
    """Unified exact vocabulary & algebraic mapping over:
      - `DS058_SROIE_L3to4_9900`: `L in (3, 4)`, no leading zero, `pad_len = 4`, `N = 9,900`
      - `DS057_SVHN_L2to4_11100`: `L in (2, 3, 4)`, leading zero allowed (`SVHN`), `pad_len = 4`, `N = 11,100`
      - `DS059_SROIE_L3to5_99900`: `L in (3, 4, 5)`, no leading zero, `pad_len = 5`, `N = 99,900`
    """

    def __init__(self, tag_name: str, lengths: Tuple[int, ...], pad_len: int, no_leading_zero: bool) -> None:
        self.tag_name = tag_name
        self.lengths = lengths
        self.min_L = min(lengths)
        self.n_len_classes = len(lengths)
        self.pad_len = pad_len
        self.no_leading_zero = no_leading_zero

        strs: List[str] = []
        pad_rows: List[List[int]] = []
        for L in lengths:
            lo = 10 ** (L - 1) if no_leading_zero else 0
            hi = 10 ** L
            for val in range(lo, hi):
                s = f"{val:0{L}d}"
                strs.append(s)
                pad_rows.append([int(c) for c in s] + [10] * (pad_len - L))

        self.strings = strs
        self.N = len(strs)
        self.str_to_idx = {s: i for i, s in enumerate(strs)}
        self.pad_arr = np.array(pad_rows, dtype=np.int32)  # (N, pad_len) in {0..10}
        self.pad_clamped = np.where(self.pad_arr < 10, self.pad_arr, 0)
        self.lens = np.array([len(s) for s in strs], dtype=np.int32)
        self.len_cls = self.lens - self.min_L
        self.active_mask = np.array([[j < len(s) for j in range(pad_len)] for s in strs], dtype=np.float64)
        self.is_round = np.array([s[-2:] in ("00", "50") for s in strs], dtype=bool)

        # Locked GF(16) Reed-Solomon syndromes `(s1, s2, s3) = (D(a^1), D(a^2), D(a^3))` matching Proposition 2!
        s1, s2, s3 = eval_gf16_rs_syndromes(self.pad_arr)
        self.s1 = s1
        self.s2 = s2
        self.s3_rs = s3
        self.c3_256 = (s1 << 4) | s2
        self.w4b_16 = s1

        # Seeded balanced 4-bit random hash matching Proposition 2 (`R025_HASH4::{tag_name}`)
        self.hash4_rand = seeded_balanced_4bit_hash(self.N, f"R025_HASH4::{tag_name}")

        # Genuinely non-MDS linear GF(16) projection (`3x4` / `3x5` matrix has row rank 3, singular `3x3` minor on columns `(0, 2, 3)` with det = 0 in GF(16)!):
        degen_coefs = [4, 3, 7, 12, 5][:pad_len]
        s_degen = np.zeros(self.N, dtype=np.int32)
        for j, c in enumerate(degen_coefs):
            s_degen ^= GF16_MUL[self.pad_arr[:, j], c]
        self.lin4_non_mds = s_degen

        # BPSK representations (`+-1`) of 4-bit `s3_rs` (`(N, 4)`) and binary full-vocabulary index (`II-5`)
        self.s3_bpsk4 = np.stack([np.where(((self.s3_rs >> b) & 1) == 1, 1.0, -1.0) for b in range(4)], axis=1)

        # Group vocabulary indices by `c3_256` coset (`256` bins) for ultra-fast exact `M_3(Y_1)` distance-3 mass!
        self.coset256_members: List[np.ndarray] = [np.flatnonzero(self.c3_256 == b) for b in range(256)]


class SmoothedDomainPrior:
    """Training-only smoothed hierarchical domain prior `pi(s | L)` + length prior `p_0(L)`."""

    def __init__(self, vocab: MultiDigitVocabSpec, train_strs: List[str]) -> None:
        self.vocab = vocab
        cnt_L = collections.Counter(len(s) for s in train_strs)
        tot_tr = len(train_strs)
        self.p0_len = {L: (cnt_L[L] + 1.0) / (tot_tr + float(len(vocab.lengths))) for L in vocab.lengths}
        self.log_p0_vec = np.array([math.log(self.p0_len[int(L)]) for L in vocab.lens.tolist()], dtype=np.float64)

        # Positional empirical prior (used to strip implicit slot prior from neural visual logits!)
        pi_pos = np.zeros(vocab.N, dtype=np.float64)
        pi_full = np.zeros(vocab.N, dtype=np.float64)

        for L in vocab.lengths:
            mask_L = vocab.lens == L
            sub_tr = [s for s in train_strs if len(s) == L]
            n_sub = len(sub_tr)

            # Positional independent
            pos_p = []
            for j in range(L):
                valid_d = range(1, 10) if (j == 0 and vocab.no_leading_zero) else range(0, 10)
                cnt_d = collections.Counter(int(s[j]) for s in sub_tr)
                den_d = sum(cnt_d[d] + 0.5 for d in valid_d)
                pos_p.append({d: ((cnt_d[d] + 0.5) / den_d if d in valid_d else 1e-12) for d in range(10)})
            idxs_L = np.flatnonzero(mask_L)
            p_arr = np.ones(len(idxs_L), dtype=np.float64)
            for j in range(L):
                d_col = vocab.pad_arr[idxs_L, j]
                lut = np.array([pos_p[j][d] for d in range(10)], dtype=np.float64)
                p_arr *= lut[d_col]
            pi_pos[idxs_L] = p_arr / np.sum(p_arr)

            # Hierarchical prefix-suffix backoff grammar
            if L >= 3:
                n_pref = (9 if vocab.no_leading_zero else 10) * (10 ** (L - 3))
                cnt_pref = collections.Counter(s[:-2] for s in sub_tr)
                cnt_suf = collections.Counter(s[-2:] for s in sub_tr)
                cnt_ex = collections.Counter(sub_tr)
                p_suf_g = {f"{u:02d}": (cnt_suf[f"{u:02d}"] + 0.25) / (n_sub + 25.0) for u in range(100)}
                tau_d = 3.5
                f_arr = np.empty(len(idxs_L), dtype=np.float64)
                for k_i, v_idx in enumerate(idxs_L.tolist()):
                    s = vocab.strings[v_idx]
                    pr, sf = s[:-2], s[-2:]
                    p_pr = (cnt_pref[pr] + 0.60) / (n_sub + 0.60 * n_pref)
                    p_sf = (cnt_ex[s] + tau_d * p_suf_g[sf]) / (cnt_pref[pr] + tau_d)
                    f_arr[k_i] = p_pr * p_sf
                pi_full[idxs_L] = f_arr / np.sum(f_arr)
            else:
                cnt_ex2 = collections.Counter(sub_tr)
                f_arr2 = np.array([(cnt_ex2[vocab.strings[v_idx]] + 0.5) / (n_sub + 50.0) for v_idx in idxs_L.tolist()], dtype=np.float64)
                pi_full[idxs_L] = f_arr2 / np.sum(f_arr2)

        self.log_pi_pos = np.log(np.clip(pi_pos, 1e-30, 1.0))
        self.log_pi_full = np.log(np.clip(pi_full, 1e-30, 1.0))
        self.log_emp_slot_prior = self.log_p0_vec + self.log_pi_pos

    def prior_log_term(self, beta: float) -> np.ndarray:
        log_z = np.zeros(self.vocab.N, dtype=np.float64)
        for L in self.vocab.lengths:
            mL = self.vocab.lens == L
            zL = float(logsumexp(beta * self.log_pi_full[mL]))
            log_z[mL] = zL
        return self.log_p0_vec + beta * self.log_pi_full - log_z

    def posterior_from_ell(self, ell_mat: np.ndarray, beta: float) -> np.ndarray:
        tot = ell_mat + self.prior_log_term(beta)[None, :]
        tot -= logsumexp(tot, axis=1, keepdims=True)
        return np.exp(tot)


# ---------------------------------------------------------------------------
# 2. Fast Exact Forward OOF Confusion Projection (Works on `9,900`, `11,100`, AND `99,900`!)
# ---------------------------------------------------------------------------
class FactorizedForwardOOFConfusion:
    """Row-normalized forward transition `P_oof(s_hat | T = s)` (`sum_{s_hat} P(s_hat | s) === 1.0` for EVERY `s`)
    supporting arbitrary `M`-state hash/codeword maps across `9,900`, `11,100`, and `99,900` strings with ZERO
    string-prior leakage and exact `< 1e-11` row normalization!
    """

    def __init__(self, vocab: MultiDigitVocabSpec, true_idx: np.ndarray, oof_pred_idx: np.ndarray) -> None:
        self.vocab = vocab
        self.oof_exact_acc = float(np.mean(true_idx == oof_pred_idx))
        K_L = vocab.n_len_classes
        P = vocab.pad_len

        t_lc = vocab.len_cls[true_idx]
        p_lc = vocab.len_cls[oof_pred_idx]
        self.len_conf = np.full((K_L, K_L), 0.5, dtype=np.float64)
        for tl, pl in zip(t_lc.tolist(), p_lc.tolist()):
            self.len_conf[tl, pl] += 1.0
        self.len_conf /= np.sum(self.len_conf, axis=1, keepdims=True)

        self.dig_conf = np.full((P, 10, 10), 0.25, dtype=np.float64)
        self.ins_emit = np.full((P, 10), 0.5, dtype=np.float64)
        for ti, pi in zip(true_idx.tolist(), oof_pred_idx.tolist()):
            ts = vocab.strings[ti]
            ps = vocab.strings[pi]
            ml = min(len(ts), len(ps))
            for j in range(ml):
                self.dig_conf[j, int(ts[j]), int(ps[j])] += 1.0
            for j in range(ml, len(ps)):
                self.ins_emit[j, int(ps[j])] += 1.0

        if vocab.no_leading_zero:
            self.dig_conf[0, :, 0] = 0.0
            self.dig_conf[0, 0, 1:] = 1.0
            self.ins_emit[0, 0] = 0.0
        self.dig_conf /= np.sum(self.dig_conf, axis=2, keepdims=True)
        self.ins_emit /= np.sum(self.ins_emit, axis=1, keepdims=True)

        # Build `q_slot[j]` of shape `(11, 10)` where row `0..9` is `dig_conf[j, d, :]` and row `10` (PAD) is `ins_emit[j, :]`!
        self.q_slot = np.zeros((P, 11, 10), dtype=np.float64)
        for j in range(P):
            self.q_slot[j, :10, :] = self.dig_conf[j]
            self.q_slot[j, 10, :] = self.ins_emit[j]

    def project_codeword_map(self, M_states: int, str_map: np.ndarray) -> np.ndarray:
        """Exact `C_tx (N_vocab, M_states)` where `C_tx[s, m] = sum_{s_hat: str_map[s_hat]=m} P_oof(s_hat | T=s)`.
        Uses exact normalized probability factor multiplication grouped by predicted length `L_hat`, running in
        `< 0.3s` on `9,900`/`11,100` and `< 2.5s` on `99,900` (`max |row_sum - 1| < 1e-11`)!
        """
        v = self.vocab
        C_tx = np.zeros((v.N, M_states), dtype=np.float64)

        for lh_i, L_hat in enumerate(v.lengths):
            idx_lh = np.flatnonzero(v.lens == L_hat)
            oh_lh = np.zeros((len(idx_lh), M_states), dtype=np.float32)
            oh_lh[np.arange(len(idx_lh)), str_map[idx_lh]] = 1.0
            hat_cols = [v.pad_arr[idx_lh, j] for j in range(L_hat)]

            # Pre-gather per-slot lookup tables `(11, len(idx_lh))` in float32
            slot_luts = [self.q_slot[j][:, hat_cols[j]].astype(np.float32) for j in range(L_hat)]

            chunk = 1024 if len(idx_lh) > 20000 else 2500
            for s0 in range(0, v.N, chunk):
                s1 = min(v.N, s0 + chunk)
                sl = slice(s0, s1)
                p_len_w = self.len_conf[v.len_cls[sl], lh_i].astype(np.float32)[:, None]
                prod = p_len_w * slot_luts[0][v.pad_arr[sl, 0]]
                for j in range(1, L_hat):
                    prod *= slot_luts[j][v.pad_arr[sl, j]]
                C_tx[sl] += (prod @ oh_lh).astype(np.float64)

        max_err = float(np.max(np.abs(np.sum(C_tx, axis=1) - 1.0)))
        assert max_err < 1e-5, f"C_tx row sum err too large: {max_err}"
        # Normalize residual float32 rounding (`~1e-7`) to exact float64 row stochasticity `< 1e-15`!
        C_tx /= np.sum(C_tx, axis=1, keepdims=True)
        assert float(np.max(np.abs(np.sum(C_tx, axis=1) - 1.0))) < 1e-13
        return C_tx

    def expected_tx_bit_posteriors(self, bit_matrix_01: np.ndarray) -> np.ndarray:
        """For `II-5` (`FullIndex_ShortCode`), computes `P_oof(bit_k(s_hat) = 1 | T = s)` of shape `(N_vocab, n_bits)`
        via the exact same 2-state projection (`bit_k in {0, 1}`) in `< 0.8s`!
        """
        v = self.vocab
        n_bits = bit_matrix_01.shape[1]
        p1_out = np.zeros((v.N, n_bits), dtype=np.float64)
        for lh_i, L_hat in enumerate(v.lengths):
            idx_lh = np.flatnonzero(v.lens == L_hat)
            bits_lh = bit_matrix_01[idx_lh].astype(np.float32)
            hat_cols = [v.pad_arr[idx_lh, j] for j in range(L_hat)]
            slot_luts = [self.q_slot[j][:, hat_cols[j]].astype(np.float32) for j in range(L_hat)]
            chunk = 1024 if len(idx_lh) > 20000 else 2500
            for s0 in range(0, v.N, chunk):
                s1 = min(v.N, s0 + chunk)
                sl = slice(s0, s1)
                prod = self.len_conf[v.len_cls[sl], lh_i].astype(np.float32)[:, None] * slot_luts[0][v.pad_arr[sl, 0]]
                for j in range(1, L_hat):
                    prod *= slot_luts[j][v.pad_arr[sl, j]]
                p1_out[sl] += (prod @ bits_lh).astype(np.float64)
        return np.clip(p1_out, 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# 3. Sequence Heads & Visual Latent Codec Supporting Arbitrary `pad_len in {4, 5}`
# ---------------------------------------------------------------------------
class MultiSlotSeqHead(nn.Module):
    """Supports BOTH 3D horizontal column tokens `(B, 8, 1034)` (Conv1d + `(1 + pad_len)` spatial attention queries
    matching `FastConv1DSeqHead`) AND 2D latent vectors `(B, 24)` (`sdec24`)."""

    def __init__(self, in_dim: int, n_len_cls: int, pad_len: int, is_seq_tokens: bool = False) -> None:
        super().__init__()
        self.is_seq_tokens = is_seq_tokens
        self.pad_len = pad_len
        if is_seq_tokens:
            d_h = 224
            self.pos_emb = nn.Parameter(torch.randn(1, d_h, 8) * 0.02)
            self.in_proj = nn.Sequential(nn.Conv1d(in_dim, d_h, 1, bias=False), nn.BatchNorm1d(d_h), nn.GELU())
            self.res1 = nn.Sequential(
                nn.Conv1d(d_h, d_h, 3, padding=1, bias=False), nn.BatchNorm1d(d_h), nn.GELU(),
                nn.Dropout(0.12), nn.Conv1d(d_h, d_h, 3, padding=1, bias=False), nn.BatchNorm1d(d_h),
            )
            self.res2 = nn.Sequential(
                nn.Conv1d(d_h, d_h, 3, padding=1, bias=False), nn.BatchNorm1d(d_h), nn.GELU(),
                nn.Dropout(0.12), nn.Conv1d(d_h, d_h, 3, padding=1, bias=False), nn.BatchNorm1d(d_h),
            )
            self.attn_logits = nn.Conv1d(d_h, 1 + pad_len, kernel_size=1)
            self.val_proj = nn.Conv1d(d_h, d_h, kernel_size=1)
            self.len_head = nn.Sequential(nn.Dropout(0.12), nn.Linear(d_h * 2, n_len_cls))
            self.pos_heads = nn.ModuleList([nn.Sequential(nn.Dropout(0.12), nn.Linear(d_h, 11)) for _ in range(pad_len)])
        else:
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(256, 192),
                nn.LayerNorm(192),
                nn.GELU(),
            )
            self.len_head = nn.Linear(192, n_len_cls)
            self.pos_heads = nn.ModuleList([nn.Linear(192, 11) for _ in range(pad_len)])

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_seq_tokens:
            h = self.in_proj(f.transpose(1, 2)) + self.pos_emb
            h = F.gelu(h + self.res1(h))
            h = F.gelu(h + self.res2(h))
            w = F.softmax(self.attn_logits(h), dim=-1)
            v = self.val_proj(h)
            pooled = torch.bmm(w, v.transpose(1, 2))
            l_log = self.len_head(torch.cat([pooled[:, 0], v.mean(dim=-1)], dim=-1))
            p_logs = torch.stack([self.pos_heads[j](pooled[:, j + 1]) for j in range(self.pad_len)], dim=1)
            return l_log, p_logs
        h2 = self.trunk(f)
        return self.len_head(h2), torch.stack([ph(h2) for ph in self.pos_heads], dim=1)


class VisualEnc24(nn.Module):
    def __init__(self, d_tok: int = 1034) -> None:
        super().__init__()
        self.tok_proj = nn.Sequential(
            nn.Conv1d(d_tok, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            nn.Linear(64 * 8 + 3 * 8 * 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 24),
        )

    def forward(self, f_tok: torch.Tensor, low384: torch.Tensor) -> torch.Tensor:
        ft = self.tok_proj(f_tok.transpose(1, 2)).flatten(1)
        z = self.net(torch.cat([ft, low384], dim=1))
        return F.normalize(z, dim=1) * math.sqrt(24.0)


def train_multislot_seq_head(
    F_tr: torch.Tensor,
    L_cls: torch.Tensor,
    Y_pad: torch.Tensor,
    n_len_cls: int,
    pad_len: int,
    seed: int,
    epochs: int = 44,
) -> MultiSlotSeqHead:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    is_3d = F_tr.ndim == 3
    model = MultiSlotSeqHead(F_tr.shape[-1], n_len_cls, pad_len, is_seq_tokens=is_3d)
    ema = None
    if is_3d:
        import copy as _cp
        ema = _cp.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.5e-4)
    bs = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, epochs=epochs, steps_per_epoch=math.ceil(len(F_tr) / bs), pct_start=0.15)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(F_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            fb = F_tr[idx] + (torch.randn(F_tr[idx].shape, generator=gen) * 0.025 if is_3d else 0.0)
            ll, pl = model(fb)
            loss = 1.25 * F.cross_entropy(ll, L_cls[idx], label_smoothing=0.02) + sum(
                F.cross_entropy(pl[:, j], Y_pad[idx, j], label_smoothing=0.025) for j in range(pad_len)
            )
            loss.backward()
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(pm, 0.08)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
    return (ema if ema is not None else model).eval().requires_grad_(False)


def train_visual_latent_branch(
    F_tr: torch.Tensor,
    x_tr: torch.Tensor,
    L_cls: torch.Tensor,
    Y_pad: torch.Tensor,
    n_len_cls: int,
    pad_len: int,
    seed: int,
    epochs: int = 38,
) -> Tuple[VisualEnc24, MultiSlotSeqHead]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    low_tr = F.adaptive_avg_pool2d(x_tr, (8, 16)).flatten(1)
    enc = VisualEnc24(d_tok=F_tr.shape[-1])
    sdec = MultiSlotSeqHead(24, n_len_cls, pad_len, is_seq_tokens=False)
    pix_head = nn.Linear(24, 3 * 8 * 16)
    params = list(enc.parameters()) + list(sdec.parameters()) + list(pix_head.parameters())
    opt = torch.optim.AdamW(params, lr=2.6e-3, weight_decay=1.5e-4)
    bs = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.6e-3, epochs=epochs, steps_per_epoch=math.ceil(len(F_tr) / bs))
    for _ in range(epochs):
        enc.train()
        sdec.train()
        for idx in torch.randperm(len(F_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            z = enc(F_tr[idx], low_tr[idx])
            sig = torch.rand((len(idx), 1), generator=gen) * 0.90
            zn = F.normalize(z + torch.randn(z.shape, generator=gen) * sig, dim=1) * math.sqrt(24.0)
            ll, pl = sdec(zn)
            l_seq = 1.2 * F.cross_entropy(ll, L_cls[idx], label_smoothing=0.02) + sum(
                F.cross_entropy(pl[:, j], Y_pad[idx, j], label_smoothing=0.02) for j in range(pad_len)
            )
            l_pix = F.mse_loss(torch.sigmoid(pix_head(zn)), low_tr[idx])
            (l_seq + 1.5 * l_pix).backward()
            opt.step()
            sched.step()
    return enc.eval().requires_grad_(False), sdec.eval().requires_grad_(False)


def logits_to_prior_free_ell(
    ll_len: np.ndarray,
    pl_slots: np.ndarray,
    vocab: MultiDigitVocabSpec,
    log_emp_slot_prior: np.ndarray,
) -> np.ndarray:
    """Computes prior-stripped visual log-likelihood `ell(Y; s)` across all `N` valid strings (`9,900`, `11,100`, or `99,900`)."""
    lp_len = ll_len - logsumexp(ll_len, axis=1, keepdims=True)
    dig10 = pl_slots[:, :, :10]
    lp_dig = dig10 - logsumexp(dig10, axis=2, keepdims=True)

    lp = lp_len[:, vocab.len_cls].copy()
    for j in range(vocab.pad_len):
        term_j = lp_dig[:, j, vocab.pad_clamped[:, j]]
        if j >= vocab.min_L:
            lp += vocab.active_mask[:, j][None, :] * term_j
        else:
            lp += term_j
    lp -= logsumexp(lp, axis=1, keepdims=True)
    ell = lp - log_emp_slot_prior[None, :]
    ell -= np.max(ell, axis=1, keepdims=True)
    return ell


def reconstruct_pca_mmse(
    y_vis: np.ndarray,
    H_vis: np.ndarray,
    sigma: np.ndarray,
    pca_p: Dict[str, np.ndarray],
    e_vis: float,
) -> np.ndarray:
    """Closed-form per-coordinate Wiener/MMSE linear latent reconstruction back to `R^24` sphere."""
    d_vis = y_vis.shape[1]
    if d_vis == 0:
        return np.broadcast_to(pca_p["center"], (len(sigma), 24)).copy()
    scale_u = math.sqrt(e_vis / float(max(d_vis, 1)))
    # Each transmitted coord `u_k` has variance ~ `e_vis / d_vis`
    var_u = max(e_vis / float(d_vis), 1e-4)
    h_eff = H_vis
    denom = (h_eff ** 2) * var_u + (sigma[:, None] ** 2)
    u_hat = (h_eff * var_u / np.maximum(denom, 1e-8)) * y_vis
    # Map scaled PCA coords back to unnormalized PCA projection amplitude
    mean_norm = float(pca_p.get("mean_proj_norm", math.sqrt(float(d_vis))))
    pr_hat = u_hat * (mean_norm / max(math.sqrt(e_vis), 1e-6))
    z_rec = pca_p["center"][None, :] + pr_hat @ pca_p["axes"].T
    z_rec *= math.sqrt(24.0) / np.maximum(np.linalg.norm(z_rec, axis=1, keepdims=True), 1e-8)
    return z_rec


def fit_pca_axes24(z_tr: np.ndarray, max_dim: int = 16) -> Dict[str, np.ndarray]:
    center = np.mean(z_tr, axis=0)
    zc = z_tr - center[None, :]
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    axes_all = vt[:max_dim].T  # (24, max_dim)
    return {"center": center, "axes_all": axes_all}


def slice_pca_subspace(pca_all: Dict[str, np.ndarray], z_tr: np.ndarray, cols: List[int]) -> Dict[str, np.ndarray]:
    axes = pca_all["axes_all"][:, cols]
    pr = (z_tr - pca_all["center"][None, :]) @ axes
    m_norm = float(np.mean(np.linalg.norm(pr, axis=1)))
    return {"center": pca_all["center"], "axes": axes, "mean_proj_norm": m_norm}


# ---------------------------------------------------------------------------
# 4. Physical Forward & Reverse Fading Channels, VoI Trigger, M3 Collision Mass & Noisy HARQ Engine
# ---------------------------------------------------------------------------
def interleaved_placement_coords(b_total: int, d_prot: int) -> Tuple[np.ndarray, np.ndarray]:
    """Evenly interleaves `d_prot` protected coordinates across `0..b_total-1` for ANY `0 <= d_prot <= b_total`
    (delegating to `r021_exp1.physical_placement_coords` on `(24, 16)` and `(24, 8)` for 100% backward parity).
    """
    if b_total in (12, 16, 24) and d_prot in (0, 8, 12, 16, 24) and d_prot <= b_total:
        try:
            return r021_exp1.physical_placement_coords(b_total, d_prot)
        except Exception:
            pass
    assert 0 <= d_prot <= b_total
    if d_prot == 0:
        return np.zeros(0, dtype=np.int32), np.arange(b_total, dtype=np.int32)
    if d_prot == b_total:
        return np.arange(b_total, dtype=np.int32), np.zeros(0, dtype=np.int32)
    prot = np.array([int(math.floor(k * float(b_total) / float(d_prot))) for k in range(d_prot)], dtype=np.int32)
    assert len(np.unique(prot)) == d_prot
    vis = np.setdiff1d(np.arange(b_total, dtype=np.int32), prot, assume_unique=True)
    return prot, vis


def simulate_slot2_channel(
    ch_slot1_24: Dict[str, np.ndarray],
    d_inc: int,
    fading_mode: str,
    seed_slot2: int,
) -> Dict[str, np.ndarray]:
    """Generates paired `d_inc = 8` Slot-2 channel `(H2, noise2, sigma2)` obeying the exact `R021` `C1` physical law:
      - `fading_mode == "fast"`: independent `K = d_inc // 2 = 4` Rayleigh fading blocks of `2` coordinates each
        (`E[h^2] = 1`), `25.0%` cyclic block burst erasure (`1 / 4` block = `2` coordinates erased), `SIGMAS = [0.65, 1.05, 1.55]`;
      - `fading_mode == "slow_quasi_static"`: continued-burst regime where `H^(2) == H^(1)[:, :d_inc]` and `sigma^(2) == sigma^(1)`
        with fresh thermal AWGN noise `W^(2)` (`Stage-3 Gate II-6` time-diversity vs algebraic separation test!).
    """
    n_items = len(ch_slot1_24["sigma"])
    rng = np.random.default_rng(seed_slot2)
    if fading_mode == "fast":
        assert d_inc == 8
        n_blocks = 4
        sigmas = r021_exp1.SIGMAS
        sig2 = sigmas[rng.integers(0, len(sigmas), size=n_items)]
        h_blk = np.sqrt(rng.exponential(scale=1.0, size=(n_items, n_blocks)))
        b_start = rng.integers(0, n_blocks, size=n_items, dtype=np.int32)
        # Exact 25.0% cyclic block erasure (`1` of `4` blocks = `2` of `8` coordinates erased)
        h_blk[np.arange(n_items), b_start] = 0.0
        H2 = np.repeat(h_blk, 2, axis=1)
        noise2 = rng.standard_normal((n_items, d_inc)) * sig2[:, None]
        return {"H": H2, "noise": noise2, "sigma": sig2}
    assert fading_mode == "slow_quasi_static"
    sig2 = ch_slot1_24["sigma"].copy()
    H2 = ch_slot1_24["H"][:, :d_inc].copy()
    noise2 = rng.normal(0.0, 1.0, size=(n_items, d_inc)) * sig2[:, None]
    return {"H": H2, "noise": noise2, "sigma": sig2}


def simulate_reverse_1bit_bpsk_feedback(
    n_items: int,
    fb_noise_sigma: float,
    seed_fb: int,
) -> Dict[str, np.ndarray]:
    """Physical `1-bit` reverse BPSK link (`B_fb = 1` symbol, `E_fb = 1.0000` per item!):
    `y_fb = h_fb * s_fb + w_fb`, where `s_fb in {-1, +1}`, `h_fb` has Rayleigh/block fading + 3% deep reverse fade;
    at `fb_noise_sigma = 0.62`, yields `~12.0%–13.9%` empirical symmetric `false-ACK` / `false-NACK` bit-flip rate
    (`~18.6%` under severe reverse noise `fb_noise_sigma = 0.85`).
    When `fb_noise_sigma == 0.0`, gives the `0.0%` noiseless feedback diagnostic upper bound.
    """
    rng = np.random.default_rng(seed_fb)
    if fb_noise_sigma <= 0.0:
        return {
            "h_fb": np.ones(n_items, dtype=np.float64),
            "w_fb": np.zeros(n_items, dtype=np.float64),
            "flip_if_0": np.zeros(n_items, dtype=bool),
            "flip_if_1": np.zeros(n_items, dtype=bool),
        }
    # Positive amplitude fading with 3% deep reverse fade
    ray = np.sqrt(0.5 * (rng.normal(size=n_items) ** 2 + rng.normal(size=n_items) ** 2))
    deep = rng.uniform(size=n_items) < 0.03
    h_fb = np.where(deep, 0.15 * ray, np.clip(ray, 0.25, 2.50))
    w_fb = rng.normal(0.0, fb_noise_sigma, size=n_items)
    # If RX sends u=0 -> s_fb = -1.0 -> TX decodes u_hat=1 iff h_fb * (-h_fb + w_fb) > 0 <-> w_fb > h_fb
    # If RX sends u=1 -> s_fb = +1.0 -> TX decodes u_hat=0 iff h_fb * (+h_fb + w_fb) <= 0 <-> w_fb <= -h_fb
    return {
        "h_fb": h_fb,
        "w_fb": w_fb,
        "flip_if_0": w_fb > h_fb,     # False-NACK event when u_rx == 0
        "flip_if_1": w_fb <= -h_fb,   # False-ACK event when u_rx == 1
    }


def compute_topk_posterior_voi_and_m3_mass(
    probs1: np.ndarray,
    vocab: MultiDigitVocabSpec,
    Q2_slot2_16x16: np.ndarray,
    top_k: int = 36,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes for every item `i`:
      1) `uncert_disc = 1 - max_s P(s | Y_1)`;
      2) `voi_rs3 = sum_{r_hat=0..15} max_{s in TopK} [ P(s | Y_1) * Q2(r_hat | D_s(a^3)) ] - max_s P(s | Y_1)`
         (exact Bayes expected accuracy gain of receiving noisy Slot-2 3rd RS syndrome — Stage-3 Section 3.5!);
      3) `m3_mass = sum_{s != s_hat1 : c3_256(s) == c3_256(s_hat1) and d_H(pad(s), pad(s_hat1)) <= 3} P(s | Y_1)`
         (exact Packet-1 distance-3 same-coset posterior collision mass — Stage-3 Gate II-5!).
    """
    N = len(probs1)
    k_eff = min(top_k, vocab.N)
    # Top-K indices per row via `argpartition` (`O(N * V)`, `< 0.04s` even on `99,900`!)
    part_idx = np.argpartition(probs1, -k_eff, axis=1)[:, -k_eff:]
    part_p = np.take_along_axis(probs1, part_idx, axis=1)
    ord_k = np.argsort(-part_p, axis=1)
    top_idx = np.take_along_axis(part_idx, ord_k, axis=1)  # (N, K), column 0 is exact argmax!
    top_p = np.take_along_axis(part_p, ord_k, axis=1)      # (N, K)

    p_max = top_p[:, 0]
    uncert_disc = 1.0 - p_max

    # VoI over 16 noisy received syndrome bins: `top_p[:, :, None] * Q2[s3_top, :]` -> `(N, K, 16)`
    s3_top = vocab.s3_rs[top_idx]  # (N, K)
    joint_k_16 = top_p[:, :, None] * Q2_slot2_16x16[s3_top]  # (N, K, 16)
    exp_acc_after = np.sum(np.max(joint_k_16, axis=1), axis=1)
    voi_rs3 = np.maximum(0.0, exp_acc_after - p_max)

    # Exact `M_3(Y_1)` over ALL members of `s_hat1`'s 256-bin `C3` coset (`<= 45` strings on 9.9k/11.1k, `<= 397` on 99.9k!)
    m3_mass = np.zeros(N, dtype=np.float64)
    s_hat1 = top_idx[:, 0]
    for i in range(N):
        sh = int(s_hat1[i])
        b256 = int(vocab.c3_256[sh])
        members = vocab.coset256_members[b256]
        dh = np.sum(vocab.pad_arr[members] != vocab.pad_arr[sh][None, :], axis=1)
        m_d3 = (members != sh) & (dh <= 3)
        if np.any(m_d3):
            m3_mass[i] = float(np.sum(probs1[i, members[m_d3]]))
    return uncert_disc, voi_rs3, m3_mass


def lock_quantile_threshold(scores_ca: np.ndarray, target_rho: float = TARGET_INTENDED_RHO) -> float:
    """Locks causal threshold `tau*` on `dev_cal` so `P_cal(score >= tau*) ~= target_rho`."""
    q = float(np.clip(1.0 - target_rho, 0.01, 0.99))
    return float(np.quantile(scores_ca, q))


def execute_causal_noisy_feedback_decisions(
    scores: np.ndarray,
    tau_locked: float,
    fb_link: Dict[str, np.ndarray],
    b1: int = B1_SYMBOLS,
    b_fb: int = B_FB_SYMBOLS,
    b_inc: int = B_INC_SYMBOLS,
    k_max_override: int | None = None,
) -> Dict[str, object]:
    """Executes online causal item-by-item request `u_rx`, noisy BPSK reverse feedback `s_fb = 2*u_rx - 1`,
    and causal transmitter hard-quota enforcement `C_tx < K_max`:
      - Every item `i = 0..N-1` transmits `B_1 = 19` forward symbols (`E_1 = 19.0`) + `B_fb = 1` reverse BPSK
        feedback symbol (`E_fb = 1.0`).
      - TX observes `u_tx_hat` from the noisy reverse link and transmits Packet 2 (`a_tx[i] = 1`, `B_inc = 8`, `E_inc = 8.0`)
        iff `u_tx_hat == 1` AND `cum_tx < K_max`, where `K_max = floor(N * (24 - B_1 - B_fb) / B_inc)` (or `k_max_override <= K_max`).
      - Asserts `mean(B_item) <= 24.0000` and `mean(E_item) <= 24.0000` with ZERO tolerance!
    """
    N = len(scores)
    k_max_budget = int(math.floor(N * (B_BUDGET_CAP - float(b1) - float(b_fb)) / float(b_inc) + 1e-12))
    k_max = k_max_budget if k_max_override is None else min(int(k_max_override), k_max_budget)

    u_rx = (scores >= tau_locked).astype(np.int32)
    s_fb = np.where(u_rx == 1, 1.0, -1.0)
    e_fb_err = float(np.max(np.abs(s_fb ** 2 - E_FB)))
    assert e_fb_err < 1e-13

    u_tx_hat = np.where(
        u_rx == 1,
        (~fb_link["flip_if_1"]).astype(np.int32),
        fb_link["flip_if_0"].astype(np.int32),
    )
    n_fb_flips = int(np.sum(u_tx_hat != u_rx))

    a_tx = np.zeros(N, dtype=np.int32)
    quota_blocked = 0
    cum_tx = 0
    for i in range(N):
        if int(u_tx_hat[i]) == 1:
            if cum_tx < k_max:
                a_tx[i] = 1
                cum_tx += 1
            else:
                quota_blocked += 1

    b_item = float(b1 + b_fb) + float(b_inc) * a_tx.astype(np.float64)
    e_item = float(b1 + b_fb) + float(b_inc) * a_tx.astype(np.float64)
    b_bar = float(np.mean(b_item))
    e_bar = float(np.mean(e_item))
    assert cum_tx <= k_max and b_bar <= B_BUDGET_CAP + 1e-12 and e_bar <= B_BUDGET_CAP + 1e-12

    true_ack = int(np.sum((u_rx == 0) & (a_tx == 0)))
    false_nack = int(np.sum((u_rx == 0) & (a_tx == 1)))
    false_ack = int(np.sum((u_rx == 1) & (a_tx == 0)))
    true_nack = int(np.sum((u_rx == 1) & (a_tx == 1)))
    assert true_ack + false_nack + false_ack + true_nack == N

    return {
        "u_rx": u_rx,
        "a_tx": a_tx,
        "b_item": b_item,
        "e_item": e_item,
        "audit": {
            "n_items": N,
            "K_max_hard_quota": k_max,
            "n_rx_requested_nack": int(np.sum(u_rx)),
            "intended_request_rate_rho": float(np.mean(u_rx)),
            "n_reverse_link_raw_flips": n_fb_flips,
            "empirical_reverse_link_raw_flip_rate_pct": 100.0 * float(n_fb_flips) / max(N, 1),
            "empirical_effective_mismatch_rate_pct": 100.0 * float(false_nack + false_ack) / max(N, 1),
            "n_tx_actual_increments": cum_tx,
            "actual_transmission_rate_q": float(np.mean(a_tx)),
            "n_quota_blocked_requests": quota_blocked,
            "confusion_2x2": {
                "true_ack_u0_a0": true_ack,
                "false_nack_u0_a1_wasted": false_nack,
                "false_ack_u1_a0_missed": false_ack,
                "true_nack_u1_a1_delivered": true_nack,
            },
            "empirical_B_bar_symbols": b_bar,
            "empirical_E_bar_energy": e_bar,
            "strict_le_24p0000_verified": bool(b_bar <= 24.0 and e_bar <= 24.0),
        },
    }


def match_realized_expenditure_to_target(
    scores: np.ndarray,
    tau_default: float,
    fb_link: Dict[str, np.ndarray],
    target_k_actual: int,
) -> Dict[str, object]:
    """Constructs an exact equal-realized-retransmission-expenditure (`sum(a_tx) == target_k_actual`) control
    for `H2b` trigger comparison (`0.0000` symbol difference in `B_bar_eval`)."""
    base_dec = execute_causal_noisy_feedback_decisions(scores, tau_default, fb_link)
    k_base = int(base_dec["audit"]["n_tx_actual_increments"])  # type: ignore[index]
    if k_base == target_k_actual:
        return base_dec
    if k_base > target_k_actual:
        return execute_causal_noisy_feedback_decisions(scores, tau_default, fb_link, k_max_override=target_k_actual)
    # If `k_base < target_k_actual`, lower threshold along sorted unique scores until `sum(u_tx_hat) >= target_k_actual`, then cap at `target_k_actual`
    s_sorted = np.sort(scores)
    lo_idx, hi_idx = 0, len(s_sorted) - 1
    best_tau = float(s_sorted[0]) - 1.0
    while lo_idx <= hi_idx:
        mid = (lo_idx + hi_idx) // 2
        cand = execute_causal_noisy_feedback_decisions(scores, float(s_sorted[mid]), fb_link, k_max_override=target_k_actual)
        if int(cand["audit"]["n_tx_actual_increments"]) >= target_k_actual:  # type: ignore[index]
            best_tau = float(s_sorted[mid])
            lo_idx = mid + 1
        else:
            hi_idx = mid - 1
    return execute_causal_noisy_feedback_decisions(scores, best_tau, fb_link, k_max_override=target_k_actual)


def slot2_presence_aware_16state_loglik(
    u_rx: np.ndarray,
    a_tx: np.ndarray,
    m2_tx_idx: np.ndarray,
    cb_8_16: np.ndarray,
    C_tx_16: np.ndarray,
    ch2: Dict[str, np.ndarray],
    p_deliver_given_nack: float,
) -> Tuple[np.ndarray, float]:
    """Physically realizable Slot-2 log-likelihood over `N_vocab` strings WITHOUT oracle access to `a_tx`:
      - When `u_rx[i] == 0` (`ACK`): RX sleeps -> `ell_2[i, :] = 0.0` (`False-NACK` gives `0` RX benefit!).
      - When `u_rx[i] == 1` (`NACK`): TX transmitted `scb8[m2]` if `a_tx[i] == 1`, else `0` (`False-ACK` pure noise!).
        RX evaluates exact Gaussian mixture density `(1 - p_del)*N(y2; 0, sig2^2 I) + p_del * sum_m C_tx[s,m] N(y2; H2*scb[m], sig2^2 I)`!
    Returns `(ell_slot2 [N, V], max_abs_slot2_tx_energy_err)`.
    """
    N = len(u_rx)
    scb8 = cb_8_16 * math.sqrt(E_INC / float(B_INC_SYMBOLS))  # unit energy per symbol -> total E_inc = 8.0000!
    x2_tx = a_tx[:, None].astype(np.float64) * scb8[m2_tx_idx]
    active_tx = a_tx == 1
    e2_err = float(np.max(np.abs(np.sum(x2_tx[active_tx] ** 2, axis=1) - E_INC))) if np.any(active_tx) else 0.0
    assert e2_err < 1e-12

    y2 = ch2["H"] * x2_tx + ch2["noise"]
    ell2 = np.zeros((N, C_tx_16.shape[0]), dtype=np.float64)

    nack_idx = np.flatnonzero(u_rx == 1)
    if len(nack_idx) == 0:
        return ell2, e2_err

    yn = y2[nack_idx]
    Hn = ch2["H"][nack_idx]
    s2 = (ch2["sigma"][nack_idx] ** 2)[:, None]  # (M_nack, 1)

    # Log density up to common constant `(2*pi*sig^2)^(-4)`:
    ll_absent = -np.sum(yn ** 2, axis=1) / (2.0 * s2[:, 0])  # (M_nack,)
    ll_code = -np.sum((yn[:, None, :] - Hn[:, None, :] * scb8[None, :, :]) ** 2, axis=2) / (2.0 * s2)  # (M_nack, 16)

    p1 = float(np.clip(p_deliver_given_nack, 0.50, 0.999999))
    p0 = max(1.0 - p1, 1e-9)

    # Shift by `m_shift` per row for overflow-free log-sum-exp mixture over `{a=0}` and `{a=1, m=0..15}`
    m_shift = np.maximum(ll_absent, np.max(ll_code, axis=1))
    w_abs = p0 * np.exp(ll_absent - m_shift)  # (M_nack,)
    w_code = p1 * np.exp(ll_code - m_shift[:, None])  # (M_nack, 16)

    # `w_abs[:, None] + w_code @ C_tx_16.T`
    mix_str = w_abs[:, None] + (w_code @ C_tx_16.T)
    ell_sub = np.log(np.clip(mix_str, 1e-30, None))
    ell_sub -= np.max(ell_sub, axis=1, keepdims=True)
    ell2[nack_idx] = ell_sub
    return ell2, e2_err


# ---------------------------------------------------------------------------
# 5. Full Per-Dataset Benchmark Runner (Phase A Lock -> Phase B 16-Arm Evaluation)
# ---------------------------------------------------------------------------
def run_dataset_harq_phase_a(
    ds_key: str,
    vocab: MultiDigitVocabSpec,
    tr_rgb_u8: np.ndarray,
    tr_lens: np.ndarray,
    tr_pad: np.ndarray,
    tr_clusters: np.ndarray,
    ca_rgb_u8: np.ndarray,
    ca_lens: np.ndarray,
    ca_pad: np.ndarray,
    r001_reader: nn.Module,
    cb_8_16: np.ndarray,
    cb_16_256: np.ndarray,
    seed_base: int,
    train_ocr_trigger_branch: bool,
) -> Dict[str, object]:
    tr_strs = ["".join(str(tr_pad[i, j]) for j in range(int(tr_lens[i]))) for i in range(len(tr_lens))]
    ca_strs = ["".join(str(ca_pad[i, j]) for j in range(int(ca_lens[i]))) for i in range(len(ca_lens))]
    true_tr = np.array([vocab.str_to_idx[s] for s in tr_strs], dtype=np.int32)
    true_ca = np.array([vocab.str_to_idx[s] for s in ca_strs], dtype=np.int32)
    prior = SmoothedDomainPrior(vocab, tr_strs)

    x_tr = torch.from_numpy(tr_rgb_u8).permute(0, 3, 1, 2).float() / 255.0
    x_ca = torch.from_numpy(ca_rgb_u8).permute(0, 3, 1, 2).float() / 255.0
    L_tr_cls = torch.from_numpy(tr_lens - vocab.min_L).long()
    Y_tr_pad = torch.from_numpy(tr_pad[:, : vocab.pad_len]).long()

    F_tr = r021_exp1.extract_fc_tokens(r001_reader, x_tr)
    F_ca = r021_exp1.extract_fc_tokens(r001_reader, x_ca)

    # 1. 5-Fold Cluster-Grouped OOF (`0` shared merchant cluster or plate across folds!)
    folds = r024_exp2.make_merchant_grouped_5folds(tr_clusters, 5)
    oof_pred = np.zeros(len(x_tr), dtype=np.int32)
    fold_recs = []
    for fi, val_idx in enumerate(folds):
        tr_m = np.ones(len(x_tr), dtype=bool)
        tr_m[val_idx] = False
        sub_pri = SmoothedDomainPrior(vocab, [tr_strs[k] for k in np.flatnonzero(tr_m).tolist()])
        sub_h = train_multislot_seq_head(
            F_tr[tr_m], L_tr_cls[tr_m], Y_tr_pad[tr_m], vocab.n_len_classes, vocab.pad_len, seed_base + 10 + fi, epochs=40
        )
        with torch.inference_mode():
            ll_v, pl_v = [t.numpy().astype(np.float64) for t in sub_h(F_tr[val_idx])]
        ell_v = logits_to_prior_free_ell(ll_v, pl_v, vocab, sub_pri.log_emp_slot_prior)
        oof_pred[val_idx] = ell_v.argmax(axis=1).astype(np.int32)
        fold_recs.append({
            "fold": fi,
            "n_val_items": int(len(val_idx)),
            "oof_ml_exact_match_pct": 100.0 * float(np.mean(oof_pred[val_idx] == true_tr[val_idx])),
        })

    oof_conf = FactorizedForwardOOFConfusion(vocab, true_tr, oof_pred)
    C_tx_c3_256 = oof_conf.project_codeword_map(256, vocab.c3_256)
    C_tx_w4b_16 = oof_conf.project_codeword_map(16, vocab.w4b_16)
    C_tx_rs3_16 = oof_conf.project_codeword_map(16, vocab.s3_rs)
    C_tx_hash4_16 = oof_conf.project_codeword_map(16, vocab.hash4_rand)
    C_tx_lin4_16 = oof_conf.project_codeword_map(16, vocab.lin4_non_mds)

    # Full-vocabulary index bit representation for `II-5` (`16` bits for `<= 65536` via 3x ExtHamming(8,4), `17` bits for `99,900`)
    n_idx_bits = 16 if vocab.N <= 65536 else 17
    idx_arange = np.arange(vocab.N, dtype=np.int32)
    idx_bits01 = np.stack([(idx_arange >> b) & 1 for b in range(n_idx_bits)], axis=1)
    p1_idx_bits_oof = oof_conf.expected_tx_bit_posteriors(idx_bits01)  # (N_vocab, n_idx_bits)

    # 2. Train full `seq_head` & `24`-dim visual latent branch strictly on `dev_train`
    seq_head = train_multislot_seq_head(F_tr, L_tr_cls, Y_tr_pad, vocab.n_len_classes, vocab.pad_len, seed_base, epochs=46)
    enc24, sdec24 = train_visual_latent_branch(F_tr, x_tr, L_tr_cls, Y_tr_pad, vocab.n_len_classes, vocab.pad_len, seed_base + 30, epochs=38)

    low_tr = F.adaptive_avg_pool2d(x_tr, (8, 16)).flatten(1)
    low_ca = F.adaptive_avg_pool2d(x_ca, (8, 16)).flatten(1)
    with torch.inference_mode():
        z_tr = enc24(F_tr, low_tr).numpy().astype(np.float64)
        z_ca = enc24(F_ca, low_ca).numpy().astype(np.float64)
        ll_ca_tx, pl_ca_tx = [t.numpy().astype(np.float64) for t in seq_head(F_ca)]
    pca_all = fit_pca_axes24(z_tr, max_dim=16)

    ell_tx_ca = logits_to_prior_free_ell(ll_ca_tx, pl_ca_tx, vocab, prior.log_emp_slot_prior)
    tx_idx_ca = ell_tx_ca.argmax(axis=1).astype(np.int32)

    # Optional `II-9` rendered-image OCR uncertainty branch (for `L <= 4` datasets `DS-058` & `DS-057`)
    ocr_render_bundle = None
    if train_ocr_trigger_branch and vocab.pad_len == 4:
        L_tr_012 = torch.from_numpy(tr_lens - 2).long()
        Y_tr_pad4 = torch.from_numpy(tr_pad[:, :4]).long()
        teacher_a = r021_exp1.train_wholeplate_blind_reader(x_tr, L_tr_012, Y_tr_pad4, epochs=28)
        ocr_b = r023_exp1.train_wholeplate_teacher_b(x_tr, L_tr_012, Y_tr_pad4, epochs=28)
        th_tr, fg_tr = r023_exp1.extract_self_supervised_ink_moments(x_tr)
        z_tr_t = torch.from_numpy(z_tr.astype(np.float32))
        ql_tr_oh = F.one_hot(L_tr_012, num_classes=3).float()
        M_tr_oh = F.one_hot(Y_tr_pad4, num_classes=11).float()
        lay_net = r023_exp1.train_rx_layout_predictor(z_tr_t, ql_tr_oh, th_tr, seed=seed_base + 71)
        rend_h = r024_exp1.train_regime_matched_renderer(
            "glyph_canvas", "hard_mbr", teacher_a, x_tr, fg_tr, z_tr_t,
            M_tr_oh.numpy(), ql_tr_oh.numpy(), M_tr_oh.numpy(), ql_tr_oh.numpy(), M_tr_oh.numpy(), ql_tr_oh.numpy(),
            L_tr_012, Y_tr_pad4, lay_net, seed_base + 72, epochs=26, lambda_ce=0.15,
        )
        ocr_render_bundle = {"ocr_b": ocr_b, "lay_net": lay_net, "rend_h": rend_h}

    # 3. Calibrate likelihood weights `(gamma_vis, alpha_prot, beta*)` on `dev_cal`!
    ch1_ca_24 = r021_exp1.simulate_plate_channel(len(z_ca), 24, True, seed_base + 201 + 11)
    ch2_ca_fast = simulate_slot2_channel(ch1_ca_24, B_INC_SYMBOLS, "fast", seed_base + 401 + 11)
    fb_ca = simulate_reverse_1bit_bpsk_feedback(len(z_ca), 0.62, seed_base + 601 + 11)

    def eval_vis_ell(z_in: np.ndarray, ch_dict: Dict[str, np.ndarray], coords: np.ndarray, pca_cols: List[int], e_v: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(coords) == 0:
            z0 = np.broadcast_to(pca_all["center"], z_in.shape).copy()
            return np.zeros((len(z_in), vocab.N), dtype=np.float64), z0, np.zeros((len(z_in), 0), dtype=np.float64)
        sub_p = slice_pca_subspace(pca_all, z_tr, pca_cols)
        pr = (z_in - sub_p["center"][None, :]) @ sub_p["axes"]
        u_tx = pr * (math.sqrt(e_v) / np.maximum(np.linalg.norm(pr, axis=1, keepdims=True), 1e-8))
        yv = ch_dict["H"][:, coords] * u_tx + ch_dict["noise"][:, coords]
        z_rec = reconstruct_pca_mmse(yv, ch_dict["H"][:, coords], ch_dict["sigma"], sub_p, e_v)
        with torch.inference_mode():
            ll_s, pl_s = [t.numpy().astype(np.float64) for t in sdec24(torch.from_numpy(z_rec.astype(np.float32)))]
        return logits_to_prior_free_ell(ll_s, pl_s, vocab, prior.log_emp_slot_prior), z_rec, u_tx

    def eval_prot_ell(tx_idx: np.ndarray, ch_dict: Dict[str, np.ndarray], coords: np.ndarray, cb: np.ndarray, smap: np.ndarray, C_tx: np.ndarray, e_p: float) -> Tuple[np.ndarray, np.ndarray]:
        d_p = len(coords)
        scb = cb * math.sqrt(e_p / float(d_p))
        m_tx = smap[tx_idx].astype(np.int32)
        x_p = scb[m_tx]
        yp = ch_dict["H"][:, coords] * x_p + ch_dict["noise"][:, coords]
        lch = -np.sum((yp[:, None, :] - ch_dict["H"][:, coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_dict["sigma"][:, None] ** 2))
        lch -= np.max(lch, axis=1, keepdims=True)
        ell_p = np.log(np.clip(np.exp(lch) @ C_tx.T, 1e-30, None))
        ell_p -= np.max(ell_p, axis=1, keepdims=True)
        return ell_p, x_p

    # Calibrate Static `B=24 C3 [16+8]` weights `(gv24, ap24, beta_star)` on `dev_cal`
    p24_c, v24_c = interleaved_placement_coords(24, 16)
    ell_v24_ca, _, _ = eval_vis_ell(z_ca, ch1_ca_24, v24_c, list(range(8)), 14.0)
    ell_p24_ca, _ = eval_prot_ell(tx_idx_ca, ch1_ca_24, p24_c, cb_16_256, vocab.c3_256, C_tx_c3_256, 10.0)

    def obj24(th: np.ndarray) -> float:
        gv, ap = float(np.exp(th[0])), float(np.exp(th[1]))
        pr = prior.posterior_from_ell(gv * ell_v24_ca + ap * ell_p24_ca, 0.0)
        return float(-np.mean(np.log(np.clip(pr[np.arange(len(true_ca)), true_ca], 1e-15, 1.0))))

    res24 = minimize(obj24, x0=np.zeros(2), method="Nelder-Mead", options={"maxiter": 90})
    gv24 = float(np.clip(np.exp(res24.x[0]), 0.10, 4.0))
    ap24 = float(np.clip(np.exp(res24.x[1]), 0.10, 4.0))

    beta_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    best_beta = max(
        beta_grid,
        key=lambda b: (
            round(float(np.mean(prior.posterior_from_ell(gv24 * ell_v24_ca + ap24 * ell_p24_ca, b).argmax(1) == true_ca)), 6),
            -float(-np.mean(np.log(np.clip(prior.posterior_from_ell(gv24 * ell_v24_ca + ap24 * ell_p24_ca, b)[np.arange(len(true_ca)), true_ca], 1e-15, 1.0)))),
        ),
    )

    # Phase-A Static `24`-Symbol Allocation Sweep for `II-1_Static_BestPhaseA_24sym` (`Gate II-2`)!
    p20_c, v4_c = interleaved_placement_coords(24, 20)
    p16_sub, p4_bpsk_sub = p20_c[:16], p20_c[16:]
    ell_v4_ca, _, _ = eval_vis_ell(z_ca, ch1_ca_24, v4_c, list(range(4)), 9.0)
    ell_p16_in20_ca, _ = eval_prot_ell(tx_idx_ca, ch1_ca_24, p16_sub, cb_16_256, vocab.c3_256, C_tx_c3_256, 10.0)
    # 4 BPSK symbols for 3rd RS syndrome in `[20+4]` (`E_3 = 5.0` -> `1.25` per BPSK bit)
    cb_bpsk4 = np.array([[1.0 if ((r >> b) & 1) else -1.0 for b in range(4)] for r in range(16)], dtype=np.float64)
    ell_p4_bpsk_ca, _ = eval_prot_ell(tx_idx_ca, ch1_ca_24, p4_bpsk_sub, cb_bpsk4, vocab.s3_rs, C_tx_rs3_16, 5.0)

    # `[24+0]` 3-RS (`16` NR at `E=16.0` + `8` ExtHamming at `E=8.0`)
    ell_24p0_12_ca, _ = eval_prot_ell(tx_idx_ca, ch1_ca_24, p24_c, cb_16_256, vocab.c3_256, C_tx_c3_256, 16.0)
    ell_24p0_3_ca, _ = eval_prot_ell(tx_idx_ca, ch1_ca_24, v24_c, cb_8_16, vocab.s3_rs, C_tx_rs3_16, 8.0)

    # `[8+16]` W4b (`8` ExtHamming at `E=6.0` + `16` visual at `E=18.0`)
    p8_c, v16_c = interleaved_placement_coords(24, 8)
    ell_v16_ca, _, _ = eval_vis_ell(z_ca, ch1_ca_24, v16_c, list(range(16)), 18.0)
    ell_p8_ca, _ = eval_prot_ell(tx_idx_ca, ch1_ca_24, p8_c, cb_8_16, vocab.w4b_16, C_tx_w4b_16, 6.0)

    static_sweep_ca = {
        "C3_16p8_Ep8_Ev16": None,
        "C3_16p8_Ep10_Ev14": 100.0 * float(np.mean(prior.posterior_from_ell(gv24 * ell_v24_ca + ap24 * ell_p24_ca, best_beta).argmax(1) == true_ca)),
        "C3_16p8_Ep12_Ev12": None,
        "3RS_24p0_DigitalOnly": 100.0 * float(np.mean(prior.posterior_from_ell(ap24 * (ell_24p0_12_ca + ell_24p0_3_ca), best_beta).argmax(1) == true_ca)),
        "3RS_BPSK4_20p4": 100.0 * float(np.mean(prior.posterior_from_ell(gv24 * ell_v4_ca + ap24 * (ell_p16_in20_ca + ell_p4_bpsk_ca), best_beta).argmax(1) == true_ca)),
        "W4b_8p16": 100.0 * float(np.mean(prior.posterior_from_ell(gv24 * ell_v16_ca + ap24 * ell_p8_ca, best_beta).argmax(1) == true_ca)),
    }
    for ep_c in (8.0, 12.0):
        ev_c = 24.0 - ep_c
        ev_l, _, _ = eval_vis_ell(z_ca, ch1_ca_24, v24_c, list(range(8)), ev_c)
        ep_l, _ = eval_prot_ell(tx_idx_ca, ch1_ca_24, p24_c, cb_16_256, vocab.c3_256, C_tx_c3_256, ep_c)
        static_sweep_ca[f"C3_16p8_Ep{int(ep_c)}_Ev{int(ev_c)}"] = 100.0 * float(
            np.mean(prior.posterior_from_ell(gv24 * ev_l + ap24 * ep_l, best_beta).argmax(1) == true_ca)
        )
    locked_best_static_key = max(static_sweep_ca.keys(), key=lambda k: float(static_sweep_ca[k]))  # type: ignore[arg-type]

    # 4. Calibrate Shortened Packet-1 (`B_1 = 19`: `16` `C3` at `E_p1=10.0` + `3` visual PCA at `E_v1=9.0`) & Slot-2 Increment Weight `alpha_inc*`!
    ch1_ca_19 = {
        "H": ch1_ca_24["H"][:, :B1_SYMBOLS].copy(),
        "noise": ch1_ca_24["noise"][:, :B1_SYMBOLS].copy(),
        "sigma": ch1_ca_24["sigma"].copy(),
    }
    p19_c, v19_c = interleaved_placement_coords(B1_SYMBOLS, 16)
    ell_v19_ca, zrec19_ca, _ = eval_vis_ell(z_ca, ch1_ca_19, v19_c, [0, 1, 2], E_VIS1)
    ell_p19_ca, _ = eval_prot_ell(tx_idx_ca, ch1_ca_19, p19_c, cb_16_256, vocab.c3_256, C_tx_c3_256, E_PROT1)

    def obj19(th: np.ndarray) -> float:
        gv, ap = float(np.exp(th[0])), float(np.exp(th[1]))
        pr = prior.posterior_from_ell(gv * ell_v19_ca + ap * ell_p19_ca, 0.0)
        return float(-np.mean(np.log(np.clip(pr[np.arange(len(true_ca)), true_ca], 1e-15, 1.0))))

    res19 = minimize(obj19, x0=np.zeros(2), method="Nelder-Mead", options={"maxiter": 90})
    gv19 = float(np.clip(np.exp(res19.x[0]), 0.10, 4.0))
    ap19 = float(np.clip(np.exp(res19.x[1]), 0.10, 4.0))
    ell_pkt1_ca = gv19 * ell_v19_ca + ap19 * ell_p19_ca
    probs_pkt1_ca = prior.posterior_from_ell(ell_pkt1_ca, best_beta)

    # Estimate Slot-2 16x16 syndrome channel confusion kernel `Q2_slot2_16x16` & `p_deliver_given_nack` on `dev_cal`!
    p_deliver_ca = 1.0 - float(np.mean(fb_ca["flip_if_1"]))
    scb8 = cb_8_16 * math.sqrt(E_INC / float(B_INC_SYMBOLS))
    s3_tx_ca = vocab.s3_rs[tx_idx_ca]
    y2_probe = ch2_ca_fast["H"] * scb8[s3_tx_ca] + ch2_ca_fast["noise"]
    ll_probe = -np.sum((y2_probe[:, None, :] - ch2_ca_fast["H"][:, None, :] * scb8[None, :, :]) ** 2, axis=2) / (2.0 * (ch2_ca_fast["sigma"][:, None] ** 2))
    q_soft_probe = softmax(ll_probe, axis=1)
    emp_s3_acc = float(np.mean(q_soft_probe.argmax(1) == vocab.s3_rs[true_ca]))
    p_eff_diag = p_deliver_ca * max(emp_s3_acc, 0.25) + (1.0 - p_deliver_ca) * (1.0 / 16.0)
    Q2_kernel = np.full((16, 16), (1.0 - p_eff_diag) / 15.0, dtype=np.float64)
    np.fill_diagonal(Q2_kernel, p_eff_diag)

    uncert_ca, voi_ca, m3_ca = compute_topk_posterior_voi_and_m3_mass(probs_pkt1_ca, vocab, Q2_kernel)
    snr1_ca = np.mean((ch1_ca_19["H"] / ch1_ca_19["sigma"][:, None]) ** 2, axis=1)
    csi_bad_ca = -snr1_ca

    # `II-9` OCR / Visual-branch uncertainty score on `dev_cal`
    if ocr_render_bundle is not None:
        dec1_ca = probs_pkt1_ca.argmax(axis=1)
        ql_h_ca = np.zeros((len(z_ca), 3), dtype=np.float32)
        M_h_ca = np.zeros((len(z_ca), 4, 11), dtype=np.float32)
        for ii, di in enumerate(dec1_ca.tolist()):
            s_d = vocab.strings[int(di)]
            ql_h_ca[ii, len(s_d) - 2] = 1.0
            for jj in range(4):
                M_h_ca[ii, jj, int(s_d[jj]) if jj < len(s_d) else 10] = 1.0
        with torch.inference_mode():
            zt1 = torch.from_numpy(zrec19_ca.astype(np.float32))
            qlt1 = torch.from_numpy(ql_h_ca)
            Mt1 = torch.from_numpy(M_h_ca)
            u8_1 = (ocr_render_bundle["rend_h"](zt1, Mt1, qlt1, ocr_render_bundle["lay_net"](zt1, qlt1)).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
            xt1 = torch.from_numpy(u8_1).permute(0, 3, 1, 2).float() / 255.0
            llo, plo = [t.numpy().astype(np.float64) for t in ocr_render_bundle["ocr_b"](xt1)]
        if vocab.min_L == 3:
            llo = llo[:, 1:3]
        ell_ocr_ca = logits_to_prior_free_ell(llo, plo, vocab, np.zeros(vocab.N))
        p_ocr_ca = np.exp(ell_ocr_ca - logsumexp(ell_ocr_ca, axis=1, keepdims=True))
        ocr_unc_ca = 1.0 - np.max(p_ocr_ca, axis=1)
    else:
        p_vis1_ca = prior.posterior_from_ell(gv19 * ell_v19_ca, 0.0)
        ocr_unc_ca = 1.0 - np.max(p_vis1_ca, axis=1)

    rng_rand_ca = np.random.default_rng(seed_base + 777)
    rand_score_ca = rng_rand_ca.uniform(0.0, 1.0, size=len(z_ca))

    tau_disc = lock_quantile_threshold(uncert_ca, TARGET_INTENDED_RHO)
    tau_voi = lock_quantile_threshold(voi_ca, TARGET_INTENDED_RHO)
    tau_csi = lock_quantile_threshold(csi_bad_ca, TARGET_INTENDED_RHO)
    tau_ocr = lock_quantile_threshold(ocr_unc_ca, TARGET_INTENDED_RHO)
    # Lock `M_3(Y_1)` high-collision stratum threshold at 65th percentile of `dev_cal` (`top 35%` distance-3 collision cases)!
    tau_m3_high = float(np.quantile(m3_ca, 0.65))

    # Calibrate Slot-2 16-state syndrome log-likelihood scale `alpha_inc*` on `dev_cal` (`II-13`)
    dec_fb_ca = execute_causal_noisy_feedback_decisions(uncert_ca, tau_disc, fb_ca)
    ell_rs3_ca, _ = slot2_presence_aware_16state_loglik(
        dec_fb_ca["u_rx"], dec_fb_ca["a_tx"], vocab.s3_rs[tx_idx_ca], cb_8_16, C_tx_rs3_16, ch2_ca_fast, p_deliver_ca  # type: ignore[arg-type]
    )
    alpha_inc_grid = [0.50, 0.75, 1.00, 1.25, 1.60, 2.00]
    alpha_inc_star = max(
        alpha_inc_grid,
        key=lambda a: (
            round(float(np.mean(prior.posterior_from_ell(ell_pkt1_ca + a * ell_rs3_ca, best_beta).argmax(1) == true_ca)), 6),
            -float(-np.mean(np.log(np.clip(prior.posterior_from_ell(ell_pkt1_ca + a * ell_rs3_ca, best_beta)[np.arange(len(true_ca)), true_ca], 1e-15, 1.0)))),
        ),
    )

    # Compare `II-10` GenSemHARQ variants on `dev_cal` using the same receiver-observable Slot-2 energy detector
    # `(u_rx == 1) & (snr2_stat > 14.5)` used in Phase-B evaluation (`0` oracle access to `a_tx`!).
    # Note: Historical pre-evaluation `dev_cal_selection_lock.json` evaluated `(u_rx == 1) & (a_tx == 1)` on `dev_cal`,
    # which selected `complementary_pca11` across all 3 datasets (reconciled in `r025_stage5_forensic_addendum.json`).
    def eval_gensem_variant_ca(variant: str) -> float:
        a_tx = dec_fb_ca["a_tx"]  # type: ignore[assignment]
        u_rx = dec_fb_ca["u_rx"]  # type: ignore[assignment]
        ell_out = ell_pkt1_ca.copy()
        if variant == "complementary_pca11":
            sub11 = slice_pca_subspace(pca_all, z_tr, list(range(11)))
            pr3 = (z_ca - sub11["center"][None, :]) @ sub11["axes"][:, :3]
            u3 = pr3 * (math.sqrt(E_VIS1) / np.maximum(np.linalg.norm(pr3, axis=1, keepdims=True), 1e-8))
            pr8 = (z_ca - sub11["center"][None, :]) @ sub11["axes"][:, 3:11]
            u8 = pr8 * (math.sqrt(E_INC) / np.maximum(np.linalg.norm(pr8, axis=1, keepdims=True), 1e-8))
            y3 = ch1_ca_19["H"][:, v19_c] * u3 + ch1_ca_19["noise"][:, v19_c]
            y8 = ch2_ca_fast["H"] * (a_tx[:, None].astype(np.float64) * u8) + ch2_ca_fast["noise"]
            snr2_stat_ca = np.sum((y8 / ch2_ca_fast["sigma"][:, None]) ** 2, axis=1)
            use_m = (u_rx == 1) & (snr2_stat_ca > 14.5)
            if not np.any(use_m):
                return 100.0 * float(np.mean(prior.posterior_from_ell(ell_out, best_beta).argmax(1) == true_ca))
            y11 = np.concatenate([y3, y8], axis=1)
            H11 = np.concatenate([ch1_ca_19["H"][:, v19_c], ch2_ca_fast["H"]], axis=1)
            z11 = reconstruct_pca_mmse(y11, H11, ch1_ca_19["sigma"], sub11, E_VIS1 + E_INC)
        else:
            # Repeat PCA axes `[0,1,2,0,1,2,0,1]` with erasure-aware MRC!
            sub3 = slice_pca_subspace(pca_all, z_tr, [0, 1, 2])
            pr3 = (z_ca - sub3["center"][None, :]) @ sub3["axes"]
            u3 = pr3 * (math.sqrt(E_VIS1) / np.maximum(np.linalg.norm(pr3, axis=1, keepdims=True), 1e-8))
            rep_cols = [0, 1, 2, 0, 1, 2, 0, 1]
            u8_rep = u3[:, rep_cols] * (math.sqrt(E_INC) / np.maximum(np.linalg.norm(u3[:, rep_cols], axis=1, keepdims=True), 1e-8))
            y3 = ch1_ca_19["H"][:, v19_c] * u3 + ch1_ca_19["noise"][:, v19_c]
            y8 = ch2_ca_fast["H"] * (a_tx[:, None].astype(np.float64) * u8_rep) + ch2_ca_fast["noise"]
            snr2_stat_ca = np.sum((y8 / ch2_ca_fast["sigma"][:, None]) ** 2, axis=1)
            use_m = (u_rx == 1) & (snr2_stat_ca > 14.5)
            if not np.any(use_m):
                return 100.0 * float(np.mean(prior.posterior_from_ell(ell_out, best_beta).argmax(1) == true_ca))
            # MRC back onto 3 coords
            num3 = ch1_ca_19["H"][:, v19_c] * y3
            den3 = (ch1_ca_19["H"][:, v19_c] ** 2)
            scale_r = math.sqrt(E_INC / 8.0) / math.sqrt(E_VIS1 / 3.0)
            for c_i, rc in enumerate(rep_cols):
                num3[:, rc] += (ch2_ca_fast["H"][:, c_i] * scale_r) * y8[:, c_i]
                den3[:, rc] += (ch2_ca_fast["H"][:, c_i] * scale_r) ** 2
            H_mrc = np.sqrt(np.maximum(den3, 1e-8))
            y_mrc = num3 / H_mrc
            z11 = reconstruct_pca_mmse(y_mrc, H_mrc, ch1_ca_19["sigma"], sub3, E_VIS1)
        with torch.inference_mode():
            ll_m, pl_m = [t.numpy().astype(np.float64) for t in sdec24(torch.from_numpy(z11.astype(np.float32)))]
        ell_vm = logits_to_prior_free_ell(ll_m, pl_m, vocab, prior.log_emp_slot_prior)
        ell_out[use_m] = gv19 * ell_vm[use_m] + ap19 * ell_p19_ca[use_m]
        return 100.0 * float(np.mean(prior.posterior_from_ell(ell_out, best_beta).argmax(1) == true_ca))

    em_comp11 = eval_gensem_variant_ca("complementary_pca11")
    em_repmrc = eval_gensem_variant_ca("repeat_mrc3")
    locked_gensem_variant = "complementary_pca11" if em_comp11 >= em_repmrc else "repeat_mrc3"

    return {
        "ds_key": ds_key,
        "vocab": vocab,
        "prior": prior,
        "z_tr": z_tr,
        "pca_all": pca_all,
        "oof_conf": oof_conf,
        "fold_recs": fold_recs,
        "C_tx": {
            "c3_256": C_tx_c3_256,
            "w4b_16": C_tx_w4b_16,
            "rs3_16": C_tx_rs3_16,
            "hash4_16": C_tx_hash4_16,
            "lin4_16": C_tx_lin4_16,
            "idx_bits01": idx_bits01,
            "p1_idx_bits_oof": p1_idx_bits_oof,
        },
        "seq_head": seq_head,
        "enc24": enc24,
        "sdec24": sdec24,
        "ocr_render_bundle": ocr_render_bundle,
        "Q2_kernel": Q2_kernel,
        "lock": {
            "gv24": gv24,
            "ap24": ap24,
            "locked_beta_star": best_beta,
            "static_24sym_dev_cal_sweep": static_sweep_ca,
            "locked_II1_best_static_24sym": locked_best_static_key,
            "gv19": gv19,
            "ap19": ap19,
            "alpha_inc_star": alpha_inc_star,
            "p_deliver_given_nack_cal": p_deliver_ca,
            "emp_slot2_s3_acc_cal": emp_s3_acc,
            "target_intended_rho": TARGET_INTENDED_RHO,
            "tau_disc_locked": tau_disc,
            "tau_voi_locked": tau_voi,
            "tau_csi_locked": tau_csi,
            "tau_ocr_locked": tau_ocr,
            "tau_m3_high_65pct_locked": tau_m3_high,
            "locked_II10_gensem_variant": locked_gensem_variant,
            "II10_dev_cal_variants_em_pct": {"complementary_pca11": em_comp11, "repeat_mrc3": em_repmrc},
        },
    }


def evaluate_dataset_16_arms_phase_b(
    bundle: Dict[str, object],
    ev_rgb_u8: np.ndarray,
    ev_lens: np.ndarray,
    ev_pad: np.ndarray,
    r001_reader: nn.Module,
    cb_8_16: np.ndarray,
    cb_16_256: np.ndarray,
    seed_base: int,
    fading_mode: str,
    fb_noise_sigma: float = 0.62,
) -> Dict[str, object]:
    vocab: MultiDigitVocabSpec = bundle["vocab"]  # type: ignore[assignment]
    prior: SmoothedDomainPrior = bundle["prior"]  # type: ignore[assignment]
    pca_all: Dict[str, np.ndarray] = bundle["pca_all"]  # type: ignore[assignment]
    z_tr: np.ndarray = bundle["z_tr"]  # type: ignore[assignment]
    C_tx = bundle["C_tx"]  # type: ignore[assignment]
    lk = bundle["lock"]  # type: ignore[assignment]

    ev_strs = ["".join(str(ev_pad[i, j]) for j in range(int(ev_lens[i]))) for i in range(len(ev_lens))]
    true_ev = np.array([vocab.str_to_idx[s] for s in ev_strs], dtype=np.int32)
    N = len(true_ev)

    x_ev = torch.from_numpy(ev_rgb_u8).permute(0, 3, 1, 2).float() / 255.0
    F_ev = r021_exp1.extract_fc_tokens(r001_reader, x_ev)
    low_ev = F.adaptive_avg_pool2d(x_ev, (8, 16)).flatten(1)
    with torch.inference_mode():
        ll_tx, pl_tx = [t.numpy().astype(np.float64) for t in bundle["seq_head"](F_ev)]  # type: ignore[operator]
        z_ev = bundle["enc24"](F_ev, low_ev).numpy().astype(np.float64)  # type: ignore[operator]
    ell_tx = logits_to_prior_free_ell(ll_tx, pl_tx, vocab, prior.log_emp_slot_prior)
    tx_idx = ell_tx.argmax(axis=1).astype(np.int32)

    ch1_24 = r021_exp1.simulate_plate_channel(N, 24, True, seed_base + 201 + 22)
    ch2_8 = simulate_slot2_channel(ch1_24, B_INC_SYMBOLS, fading_mode, seed_base + 401 + 22)
    fb_ev = simulate_reverse_1bit_bpsk_feedback(N, fb_noise_sigma, seed_base + 601 + 22)

    gv24, ap24, beta_s = float(lk["gv24"]), float(lk["ap24"]), float(lk["locked_beta_star"])  # type: ignore[index]
    gv19, ap19, a_inc = float(lk["gv19"]), float(lk["ap19"]), float(lk["alpha_inc_star"])  # type: ignore[index]
    p_del = 1.0 if fb_noise_sigma <= 0.0 else float(lk["p_deliver_given_nack_cal"])  # type: ignore[index]

    def eval_vis(ch_d: Dict[str, np.ndarray], coords: np.ndarray, cols: List[int], ev_e: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(coords) == 0:
            return np.zeros((N, vocab.N), dtype=np.float64), np.broadcast_to(pca_all["center"], z_ev.shape).copy(), np.zeros((N, 0))
        sp = slice_pca_subspace(pca_all, z_tr, cols)
        pr = (z_ev - sp["center"][None, :]) @ sp["axes"]
        u = pr * (math.sqrt(ev_e) / np.maximum(np.linalg.norm(pr, axis=1, keepdims=True), 1e-8))
        yv = ch_d["H"][:, coords] * u + ch_d["noise"][:, coords]
        zr = reconstruct_pca_mmse(yv, ch_d["H"][:, coords], ch_d["sigma"], sp, ev_e)
        with torch.inference_mode():
            lls, pls = [t.numpy().astype(np.float64) for t in bundle["sdec24"](torch.from_numpy(zr.astype(np.float32)))]  # type: ignore[operator]
        return logits_to_prior_free_ell(lls, pls, vocab, prior.log_emp_slot_prior), zr, u

    def eval_prot(ch_d: Dict[str, np.ndarray], coords: np.ndarray, cb: np.ndarray, smap: np.ndarray, C_m: np.ndarray, ep_e: float) -> Tuple[np.ndarray, np.ndarray]:
        dp = len(coords)
        scb = cb * math.sqrt(ep_e / float(dp))
        mt = smap[tx_idx].astype(np.int32)
        xp = scb[mt]
        yp = ch_d["H"][:, coords] * xp + ch_d["noise"][:, coords]
        lch = -np.sum((yp[:, None, :] - ch_d["H"][:, coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_d["sigma"][:, None] ** 2))
        lch -= np.max(lch, axis=1, keepdims=True)
        ep = np.log(np.clip(np.exp(lch) @ C_m.T, 1e-30, None))
        ep -= np.max(ep, axis=1, keepdims=True)
        return ep, xp

    arms_pred: Dict[str, np.ndarray] = {}
    arms_b_item: Dict[str, np.ndarray] = {}
    arms_e_item: Dict[str, np.ndarray] = {}
    arms_audit: Dict[str, Dict[str, object]] = {}

    def register_static(name: str, ell_tot: np.ndarray, x_frame: np.ndarray, b_fixed: int = 24) -> None:
        fe = np.sum(x_frame ** 2, axis=1)
        e_err = float(np.max(np.abs(fe - float(b_fixed))))
        assert e_err < 1e-10 and x_frame.shape[1] == b_fixed
        pr = prior.posterior_from_ell(ell_tot, beta_s)
        arms_pred[name] = pr.argmax(axis=1).astype(np.int32)
        arms_b_item[name] = np.full(N, float(b_fixed), dtype=np.float64)
        arms_e_item[name] = fe
        arms_audit[name] = {
            "n_items": N,
            "empirical_B_bar_symbols": float(b_fixed),
            "empirical_E_bar_energy": float(np.mean(fe)),
            "max_abs_frame_energy_err": e_err,
            "strict_le_24p0000_verified": bool(b_fixed <= 24),
        }

    # --- II-0: Static `[16+8]` (`E_p=10, E_v=14`) ---
    p24_c, v24_c = interleaved_placement_coords(24, 16)
    ev24, _, u24 = eval_vis(ch1_24, v24_c, list(range(8)), 14.0)
    ep24, xp24 = eval_prot(ch1_24, p24_c, cb_16_256, vocab.c3_256, C_tx["c3_256"], 10.0)  # type: ignore[index]
    xf0 = np.zeros((N, 24), dtype=np.float64)
    xf0[:, p24_c], xf0[:, v24_c] = xp24, u24
    register_static("II0_Static_C3_16p8", gv24 * ev24 + ap24 * ep24, xf0, 24)

    # --- II-2: Static `[24+0]` 3-RS Digital-Only (`16` NR at `E=16` + `8` ExtHamming at `E=8`) ---
    ep24_12, xp24_12 = eval_prot(ch1_24, p24_c, cb_16_256, vocab.c3_256, C_tx["c3_256"], 16.0)  # type: ignore[index]
    ep24_3, xp24_3 = eval_prot(ch1_24, v24_c, cb_8_16, vocab.s3_rs, C_tx["rs3_16"], 8.0)  # type: ignore[index]
    xf2 = np.zeros((N, 24), dtype=np.float64)
    xf2[:, p24_c], xf2[:, v24_c] = xp24_12, xp24_3
    register_static("II2_Static_3RS_24p0_PriorVis", ap24 * (ep24_12 + ep24_3), xf2, 24)

    # --- II-3: Static Interleaved `[20+4]` (`16` NR + `4` BPSK 3rd RS + `4` Visual, `E=10+5+9=24`) ---
    p20_c, v4_c = interleaved_placement_coords(24, 20)
    p16_sub, p4_sub = p20_c[:16], p20_c[16:]
    ev4, _, u4 = eval_vis(ch1_24, v4_c, list(range(4)), 9.0)
    ep16_in20, xp16_in20 = eval_prot(ch1_24, p16_sub, cb_16_256, vocab.c3_256, C_tx["c3_256"], 10.0)  # type: ignore[index]
    cb_bpsk4 = np.array([[1.0 if ((r >> b) & 1) else -1.0 for b in range(4)] for r in range(16)], dtype=np.float64)
    ep4_bpsk, xp4_bpsk = eval_prot(ch1_24, p4_sub, cb_bpsk4, vocab.s3_rs, C_tx["rs3_16"], 5.0)  # type: ignore[index]
    xf3 = np.zeros((N, 24), dtype=np.float64)
    xf3[:, p16_sub], xf3[:, p4_sub], xf3[:, v4_c] = xp16_in20, xp4_bpsk, u4
    register_static("II3_Static_3RS_BPSK4_20p4", gv24 * ev4 + ap24 * (ep16_in20 + ep4_bpsk), xf3, 24)

    # --- II-1: Best Phase-A `dev_cal`-Selected Static `24`-Symbol Allocation ---
    best_st_k = str(lk["locked_II1_best_static_24sym"])  # type: ignore[index]
    if best_st_k == "C3_16p8_Ep10_Ev14":
        register_static("II1_Static_BestPhaseA_24sym", gv24 * ev24 + ap24 * ep24, xf0, 24)
    elif best_st_k == "3RS_24p0_DigitalOnly":
        register_static("II1_Static_BestPhaseA_24sym", ap24 * (ep24_12 + ep24_3), xf2, 24)
    elif best_st_k == "3RS_BPSK4_20p4":
        register_static("II1_Static_BestPhaseA_24sym", gv24 * ev4 + ap24 * (ep16_in20 + ep4_bpsk), xf3, 24)
    elif best_st_k == "W4b_8p16":
        p8_c, v16_c = interleaved_placement_coords(24, 8)
        ev16, _, u16 = eval_vis(ch1_24, v16_c, list(range(16)), 18.0)
        ep8, xp8 = eval_prot(ch1_24, p8_c, cb_8_16, vocab.w4b_16, C_tx["w4b_16"], 6.0)  # type: ignore[index]
        xf1 = np.zeros((N, 24), dtype=np.float64)
        xf1[:, p8_c], xf1[:, v16_c] = xp8, u16
        register_static("II1_Static_BestPhaseA_24sym", gv24 * ev16 + ap24 * ep8, xf1, 24)
    else:
        ep_val = 8.0 if "Ep8" in best_st_k else 12.0
        ev_val = 24.0 - ep_val
        ev_s, _, us = eval_vis(ch1_24, v24_c, list(range(8)), ev_val)
        ep_s, xps = eval_prot(ch1_24, p24_c, cb_16_256, vocab.c3_256, C_tx["c3_256"], ep_val)  # type: ignore[index]
        xf1 = np.zeros((N, 24), dtype=np.float64)
        xf1[:, p24_c], xf1[:, v24_c] = xps, us
        register_static("II1_Static_BestPhaseA_24sym", gv24 * ev_s + ap24 * ep_s, xf1, 24)

    # --- II-4: Static Two-Slot No-Feedback `[16+8]` Time-Diversity Control (`16` prot in Slot 1 + `8` vis in Slot 2!) ---
    ch1_16 = {"H": ch1_24["H"][:, :16], "noise": ch1_24["noise"][:, :16], "sigma": ch1_24["sigma"]}
    ep16_s1, xp16_s1 = eval_prot(ch1_16, np.arange(16), cb_16_256, vocab.c3_256, C_tx["c3_256"], 10.0)  # type: ignore[index]
    ev8_s2, _, u8_s2 = eval_vis(ch2_8, np.arange(8), list(range(8)), 14.0)
    register_static("II4_Static_TwoSlot_NoFeedback_16p8", gv24 * ev8_s2 + ap24 * ep16_s1, np.concatenate([xp16_s1, u8_s2], axis=1), 24)

    # --- II-5: Static `24`-Symbol Full-Index Short Block Code (`3x ExtHamming(8,4)` or `2x ExtHamming(8,4) + 8 BPSK`) ---
    idx_bits01: np.ndarray = C_tx["idx_bits01"]  # type: ignore[index]
    p1_bits_oof: np.ndarray = C_tx["p1_idx_bits_oof"]  # type: ignore[index]
    n_ib = idx_bits01.shape[1]
    tx_bits = idx_bits01[tx_idx]  # (N, n_ib)
    xf5 = np.zeros((N, 24), dtype=np.float64)
    bit_p1_rx = np.zeros((N, n_ib), dtype=np.float64)
    if n_ib == 16:
        # 12 high-order index bits encoded via 3 interleaved `ExtHamming(8,4,d=4)` blocks (`24` symbols, `E=24`) + 4 LSBs prior
        # Wait: encode ALL 12 MSBs `[4..15]` via 3x `ExtHamming(8,4,d=4)` (`24` symbols, `E=24.0000`)!
        for blk_k in range(3):
            nib_val = (
                tx_bits[:, 4 + 4 * blk_k]
                + 2 * tx_bits[:, 5 + 4 * blk_k]
                + 4 * tx_bits[:, 6 + 4 * blk_k]
                + 8 * tx_bits[:, 7 + 4 * blk_k]
            )
            coords_k = np.arange(blk_k, 24, 3)  # interleaved across frame!
            xf5[:, coords_k] = cb_8_16[nib_val]
            yk = ch1_24["H"][:, coords_k] * xf5[:, coords_k] + ch1_24["noise"][:, coords_k]
            llk = -np.sum((yk[:, None, :] - ch1_24["H"][:, coords_k][:, None, :] * cb_8_16[None, :, :]) ** 2, axis=2) / (2.0 * (ch1_24["sigma"][:, None] ** 2))
            pk = softmax(llk, axis=1)  # (N, 16)
            for b_off in range(4):
                mask_b1 = np.array([((m >> b_off) & 1) == 1 for m in range(16)], dtype=np.float64)
                bit_p1_rx[:, 4 + 4 * blk_k + b_off] = np.clip(pk @ mask_b1, 1e-6, 1.0 - 1e-6)
        active_bit_cols = list(range(4, 16))
    else:
        # `n_ib == 17` (`99,900`): `2x ExtHamming(8,4,d=4)` for 8 MSBs `[9..16]` (`16` symbols) + `8` BPSK for bits `[1..8]` (`8` symbols) = `24` symbols!
        for blk_k in range(2):
            nib_val = (
                tx_bits[:, 9 + 4 * blk_k]
                + 2 * tx_bits[:, 10 + 4 * blk_k]
                + 4 * tx_bits[:, 11 + 4 * blk_k]
                + 8 * tx_bits[:, 12 + 4 * blk_k]
            )
            coords_k = np.arange(blk_k, 16, 2)
            xf5[:, coords_k] = cb_8_16[nib_val]
            yk = ch1_24["H"][:, coords_k] * xf5[:, coords_k] + ch1_24["noise"][:, coords_k]
            llk = -np.sum((yk[:, None, :] - ch1_24["H"][:, coords_k][:, None, :] * cb_8_16[None, :, :]) ** 2, axis=2) / (2.0 * (ch1_24["sigma"][:, None] ** 2))
            pk = softmax(llk, axis=1)
            for b_off in range(4):
                mask_b1 = np.array([((m >> b_off) & 1) == 1 for m in range(16)], dtype=np.float64)
                bit_p1_rx[:, 9 + 4 * blk_k + b_off] = np.clip(pk @ mask_b1, 1e-6, 1.0 - 1e-6)
        coords_raw = np.arange(16, 24)
        xf5[:, coords_raw] = np.where(tx_bits[:, 1:9] == 1, 1.0, -1.0)
        yr = ch1_24["H"][:, coords_raw] * xf5[:, coords_raw] + ch1_24["noise"][:, coords_raw]
        llr_r = 2.0 * ch1_24["H"][:, coords_raw] * yr / (ch1_24["sigma"][:, None] ** 2)
        bit_p1_rx[:, 1:9] = 1.0 / (1.0 + np.exp(-np.clip(llr_r, -30.0, 30.0)))
        active_bit_cols = list(range(1, 17))

    # Combine channel bit posteriors with OOF forward bit emission probabilities `p1_bits_oof`
    log_b1 = np.log(np.clip(bit_p1_rx[:, active_bit_cols], 1e-6, 1.0 - 1e-6))
    log_b0 = np.log(np.clip(1.0 - bit_p1_rx[:, active_bit_cols], 1e-6, 1.0 - 1e-6))
    q_oof_sub = p1_bits_oof[:, active_bit_cols]
    # Exact Bayes factor per bit `(P(y_b | b_tx=1)*P(b_tx=1|s) + P(y_b | b_tx=0)*P(b_tx=0|s))` (up to uniform bit prior `0.5`)
    ell_ii5 = np.zeros((N, vocab.N), dtype=np.float64)
    for c_pos in range(len(active_bit_cols)):
        w1 = np.exp(log_b1[:, c_pos : c_pos + 1])
        w0 = np.exp(log_b0[:, c_pos : c_pos + 1])
        ell_ii5 += np.log(np.clip(w1 * q_oof_sub[None, :, c_pos] + w0 * (1.0 - q_oof_sub[None, :, c_pos]), 1e-20, None))
    ell_ii5 -= np.max(ell_ii5, axis=1, keepdims=True)
    register_static("II5_Static_FullIndex_ShortCode_24p0", ap24 * ell_ii5, xf5, 24)

    # --- II-6: Shortened Packet-1 Base Only (`B_1 = 19`: `16` C3 + `3` Visual, `0` Feedback, `0` Increment) ---
    ch1_19 = {"H": ch1_24["H"][:, :B1_SYMBOLS], "noise": ch1_24["noise"][:, :B1_SYMBOLS], "sigma": ch1_24["sigma"]}
    p19_c, v19_c = interleaved_placement_coords(B1_SYMBOLS, 16)
    ev19, zrec19, u19 = eval_vis(ch1_19, v19_c, [0, 1, 2], E_VIS1)
    ep19, xp19 = eval_prot(ch1_19, p19_c, cb_16_256, vocab.c3_256, C_tx["c3_256"], E_PROT1)  # type: ignore[index]
    xf6 = np.zeros((N, B1_SYMBOLS), dtype=np.float64)
    xf6[:, p19_c], xf6[:, v19_c] = xp19, u19
    ell_pkt1 = gv19 * ev19 + ap19 * ep19
    register_static("II6_Packet1_Base_16p3_19sym", ell_pkt1, xf6, B1_SYMBOLS)

    probs_pkt1 = prior.posterior_from_ell(ell_pkt1, beta_s)
    uncert_ev, voi_ev, m3_ev = compute_topk_posterior_voi_and_m3_mass(probs_pkt1, vocab, bundle["Q2_kernel"])  # type: ignore[arg-type]
    csi_bad_ev = -np.mean((ch1_19["H"] / ch1_19["sigma"][:, None]) ** 2, axis=1)

    if bundle["ocr_render_bundle"] is not None:
        orb = bundle["ocr_render_bundle"]  # type: ignore[assignment]
        dec1_ev = probs_pkt1.argmax(axis=1)
        ql_h = np.zeros((N, 3), dtype=np.float32)
        M_h = np.zeros((N, 4, 11), dtype=np.float32)
        for ii, di in enumerate(dec1_ev.tolist()):
            sd = vocab.strings[int(di)]
            ql_h[ii, len(sd) - 2] = 1.0
            for jj in range(4):
                M_h[ii, jj, int(sd[jj]) if jj < len(sd) else 10] = 1.0
        with torch.inference_mode():
            zt1 = torch.from_numpy(zrec19.astype(np.float32))
            qlt1 = torch.from_numpy(ql_h)
            Mt1 = torch.from_numpy(M_h)
            u8_1 = (orb["rend_h"](zt1, Mt1, qlt1, orb["lay_net"](zt1, qlt1)).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
            xt1 = torch.from_numpy(u8_1).permute(0, 3, 1, 2).float() / 255.0
            llo, plo = [t.numpy().astype(np.float64) for t in orb["ocr_b"](xt1)]
        if vocab.min_L == 3:
            llo = llo[:, 1:3]
        ell_ocr = logits_to_prior_free_ell(llo, plo, vocab, np.zeros(vocab.N))
        p_ocr = np.exp(ell_ocr - logsumexp(ell_ocr, axis=1, keepdims=True))
        ocr_unc_ev = 1.0 - np.max(p_ocr, axis=1)
    else:
        p_vis1 = prior.posterior_from_ell(gv19 * ev19, 0.0)
        ocr_unc_ev = 1.0 - np.max(p_vis1, axis=1)

    rng_rand_ev = np.random.default_rng(seed_base + 888)
    rand_score_ev = rng_rand_ev.uniform(0.0, 1.0, size=N)
    tau_rand_locked = 1.0 - float(lk["target_intended_rho"])  # type: ignore[index]

    # Execute causal noisy-feedback decisions for all 5 trigger families!
    fb_rand = execute_causal_noisy_feedback_decisions(rand_score_ev, tau_rand_locked, fb_ev)
    fb_csi = execute_causal_noisy_feedback_decisions(csi_bad_ev, float(lk["tau_csi_locked"]), fb_ev)  # type: ignore[index]
    fb_ocr = execute_causal_noisy_feedback_decisions(ocr_unc_ev, float(lk["tau_ocr_locked"]), fb_ev)  # type: ignore[index]
    fb_disc = execute_causal_noisy_feedback_decisions(uncert_ev, float(lk["tau_disc_locked"]), fb_ev)  # type: ignore[index]
    fb_voi = execute_causal_noisy_feedback_decisions(voi_ev, float(lk["tau_voi_locked"]), fb_ev)  # type: ignore[index]

    def register_harq_16state(arm_name: str, fb_dec: Dict[str, object], smap16: np.ndarray, C16: np.ndarray) -> None:
        ell2, e2_err = slot2_presence_aware_16state_loglik(
            fb_dec["u_rx"], fb_dec["a_tx"], smap16[tx_idx], cb_8_16, C16, ch2_8, p_del  # type: ignore[arg-type]
        )
        pr = prior.posterior_from_ell(ell_pkt1 + a_inc * ell2, beta_s)
        arms_pred[arm_name] = pr.argmax(axis=1).astype(np.int32)
        arms_b_item[arm_name] = fb_dec["b_item"]  # type: ignore[assignment]
        arms_e_item[arm_name] = fb_dec["e_item"]  # type: ignore[assignment]
        arms_audit[arm_name] = {**fb_dec["audit"], "max_abs_slot2_tx_energy_err": e2_err}  # type: ignore[dict-item]

    # --- II-7, II-8, II-9, II-12, II-12b, II-13, II-14 ---
    register_harq_16state("II7_HARQ_RandomTrigger_3rdRS", fb_rand, vocab.s3_rs, C_tx["rs3_16"])  # type: ignore[index]
    register_harq_16state("II8_HARQ_CSIOnlyTrigger_3rdRS", fb_csi, vocab.s3_rs, C_tx["rs3_16"])  # type: ignore[index]
    register_harq_16state("II9_HARQ_OCRTrigger_3rdRS", fb_ocr, vocab.s3_rs, C_tx["rs3_16"])  # type: ignore[index]
    register_harq_16state("II12_HARQ_DiscTrigger_4BitRandomHash", fb_disc, vocab.hash4_rand, C_tx["hash4_16"])  # type: ignore[index]
    register_harq_16state("II12b_HARQ_DiscTrigger_NonMDSLinearGF16", fb_disc, vocab.lin4_non_mds, C_tx["lin4_16"])  # type: ignore[index]
    register_harq_16state("II13_HARQ_DiscTrigger_3rdRS", fb_disc, vocab.s3_rs, C_tx["rs3_16"])  # type: ignore[index]
    register_harq_16state("II14_HARQ_PosteriorVoITrigger_3rdRS", fb_voi, vocab.s3_rs, C_tx["rs3_16"])  # type: ignore[index]

    # Exact realized-retransmission-count (`K_actual`-matched to `II-14`) auxiliary trigger controls for `H2b`:
    k_voi_actual = int(fb_voi["audit"]["n_tx_actual_increments"])  # type: ignore[index]
    fb_rand_mb = match_realized_expenditure_to_target(rand_score_ev, tau_rand_locked, fb_ev, k_voi_actual)
    fb_csi_mb = match_realized_expenditure_to_target(csi_bad_ev, float(lk["tau_csi_locked"]), fb_ev, k_voi_actual)  # type: ignore[index]
    ell2_rand_mb, _ = slot2_presence_aware_16state_loglik(
        fb_rand_mb["u_rx"], fb_rand_mb["a_tx"], vocab.s3_rs[tx_idx], cb_8_16, C_tx["rs3_16"], ch2_8, p_del  # type: ignore[index,arg-type]
    )
    ell2_csi_mb, _ = slot2_presence_aware_16state_loglik(
        fb_csi_mb["u_rx"], fb_csi_mb["a_tx"], vocab.s3_rs[tx_idx], cb_8_16, C_tx["rs3_16"], ch2_8, p_del  # type: ignore[index,arg-type]
    )
    corr_rand_mb = (prior.posterior_from_ell(ell_pkt1 + a_inc * ell2_rand_mb, beta_s).argmax(axis=1) == true_ev).astype(np.float64)
    corr_csi_mb = (prior.posterior_from_ell(ell_pkt1 + a_inc * ell2_csi_mb, beta_s).argmax(axis=1) == true_ev).astype(np.float64)

    # --- II-10: `S_plate_disc` Trigger + `GenSemHARQ` (`arXiv:2603.15068` Latent Retransmission & Combining) ---
    u_d: np.ndarray = fb_disc["u_rx"]  # type: ignore[assignment]
    a_d: np.ndarray = fb_disc["a_tx"]  # type: ignore[assignment]
    ell_ii10 = ell_pkt1.copy()
    if str(lk["locked_II10_gensem_variant"]) == "complementary_pca11":  # type: ignore[index]
        sub11 = slice_pca_subspace(pca_all, z_tr, list(range(11)))
        pr8 = (z_ev - sub11["center"][None, :]) @ sub11["axes"][:, 3:11]
        u8_inc = pr8 * (math.sqrt(E_INC) / np.maximum(np.linalg.norm(pr8, axis=1, keepdims=True), 1e-8))
        x2_v = a_d[:, None].astype(np.float64) * u8_inc
        y2_v = ch2_8["H"] * x2_v + ch2_8["noise"]
        # Presence energy detector on Slot 2 (`0` oracle knowledge of `a_d`!):
        # Under `a=0`, `sum(y2^2 / sig2^2) ~ chi^2_8` (mean 8.0, 97.5% quantile ~ 17.5); only combine when RX sent NACK and Slot-2 energy > noise threshold!
        snr2_stat = np.sum((y2_v / ch2_8["sigma"][:, None]) ** 2, axis=1)
        comb_m = (u_d == 1) & (snr2_stat > 14.5)
        if np.any(comb_m):
            y3_all = ch1_19["H"][:, v19_c] * u19 + ch1_19["noise"][:, v19_c]
            y11 = np.concatenate([y3_all[comb_m], y2_v[comb_m]], axis=1)
            H11 = np.concatenate([ch1_19["H"][comb_m][:, v19_c], ch2_8["H"][comb_m]], axis=1)
            z11 = reconstruct_pca_mmse(y11, H11, ch1_19["sigma"][comb_m], sub11, E_VIS1 + E_INC)
            with torch.inference_mode():
                llm, plm = [t.numpy().astype(np.float64) for t in bundle["sdec24"](torch.from_numpy(z11.astype(np.float32)))]  # type: ignore[operator]
            ell_vm = logits_to_prior_free_ell(llm, plm, vocab, prior.log_emp_slot_prior)
            ell_ii10[comb_m] = gv19 * ell_vm + ap19 * ep19[comb_m]
        e2_v_err = float(np.max(np.abs(np.sum(x2_v[a_d == 1] ** 2, axis=1) - E_INC))) if np.any(a_d == 1) else 0.0
    else:
        sub3 = slice_pca_subspace(pca_all, z_tr, [0, 1, 2])
        rep_cols = [0, 1, 2, 0, 1, 2, 0, 1]
        u8_rep = u19[:, rep_cols] * (math.sqrt(E_INC) / np.maximum(np.linalg.norm(u19[:, rep_cols], axis=1, keepdims=True), 1e-8))
        x2_v = a_d[:, None].astype(np.float64) * u8_rep
        y2_v = ch2_8["H"] * x2_v + ch2_8["noise"]
        snr2_stat = np.sum((y2_v / ch2_8["sigma"][:, None]) ** 2, axis=1)
        comb_m = (u_d == 1) & (snr2_stat > 14.5)
        if np.any(comb_m):
            y3_all = ch1_19["H"][:, v19_c] * u19 + ch1_19["noise"][:, v19_c]
            num3 = ch1_19["H"][comb_m][:, v19_c] * y3_all[comb_m]
            den3 = ch1_19["H"][comb_m][:, v19_c] ** 2
            scale_r = math.sqrt(E_INC / 8.0) / math.sqrt(E_VIS1 / 3.0)
            for c_i, rc in enumerate(rep_cols):
                num3[:, rc] += (ch2_8["H"][comb_m, c_i] * scale_r) * y2_v[comb_m, c_i]
                den3[:, rc] += (ch2_8["H"][comb_m, c_i] * scale_r) ** 2
            Hm = np.sqrt(np.maximum(den3, 1e-8))
            z3m = reconstruct_pca_mmse(num3 / Hm, Hm, ch1_19["sigma"][comb_m], sub3, E_VIS1)
            with torch.inference_mode():
                llm, plm = [t.numpy().astype(np.float64) for t in bundle["sdec24"](torch.from_numpy(z3m.astype(np.float32)))]  # type: ignore[operator]
            ell_vm = logits_to_prior_free_ell(llm, plm, vocab, prior.log_emp_slot_prior)
            ell_ii10[comb_m] = gv19 * ell_vm + ap19 * ep19[comb_m]
        e2_v_err = float(np.max(np.abs(np.sum(x2_v[a_d == 1] ** 2, axis=1) - E_INC))) if np.any(a_d == 1) else 0.0
    assert e2_v_err < 1e-11
    arms_pred["II10_HARQ_DiscTrigger_GenSemLatentMRC"] = prior.posterior_from_ell(ell_ii10, beta_s).argmax(axis=1).astype(np.int32)
    arms_b_item["II10_HARQ_DiscTrigger_GenSemLatentMRC"] = fb_disc["b_item"]  # type: ignore[assignment]
    arms_e_item["II10_HARQ_DiscTrigger_GenSemLatentMRC"] = fb_disc["e_item"]  # type: ignore[assignment]
    arms_audit["II10_HARQ_DiscTrigger_GenSemLatentMRC"] = {**fb_disc["audit"], "max_abs_slot2_tx_energy_err": e2_v_err}  # type: ignore[dict-item]

    # --- II-11: `S_plate_disc` Trigger + `Chase` Syndrome Repetition (`8` even coordinates `0,2,..,14` of `NR(16,256,d=6)`) ---
    chase_cols = np.arange(0, 16, 2)
    scb16_p1 = cb_16_256 * math.sqrt(E_PROT1 / 16.0)
    scb8_rep = cb_16_256[:, chase_cols] * math.sqrt(E_INC / 8.0)
    m_c3_tx = vocab.c3_256[tx_idx].astype(np.int32)
    x2_ch = a_d[:, None].astype(np.float64) * scb8_rep[m_c3_tx]
    e2_ch_err = float(np.max(np.abs(np.sum(x2_ch[a_d == 1] ** 2, axis=1) - E_INC))) if np.any(a_d == 1) else 0.0
    assert e2_ch_err < 1e-11
    y1_p = ch1_19["H"][:, p19_c] * scb16_p1[m_c3_tx] + ch1_19["noise"][:, p19_c]
    y2_ch = ch2_8["H"] * x2_ch + ch2_8["noise"]

    ell_p_chase = ep19.copy()
    nack_d = np.flatnonzero(u_d == 1)
    if len(nack_d) > 0:
        ll1_256 = -np.sum((y1_p[nack_d, None, :] - ch1_19["H"][nack_d][:, p19_c][:, None, :] * scb16_p1[None, :, :]) ** 2, axis=2) / (2.0 * (ch1_19["sigma"][nack_d, None] ** 2))
        s2_v = (ch2_8["sigma"][nack_d] ** 2)[:, None]
        ll2_abs = -np.sum(y2_ch[nack_d] ** 2, axis=1) / (2.0 * s2_v[:, 0])
        ll2_256 = -np.sum((y2_ch[nack_d, None, :] - ch2_8["H"][nack_d, None, :] * scb8_rep[None, :, :]) ** 2, axis=2) / (2.0 * s2_v)
        p1_c = float(np.clip(p_del, 0.50, 0.999999))
        p0_c = max(1.0 - p1_c, 1e-9)
        sh_c = np.maximum(ll1_256 + ll2_abs[:, None], ll1_256 + ll2_256)
        w_256 = np.exp(ll1_256 + ll2_abs[:, None] - sh_c) * p0_c + np.exp(ll1_256 + ll2_256 - sh_c) * p1_c
        # Multiply back `exp(sh_c - max(sh_c))` so across-256 codeword weights stay exact!
        sh_row = np.max(sh_c, axis=1, keepdims=True)
        w_256_scaled = w_256 * np.exp(sh_c - sh_row)
        ep_sub = np.log(np.clip(w_256_scaled @ C_tx["c3_256"].T, 1e-30, None))  # type: ignore[index]
        ep_sub -= np.max(ep_sub, axis=1, keepdims=True)
        ell_p_chase[nack_d] = ep_sub

    arms_pred["II11_HARQ_DiscTrigger_ChaseSyndromeRep"] = prior.posterior_from_ell(gv19 * ev19 + ap19 * ell_p_chase, beta_s).argmax(axis=1).astype(np.int32)
    arms_b_item["II11_HARQ_DiscTrigger_ChaseSyndromeRep"] = fb_disc["b_item"]  # type: ignore[assignment]
    arms_e_item["II11_HARQ_DiscTrigger_ChaseSyndromeRep"] = fb_disc["e_item"]  # type: ignore[assignment]
    arms_audit["II11_HARQ_DiscTrigger_ChaseSyndromeRep"] = {**fb_disc["audit"], "max_abs_slot2_tx_energy_err": e2_ch_err}  # type: ignore[dict-item]

    # Assert Gate II-0 (`B_bar <= 24.0000` and `E_bar <= 24.0000`) across EVERY SINGLE ARM!
    for ak, aud in arms_audit.items():
        assert float(aud["empirical_B_bar_symbols"]) <= 24.0000 + 1e-12, f"Gate II-0 symbol violation on {ak}: {aud}"
        assert float(aud["empirical_E_bar_energy"]) <= 24.0000 + 1e-12, f"Gate II-0 energy violation on {ak}: {aud}"

    m3_high_mask = m3_ev >= float(lk["tau_m3_high_65pct_locked"])  # type: ignore[index]
    arm_summary = {}
    for ak, dp in arms_pred.items():
        corr = (dp == true_ev).astype(np.float64)
        by_len = {
            f"L{L}_em_pct": 100.0 * float(np.mean(corr[ev_lens == L]))
            for L in vocab.lengths
            if np.any(ev_lens == L)
        }
        arm_summary[ak] = {
            "overall_em_pct": 100.0 * float(np.mean(corr)),
            "high_M3_collision_em_pct": 100.0 * float(np.mean(corr[m3_high_mask])) if np.any(m3_high_mask) else 0.0,
            "low_M3_collision_em_pct": 100.0 * float(np.mean(corr[~m3_high_mask])) if np.any(~m3_high_mask) else 0.0,
            "round_R2_em_pct": 100.0 * float(np.mean(corr[vocab.is_round[true_ev]])) if np.any(vocab.is_round[true_ev]) else 0.0,
            "nonround_em_pct": 100.0 * float(np.mean(corr[~vocab.is_round[true_ev]])) if np.any(~vocab.is_round[true_ev]) else 0.0,
            **by_len,
            "expenditure_audit": arms_audit[ak],
        }

    return {
        "true_ev": true_ev,
        "ev_strs": ev_strs,
        "ev_lens": ev_lens,
        "tx_clean_em_pct": 100.0 * float(np.mean(tx_idx == true_ev)),
        "uncert_ev": uncert_ev,
        "voi_ev": voi_ev,
        "m3_ev": m3_ev,
        "m3_high_mask": m3_high_mask,
        "fb_decisions": {"disc": fb_disc, "voi": fb_voi, "csi": fb_csi, "ocr": fb_ocr, "rand": fb_rand},
        "matched_B_to_voi_controls": {
            "rand_matched_B_corr": corr_rand_mb,
            "rand_matched_B_audit": fb_rand_mb["audit"],
            "csi_matched_B_corr": corr_csi_mb,
            "csi_matched_B_audit": fb_csi_mb["audit"],
        },
        "arms_pred": arms_pred,
        "arms_corr": {k: (v == true_ev).astype(np.float64) for k, v in arms_pred.items()},
        "arms_b_item": arms_b_item,
        "arms_e_item": arms_e_item,
        "arm_summary": arm_summary,
    }


# ---------------------------------------------------------------------------
# 6. Cluster Bootstrap Contrasts, `80%` Absorption `C_80`, and Main Execution
# ---------------------------------------------------------------------------
def paired_cluster_contrast(
    vec_P: np.ndarray,
    vec_A: np.ndarray,
    vec_R: np.ndarray,
    item_weights: np.ndarray,
    w_boot: np.ndarray,
    margin_pp: float = 0.0,
) -> Dict[str, object]:
    w_sum = max(float(np.sum(item_weights)), 1e-12)
    uP = 100.0 * float(np.sum(vec_P * item_weights)) / w_sum
    uA = 100.0 * float(np.sum(vec_A * item_weights)) / w_sum
    uR = 100.0 * float(np.sum(vec_R * item_weights)) / w_sum

    wb = w_boot * item_weights[None, :]
    b_den = np.maximum(np.sum(wb, axis=1), 1e-12)
    b_P = 100.0 * (wb @ vec_P) / b_den
    b_A = 100.0 * (wb @ vec_A) / b_den
    b_R = 100.0 * (wb @ vec_R) / b_den

    b_d = b_P - b_A
    lo, hi = np.quantile(b_d, [0.025, 0.975])
    lo1s = float(np.quantile(b_d, 0.05))

    # Exact integer numerator tie preservation for binary vec_P/vec_A/vec_R and rational item_weights (e.g. 1/rec_cnt)
    nz_w = item_weights[item_weights > 0]
    inv_w = np.rint(1.0 / nz_w).astype(np.int64) if len(nz_w) > 0 else np.array([1], dtype=np.int64)
    is_rational_unit = (
        len(nz_w) > 0
        and np.all(inv_w >= 1)
        and np.all(np.abs(inv_w.astype(np.float64) * nz_w - 1.0) < 1e-9)
        and np.all(np.isin(vec_P, [0.0, 1.0]))
        and np.all(np.isin(vec_A, [0.0, 1.0]))
        and np.all(np.isin(vec_R, [0.0, 1.0]))
    )
    if is_rational_unit:
        lcm_w = 1
        for d_val in np.unique(inv_w).tolist():
            lcm_w = math.lcm(lcm_w, int(d_val))
        w_i64 = np.rint(item_weights * float(lcm_w)).astype(np.int64)
        wb_i64 = np.rint(w_boot).astype(np.int64) * w_i64[None, :]
        vp_i64 = np.rint(vec_P).astype(np.int64)
        va_i64 = np.rint(vec_A).astype(np.int64)
        vr_i64 = np.rint(vec_R).astype(np.int64)
        if margin_pp == 0.0:
            diff_num_i64 = wb_i64 @ (vp_i64 - va_i64)
            p_gt = float((int(np.sum(diff_num_i64 <= 0)) + 1) / (len(b_d) + 1))
        else:
            p_gt = float((np.sum(b_d <= margin_pp) + 1.0) / (len(b_d) + 1.0))
        c80_num_i64 = wb_i64 @ (5 * va_i64 - 4 * vp_i64 - vr_i64)
        p_reject_c80_absorption = float((int(np.sum(c80_num_i64 >= 0)) + 1) / (len(b_d) + 1))
    else:
        p_gt = float((np.sum(b_d <= margin_pp) + 1.0) / (len(b_d) + 1.0))
        b_c80_num5 = 5.0 * (wb @ vec_A) - 4.0 * (wb @ vec_P) - 1.0 * (wb @ vec_R)
        p_reject_c80_absorption = float((np.sum(b_c80_num5 >= -1e-11) + 1.0) / (len(b_c80_num5) + 1.0))

    b_c80 = (b_A - b_R) - 0.80 * (b_P - b_R)
    c80_pt = (uA - uR) - 0.80 * (uP - uR)
    c80_lo1s = float(np.quantile(b_c80, 0.05))
    abs_frac = (uA - uR) / (uP - uR) if abs(uP - uR) > 1e-9 else 0.0
    return {
        "U_P_pct": uP,
        "U_A_pct": uA,
        "U_R_pct": uR,
        "delta_P_minus_A_pp": uP - uA,
        "ci95_pp": [float(lo), float(hi)],
        "lower95_1sided_pp": lo1s,
        "margin_pp": margin_pp,
        "p_boot_gt_margin": p_gt,
        "C80_point_pp": c80_pt,
        "C80_lower95_1sided_pp": c80_lo1s,
        "p_boot_C80_lt_0_reject_absorption": p_reject_c80_absorption,
        "assassin_absorption_fraction": abs_frac,
        "absorbed_80pct_statistically": bool(c80_lo1s >= 0.0),
    }


def main() -> None:
    t0 = time.time()
    fw_start = verify_triple_holdout_firewalls()
    assert r021_exp1.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = ROUND_DIR / "exp2_billed_harq_syndrome_vs_hash_and_static" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    r001_reader = r001_bb.Reader().eval().requires_grad_(False)
    r001_reader.load_state_dict(ckpt["models"][0])

    _, cb_8_16 = r021_codes.build_ext_hamming_8_4_all16()
    _, cb_16_256 = r021_codes.build_nordstrom_robinson_16_256()

    # =========================================================================
    # PHASE A (`dev_train` + `dev_cal` ONLY across `DS-058`, `DS-057`, `DS-059` — `0` `dev_eval` bytes read!)
    # =========================================================================
    print("[R025-EXP2 Phase A] Training & locking DS-058 (9,900), DS-057 (11,100), and DS-059 (99,900) strictly on dev_train/dev_cal...", flush=True)
    tr58 = r024_exp2.load_ds058_pool("dev_train")
    ca58 = r024_exp2.load_ds058_pool("dev_cal")
    v58 = MultiDigitVocabSpec("DS058_L3to4_9900", (3, 4), 4, True)
    b58_a = run_dataset_harq_phase_a(
        "DS058_SROIE_L3to4_9900", v58,
        tr58["scrubbed_rgb32x64"], tr58["amount_lens"], tr58["amount_digits_padded4"], tr58["merchant_cluster_id"],
        ca58["scrubbed_rgb32x64"], ca58["amount_lens"], ca58["amount_digits_padded4"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE, train_ocr_trigger_branch=True,
    )

    tr57_raw = r021_exp1.load_wp_pool("dev_train")
    ca57 = r021_exp1.load_wp_pool("dev_cal")
    m57_tr = (tr57_raw["plate_lens"] >= 2) & (tr57_raw["plate_lens"] <= 4)
    tr57 = {k: v[m57_tr].copy() for k, v in tr57_raw.items()}
    v57 = MultiDigitVocabSpec("DS057_L2to4_11100", (2, 3, 4), 4, False)
    b57_a = run_dataset_harq_phase_a(
        "DS057_SVHN_L2to4_11100", v57,
        tr57["wholeplate_rgb32x64"], tr57["plate_lens"], tr57["plate_digits_padded"][:, :4], np.arange(len(tr57["plate_lens"]), dtype=np.int32),
        ca57["wholeplate_rgb32x64"], ca57["plate_lens"], ca57["plate_digits_padded"][:, :4],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE + 1000, train_ocr_trigger_branch=True,
    )

    def load_ds059_pool(sp: str) -> Dict[str, np.ndarray]:
        assert sp in ("dev_train", "dev_cal", "dev_eval")
        with np.load(DS059_STAGED / f"{sp}.npz", allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}

    tr59 = load_ds059_pool("dev_train")
    ca59 = load_ds059_pool("dev_cal")
    v59 = MultiDigitVocabSpec("DS059_L3to5_99900", (3, 4, 5), 5, True)
    b59_a = run_dataset_harq_phase_a(
        "DS059_SROIE_L3to5_99900", v59,
        tr59["scrubbed_rgb32x64"], tr59["amount_lens"], tr59["amount_digits_padded5"], tr59["merchant_cluster_id"],
        ca59["scrubbed_rgb32x64"], ca59["amount_lens"], ca59["amount_digits_padded5"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE + 2000, train_ocr_trigger_branch=False,
    )

    # Lock primary HARQ trigger (`II14_HARQ_PosteriorVoITrigger_3rdRS` as pre-registered Bayes VoI trigger vs `II13` confidence)
    lock_payload = {
        "round": "R025",
        "experiment_id": "R025-EXP2",
        "locked_before_dev_eval_touch": True,
        "triple_holdout_firewalls_at_phase_a_lock": verify_triple_holdout_firewalls(),
        "physical_billing_protocol": {
            "B_budget_cap_symbols": B_BUDGET_CAP,
            "E_budget_cap_energy": B_BUDGET_CAP,
            "B1_packet1_symbols": B1_SYMBOLS,
            "B_fb_reverse_bpsk_symbols": B_FB_SYMBOLS,
            "B_inc_packet2_symbols": B_INC_SYMBOLS,
            "K_max_formula": "floor(N_eval * (24 - 19 - 1) / 8) == floor(0.50 * N_eval)",
            "primary_reverse_bpsk_noise_sigma": 0.62,
            "primary_selective_harq_arm": "II14_HARQ_PosteriorVoITrigger_3rdRS",
            "secondary_confidence_harq_arm": "II13_HARQ_DiscTrigger_3rdRS",
        },
        "ds058_l3to4_lock": b58_a["lock"],
        "ds057_l2to4_lock": b57_a["lock"],
        "ds059_l3to5_lock": b59_a["lock"],
        "oof_fold_receipts": {
            "ds058": b58_a["fold_recs"],
            "ds057": b57_a["fold_recs"],
            "ds059": b59_a["fold_recs"],
        },
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(
        json.dumps(lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("[R025-EXP2 PHASE A LOCKED & PERSISTED BEFORE DEV_EVAL TOUCH]", flush=True)

    # =========================================================================
    # PHASE B (`dev_eval` Loaded FOR THE FIRST TIME Across All 3 Datasets!)
    # =========================================================================
    ev58 = r024_exp2.load_ds058_pool("dev_eval")
    ev57 = r021_exp1.load_wp_pool("dev_eval")
    ev59 = load_ds059_pool("dev_eval")

    res58_fast = evaluate_dataset_16_arms_phase_b(
        b58_a, ev58["scrubbed_rgb32x64"], ev58["amount_lens"], ev58["amount_digits_padded4"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE, "fast", fb_noise_sigma=0.62,
    )
    res58_slow = evaluate_dataset_16_arms_phase_b(
        b58_a, ev58["scrubbed_rgb32x64"], ev58["amount_lens"], ev58["amount_digits_padded4"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE, "slow_quasi_static", fb_noise_sigma=0.62,
    )
    # Reverse-link noise sensitivity curve on DS-058 (`0.00` noiseless ceiling & `0.85` severe Rayleigh+AWGN reverse noise!)
    res58_noiseless_fb = evaluate_dataset_16_arms_phase_b(
        b58_a, ev58["scrubbed_rgb32x64"], ev58["amount_lens"], ev58["amount_digits_padded4"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE, "fast", fb_noise_sigma=0.0,
    )
    res58_severe_fb = evaluate_dataset_16_arms_phase_b(
        b58_a, ev58["scrubbed_rgb32x64"], ev58["amount_lens"], ev58["amount_digits_padded4"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE, "fast", fb_noise_sigma=0.85,
    )

    res57_fast = evaluate_dataset_16_arms_phase_b(
        b57_a, ev57["wholeplate_rgb32x64"], ev57["plate_lens"], ev57["plate_digits_padded"][:, :4],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE + 1000, "fast", fb_noise_sigma=0.62,
    )
    res57_slow = evaluate_dataset_16_arms_phase_b(
        b57_a, ev57["wholeplate_rgb32x64"], ev57["plate_lens"], ev57["plate_digits_padded"][:, :4],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE + 1000, "slow_quasi_static", fb_noise_sigma=0.62,
    )

    res59_fast = evaluate_dataset_16_arms_phase_b(
        b59_a, ev59["scrubbed_rgb32x64"], ev59["amount_lens"], ev59["amount_digits_padded5"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE + 2000, "fast", fb_noise_sigma=0.62,
    )
    res59_slow = evaluate_dataset_16_arms_phase_b(
        b59_a, ev59["scrubbed_rgb32x64"], ev59["amount_lens"], ev59["amount_digits_padded5"],
        r001_reader, cb_8_16, cb_16_256, SEED_EXP2_BASE + 2000, "slow_quasi_static", fb_noise_sigma=0.62,
    )

    # =========================================================================
    # Cluster Bootstrap Contrasts (`H2a_R025`, `H2b_R025`, `H2c_R025`) & Secondary Estimands
    # =========================================================================
    def build_cluster_mult(cids: np.ndarray, seed: int) -> np.ndarray:
        uc = np.unique(cids)
        c2p = {int(c): i for i, c in enumerate(uc.tolist())}
        ic = np.array([c2p[int(c)] for c in cids.tolist()], dtype=np.int32)
        rng = np.random.default_rng(seed)
        dr = rng.integers(0, len(uc), size=(N_BOOT, len(uc)), dtype=np.int32)
        mt = np.zeros((N_BOOT, len(uc)), dtype=np.float64)
        for b in range(N_BOOT):
            mt[b] = np.bincount(dr[b], minlength=len(uc)).astype(np.float64)
        return mt[:, ic]

    wb58 = build_cluster_mult(ev58["merchant_cluster_id"], SEED_BOOT_20K)
    wb57 = build_cluster_mult(np.arange(len(ev57["plate_lens"]), dtype=np.int32), SEED_BOOT_20K + 11)
    wb59 = build_cluster_mult(ev59["merchant_cluster_id"], SEED_BOOT_20K + 22)

    STATIC_ARMS = [
        "II0_Static_C3_16p8",
        "II1_Static_BestPhaseA_24sym",
        "II2_Static_3RS_24p0_PriorVis",
        "II3_Static_3RS_BPSK4_20p4",
        "II4_Static_TwoSlot_NoFeedback_16p8",
        "II5_Static_FullIndex_ShortCode_24p0",
    ]

    def analyze_dataset_hypotheses(
        res_f: Dict[str, object],
        res_s: Dict[str, object],
        wb: np.ndarray,
        base_w: np.ndarray,
    ) -> Dict[str, object]:
        cf: Dict[str, np.ndarray] = res_f["arms_corr"]  # type: ignore[assignment]
        cs: Dict[str, np.ndarray] = res_s["arms_corr"]  # type: ignore[assignment]
        v_base = cf["II6_Packet1_Base_16p3_19sym"]
        v_voi = cf["II14_HARQ_PosteriorVoITrigger_3rdRS"]
        v_disc = cf["II13_HARQ_DiscTrigger_3rdRS"]

        # H2a: VoI-3rdRS (and Disc-3rdRS) vs EVERY zero-feedback 24-symbol static/two-slot baseline (`> +1.00 pp`)
        vs_statics = {
            sk: paired_cluster_contrast(v_voi, cf[sk], v_base, base_w, wb, margin_pp=1.00)
            for sk in STATIC_ARMS
        }
        best_static_eval_k = max(STATIC_ARMS, key=lambda sk: float(np.sum(cf[sk] * base_w)))
        p_h2a_ds = max(float(vs_statics[sk]["p_boot_gt_margin"]) for sk in STATIC_ARMS)  # type: ignore[index]

        # H2b: VoI-3rdRS vs Random (`> +0.50 pp`), CSI-only (`> +0.50 pp`), OCR trigger, Confidence trigger (`II-13`), plus Fast vs Slow Fading Interaction!
        vs_rand = paired_cluster_contrast(v_voi, cf["II7_HARQ_RandomTrigger_3rdRS"], v_base, base_w, wb, margin_pp=0.50)
        vs_csi = paired_cluster_contrast(v_voi, cf["II8_HARQ_CSIOnlyTrigger_3rdRS"], v_base, base_w, wb, margin_pp=0.50)
        mb_ctrl = res_f["matched_B_to_voi_controls"]  # type: ignore[index]
        vs_rand_mb = paired_cluster_contrast(v_voi, mb_ctrl["rand_matched_B_corr"], v_base, base_w, wb, margin_pp=0.50)  # type: ignore[index]
        vs_csi_mb = paired_cluster_contrast(v_voi, mb_ctrl["csi_matched_B_corr"], v_base, base_w, wb, margin_pp=0.50)  # type: ignore[index]
        vs_ocr = paired_cluster_contrast(v_voi, cf["II9_HARQ_OCRTrigger_3rdRS"], v_base, base_w, wb, margin_pp=0.0)
        voi_vs_disc = paired_cluster_contrast(v_voi, v_disc, v_base, base_w, wb, margin_pp=0.0)
        disc_vs_rand = paired_cluster_contrast(v_disc, cf["II7_HARQ_RandomTrigger_3rdRS"], v_base, base_w, wb, margin_pp=0.50)
        disc_vs_csi = paired_cluster_contrast(v_disc, cf["II8_HARQ_CSIOnlyTrigger_3rdRS"], v_base, base_w, wb, margin_pp=0.50)

        # Static `[16+8]` vs `[24+0]` crossover contrast (`II-0 minus II-2`)
        static_ii0_minus_ii2 = paired_cluster_contrast(cf["II0_Static_C3_16p8"], cf["II2_Static_3RS_24p0_PriorVis"], v_base, base_w, wb, margin_pp=0.0)

        # Fast vs Slow Quasi-Static Two-Slot Gain Decomposition (`Gate II-6`):
        # Compare `(II14 - II0)_fast` vs `(II14 - II0)_slow` and `(II14 - II4_TwoSlotNoFB)_fast` vs `_slow`!
        g_fast_vs_ii0 = paired_cluster_contrast(v_voi, cf["II0_Static_C3_16p8"], v_base, base_w, wb, 0.0)
        g_slow_vs_ii0 = paired_cluster_contrast(cs["II14_HARQ_PosteriorVoITrigger_3rdRS"], cs["II0_Static_C3_16p8"], cs["II6_Packet1_Base_16p3_19sym"], base_w, wb, 0.0)
        g_slow_vs_ii4 = paired_cluster_contrast(cs["II14_HARQ_PosteriorVoITrigger_3rdRS"], cs["II4_Static_TwoSlot_NoFeedback_16p8"], cs["II6_Packet1_Base_16p3_19sym"], base_w, wb, 0.0)
        inter_vec = (v_voi - cf["II0_Static_C3_16p8"]) - (cs["II14_HARQ_PosteriorVoITrigger_3rdRS"] - cs["II0_Static_C3_16p8"])
        inter_fast_minus_slow = paired_cluster_contrast(inter_vec, np.zeros_like(inter_vec), np.zeros_like(inter_vec), base_w, wb, 0.0)

        p_h2b_ds = max(
            float(vs_rand["p_boot_gt_margin"]),  # type: ignore[index]
            float(vs_csi["p_boot_gt_margin"]),  # type: ignore[index]
        )

        # H2c (`Gate II-4` & `Gate II-5`): Identical-trigger payload specificity (`II-13` 3rd RS vs `II-10` GenSemLatentMRC,
        # `II-11` ChaseRep, `II-12` 4-Bit Random Hash Assassin, & `II-12b` Non-MDS Linear GF(16), plus `M_3(Y_1)` stratum interaction!)
        rs_vs_gensem = paired_cluster_contrast(v_disc, cf["II10_HARQ_DiscTrigger_GenSemLatentMRC"], v_base, base_w, wb, margin_pp=0.50)
        rs_vs_chase = paired_cluster_contrast(v_disc, cf["II11_HARQ_DiscTrigger_ChaseSyndromeRep"], v_base, base_w, wb, margin_pp=0.50)
        rs_vs_hash4 = paired_cluster_contrast(v_disc, cf["II12_HARQ_DiscTrigger_4BitRandomHash"], v_base, base_w, wb, margin_pp=0.0)
        rs_vs_lin4 = paired_cluster_contrast(v_disc, cf["II12b_HARQ_DiscTrigger_NonMDSLinearGF16"], v_base, base_w, wb, margin_pp=0.0)

        m3_hi: np.ndarray = res_f["m3_high_mask"]  # type: ignore[assignment]
        w_hi = base_w * m3_hi.astype(np.float64)
        w_lo = base_w * (~m3_hi).astype(np.float64)
        rs_vs_hash4_high_m3 = paired_cluster_contrast(v_disc, cf["II12_HARQ_DiscTrigger_4BitRandomHash"], v_base, w_hi, wb, 0.0)
        rs_vs_hash4_low_m3 = paired_cluster_contrast(v_disc, cf["II12_HARQ_DiscTrigger_4BitRandomHash"], v_base, w_lo, wb, 0.0)

        # Exact paired cluster bootstrap for `(II13 - II12)_HighM3 minus (II13 - II12)_LowM3` stratum interaction (`G11.3`)!
        diff_13_12 = 100.0 * (v_disc - cf["II12_HARQ_DiscTrigger_4BitRandomHash"])
        den_hi_b = np.maximum(wb @ w_hi, 1e-12)
        den_lo_b = np.maximum(wb @ w_lo, 1e-12)
        b_hi_d = ((wb * w_hi[None, :]) @ diff_13_12) / den_hi_b
        b_lo_d = ((wb * w_lo[None, :]) @ diff_13_12) / den_lo_b
        b_inter_m3 = b_hi_d - b_lo_d
        pt_inter_m3 = float(rs_vs_hash4_high_m3["delta_P_minus_A_pp"]) - float(rs_vs_hash4_low_m3["delta_P_minus_A_pp"])  # type: ignore[index]
        p_inter_m3_gt0 = float((np.sum(b_inter_m3 <= 0.0) + 1.0) / (len(b_inter_m3) + 1.0))
        rs_vs_hash4_inter_m3 = {
            "delta_high_minus_low_M3_pp": pt_inter_m3,
            "ci95_pp": [float(np.quantile(b_inter_m3, 0.025)), float(np.quantile(b_inter_m3, 0.975))],
            "lower95_1sided_pp": float(np.quantile(b_inter_m3, 0.05)),
            "margin_pp": 0.0,
            "p_boot_gt_0": p_inter_m3_gt0,
        }

        p_h2c_ds = max(
            float(rs_vs_gensem["p_boot_gt_margin"]),  # type: ignore[index]
            float(rs_vs_chase["p_boot_gt_margin"]),  # type: ignore[index]
            float(rs_vs_hash4["p_boot_gt_margin"]),  # type: ignore[index]
            float(rs_vs_hash4["p_boot_C80_lt_0_reject_absorption"]),  # type: ignore[index]
            p_inter_m3_gt0,
        )
        return {
            "H2a_vs_all_statics": vs_statics,
            "static_crossover_II0_16p8_minus_II2_24p0": static_ii0_minus_ii2,
            "strongest_eval_static_arm": best_static_eval_k,
            "p_H2a": p_h2a_ds,
            "H2b_trigger_and_fading": {
                "voi_vs_random": vs_rand,
                "voi_vs_csi_only": vs_csi,
                "voi_vs_random_exact_matched_B": vs_rand_mb,
                "voi_vs_csi_only_exact_matched_B": vs_csi_mb,
                "matched_B_audits": {
                    "retrospective_eval_count_matched_diagnostic": True,
                    "voi_B_bar": res_f["arm_summary"]["II14_HARQ_PosteriorVoITrigger_3rdRS"]["expenditure_audit"]["empirical_B_bar_symbols"],  # type: ignore[index]
                    "random_matched_B_bar": mb_ctrl["rand_matched_B_audit"]["empirical_B_bar_symbols"],  # type: ignore[index]
                    "csi_matched_B_bar": mb_ctrl["csi_matched_B_audit"]["empirical_B_bar_symbols"],  # type: ignore[index]
                },
                "voi_vs_ocr": vs_ocr,
                "voi_vs_confidence_disc": voi_vs_disc,
                "disc_vs_random": disc_vs_rand,
                "disc_vs_csi_only": disc_vs_csi,
                "fast_fading_II14_minus_II0": g_fast_vs_ii0,
                "slow_quasistatic_II14_minus_II0": g_slow_vs_ii0,
                "slow_quasistatic_II14_minus_II4_twoslot": g_slow_vs_ii4,
                "fading_interaction_fast_minus_slow_pp": inter_fast_minus_slow["delta_P_minus_A_pp"],
                "fading_interaction_ci95_pp": inter_fast_minus_slow["ci95_pp"],
            },
            "p_H2b": p_h2b_ds,
            "H2c_payload_and_m3_collision": {
                "rs3_vs_II10_gensem_latent_mrc": rs_vs_gensem,
                "rs3_vs_II11_chase_syndrome_rep": rs_vs_chase,
                "rs3_vs_II12_4bit_random_hash": rs_vs_hash4,
                "rs3_vs_II12b_non_mds_linear_gf16": rs_vs_lin4,
                "high_M3_stratum_share_pct": 100.0 * float(np.mean(m3_hi)),
                "rs3_vs_hash4_in_high_M3": rs_vs_hash4_high_m3,
                "rs3_vs_hash4_in_low_M3": rs_vs_hash4_low_m3,
                "rs3_vs_hash4_high_minus_low_M3_interaction": rs_vs_hash4_inter_m3,
            },
            "p_H2c": p_h2c_ds,
        }

    w58_pool = np.ones(len(ev58["amount_lens"]), dtype=np.float64)
    rec_cnt58 = np.bincount(ev58["local_receipt_idx"])
    w58_receq = 1.0 / np.maximum(rec_cnt58[ev58["local_receipt_idx"]].astype(np.float64), 1.0)
    w58_single = ev58["is_single_per_receipt"].astype(np.float64)

    hyp58_pool = analyze_dataset_hypotheses(res58_fast, res58_slow, wb58, w58_pool)
    hyp58_receq = analyze_dataset_hypotheses(res58_fast, res58_slow, wb58, w58_receq)
    hyp58_single = analyze_dataset_hypotheses(res58_fast, res58_slow, wb58, w58_single)
    hyp57 = analyze_dataset_hypotheses(res57_fast, res57_slow, wb57, np.ones(len(ev57["plate_lens"]), dtype=np.float64))
    hyp59 = analyze_dataset_hypotheses(res59_fast, res59_slow, wb59, np.ones(len(ev59["amount_lens"]), dtype=np.float64))

    # Composite round-wide hypothesis p-values across primary DS-058 & cross-source DS-057 (`PREREGISTRATION_zh.md` Section 4)
    p_h2a_joint = max(float(hyp58_pool["p_H2a"]), float(hyp57["p_H2a"]))
    p_h2b_joint = max(float(hyp58_pool["p_H2b"]), float(hyp57["p_H2b"]))
    p_h2c_joint = max(float(hyp58_pool["p_H2c"]), float(hyp57["p_H2c"]))
    holm_exp2 = r024_exp1.holm_step_down_adjust(
        {"H2a_R025": p_h2a_joint, "H2b_R025": p_h2b_joint, "H2c_R025": p_h2c_joint}, alpha=0.05
    )

    # =========================================================================
    # Export Complete Public Summary & Item-Level CSV Ledgers (`< 1.5 MB` each!)
    # =========================================================================
    ALL_16_ARMS = [
        "II0_Static_C3_16p8",
        "II1_Static_BestPhaseA_24sym",
        "II2_Static_3RS_24p0_PriorVis",
        "II3_Static_3RS_BPSK4_20p4",
        "II4_Static_TwoSlot_NoFeedback_16p8",
        "II5_Static_FullIndex_ShortCode_24p0",
        "II6_Packet1_Base_16p3_19sym",
        "II7_HARQ_RandomTrigger_3rdRS",
        "II8_HARQ_CSIOnlyTrigger_3rdRS",
        "II9_HARQ_OCRTrigger_3rdRS",
        "II10_HARQ_DiscTrigger_GenSemLatentMRC",
        "II11_HARQ_DiscTrigger_ChaseSyndromeRep",
        "II12_HARQ_DiscTrigger_4BitRandomHash",
        "II12b_HARQ_DiscTrigger_NonMDSLinearGF16",
        "II13_HARQ_DiscTrigger_3rdRS",
        "II14_HARQ_PosteriorVoITrigger_3rdRS",
    ]

    summary_rows = []
    for ds_lbl, f_lbl, res_d in (
        ("DS058_SROIE_L3to4_9900", "Fast_IndepBlockFading", res58_fast),
        ("DS058_SROIE_L3to4_9900", "Slow_QuasiStatic_H2eqH1", res58_slow),
        ("DS058_SROIE_L3to4_9900", "Fast_NoiselessFB_UpperBound", res58_noiseless_fb),
        ("DS058_SROIE_L3to4_9900", "Fast_SevereNoisyFB_Sigma0p85", res58_severe_fb),
        ("DS057_SVHN_L2to4_11100", "Fast_IndepBlockFading", res57_fast),
        ("DS057_SVHN_L2to4_11100", "Slow_QuasiStatic_H2eqH1", res57_slow),
        ("DS059_SROIE_L3to5_99900", "Fast_IndepBlockFading", res59_fast),
        ("DS059_SROIE_L3to5_99900", "Slow_QuasiStatic_H2eqH1", res59_slow),
    ):
        for ak in ALL_16_ARMS:
            s_a = res_d["arm_summary"][ak]  # type: ignore[index]
            aud = s_a["expenditure_audit"]
            c2 = aud.get("confusion_2x2", {})
            summary_rows.append({
                "dataset": ds_lbl,
                "channel_fading_and_fb": f_lbl,
                "arm": ak,
                "n_items": aud["n_items"],
                "empirical_B_bar_symbols": round(float(aud["empirical_B_bar_symbols"]), 4),
                "empirical_E_bar_energy": round(float(aud["empirical_E_bar_energy"]), 4),
                "strict_le_24p0000": bool(aud["strict_le_24p0000_verified"]),
                "intended_rho": round(float(aud.get("intended_request_rate_rho", 0.0)), 4),
                "actual_tx_rate_q": round(float(aud.get("actual_transmission_rate_q", 0.0)), 4),
                "false_nack_count": int(c2.get("false_nack_u0_a1_wasted", 0)),
                "false_ack_count": int(c2.get("false_ack_u1_a0_missed", 0)),
                "overall_em_pct": round(float(s_a["overall_em_pct"]), 4),
                "high_M3_collision_em_pct": round(float(s_a["high_M3_collision_em_pct"]), 4),
                "low_M3_collision_em_pct": round(float(s_a["low_M3_collision_em_pct"]), 4),
                "round_R2_em_pct": round(float(s_a["round_R2_em_pct"]), 4),
                "nonround_em_pct": round(float(s_a["nonround_em_pct"]), 4),
            })

    with (out_dir / "dev_eval_16arms_harq_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    def export_item_ledger(
        fname: str,
        cluster_ids: np.ndarray,
        local_rec_idx: np.ndarray,
        is_single: np.ndarray,
        res_f: Dict[str, object],
        res_s: Dict[str, object],
        vocab: MultiDigitVocabSpec,
    ) -> None:
        short_k = {
            "II0_Static_C3_16p8": "II0",
            "II1_Static_BestPhaseA_24sym": "II1",
            "II2_Static_3RS_24p0_PriorVis": "II2",
            "II3_Static_3RS_BPSK4_20p4": "II3",
            "II4_Static_TwoSlot_NoFeedback_16p8": "II4",
            "II5_Static_FullIndex_ShortCode_24p0": "II5",
            "II6_Packet1_Base_16p3_19sym": "II6",
            "II7_HARQ_RandomTrigger_3rdRS": "II7",
            "II8_HARQ_CSIOnlyTrigger_3rdRS": "II8",
            "II9_HARQ_OCRTrigger_3rdRS": "II9",
            "II10_HARQ_DiscTrigger_GenSemLatentMRC": "II10",
            "II11_HARQ_DiscTrigger_ChaseSyndromeRep": "II11",
            "II12_HARQ_DiscTrigger_4BitRandomHash": "II12",
            "II12b_HARQ_DiscTrigger_NonMDSLinearGF16": "II12b",
            "II13_HARQ_DiscTrigger_3rdRS": "II13",
            "II14_HARQ_PosteriorVoITrigger_3rdRS": "II14",
        }
        fields = [
            "item_idx", "cluster_id", "local_receipt_idx", "is_single_per_receipt",
            "true_str", "len_digits", "uncert_disc", "voi_rs3", "m3_collision_mass", "is_high_M3",
        ]
        trig_keys = ("rand", "csi", "ocr", "disc", "voi")
        for tk in trig_keys:
            fields.extend([f"u_rx_{tk}", f"a_tx_{tk}", f"B_item_{tk}"])
        for sk in short_k.values():
            fields.append(f"fast_{sk}_pred")
        for sk in short_k.values():
            fields.append(f"slow_{sk}_pred")

        fb_all = res_f["fb_decisions"]  # type: ignore[index]
        pf = res_f["arms_pred"]  # type: ignore[assignment]
        ps = res_s["arms_pred"]  # type: ignore[assignment]

        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for i, ts in enumerate(res_f["ev_strs"]):  # type: ignore[arg-type]
                row: Dict[str, object] = {
                    "item_idx": i,
                    "cluster_id": int(cluster_ids[i]),
                    "local_receipt_idx": int(local_rec_idx[i]),
                    "is_single_per_receipt": int(is_single[i]),
                    "true_str": ts,
                    "len_digits": int(res_f["ev_lens"][i]),  # type: ignore[index]
                    "uncert_disc": round(float(res_f["uncert_ev"][i]), 6),  # type: ignore[index]
                    "voi_rs3": round(float(res_f["voi_ev"][i]), 6),  # type: ignore[index]
                    "m3_collision_mass": round(float(res_f["m3_ev"][i]), 6),  # type: ignore[index]
                    "is_high_M3": int(res_f["m3_high_mask"][i]),  # type: ignore[index]
                }
                for tk in trig_keys:
                    fbt = fb_all[tk]  # type: ignore[index]
                    row[f"u_rx_{tk}"] = int(fbt["u_rx"][i])
                    row[f"a_tx_{tk}"] = int(fbt["a_tx"][i])
                    row[f"B_item_{tk}"] = round(float(fbt["b_item"][i]), 4)
                for ak, sk in short_k.items():
                    row[f"fast_{sk}_pred"] = vocab.strings[int(pf[ak][i])]
                for ak, sk in short_k.items():
                    row[f"slow_{sk}_pred"] = vocab.strings[int(ps[ak][i])]
                w.writerow(row)

    export_item_ledger(
        "ds058_harq_item_level_ledger.csv",
        ev58["merchant_cluster_id"], ev58["local_receipt_idx"], ev58["is_single_per_receipt"],
        res58_fast, res58_slow, v58,
    )
    export_item_ledger(
        "ds057_harq_item_level_ledger.csv",
        np.arange(len(ev57["plate_lens"]), dtype=np.int32), np.arange(len(ev57["plate_lens"]), dtype=np.int32), np.ones(len(ev57["plate_lens"]), dtype=bool),
        res57_fast, res57_slow, v57,
    )
    export_item_ledger(
        "ds059_l3to5_harq_item_level_ledger.csv",
        ev59["merchant_cluster_id"], ev59["local_receipt_idx"], ev59["is_single_per_receipt"],
        res59_fast, res59_slow, v59,
    )

    fw_end = verify_triple_holdout_firewalls()
    summary_payload = {
        "round": "R025",
        "experiment_id": "R025-EXP2",
        "locked_before_dev_eval_touch": True,
        "triple_holdout_firewalls_start": fw_start,
        "triple_holdout_firewalls_end": fw_end,
        "gate_II0_all_arms_strict_le_24p0000_verified": True,
        "ds058_sroie_l3to4_9900": {
            "tx_clean_source_em_pct": res58_fast["tx_clean_em_pct"],
            "fast_fading_16arms": res58_fast["arm_summary"],
            "slow_quasistatic_16arms": res58_slow["arm_summary"],
            "reverse_feedback_sensitivity": {
                "noiseless_0pct_empirical_flip_rate_pct": res58_noiseless_fb["arm_summary"]["II14_HARQ_PosteriorVoITrigger_3rdRS"]["expenditure_audit"]["empirical_effective_mismatch_rate_pct"],  # type: ignore[index]
                "primary_sigma0p62_empirical_flip_rate_pct": res58_fast["arm_summary"]["II14_HARQ_PosteriorVoITrigger_3rdRS"]["expenditure_audit"]["empirical_effective_mismatch_rate_pct"],  # type: ignore[index]
                "severe_sigma0p85_empirical_flip_rate_pct": res58_severe_fb["arm_summary"]["II14_HARQ_PosteriorVoITrigger_3rdRS"]["expenditure_audit"]["empirical_effective_mismatch_rate_pct"],  # type: ignore[index]
                "noiseless_0pct_II14_em_pct": res58_noiseless_fb["arm_summary"]["II14_HARQ_PosteriorVoITrigger_3rdRS"]["overall_em_pct"],  # type: ignore[index]
                "primary_noisy_sigma0p62_II14_em_pct": res58_fast["arm_summary"]["II14_HARQ_PosteriorVoITrigger_3rdRS"]["overall_em_pct"],  # type: ignore[index]
                "severe_noisy_sigma0p85_II14_em_pct": res58_severe_fb["arm_summary"]["II14_HARQ_PosteriorVoITrigger_3rdRS"]["overall_em_pct"],  # type: ignore[index]
                "noiseless_0pct_II13_em_pct": res58_noiseless_fb["arm_summary"]["II13_HARQ_DiscTrigger_3rdRS"]["overall_em_pct"],  # type: ignore[index]
                "primary_noisy_sigma0p62_II13_em_pct": res58_fast["arm_summary"]["II13_HARQ_DiscTrigger_3rdRS"]["overall_em_pct"],  # type: ignore[index]
                "severe_noisy_sigma0p85_II13_em_pct": res58_severe_fb["arm_summary"]["II13_HARQ_DiscTrigger_3rdRS"]["overall_em_pct"],  # type: ignore[index]
            },
            "hypothesis_tests_pooled": hyp58_pool,
            "hypothesis_tests_receipt_equal": hyp58_receq,
            "hypothesis_tests_single_per_receipt": hyp58_single,
        },
        "ds057_svhn_l2to4_11100": {
            "tx_clean_source_em_pct": res57_fast["tx_clean_em_pct"],
            "fast_fading_16arms": res57_fast["arm_summary"],
            "slow_quasistatic_16arms": res57_slow["arm_summary"],
            "hypothesis_tests": hyp57,
        },
        "ds059_sroie_l3to5_99900": {
            "tx_clean_source_em_pct": res59_fast["tx_clean_em_pct"],
            "fast_fading_16arms": res59_fast["arm_summary"],
            "slow_quasistatic_16arms": res59_slow["arm_summary"],
            "hypothesis_tests": hyp59,
        },
        "confirmatory_gates": {
            "within_exp2_holm_preview": holm_exp2,
            "raw_composite_p_values_for_round_wide_6gate_holm": {
                "H2a_R025": p_h2a_joint,
                "H2b_R025": p_h2b_joint,
                "H2c_R025": p_h2c_joint,
            },
        },
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R025-EXP2 COMPLETE in {time.time() - t0:.1f}s] "
        f"DS058(II0={res58_fast['arm_summary']['II0_Static_C3_16p8']['overall_em_pct']:.2f}%, "
        f"II3_20p4={res58_fast['arm_summary']['II3_Static_3RS_BPSK4_20p4']['overall_em_pct']:.2f}%, "
        f"II12_Hash4={res58_fast['arm_summary']['II12_HARQ_DiscTrigger_4BitRandomHash']['overall_em_pct']:.2f}%, "
        f"II13_DiscRS={res58_fast['arm_summary']['II13_HARQ_DiscTrigger_3rdRS']['overall_em_pct']:.2f}%, "
        f"II14_VoIRS={res58_fast['arm_summary']['II14_HARQ_PosteriorVoITrigger_3rdRS']['overall_em_pct']:.2f}%) | "
        f"DS057(II0={res57_fast['arm_summary']['II0_Static_C3_16p8']['overall_em_pct']:.2f}%, "
        f"II12_Hash4={res57_fast['arm_summary']['II12_HARQ_DiscTrigger_4BitRandomHash']['overall_em_pct']:.2f}%, "
        f"II14_VoIRS={res57_fast['arm_summary']['II14_HARQ_PosteriorVoITrigger_3rdRS']['overall_em_pct']:.2f}%) | "
        f"DS059_99k(II0={res59_fast['arm_summary']['II0_Static_C3_16p8']['overall_em_pct']:.2f}%, "
        f"II12_Hash4={res59_fast['arm_summary']['II12_HARQ_DiscTrigger_4BitRandomHash']['overall_em_pct']:.2f}%, "
        f"II14_VoIRS={res59_fast['arm_summary']['II14_HARQ_PosteriorVoITrigger_3rdRS']['overall_em_pct']:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
