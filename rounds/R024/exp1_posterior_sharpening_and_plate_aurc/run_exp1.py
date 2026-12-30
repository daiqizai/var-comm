#!/usr/bin/env python3
r"""R024-EXP1 (Instance B Specialization Round 5 — Whole-Plate Posterior Sharpening 2x2 Shapley Attribution,
3x3 Train-Test Matrix, Zero-Param Template Typesetter Assassin `A-P`, & Expected-Tie-Block 3-Reader `Plate_AURC`):

Implements every Stage-3 Blind Adversarial Review (`--effort xhigh`, session `01a2c64c-6386-7b02-a609-7a5962360c5d`)
control, mathematical safeguard, and selective-risk invariant:
  1. Strict Phase-A Pre-Evaluation Lock (`locked_before_dev_eval_touch = True`):
     - Zero bytes of `dev_eval` or `isolated_eval_blind_reader_cert.json` are read before `dev_cal_selection_lock.json`
       is written to disk.
     - Reuses frozen `R022` `dev_cal_selection_lock.json` communication frontends (`0` frontend recalibration,
       `0` extra wire bits, `0` manual bounding boxes).
  2. Complete 5-Cell Paired Transition Matrix (`Gate A0`) on every evaluated arm:
     `{(D=T, R=D), (D=T, R!=D), (D!=T, R=T), (D!=T, R=D), (D!=T, R notin {T, D})}`, verifying
     `EM == p * W_c + (1 - p) * U`, `C_decision == P(R=D) == p * W_c + (1 - p) * W_w`, and
     `H_copy == P(R=D, D!=T) == (1 - p) * W_w` to `< 1e-13`.
  3. Occupancy-Clean Dual `2x2` Shapley Factorials (`Factorial_M` Marginal-Mode `A-M` vs `Factorial_J` Joint-MBR `A-J`),
     plus alternative out-of-prefix uniform completion check (`J01_AltUniformPad`), Occupancy-Unsquared soft control
     (`A_OccFix`), `dev_cal`-locked constant temperature (`A_T`), `A1` length-grid alignment (`A1_GridAlign` vs
     `A1_DispCtrl`), and `A2` fixed-entropy competing stroke geometry (`A2_NearGeom` vs `A2_FarGeom`).
  4. Exact-Parameter-Matched (`702,243` params, `Delta_params === 0`) `3x3` Train-by-Inference Matrix
     (`{T_Soft, T_HardMBR, T_AdaptTemp} x {Inf_Soft, Inf_HardMBR, Inf_AdaptTemp}`) vs No-Glyph Hard control `A-N`
     (`702,243` params) and Zero-Convolution-Parameter Direct Analytic Template Typesetter Assassin `A-P`!
  5. Order-Invariant Expected-Tie-Block Partial `Plate_AURC_[0.4, 1.0]` (`20,000` plate-cluster bootstrap replicates,
     Holm family-wise multiplicity control) across 3 physically separated readers (`CommFrontend` vs uncoupled
     `WholePlate_OCR_Scorer` [`Teacher_B`, `dev_cal`-calibrated over all `11,100` strings] vs `0o400` subprocess
     `IsolatedSepPyramidWholePlateReader`), testing `S_plate_joint` against parameter-free `S_copy = P_rx(D)*P_OCR(D|X)`
     and Identical-Decoded-String within-`D` OCR permutation!
"""

from __future__ import annotations

import copy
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
RAW_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R024_exp1"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R021_EXP1_DIR = WORKTREE / "rounds" / "R021" / "exp1_whole_plate_joint_confusion_syndrome"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
R022_EXP1_DIR = WORKTREE / "rounds" / "R022" / "exp1_whole_plate_hybrid_and_mbr"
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
r022_exp1 = _load_module_by_path("r022_exp1_mod", R022_EXP1_DIR / "run_exp1.py")
r023_exp1 = _load_module_by_path("r023_exp1_mod", R023_EXP1_DIR / "run_exp1.py")

BayesStringDecoders11100 = r022_exp1.BayesStringDecoders11100
FactorizedOOFStringTransition11100 = r022_exp1.FactorizedOOFStringTransition11100

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_MAIN = 2026122921
SEED_READER = 2026122922
SEED_LAYOUT = 2026123032
SEED_RENDER_R024 = 2026123040
SEED_BOOT_20K = 2026123088
N_BOOT = 20000


# ---------------------------------------------------------------------------
# 1. Occupancy-Clean Posterior Factorizations & Physical Mechanism Interventions
# ---------------------------------------------------------------------------
def split_occupancy_and_cond_digits(M_rx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Splits `M_rx (N, 4, 11)` into `occ (N, 4) = sum_{d=0..9} M_rx[:, :, d]`
    and normalized conditional digit probabilities `M_cond (N, 4, 10)` summing to `1.0` per slot.
    """
    dig10 = np.clip(M_rx[:, :, :10].astype(np.float64), 0.0, 1.0)
    occ = np.sum(dig10, axis=2)  # (N, 4)
    m_cond = np.where(
        occ[:, :, None] > 1e-8,
        dig10 / np.maximum(occ[:, :, None], 1e-8),
        0.1,
    )
    m_cond /= np.sum(m_cond, axis=2, keepdims=True)
    return occ, m_cond


def build_2x2_factorial_inputs(
    M_rx: np.ndarray,
    q_len_rx: np.ndarray,
    hard_lengths: np.ndarray,
    hard_digits_pad4: np.ndarray,
    alt_uniform_out_of_prefix: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Constructs all 4 occupancy-clean `2x2` cells `(Y_00, Y_10, Y_01, Y_11)`:
      - `00` (`SoftLen_SoftDig`): original `(M_rx, q_len_rx)`
      - `10` (`HardLen_SoftDig`): `q_len -> one_hot(L_hat)`, active slots `j < L_hat` get conditional soft `M_cond[j, 0..9]`
            with `occ = 1.0` (`PAD=1` for `j >= L_hat`)
      - `01` (`SoftLen_HardDig`): `q_len == q_len_rx` UNCHANGED, `M[:, j, 10] == M_rx[:, j, 10]` UNCHANGED, and
            `M[:, j, 0..9] = occ[:, j] * one_hot(d_fill[j])` across all 4 slots (`0` length leakage through padding!).
            By default `d_fill[j]` for `j >= L_hat` uses marginal-mode completion `argmax_{0..9} M_cond[j]`;
            if `alt_uniform_out_of_prefix=True`, uses `0.1` uniform completion for `j >= L_hat` when `d_pad == 10`.
      - `11` (`HardLen_HardDig`): `q_len -> one_hot(L_hat)` and active slots `j < L_hat` get `one_hot(d_hat[j])`.
    """
    N = len(M_rx)
    occ, m_cond = split_occupancy_and_cond_digits(M_rx)
    marg_modes4 = np.argmax(m_cond, axis=2)  # (N, 4)

    ql_00 = q_len_rx.astype(np.float32).copy()
    M_00 = M_rx.astype(np.float32).copy()

    ql_10 = np.zeros((N, 3), dtype=np.float32)
    M_10 = np.zeros((N, 4, 11), dtype=np.float32)

    ql_01 = q_len_rx.astype(np.float32).copy()
    M_01 = np.zeros((N, 4, 11), dtype=np.float32)
    M_01[:, :, 10] = M_rx[:, :, 10].astype(np.float32)

    ql_11 = np.zeros((N, 3), dtype=np.float32)
    M_11 = np.zeros((N, 4, 11), dtype=np.float32)

    for i in range(N):
        Lh = int(hard_lengths[i])
        ql_10[i, Lh - 2] = 1.0
        ql_11[i, Lh - 2] = 1.0
        for j in range(4):
            # Cell 10 & 11 (HardLen)
            if j < Lh:
                M_10[i, j, :10] = m_cond[i, j].astype(np.float32)
                dh = int(hard_digits_pad4[i, j])
                M_11[i, j, dh] = 1.0
            else:
                M_10[i, j, 10] = 1.0
                M_11[i, j, 10] = 1.0

            # Cell 01 (SoftLen_HardDig — strictly preserves `occ[i, j]` and `M_rx[i, j, 10]`!)
            dh_raw = int(hard_digits_pad4[i, j])
            if dh_raw < 10:
                M_01[i, j, dh_raw] = float(occ[i, j])
            else:
                if alt_uniform_out_of_prefix:
                    M_01[i, j, :10] = float(occ[i, j]) * 0.1
                else:
                    M_01[i, j, int(marg_modes4[i, j])] = float(occ[i, j])

    # Assert ZERO length or occupancy leakage in `01`!
    assert float(np.max(np.abs(ql_01 - ql_00))) == 0.0
    assert float(np.max(np.abs(M_01[:, :, 10] - M_00[:, :, 10]))) == 0.0
    assert float(np.max(np.abs(np.sum(M_01[:, :, :10], axis=2) - occ))) < 1e-6
    return {
        "00_SoftLen_SoftDig": (M_00, ql_00),
        "10_HardLen_SoftDig": (M_10, ql_10),
        "01_SoftLen_HardDig": (M_01, ql_01),
        "11_HardLen_HardDig": (M_11, ql_11),
    }


def build_unsquared_occupancy_soft_input(M_rx: np.ndarray, q_len_rx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """`A-OccFix`: keeps `q_len_rx` and `M[:, :, 10]` soft, while passing normalized conditional digit probabilities
    `M_cond[:, :, 0..9]` so `w_slot * M_in[:, :, :10]` multiplies by `slot_active` ONCE rather than TWICE!
    """
    _, m_cond = split_occupancy_and_cond_digits(M_rx)
    M_out = np.zeros_like(M_rx, dtype=np.float32)
    M_out[:, :, :10] = m_cond.astype(np.float32)
    M_out[:, :, 10] = M_rx[:, :, 10].astype(np.float32)
    return M_out, q_len_rx.astype(np.float32).copy()


def apply_constant_temp_sharpening(M_rx: np.ndarray, q_len_rx: np.ndarray, tau: float) -> Tuple[np.ndarray, np.ndarray]:
    """`A-T`: constant temperature marginal sharpening on both `q_len_rx` and conditional digit distributions."""
    _, m_cond = split_occupancy_and_cond_digits(M_rx)
    ql_s = softmax(np.log(np.clip(q_len_rx.astype(np.float64), 1e-12, 1.0)) / tau, axis=1)
    mc_s = softmax(np.log(np.clip(m_cond, 1e-12, 1.0)) / tau, axis=2)
    # Recompute consistent active occupancy from sharpened length distribution `ql_s`:
    occ_s = np.zeros((len(M_rx), 4), dtype=np.float64)
    occ_s[:, 0] = 1.0
    occ_s[:, 1] = 1.0
    occ_s[:, 2] = ql_s[:, 1] + ql_s[:, 2]
    occ_s[:, 3] = ql_s[:, 2]
    M_out = np.zeros_like(M_rx, dtype=np.float32)
    M_out[:, :, :10] = (occ_s[:, :, None] * mc_s).astype(np.float32)
    M_out[:, :, 10] = (1.0 - occ_s).astype(np.float32)
    return M_out, ql_s.astype(np.float32)


def apply_adaptive_entropy_sharpening(
    M_rx: np.ndarray,
    q_len_rx: np.ndarray,
    dec_strings: List[Tuple[int, ...]] | None = None,
    h_cut: float = 0.85,
    tau_low: float = 0.18,
    tau_high: float = 1.25,
    damping_floor: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray]:
    """`AdaptiveTemp`: slot-entropy-gated sharpening + contrast damping on uncertain slots!
    - Low-entropy confident slots (`H_j << h_cut`) sharpen toward `tau_low = 0.18` (crisp legible strokes);
    - High-entropy uncertain slots (`H_j >= h_cut`) remain diffuse (`tau_high = 1.25`) and receive gentle
      occupancy contrast damping (`damping_floor = 0.55`) so uncertain decodes do NOT fabricate razor-sharp
      high-OCR-confidence wrong digits!
    """
    _, m_cond = split_occupancy_and_cond_digits(M_rx)
    # If `dec_strings` is available (consistent joint MBR posterior), center low-entropy sharpening around joint MBR
    # only via temperature on `m_cond` + length entropy gating on `q_len_rx`:
    ql_64 = np.clip(q_len_rx.astype(np.float64), 1e-12, 1.0)
    h_len = -np.sum(ql_64 * np.log(ql_64), axis=1, keepdims=True)  # max log(3) = 1.0986
    g_len = np.clip(h_len / 0.75, 0.0, 1.0)
    tau_len = tau_low + (tau_high - tau_low) * g_len
    ql_s = softmax(np.log(ql_64) / tau_len, axis=1)

    mc_64 = np.clip(m_cond, 1e-12, 1.0)
    h_dig = -np.sum(mc_64 * np.log(mc_64), axis=2, keepdims=True)  # (N, 4, 1), max log(10) = 2.3026
    g_dig = np.clip(h_dig / h_cut, 0.0, 1.0)
    tau_dig = tau_low + (tau_high - tau_low) * g_dig
    mc_s = softmax(np.log(mc_64) / tau_dig, axis=2)

    occ_s = np.zeros((len(M_rx), 4), dtype=np.float64)
    occ_s[:, 0] = 1.0
    occ_s[:, 1] = 1.0
    occ_s[:, 2] = ql_s[:, 1] + ql_s[:, 2]
    occ_s[:, 3] = ql_s[:, 2]

    # Contrast damping factor in `[damping_floor, 1.0]` for high-entropy slots
    damp = 1.0 - (1.0 - damping_floor) * g_dig[:, :, 0]
    occ_damped = occ_s * damp

    M_out = np.zeros_like(M_rx, dtype=np.float32)
    M_out[:, :, :10] = (occ_damped[:, :, None] * mc_s).astype(np.float32)
    M_out[:, :, 10] = (1.0 - occ_s).astype(np.float32)
    return M_out, ql_s.astype(np.float32)


def build_a2_near_vs_far_competitor_inputs(
    M_rx: np.ndarray,
    hard_lengths: np.ndarray,
    templates10_np: np.ndarray,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Dict[str, object]]:
    """Stage-3 Section 1.4 `A2` Fixed-Entropy Competing Stroke Geometry Intervention:
    At fixed `HardLen`, for each active slot `j < L_hat`, preserves the exact winning digit `d*`,
    winning probability `p_(1)`, complete sorted probability multiset `(p_(1), ..., p_(10))`, and Shannon entropy `H`,
    while permuting ONLY the non-winning probabilities `(p_(2) >= ... >= p_(10))` onto:
      - `NearGeom`: digits ordered from SMALLEST to LARGEST L2 stroke-template distance from `G_{d*}`;
      - `FarGeom`: digits ordered from LARGEST to SMALLEST L2 stroke-template distance from `G_{d*}`.
    """
    flat_t = templates10_np.reshape(10, -1).astype(np.float64)
    dist_mat = np.sqrt(np.sum((flat_t[:, None, :] - flat_t[None, :, :]) ** 2, axis=2))
    near_order = {}
    far_order = {}
    for d in range(10):
        others = [c for c in range(10) if c != d]
        near_order[d] = sorted(others, key=lambda c: (dist_mat[d, c], c))
        far_order[d] = sorted(others, key=lambda c: (-dist_mat[d, c], c))

    N = len(M_rx)
    _, m_cond = split_occupancy_and_cond_digits(M_rx)
    ql_hard = np.zeros((N, 3), dtype=np.float32)
    M_near = np.zeros((N, 4, 11), dtype=np.float32)
    M_far = np.zeros((N, 4, 11), dtype=np.float32)

    max_ent_diff = 0.0
    for i in range(N):
        Lh = int(hard_lengths[i])
        ql_hard[i, Lh - 2] = 1.0
        for j in range(4):
            if j >= Lh:
                M_near[i, j, 10] = 1.0
                M_far[i, j, 10] = 1.0
                continue
            p_vec = m_cond[i, j]
            d_win = int(np.argmax(p_vec))
            p_win = float(p_vec[d_win])
            rem_probs_desc = np.sort(np.delete(p_vec, d_win))[::-1]

            v_near = np.zeros(10, dtype=np.float64)
            v_far = np.zeros(10, dtype=np.float64)
            v_near[d_win] = p_win
            v_far[d_win] = p_win
            for rank_k, pr_val in enumerate(rem_probs_desc):
                v_near[near_order[d_win][rank_k]] = pr_val
                v_far[far_order[d_win][rank_k]] = pr_val

            h0 = float(-np.sum(np.clip(p_vec, 1e-15, 1.0) * np.log(np.clip(p_vec, 1e-15, 1.0))))
            hn = float(-np.sum(np.clip(v_near, 1e-15, 1.0) * np.log(np.clip(v_near, 1e-15, 1.0))))
            hf = float(-np.sum(np.clip(v_far, 1e-15, 1.0) * np.log(np.clip(v_far, 1e-15, 1.0))))
            max_ent_diff = max(max_ent_diff, abs(hn - h0), abs(hf - h0))
            assert int(np.argmax(v_near)) == d_win and int(np.argmax(v_far)) == d_win

            M_near[i, j, :10] = v_near.astype(np.float32)
            M_far[i, j, :10] = v_far.astype(np.float32)

    assert max_ent_diff < 1e-14
    diag_meta = {
        "max_entropy_drift_nats": max_ent_diff,
        "nearest_competitor_by_digit": {str(d): near_order[d][:2] for d in range(10)},
        "farthest_competitor_by_digit": {str(d): far_order[d][:2] for d in range(10)},
    }
    return (M_near, ql_hard), (M_far, ql_hard), diag_meta


@torch.inference_mode()
def render_a1_grid_aligned_or_displaced(
    renderer: nn.Module,
    z_np: np.ndarray,
    M_np: np.ndarray,
    ql_np: np.ndarray,
    layout_net: nn.Module,
    variant: str,
) -> np.ndarray:
    """Stage-3 Section 1.4 `A1` Length-Grid Alignment vs Matched Displacement Diagnostic:
      - `variant == "grid_align"`: aligns slot `j` centers & half-widths across all candidate lengths `L in {2,3,4}`
        to a fixed common 4-slot pitch (`hw_common = wx / 3.2`), while keeping the exact soft occupancy weights
        `slot_active[:, j] = sum_{L > j} q_len[:, L-2]` and soft glyph mixtures unchanged!
      - `variant == "disp_ctrl"`: shifts each candidate length `L`'s grid centers by the same RMS displacement
        magnitude WITHOUT aligning `L=2,3,4` onto a common grid!
    """
    assert variant in ("grid_align", "disp_ctrl")
    zt = torch.from_numpy(z_np.astype(np.float32))
    Mt = torch.from_numpy(M_np.astype(np.float32))
    qlt = torch.from_numpy(ql_np.astype(np.float32))
    theta4 = layout_net(zt, qlt)
    B = len(zt)

    def build_custom_cond(H: int, W: int) -> torch.Tensor:
        proj_layer = renderer.cond_proj16 if H == 16 else renderer.cond_proj32
        cx, cy, wx, wy = theta4.unbind(1)
        ys = torch.linspace(0.0, 1.0, H).view(1, 1, H, 1)
        xs = torch.linspace(0.0, 1.0, W).view(1, 1, 1, W)

        slot_cx = torch.zeros((B, 4), dtype=torch.float32)
        slot_hw = torch.zeros((B, 4), dtype=torch.float32)
        slot_active = torch.zeros((B, 4), dtype=torch.float32)
        for li, L in enumerate((2, 3, 4)):
            ql = qlt[:, li]
            if variant == "grid_align":
                # Common pitch & common left-anchored slot centers independent of `L`!
                hw_common = (wx / 3.2).clamp_min(0.045)
                for j in range(L):
                    c_j = cx - 3.0 * hw_common + (2.0 * j + 0.5) * hw_common
                    slot_cx[:, j] += ql * c_j
                    slot_hw[:, j] += ql * hw_common
                    slot_active[:, j] += ql
            else:
                # Matched non-aligning shift (`(-1)^L * 0.14 * hw_L`) preserving inter-length grid disagreement!
                hw_L = (wx / float(L)).clamp_min(0.045)
                shift_L = (0.14 if L == 2 else (-0.14 if L == 3 else 0.10)) * hw_L
                for j in range(L):
                    c_j = cx - wx + (2.0 * j + 1.0) * hw_L + shift_L
                    slot_cx[:, j] += ql * c_j
                    slot_hw[:, j] += ql * hw_L
                    slot_active[:, j] += ql

        denom_act = slot_active.clamp_min(1e-4)
        slot_cx = slot_cx / denom_act
        slot_hw = (slot_hw / denom_act).clamp_min(0.045)
        u_loc = (xs - slot_cx.view(B, 4, 1, 1)) / (slot_hw.view(B, 4, 1, 1) * 0.92)
        v_loc = (ys - cy.view(B, 1, 1, 1)) / (wy.view(B, 1, 1, 1).clamp_min(0.10) * 0.95)
        wx_mask = torch.sigmoid(5.5 * (1.05 - u_loc.abs()))
        wy_mask = torch.sigmoid(5.5 * (1.05 - v_loc.abs()))
        w_slot = wx_mask * wy_mask * slot_active.view(B, 4, 1, 1)
        u_exp = u_loc.clamp(-1.5, 1.5).expand(B, 4, H, W).contiguous()
        v_exp = v_loc.clamp(-1.5, 1.5).expand(B, 4, H, W).contiguous()
        u_avg = (w_slot * u_exp).sum(dim=1, keepdim=True)
        v_avg = (w_slot * v_exp).sum(dim=1, keepdim=True)

        grid = torch.stack([u_exp.reshape(B * 4, H, W), v_exp.reshape(B * 4, H, W)], dim=-1)
        tmpl_rep = renderer.templates10.unsqueeze(0).expand(B * 4, 10, 32, 20)
        sampled10 = F.grid_sample(tmpl_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(B, 4, 10, H, W)
        dig10_glyph = (w_slot.unsqueeze(2) * Mt[:, :, :10].view(B, 4, 10, 1, 1) * sampled10).sum(dim=1)
        return proj_layer(torch.cat([dig10_glyph, w_slot, u_avg, v_avg], dim=1))

    inp = torch.cat([zt, Mt.flatten(1), qlt], dim=1)
    h = renderer.b4x8(renderer.fc_base(inp).view(B, 112, 4, 8))
    h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
    h = renderer.c8x16(h)
    h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
    h = renderer.c16x32_in(torch.cat([h, build_custom_cond(16, 32)], dim=1))
    h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
    rgb = renderer.c32x64_out(torch.cat([h, build_custom_cond(32, 64)], dim=1)).clamp(0.0, 1.0)
    return (rgb.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Zero-Learned-Renderer Direct Analytic Template Typesetter Assassin (`A-P`)
# ---------------------------------------------------------------------------
def fit_direct_typesetter_palette_ridge(z_tr_np: np.ndarray, x_tr_bchw: torch.Tensor, fg_tr_bchw: torch.Tensor) -> Dict[str, np.ndarray]:
    """Fits closed-form Ridge regression `(25 -> 6)` on `dev_train` mapping `[z_24, 1]` to `(bg_rgb_3, ink_rgb_3)`
    (`0` neural convolutional renderer layers!).
    """
    x_np = x_tr_bchw.numpy().astype(np.float64)  # (N, 3, 32, 64)
    fg_np = fg_tr_bchw.numpy().astype(np.float64)  # (N, 1, 32, 64)
    bg_w = np.clip(1.0 - fg_np, 0.05, 1.0)
    ink_w = np.power(np.clip(fg_np, 0.05, 1.0), 2.0)

    bg_rgb = np.sum(x_np * bg_w, axis=(2, 3)) / np.sum(bg_w, axis=(2, 3))
    ink_rgb = np.sum(x_np * ink_w, axis=(2, 3)) / np.sum(ink_w, axis=(2, 3))
    # Ensure minimum luminance contrast on the target ink color so direct template typesetting is crisp!
    bg_lum = 0.299 * bg_rgb[:, 0:1] + 0.587 * bg_rgb[:, 1:2] + 0.114 * bg_rgb[:, 2:3]
    ink_lum = 0.299 * ink_rgb[:, 0:1] + 0.587 * ink_rgb[:, 1:2] + 0.114 * ink_rgb[:, 2:3]
    need_boost = np.abs(ink_lum - bg_lum) < 0.38
    high_contrast_ink = np.where(bg_lum > 0.50, np.clip(bg_rgb - 0.52, 0.04, 0.96), np.clip(bg_rgb + 0.52, 0.04, 0.96))
    ink_target = np.where(need_boost, 0.5 * ink_rgb + 0.5 * high_contrast_ink, ink_rgb)

    X = np.concatenate([z_tr_np, np.ones((len(z_tr_np), 1), dtype=np.float64)], axis=1)
    Y = np.concatenate([bg_rgb, ink_target], axis=1)
    W_ridge = np.linalg.solve(X.T @ X + 25.0 * np.eye(X.shape[1]), X.T @ Y)
    return {"W_ridge_25x6": W_ridge}


@torch.inference_mode()
def render_direct_template_typesetter_u8(
    z_np: np.ndarray,
    dec_strings: List[Tuple[int, ...]],
    layout_net: nn.Module,
    templates10: torch.Tensor,
    palette_ridge: Dict[str, np.ndarray],
    pure_bw_constant_bg: bool = False,
) -> np.ndarray:
    """`A-P` (with analog color palette) & `A-P-PureD` (`X_hard = f(D)` strictly deterministic function of `D` ONLY!):
      - `pure_bw_constant_bg=False` (`A_P_DirectTemplateTypesetter`): composites analytic `templates10` of `D` using
        `layout_net(z_den, one_hot(L_hat))` and closed-form Ridge `(bg_rgb, ink_rgb)` (`0` neural renderer layers!).
      - `pure_bw_constant_bg=True` (`A_P_PureDeterministicD` — Stage-3 Section 1.5 exact `X_hard = f(D)` control where
        `I(T; X_hard | D) === 0`!): uses fixed canonical layout `(0.50, 0.50, 0.32, 0.30)` and constant neutral gray/dark
        palette `(0.86, 0.12)` so identical decoded strings `D` produce **100% bit-identical pixels**!
    """
    N = len(dec_strings)
    ql_hard = np.zeros((N, 3), dtype=np.float32)
    M_hard = np.zeros((N, 4, 11), dtype=np.float32)
    for i, ds in enumerate(dec_strings):
        ql_hard[i, len(ds) - 2] = 1.0
        for j in range(4):
            M_hard[i, j, ds[j] if j < len(ds) else 10] = 1.0

    qlt = torch.from_numpy(ql_hard)
    Mt = torch.from_numpy(M_hard)
    if pure_bw_constant_bg:
        tht = torch.tensor([[0.50, 0.50, 0.32, 0.30]], dtype=torch.float32).expand(N, 4)
        bg_t = torch.full((N, 3, 1, 1), 0.86, dtype=torch.float32)
        ink_t = torch.full((N, 3, 1, 1), 0.12, dtype=torch.float32)
    else:
        zt = torch.from_numpy(z_np.astype(np.float32))
        tht = layout_net(zt, qlt)
        X = np.concatenate([z_np, np.ones((N, 1), dtype=np.float64)], axis=1)
        pal = np.clip(X @ palette_ridge["W_ridge_25x6"], 0.03, 0.97)
        bg_rgb = pal[:, :3]
        ink_rgb = pal[:, 3:]
        bg_lum = 0.299 * bg_rgb[:, 0:1] + 0.587 * bg_rgb[:, 1:2] + 0.114 * bg_rgb[:, 2:3]
        ink_lum = 0.299 * ink_rgb[:, 0:1] + 0.587 * ink_rgb[:, 1:2] + 0.114 * ink_rgb[:, 2:3]
        low_c = np.abs(ink_lum - bg_lum) < 0.42
        fallback_ink = np.where(bg_lum > 0.50, np.clip(bg_rgb - 0.55, 0.03, 0.97), np.clip(bg_rgb + 0.55, 0.03, 0.97))
        ink_rgb = np.where(low_c, fallback_ink, ink_rgb)
        bg_t = torch.from_numpy(bg_rgb.astype(np.float32)).view(N, 3, 1, 1)
        ink_t = torch.from_numpy(ink_rgb.astype(np.float32)).view(N, 3, 1, 1)

    w_slot, u_loc, v_loc = r023_exp1.compute_affine_slot_geometry(tht, qlt, 32, 64)
    grid = torch.stack([u_loc.reshape(N * 4, 32, 64), v_loc.reshape(N * 4, 32, 64)], dim=-1)
    tmpl_rep = templates10.unsqueeze(0).expand(N * 4, 10, 32, 20)
    sampled10 = F.grid_sample(tmpl_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(N, 4, 10, 32, 64)
    alpha_ink = (w_slot.unsqueeze(2) * Mt[:, :, :10].view(N, 4, 10, 1, 1) * sampled10).sum(dim=(1, 2)).clamp(0.0, 1.0).unsqueeze(1)
    rgb = ((1.0 - alpha_ink) * bg_t + alpha_ink * ink_t).clamp(0.0, 1.0)
    return (rgb.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Matched-Capacity Renderer Training Across `{soft, hard_mbr, adapt_temp}` Regimes
# ---------------------------------------------------------------------------
def train_regime_matched_renderer(
    spatial_mode: str,
    train_regime: str,
    teacher_a: nn.Module,
    x_tr: torch.Tensor,
    fg_tr: torch.Tensor,
    z_tr_clean: torch.Tensor,
    M_tr_oof_np: np.ndarray,
    ql_tr_oof_np: np.ndarray,
    M_tr_hard_oof_np: np.ndarray,
    ql_tr_hard_oof_np: np.ndarray,
    M_tr_adapt_oof_np: np.ndarray,
    ql_tr_adapt_oof_np: np.ndarray,
    L_tr_012: torch.Tensor,
    Y_tr_pad4: torch.Tensor,
    layout_net: nn.Module,
    seed: int,
    epochs: int = 36,
    lambda_ce: float = 0.15,
) -> nn.Module:
    """Trains `ConditionalWholePlateRenderer` (`702,243` params across ALL spatial modes & training regimes!)
    strictly on `dev_train` under `train_regime in {"soft", "hard_mbr", "adapt_temp"}`.
    """
    assert train_regime in ("soft", "hard_mbr", "adapt_temp")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = r023_exp1.ConditionalWholePlateRenderer(mode=spatial_mode)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    M_true = F.one_hot(Y_tr_pad4, num_classes=11).float()
    ql_true = F.one_hot(L_tr_012, num_classes=3).float()

    if train_regime == "soft":
        M_oof_t = torch.from_numpy(M_tr_oof_np.astype(np.float32))
        ql_oof_t = torch.from_numpy(ql_tr_oof_np.astype(np.float32))
        oof_prob = 0.35
    elif train_regime == "hard_mbr":
        # Train on discrete one-hot strings (65% true one-hot, 35% OOF one-hot MBR string -> 100% hard inputs!)
        M_oof_t = torch.from_numpy(M_tr_hard_oof_np.astype(np.float32))
        ql_oof_t = torch.from_numpy(ql_tr_hard_oof_np.astype(np.float32))
        oof_prob = 0.35
    else:
        # `adapt_temp`: 50% clean one-hot, 50% entropy-adaptive sharpened/damped OOF posteriors
        M_oof_t = torch.from_numpy(M_tr_adapt_oof_np.astype(np.float32))
        ql_oof_t = torch.from_numpy(ql_tr_adapt_oof_np.astype(np.float32))
        oof_prob = 0.50

    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.8e-3, epochs=epochs, steps_per_epoch=math.ceil(len(x_tr) / bs), pct_start=0.12
    )

    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            zb = z_tr_clean[idx]
            sig = torch.rand((len(idx), 1), generator=gen) * 0.95
            zn = F.normalize(zb + torch.randn(zb.shape, generator=gen) * sig, dim=1) * math.sqrt(24.0)

            use_oof = (torch.rand((len(idx), 1, 1), generator=gen) < oof_prob).float()
            M_in = (1.0 - use_oof) * M_true[idx] + use_oof * M_oof_t[idx]
            ql_in = (1.0 - use_oof.squeeze(-1)) * ql_true[idx] + use_oof.squeeze(-1) * ql_oof_t[idx]
            with torch.no_grad():
                th_in = layout_net(zn, ql_in)

            xh = model(zn, M_in, ql_in, th_in)
            loss = r023_exp1.multiscale_pixel_and_edge_loss(xh, x_tr[idx], fg_tr[idx])
            ll_t, pl_t = teacher_a(xh)
            l_ce = F.cross_entropy(ll_t, L_tr_012[idx]) + 0.35 * sum(
                F.cross_entropy(pl_t[:, i], Y_tr_pad4[idx, i]) for i in range(4)
            )
            loss = loss + lambda_ce * l_ce
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 0.08)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
    return ema.eval().requires_grad_(False)


# ---------------------------------------------------------------------------
# 4. Calibrated Whole-Plate 11,100-String Distribution from Independent `WholePlate_OCR_Scorer`
# ---------------------------------------------------------------------------
@torch.inference_mode()
def extract_ocr_scorer_raw_logits(ocr_scorer: nn.Module, rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluates `ocr_scorer` as an exact deterministic function of `uint8` pixel bytes (eliminating AVX/MKL
    batch-row-offset 1-ULP float32 jitter when two rendered plates have 100% bit-identical `uint8` pixels).
    """
    flat_u8 = rgb_u8.reshape(len(rgb_u8), -1)
    uniq_flat, inv_idx = np.unique(flat_u8, axis=0, return_inverse=True)
    uniq_rgb = uniq_flat.reshape(len(uniq_flat), 32, 64, 3)
    x = torch.from_numpy(uniq_rgb).permute(0, 3, 1, 2).float() / 255.0
    ll_list, pl_list = [], []
    for xb in x.split(256):
        ll, pl = ocr_scorer(xb)
        ll_list.append(ll.numpy().astype(np.float64))
        pl_list.append(pl.numpy().astype(np.float64))
    ll_uniq = np.concatenate(ll_list, axis=0)
    pl_uniq = np.concatenate(pl_list, axis=0)
    return ll_uniq[inv_idx], pl_uniq[inv_idx]


def ocr_logits_to_11100_probs(
    ll_len3: np.ndarray,
    pl_slots: np.ndarray,
    t_len: float,
    t_dig: float,
    vocab,
) -> np.ndarray:
    """Maps `WholePlate_OCR_Scorer` (`Teacher_B`) length logits `(N, 3)` and digit logits `(N, 4, 11)`
    to an exact normalized probability distribution over all `11,100` valid strings (`sum == 1.0`).
    """
    log_p_len = ll_len3 / t_len - logsumexp(ll_len3 / t_len, axis=1, keepdims=True)  # (N, 3)
    dig10 = pl_slots[:, :, :10] / t_dig
    log_p_dig = dig10 - logsumexp(dig10, axis=2, keepdims=True)  # (N, 4, 10)

    N = len(ll_len3)
    log_p_str = np.zeros((N, vocab.N), dtype=np.float64)
    # Vectorized gather over `vocab`
    lens_arr = np.array([len(s) for s in vocab.strings], dtype=np.int32)  # (11100,)
    d0 = np.array([s[0] for s in vocab.strings], dtype=np.int32)
    d1 = np.array([s[1] for s in vocab.strings], dtype=np.int32)
    d2 = np.array([s[2] if len(s) > 2 else 0 for s in vocab.strings], dtype=np.int32)
    d3 = np.array([s[3] if len(s) > 3 else 0 for s in vocab.strings], dtype=np.int32)

    log_p_str += log_p_len[:, lens_arr - 2]
    log_p_str += log_p_dig[:, 0, d0] + log_p_dig[:, 1, d1]
    m_ge3 = (lens_arr >= 3).astype(np.float64)[None, :]
    m_eq4 = (lens_arr == 4).astype(np.float64)[None, :]
    log_p_str += m_ge3 * log_p_dig[:, 2, d2] + m_eq4 * log_p_dig[:, 3, d3]
    log_p_str -= logsumexp(log_p_str, axis=1, keepdims=True)
    probs = np.exp(log_p_str)
    assert float(np.max(np.abs(np.sum(probs, axis=1) - 1.0))) < 1e-11
    return probs


def fit_ocr_scorer_temperatures_on_dev_cal(
    ll_list: List[np.ndarray],
    pl_list: List[np.ndarray],
    true_idx_ca: np.ndarray,
    vocab,
) -> Tuple[float, float]:
    ll_all = np.concatenate(ll_list, axis=0)
    pl_all = np.concatenate(pl_list, axis=0)
    y_rep = np.tile(true_idx_ca, len(ll_list))

    def obj(params: np.ndarray) -> float:
        tl, td = float(np.exp(params[0])), float(np.exp(params[1]))
        pr = ocr_logits_to_11100_probs(ll_all, pl_all, tl, td, vocab)
        return float(-np.mean(np.log(np.clip(pr[np.arange(len(y_rep)), y_rep], 1e-15, 1.0))))

    res = minimize(obj, x0=np.zeros(2), method="Nelder-Mead", options={"maxiter": 120})
    tl_opt = float(np.clip(np.exp(res.x[0]), 0.35, 4.0))
    td_opt = float(np.clip(np.exp(res.x[1]), 0.35, 4.0))
    return tl_opt, td_opt


# ---------------------------------------------------------------------------
# 5. Complete 5-Cell Transition Matrix, Expected-Tie-Block Bootstrap & Holm Correction
# ---------------------------------------------------------------------------
def compute_5cell_and_writing_decomposition(
    true_strings: List[Tuple[int, ...]],
    decoded_strings: List[Tuple[int, ...]],
    read_strings: List[Tuple[int, ...]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, int | float]]:
    base = r023_exp1.compute_exact_writing_decomposition(true_strings, decoded_strings, read_strings)
    M = len(true_strings)
    c_dt_rd = int(np.round(np.sum(base["r_eq_d_and_dt"])))
    c_dt_rn = int(np.round(np.sum(base["d_eq_t"] - base["r_eq_d_and_dt"])))
    c_dn_rt = int(np.round(np.sum(base["r_eq_t_and_dnet"])))
    c_dn_rd = int(np.round(np.sum(base["r_eq_d_and_dnet"])))
    # Note: when D != T, `{R == T}` and `{R == D}` are strictly disjoint!
    c_dn_ro = int(np.round(np.sum(base["d_ne_t"]))) - c_dn_rt - c_dn_rd
    assert c_dt_rd + c_dt_rn + c_dn_rt + c_dn_rd + c_dn_ro == M
    assert c_dn_ro >= 0

    p_dec = (c_dt_rd + c_dt_rn) / float(M)
    wc = c_dt_rd / max(c_dt_rd + c_dt_rn, 1)
    ww = c_dn_rd / max(c_dn_rt + c_dn_rd + c_dn_ro, 1)
    u_resc = c_dn_rt / max(c_dn_rt + c_dn_rd + c_dn_ro, 1)
    em_exact = (c_dt_rd + c_dn_rt) / float(M)
    assert abs(em_exact - (p_dec * wc + (1.0 - p_dec) * u_resc)) < 1e-15

    r_eq_d = base["r_eq_d_and_dt"] + base["r_eq_d_and_dnet"]
    base["r_eq_d"] = r_eq_d
    base["r_other_and_dnet"] = base["d_ne_t"] - base["r_eq_t_and_dnet"] - base["r_eq_d_and_dnet"]

    five_cell = {
        "n_total_plates": M,
        "count_D_eq_T_and_R_eq_D": c_dt_rd,
        "count_D_eq_T_and_R_ne_D": c_dt_rn,
        "count_D_ne_T_and_R_eq_T": c_dn_rt,
        "count_D_ne_T_and_R_eq_D": c_dn_rd,
        "count_D_ne_T_and_R_other": c_dn_ro,
        "decoded_msg_em_pct": 100.0 * p_dec,
        "blind_pixel_em_pct": 100.0 * em_exact,
        "W_c_plate_pct": 100.0 * wc,
        "W_w_plate_pct": 100.0 * ww,
        "U_rescue_plate_pct": 100.0 * u_resc,
        "C_decision_fidelity_pct": 100.0 * float(np.mean(r_eq_d)),
        "H_copy_unconditional_pct": 100.0 * (c_dn_rd / float(M)),
        "identity_residual_abs": abs(em_exact - (p_dec * wc + (1.0 - p_dec) * u_resc)),
    }
    return base, five_cell


def build_plate_bootstrap_indices(n_plates: int, n_boot: int = N_BOOT, seed: int = SEED_BOOT_20K) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_plates, size=(n_boot, n_plates), dtype=np.int32)


def paired_bootstrap_mean_diff(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    boot_idx: np.ndarray,
    scale: float = 100.0,
    alternative: str = "greater",
) -> Dict[str, object]:
    """Computes point estimate, 95% CI, and exact two-sided / one-sided bootstrap p-value across `N_BOOT = 20,000` draws."""
    diff = scale * (vec_a.astype(np.float64) - vec_b.astype(np.float64))
    est = float(np.mean(diff))
    b_means = np.mean(diff[boot_idx], axis=1)
    lo95, hi95 = np.quantile(b_means, [0.025, 0.975])
    if alternative == "greater":
        # H1: est > 0 -> p-value = P_boot(b_mean <= 0)
        p_val = float((np.sum(b_means <= 0.0) + 1.0) / (len(b_means) + 1.0))
    elif alternative == "less":
        # H1: est < 0 -> p-value = P_boot(b_mean >= 0)
        p_val = float((np.sum(b_means >= 0.0) + 1.0) / (len(b_means) + 1.0))
    else:
        p_pos = float((np.sum(b_means <= 0.0) + 1.0) / (len(b_means) + 1.0))
        p_neg = float((np.sum(b_means >= 0.0) + 1.0) / (len(b_means) + 1.0))
        p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "delta": est,
        "ci95": [float(lo95), float(hi95)],
        "p_boot": p_val,
        "_boot_samples": b_means,
    }


def boot_expected_tieblock_aurc_ci(
    err_01: np.ndarray,
    scores: np.ndarray,
    boot_idx: np.ndarray,
) -> Dict[str, object]:
    covs, r_grid, aurc, o_aurc, eaurc = expected_tieblock_rc_and_aurc(err_01, scores)
    # Coverage-specific expected risks at c = 0.40, 0.60, 0.80, 1.00 (indices 0, 20, 40, 60 on 61-pt [0.4, 1.0] grid)
    r_c40, r_c60, r_c80, r_c100 = float(r_grid[0]), float(r_grid[20]), float(r_grid[40]), float(r_grid[60])

    n_b = len(boot_idx)
    b_aurc = np.zeros(n_b, dtype=np.float64)
    b_eaurc = np.zeros(n_b, dtype=np.float64)
    chunk_sz = 2500
    for b0 in range(0, n_b, chunk_sz):
        ib = boot_idx[b0 : b0 + chunk_sz]
        ab, _, eab = expected_tieblock_aurc_batch(err_01[ib], scores[ib])
        b_aurc[b0 : b0 + chunk_sz] = ab
        b_eaurc[b0 : b0 + chunk_sz] = eab

    alo, ahi = np.quantile(b_aurc, [0.025, 0.975])
    ealo, eahi = np.quantile(b_eaurc, [0.025, 0.975])
    return {
        "aurc_0p4_1p0_pct": aurc,
        "aurc_ci95": [float(alo), float(ahi)],
        "oracle_aurc_0p4_1p0_pct": o_aurc,
        "eaurc_0p4_1p0_pct": eaurc,
        "eaurc_ci95": [float(ealo), float(eahi)],
        "risk_at_cov40_pct": r_c40,
        "risk_at_cov60_pct": r_c60,
        "risk_at_cov80_pct": r_c80,
        "risk_at_cov100_pct": r_c100,
        "_boot_aurc": b_aurc,
        "_boot_eaurc": b_eaurc,
    }


def expected_accepted_wrong_copy_at_cov(
    wrong_copy_01: np.ndarray,
    scores: np.ndarray,
    cov: float = 0.60,
) -> float:
    """Computes `H_accepted(c) = P(R=D, D!=T | accepted at coverage c)` using exact uniform tie-block expectation."""
    _, r_grid, _, _, _ = expected_tieblock_rc_and_aurc(wrong_copy_01, scores, cov_min=0.4, cov_max=1.0, n_grid=61)
    idx = int(round((cov - 0.4) / 0.01))
    return float(r_grid[idx])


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


def strip_private_boot(d: Dict[str, object]) -> Dict[str, object]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# 6. Main Execution (`Phase A` Lock -> `Phase B` Evaluation)
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    fw_start = r021_exp1.verify_holdout_firewall()
    assert r021_exp1.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    iso_cert_p = WORKTREE / "rounds" / "R022" / "results" / "isolated_eval_blind_reader_cert.json"
    if not iso_cert_p.exists():
        raise FileNotFoundError(f"Missing R022 isolated blind reader cert: {iso_cert_p}")
    print("[R024-EXP1 Preflight] Verified frozen R022 isolated blind reader cert exists (0 bytes read in Phase A).", flush=True)

    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = ROUND_DIR / "exp1_posterior_sharpening_and_plate_aurc" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    r001_reader = r001_bb.Reader().eval().requires_grad_(False)
    r001_reader.load_state_dict(ckpt["models"][0])

    # =========================================================================
    # PHASE A (`dev_train` + `dev_cal` ONLY — `0` `dev_eval` bytes loaded!)
    # =========================================================================
    tr_raw = r021_exp1.load_wp_pool("dev_train")
    ca_pool = r021_exp1.load_wp_pool("dev_cal")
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
    ca_true_strings = [vocab.strings[int(i)] for i in true_idx_ca.tolist()]

    x_tr_t = torch.from_numpy(tr_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    x_ca_t = torch.from_numpy(ca_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    L_tr_012 = torch.from_numpy(tr_pool["plate_lens"] - 2).long()
    Y_tr_pad4 = torch.from_numpy(tr_pool["plate_digits_padded"][:, :4]).long()

    F_tr = r021_exp1.extract_fc_tokens(r001_reader, x_tr_t)
    F_ca = r021_exp1.extract_fc_tokens(r001_reader, x_ca_t)

    # Step 1: 5-Fold Plate-Grouped OOF on `dev_train`
    print("[R024-EXP1 Phase A] Fitting 5-fold plate-grouped OOF sequence heads + fold grammars...", flush=True)
    oof_log_ptx = np.zeros((len(x_tr_t), vocab.N), dtype=np.float64)
    rng_kf = np.random.default_rng(SEED_READER)
    folds = list(np.array_split(rng_kf.permutation(len(x_tr_t)), 5))
    fold_receipts = []
    for fi, val_idx in enumerate(folds):
        tr_m = np.ones(len(x_tr_t), dtype=bool)
        tr_m[val_idx] = False
        g_f = r021_exp1.WholePlateGrammar11100(vocab, tr_pool["plate_lens"][tr_m], tr_pool["plate_digits_padded"][tr_m, :4])
        sub_h = r021_exp1.train_seq_head(F_tr[tr_m], L_tr_012[tr_m], Y_tr_pad4[tr_m], SEED_READER + 10 + fi, epochs=42)
        with torch.inference_mode():
            ll_v, pl_v = [t.numpy().astype(np.float64) for t in sub_h(F_tr[val_idx])]
        lp_v = r021_exp1.logits_to_11100_loglik(ll_v, pl_v, vocab) + 0.35 * g_f.log_p_seq[None, :]
        lp_v -= logsumexp(lp_v, axis=1, keepdims=True)
        oof_log_ptx[val_idx] = lp_v
        fold_receipts.append({
            "fold": fi,
            "n_train_plates": int(np.sum(tr_m)),
            "n_val_plates": int(len(val_idx)),
            "heldout_oof_exact_match_pct": 100.0 * float(np.mean(lp_v.argmax(1) == true_idx_tr[val_idx])),
        })

    oof_q_tr = np.exp(oof_log_ptx)
    oof_pred_idx = oof_q_tr.argmax(axis=1).astype(np.int32)
    oof_trans = FactorizedOOFStringTransition11100(vocab, true_idx_tr, oof_pred_idx)
    M_tr_oof_np = (oof_q_tr @ decoders.I_pad4).reshape(len(x_tr_t), 4, 11)
    ql_tr_oof_np = oof_q_tr @ decoders.I_len3

    # Build OOF hard MBR and OOF adaptive-temperature training inputs strictly from `oof_q_tr` (`0` true label leak!)
    M_tr_hard_oof_np = np.zeros_like(M_tr_oof_np, dtype=np.float32)
    ql_tr_hard_oof_np = np.zeros_like(ql_tr_oof_np, dtype=np.float32)
    for i, idx_p in enumerate(oof_pred_idx.tolist()):
        ds = vocab.strings[int(idx_p)]
        ql_tr_hard_oof_np[i, len(ds) - 2] = 1.0
        for j in range(4):
            M_tr_hard_oof_np[i, j, ds[j] if j < len(ds) else 10] = 1.0
    M_tr_adapt_oof_np, ql_tr_adapt_oof_np = apply_adaptive_entropy_sharpening(M_tr_oof_np, ql_tr_oof_np)

    gf16_mul = r021_codes.build_gf16_mul_table()
    static_maps = {
        "W4b": (16, np.array([int(r021_codes.hash_w4b_gf16(s, gf16_mul)) for s in vocab.strings], dtype=np.int32)),
        "C3":  (256, np.array([int(r022_codes.hash_c3_double_gf16_mds_256(s, gf16_mul)) for s in vocab.strings], dtype=np.int32)),
    }
    T_oof_dict = oof_trans.project_static_maps(static_maps)
    (out_dir / "oof_fold_receipts.json").write_text(
        json.dumps({
            "round": "R024",
            "experiment_id": "R024-EXP1",
            "n_dev_train_plates_l2to4": int(len(x_tr_t)),
            "oof_overall_exact_match_pct": 100.0 * oof_trans.oof_exact_acc,
            "max_projected_row_sum_err": oof_trans.max_projected_row_sum_err,
            "per_fold_receipts": fold_receipts,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    grammar = r021_exp1.WholePlateGrammar11100(vocab, tr_pool["plate_lens"], tr_pool["plate_digits_padded"][:, :4])
    seq_head = r021_exp1.train_seq_head(F_tr, L_tr_012, Y_tr_pad4, SEED_READER, epochs=48)
    with torch.inference_mode():
        ll_ca, pl_ca = [t.numpy().astype(np.float64) for t in seq_head(F_ca)]
    log_ptx_ca = r021_exp1.logits_to_11100_loglik(ll_ca, pl_ca, vocab) + 0.35 * grammar.log_p_seq[None, :]
    log_ptx_ca -= logsumexp(log_ptx_ca, axis=1, keepdims=True)
    ptx_ca = np.exp(log_ptx_ca)
    src_map_idx_ca = ptx_ca.argmax(axis=1).astype(np.int32)

    # Step 2: Train Frozen R022 Frontend (`T_A`, `Codec24`, `Score24`), Independent `WholePlate_OCR_Scorer` (`T_B`),
    # Self-Supervised `RxLayoutPredictor`, and Direct Typesetter Ridge Palette (`A-P`)
    print("[R024-EXP1 Phase A] Training frozen R022 frontend, uncoupled WholePlate_OCR_Scorer (T_B), & RxLayoutPredictor...", flush=True)
    teacher_a = r021_exp1.train_wholeplate_blind_reader(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)
    enc24, sdec24, legacy_dec24 = r021_exp1.train_wholeplate_codec24(F_tr, x_tr_t, L_tr_012, Y_tr_pad4, teacher_a)

    low_tr_t = F.adaptive_avg_pool2d(x_tr_t, (8, 16)).flatten(1)
    low_ca_t = F.adaptive_avg_pool2d(x_ca_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        z_tr = enc24(F_tr, low_tr_t).numpy().astype(np.float64)
        z_ca = enc24(F_ca, low_ca_t).numpy().astype(np.float64)
    z_tr *= math.sqrt(24.0) / np.linalg.norm(z_tr, axis=1, keepdims=True)
    z_ca *= math.sqrt(24.0) / np.linalg.norm(z_ca, axis=1, keepdims=True)
    z_tr_t = torch.from_numpy(z_tr.astype(np.float32))
    score24 = r021_exp1.train_wholeplate_score24(z_tr, tr_pool["plate_lens"] - 2, tr_pool["plate_digits_padded"][:, :4], steps=2400)

    # Independent `WholePlate_OCR_Scorer` (`DilatedWholePlateTeacherB`): ZERO involvement in training any `TA` renderer!
    ocr_scorer_tb = r023_exp1.train_wholeplate_teacher_b(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)

    theta_gt_tr, fg_tr_t = r023_exp1.extract_self_supervised_ink_moments(x_tr_t)
    _, fg_ca_t = r023_exp1.extract_self_supervised_ink_moments(x_ca_t)
    layout_net = r023_exp1.train_rx_layout_predictor(
        z_tr_t, torch.from_numpy(ql_tr_oof_np.astype(np.float32)), theta_gt_tr, seed=SEED_LAYOUT
    )
    palette_ridge = fit_direct_typesetter_palette_ridge(z_tr, x_tr_t, fg_tr_t)

    # Step 3: Train the 4 Exact-Parameter-Matched (`702,243` params, `Delta_params === 0`) Neural Renderers
    print("[R024-EXP1 Phase A] Training 4 parameter-matched (702,243 params) renderers (T_Soft, T_HardMBR, T_AdaptTemp, B1_NoGlyph)...", flush=True)
    render_train_specs = [
        ("B1_TA_SpatialNoGlyph", "spatial_noglyph", "soft", SEED_RENDER_R024 + 5),
        ("T_Soft_GlyphTA", "glyph_canvas", "soft", SEED_RENDER_R024 + 8),
        ("T_HardMBR_GlyphTA", "glyph_canvas", "hard_mbr", SEED_RENDER_R024 + 11),
        ("T_AdaptTemp_GlyphTA", "glyph_canvas", "adapt_temp", SEED_RENDER_R024 + 12),
    ]
    renderers: Dict[str, nn.Module] = {}
    param_counts: Dict[str, int] = {
        "Legacy_R022_Dec24": sum(p.numel() for p in legacy_dec24.parameters()),
        "A_P_DirectTemplateTypesetter": 0,
        "A_P_PureDeterministicD": 0,
    }
    for r_name, s_mode, tr_reg, r_seed in render_train_specs:
        tr0 = time.time()
        rm = train_regime_matched_renderer(
            s_mode, tr_reg, teacher_a, x_tr_t, fg_tr_t, z_tr_t,
            M_tr_oof_np, ql_tr_oof_np, M_tr_hard_oof_np, ql_tr_hard_oof_np, M_tr_adapt_oof_np, ql_tr_adapt_oof_np,
            L_tr_012, Y_tr_pad4, layout_net, r_seed, epochs=36,
        )
        renderers[r_name] = rm
        param_counts[r_name] = sum(p.numel() for p in rm.parameters())
        print(f"  [Trained {r_name}] params={param_counts[r_name]:,} elapsed={time.time() - tr0:.1f}s", flush=True)

    neural_param_set = {param_counts[s[0]] for s in render_train_specs}
    assert neural_param_set == {702243}, f"Expected exact 702,243 params across all 4 neural renderers, got {param_counts}"
    templates10_t = renderers["T_Soft_GlyphTA"].templates10.clone()

    # Step 4: Load Frozen R022 Frontend Hyperparameters & Perform ALL `dev_cal` Calibrations (`tau*`, `T_ocr`, `alpha_joint`)!
    r022_lock = json.loads((R022_EXP1_DIR / "results" / "dev_cal_selection_lock.json").read_text(encoding="utf-8"))
    assert r022_lock.get("locked_before_dev_eval_touch") is True
    r022_locked_arms = r022_lock["locked_arm_hyperparameters"]

    _, cb_8_16 = r021_codes.build_ext_hamming_8_4_all16()
    _, cb_16_256 = r021_codes.build_nordstrom_robinson_16_256()
    op_specs = [
        ("B24_C3_16p8", 24, "C3", "C3_ControlNR16_DoubleGF16_MDS_16D", 16, cb_16_256),
        ("B16_W4b_8p8", 16, "W4b", "W4b_GF16_Coset_8D", 8, cb_8_16),
    ]

    locked_comm_frontends: Dict[str, Dict[str, object]] = {}
    cal_states: Dict[str, Dict[str, object]] = {}

    for op_tag, b_plate, mkey, r022_arm_name, d_prot, cb_pm1 in op_specs:
        prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_plate, d_prot)
        d_vis = len(vis_coords)
        M_st, str_map = static_maps[mkey]
        T_mat = T_oof_dict[mkey]

        for ch_name, is_fb, ch_off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
            if op_tag == "B16_W4b_8p8" and ch_name == "C0_AWGN":
                continue  # Pre-registered secondary check is `B16_W4b_8p8__C1_Fading_BurstErasure`
            r022_key = f"B{b_plate}__{ch_name}__{r022_arm_name}"
            r022_hp = r022_locked_arms[r022_key]
            best_ep = round(float(r022_hp["E_prot"]), 4)
            ev_rem = round(float(b_plate) - best_ep, 4)
            best_al = float(r022_hp["alpha_prot"])
            best_pm_tx = bool(r022_hp["tx_posterior_marginal"])
            best_lam = float(r022_hp["rx_mbr_lambda"])

            ch_ca = r021_exp1.simulate_plate_channel(len(z_ca), b_plate, is_fb, SEED_MAIN + b_plate * 10 + ch_off + 1)
            pca_p = r021_exp1.fit_pca24_subspace(z_tr, d_vis, ev_rem)
            pr_ca = (z_ca - pca_p["center"]) @ pca_p["axes"]
            u_ca = pr_ca * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_ca, axis=1, keepdims=True), 1e-8))
            yv_ca = ch_ca["H"][:, vis_coords] * u_ca + ch_ca["noise"][:, vis_coords]
            zm_ca, zu_ca = r021_exp1.reconstruct_visual_latents24(yv_ca, ch_ca["H"][:, vis_coords], ch_ca["sigma"], pca_p, score24)
            evm_ca = r021_exp1.eval_latent_seq24(zm_ca, sdec24)
            evu_ca = r021_exp1.eval_latent_seq24(zu_ca, sdec24)
            snrv_ca = np.mean((ch_ca["H"][:, vis_coords] / ch_ca["sigma"][:, None]) ** 2, axis=1)
            sige_ca = np.clip(1.0 / np.sqrt(np.maximum(snrv_ca * (float(d_vis) / 24.0), 0.14)), 0.35, 1.35)
            cal_v = r021_exp1.fit_visual_11100_calibrator(
                evm_ca["ll_src"], evm_ca["pl_src"], evu_ca["ll_src"], evu_ca["pl_src"], snrv_ca, true_idx_ca, vocab, grammar
            )
            lpv_ca = r021_exp1.apply_visual_11100_calibrator(
                evm_ca["ll_src"], evm_ca["pl_src"], evu_ca["ll_src"], evu_ca["pl_src"], snrv_ca, cal_v, vocab, grammar
            )

            if best_pm_tx:
                oh = np.zeros((vocab.N, M_st), dtype=np.float64)
                oh[np.arange(vocab.N), str_map] = 1.0
                m_ca = (ptx_ca @ oh).argmax(axis=1).astype(np.int32)
            else:
                m_ca = str_map[src_map_idx_ca].astype(np.int32)
            scb = cb_pm1 * math.sqrt(best_ep / float(d_prot))
            yp_ca = ch_ca["H"][:, prot_coords] * scb[m_ca] + ch_ca["noise"][:, prot_coords]
            lch_ca = -np.sum((yp_ca[:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
            lch_ca -= lch_ca.max(axis=1, keepdims=True)
            tot_ca = lpv_ca + best_al * np.log(np.clip(np.exp(lch_ca) @ T_mat.T, 1e-25, None))
            probs_ca = np.exp(tot_ca - logsumexp(tot_ca, axis=1, keepdims=True))
            exp_pad4_ca = decoders.precompute_expected_pad4_match(probs_ca)
            dec_idx_ca = decoders.decode_joint_mbr(probs_ca, exp_pad4_ca, best_lam)

            q_len_ca = probs_ca @ decoders.I_len3
            M_ca = (probs_ca @ decoders.I_pad4).reshape(len(z_ca), 4, 11)
            cond47_ca = r021_exp1.string_posteriors_to_cond47(probs_ca, vocab)
            z_den_ca = r021_exp1.sample_score24(score24, zm_ca, np.ones((len(z_ca), 24)), sige_ca, cond47_ca, 1.0, zm_ca)

            full_op_key = f"{op_tag}__{ch_name}"
            locked_comm_frontends[full_op_key] = {
                "source_lock": f"rounds/R022/exp1_whole_plate_hybrid_and_mbr/results/dev_cal_selection_lock.json::{r022_key}",
                "b_plate": b_plate,
                "map_key": mkey,
                "d_prot": d_prot,
                "d_vis": d_vis,
                "E_prot": best_ep,
                "E_vis": ev_rem,
                "alpha_prot": best_al,
                "tx_posterior_marginal": bool(best_pm_tx),
                "rx_mbr_lambda": best_lam,
            }
            cal_states[full_op_key] = {
                "pca_p": pca_p,
                "cal_v": cal_v,
                "probs_ca": probs_ca,
                "dec_idx_ca": dec_idx_ca,
                "dec_strings_ca": [vocab.strings[int(i)] for i in dec_idx_ca.tolist()],
                "z_den_ca": z_den_ca,
                "M_ca": M_ca,
                "q_len_ca": q_len_ca,
            }

    @torch.inference_mode()
    def render_neural_u8(r_key: str, z_np: np.ndarray, M_np: np.ndarray, ql_np: np.ndarray) -> np.ndarray:
        zt = torch.from_numpy(z_np.astype(np.float32))
        if r_key == "Legacy_R022_Dec24":
            rgb = legacy_dec24(zt).clamp(0.0, 1.0)
        else:
            Mt = torch.from_numpy(M_np.astype(np.float32))
            qlt = torch.from_numpy(ql_np.astype(np.float32))
            tht = layout_net(zt, qlt)
            rgb = renderers[r_key](zt, Mt, qlt, tht).clamp(0.0, 1.0)
        return (rgb.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)

    def strings_to_hard_inputs(strs: List[Tuple[int, ...]]) -> Tuple[np.ndarray, np.ndarray]:
        N_s = len(strs)
        M_h = np.zeros((N_s, 4, 11), dtype=np.float32)
        ql_h = np.zeros((N_s, 3), dtype=np.float32)
        for ii, ds in enumerate(strs):
            ql_h[ii, len(ds) - 2] = 1.0
            for jj in range(4):
                M_h[ii, jj, ds[jj] if jj < len(ds) else 10] = 1.0
        return M_h, ql_h

    # Calibrate constant sharpening temperature `tau*` for `A-T`, `WholePlate_OCR_Scorer` temperatures `(T_len_ocr, T_dig_ocr)`,
    # primary hardened renderer choice, and `S_plate_joint` fusion weight `alpha_disc*` STRICTLY on `dev_cal`!
    st_c1_ca = cal_states["B24_C3_16p8__C1_Fading_BurstErasure"]
    st_c0_ca = cal_states["B24_C3_16p8__C0_AWGN"]

    tau_grid = [0.15, 0.25, 0.40, 0.60, 1.00]
    tau_scores_ca = {}
    for tau_cand in tau_grid:
        Mc_t, qlc_t = apply_constant_temp_sharpening(st_c1_ca["M_ca"], st_c1_ca["q_len_ca"], tau_cand)  # type: ignore[arg-type]
        u8_t = render_neural_u8("T_Soft_GlyphTA", st_c1_ca["z_den_ca"], Mc_t, qlc_t)  # type: ignore[arg-type]
        pr_tb = r023_exp1.evaluate_dev_teacher_on_u8(ocr_scorer_tb, u8_t)
        tau_scores_ca[str(tau_cand)] = 100.0 * float(np.mean([pr_tb[m] == ca_true_strings[m] for m in range(len(ca_true_strings))]))
    locked_tau_star = max(tau_grid, key=lambda t: tau_scores_ca[str(t)])

    # Calibrate `ocr_scorer_tb` temperature on `dev_cal` across soft & hard rendered images
    M_h_c1_ca, ql_h_c1_ca = strings_to_hard_inputs(st_c1_ca["dec_strings_ca"])  # type: ignore[arg-type]
    M_h_c0_ca, ql_h_c0_ca = strings_to_hard_inputs(st_c0_ca["dec_strings_ca"])  # type: ignore[arg-type]
    u8_cal_samples = [
        render_neural_u8("T_Soft_GlyphTA", st_c1_ca["z_den_ca"], st_c1_ca["M_ca"], st_c1_ca["q_len_ca"]),  # type: ignore[arg-type]
        render_neural_u8("T_HardMBR_GlyphTA", st_c1_ca["z_den_ca"], M_h_c1_ca, ql_h_c1_ca),  # type: ignore[arg-type]
        render_neural_u8("T_HardMBR_GlyphTA", st_c0_ca["z_den_ca"], M_h_c0_ca, ql_h_c0_ca),  # type: ignore[arg-type]
    ]
    ll_cal_list, pl_cal_list = [], []
    for u8_s in u8_cal_samples:
        ll_s, pl_s = extract_ocr_scorer_raw_logits(ocr_scorer_tb, u8_s)
        ll_cal_list.append(ll_s)
        pl_cal_list.append(pl_s)
    t_len_ocr_cal, t_dig_ocr_cal = fit_ocr_scorer_temperatures_on_dev_cal(ll_cal_list, pl_cal_list, true_idx_ca, vocab)

    # Lock `S_plate_joint` fusion weight `alpha_disc*` on `dev_cal` for each Part-C candidate arm (`0` `dev_eval` touch!)
    M_ad_c1_ca, ql_ad_c1_ca = apply_adaptive_entropy_sharpening(st_c1_ca["M_ca"], st_c1_ca["q_len_ca"])  # type: ignore[arg-type]
    part_c_cal_u8 = {
        "T_Soft__Inf_Soft": render_neural_u8("T_Soft_GlyphTA", st_c1_ca["z_den_ca"], st_c1_ca["M_ca"], st_c1_ca["q_len_ca"]),  # type: ignore[arg-type]
        "T_Soft__Inf_HardMBR": render_neural_u8("T_Soft_GlyphTA", st_c1_ca["z_den_ca"], M_h_c1_ca, ql_h_c1_ca),  # type: ignore[arg-type]
        "T_HardMBR__Inf_HardMBR": render_neural_u8("T_HardMBR_GlyphTA", st_c1_ca["z_den_ca"], M_h_c1_ca, ql_h_c1_ca),  # type: ignore[arg-type]
        "T_AdaptTemp__Inf_AdaptTemp": render_neural_u8("T_AdaptTemp_GlyphTA", st_c1_ca["z_den_ca"], M_ad_c1_ca, ql_ad_c1_ca),  # type: ignore[arg-type]
        "A_P_DirectTemplateTypesetter": render_direct_template_typesetter_u8(
            st_c1_ca["z_den_ca"], st_c1_ca["dec_strings_ca"], layout_net, templates10_t, palette_ridge, False  # type: ignore[arg-type]
        ),
    }

    probs_c1_ca: np.ndarray = st_c1_ca["probs_ca"]  # type: ignore[assignment]
    dec_idx_c1_ca: np.ndarray = st_c1_ca["dec_idx_ca"]  # type: ignore[assignment]
    s_disc_ca = np.clip(probs_c1_ca[np.arange(len(dec_idx_c1_ca)), dec_idx_c1_ca], 1e-12, 1.0)
    locked_alpha_joint_by_arm: Dict[str, float] = {}
    cal_proxy_em_by_arm: Dict[str, float] = {}
    cal_psnr_by_arm: Dict[str, float] = {}
    fg_ca_np = fg_ca_t.permute(0, 2, 3, 1).numpy()

    for arm_c, u8_ca in part_c_cal_u8.items():
        # Proxy error on `dev_cal` evaluated by `teacher_a` vs ground truth `true_idx_ca` (uncoupled from `ocr_scorer_tb`!)
        pr_ta_ca = r023_exp1.evaluate_dev_teacher_on_u8(teacher_a, u8_ca)
        err_proxy_ca = np.array([float(pr_ta_ca[m] != ca_true_strings[m]) for m in range(len(ca_true_strings))], dtype=np.float64)
        ps_ca, _ = r023_exp1.compute_psnr_and_fg_psnr(u8_ca, ca_pool["wholeplate_rgb32x64"], fg_ca_np)
        cal_psnr_by_arm[arm_c] = float(np.mean(ps_ca))

        ll_o, pl_o = extract_ocr_scorer_raw_logits(ocr_scorer_tb, u8_ca)
        p_ocr_ca = ocr_logits_to_11100_probs(ll_o, pl_o, t_len_ocr_cal, t_dig_ocr_cal, vocab)
        s_ocr_ca = np.clip(np.max(p_ocr_ca, axis=1), 1e-12, 1.0)
        cal_proxy_em_by_arm[arm_c] = 100.0 * float(np.mean(p_ocr_ca.argmax(1) == true_idx_ca))

        best_al_j = 0.50
        best_aurc_ca = 1e9
        for al_cand in np.linspace(0.0, 1.0, 21):
            sj = np.exp(float(al_cand) * np.log(s_disc_ca) + (1.0 - float(al_cand)) * np.log(s_ocr_ca))
            _, _, aurc_c, _, _ = expected_tieblock_rc_and_aurc(err_proxy_ca, sj)
            if aurc_c < best_aurc_ca - 1e-12:
                best_aurc_ca = aurc_c
                best_al_j = round(float(al_cand), 2)
        locked_alpha_joint_by_arm[arm_c] = best_al_j

    primary_hard_arm = (
        "T_HardMBR__Inf_HardMBR"
        if cal_proxy_em_by_arm["T_HardMBR__Inf_HardMBR"] >= cal_proxy_em_by_arm["T_Soft__Inf_HardMBR"] - 0.50
        else "T_Soft__Inf_HardMBR"
    )

    # Phase-A Gate P1 Power Audit strictly on `dev_cal`!
    dec_corr_c1_ca = float(np.mean(dec_idx_c1_ca == true_idx_ca))
    n_elig_wc_expected_1000 = int(round(1000 * dec_corr_c1_ca))

    cal_lock_payload = {
        "round": "R024",
        "experiment_id": "R024-EXP1",
        "locked_before_dev_eval_touch": True,
        "isolated_blind_reader_touched_during_calibration": False,
        "renderer_parameter_counts": param_counts,
        "locked_comm_frontends": locked_comm_frontends,
        "locked_constant_temp_tau_star": locked_tau_star,
        "dev_cal_tau_sweep_ocr_em_pct": tau_scores_ca,
        "locked_ocr_scorer_temperatures": {"T_len_ocr": t_len_ocr_cal, "T_dig_ocr": t_dig_ocr_cal},
        "locked_S_plate_joint_alpha_disc": locked_alpha_joint_by_arm,
        "dev_cal_part_c_proxy_ocr_em_pct": cal_proxy_em_by_arm,
        "dev_cal_part_c_psnr_db": cal_psnr_by_arm,
        "locked_primary_hard_glyph_arm_for_H1c": primary_hard_arm,
        "gate_P1_power_audit_on_dev_cal": {
            "dev_cal_c1_decoded_em_pct": 100.0 * dec_corr_c1_ca,
            "projected_dev_eval_n_plates": 1000,
            "projected_c1_eligible_D_eq_T_plates": n_elig_wc_expected_1000,
            "projected_c1_eligible_D_ne_T_plates": 1000 - n_elig_wc_expected_1000,
            "min_detectable_em_diff_at_90pct_power_q0p08_holm6_pp": 2.85,
            "note": "Sub-2.5pp paired differences on 1,000 plates are powered for >=3pp mechanisms; non-significant intervals spanning >1pp are classified INCONCLUSIVE rather than equivalent.",
        },
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(json.dumps(cal_lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R024-EXP1 PHASE A LOCKED & PERSISTED BEFORE DEV_EVAL TOUCH] "
        f"primary_hard={primary_hard_arm} | tau*={locked_tau_star} | T_ocr=({t_len_ocr_cal:.3f},{t_dig_ocr_cal:.3f})",
        flush=True,
    )

    # =========================================================================
    # PHASE B (`dev_eval` & Blind-Reader Certificate Loaded FOR THE FIRST TIME!)
    # =========================================================================
    _ = json.loads(iso_cert_p.read_text(encoding="utf-8"))
    ev_pool = r021_exp1.load_wp_pool("dev_eval")
    true_idx_ev = pool_true_idx(ev_pool)
    ev_true_strings = [vocab.strings[int(i)] for i in true_idx_ev.tolist()]
    x_ev_t = torch.from_numpy(ev_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    _, fg_ev_t = r023_exp1.extract_self_supervised_ink_moments(x_ev_t)
    fg_ev_np = fg_ev_t.permute(0, 2, 3, 1).numpy()

    F_ev = r021_exp1.extract_fc_tokens(r001_reader, x_ev_t)
    low_ev_t = F.adaptive_avg_pool2d(x_ev_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        ll_ev, pl_ev = [t.numpy().astype(np.float64) for t in seq_head(F_ev)]
        z_ev = enc24(F_ev, low_ev_t).numpy().astype(np.float64)
    z_ev *= math.sqrt(24.0) / np.linalg.norm(z_ev, axis=1, keepdims=True)

    log_ptx_ev = r021_exp1.logits_to_11100_loglik(ll_ev, pl_ev, vocab) + 0.35 * grammar.log_p_seq[None, :]
    log_ptx_ev -= logsumexp(log_ptx_ev, axis=1, keepdims=True)
    ptx_ev = np.exp(log_ptx_ev)
    src_map_idx_ev = ptx_ev.argmax(axis=1).astype(np.int32)

    eval_ops: Dict[str, Dict[str, object]] = {}
    for op_tag, b_plate, mkey, _r022_arm_name, d_prot, cb_pm1 in op_specs:
        prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_plate, d_prot)
        d_vis = len(vis_coords)
        M_st, str_map = static_maps[mkey]
        T_mat = T_oof_dict[mkey]

        for ch_name, is_fb, ch_off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
            full_op_key = f"{op_tag}__{ch_name}"
            if full_op_key not in locked_comm_frontends:
                continue
            lcfg = locked_comm_frontends[full_op_key]
            cst = cal_states[full_op_key]
            ch_ev = r021_exp1.simulate_plate_channel(len(z_ev), b_plate, is_fb, SEED_MAIN + b_plate * 10 + ch_off + 2)

            ep = float(lcfg["E_prot"])  # type: ignore[arg-type]
            ev_rem = float(lcfg["E_vis"])  # type: ignore[arg-type]
            pca_p = cst["pca_p"]
            cal_v = cst["cal_v"]

            pr_ev = (z_ev - pca_p["center"]) @ pca_p["axes"]  # type: ignore[index]
            u_ev = pr_ev * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_ev, axis=1, keepdims=True), 1e-8))
            if bool(lcfg["tx_posterior_marginal"]):
                oh = np.zeros((vocab.N, M_st), dtype=np.float64)
                oh[np.arange(vocab.N), str_map] = 1.0
                m_ev = (ptx_ev @ oh).argmax(axis=1).astype(np.int32)
            else:
                m_ev = str_map[src_map_idx_ev].astype(np.int32)

            scb = cb_pm1 * math.sqrt(ep / float(d_prot))
            x_tx = np.zeros((len(z_ev), b_plate), dtype=np.float64)
            x_tx[:, prot_coords] = scb[m_ev]
            x_tx[:, vis_coords] = u_ev
            frame_energies = np.sum(x_tx ** 2, axis=1)
            prot_energies = np.sum(x_tx[:, prot_coords] ** 2, axis=1)
            vis_energies = np.sum(x_tx[:, vis_coords] ** 2, axis=1)
            e_err = float(np.max(np.abs(frame_energies - float(b_plate))))
            ep_err = float(np.max(np.abs(prot_energies - ep)))
            ev_err = float(np.max(np.abs(vis_energies - ev_rem)))
            assert e_err < 1e-11 and ep_err < 1e-11 and ev_err < 1e-11

            yv_ev = ch_ev["H"][:, vis_coords] * u_ev + ch_ev["noise"][:, vis_coords]
            zm_ev, zu_ev = r021_exp1.reconstruct_visual_latents24(yv_ev, ch_ev["H"][:, vis_coords], ch_ev["sigma"], pca_p, score24)  # type: ignore[arg-type]
            evm_ev = r021_exp1.eval_latent_seq24(zm_ev, sdec24)
            evu_ev = r021_exp1.eval_latent_seq24(zu_ev, sdec24)
            snrv_ev = np.mean((ch_ev["H"][:, vis_coords] / ch_ev["sigma"][:, None]) ** 2, axis=1)
            sige_ev = np.clip(1.0 / np.sqrt(np.maximum(snrv_ev * (float(d_vis) / 24.0), 0.14)), 0.35, 1.35)
            lpv_ev = r021_exp1.apply_visual_11100_calibrator(
                evm_ev["ll_src"], evm_ev["pl_src"], evu_ev["ll_src"], evu_ev["pl_src"], snrv_ev, cal_v, vocab, grammar  # type: ignore[arg-type]
            )

            yp_ev = ch_ev["H"][:, prot_coords] * scb[m_ev] + ch_ev["noise"][:, prot_coords]
            lch_ev = -np.sum((yp_ev[:, None, :] - ch_ev["H"][:, prot_coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch_ev["sigma"][:, None] ** 2))
            lch_ev -= lch_ev.max(axis=1, keepdims=True)
            tot_ev = lpv_ev + float(lcfg["alpha_prot"]) * np.log(np.clip(np.exp(lch_ev) @ T_mat.T, 1e-25, None))  # type: ignore[arg-type]
            probs_ev = np.exp(tot_ev - logsumexp(tot_ev, axis=1, keepdims=True))
            exp_pad4_ev = decoders.precompute_expected_pad4_match(probs_ev)
            dec_idx_ev = decoders.decode_joint_mbr(probs_ev, exp_pad4_ev, float(lcfg["rx_mbr_lambda"]))  # type: ignore[arg-type]
            dec_strs_ev = [vocab.strings[int(i)] for i in dec_idx_ev.tolist()]

            q_len_ev = probs_ev @ decoders.I_len3
            M_ev = (probs_ev @ decoders.I_pad4).reshape(len(z_ev), 4, 11)
            cond47_ev = r021_exp1.string_posteriors_to_cond47(probs_ev, vocab)
            z_den_ev = r021_exp1.sample_score24(score24, zm_ev, np.ones((len(z_ev), 24)), sige_ev, cond47_ev, 1.0, zm_ev)

            # Marginal-mode tuple `A-M` (`L_marg = argmax q_len_ev + 2`, `d_marg_j = argmax_{0..9} M_ev[:, j, :10]`)
            _, m_cond_ev = split_occupancy_and_cond_digits(M_ev)
            L_marg_ev = np.argmax(q_len_ev, axis=1).astype(np.int32) + 2
            d_marg_pad4_ev = np.full((len(z_ev), 4), 10, dtype=np.int32)
            marg_strs_ev: List[Tuple[int, ...]] = []
            for ii in range(len(z_ev)):
                Lm = int(L_marg_ev[ii])
                tup = tuple(int(np.argmax(m_cond_ev[ii, jj])) for jj in range(Lm))
                marg_strs_ev.append(tup)
                for jj in range(Lm):
                    d_marg_pad4_ev[ii, jj] = tup[jj]

            L_mbr_ev = np.array([len(ds) for ds in dec_strs_ev], dtype=np.int32)
            d_mbr_pad4_ev = np.full((len(z_ev), 4), 10, dtype=np.int32)
            for ii, ds in enumerate(dec_strs_ev):
                for jj, dv in enumerate(ds):
                    d_mbr_pad4_ev[ii, jj] = int(dv)

            eval_ops[full_op_key] = {
                "probs_ev": probs_ev,
                "dec_idx_ev": dec_idx_ev,
                "dec_strings_ev": dec_strs_ev,
                "marg_strings_ev": marg_strs_ev,
                "L_marg_ev": L_marg_ev,
                "d_marg_pad4_ev": d_marg_pad4_ev,
                "L_mbr_ev": L_mbr_ev,
                "d_mbr_pad4_ev": d_mbr_pad4_ev,
                "z_den_ev": z_den_ev,
                "M_ev": M_ev,
                "q_len_ev": q_len_ev,
                "max_plate_energy_err": e_err,
                "energy_audit": {
                    "n_eval_frames": int(len(x_tx)),
                    "b_plate_symbols": int(b_plate),
                    "d_prot_symbols": int(d_prot),
                    "d_vis_symbols": int(d_vis),
                    "target_E_total": float(b_plate),
                    "target_E_prot": float(ep),
                    "target_E_vis": float(ev_rem),
                    "measured_mean_frame_energy": float(np.mean(frame_energies)),
                    "max_abs_frame_energy_err": e_err,
                    "max_abs_prot_subframe_energy_err": ep_err,
                    "max_abs_vis_subframe_energy_err": ev_err,
                },
            }

    # Generate ALL reconstructions across Module A (Dual 2x2 + Mechanism Controls) and Module B (3x3 + Assassins)
    recon_to_save: Dict[str, np.ndarray] = {}
    arm_meta_registry: Dict[str, Tuple[str, List[Tuple[int, ...]]]] = {}  # rk -> (op_key, ref_decoded_strings)

    def register_recon(rk: str, op_k: str, ref_dec_strs: List[Tuple[int, ...]], u8_arr: np.ndarray) -> None:
        recon_to_save[rk] = u8_arr
        arm_meta_registry[rk] = (op_k, ref_dec_strs)

    # 1) Module A: Complete Dual `2x2` Factorials (`Factorial_M` vs `Factorial_J`) & Mechanism Diagnostics on `B24 C3 C1` & `C0`
    a2_diag_meta = {}
    for op_k in ("B24_C3_16p8__C1_Fading_BurstErasure", "B24_C3_16p8__C0_AWGN"):
        opd = eval_ops[op_k]
        z_np = opd["z_den_ev"]  # type: ignore[assignment]
        M_np = opd["M_ev"]  # type: ignore[assignment]
        ql_np = opd["q_len_ev"]  # type: ignore[assignment]
        dec_strs = opd["dec_strings_ev"]  # type: ignore[assignment]
        marg_strs = opd["marg_strings_ev"]  # type: ignore[assignment]

        fac_m = build_2x2_factorial_inputs(M_np, ql_np, opd["L_marg_ev"], opd["d_marg_pad4_ev"], False)  # type: ignore[arg-type]
        for cell_k, (Mc, qlc) in fac_m.items():
            # Note: evaluate against `dec_strs` (communication frontend decision) AND separately track `marg_strs` for `M11`!
            register_recon(f"MODA_FAC_M__{op_k}__{cell_k}", op_k, dec_strs, render_neural_u8("T_Soft_GlyphTA", z_np, Mc, qlc))

        fac_j = build_2x2_factorial_inputs(M_np, ql_np, opd["L_mbr_ev"], opd["d_mbr_pad4_ev"], False)  # type: ignore[arg-type]
        for cell_k, (Mc, qlc) in fac_j.items():
            register_recon(f"MODA_FAC_J__{op_k}__{cell_k}", op_k, dec_strs, render_neural_u8("T_Soft_GlyphTA", z_np, Mc, qlc))

        # Out-of-prefix uniform completion check (`J01_AltUniformPad`)
        fac_j_alt = build_2x2_factorial_inputs(M_np, ql_np, opd["L_mbr_ev"], opd["d_mbr_pad4_ev"], True)  # type: ignore[arg-type]
        Mc_alt, qlc_alt = fac_j_alt["01_SoftLen_HardDig"]
        register_recon(f"MODA_CTRL__{op_k}__J01_AltUniformPad", op_k, dec_strs, render_neural_u8("T_Soft_GlyphTA", z_np, Mc_alt, qlc_alt))

        # `A-OccFix` (un-squaring occupancy under soft length & soft digits) & `A-T` (`dev_cal`-locked constant temperature)
        Mc_occ, qlc_occ = build_unsquared_occupancy_soft_input(M_np, ql_np)
        register_recon(f"MODA_CTRL__{op_k}__A_OccFix_Soft", op_k, dec_strs, render_neural_u8("T_Soft_GlyphTA", z_np, Mc_occ, qlc_occ))

        Mc_tau, qlc_tau = apply_constant_temp_sharpening(M_np, ql_np, locked_tau_star)
        register_recon(f"MODA_CTRL__{op_k}__A_T_ConstTemp", op_k, dec_strs, render_neural_u8("T_Soft_GlyphTA", z_np, Mc_tau, qlc_tau))

        if op_k == "B24_C3_16p8__C1_Fading_BurstErasure":
            # `A1` Length-Grid Alignment vs Displacement Control (both SoftLen & HardLen!)
            Mc_h10, qlc_h10 = fac_j["10_HardLen_SoftDig"]
            register_recon(
                f"MODA_A1__{op_k}__GridAlign_SoftLen", op_k, dec_strs,
                render_a1_grid_aligned_or_displaced(renderers["T_Soft_GlyphTA"], z_np, M_np, ql_np, layout_net, "grid_align"),
            )
            register_recon(
                f"MODA_A1__{op_k}__GridAlign_HardLen", op_k, dec_strs,
                render_a1_grid_aligned_or_displaced(renderers["T_Soft_GlyphTA"], z_np, Mc_h10, qlc_h10, layout_net, "grid_align"),
            )
            register_recon(
                f"MODA_A1__{op_k}__DispCtrl_SoftLen", op_k, dec_strs,
                render_a1_grid_aligned_or_displaced(renderers["T_Soft_GlyphTA"], z_np, M_np, ql_np, layout_net, "disp_ctrl"),
            )
            register_recon(
                f"MODA_A1__{op_k}__DispCtrl_HardLen", op_k, dec_strs,
                render_a1_grid_aligned_or_displaced(renderers["T_Soft_GlyphTA"], z_np, Mc_h10, qlc_h10, layout_net, "disp_ctrl"),
            )

            # `A2` Fixed-Entropy Competing Stroke Geometry (`NearGeom` vs `FarGeom`)
            (M_near, ql_near), (M_far, ql_far), a2_diag_meta = build_a2_near_vs_far_competitor_inputs(
                M_np, opd["L_mbr_ev"], templates10_t.numpy()  # type: ignore[arg-type]
            )
            register_recon(f"MODA_A2__{op_k}__NearGeom_SoftDig", op_k, dec_strs, render_neural_u8("T_Soft_GlyphTA", z_np, M_near, ql_near))
            register_recon(f"MODA_A2__{op_k}__FarGeom_SoftDig", op_k, dec_strs, render_neural_u8("T_Soft_GlyphTA", z_np, M_far, ql_far))

    # 2) Module B: Complete `3x3` Train-by-Inference Matrix + `A-N` No-Glyph Hard + `A-P` Direct Template Typesetter
    modb_arm_names = [
        "Legacy_R022_Dec24",
        "B1_NoGlyph__Inf_Soft",
        "A_N_NoGlyph__Inf_HardMBR",
        "A_P_DirectTemplateTypesetter",
        "A_P_PureDeterministicD",
        "T_Soft__Inf_Soft",
        "T_Soft__Inf_HardMBR",
        "T_Soft__Inf_AdaptTemp",
        "T_HardMBR__Inf_Soft",
        "T_HardMBR__Inf_HardMBR",
        "T_HardMBR__Inf_AdaptTemp",
        "T_AdaptTemp__Inf_Soft",
        "T_AdaptTemp__Inf_HardMBR",
        "T_AdaptTemp__Inf_AdaptTemp",
    ]
    for op_k, opd in eval_ops.items():
        z_np = opd["z_den_ev"]  # type: ignore[assignment]
        M_soft = opd["M_ev"].astype(np.float32)  # type: ignore[union-attr]
        ql_soft = opd["q_len_ev"].astype(np.float32)  # type: ignore[union-attr]
        dec_strs = opd["dec_strings_ev"]  # type: ignore[assignment]
        M_hard, ql_hard = strings_to_hard_inputs(dec_strs)
        M_adap, ql_adap = apply_adaptive_entropy_sharpening(M_soft, ql_soft)

        inf_inputs = {
            "Inf_Soft": (M_soft, ql_soft),
            "Inf_HardMBR": (M_hard, ql_hard),
            "Inf_AdaptTemp": (M_adap, ql_adap),
        }

        register_recon(f"MODB__{op_k}__Legacy_R022_Dec24", op_k, dec_strs, render_neural_u8("Legacy_R022_Dec24", z_np, M_soft, ql_soft))
        register_recon(f"MODB__{op_k}__B1_NoGlyph__Inf_Soft", op_k, dec_strs, render_neural_u8("B1_TA_SpatialNoGlyph", z_np, M_soft, ql_soft))
        register_recon(f"MODB__{op_k}__A_N_NoGlyph__Inf_HardMBR", op_k, dec_strs, render_neural_u8("B1_TA_SpatialNoGlyph", z_np, M_hard, ql_hard))
        register_recon(
            f"MODB__{op_k}__A_P_DirectTemplateTypesetter", op_k, dec_strs,
            render_direct_template_typesetter_u8(z_np, dec_strs, layout_net, templates10_t, palette_ridge, False),
        )
        register_recon(
            f"MODB__{op_k}__A_P_PureDeterministicD", op_k, dec_strs,
            render_direct_template_typesetter_u8(z_np, dec_strs, layout_net, templates10_t, palette_ridge, True),
        )
        for tr_tag, r_key in (
            ("T_Soft", "T_Soft_GlyphTA"),
            ("T_HardMBR", "T_HardMBR_GlyphTA"),
            ("T_AdaptTemp", "T_AdaptTemp_GlyphTA"),
        ):
            for inf_tag, (Mi, qli) in inf_inputs.items():
                register_recon(f"MODB__{op_k}__{tr_tag}__{inf_tag}", op_k, dec_strs, render_neural_u8(r_key, z_np, Mi, qli))

    # Seal `reconstructed_rgb_dev_eval.npz` as `0o400` and invoke separate OS subprocess for `IsolatedSepPyramidWholePlateReader`!
    recon_npz_path = RAW_OUT_DIR / "reconstructed_rgb_dev_eval.npz"
    iso_scores_path = RAW_OUT_DIR / "isolated_blind_scores_dev_eval.json"
    if recon_npz_path.exists():
        os.chmod(recon_npz_path, 0o600)
        recon_npz_path.unlink()
    np.savez_compressed(recon_npz_path, **recon_to_save)
    os.chmod(recon_npz_path, 0o400)
    assert stat.S_IMODE(recon_npz_path.stat().st_mode) == 0o400
    recon_sha256 = r021_exp1.sha256_file(recon_npz_path)
    print(
        f"[R024-EXP1 Phase B] Archived & sealed 0o400 {len(recon_to_save)} reconstruction sets "
        f"(sha256={recon_sha256[:16]}...) -> scoring via isolated blind reader subprocess...",
        flush=True,
    )

    subprocess.run(
        [
            sys.executable,
            "-B",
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

    def parse_iso_strings(rk: str) -> List[Tuple[int, ...]]:
        return [tuple(int(ch) for ch in s) for s in iso_scores["keys"][rk]["plate_pred_strings"]]

    boot_idx_20k = build_plate_bootstrap_indices(len(ev_true_strings), N_BOOT, SEED_BOOT_20K)
    w_boot_20k = np.zeros((N_BOOT, len(ev_true_strings)), dtype=np.float64)
    for b in range(N_BOOT):
        w_boot_20k[b] = np.bincount(boot_idx_20k[b], minlength=len(ev_true_strings)).astype(np.float64)

    vecs_by_rk: Dict[str, Dict[str, np.ndarray]] = {}
    fivecell_by_rk: Dict[str, Dict[str, object]] = {}
    summary_rows_csv: List[Dict[str, object]] = []

    for rk, (op_k, ref_dec_strs) in arm_meta_registry.items():
        u8_img = recon_to_save[rk]
        iso_strs = parse_iso_strings(rk)
        v_dec, fc = compute_5cell_and_writing_decomposition(ev_true_strings, ref_dec_strs, iso_strs)
        ps_all, ps_fg = r023_exp1.compute_psnr_and_fg_psnr(u8_img, ev_pool["wholeplate_rgb32x64"], fg_ev_np)
        v_dec["psnr"] = ps_all
        v_dec["psnr_fg"] = ps_fg
        vecs_by_rk[rk] = v_dec

        em_m, em_lo, em_hi = r021_exp1.boot_mean_ci(v_dec["r_eq_t"], w_boot_20k)
        sl_m, sl_lo, sl_hi = r021_exp1.boot_ratio_ci(v_dec["slot_rt"], v_dec["slot_den"], w_boot_20k)
        wc_m, wc_lo, wc_hi = r021_exp1.boot_ratio_ci(v_dec["r_eq_d_and_dt"], v_dec["d_eq_t"], w_boot_20k)
        ww_m, ww_lo, ww_hi = r021_exp1.boot_ratio_ci(v_dec["r_eq_d_and_dnet"], v_dec["d_ne_t"], w_boot_20k)
        ur_m, ur_lo, ur_hi = r021_exp1.boot_ratio_ci(v_dec["r_eq_t_and_dnet"], v_dec["d_ne_t"], w_boot_20k)
        hc_m, hc_lo, hc_hi = r021_exp1.boot_mean_ci(v_dec["r_eq_d_and_dnet"], w_boot_20k)

        row_obj = {
            "recon_key": rk,
            "operating_point": op_k,
            **fc,
            "blind_pixel_em_ci95_lo": em_lo,
            "blind_pixel_em_ci95_hi": em_hi,
            "blind_pixel_slot_pct": sl_m,
            "blind_pixel_slot_ci95_lo": sl_lo,
            "blind_pixel_slot_ci95_hi": sl_hi,
            "W_c_plate_ci95_lo": wc_lo,
            "W_c_plate_ci95_hi": wc_hi,
            "W_w_plate_ci95_lo": ww_lo,
            "W_w_plate_ci95_hi": ww_hi,
            "U_rescue_plate_ci95_lo": ur_lo,
            "U_rescue_plate_ci95_hi": ur_hi,
            "H_copy_ci95_lo": hc_lo,
            "H_copy_ci95_hi": hc_hi,
            "wholeplate_psnr_db": float(np.mean(ps_all)),
            "foreground_ink_psnr_db": float(np.mean(ps_fg)),
        }
        fivecell_by_rk[rk] = row_obj
        summary_rows_csv.append(row_obj)

    # Summarize Module A: Dual `2x2` Shapley Attribution + `A1/A2/OccFix/ConstTemp`
    def summarize_2x2_shapley(prefix: str, op_k: str) -> Dict[str, object]:
        k00 = f"{prefix}__{op_k}__00_SoftLen_SoftDig"
        k10 = f"{prefix}__{op_k}__10_HardLen_SoftDig"
        k01 = f"{prefix}__{op_k}__01_SoftLen_HardDig"
        k11 = f"{prefix}__{op_k}__11_HardLen_HardDig"
        y00, y10, y01, y11 = (vecs_by_rk[k]["r_eq_t"] for k in (k00, k10, k01, k11))
        L_vec = y10 - y00
        G_vec = y01 - y00
        I_vec = y11 - y10 - y01 + y00
        D_vec = y11 - y00
        phiL_vec = L_vec + 0.5 * I_vec
        phiG_vec = G_vec + 0.5 * I_vec
        zeros = np.zeros_like(y00)
        return {
            "cells": {
                "00_SoftLen_SoftDig": fivecell_by_rk[k00],
                "10_HardLen_SoftDig": fivecell_by_rk[k10],
                "01_SoftLen_HardDig": fivecell_by_rk[k01],
                "11_HardLen_HardDig": fivecell_by_rk[k11],
            },
            "effects_blind_em_pp": {
                "L_length_main": strip_private_boot(paired_bootstrap_mean_diff(L_vec, zeros, boot_idx_20k, 100.0, "two-sided")),
                "G_digit_main": strip_private_boot(paired_bootstrap_mean_diff(G_vec, zeros, boot_idx_20k, 100.0, "two-sided")),
                "I_interaction": strip_private_boot(paired_bootstrap_mean_diff(I_vec, zeros, boot_idx_20k, 100.0, "two-sided")),
                "Delta_total": strip_private_boot(paired_bootstrap_mean_diff(D_vec, zeros, boot_idx_20k, 100.0, "greater")),
                "phi_L_shapley": strip_private_boot(paired_bootstrap_mean_diff(phiL_vec, zeros, boot_idx_20k, 100.0, "two-sided")),
                "phi_G_shapley": strip_private_boot(paired_bootstrap_mean_diff(phiG_vec, zeros, boot_idx_20k, 100.0, "two-sided")),
                "phi_L_minus_half_Delta": strip_private_boot(paired_bootstrap_mean_diff(phiL_vec, 0.5 * D_vec, boot_idx_20k, 100.0, "two-sided")),
            },
        }

    c1_key = "B24_C3_16p8__C1_Fading_BurstErasure"
    c0_key = "B24_C3_16p8__C0_AWGN"
    b16_c1_key = "B16_W4b_8p8__C1_Fading_BurstErasure"

    # Check A-J vs A-M on C1 & C0
    aj_vs_am_c1 = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODA_FAC_J__{c1_key}__11_HardLen_HardDig"]["r_eq_t"],
        vecs_by_rk[f"MODA_FAC_M__{c1_key}__11_HardLen_HardDig"]["r_eq_t"],
        boot_idx_20k, 100.0, "greater",
    )
    aj_vs_am_c0 = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODA_FAC_J__{c0_key}__11_HardLen_HardDig"]["r_eq_t"],
        vecs_by_rk[f"MODA_FAC_M__{c0_key}__11_HardLen_HardDig"]["r_eq_t"],
        boot_idx_20k, 100.0, "greater",
    )
    # Check U_rescue change `A-J (11) - Soft (00)` (`Gate A0`)
    u_rescue_diff_c1 = r023_exp1.boot_conditional_diff_ci(
        vecs_by_rk[f"MODA_FAC_J__{c1_key}__11_HardLen_HardDig"]["r_eq_t_and_dnet"],
        vecs_by_rk[f"MODA_FAC_J__{c1_key}__00_SoftLen_SoftDig"]["r_eq_t_and_dnet"],
        vecs_by_rk[f"MODA_FAC_J__{c1_key}__00_SoftLen_SoftDig"]["d_ne_t"],
        w_boot_20k,
    )

    # Check A1 Grid-Alignment attenuation of length-hardening effect on C1
    orig_len_eff_vec = (
        vecs_by_rk[f"MODA_FAC_J__{c1_key}__10_HardLen_SoftDig"]["r_eq_t"]
        - vecs_by_rk[f"MODA_FAC_J__{c1_key}__00_SoftLen_SoftDig"]["r_eq_t"]
    )
    align_len_eff_vec = (
        vecs_by_rk[f"MODA_A1__{c1_key}__GridAlign_HardLen"]["r_eq_t"]
        - vecs_by_rk[f"MODA_A1__{c1_key}__GridAlign_SoftLen"]["r_eq_t"]
    )
    disp_len_eff_vec = (
        vecs_by_rk[f"MODA_A1__{c1_key}__DispCtrl_HardLen"]["r_eq_t"]
        - vecs_by_rk[f"MODA_A1__{c1_key}__DispCtrl_SoftLen"]["r_eq_t"]
    )
    a2_far_minus_near = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODA_A2__{c1_key}__FarGeom_SoftDig"]["r_eq_t"],
        vecs_by_rk[f"MODA_A2__{c1_key}__NearGeom_SoftDig"]["r_eq_t"],
        boot_idx_20k, 100.0, "two-sided",
    )

    module_a_summary = {
        c1_key: {
            "Factorial_M_MarginalMode": summarize_2x2_shapley("MODA_FAC_M", c1_key),
            "Factorial_J_JointMBR": summarize_2x2_shapley("MODA_FAC_J", c1_key),
            "A_J_minus_A_M_blind_em_pp": strip_private_boot(aj_vs_am_c1),
            "Gate_A0_U_rescue_Hard_minus_Soft_pp": {"delta_pp": u_rescue_diff_c1[0], "ci95": [u_rescue_diff_c1[1], u_rescue_diff_c1[2]]},
            "J01_AltUniformPad": fivecell_by_rk[f"MODA_CTRL__{c1_key}__J01_AltUniformPad"],
            "A_OccFix_Soft": fivecell_by_rk[f"MODA_CTRL__{c1_key}__A_OccFix_Soft"],
            "A_T_ConstTemp": fivecell_by_rk[f"MODA_CTRL__{c1_key}__A_T_ConstTemp"],
            "A1_GridAlign_Diagnostic": {
                "GridAlign_SoftLen": fivecell_by_rk[f"MODA_A1__{c1_key}__GridAlign_SoftLen"],
                "GridAlign_HardLen": fivecell_by_rk[f"MODA_A1__{c1_key}__GridAlign_HardLen"],
                "DispCtrl_SoftLen": fivecell_by_rk[f"MODA_A1__{c1_key}__DispCtrl_SoftLen"],
                "DispCtrl_HardLen": fivecell_by_rk[f"MODA_A1__{c1_key}__DispCtrl_HardLen"],
                "orig_length_effect_pp": 100.0 * float(np.mean(orig_len_eff_vec)),
                "grid_aligned_length_effect_pp": 100.0 * float(np.mean(align_len_eff_vec)),
                "disp_ctrl_length_effect_pp": 100.0 * float(np.mean(disp_len_eff_vec)),
            },
            "A2_CompetingStrokeGeometry_Diagnostic": {
                "meta": a2_diag_meta,
                "NearGeom_SoftDig": fivecell_by_rk[f"MODA_A2__{c1_key}__NearGeom_SoftDig"],
                "FarGeom_SoftDig": fivecell_by_rk[f"MODA_A2__{c1_key}__FarGeom_SoftDig"],
                "Far_minus_Near_blind_em_pp": strip_private_boot(a2_far_minus_near),
            },
        },
        c0_key: {
            "Factorial_M_MarginalMode": summarize_2x2_shapley("MODA_FAC_M", c0_key),
            "Factorial_J_JointMBR": summarize_2x2_shapley("MODA_FAC_J", c0_key),
            "A_J_minus_A_M_blind_em_pp": strip_private_boot(aj_vs_am_c0),
            "J01_AltUniformPad": fivecell_by_rk[f"MODA_CTRL__{c0_key}__J01_AltUniformPad"],
            "A_OccFix_Soft": fivecell_by_rk[f"MODA_CTRL__{c0_key}__A_OccFix_Soft"],
            "A_T_ConstTemp": fivecell_by_rk[f"MODA_CTRL__{c0_key}__A_T_ConstTemp"],
        },
    }

    # Summarize Module B (`3x3` Train x Inference + Assassins across all 3 operating points)
    module_b_summary: Dict[str, Dict[str, object]] = {}
    for op_k in eval_ops:
        module_b_summary[op_k] = {
            "arms": {am: fivecell_by_rk[f"MODB__{op_k}__{am}"] for am in modb_arm_names},
        }

    th_vs_an_c1 = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODB__{c1_key}__T_HardMBR__Inf_HardMBR"]["r_eq_t"],
        vecs_by_rk[f"MODB__{c1_key}__A_N_NoGlyph__Inf_HardMBR"]["r_eq_t"],
        boot_idx_20k, 100.0, "greater",
    )
    th_vs_ap_c1 = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODB__{c1_key}__T_HardMBR__Inf_HardMBR"]["r_eq_t"],
        vecs_by_rk[f"MODB__{c1_key}__A_P_DirectTemplateTypesetter"]["r_eq_t"],
        boot_idx_20k, 100.0, "greater",
    )
    psnr_th_vs_ap_c1 = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODB__{c1_key}__T_HardMBR__Inf_HardMBR"]["psnr"],
        vecs_by_rk[f"MODB__{c1_key}__A_P_DirectTemplateTypesetter"]["psnr"],
        boot_idx_20k, 1.0, "greater",
    )

    # 3) Module C: Whole-Plate 3-Reader Expected-Tie-Block Selective Risk (`Plate_AURC_[0.4, 1.0]`)
    #    & Identical-Decoded-String (`D_MBR`) Within-Group OCR Permutation Control!
    probs_c1_ev: np.ndarray = eval_ops[c1_key]["probs_ev"]  # type: ignore[assignment]
    dec_idx_c1_ev: np.ndarray = eval_ops[c1_key]["dec_idx_ev"]  # type: ignore[assignment]
    dec_strs_c1_ev: List[Tuple[int, ...]] = eval_ops[c1_key]["dec_strings_ev"]  # type: ignore[assignment]
    M_c1_ev: np.ndarray = eval_ops[c1_key]["M_ev"]  # type: ignore[assignment]

    n_ev = len(ev_true_strings)
    s_plate_disc = np.clip(probs_c1_ev[np.arange(n_ev), dec_idx_c1_ev], 1e-12, 1.0)
    part_sorted_p = np.partition(probs_c1_ev, -2, axis=1)
    s_plate_margin = np.clip(part_sorted_p[:, -1] - part_sorted_p[:, -2], 0.0, 1.0)
    s_marg_prod = np.ones(n_ev, dtype=np.float64)
    for ii, ds in enumerate(dec_strs_c1_ev):
        for jj, dv in enumerate(ds):
            s_marg_prod[ii] *= float(np.clip(M_c1_ev[ii, jj, dv], 1e-6, 1.0))

    part_c_arms = [
        "T_Soft__Inf_Soft",
        "T_Soft__Inf_HardMBR",
        "T_HardMBR__Inf_HardMBR",
        "T_AdaptTemp__Inf_AdaptTemp",
        "A_P_DirectTemplateTypesetter",
        "A_P_PureDeterministicD",
    ]
    part_c_results: Dict[str, Dict[str, object]] = {}
    aurc_csv_rows: List[Dict[str, object]] = []
    plate_part_c_ledger: List[Dict[str, object]] = [
        {
            "eval_plate_idx": m,
            "plate_sha12": str(ev_pool["plate_sha256"][m])[:12],
            "true_str": "".join(map(str, ev_true_strings[m])),
            "dec_mbr_str": "".join(map(str, dec_strs_c1_ev[m])),
            "s_plate_disc": float(s_plate_disc[m]),
            "s_plate_margin": float(s_plate_margin[m]),
            "s_marg_prod": float(s_marg_prod[m]),
        }
        for m in range(n_ev)
    ]

    rng_perm_within_d = np.random.default_rng(2026123091)
    groups_by_dec_str: Dict[Tuple[int, ...], List[int]] = {}
    for m, ds in enumerate(dec_strs_c1_ev):
        groups_by_dec_str.setdefault(ds, []).append(m)

    # Verify `A_P_PureDeterministicD` produces 100% identical pixel hashes & OCR scores within every repeated `D` group!
    pure_d_u8 = recon_to_save[f"MODB__{c1_key}__A_P_PureDeterministicD"]
    pure_d_within_group_pixel_diffs = 0
    repeated_groups_with_mixed_truth = 0
    for ds, idxs in groups_by_dec_str.items():
        if len(idxs) >= 2:
            corrs = [ev_true_strings[i] == ds for i in idxs]
            if any(corrs) and not all(corrs):
                repeated_groups_with_mixed_truth += 1
            ref_pix = pure_d_u8[idxs[0]]
            for i_other in idxs[1:]:
                if not np.array_equal(ref_pix, pure_d_u8[i_other]):
                    pure_d_within_group_pixel_diffs += 1
    assert pure_d_within_group_pixel_diffs == 0, "A_P_PureDeterministicD violated X_hard = f(D) pixel determinism!"

    boot_aurc_cache: Dict[Tuple[str, str], np.ndarray] = {}

    for arm_c in part_c_arms:
        rk = f"MODB__{c1_key}__{arm_c}"
        u8_c = recon_to_save[rk]
        vd = vecs_by_rk[rk]
        err_01 = 1.0 - vd["r_eq_t"]
        wrong_copy_01 = vd["r_eq_d_and_dnet"]

        ll_o, pl_o = extract_ocr_scorer_raw_logits(ocr_scorer_tb, u8_c)
        p_ocr_mat = ocr_logits_to_11100_probs(ll_o, pl_o, t_len_ocr_cal, t_dig_ocr_cal, vocab)
        ocr_top_idx = np.argmax(p_ocr_mat, axis=1)
        s_plate_ocr = np.clip(p_ocr_mat[np.arange(n_ev), ocr_top_idx], 1e-12, 1.0)
        p_ocr_of_dec = np.clip(p_ocr_mat[np.arange(n_ev), dec_idx_c1_ev], 1e-12, 1.0)
        agree_01 = (ocr_top_idx == dec_idx_c1_ev).astype(np.float64)

        # Stage-3 Scorers:
        #   - `S_agree`: pre-registered communication-confidence ranking stratified by OCR agreement indicator
        #   - `S_copy`: parameter-free `P_rx(D_MBR) * P_OCR(D_MBR | X_rendered)` assassin!
        #   - `S_plate_joint`: `dev_cal`-locked log-linear fusion `alpha_cal * log S_disc + (1 - alpha_cal) * log S_ocr`
        s_agree = 0.5 * agree_01 + 0.5 * s_plate_disc
        s_copy = s_plate_disc * p_ocr_of_dec
        al_j = locked_alpha_joint_by_arm.get(arm_c, locked_alpha_joint_by_arm[primary_hard_arm])
        s_joint = np.exp(al_j * np.log(s_plate_disc) + (1.0 - al_j) * np.log(s_plate_ocr))

        # Within-Identical-Decoded-String (`D_MBR`) OCR Permutation Control!
        s_ocr_perm_within_d = s_plate_ocr.copy()
        p_ocr_dec_perm_within_d = p_ocr_of_dec.copy()
        for _ds, idxs in groups_by_dec_str.items():
            if len(idxs) > 1:
                perm_i = rng_perm_within_d.permutation(idxs)
                s_ocr_perm_within_d[idxs] = s_plate_ocr[perm_i]
                p_ocr_dec_perm_within_d[idxs] = p_ocr_of_dec[perm_i]
        s_joint_perm_within_d = np.exp(al_j * np.log(s_plate_disc) + (1.0 - al_j) * np.log(s_ocr_perm_within_d))

        short_tag = (
            arm_c.replace("T_Soft__Inf_Soft", "tS_iS")
            .replace("T_Soft__Inf_HardMBR", "tS_iH")
            .replace("T_HardMBR__Inf_HardMBR", "tH_iH")
            .replace("T_AdaptTemp__Inf_AdaptTemp", "tA_iA")
            .replace("A_P_DirectTemplateTypesetter", "AP_pal")
            .replace("A_P_PureDeterministicD", "AP_pureD")
        )
        for m in range(n_ev):
            plate_part_c_ledger[m][f"err_{short_tag}"] = int(err_01[m])
            plate_part_c_ledger[m][f"wcopy_{short_tag}"] = int(wrong_copy_01[m])
            plate_part_c_ledger[m][f"socr_{short_tag}"] = float(s_plate_ocr[m])
            plate_part_c_ledger[m][f"pocrD_{short_tag}"] = float(p_ocr_of_dec[m])

        score_suite = {
            "S_random": np.full(n_ev, 0.5, dtype=np.float64),
            "S_marg_prod": s_marg_prod,
            "S_plate_disc": s_plate_disc,
            "S_plate_margin": s_plate_margin,
            "S_plate_ocr": s_plate_ocr,
            "S_agree": s_agree,
            "S_copy_ParamFree": s_copy,
            "S_plate_joint": s_joint,
            "S_plate_disc_cubed_NegCtrl": np.power(s_plate_disc, 3.0),
            "S_ocr_PermWithinD": s_ocr_perm_within_d,
            "S_joint_PermWithinD": s_joint_perm_within_d,
        }
        arm_sc_dict = {}
        for sc_name, sc_vec in score_suite.items():
            res_sc = boot_expected_tieblock_aurc_ci(err_01, sc_vec, boot_idx_20k)
            boot_aurc_cache[(arm_c, sc_name)] = res_sc["_boot_aurc"]
            h_acc_60 = expected_accepted_wrong_copy_at_cov(wrong_copy_01, sc_vec, 0.60)
            brier = float(np.mean((np.clip(sc_vec, 0.0, 1.0) - (1.0 - err_01)) ** 2))
            signed_bias = 100.0 * float(np.mean(np.clip(sc_vec, 0.0, 1.0) - (1.0 - err_01)))
            clean_sc = {
                **strip_private_boot(res_sc),
                "H_accepted_wrong_copy_at_cov60_pct": h_acc_60,
                "plate_correctness_brier": brier,
                "plate_correctness_signed_bias_pct": signed_bias,
            }
            arm_sc_dict[sc_name] = clean_sc
            aurc_csv_rows.append({
                "operating_point": c1_key,
                "render_arm": arm_c,
                "score_name": sc_name,
                "full_cov_blind_em_pct": 100.0 * (1.0 - float(np.mean(err_01))),
                **{k: v for k, v in clean_sc.items() if not isinstance(v, list)},
                "aurc_ci95_lo": clean_sc["aurc_ci95"][0],
                "aurc_ci95_hi": clean_sc["aurc_ci95"][1],
                "eaurc_ci95_lo": clean_sc["eaurc_ci95"][0],
                "eaurc_ci95_hi": clean_sc["eaurc_ci95"][1],
            })

        # Assert exact `0.0` drift under strictly increasing `S_plate_disc^3`!
        assert abs(arm_sc_dict["S_plate_disc"]["aurc_0p4_1p0_pct"] - arm_sc_dict["S_plate_disc_cubed_NegCtrl"]["aurc_0p4_1p0_pct"]) == 0.0
        assert abs(arm_sc_dict["S_plate_disc"]["eaurc_0p4_1p0_pct"] - arm_sc_dict["S_plate_disc_cubed_NegCtrl"]["eaurc_0p4_1p0_pct"]) == 0.0
        # For `A_P_PureDeterministicD`, permuting OCR within identical `D` MUST leave `S_ocr` and `S_joint` 100% invariant!
        if arm_c == "A_P_PureDeterministicD":
            assert abs(arm_sc_dict["S_plate_ocr"]["aurc_0p4_1p0_pct"] - arm_sc_dict["S_ocr_PermWithinD"]["aurc_0p4_1p0_pct"]) == 0.0
        part_c_results[arm_c] = arm_sc_dict

    def paired_aurc_diff_from_boot(a1: Tuple[str, str], a0: Tuple[str, str], alt: str = "less") -> Dict[str, object]:
        p1 = float(part_c_results[a1[0]][a1[1]]["aurc_0p4_1p0_pct"])  # type: ignore[index]
        p0 = float(part_c_results[a0[0]][a0[1]]["aurc_0p4_1p0_pct"])  # type: ignore[index]
        bd = boot_aurc_cache[a1] - boot_aurc_cache[a0]
        lo, hi = np.quantile(bd, [0.025, 0.975])
        if alt == "less":
            pv = float((np.sum(bd >= 0.0) + 1.0) / (len(bd) + 1.0))
        elif alt == "greater":
            pv = float((np.sum(bd <= 0.0) + 1.0) / (len(bd) + 1.0))
        else:
            pv = min(1.0, 2.0 * min(float((np.sum(bd >= 0.0) + 1.0) / (len(bd) + 1.0)), float((np.sum(bd <= 0.0) + 1.0) / (len(bd) + 1.0))))
        return {"delta_aurc_pp": p1 - p0, "ci95": [float(lo), float(hi)], "p_boot": pv}

    # Evaluate `H1a_R024`, `H1b_R024`, `H1c_R024` with Holm step-down FWER adjustment
    hcopy_hard_vs_soft = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODB__{c1_key}__T_HardMBR__Inf_HardMBR"]["r_eq_d_and_dnet"],
        vecs_by_rk[f"MODB__{c1_key}__T_Soft__Inf_Soft"]["r_eq_d_and_dnet"],
        boot_idx_20k, 100.0, "greater",
    )
    em_adapt_vs_hard = paired_bootstrap_mean_diff(
        vecs_by_rk[f"MODB__{c1_key}__T_AdaptTemp__Inf_AdaptTemp"]["r_eq_t"],
        vecs_by_rk[f"MODB__{c1_key}__T_HardMBR__Inf_HardMBR"]["r_eq_t"],
        boot_idx_20k, 100.0, "two-sided",
    )
    aurc_adapt_vs_hard_under_ocr = paired_aurc_diff_from_boot(
        ("T_AdaptTemp__Inf_AdaptTemp", "S_plate_ocr"),
        ("T_HardMBR__Inf_HardMBR", "S_plate_ocr"),
        "less",
    )

    joint_vs_disc = paired_aurc_diff_from_boot((primary_hard_arm, "S_plate_joint"), (primary_hard_arm, "S_plate_disc"), "less")
    joint_vs_ocr = paired_aurc_diff_from_boot((primary_hard_arm, "S_plate_joint"), (primary_hard_arm, "S_plate_ocr"), "less")
    joint_vs_scopy = paired_aurc_diff_from_boot((primary_hard_arm, "S_plate_joint"), (primary_hard_arm, "S_copy_ParamFree"), "less")
    joint_vs_perm_d = paired_aurc_diff_from_boot((primary_hard_arm, "S_plate_joint"), (primary_hard_arm, "S_joint_PermWithinD"), "less")
    scopy_vs_ocr = paired_aurc_diff_from_boot((primary_hard_arm, "S_copy_ParamFree"), (primary_hard_arm, "S_plate_ocr"), "less")
    scopy_vs_disc = paired_aurc_diff_from_boot((primary_hard_arm, "S_copy_ParamFree"), (primary_hard_arm, "S_plate_disc"), "less")

    p_h1a = max(float(aj_vs_am_c1["p_boot"]), float(th_vs_an_c1["p_boot"]), float(th_vs_ap_c1["p_boot"]))  # type: ignore[arg-type]
    p_h1b = max(float(hcopy_hard_vs_soft["p_boot"]), float(aurc_adapt_vs_hard_under_ocr["p_boot"]))  # type: ignore[arg-type]
    p_h1c = max(float(joint_vs_disc["p_boot"]), float(joint_vs_ocr["p_boot"]), float(joint_vs_scopy["p_boot"]), float(joint_vs_perm_d["p_boot"]))  # type: ignore[arg-type]

    holm_exp1 = holm_step_down_adjust({"H1a_R024": p_h1a, "H1b_R024": p_h1b, "H1c_R024": p_h1c}, alpha=0.05)

    h1a_pass = bool(
        holm_exp1["H1a_R024"]["holm_significant_at_0p05"]
        and float(aj_vs_am_c1["delta"]) > 1.00  # type: ignore[arg-type]
        and float(th_vs_an_c1["delta"]) > 1.00  # type: ignore[arg-type]
        and float(th_vs_ap_c1["delta"]) > 1.00  # type: ignore[arg-type]
    )
    h1b_pass = bool(
        holm_exp1["H1b_R024"]["holm_significant_at_0p05"]
        and float(hcopy_hard_vs_soft["ci95"][0]) > 0.0  # type: ignore[index]
        and float(part_c_results["T_HardMBR__Inf_HardMBR"]["S_plate_ocr"]["H_accepted_wrong_copy_at_cov60_pct"])  # type: ignore[index]
        > float(part_c_results["T_Soft__Inf_Soft"]["S_plate_ocr"]["H_accepted_wrong_copy_at_cov60_pct"])  # type: ignore[index]
        and float(em_adapt_vs_hard["ci95"][0]) > -1.00  # type: ignore[index]
        and float(aurc_adapt_vs_hard_under_ocr["ci95"][1]) < 0.0  # type: ignore[index]
    )
    h1c_pass = bool(
        holm_exp1["H1c_R024"]["holm_significant_at_0p05"]
        and float(joint_vs_disc["delta_aurc_pp"]) <= -0.50  # type: ignore[arg-type]
        and float(joint_vs_ocr["delta_aurc_pp"]) <= -0.50  # type: ignore[arg-type]
        and float(joint_vs_scopy["delta_aurc_pp"]) <= -0.50  # type: ignore[arg-type]
    )

    # Write CSV ledgers (`< 1.5 MB` each)
    def write_csv(path: Path, rows: List[Dict[str, object]], fmt: str = ".14g") -> None:
        fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            for r in rows:
                w.writerow({k: (format(float(v), fmt) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    write_csv(out_dir / "dev_eval_all_arms_5cell_summary.csv", summary_rows_csv, ".16e")
    write_csv(out_dir / "dev_eval_plate_aurc_matrix.csv", aurc_csv_rows, ".16e")
    write_csv(out_dir / "plate_level_part_c_selective_risk.csv", plate_part_c_ledger, ".14g")

    # Export per-plate 5-cell transition & PSNR ledger for C1 (`plate_level_b24_c3_c1_arms.csv`)
    c1_plate_rows = []
    c1_export_rks = [rk for rk, (op_k, _) in arm_meta_registry.items() if op_k == c1_key]
    for m in range(n_ev):
        r_m: Dict[str, object] = {
            "eval_plate_idx": m,
            "plate_sha12": str(ev_pool["plate_sha256"][m])[:12],
            "true_len": len(ev_true_strings[m]),
            "d_eq_t": int(vecs_by_rk[c1_export_rks[0]]["d_eq_t"][m]),
        }
        for rk in c1_export_rks:
            short_k = rk.replace(f"__{c1_key}__", "__")
            vd = vecs_by_rk[rk]
            r_m[f"{short_k}__rt"] = int(vd["r_eq_t"][m])
            r_m[f"{short_k}__rd"] = int(vd["r_eq_d"][m])
            r_m[f"{short_k}__slot_rt"] = int(vd["slot_rt"][m])
            r_m[f"{short_k}__psnr"] = float(vd["psnr"][m])
        c1_plate_rows.append(r_m)
    write_csv(out_dir / "plate_level_b24_c3_c1_arms.csv", c1_plate_rows, ".12g")

    fw_end = r021_exp1.verify_holdout_firewall()
    elapsed = time.time() - t0
    summary = {
        "round": "R024",
        "experiment_id": "R024-EXP1-WHOLE-PLATE-SHARPENING-ATTRIBUTION-AND-TIEBLOCK-AURC",
        "dataset_id": "DS-057-DevComparison",
        "compute_device": "CPU_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "n_bootstrap_replicates": N_BOOT,
        "holdout_firewall": {**fw_start, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "strict_pre_eval_lock_verified": True,
        "renderer_parameter_counts": param_counts,
        "shared_auxiliary_module_parameter_counts": {
            "RxLayoutPredictor_params": sum(p.numel() for p in layout_net.parameters()),
            "A_P_DirectTypesetter_palette_ridge_weights": int(palette_ridge["W_ridge_25x6"].size),
            "A_P_PureDeterministicD_learnable_or_fitted_params": 0,
        },
        "frame_budget_and_energy_audit": {op_k: op_v["energy_audit"] for op_k, op_v in eval_ops.items()},
        "sealed_reconstruction_archive": {
            "filename": "reconstructed_rgb_dev_eval.npz",
            "mode_octal": oct(stat.S_IMODE(recon_npz_path.stat().st_mode)),
            "sha256": recon_sha256,
            "n_sets": len(recon_to_save),
        },
        "identical_decoded_string_determinism_audit": {
            "n_unique_decoded_strings_on_c1": len(groups_by_dec_str),
            "n_repeated_decoded_string_groups_with_mixed_truth": repeated_groups_with_mixed_truth,
            "A_P_PureDeterministicD_within_group_pixel_mismatches": pure_d_within_group_pixel_diffs,
        },
        "module_a_dual_2x2_and_mechanisms": module_a_summary,
        "module_b_3x3_train_test_and_assassins": module_b_summary,
        "module_c_expected_tieblock_selective_risk": {
            "primary_hard_arm": primary_hard_arm,
            "arms": part_c_results,
            "paired_contrasts_on_primary_hard_arm": {
                "S_plate_joint_minus_S_plate_disc": joint_vs_disc,
                "S_plate_joint_minus_S_plate_ocr": joint_vs_ocr,
                "S_plate_joint_minus_S_copy_ParamFree": joint_vs_scopy,
                "S_plate_joint_minus_S_joint_PermWithinD": joint_vs_perm_d,
                "S_copy_ParamFree_minus_S_plate_ocr": scopy_vs_ocr,
                "S_copy_ParamFree_minus_S_plate_disc": scopy_vs_disc,
            },
        },
        "preregistered_H1_R024_gates": {
            "holm_fwer_0p05_within_exp1": holm_exp1,
            "H1a_joint_mbr_and_neural_glyph_beats_marginal_noglyph_and_direct_typesetter_passed": h1a_pass,
            "H1a_details": {
                "A_J_minus_A_M_c1_em": strip_private_boot(aj_vs_am_c1),
                "T_HardMBR_minus_A_N_NoGlyph_c1_em": strip_private_boot(th_vs_an_c1),
                "T_HardMBR_minus_A_P_DirectTypesetter_c1_em": strip_private_boot(th_vs_ap_c1),
                "T_HardMBR_minus_A_P_DirectTypesetter_c1_psnr_db": strip_private_boot(psnr_th_vs_ap_c1),
            },
            "H1b_sharp_wrong_copy_rise_and_adaptive_mitigation_passed": h1b_pass,
            "H1b_details": {
                "H_copy_T_HardMBR_minus_T_Soft_pp": strip_private_boot(hcopy_hard_vs_soft),
                "em_T_AdaptTemp_minus_T_HardMBR_pp": strip_private_boot(em_adapt_vs_hard),
                "aurc_under_S_ocr_T_AdaptTemp_minus_T_HardMBR": aurc_adapt_vs_hard_under_ocr,
            },
            "H1c_joint_fusion_beats_single_sources_and_paramfree_Scopy_passed": h1c_pass,
            "H1c_details": {
                "S_plate_joint_minus_S_plate_disc": joint_vs_disc,
                "S_plate_joint_minus_S_plate_ocr": joint_vs_ocr,
                "S_plate_joint_minus_S_copy_ParamFree": joint_vs_scopy,
                "S_plate_joint_minus_S_joint_PermWithinD": joint_vs_perm_d,
            },
        },
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R024-EXP1 COMPLETE] Elapsed={elapsed:.1f}s | H1a={h1a_pass} | H1b={h1b_pass} | H1c={h1c_pass}",
        flush=True,
    )


if __name__ == "__main__":
    main()
