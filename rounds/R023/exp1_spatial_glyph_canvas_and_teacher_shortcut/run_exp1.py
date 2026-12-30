#!/usr/bin/env python3
r"""R023-EXP1 (Instance B Specialization Round 4 — Whole-Plate 3x3 Spatial-Glyph & Dual-Teacher Factorial):
Closing / Attribution of the `48.50% -> 20.40%` Decoded-to-Pixel Writing Gap under Zero Extra Wire Bits:
  - Spatial Factor (3 levels with EXACT zero parameter difference `Delta_params == 0` + Legacy R022 anchor):
      `A` (`GlobalCond`): Global 16-channel spatial feature map `[digit_mass_10, slot_active_4, u_glob, v_glob]`
          + identical `1x1 Conv + BN + SiLU` projections (`0` spatial slot masks);
      `B` (`SpatialBroadcast_NoGlyph` — Stage-3 Deadliest Control): Self-supervised ink-moment affine slot windows
          broadcasting constant `10`-class digit posterior planes `sum_j w_j(u,v) M_rx[j,d]` + `w_slot(4)` + `(u_loc, v_loc)`
          through the exact same `1x1 Conv + BN + SiLU` projections (`YES` spatial slot addressing, `NO` stroke topology!);
      `C` (`CanonicalGlyphCanvas`): Exact same affine slot windows, `16`-channel layout, `1x1 Conv + BN + SiLU`
          projections, and parameter count (`Delta_params == 0`), replacing ONLY the constant `1` in channels `0..9`
          with purely analytic geometric `0..9` segment/arc stroke templates `G_d(u_j, v_j)`!
  - Supervision Factor (3 levels — full `3 x 3` + Legacy = 10 renderers):
      `0` (`ZeroCE`): Multiscale pixel L1/MSE + `3x3` Sobel spatial-gradient loss ONLY (`0` classifier gradient);
      `1_TA` (`TeacherA`): Every-step `+ 0.15 * CE(AuxTeacher_A(x_hat))` (`IndependentWholePlateBlindReader`);
      `1_TB` (`TeacherB`): Every-step `+ 0.15 * CE(AuxTeacher_B(x_hat))` (heterogeneous `DilatedWholePlateTeacherB`).

Strict Stage-5 Forensic Guarantees Baked In:
  1. Strict Phase-A Pre-Evaluation Lock (`locked_before_dev_eval_touch: True`):
     - Zero bytes of `dev_eval` or `isolated_eval_blind_reader_cert.json` are loaded or deserialized before
       `dev_cal_selection_lock.json` is persisted!
     - `IsolatedSepPyramidWholePlateReader` (`SHA-256 = 6160d6c6...`) is NEVER imported or touched during
       training or `dev_cal` selection; scored once via separate OS subprocess on `0o400` sealed `uint8` NPZ!
  2. Exact Conditional Writing Decomposition verified to `< 1e-12` on every row:
       `P(R = T) = P(D = T) * W_correct + P(D != T) * C_visual`, plus `W_wrong = P(R = D | D != T)`.
  3. Dual-Teacher Shortcut Interaction `S_teacher = 0.5 * [(a_{A|A} - a_{A|B}) + (a_{B|B} - a_{B|A})]`,
     mild Gaussian low-pass (`sigma = 0.75 px`) frequency-specificity test, and Slot-1 counterfactual locality!
"""

from __future__ import annotations

import copy
import csv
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
from scipy.special import logsumexp, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
RAW_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R023_exp1"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R021_EXP1_DIR = WORKTREE / "rounds" / "R021" / "exp1_whole_plate_joint_confusion_syndrome"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
R022_EXP1_DIR = WORKTREE / "rounds" / "R022" / "exp1_whole_plate_hybrid_and_mbr"
R022_SCRIPTS = WORKTREE / "rounds" / "R022" / "scripts"

sys.path.insert(0, str(R022_SCRIPTS))
sys.path.insert(0, str(R021_SCRIPTS))
sys.path.insert(0, str(R001_DIR))


def _load_module_by_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import importlib.util  # noqa: E402
import backbone as r001_bb  # noqa: E402
import verify_r021_codes_and_theory as r021_codes  # noqa: E402
import verify_r022_codes_and_theory as r022_codes  # noqa: E402

r021_exp1 = _load_module_by_path("r021_exp1_mod", R021_EXP1_DIR / "run_exp1.py")
r022_exp1 = _load_module_by_path("r022_exp1_mod", R022_EXP1_DIR / "run_exp1.py")
BayesStringDecoders11100 = r022_exp1.BayesStringDecoders11100
FactorizedOOFStringTransition11100 = r022_exp1.FactorizedOOFStringTransition11100

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_MAIN = 2026122921
SEED_READER = 2026122922
SEED_TEACHER_B = 2026123031
SEED_LAYOUT = 2026123032
SEED_RENDER_BASE = 2026123040
SEED_BOOT = 2026122999


# ---------------------------------------------------------------------------
# 1. Self-Supervised Contrast-Energy Ink Moments (`0` manual bbox touch!)
# ---------------------------------------------------------------------------
def extract_self_supervised_ink_moments(x_bchw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extracts 4-scalar normalized foreground contrast moments `(cx, cy, wx, wy) in [0,1]^4`
    and soft foreground weight mask `fg_mask (B, 1, 32, 64)` purely from local luminance contrast
    (`0` access to dataset `digits.bbox` or ground-truth length!).
    """
    gray = 0.299 * x_bchw[:, 0:1] + 0.587 * x_bchw[:, 1:2] + 0.114 * x_bchw[:, 2:3]
    local_bg = F.avg_pool2d(F.pad(gray, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
    gx = gray[:, :, :, 1:] - gray[:, :, :, :-1]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = gray[:, :, 1:, :] - gray[:, :, :-1, :]
    gy = F.pad(gy, (0, 0, 0, 1))
    sal = (gray - local_bg).abs() + 0.65 * (gx.square() + gy.square() + 1e-6).sqrt()

    # Mild central prior suppressing border frame artifacts while staying 100% label-free
    ys = torch.linspace(0.0, 1.0, 32, device=x_bchw.device).view(1, 1, 32, 1)
    xs = torch.linspace(0.0, 1.0, 64, device=x_bchw.device).view(1, 1, 1, 64)
    win = torch.exp(-((ys - 0.50) ** 2) / 0.18 - ((xs - 0.50) ** 2) / 0.28)
    w = (sal * win).pow(1.5)
    w_norm = w / (w.sum(dim=(2, 3), keepdim=True) + 1e-6)

    cx = (w_norm * xs).sum(dim=(1, 2, 3)).clamp(0.30, 0.70)
    cy = (w_norm * ys).sum(dim=(1, 2, 3)).clamp(0.35, 0.65)
    std_x = ((w_norm * (xs - cx.view(-1, 1, 1, 1)).square()).sum(dim=(1, 2, 3)) + 1e-5).sqrt()
    std_y = ((w_norm * (ys - cy.view(-1, 1, 1, 1)).square()).sum(dim=(1, 2, 3)) + 1e-5).sqrt()
    # Half-widths covering the active multi-digit span
    wx = (1.75 * std_x).clamp(0.14, 0.40)
    wy = (1.85 * std_y).clamp(0.18, 0.38)
    fg_mask = (sal / (sal.amax(dim=(2, 3), keepdim=True) + 1e-6)).clamp(0.05, 1.0)
    return torch.stack([cx, cy, wx, wy], dim=1), fg_mask


class RxLayoutPredictor(nn.Module):
    """Predicts `(cx, cy, wx, wy)` strictly from receiver-available `(z_denoised_24, q_len_rx_3)`."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(27, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def forward(self, z24: torch.Tensor, q_len3: torch.Tensor) -> torch.Tensor:
        raw = torch.sigmoid(self.net(torch.cat([z24 * 0.25, q_len3], dim=1)))
        cx = 0.30 + 0.40 * raw[:, 0]
        cy = 0.35 + 0.30 * raw[:, 1]
        wx = 0.14 + 0.26 * raw[:, 2]
        wy = 0.18 + 0.20 * raw[:, 3]
        return torch.stack([cx, cy, wx, wy], dim=1)


def train_rx_layout_predictor(
    z_tr_clean: torch.Tensor,
    q_len_tr: torch.Tensor,
    target_theta_tr: torch.Tensor,
    seed: int = SEED_LAYOUT,
) -> RxLayoutPredictor:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = RxLayoutPredictor()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    z_mean = z_tr_clean.mean(dim=0, keepdim=True)
    z_mean = F.normalize(z_mean, dim=1) * math.sqrt(24.0)

    model.train()
    for _ in range(55):
        for idx in torch.randperm(len(z_tr_clean), generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            zb = z_tr_clean[idx]
            # Mix clean, noisy, and prior-mean latents so layout prediction works across all budgets/channels
            noise_lv = torch.rand((len(idx), 1), generator=gen) * 1.10
            zb_n = F.normalize(zb + torch.randn(zb.shape, generator=gen) * noise_lv, dim=1) * math.sqrt(24.0)
            drop_m = (torch.rand((len(idx), 1), generator=gen) < 0.15).float()
            z_in = (1.0 - drop_m) * zb_n + drop_m * z_mean
            pred = model(z_in, q_len_tr[idx])
            loss = F.smooth_l1_loss(pred, target_theta_tr[idx])
            loss.backward()
            opt.step()
    return model.eval().requires_grad_(False)


# ---------------------------------------------------------------------------
# 2. Second Heterogeneous Development Teacher `DilatedWholePlateTeacherB` (`T_B`)
# ---------------------------------------------------------------------------
class DilatedGroupBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, groups=4, bias=False),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class DilatedWholePlateTeacherB(nn.Module):
    """Architecturally heterogeneous second development teacher `T_B` trained ONLY on `dev_train`:
      - Per-image zero-mean / unit-std normalization (unlike `T_A`'s fixed `(x-0.5)/0.25`);
      - `5x5` stem + `GroupNorm` + `SiLU` + dilated grouped residual blocks (unlike `T_A`'s `3x3` BN+GELU
        and unlike `IsolatedSepPyramidWholePlateReader`'s depthwise-separable spatial pyramid);
      - Bidirectional gated `Conv1d` sequence head over `16` horizontal columns!
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),        # 16 x 32
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            DilatedGroupBlock(64, dilation=2),
            nn.Conv2d(64, 112, 3, stride=2, padding=1, bias=False),       # 8 x 16
            nn.GroupNorm(8, 112),
            nn.SiLU(),
            DilatedGroupBlock(112, dilation=2),
            nn.Conv2d(112, 160, 3, stride=(2, 1), padding=1, bias=False), # 4 x 16
            nn.GroupNorm(8, 160),
            nn.SiLU(),
        )
        self.v_pool = nn.Sequential(
            nn.Conv2d(160, 176, kernel_size=(4, 1), bias=False),          # 1 x 16
            nn.GroupNorm(8, 176),
            nn.SiLU(),
        )
        self.pos16 = nn.Parameter(torch.randn(1, 176, 16) * 0.02)
        self.seq1d = nn.Sequential(
            nn.Conv1d(176, 176, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 176),
            nn.SiLU(),
            nn.Conv1d(176, 176, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 176),
            nn.SiLU(),
        )
        self.q_attn = nn.Conv1d(176, 5, kernel_size=1)
        self.len_fc = nn.Sequential(nn.Dropout(0.12), nn.Linear(352, 3))
        self.pos_fcs = nn.ModuleList([nn.Sequential(nn.Dropout(0.12), nn.Linear(176, 11)) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xm = x - x.mean(dim=(2, 3), keepdim=True)
        xn = xm / (xm.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-4).sqrt()
        h = self.v_pool(self.stem(xn)).squeeze(2) + self.pos16  # (B, 176, 16)
        h = h + self.seq1d(h)
        w = F.softmax(self.q_attn(h), dim=-1)                   # (B, 5, 16)
        pooled = torch.bmm(w, h.transpose(1, 2))                # (B, 5, 176)
        ll = self.len_fc(torch.cat([pooled[:, 0], h.mean(dim=-1)], dim=-1))
        pl = torch.stack([self.pos_fcs[i](pooled[:, i + 1]) for i in range(4)], dim=1)
        return ll, pl


def train_wholeplate_teacher_b(
    x_tr: torch.Tensor,
    L_tr_012: torch.Tensor,
    Y_tr_pad4: torch.Tensor,
    epochs: int = 34,
) -> DilatedWholePlateTeacherB:
    torch.manual_seed(SEED_TEACHER_B)
    gen = torch.Generator().manual_seed(SEED_TEACHER_B)
    model = DilatedWholePlateTeacherB()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.5e-3, epochs=epochs, steps_per_epoch=math.ceil(len(x_tr) / bs), pct_start=0.15
    )
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            xb = r021_exp1.augment_wp(x_tr[idx], gen)
            ll, pl = model(xb)
            loss = 1.2 * F.cross_entropy(ll, L_tr_012[idx], label_smoothing=0.02) + sum(
                F.cross_entropy(pl[:, i], Y_tr_pad4[idx, i], label_smoothing=0.03) for i in range(4)
            )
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
# 3. Purely Analytic Geometric `0..9` Stroke Templates & Matched Spatial Renderers (`A`, `B`, `C`)
# ---------------------------------------------------------------------------
def build_analytic_digit_templates(H_t: int = 32, W_t: int = 20) -> torch.Tensor:
    """Pure mathematical coordinate definitions of digits `0..9` on `[-1, 1]^2` (`0` external fonts,
    `0` dataset templates, `0` reader feedback!). Returns `(10, H_t, W_t)` float32 in `[0, 1]`.
    """
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H_t), np.linspace(-1.0, 1.0, W_t), indexing="ij")
    sigma = 0.145

    def seg(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        dx, dy = x1 - x0, y1 - y0
        denom = max(dx * dx + dy * dy, 1e-8)
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)
        d2 = (xx - (x0 + t * dx)) ** 2 + (yy - (y0 + t * dy)) ** 2
        return np.exp(-d2 / (2.0 * sigma * sigma))

    def arc(cx: float, cy: float, rx: float, ry: float, a0_deg: float, a1_deg: float) -> np.ndarray:
        ang = np.linspace(math.radians(a0_deg), math.radians(a1_deg), 28)
        px = cx + rx * np.cos(ang)
        py = cy + ry * np.sin(ang)
        d2 = np.min((xx[..., None] - px[None, None, :]) ** 2 + (yy[..., None] - py[None, None, :]) ** 2, axis=-1)
        return np.exp(-d2 / (2.0 * sigma * sigma))

    def combine(parts: List[np.ndarray]) -> np.ndarray:
        return np.clip(np.max(np.stack(parts, axis=0), axis=0), 0.0, 1.0)

    templates = [
        # 0: smooth oval
        combine([arc(0.0, 0.0, 0.56, 0.78, 0.0, 360.0)]),
        # 1: vertical stem + top beak + base serif
        combine([seg(0.05, -0.78, 0.05, 0.78), seg(-0.32, -0.48, 0.05, -0.78), seg(-0.35, 0.78, 0.42, 0.78)]),
        # 2: upper hook + diagonal + base bar
        combine([arc(0.0, -0.38, 0.52, 0.40, 195.0, 395.0), seg(0.46, -0.15, -0.52, 0.76), seg(-0.52, 0.76, 0.54, 0.76)]),
        # 3: upper loop + lower loop
        combine([arc(-0.04, -0.40, 0.50, 0.38, -145.0, 95.0), arc(-0.02, 0.38, 0.54, 0.40, -95.0, 150.0)]),
        # 4: diagonal left + crossbar + right stem
        combine([seg(0.24, -0.78, -0.56, 0.24), seg(-0.56, 0.24, 0.56, 0.24), seg(0.24, -0.78, 0.24, 0.78)]),
        # 5: top bar + left drop + lower bowl
        combine([seg(-0.46, -0.76, 0.48, -0.76), seg(-0.46, -0.76, -0.46, -0.06), arc(-0.02, 0.34, 0.54, 0.44, -115.0, 145.0)]),
        # 6: sweeping left curve + closed lower loop
        combine([arc(0.04, 0.02, 0.56, 0.78, 115.0, 265.0), arc(0.02, 0.34, 0.52, 0.42, 0.0, 360.0)]),
        # 7: top bar + diagonal stem
        combine([seg(-0.54, -0.76, 0.54, -0.76), seg(0.54, -0.76, -0.16, 0.78)]),
        # 8: upper closed loop + lower closed loop
        combine([arc(0.0, -0.40, 0.48, 0.36, 0.0, 360.0), arc(0.0, 0.38, 0.54, 0.40, 0.0, 360.0)]),
        # 9: upper closed loop + right descending curve
        combine([arc(-0.02, -0.34, 0.52, 0.42, 0.0, 360.0), arc(-0.04, -0.02, 0.56, 0.78, -65.0, 85.0)]),
    ]
    return torch.from_numpy(np.stack(templates, axis=0).astype(np.float32))


def compute_affine_slot_geometry(
    theta4: torch.Tensor,
    q_len3: torch.Tensor,
    H: int,
    W: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Given receiver-predicted `theta4 = (cx, cy, wx, wy)` and `q_len3 = P(L=2,3,4)`,
    computes soft length-mixture slot windows `w_slot (B, 4, H, W)` and normalized slot-local
    coordinates `(u_local, v_local) in [-1, 1]` (`(B, 4, H, W)` each) with ZERO ground-truth leakage!
    """
    B = len(theta4)
    device = theta4.device
    cx, cy, wx, wy = theta4.unbind(1)
    ys = torch.linspace(0.0, 1.0, H, device=device).view(1, 1, H, 1)
    xs = torch.linspace(0.0, 1.0, W, device=device).view(1, 1, 1, W)

    # Mixture-weighted slot centers & half-widths across L in {2, 3, 4}
    # For a given L, slot j < L occupies `[cx - wx + 2*wx*j/L, cx - wx + 2*wx*(j+1)/L]`
    slot_cx = torch.zeros((B, 4), dtype=torch.float32, device=device)
    slot_hw = torch.zeros((B, 4), dtype=torch.float32, device=device)
    slot_active = torch.zeros((B, 4), dtype=torch.float32, device=device)

    for li, L in enumerate((2, 3, 4)):
        ql = q_len3[:, li]  # (B,)
        hw_L = (wx / float(L)).clamp_min(0.045)
        for j in range(L):
            c_j = cx - wx + (2.0 * j + 1.0) * hw_L
            slot_cx[:, j] += ql * c_j
            slot_hw[:, j] += ql * hw_L
            slot_active[:, j] += ql

    denom_act = slot_active.clamp_min(1e-4)
    slot_cx = slot_cx / denom_act
    slot_hw = (slot_hw / denom_act).clamp_min(0.045)

    u_loc = (xs - slot_cx.view(B, 4, 1, 1)) / (slot_hw.view(B, 4, 1, 1) * 0.92)
    v_loc = (ys - cy.view(B, 1, 1, 1)) / (wy.view(B, 1, 1, 1).clamp_min(0.10) * 0.95)

    # Smooth rectangular soft window `sigma_edge = 5.5` weighted by `slot_active`
    wx_mask = torch.sigmoid(5.5 * (1.05 - u_loc.abs()))
    wy_mask = torch.sigmoid(5.5 * (1.05 - v_loc.abs()))
    w_slot = wx_mask * wy_mask * slot_active.view(B, 4, 1, 1)
    u_exp = u_loc.clamp(-1.5, 1.5).expand(B, 4, H, W).contiguous()
    v_exp = v_loc.clamp(-1.5, 1.5).expand(B, 4, H, W).contiguous()
    return w_slot, u_exp, v_exp


class ConditionalWholePlateRenderer(nn.Module):
    """Unified exact-parameter-matched (`Delta_params == 0`) whole-plate renderer across 3 spatial modes:
      - `mode = "global"` (`A`): Parameter-free 16-ch global broadcast `[digit_mass_10, slot_active_4, x_glob, y_glob]`;
      - `mode = "spatial_noglyph"` (`B` — Stage-3 Deadliest Control): Parameter-free 16-ch affine slot broadcast
        `[sum_j w_j M_rx[j,0..9], w_0..3, u_avg, v_avg]` (`0` stroke templates!);
      - `mode = "glyph_canvas"` (`C`): Parameter-free 16-ch affine analytic glyph canvas
        `[sum_j w_j M_rx[j,0..9] G_d(u_j, v_j), w_0..3, u_avg, v_avg]`.
    All 3 modes feed the EXACT SAME `1x1 Conv + BatchNorm2d + SiLU` projection layers (`cond_proj16`, `cond_proj32`)
    and residual decoder backbone (`Delta_params === 0` across all 9 factorial renderers!).
    """

    def __init__(self, mode: str) -> None:
        super().__init__()
        assert mode in ("global", "spatial_noglyph", "glyph_canvas")
        self.mode = mode
        self.register_buffer("templates10", build_analytic_digit_templates(32, 20), persistent=False)

        self.fc_base = nn.Sequential(
            nn.Linear(24 + 44 + 3, 112 * 4 * 8),
            nn.GELU(),
        )
        self.b4x8 = r021_exp1.BlindRes2D(112)
        self.c8x16 = nn.Sequential(
            nn.Conv2d(112, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            r021_exp1.BlindRes2D(64),
        )
        self.cond_proj16 = nn.Sequential(
            nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.c16x32_in = nn.Sequential(
            nn.Conv2d(64 + 16, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(),
            r021_exp1.BlindRes2D(40),
        )
        self.cond_proj32 = nn.Sequential(
            nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.c32x64_out = nn.Sequential(
            nn.Conv2d(40 + 16, 28, 3, padding=1, bias=False),
            nn.BatchNorm2d(28),
            nn.SiLU(),
            nn.Conv2d(28, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def _build_spatial_cond(self, M_rx: torch.Tensor, q_len3: torch.Tensor, theta4: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B = len(M_rx)
        device = M_rx.device
        proj_layer = self.cond_proj16 if H == 16 else self.cond_proj32

        if self.mode == "global":
            dig10 = (M_rx[:, :, :10].sum(dim=1) * 0.25).view(B, 10, 1, 1).expand(B, 10, H, W)
            act4 = (1.0 - M_rx[:, :, 10]).view(B, 4, 1, 1).expand(B, 4, H, W)
            xs = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
            ys = torch.linspace(-1.0, 1.0, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
            raw16 = torch.cat([dig10, act4, xs, ys], dim=1)
            return proj_layer(raw16)

        w_slot, u_loc, v_loc = compute_affine_slot_geometry(theta4, q_len3, H, W)
        u_avg = (w_slot * u_loc).sum(dim=1, keepdim=True)
        v_avg = (w_slot * v_loc).sum(dim=1, keepdim=True)

        if self.mode == "spatial_noglyph":
            # Broadcast constant digit posterior planes over soft slot support (`0` stroke shape!)
            dig10_spatial = torch.einsum("bjhw,bjd->bdhw", w_slot, M_rx[:, :, :10])
            raw16 = torch.cat([dig10_spatial, w_slot, u_avg, v_avg], dim=1)
            return proj_layer(raw16)

        # `mode == "glyph_canvas"`: replace constant `1` in channels `0..9` with analytic templates `G_d(u_j, v_j)`!
        grid = torch.stack([u_loc.reshape(B * 4, H, W), v_loc.reshape(B * 4, H, W)], dim=-1)
        tmpl_rep = self.templates10.unsqueeze(0).expand(B * 4, 10, 32, 20)
        sampled10 = F.grid_sample(tmpl_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(B, 4, 10, H, W)
        dig10_glyph = (w_slot.unsqueeze(2) * M_rx[:, :, :10].view(B, 4, 10, 1, 1) * sampled10).sum(dim=1)
        raw16 = torch.cat([dig10_glyph, w_slot, u_avg, v_avg], dim=1)
        return proj_layer(raw16)

    def forward(self, z24: torch.Tensor, M_rx: torch.Tensor, q_len3: torch.Tensor, theta4: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z24, M_rx.flatten(1), q_len3], dim=1)
        h = self.b4x8(self.fc_base(inp).view(len(z24), 112, 4, 8))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)  # 8 x 16
        h = self.c8x16(h)
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)  # 16 x 32
        c16 = self._build_spatial_cond(M_rx, q_len3, theta4, 16, 32)
        h = self.c16x32_in(torch.cat([h, c16], dim=1))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)  # 32 x 64
        c32 = self._build_spatial_cond(M_rx, q_len3, theta4, 32, 64)
        return self.c32x64_out(torch.cat([h, c32], dim=1))


def multiscale_pixel_and_edge_loss(x_hat: torch.Tensor, x_gt: torch.Tensor, fg_mask: torch.Tensor) -> torch.Tensor:
    weight = 1.0 + 1.5 * fg_mask
    l_pix = (weight * (x_hat - x_gt).abs()).mean() + 0.5 * (weight * (x_hat - x_gt).square()).mean()
    l_low8 = F.l1_loss(F.avg_pool2d(x_hat, 4), F.avg_pool2d(x_gt, 4))
    l_low16 = F.l1_loss(F.avg_pool2d(x_hat, 2), F.avg_pool2d(x_gt, 2))
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=x_hat.dtype, device=x_hat.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 8.0
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=x_hat.dtype, device=x_hat.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 8.0
    xh_p = F.pad(x_hat, (1, 1, 1, 1), mode="replicate")
    xg_p = F.pad(x_gt, (1, 1, 1, 1), mode="replicate")
    dx_h, dy_h = F.conv2d(xh_p, kx, groups=3), F.conv2d(xh_p, ky, groups=3)
    dx_g, dy_g = F.conv2d(xg_p, kx, groups=3), F.conv2d(xg_p, ky, groups=3)
    l_edge = F.l1_loss(dx_h, dx_g) + F.l1_loss(dy_h, dy_g)
    return l_pix + 0.35 * (l_low8 + l_low16) + 0.45 * l_edge


def train_conditional_renderer(
    mode: str,
    teacher_model: nn.Module | None,
    x_tr: torch.Tensor,
    fg_tr: torch.Tensor,
    z_tr_clean: torch.Tensor,
    M_tr_oof: torch.Tensor,
    q_len_tr_oof: torch.Tensor,
    L_tr_012: torch.Tensor,
    Y_tr_pad4: torch.Tensor,
    layout_net: RxLayoutPredictor,
    seed: int,
    epochs: int = 36,
    lambda_ce: float = 0.15,
) -> ConditionalWholePlateRenderer:
    """Trains renderer STRICTLY on `dev_train` using clean + simulated noisy `z_rx` and cross-fitted
    OOF/true posteriors (`0` touch of `dev_cal`, `dev_eval`, or `IsolatedSepPyramidWholePlateReader`!).
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = ConditionalWholePlateRenderer(mode=mode)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    # Prebuild one-hot true marginals on `dev_train` to mix with OOF posteriors during training
    M_true = F.one_hot(Y_tr_pad4, num_classes=11).float()
    q_len_true = F.one_hot(L_tr_012, num_classes=3).float()

    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.8e-3, epochs=epochs, steps_per_epoch=math.ceil(len(x_tr) / bs), pct_start=0.12
    )

    step_i = 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            step_i += 1
            opt.zero_grad(set_to_none=True)
            zb = z_tr_clean[idx]
            sig = torch.rand((len(idx), 1), generator=gen) * 0.95
            zn = F.normalize(zb + torch.randn(zb.shape, generator=gen) * sig, dim=1) * math.sqrt(24.0)

            # Mix clean true posterior (65%) and noisy OOF posterior (35%) so renderer learns faithful writing
            use_oof = (torch.rand((len(idx), 1, 1), generator=gen) < 0.35).float()
            M_in = (1.0 - use_oof) * M_true[idx] + use_oof * M_tr_oof[idx]
            ql_in = (1.0 - use_oof.squeeze(-1)) * q_len_true[idx] + use_oof.squeeze(-1) * q_len_tr_oof[idx]
            with torch.no_grad():
                th_in = layout_net(zn, ql_in)

            xh = model(zn, M_in, ql_in, th_in)
            loss = multiscale_pixel_and_edge_loss(xh, x_tr[idx], fg_tr[idx])
            if teacher_model is not None:
                ll_t, pl_t = teacher_model(xh)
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
# 4. Gaussian Low-Pass Filter (`sigma = 0.75 px`), Scoring & Exact Conditional Decomposition
# ---------------------------------------------------------------------------
def apply_gaussian_lowpass_u8(rgb_u8: np.ndarray, sigma_px: float = 0.75) -> np.ndarray:
    coords = torch.arange(-2, 3, dtype=torch.float32)
    k1 = torch.exp(-(coords ** 2) / (2.0 * sigma_px * sigma_px))
    k1 /= k1.sum()
    k2 = torch.outer(k1, k1).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
    x = torch.from_numpy(rgb_u8).permute(0, 3, 1, 2).float() / 255.0
    outs = []
    with torch.inference_mode():
        for xb in x.split(256):
            xp = F.pad(xb, (2, 2, 2, 2), mode="reflect")
            ylp = F.conv2d(xp, k2, groups=3).clamp(0.0, 1.0)
            outs.append((ylp.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8))
    return np.concatenate(outs, axis=0)


@torch.inference_mode()
def evaluate_dev_teacher_on_u8(teacher: nn.Module, rgb_u8: np.ndarray) -> List[Tuple[int, ...]]:
    x = torch.from_numpy(rgb_u8).permute(0, 3, 1, 2).float() / 255.0
    preds: List[Tuple[int, ...]] = []
    for xb in x.split(256):
        ll, pl = teacher(xb)
        L_hat = (ll.argmax(dim=1) + 2).numpy()
        d_hat = pl[:, :, :10].argmax(dim=2).numpy()
        for m in range(len(xb)):
            preds.append(tuple(int(d_hat[m, k]) for k in range(int(L_hat[m]))))
    return preds


def compute_psnr_and_fg_psnr(rgb_u8: np.ndarray, gt_u8: np.ndarray, fg_mask_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    diff2 = (rgb_u8.astype(np.float64) / 255.0 - gt_u8.astype(np.float64) / 255.0) ** 2
    mse_all = np.mean(diff2, axis=(1, 2, 3))
    psnr_all = -10.0 * np.log10(np.clip(mse_all, 1e-12, None))
    w_fg = fg_mask_np[:, :, :, 0]  # (N, 32, 64)
    mse_fg = np.sum(np.mean(diff2, axis=3) * w_fg, axis=(1, 2)) / np.clip(np.sum(w_fg, axis=(1, 2)), 1e-8, None)
    psnr_fg = -10.0 * np.log10(np.clip(mse_fg, 1e-12, None))
    return psnr_all, psnr_fg


def compute_exact_writing_decomposition(
    true_strings: List[Tuple[int, ...]],
    decoded_strings: List[Tuple[int, ...]],
    read_strings: List[Tuple[int, ...]],
) -> Dict[str, np.ndarray]:
    """Computes per-plate vectors verifying the exact identity on BOTH whole-plate and slot levels:
        `1{R == T} == 1{D == T} * 1{R == D} + 1{D != T} * 1{R == T}`!
    """
    M = len(true_strings)
    d_eq_t = np.zeros(M, dtype=np.float64)
    d_ne_t = np.zeros(M, dtype=np.float64)
    r_eq_t = np.zeros(M, dtype=np.float64)
    r_eq_d_and_dt = np.zeros(M, dtype=np.float64)
    r_eq_d_and_dnet = np.zeros(M, dtype=np.float64)
    r_eq_t_and_dnet = np.zeros(M, dtype=np.float64)

    slot_den = np.zeros(M, dtype=np.float64)
    slot_dt = np.zeros(M, dtype=np.float64)
    slot_dnet = np.zeros(M, dtype=np.float64)
    slot_rt = np.zeros(M, dtype=np.float64)
    slot_rd_dt = np.zeros(M, dtype=np.float64)
    slot_rd_dnet = np.zeros(M, dtype=np.float64)
    slot_rt_dnet = np.zeros(M, dtype=np.float64)

    for m in range(M):
        st, sd, sr = true_strings[m], decoded_strings[m], read_strings[m]
        is_dt = float(sd == st)
        is_rt = float(sr == st)
        is_rd = float(sr == sd)
        d_eq_t[m] = is_dt
        d_ne_t[m] = 1.0 - is_dt
        r_eq_t[m] = is_rt
        r_eq_d_and_dt[m] = is_dt * is_rd
        r_eq_d_and_dnet[m] = (1.0 - is_dt) * is_rd
        r_eq_t_and_dnet[m] = (1.0 - is_dt) * is_rt

        Lt = len(st)
        slot_den[m] = float(Lt)
        for k in range(Lt):
            tk = st[k]
            dk = sd[k] if k < len(sd) else -1
            rk = sr[k] if k < len(sr) else -2
            sdt = float(dk == tk)
            srt = float(rk == tk)
            srd = float(dk >= 0 and rk == dk)
            slot_dt[m] += sdt
            slot_dnet[m] += 1.0 - sdt
            slot_rt[m] += srt
            slot_rd_dt[m] += sdt * srd
            slot_rd_dnet[m] += (1.0 - sdt) * srd
            slot_rt_dnet[m] += (1.0 - sdt) * srt

    # Exact sample-by-sample algebraic identity assertions!
    assert float(np.max(np.abs(r_eq_t - (r_eq_d_and_dt + r_eq_t_and_dnet)))) < 1e-12
    assert float(np.max(np.abs(slot_rt - (slot_rd_dt + slot_rt_dnet)))) < 1e-12
    return {
        "d_eq_t": d_eq_t,
        "d_ne_t": d_ne_t,
        "r_eq_t": r_eq_t,
        "r_eq_d_and_dt": r_eq_d_and_dt,
        "r_eq_d_and_dnet": r_eq_d_and_dnet,
        "r_eq_t_and_dnet": r_eq_t_and_dnet,
        "slot_den": slot_den,
        "slot_dt": slot_dt,
        "slot_dnet": slot_dnet,
        "slot_rt": slot_rt,
        "slot_rd_dt": slot_rd_dt,
        "slot_rd_dnet": slot_rd_dnet,
        "slot_rt_dnet": slot_rt_dnet,
    }


def boot_conditional_diff_ci(
    num_a: np.ndarray,
    num_b: np.ndarray,
    den: np.ndarray,
    w_boot: np.ndarray,
) -> Tuple[float, float, float]:
    tot_den = float(np.sum(den))
    est = 100.0 * float(np.sum(num_a - num_b)) / max(tot_den, 1.0)
    b_den = np.maximum(w_boot @ den, 1.0)
    b_diff = 100.0 * (w_boot @ (num_a - num_b)) / b_den
    lo, hi = np.quantile(b_diff, [0.025, 0.975])
    return est, float(lo), float(hi)


def main() -> None:
    t0 = time.time()
    fw_start = r021_exp1.verify_holdout_firewall()
    assert r021_exp1.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    iso_cert_p = WORKTREE / "rounds" / "R022" / "results" / "isolated_eval_blind_reader_cert.json"
    if not iso_cert_p.exists():
        raise FileNotFoundError(f"Missing R022 pre-frozen isolated blind reader cert: {iso_cert_p}")
    # STRICT PHASE-A ZERO-EVAL-ACCESS FIREWALL: Do NOT deserialize `iso_cert_p` or load `dev_eval` before Phase B!
    print("[R023-EXP1 Preflight] Verified existence of pre-frozen R022 isolated blind reader certificate (0 bytes deserialized in Phase A).", flush=True)

    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = ROUND_DIR / "exp1_spatial_glyph_canvas_and_teacher_shortcut" / "results"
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

    # Step 1: Genuine 5-Fold Plate-Grouped OOF on `dev_train`
    print("[R023-EXP1 Phase A] Fitting genuine 5-fold plate-grouped OOF sequence heads + fold grammars...", flush=True)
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
    q_len_tr_oof_np = oof_q_tr @ decoders.I_len3

    gf16_mul = r021_codes.build_gf16_mul_table()
    static_maps = {
        "W4b": (16, np.array([int(r021_codes.hash_w4b_gf16(s, gf16_mul)) for s in vocab.strings], dtype=np.int32)),
        "C3":  (256, np.array([int(r022_codes.hash_c3_double_gf16_mds_256(s, gf16_mul)) for s in vocab.strings], dtype=np.int32)),
    }
    T_oof_dict = oof_trans.project_static_maps(static_maps)
    (out_dir / "oof_fold_receipts.json").write_text(
        json.dumps({
            "round": "R023",
            "experiment_id": "R023-EXP1",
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

    # Step 2: Train Frozen Frontend (`T_A`, `Codec24`, `Score24` in exact R022 RNG sequence!), Heterogeneous `T_B`, and Self-Supervised `RxLayoutPredictor`
    print("[R023-EXP1 Phase A] Training frozen R022 frontend (T_A, Codec24, Score24), heterogeneous T_B & self-supervised RxLayoutPredictor...", flush=True)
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
    teacher_b = train_wholeplate_teacher_b(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)

    theta_gt_tr, fg_tr_t = extract_self_supervised_ink_moments(x_tr_t)
    theta_gt_ca, fg_ca_t = extract_self_supervised_ink_moments(x_ca_t)
    M_tr_oof_t = torch.from_numpy(M_tr_oof_np.astype(np.float32))
    q_len_tr_oof_t = torch.from_numpy(q_len_tr_oof_np.astype(np.float32))
    layout_net = train_rx_layout_predictor(z_tr_t, q_len_tr_oof_t, theta_gt_tr, seed=SEED_LAYOUT)

    # Step 3: Train the Complete `3 x 3` Matched-Capacity Renderer Factorial (`A, B, C` x `ZeroCE, TeacherA, TeacherB`)
    print("[R023-EXP1 Phase A] Training all 9 matched-capacity 3x3 renderers strictly on dev_train...", flush=True)
    renderer_specs = [
        ("A0_GlobalCond_ZeroCE", "global", None, "ZeroCE", SEED_RENDER_BASE + 1),
        ("A1_TA_GlobalCond_TeacherA", "global", teacher_a, "TeacherA", SEED_RENDER_BASE + 2),
        ("A1_TB_GlobalCond_TeacherB", "global", teacher_b, "TeacherB", SEED_RENDER_BASE + 3),
        ("B0_SpatialNoGlyph_ZeroCE", "spatial_noglyph", None, "ZeroCE", SEED_RENDER_BASE + 4),
        ("B1_TA_SpatialNoGlyph_TeacherA", "spatial_noglyph", teacher_a, "TeacherA", SEED_RENDER_BASE + 5),
        ("B1_TB_SpatialNoGlyph_TeacherB", "spatial_noglyph", teacher_b, "TeacherB", SEED_RENDER_BASE + 6),
        ("C0_CanonicalGlyph_ZeroCE", "glyph_canvas", None, "ZeroCE", SEED_RENDER_BASE + 7),
        ("C1_TA_CanonicalGlyph_TeacherA", "glyph_canvas", teacher_a, "TeacherA", SEED_RENDER_BASE + 8),
        ("C1_TB_CanonicalGlyph_TeacherB", "glyph_canvas", teacher_b, "TeacherB", SEED_RENDER_BASE + 9),
    ]
    renderers: Dict[str, ConditionalWholePlateRenderer] = {}
    param_counts: Dict[str, int] = {"Legacy_R022_Dec24": sum(p.numel() for p in legacy_dec24.parameters())}
    for r_name, r_mode, t_mod, _sup_lbl, r_seed in renderer_specs:
        t_r0 = time.time()
        rm = train_conditional_renderer(
            r_mode, t_mod, x_tr_t, fg_tr_t, z_tr_t, M_tr_oof_t, q_len_tr_oof_t, L_tr_012, Y_tr_pad4, layout_net, r_seed, epochs=36
        )
        renderers[r_name] = rm
        param_counts[r_name] = sum(p.numel() for p in rm.parameters())
        print(f"  [Trained {r_name}] params={param_counts[r_name]:,} elapsed={time.time() - t_r0:.1f}s", flush=True)

    # Assert exact zero-parameter-difference (`Delta_params === 0`) across all 9 factorial renderers (`A, B, C`)!
    unique_factorial_params = {param_counts[s[0]] for s in renderer_specs}
    assert len(unique_factorial_params) == 1, f"Parameter mismatch across A/B/C: {param_counts}"

    # Step 4: Load Pre-Locked R022 `dev_cal` Frontend Hyperparameters Directly (`0` Frontend Recalibration!)
    # & Select Representative Renderer on `dev_cal`!
    r022_lock_path = R022_EXP1_DIR / "results" / "dev_cal_selection_lock.json"
    r022_lock = json.loads(r022_lock_path.read_text(encoding="utf-8"))
    assert r022_lock.get("locked_before_dev_eval_touch") is True
    r022_locked_arms = r022_lock["locked_arm_hyperparameters"]

    _, cb_8_16 = r021_codes.build_ext_hamming_8_4_all16()
    _, cb_16_256 = r021_codes.build_nordstrom_robinson_16_256()

    op_Specs = [
        ("B24_C3_16p8", 24, "C3", "C3_ControlNR16_DoubleGF16_MDS_16D", 16, cb_16_256),
        ("B16_W4b_8p8", 16, "W4b", "W4b_GF16_Coset_8D", 8, cb_8_16),
    ]

    locked_comm_frontends: Dict[str, Dict[str, object]] = {}
    cal_frontend_states: Dict[str, Dict[str, object]] = {}

    for op_tag, b_plate, mkey, r022_arm_name, d_prot, cb_pm1 in op_Specs:
        prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_plate, d_prot)
        d_vis = len(vis_coords)
        M_st, str_map = static_maps[mkey]
        T_mat = T_oof_dict[mkey]

        for ch_name, is_fb, ch_off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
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
            cal_frontend_states[full_op_key] = {
                "pca_p": pca_p,
                "cal_v": cal_v,
                "z_den_ca": z_den_ca,
                "M_ca": M_ca,
                "q_len_ca": q_len_ca,
                "dec_strings_ca": [vocab.strings[int(i)] for i in dec_idx_ca.tolist()],
            }

    # Select single primary glyph-canvas representative vs spatial-broadcast control on `dev_cal`
    # using ONLY `PSNR` non-inferiority (`>= A1_TA - 0.35 dB`) + cross-teacher EM (`0` isolated blind reader touch!)
    fg_ca_np = fg_ca_t.permute(0, 2, 3, 1).numpy()
    cal_renderer_scores: Dict[str, Dict[str, float]] = {}

    @torch.inference_mode()
    def render_u8_batch(arm_key: str, z_np: np.ndarray, M_np: np.ndarray, ql_np: np.ndarray) -> np.ndarray:
        zt = torch.from_numpy(z_np.astype(np.float32))
        if arm_key == "Legacy_R022_Dec24":
            rgb = legacy_dec24(zt).clamp(0.0, 1.0)
        else:
            Mt = torch.from_numpy(M_np.astype(np.float32))
            qlt = torch.from_numpy(ql_np.astype(np.float32))
            tht = layout_net(zt, qlt)
            rgb = renderers[arm_key](zt, Mt, qlt, tht).clamp(0.0, 1.0)
        return (rgb.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)

    for arm_key in ["Legacy_R022_Dec24", *[s[0] for s in renderer_specs]]:
        psnrs_c, cross_ems_c = [], []
        for ch_n in ("C0_AWGN", "C1_Fading_BurstErasure"):
            st_c = cal_frontend_states[f"B24_C3_16p8__{ch_n}"]
            u8_c = render_u8_batch(arm_key, st_c["z_den_ca"], st_c["M_ca"], st_c["q_len_ca"])  # type: ignore[arg-type]
            ps_all, _ = compute_psnr_and_fg_psnr(u8_c, ca_pool["wholeplate_rgb32x64"], fg_ca_np)
            # Cross-teacher evaluation: `TB`-trained arms scored by uncoupled `TA`; all others scored by uncoupled `TB`!
            cross_t = teacher_a if "_TB_" in arm_key else teacher_b
            pr_c = evaluate_dev_teacher_on_u8(cross_t, u8_c)
            psnrs_c.append(float(np.mean(ps_all)))
            cross_ems_c.append(100.0 * float(np.mean([pr_c[m] == ca_true_strings[m] for m in range(len(ca_true_strings))])))
        cal_renderer_scores[arm_key] = {
            "mean_b24_psnr_db": 0.5 * sum(psnrs_c),
            "mean_b24_cross_dev_teacher_em_pct": 0.5 * sum(cross_ems_c),
        }

    ref_a1_psnr_cal = cal_renderer_scores["A1_TA_GlobalCond_TeacherA"]["mean_b24_psnr_db"]
    glyph_candidates = ["C0_CanonicalGlyph_ZeroCE", "C1_TA_CanonicalGlyph_TeacherA"]
    eligible_glyph = [
        k for k in glyph_candidates
        if cal_renderer_scores[k]["mean_b24_psnr_db"] >= ref_a1_psnr_cal - 0.35
    ] or glyph_candidates
    selected_glyph_rep = max(eligible_glyph, key=lambda k: cal_renderer_scores[k]["mean_b24_cross_dev_teacher_em_pct"])
    matched_noglyph_ctrl = "B1_TA_SpatialNoGlyph_TeacherA" if "1_TA" in selected_glyph_rep else "B0_SpatialNoGlyph_ZeroCE"

    cal_lock_payload = {
        "round": "R023",
        "experiment_id": "R023-EXP1",
        "locked_before_dev_eval_touch": True,
        "isolated_blind_reader_touched_during_calibration": False,
        "renderer_parameter_counts": param_counts,
        "locked_comm_frontends": {k: {kk: vv for kk, vv in v.items()} for k, v in locked_comm_frontends.items()},
        "dev_cal_b24_renderer_scores": cal_renderer_scores,
        "selected_glyph_representative_on_dev_cal": selected_glyph_rep,
        "matched_spatial_noglyph_control": matched_noglyph_ctrl,
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(json.dumps(cal_lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R023-EXP1 PHASE A LOCKED & PERSISTED BEFORE DEV_EVAL TOUCH] "
        f"selected_glyph={selected_glyph_rep} vs matched_ctrl={matched_noglyph_ctrl}",
        flush=True,
    )

    # =========================================================================
    # PHASE B (`dev_eval` & Blind-Reader Certificate Loaded FOR THE FIRST TIME!)
    # =========================================================================
    iso_cert = json.loads(iso_cert_p.read_text(encoding="utf-8"))
    ev_pool = r021_exp1.load_wp_pool("dev_eval")
    true_idx_ev = pool_true_idx(ev_pool)
    ev_true_strings = [vocab.strings[int(i)] for i in true_idx_ev.tolist()]
    x_ev_t = torch.from_numpy(ev_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    theta_clean_ev_t, fg_ev_t = extract_self_supervised_ink_moments(x_ev_t)
    theta_clean_ev_np = theta_clean_ev_t.numpy()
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

    # Build the 5 frozen evaluation communication operating points
    eval_operating_points: Dict[str, Dict[str, object]] = {
        "Stage2_Noiseless_24D": {
            "z_den_ev": z_ev,
            "M_ev": (ptx_ev @ decoders.I_pad4).reshape(len(z_ev), 4, 11),
            "q_len_ev": ptx_ev @ decoders.I_len3,
            "dec_strings_ev": [vocab.strings[int(i)] for i in src_map_idx_ev.tolist()],
            "max_plate_energy_err": float(np.max(np.abs(np.sum(z_ev ** 2, axis=1) - 24.0))),
        }
    }

    for op_tag, b_plate, mkey, _r022_arm_name, d_prot, cb_pm1 in op_Specs:
        prot_coords, vis_coords = r021_exp1.physical_placement_coords(b_plate, d_prot)
        d_vis = len(vis_coords)
        M_st, str_map = static_maps[mkey]
        T_mat = T_oof_dict[mkey]

        for ch_name, is_fb, ch_off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
            full_op_key = f"{op_tag}__{ch_name}"
            lcfg = locked_comm_frontends[full_op_key]
            cst = cal_frontend_states[full_op_key]
            ch_ev = r021_exp1.simulate_plate_channel(len(z_ev), b_plate, is_fb, SEED_MAIN + b_plate * 10 + ch_off + 2)

            ep = float(lcfg["E_prot"])  # type: ignore[arg-type]
            ev_rem = float(lcfg["E_vis"])  # type: ignore[arg-type]
            pca_p = cst["pca_p"]  # type: ignore[assignment]
            cal_v = cst["cal_v"]  # type: ignore[assignment]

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
            e_err = float(np.max(np.abs(np.sum(x_tx ** 2, axis=1) - float(b_plate))))
            assert e_err < 1e-11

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

            q_len_ev = probs_ev @ decoders.I_len3
            M_ev = (probs_ev @ decoders.I_pad4).reshape(len(z_ev), 4, 11)
            cond47_ev = r021_exp1.string_posteriors_to_cond47(probs_ev, vocab)
            z_den_ev = r021_exp1.sample_score24(score24, zm_ev, np.ones((len(z_ev), 24)), sige_ev, cond47_ev, 1.0, zm_ev)
            eval_operating_points[full_op_key] = {
                "z_den_ev": z_den_ev,
                "M_ev": M_ev,
                "q_len_ev": q_len_ev,
                "dec_strings_ev": [vocab.strings[int(i)] for i in dec_idx_ev.tolist()],
                "max_plate_energy_err": e_err,
            }

    all_arm_keys = ["Legacy_R022_Dec24", *[s[0] for s in renderer_specs]]
    recon_to_save: Dict[str, np.ndarray] = {}
    u8_by_op_arm: Dict[Tuple[str, str], np.ndarray] = {}

    for op_k, op_d in eval_operating_points.items():
        for arm_k in all_arm_keys:
            rk = f"{op_k}__{arm_k}"
            u8_img = render_u8_batch(arm_k, op_d["z_den_ev"], op_d["M_ev"], op_d["q_len_ev"])  # type: ignore[arg-type]
            recon_to_save[rk] = u8_img
            u8_by_op_arm[(op_k, arm_k)] = u8_img

    # Add Mild Gaussian Low-Pass (`sigma = 0.75 px`) Frequency-Specificity Intervention on `B24_C3_16p8__C0_AWGN` + clean images!
    lp_op_key = "B24_C3_16p8__C0_AWGN"
    clean_lp_u8 = apply_gaussian_lowpass_u8(ev_pool["wholeplate_rgb32x64"], sigma_px=0.75)
    recon_to_save["CLEAN_DEV_EVAL_LOWPASS_0P75"] = clean_lp_u8
    lp_u8_by_arm: Dict[str, np.ndarray] = {}
    for arm_k in all_arm_keys:
        lp_img = apply_gaussian_lowpass_u8(u8_by_op_arm[(lp_op_key, arm_k)], sigma_px=0.75)
        recon_to_save[f"LOWPASS0P75__{lp_op_key}__{arm_k}"] = lp_img
        lp_u8_by_arm[arm_k] = lp_img

    # Add Single-Digit Counterfactual Slot-1 Flip Intervention on `B24_C3_16p8__C0_AWGN`!
    b24_c0_st = eval_operating_points[lp_op_key]
    M_cf = b24_c0_st["M_ev"].copy()  # type: ignore[union-attr]
    orig_slot1_dig = M_cf[:, 1, :10].argmax(axis=1)
    target_slot1_dig = (orig_slot1_dig + 5) % 10
    M_cf[:, 1, :] = 0.0
    M_cf[np.arange(len(M_cf)), 1, target_slot1_dig] = 1.0
    cf_u8_by_arm: Dict[str, np.ndarray] = {}
    for arm_k in ("A1_TA_GlobalCond_TeacherA", "B1_TA_SpatialNoGlyph_TeacherA", "C0_CanonicalGlyph_ZeroCE", "C1_TA_CanonicalGlyph_TeacherA"):
        cf_img = render_u8_batch(arm_k, b24_c0_st["z_den_ev"], M_cf, b24_c0_st["q_len_ev"])  # type: ignore[arg-type]
        recon_to_save[f"CF_SLOT1_FLIP__{arm_k}"] = cf_img
        cf_u8_by_arm[arm_k] = cf_img

    # Add C1 Layout-vs-Posterior Attribution Diagnostics on `B24_C3_16p8__C1_Fading_BurstErasure`!
    c1_diag_op_key = "B24_C3_16p8__C1_Fading_BurstErasure"
    b24_c1_st = eval_operating_points[c1_diag_op_key]
    layout_and_posterior_diag_by_op: Dict[str, Dict[str, float]] = {}
    with torch.inference_mode():
        for op_k_d, op_d_d in eval_operating_points.items():
            zt_d = torch.from_numpy(op_d_d["z_den_ev"].astype(np.float32))  # type: ignore[union-attr]
            qlt_d = torch.from_numpy(op_d_d["q_len_ev"].astype(np.float32))  # type: ignore[union-attr]
            tht_d = layout_net(zt_d, qlt_d).numpy()
            M_d = np.clip(op_d_d["M_ev"], 1e-12, 1.0)  # type: ignore[arg-type]
            ent_slot = -np.sum(M_d * np.log(M_d), axis=2)
            layout_and_posterior_diag_by_op[op_k_d] = {
                "mean_layout_theta_l1_vs_clean": float(np.mean(np.abs(tht_d - theta_clean_ev_np))),
                "mean_layout_cx_wx_l1_vs_clean": float(np.mean(np.abs(tht_d[:, [0, 2]] - theta_clean_ev_np[:, [0, 2]]))),
                "mean_slot_posterior_entropy_nats": float(np.mean(ent_slot)),
                "mean_slot_top1_posterior_prob": float(np.mean(np.max(M_d, axis=2))),
            }

        # Diagnostic 1 (`DIAG_CLEAN_THETA_ONLY`): replace ONLY `theta_hat` with clean self-supervised `theta_clean_ev_t`
        zt_c1 = torch.from_numpy(b24_c1_st["z_den_ev"].astype(np.float32))  # type: ignore[union-attr]
        Mt_c1 = torch.from_numpy(b24_c1_st["M_ev"].astype(np.float32))  # type: ignore[union-attr]
        qlt_c1 = torch.from_numpy(b24_c1_st["q_len_ev"].astype(np.float32))  # type: ignore[union-attr]
        tht_c1_pred = layout_net(zt_c1, qlt_c1)
        rgb_clean_th = renderers[selected_glyph_rep](zt_c1, Mt_c1, qlt_c1, theta_clean_ev_t).clamp(0.0, 1.0)
        recon_to_save[f"DIAG_CLEAN_THETA_ONLY__{c1_diag_op_key}__{selected_glyph_rep}"] = (
            rgb_clean_th.permute(0, 2, 3, 1).numpy() * 255.0
        ).round().astype(np.uint8)

        # Diagnostic 2 (`DIAG_SHARP_MBR_POST_ONLY`, 100% receiver-observable!): keep `theta_hat`, sharpen `M_rx, q_len` to decoded MBR string `D`
        dec_c1_strs: List[Tuple[int, ...]] = b24_c1_st["dec_strings_ev"]  # type: ignore[assignment]
        M_sharp_c1 = np.zeros((len(dec_c1_strs), 4, 11), dtype=np.float32)
        ql_sharp_c1 = np.zeros((len(dec_c1_strs), 3), dtype=np.float32)
        for m_i, ds in enumerate(dec_c1_strs):
            ql_sharp_c1[m_i, len(ds) - 2] = 1.0
            for j_i in range(4):
                M_sharp_c1[m_i, j_i, ds[j_i] if j_i < len(ds) else 10] = 1.0
        rgb_sharp_m = renderers[selected_glyph_rep](
            zt_c1, torch.from_numpy(M_sharp_c1), torch.from_numpy(ql_sharp_c1), tht_c1_pred
        ).clamp(0.0, 1.0)
        recon_to_save[f"DIAG_SHARP_MBR_POST_ONLY__{c1_diag_op_key}__{selected_glyph_rep}"] = (
            rgb_sharp_m.permute(0, 2, 3, 1).numpy() * 255.0
        ).round().astype(np.uint8)

    # Seal `reconstructed_rgb_dev_eval.npz` as `0o400` and invoke separate OS process for `isolated_eval_blind_reader.py`!
    recon_npz_path = RAW_OUT_DIR / "reconstructed_rgb_dev_eval.npz"
    iso_scores_path = RAW_OUT_DIR / "isolated_blind_scores_dev_eval.json"
    if recon_npz_path.exists():
        os.chmod(recon_npz_path, 0o600)
        recon_npz_path.unlink()
    np.savez_compressed(recon_npz_path, **recon_to_save)
    os.chmod(recon_npz_path, 0o400)
    assert stat.S_IMODE(recon_npz_path.stat().st_mode) == 0o400
    print(f"[R023-EXP1 Phase B] Saved & sealed 0o400 {len(recon_to_save)} reconstruction sets -> launching isolated blind reader subprocess...", flush=True)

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
        strs = iso_scores["keys"][rk]["plate_pred_strings"]
        return [tuple(int(ch) for ch in s) for s in strs]

    w_boot = r021_exp1.build_plate_bootstrap_weights(len(ev_true_strings), n_boot=10000)
    all_rows: List[Dict[str, object]] = []
    summary_ops: Dict[str, Dict[str, object]] = {}
    plate_ledger_files: List[str] = []

    for op_k, op_d in eval_operating_points.items():
        dec_strs: List[Tuple[int, ...]] = op_d["dec_strings_ev"]  # type: ignore[assignment]
        op_arms_dict: Dict[str, Dict[str, object]] = {}
        op_vecs: Dict[str, Dict[str, np.ndarray]] = {}

        for arm_k in all_arm_keys:
            rk = f"{op_k}__{arm_k}"
            u8_img = u8_by_op_arm[(op_k, arm_k)]
            iso_strs = parse_iso_strings(rk)
            ta_strs = evaluate_dev_teacher_on_u8(teacher_a, u8_img)
            tb_strs = evaluate_dev_teacher_on_u8(teacher_b, u8_img)

            dec_iso = compute_exact_writing_decomposition(ev_true_strings, dec_strs, iso_strs)
            dec_ta = compute_exact_writing_decomposition(ev_true_strings, dec_strs, ta_strs)
            dec_tb = compute_exact_writing_decomposition(ev_true_strings, dec_strs, tb_strs)
            ps_all, ps_fg = compute_psnr_and_fg_psnr(u8_img, ev_pool["wholeplate_rgb32x64"], fg_ev_np)
            isc = iso_scores["keys"][rk]
            iso_hal = np.array(isc["plate_halluc85"], dtype=np.float64)
            iso_cok = np.array(isc["plate_conf_ok85"], dtype=np.float64)

            op_vecs[arm_k] = {**dec_iso, "ta_rt": dec_ta["r_eq_t"], "tb_rt": dec_tb["r_eq_t"], "ta_slot_rt": dec_ta["slot_rt"], "tb_slot_rt": dec_tb["slot_rt"], "psnr": ps_all, "psnr_fg": ps_fg, "iso_hal": iso_hal, "iso_cok": iso_cok}

            d_em, _, _ = r021_exp1.boot_mean_ci(dec_iso["d_eq_t"], w_boot)
            d_sl, _, _ = r021_exp1.boot_ratio_ci(dec_iso["slot_dt"], dec_iso["slot_den"], w_boot)
            i_em, i_em_lo, i_em_hi = r021_exp1.boot_mean_ci(dec_iso["r_eq_t"], w_boot)
            i_sl, i_sl_lo, i_sl_hi = r021_exp1.boot_ratio_ci(dec_iso["slot_rt"], dec_iso["slot_den"], w_boot)

            wc_pl, wc_pl_lo, wc_pl_hi = r021_exp1.boot_ratio_ci(dec_iso["r_eq_d_and_dt"], dec_iso["d_eq_t"], w_boot)
            ww_pl, ww_pl_lo, ww_pl_hi = r021_exp1.boot_ratio_ci(dec_iso["r_eq_d_and_dnet"], dec_iso["d_ne_t"], w_boot)
            cv_pl, cv_pl_lo, cv_pl_hi = r021_exp1.boot_ratio_ci(dec_iso["r_eq_t_and_dnet"], dec_iso["d_ne_t"], w_boot)

            wc_sl, wc_sl_lo, wc_sl_hi = r021_exp1.boot_ratio_ci(dec_iso["slot_rd_dt"], dec_iso["slot_dt"], w_boot)
            ww_sl, _, _ = r021_exp1.boot_ratio_ci(dec_iso["slot_rd_dnet"], dec_iso["slot_dnet"], w_boot)
            cv_sl, _, _ = r021_exp1.boot_ratio_ci(dec_iso["slot_rt_dnet"], dec_iso["slot_dnet"], w_boot)

            hal_est, _, _ = r021_exp1.boot_ratio_ci(iso_hal, dec_iso["slot_den"], w_boot)
            cok_est, _, _ = r021_exp1.boot_ratio_ci(iso_cok, dec_iso["slot_den"], w_boot)
            ps_est, ps_lo, ps_hi = r021_exp1.boot_mean_ci(ps_all, w_boot, scale=1.0)
            psfg_est, _, _ = r021_exp1.boot_mean_ci(ps_fg, w_boot, scale=1.0)

            # Verify aggregate exact decomposition identity `P(R=T) == P(D=T)*W_correct + (1-P(D=T))*C_visual`!
            p_dt = d_em / 100.0
            recon_i_em = p_dt * wc_pl + (1.0 - p_dt) * cv_pl
            assert abs(i_em - recon_i_em) < 1e-10, f"Plate decomposition mismatch: {i_em} vs {recon_i_em}"

            sp_arch = "Legacy" if arm_k.startswith("Legacy") else arm_k[0]
            sup_type = "TeacherA_Legacy" if arm_k.startswith("Legacy") else ("ZeroCE" if "ZeroCE" in arm_k else ("TeacherA" if "_TA_" in arm_k else "TeacherB"))
            rec = {
                "operating_point": op_k,
                "renderer_arm": arm_k,
                "spatial_factor": sp_arch,
                "supervision_factor": sup_type,
                "renderer_params": param_counts[arm_k],
                "max_plate_energy_err": float(op_d["max_plate_energy_err"]),  # type: ignore[arg-type]
                "n_plates": len(ev_true_strings),
                "n_decoded_correct_plates": int(np.sum(dec_iso["d_eq_t"])),
                "n_decoded_wrong_plates": int(np.sum(dec_iso["d_ne_t"])),
                "n_true_slots": int(np.sum(dec_iso["slot_den"])),
                "decoded_msg_em_pct": d_em,
                "decoded_msg_slot_top1_pct": d_sl,
                "iso_blind_pixel_em_pct": i_em,
                "iso_blind_pixel_em_ci95_lo": i_em_lo,
                "iso_blind_pixel_em_ci95_hi": i_em_hi,
                "iso_blind_pixel_slot_top1_pct": i_sl,
                "iso_blind_pixel_slot_ci95_lo": i_sl_lo,
                "iso_blind_pixel_slot_ci95_hi": i_sl_hi,
                "W_correct_plate_pct": wc_pl,
                "W_correct_plate_ci95_lo": wc_pl_lo,
                "W_correct_plate_ci95_hi": wc_pl_hi,
                "W_wrong_plate_pct": ww_pl,
                "W_wrong_plate_ci95_lo": ww_pl_lo,
                "W_wrong_plate_ci95_hi": ww_pl_hi,
                "C_visual_plate_pct": cv_pl,
                "C_visual_plate_ci95_lo": cv_pl_lo,
                "C_visual_plate_ci95_hi": cv_pl_hi,
                "W_correct_slot_pct": wc_sl,
                "W_correct_slot_ci95_lo": wc_sl_lo,
                "W_correct_slot_ci95_hi": wc_sl_hi,
                "W_wrong_slot_pct": ww_sl,
                "C_visual_slot_pct": cv_sl,
                "iso_blind_halluc_tau85_slot_pct": hal_est,
                "iso_blind_conf_ok_tau85_slot_pct": cok_est,
                "teacherA_pixel_em_pct": 100.0 * float(np.mean(dec_ta["r_eq_t"])),
                "teacherA_pixel_slot_pct": 100.0 * float(np.sum(dec_ta["slot_rt"]) / np.sum(dec_ta["slot_den"])),
                "teacherB_pixel_em_pct": 100.0 * float(np.mean(dec_tb["r_eq_t"])),
                "teacherB_pixel_slot_pct": 100.0 * float(np.sum(dec_tb["slot_rt"]) / np.sum(dec_tb["slot_den"])),
                "wholeplate_psnr_db": ps_est,
                "wholeplate_psnr_ci95_lo": ps_lo,
                "wholeplate_psnr_ci95_hi": ps_hi,
                "foreground_ink_psnr_db": psfg_est,
            }
            all_rows.append(rec)
            op_arms_dict[arm_k] = rec

        # Paired 10,000-bootstrap comparisons on this operating point
        pdiffs = {}
        pairs_to_compare = [
            ("C0_CanonicalGlyph_ZeroCE", "B0_SpatialNoGlyph_ZeroCE"),
            ("C0_CanonicalGlyph_ZeroCE", "A0_GlobalCond_ZeroCE"),
            ("C0_CanonicalGlyph_ZeroCE", "A1_TA_GlobalCond_TeacherA"),
            ("B0_SpatialNoGlyph_ZeroCE", "A0_GlobalCond_ZeroCE"),
            ("C1_TA_CanonicalGlyph_TeacherA", "B1_TA_SpatialNoGlyph_TeacherA"),
            ("C1_TA_CanonicalGlyph_TeacherA", "A1_TA_GlobalCond_TeacherA"),
            ("C1_TA_CanonicalGlyph_TeacherA", "Legacy_R022_Dec24"),
            ("B1_TA_SpatialNoGlyph_TeacherA", "A1_TA_GlobalCond_TeacherA"),
            ("A0_GlobalCond_ZeroCE", "A1_TA_GlobalCond_TeacherA"),
            ("B0_SpatialNoGlyph_ZeroCE", "B1_TA_SpatialNoGlyph_TeacherA"),
            ("C0_CanonicalGlyph_ZeroCE", "C1_TA_CanonicalGlyph_TeacherA"),
        ]
        for ca, cb in pairs_to_compare:
            va, vb = op_vecs[ca], op_vecs[cb]
            d_em = r021_exp1.boot_mean_ci(va["r_eq_t"] - vb["r_eq_t"], w_boot)
            d_sl = r021_exp1.boot_ratio_ci(va["slot_rt"] - vb["slot_rt"], va["slot_den"], w_boot)
            d_wc = boot_conditional_diff_ci(va["r_eq_d_and_dt"], vb["r_eq_d_and_dt"], va["d_eq_t"], w_boot)
            d_ww = boot_conditional_diff_ci(va["r_eq_d_and_dnet"], vb["r_eq_d_and_dnet"], va["d_ne_t"], w_boot)
            d_cv = boot_conditional_diff_ci(va["r_eq_t_and_dnet"], vb["r_eq_t_and_dnet"], va["d_ne_t"], w_boot)
            d_ps = r021_exp1.boot_mean_ci(va["psnr"] - vb["psnr"], w_boot, scale=1.0)
            pdiffs[f"{ca}__minus__{cb}"] = {
                "delta_iso_blind_em_pp": d_em[0],
                "delta_iso_blind_em_ci95": [d_em[1], d_em[2]],
                "delta_iso_blind_slot_pp": d_sl[0],
                "delta_iso_blind_slot_ci95": [d_sl[1], d_sl[2]],
                "delta_W_correct_plate_pp": d_wc[0],
                "delta_W_correct_plate_ci95": [d_wc[1], d_wc[2]],
                "delta_W_wrong_plate_pp": d_ww[0],
                "delta_W_wrong_plate_ci95": [d_ww[1], d_ww[2]],
                "delta_C_visual_plate_pp": d_cv[0],
                "delta_C_visual_plate_ci95": [d_cv[1], d_cv[2]],
                "delta_psnr_db": d_ps[0],
            }

        # Dual-Teacher Symmetric Shortcut Interaction `S_teacher = 0.5 * [(a_{A|A} - a_{A|B}) + (a_{B|B} - a_{B|A})]`
        s_teacher_by_arch = {}
        for arch_p, ka, kb in (
            ("A_GlobalCond", "A1_TA_GlobalCond_TeacherA", "A1_TB_GlobalCond_TeacherB"),
            ("B_SpatialNoGlyph", "B1_TA_SpatialNoGlyph_TeacherA", "B1_TB_SpatialNoGlyph_TeacherB"),
            ("C_CanonicalGlyph", "C1_TA_CanonicalGlyph_TeacherA", "C1_TB_CanonicalGlyph_TeacherB"),
        ):
            va, vb = op_vecs[ka], op_vecs[kb]
            s_pl_vec = 0.5 * ((va["ta_rt"] - vb["ta_rt"]) + (vb["tb_rt"] - va["tb_rt"]))
            s_sl_num = 0.5 * ((va["ta_slot_rt"] - vb["ta_slot_rt"]) + (vb["tb_slot_rt"] - va["tb_slot_rt"]))
            spl = r021_exp1.boot_mean_ci(s_pl_vec, w_boot)
            ssl = r021_exp1.boot_ratio_ci(s_sl_num, va["slot_den"], w_boot)
            s_teacher_by_arch[arch_p] = {
                "S_teacher_plate_em_pp": spl[0],
                "S_teacher_plate_em_ci95": [spl[1], spl[2]],
                "S_teacher_slot_pp": ssl[0],
                "S_teacher_slot_ci95": [ssl[1], ssl[2]],
            }

        # Per-plate split CSV ledger for this operating point (`< 1.0 MB` each!)
        plate_rows = []
        for m in range(len(ev_true_strings)):
            ref_v = op_vecs["Legacy_R022_Dec24"]
            prow: Dict[str, object] = {
                "eval_plate_rank": m,
                "plate_sha256_prefix12": str(ev_pool["plate_sha256"][m])[:12],
                "plate_len": int(ref_v["slot_den"][m]),
                "decoded_em": int(ref_v["d_eq_t"][m]),
                "decoded_slot_ok": int(ref_v["slot_dt"][m]),
            }
            for ak in all_arm_keys:
                sh = ak.split("_")[0] + ("_TA" if "_TA_" in ak else ("_TB" if "_TB_" in ak else ""))
                v = op_vecs[ak]
                prow[f"iso_em_{sh}"] = int(v["r_eq_t"][m])
                prow[f"iso_rd_dt_{sh}"] = int(v["r_eq_d_and_dt"][m])
                prow[f"iso_rd_dnet_{sh}"] = int(v["r_eq_d_and_dnet"][m])
                prow[f"iso_rt_dnet_{sh}"] = int(v["r_eq_t_and_dnet"][m])
                prow[f"iso_slot_{sh}"] = int(v["slot_rt"][m])
                prow[f"iso_srd_dt_{sh}"] = int(v["slot_rd_dt"][m])
                prow[f"iso_srd_dnet_{sh}"] = int(v["slot_rd_dnet"][m])
                prow[f"iso_srt_dnet_{sh}"] = int(v["slot_rt_dnet"][m])
                prow[f"iso_hal_{sh}"] = int(v["iso_hal"][m])
                prow[f"iso_cok_{sh}"] = int(v["iso_cok"][m])
                prow[f"ta_em_{sh}"] = int(v["ta_rt"][m])
                prow[f"ta_slot_{sh}"] = int(v["ta_slot_rt"][m])
                prow[f"tb_em_{sh}"] = int(v["tb_rt"][m])
                prow[f"tb_slot_{sh}"] = int(v["tb_slot_rt"][m])
                prow[f"psnr_{sh}"] = format(float(v["psnr"][m]), ".16e")
                prow[f"psnrfg_{sh}"] = format(float(v["psnr_fg"][m]), ".16e")
            plate_rows.append(prow)

        op_csv_name = f"plate_level_{op_k.lower()}.csv"
        with (out_dir / op_csv_name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(plate_rows[0].keys()))
            w.writeheader()
            w.writerows(plate_rows)
        plate_ledger_files.append(op_csv_name)

        summary_ops[op_k] = {
            "arms": op_arms_dict,
            "paired_bootstrap_comparisons": pdiffs,
            "dual_teacher_shortcut_interaction_S_teacher": s_teacher_by_arch,
        }
        print(
            f"[R023-EXP1 {op_k}] DecEM={op_arms_dict['Legacy_R022_Dec24']['decoded_msg_em_pct']:.2f}% | "
            f"IsoEM: Legacy={op_arms_dict['Legacy_R022_Dec24']['iso_blind_pixel_em_pct']:.2f}% "
            f"A1_TA={op_arms_dict['A1_TA_GlobalCond_TeacherA']['iso_blind_pixel_em_pct']:.2f}% "
            f"B0={op_arms_dict['B0_SpatialNoGlyph_ZeroCE']['iso_blind_pixel_em_pct']:.2f}% "
            f"B1_TA={op_arms_dict['B1_TA_SpatialNoGlyph_TeacherA']['iso_blind_pixel_em_pct']:.2f}% "
            f"C0={op_arms_dict['C0_CanonicalGlyph_ZeroCE']['iso_blind_pixel_em_pct']:.2f}% "
            f"C1_TA={op_arms_dict['C1_TA_CanonicalGlyph_TeacherA']['iso_blind_pixel_em_pct']:.2f}%",
            flush=True,
        )

    # Evaluate Frequency-Specificity Low-Pass (`sigma = 0.75 px`) Intervention on `B24_C3_16p8__C0_AWGN`
    freq_diag: Dict[str, object] = {
        "clean_dev_eval_iso_blind_em_before_lp_pct": float(iso_cert["clean_dev_eval_performance"]["exact_match_pct"]),
        "clean_dev_eval_iso_blind_em_after_lp0p75_pct": 100.0 * float(np.mean(iso_scores["keys"]["CLEAN_DEV_EVAL_LOWPASS_0P75"]["plate_em"])),
    }
    lp_vecs = {}
    for arm_k in all_arm_keys:
        lp_img = lp_u8_by_arm[arm_k]
        iso_lp_em = np.array(iso_scores["keys"][f"LOWPASS0P75__{lp_op_key}__{arm_k}"]["plate_em"], dtype=np.float64)
        ta_lp = np.array([evaluate_dev_teacher_on_u8(teacher_a, lp_img)[m] == ev_true_strings[m] for m in range(len(ev_true_strings))], dtype=np.float64)
        tb_lp = np.array([evaluate_dev_teacher_on_u8(teacher_b, lp_img)[m] == ev_true_strings[m] for m in range(len(ev_true_strings))], dtype=np.float64)
        lp_vecs[arm_k] = {"iso_em": iso_lp_em, "ta_em": ta_lp, "tb_em": tb_lp}

    freq_s_teacher = {}
    for arch_p, k0, ka, kb in (
        ("A_GlobalCond", "A0_GlobalCond_ZeroCE", "A1_TA_GlobalCond_TeacherA", "A1_TB_GlobalCond_TeacherB"),
        ("B_SpatialNoGlyph", "B0_SpatialNoGlyph_ZeroCE", "B1_TA_SpatialNoGlyph_TeacherA", "B1_TB_SpatialNoGlyph_TeacherB"),
        ("C_CanonicalGlyph", "C0_CanonicalGlyph_ZeroCE", "C1_TA_CanonicalGlyph_TeacherA", "C1_TB_CanonicalGlyph_TeacherB"),
    ):
        s_lp_vec = 0.5 * ((lp_vecs[ka]["ta_em"] - lp_vecs[kb]["ta_em"]) + (lp_vecs[kb]["tb_em"] - lp_vecs[ka]["tb_em"]))
        slp = r021_exp1.boot_mean_ci(s_lp_vec, w_boot)
        freq_s_teacher[arch_p] = {
            "S_teacher_plate_em_after_lp0p75_pp": slp[0],
            "S_teacher_plate_em_after_lp0p75_ci95": [slp[1], slp[2]],
            "ZeroCE_iso_em_after_lp0p75_pct": 100.0 * float(np.mean(lp_vecs[k0]["iso_em"])),
            "TeacherA_iso_em_after_lp0p75_pct": 100.0 * float(np.mean(lp_vecs[ka]["iso_em"])),
        }
    freq_diag["by_spatial_architecture"] = freq_s_teacher

    # Evaluate Single-Digit Counterfactual Slot-1 Flip Locality on `B24_C3_16p8__C0_AWGN`
    cf_diag: Dict[str, object] = {}
    with torch.inference_mode():
        th_ev_b24 = layout_net(
            torch.from_numpy(b24_c0_st["z_den_ev"].astype(np.float32)),  # type: ignore[union-attr]
            torch.from_numpy(b24_c0_st["q_len_ev"].astype(np.float32)),  # type: ignore[union-attr]
        )
        w_slot_32x64, _, _ = compute_affine_slot_geometry(
            th_ev_b24, torch.from_numpy(b24_c0_st["q_len_ev"].astype(np.float32)), 32, 64  # type: ignore[union-attr]
        )
        w_s1 = (w_slot_32x64[:, 1].numpy() >= 0.25).astype(np.float64)  # (1000, 32, 64)

    for arm_k, cf_img in cf_u8_by_arm.items():
        base_img = u8_by_op_arm[(lp_op_key, arm_k)]
        base_iso = parse_iso_strings(f"{lp_op_key}__{arm_k}")
        cf_iso = parse_iso_strings(f"CF_SLOT1_FLIP__{arm_k}")
        l1_map = np.mean(np.abs(cf_img.astype(np.float64) - base_img.astype(np.float64)) / 255.0, axis=3)
        in_l1 = float(np.sum(l1_map * w_s1) / np.clip(np.sum(w_s1), 1.0, None))
        out_l1 = float(np.sum(l1_map * (1.0 - w_s1)) / np.clip(np.sum(1.0 - w_s1), 1.0, None))

        slot1_flipped_to_target = np.mean([len(cf_iso[m]) > 1 and cf_iso[m][1] == int(target_slot1_dig[m]) for m in range(len(cf_iso))])
        slot0_preserved = np.mean([len(cf_iso[m]) > 0 and len(base_iso[m]) > 0 and cf_iso[m][0] == base_iso[m][0] for m in range(len(cf_iso))])
        cf_diag[arm_k] = {
            "target_slot1_iso_follow_pct": 100.0 * float(slot1_flipped_to_target),
            "neighbor_slot0_iso_invariance_pct": 100.0 * float(slot0_preserved),
            "inside_slot1_mean_l1": in_l1,
            "outside_slot1_mean_l1": out_l1,
            "spatial_edit_concentration_ratio": in_l1 / max(out_l1, 1e-8),
        }

    # Evaluate C1 Layout-vs-Posterior Attribution Diagnostics
    c1_base_iso = parse_iso_strings(f"{c1_diag_op_key}__{selected_glyph_rep}")
    c1_clean_th_iso = parse_iso_strings(f"DIAG_CLEAN_THETA_ONLY__{c1_diag_op_key}__{selected_glyph_rep}")
    c1_sharp_m_iso = parse_iso_strings(f"DIAG_SHARP_MBR_POST_ONLY__{c1_diag_op_key}__{selected_glyph_rep}")
    c1_dec_strs: List[Tuple[int, ...]] = b24_c1_st["dec_strings_ev"]  # type: ignore[assignment]
    dec_base_c1 = compute_exact_writing_decomposition(ev_true_strings, c1_dec_strs, c1_base_iso)
    dec_cth_c1 = compute_exact_writing_decomposition(ev_true_strings, c1_dec_strs, c1_clean_th_iso)
    dec_shm_c1 = compute_exact_writing_decomposition(ev_true_strings, c1_dec_strs, c1_sharp_m_iso)
    c1_attribution_diag = {
        "operating_point_diagnostics": layout_and_posterior_diag_by_op,
        "b24_c1_selected_glyph_baseline_em_pct": 100.0 * float(np.mean(dec_base_c1["r_eq_t"])),
        "b24_c1_selected_glyph_baseline_W_correct_pct": 100.0 * float(np.sum(dec_base_c1["r_eq_d_and_dt"]) / np.sum(dec_base_c1["d_eq_t"])),
        "b24_c1_clean_theta_only_em_pct": 100.0 * float(np.mean(dec_cth_c1["r_eq_t"])),
        "b24_c1_clean_theta_only_W_correct_pct": 100.0 * float(np.sum(dec_cth_c1["r_eq_d_and_dt"]) / np.sum(dec_cth_c1["d_eq_t"])),
        "b24_c1_sharp_mbr_posterior_only_em_pct": 100.0 * float(np.mean(dec_shm_c1["r_eq_t"])),
        "b24_c1_sharp_mbr_posterior_only_W_correct_pct": 100.0 * float(np.sum(dec_shm_c1["r_eq_d_and_dt"]) / np.sum(dec_shm_c1["d_eq_t"])),
    }

    # Evaluate Preregistered Confirmatory Gates `H1a_R023` & `H1b_R023` (Enforcing Same-Architecture Pairing!)
    h1a_pass = True
    h1a_channels = {}
    for ch_n in ("C0_AWGN", "C1_Fading_BurstErasure"):
        op_cell = summary_ops[f"B24_C3_16p8__{ch_n}"]
        pd = op_cell["paired_bootstrap_comparisons"]
        arms_c = op_cell["arms"]
        vs_b = pd[f"{selected_glyph_rep}__minus__{matched_noglyph_ctrl}"]
        vs_a1 = pd[f"{selected_glyph_rep}__minus__A1_TA_GlobalCond_TeacherA"]
        ps_diff = float(arms_c[selected_glyph_rep]["wholeplate_psnr_db"] - arms_c["A1_TA_GlobalCond_TeacherA"]["wholeplate_psnr_db"])
        psfg_diff = float(arms_c[selected_glyph_rep]["foreground_ink_psnr_db"] - arms_c["A1_TA_GlobalCond_TeacherA"]["foreground_ink_psnr_db"])
        ch_ok = (
            vs_b["delta_W_correct_plate_pp"] >= 3.00 and vs_b["delta_W_correct_plate_ci95"][0] > 0.0
            and vs_a1["delta_W_correct_plate_pp"] >= 3.00 and vs_a1["delta_W_correct_plate_ci95"][0] > 0.0
            and vs_b["delta_iso_blind_em_ci95"][0] > 0.0 and vs_b["delta_iso_blind_slot_ci95"][0] > 0.0
            and vs_a1["delta_iso_blind_em_ci95"][0] > 0.0 and vs_a1["delta_iso_blind_slot_ci95"][0] > 0.0
            and ps_diff >= -0.35 and psfg_diff >= -0.50
        )
        if not ch_ok:
            h1a_pass = False
        h1a_channels[ch_n] = {
            "passed_channel": bool(ch_ok),
            "vs_matched_spatial_noglyph_B": vs_b,
            "vs_A1_TA": vs_a1,
            "delta_psnr_vs_A1_TA_db": ps_diff,
            "delta_fg_psnr_vs_A1_TA_db": psfg_diff,
        }

    b24_c0_st_int = summary_ops["B24_C3_16p8__C0_AWGN"]["dual_teacher_shortcut_interaction_S_teacher"]
    b24_c0_pd = summary_ops["B24_C3_16p8__C0_AWGN"]["paired_bootstrap_comparisons"]
    h1b_same_arch_details = {}
    for arch_p, z_vs_ta_key in (
        ("A_GlobalCond", "A0_GlobalCond_ZeroCE__minus__A1_TA_GlobalCond_TeacherA"),
        ("B_SpatialNoGlyph", "B0_SpatialNoGlyph_ZeroCE__minus__B1_TA_SpatialNoGlyph_TeacherA"),
        ("C_CanonicalGlyph", "C0_CanonicalGlyph_ZeroCE__minus__C1_TA_CanonicalGlyph_TeacherA"),
    ):
        st_cur = b24_c0_st_int[arch_p]
        pd_cur = b24_c0_pd[z_vs_ta_key]
        z_improves = bool(pd_cur["delta_iso_blind_em_ci95"][0] > 0.0 or pd_cur["delta_iso_blind_slot_ci95"][0] > 0.0)
        same_ok = bool(st_cur["S_teacher_plate_em_pp"] >= 3.00 and st_cur["S_teacher_plate_em_ci95"][0] > 0.0 and z_improves)
        h1b_same_arch_details[arch_p] = {
            "passed_same_architecture": same_ok,
            "S_teacher": st_cur,
            "ZeroCE_minus_TeacherA": pd_cur,
            "zero_ce_improves_blind_in_same_arch": z_improves,
        }
    h1b_pass = any(v["passed_same_architecture"] for v in h1b_same_arch_details.values())

    with (out_dir / "dev_eval_spatial_glyph_factorial.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (format(float(v), ".16e") if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    fw_end = r021_exp1.verify_holdout_firewall()
    elapsed = time.time() - t0
    summary = {
        "round": "R023",
        "experiment_id": "R023-EXP1-SPATIAL-GLYPH-CANVAS-VS-NOGLYPH-BROADCAST-AND-DUAL-TEACHER",
        "dataset_id": "DS-057-WholePlate32x64-DevComparison",
        "compute_device": "CPU_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "holdout_firewall": {**fw_start, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "strict_pre_eval_lock_verified": True,
        "isolated_blind_evaluator_process_separation": {
            "pre_frozen_cert_path": "rounds/R022/results/isolated_eval_blind_reader_cert.json",
            "verified_ckpt_sha256": iso_scores["verified_ckpt_sha256"],
            "verified_recon_npz_mode_octal": iso_scores["verified_recon_npz_mode_octal"],
            "clean_dev_eval_exact_match_pct": iso_cert["clean_dev_eval_performance"]["exact_match_pct"],
            "clean_dev_eval_slot_top1_pct": iso_cert["clean_dev_eval_performance"]["slot_top1_pct"],
        },
        "renderer_parameter_counts": param_counts,
        "plate_level_reproducibility_ledgers": plate_ledger_files,
        "preregistered_H1_R023_gates": {
            "selected_glyph_representative": selected_glyph_rep,
            "matched_spatial_noglyph_control": matched_noglyph_ctrl,
            "H1a_explicit_glyph_beats_spatial_noglyph_passed": bool(h1a_pass),
            "H1a_details": h1a_channels,
            "H1b_teacher_shortcut_removal_improves_blind_passed": bool(h1b_pass),
            "H1b_same_architecture_details": h1b_same_arch_details,
        },
        "frequency_specificity_lowpass_0p75px_diagnostics": freq_diag,
        "counterfactual_slot1_flip_locality_b24_c0": cf_diag,
        "c1_layout_vs_posterior_attribution_diagnostics": c1_attribution_diag,
        "operating_points": summary_ops,
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R023-EXP1 COMPLETE] Elapsed={elapsed:.1f}s | H1a={h1a_pass} | H1b={h1b_pass}", flush=True)


if __name__ == "__main__":
    main()
