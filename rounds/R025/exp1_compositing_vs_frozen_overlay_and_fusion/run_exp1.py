#!/usr/bin/env python3
r"""R025-EXP1 (Instance B Specialization Round 6 — Explicit Foreground/Background Alpha Compositing
vs Zero-Retraining Frozen Neural Overlays, Morphological Ghost-Inpaint Overlay, Joint Loss-Weight Envelope,
and `TextBoost`-Style Attention Feature Fusion Across `DS-057` & `DS-058 Native`):

Implements 100% of `R025` Stage-3 Blind Adversarial Review (`--effort xhigh`, cleanroom read-only blind review)
controls, mathematical invariants, and physical isolation firewalls:
  1. Triple `0o400` Holdout Firewall Verification (`os.stat()` ONLY on `DS-057`, `DS-058`, `DS-059` `holdout_locked.npz`)
     at entry and exit (`0` opens/reads) + Strict Phase-A Pre-Evaluation Lock (`dev_cal_selection_lock.json` written to
     disk BEFORE any byte of `dev_eval` or `isolated_r025_blind_judges_cert.json` is read!).
  2. Complete 11-Arm Paired Rendering Comparison at Fixed `B=24 C3 [16+8]` (`0` extra wire bits, exact frame energy
     `E = 24.0000`, `< 1e-11` max abs error) across `DS-057` (`C1` primary & `C0` matched AWGN, `1,000` plates) and
     `DS-058 Native` (`C1` primary, `830` native scanned thermal-paper receipt crops across `53` merchant clusters):
       - `I0_Joint_THardMBR`: Frozen `702,243`-param joint glyph-canvas renderer (`R024` baseline `R`).
       - `I1_DirectTemplate_AP`: `0`-conv-param direct analytic template typesetter (`R024` `A-P` baseline).
       - `I2_Frozen_HardPaste`: `0`-overlay-param hard paste `(1 - A) * R + A * C_ink` on frozen `R`.
       - `I3_Frozen_4ParamShrinkageRGB`: `4`-param closed-form OLS shrinkage + RGB offset `clip[R + lam*A*(C-R) + A*b]` on `R`.
       - `I4_Frozen_1ParamHighFreqResidual`: `1`-scalar zero-DC high-frequency stroke edge injection on frozen `R`.
       - `I5_Frozen_CalibratedContrastOverlay`: `dev_cal`-calibrated opacity + RGB offset + local ring luminance-contrast
         projection `Pi_kappa` on frozen `R` (`0` neural retraining — primary Stage-3 zero-retraining assassin!).
       - `I5b_Frozen_MorphRingInpaintOverlay`: Deterministic local ring diffusion ghost removal inside `R` + calibrated
         contrast overlay (`0` neural retraining — deterministic ghost-erasure assassin!).
       - `I6_Joint_LossWeightEnvelopeBest`: Matched `702,243`-param joint renderer retrained across `lambda_CE in {0.5, 1.5, 4.0, 10.0}`
         with `3x` foreground spatial defect weighting (`arXiv:2610.20794`) + linear-MSE randomized mixture upper envelope.
       - `I7_Joint_TextBoostAttnFusion`: Matched `702,243`-param (`Delta_params === 0`) raster-guided spatial attention
         feature fusion renderer (`TextBoost`, `arXiv:2603.04115`).
       - `I8_DedicatedBg_PlainAlpha`: Dedicated `702,243`-param (`Delta_params === 0`) self-supervised non-ink background
         decoder `X_bg(z_den)` (`100%` digit-agnostic) + plain alpha compositing (`0` contrast projection).
       - `I9_DedicatedBg_ContrastCompositor`: Dedicated `702,243`-param self-supervised non-ink background decoder
         `X_bg(z_den)` + `dev_cal`-locked local ring luminance-contrast compositor.
  3. Reference-Masked 4-Region Distortion Decomposition (`whole`, `ink`, `boundary_2px`, `background`, forming an exact
     partition `MSE_whole === f_ink*MSE_ink + f_bnd*MSE_bnd + f_bg*MSE_bg` to `< 1e-14`), reporting primary pooled-MSE
     `PSNR_pool` and secondary per-image `PSNR_mean`.
  4. Dual Process-Isolated Blind Pixel Judges (`Primary` DepthwiseSep-SpatialPyramid + `Secondary` Held-Out `ResNet-BiGRU`)
     via strict `0o400` allowlisted subprocess `isolated_r025_blind_judges.py`, full 5-cell decomposition, `Gate I-4`
     controlled unobserved target-translation uncertainty sweep `sigma in {0.0, 0.5, 1.0, 2.0} px`, `80%` absorption
     contrasts `C_80`, and `20,000`-draw cluster bootstrap (`H1a_R025`, `H1b_R025`, `H1c_R025`).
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
from scipy import ndimage
from scipy.special import logsumexp
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parents[1]
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
RAW_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R025_exp1"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

DS057_HOLDOUT = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged" / "holdout_locked.npz"
DS058_STAGED = LOCAL_DIR / "datasets" / "ds058_icdar2019_sroie" / "staged"
DS059_HOLDOUT = LOCAL_DIR / "datasets" / "ds059_icdar2019_sroie_l3to5" / "staged" / "holdout_locked.npz"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R021_EXP1_DIR = WORKTREE / "rounds" / "R021" / "exp1_whole_plate_joint_confusion_syndrome"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
R022_EXP1_DIR = WORKTREE / "rounds" / "R022" / "exp1_whole_plate_hybrid_and_mbr"
R022_SCRIPTS = WORKTREE / "rounds" / "R022" / "scripts"
R023_EXP1_DIR = WORKTREE / "rounds" / "R023" / "exp1_spatial_glyph_canvas_and_teacher_shortcut"
R024_EXP1_DIR = WORKTREE / "rounds" / "R024" / "exp1_posterior_sharpening_and_plate_aurc"
R024_EXP2_DIR = WORKTREE / "rounds" / "R024" / "exp2_sroie_prior_conflict_and_transfer"
R024_SCRIPTS = WORKTREE / "rounds" / "R024" / "scripts"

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

r021_exp1 = _load_module_by_path("r021_exp1_mod", R021_EXP1_DIR / "run_exp1.py")
r022_exp1 = _load_module_by_path("r022_exp1_mod", R022_EXP1_DIR / "run_exp1.py")
r023_exp1 = _load_module_by_path("r023_exp1_mod", R023_EXP1_DIR / "run_exp1.py")
r024_exp1 = _load_module_by_path("r024_exp1_mod", R024_EXP1_DIR / "run_exp1.py")
r024_exp2 = _load_module_by_path("r024_exp2_mod", R024_EXP2_DIR / "run_exp2.py")

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_EXP1_DS057 = 2026123110
SEED_EXP1_DS058 = 2026123140
SEED_BOOT_20K = 2026123188
N_BOOT = 20000

LAMBDA_CE_SWEEP = [0.50, 1.50, 4.00, 10.00]
KAPPA_GRID = [0.00, 0.28, 0.36, 0.44, 0.52]
OPACITY_CANDIDATES = [0.55, 0.70, 0.85, 0.95, 1.00]
JITTER_SIGMA_PX_GRID = [0.0, 0.5, 1.0, 2.0]


def verify_triple_holdout_firewalls() -> Dict[str, str]:
    out = {}
    for k, hp in (
        ("ds057_holdout_mode", DS057_HOLDOUT),
        ("ds058_holdout_mode", DS058_STAGED / "holdout_locked.npz"),
        ("ds059_holdout_mode", DS059_HOLDOUT),
    ):
        mode = stat.S_IMODE(hp.stat().st_mode)
        if mode != 0o400:
            raise PermissionError(f"Holdout firewall violation on {k} ({hp}): observed {oct(mode)}")
        out[k] = oct(mode)
    return out


# ---------------------------------------------------------------------------
# 1. Exact-Parameter-Matched (`702,243` Params) Architectures (`TextBoost` & `DedicatedBgDecoder`)
# ---------------------------------------------------------------------------
class TextBoostAttnFusionRenderer(nn.Module):
    """`I7_Joint_TextBoostAttnFusion` (`arXiv:2603.04115` raster-guided adaptive feature fusion):
    Uses the EXACT same parameter tensors as `ConditionalWholePlateRenderer` (`702,243` trainable params,
    `Delta_params === 0`!), while splitting the projected 16-ch raster glyph features into multiplicative
    spatial-foreground attention gates + localized stroke-residual feature fusion at `16x32` and `32x64`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("templates10", r023_exp1.build_analytic_digit_templates(32, 20), persistent=False)
        self.fc_base = nn.Sequential(nn.Linear(24 + 44 + 3, 112 * 4 * 8), nn.GELU())
        self.b4x8 = r021_exp1.BlindRes2D(112)
        self.c8x16 = nn.Sequential(
            nn.Conv2d(112, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            r021_exp1.BlindRes2D(64),
        )
        self.cond_proj16 = nn.Sequential(nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
        self.c16x32_in = nn.Sequential(
            nn.Conv2d(64 + 16, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(),
            r021_exp1.BlindRes2D(40),
        )
        self.cond_proj32 = nn.Sequential(nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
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

    def _raster_guidance(
        self, M_rx: torch.Tensor, q_len3: torch.Tensor, theta4: torch.Tensor, H: int, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(M_rx)
        proj = self.cond_proj16 if H == 16 else self.cond_proj32
        w_slot, u_loc, v_loc = r023_exp1.compute_affine_slot_geometry(theta4, q_len3, H, W)
        grid = torch.stack([u_loc.reshape(B * 4, H, W), v_loc.reshape(B * 4, H, W)], dim=-1)
        tmpl_rep = self.templates10.unsqueeze(0).expand(B * 4, 10, 32, 20)
        sampled10 = F.grid_sample(tmpl_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(B, 4, 10, H, W)
        dig10_glyph = (w_slot.unsqueeze(2) * M_rx[:, :, :10].view(B, 4, 10, 1, 1) * sampled10).sum(dim=1)
        alpha_fg = dig10_glyph.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        u_avg = (w_slot * u_loc).sum(dim=1, keepdim=True)
        v_avg = (w_slot * v_loc).sum(dim=1, keepdim=True)
        feat16 = proj(torch.cat([dig10_glyph, w_slot, u_avg, v_avg], dim=1))
        return feat16, alpha_fg

    def forward(self, z24: torch.Tensor, M_rx: torch.Tensor, q_len3: torch.Tensor, theta4: torch.Tensor) -> torch.Tensor:
        B = len(z24)
        inp = torch.cat([z24, M_rx.flatten(1), q_len3], dim=1)
        h = self.b4x8(self.fc_base(inp).view(B, 112, 4, 8))
        h = self.c8x16(F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False))

        h16 = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)  # (B, 64, 16, 32)
        g16, a16 = self._raster_guidance(M_rx, q_len3, theta4, 16, 32)
        gate16 = torch.tanh(g16[:, :8]).repeat(1, 8, 1, 1)  # 8 * 8 == 64 ch
        h16_mod = h16 * (1.0 + 0.65 * a16 * gate16)
        h16_out = self.c16x32_in(torch.cat([h16_mod, g16], dim=1))

        h32 = F.interpolate(h16_out, scale_factor=2.0, mode="bilinear", align_corners=False)  # (B, 40, 32, 64)
        g32, a32 = self._raster_guidance(M_rx, q_len3, theta4, 32, 64)
        gate32 = torch.tanh(g32[:, :8]).repeat(1, 5, 1, 1)  # 8 * 5 == 40 ch
        h32_mod = h32 * (1.0 + 0.65 * a32 * gate32)
        return self.c32x64_out(torch.cat([h32_mod, g32], dim=1))


class DedicatedBgDecoder702k(nn.Module):
    """`I8/I9` Dedicated Disoccluded-Background Decoder (`702,243` trainable params, `Delta_params === 0`!):
    Structurally 100% invariant to decoded digit string `D_hat` and posterior `M_rx` (receives ONLY `z_den_24`
    and digit-free spatial Fourier + central-box coordinate planes), trained strictly on self-supervised non-ink
    pixels `(1 - fg_mask(X))^2` + smooth inward total-variation across masked ink pixels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc_base = nn.Sequential(nn.Linear(24 + 44 + 3, 112 * 4 * 8), nn.GELU())
        self.b4x8 = r021_exp1.BlindRes2D(112)
        self.c8x16 = nn.Sequential(
            nn.Conv2d(112, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            r021_exp1.BlindRes2D(64),
        )
        self.cond_proj16 = nn.Sequential(nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
        self.c16x32_in = nn.Sequential(
            nn.Conv2d(64 + 16, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(),
            r021_exp1.BlindRes2D(40),
        )
        self.cond_proj32 = nn.Sequential(nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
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

    def _fourier_bg_coords(self, theta4: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B = len(theta4)
        device = theta4.device
        proj = self.cond_proj16 if H == 16 else self.cond_proj32
        ys = torch.linspace(0.0, 1.0, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
        xs = torch.linspace(0.0, 1.0, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
        cx, cy, wx, wy = [t.view(B, 1, 1, 1) for t in theta4.unbind(1)]
        ub = ((xs - cx) / wx.clamp_min(0.08)).clamp(-2.0, 2.0)
        vb = ((ys - cy) / wy.clamp_min(0.08)).clamp(-2.0, 2.0)
        in_box = torch.sigmoid(4.0 * (1.0 - torch.maximum(ub.abs(), vb.abs())))
        ring = torch.sigmoid(4.0 * (1.35 - torch.maximum(ub.abs(), vb.abs()))) - in_box
        feats = torch.cat(
            [
                xs,
                ys,
                xs * 2.0 - 1.0,
                ys * 2.0 - 1.0,
                torch.cos(math.pi * xs),
                torch.sin(math.pi * xs),
                torch.cos(math.pi * ys),
                torch.sin(math.pi * ys),
                torch.cos(2.0 * math.pi * xs),
                torch.sin(2.0 * math.pi * xs),
                torch.cos(2.0 * math.pi * ys),
                torch.sin(2.0 * math.pi * ys),
                in_box,
                ring,
                ub * 0.5,
                vb * 0.5,
            ],
            dim=1,
        )
        return proj(feats)

    def forward(self, z24: torch.Tensor, theta4: torch.Tensor) -> torch.Tensor:
        B = len(z24)
        # Deterministic 71-dim expansion of `(z24, theta4)` with ZERO digit string inputs!
        z_quad = (z24.square() - 1.0) * 0.25
        z_tanh = torch.tanh(z24 * 0.5)
        inp71 = torch.cat([z24, z_quad, z_tanh[:, :19], theta4], dim=1)
        assert inp71.shape[1] == 71
        h = self.b4x8(self.fc_base(inp71).view(B, 112, 4, 8))
        h = self.c8x16(F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False))
        h16 = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h16 = self.c16x32_in(torch.cat([h16, self._fourier_bg_coords(theta4, 16, 32)], dim=1))
        h32 = F.interpolate(h16, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.c32x64_out(torch.cat([h32, self._fourier_bg_coords(theta4, 32, 64)], dim=1))


# ---------------------------------------------------------------------------
# 2. Training Routines for `I6` (Loss Sweep), `I7` (`TextBoost`), and `I8/I9` (`DedicatedBg`)
# ---------------------------------------------------------------------------
def train_weighted_joint_or_textboost_renderer(
    arch: str,
    teacher_a: nn.Module,
    x_tr: torch.Tensor,
    fg_tr: torch.Tensor,
    z_tr_clean: torch.Tensor,
    M_tr_hard_oof_np: np.ndarray,
    ql_tr_hard_oof_np: np.ndarray,
    L_tr_012: torch.Tensor,
    Y_tr_pad4: torch.Tensor,
    layout_net: nn.Module,
    seed: int,
    epochs: int = 34,
    lambda_ce: float = 0.15,
    fg_extra_weight: float = 2.0,
) -> nn.Module:
    assert arch in ("glyph_canvas", "textboost")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model: nn.Module = (
        r023_exp1.ConditionalWholePlateRenderer(mode="glyph_canvas")
        if arch == "glyph_canvas"
        else TextBoostAttnFusionRenderer()
    )
    assert sum(p.numel() for p in model.parameters()) == 702243
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    M_true = F.one_hot(Y_tr_pad4, num_classes=11).float()
    ql_true = F.one_hot(L_tr_012, num_classes=3).float()
    M_oof_t = torch.from_numpy(M_tr_hard_oof_np.astype(np.float32))
    ql_oof_t = torch.from_numpy(ql_tr_hard_oof_np.astype(np.float32))

    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.7e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.7e-3, epochs=epochs, steps_per_epoch=math.ceil(len(x_tr) / bs), pct_start=0.12
    )

    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            zb = z_tr_clean[idx]
            sig = torch.rand((len(idx), 1), generator=gen) * 0.95
            zn = F.normalize(zb + torch.randn(zb.shape, generator=gen) * sig, dim=1) * math.sqrt(24.0)

            use_oof = (torch.rand((len(idx), 1, 1), generator=gen) < 0.35).float()
            M_in = (1.0 - use_oof) * M_true[idx] + use_oof * M_oof_t[idx]
            ql_in = (1.0 - use_oof.squeeze(-1)) * ql_true[idx] + use_oof.squeeze(-1) * ql_oof_t[idx]
            with torch.no_grad():
                th_in = layout_net(zn, ql_in)

            xh = model(zn, M_in, ql_in, th_in)
            pix_loss = r023_exp1.multiscale_pixel_and_edge_loss(xh, x_tr[idx], fg_tr[idx])
            fg_mse = ((xh - x_tr[idx]).square() * (1.0 + fg_extra_weight * fg_tr[idx])).mean()
            ll_t, pl_t = teacher_a(xh)
            l_ce = F.cross_entropy(ll_t, L_tr_012[idx]) + 0.35 * sum(
                F.cross_entropy(pl_t[:, j], Y_tr_pad4[idx, j]) for j in range(4)
            )
            loss = 0.70 * pix_loss + 0.60 * fg_mse + lambda_ce * l_ce
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 0.08)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
    return ema.eval().requires_grad_(False)


def train_dedicated_bg_decoder(
    x_tr: torch.Tensor,
    fg_tr: torch.Tensor,
    z_tr_clean: torch.Tensor,
    ql_tr_oof_np: np.ndarray,
    layout_net: nn.Module,
    seed: int,
    epochs: int = 36,
) -> DedicatedBgDecoder702k:
    """Trains `DedicatedBgDecoder702k` (`702,243` params) strictly on self-supervised background pixels
    `w_bg = (1 - fg_mask)^2.4` + smooth total-variation inpainting across masked ink strokes (`0` digit labels!).
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = DedicatedBgDecoder702k()
    assert sum(p.numel() for p in model.parameters()) == 702243
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    # Strict label-free background weight: zero out high-salience stroke cores so ghost strokes never imprint!
    bg_weight = ((1.0 - fg_tr).clamp(0.0, 1.0).pow(2.5)) * (fg_tr < 0.38).float() + 0.015
    occ_mask = (fg_tr >= 0.30).float()
    ql_prior = torch.from_numpy(np.mean(ql_tr_oof_np, axis=0, keepdims=True).astype(np.float32)).expand(len(x_tr), 3)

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
            with torch.no_grad():
                th_bg = layout_net(zn, ql_prior[idx])

            x_bg = model(zn, th_bg)
            wb = bg_weight[idx]
            om = occ_mask[idx]
            l2_bg = ((x_bg - x_tr[idx]).square() * wb).sum() / wb.sum().clamp_min(1.0)
            l1_bg = ((x_bg - x_tr[idx]).abs() * wb).sum() / wb.sum().clamp_min(1.0)
            # Smoothness across occluded foreground strokes so background surface inpaints cleanly without holes!
            tv_x = ((x_bg[:, :, :, 1:] - x_bg[:, :, :, :-1]).abs() * (0.20 + 1.50 * om[:, :, :, 1:])).mean()
            tv_y = ((x_bg[:, :, 1:, :] - x_bg[:, :, :-1, :]).abs() * (0.20 + 1.50 * om[:, :, 1:, :])).mean()
            # Low-frequency 4x8 color consistency on background weighted mean
            low_pred = F.adaptive_avg_pool2d(x_bg * wb, (4, 8)) / F.adaptive_avg_pool2d(wb, (4, 8)).clamp_min(0.02)
            low_gt = F.adaptive_avg_pool2d(x_tr[idx] * wb, (4, 8)) / F.adaptive_avg_pool2d(wb, (4, 8)).clamp_min(0.02)
            loss = 1.40 * l2_bg + 0.35 * l1_bg + 0.30 * (tv_x + tv_y) + 0.50 * (low_pred - low_gt).square().mean()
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
# 3. Analytic Glyph Mask, Frozen Overlays (`I2..I5b`), Contrast Projection & 4-Region Masks
# ---------------------------------------------------------------------------
@torch.inference_mode()
def build_hard_glyph_alpha_and_ink(
    z_np: np.ndarray,
    dec_tuples: List[Tuple[int, ...]],
    layout_net: nn.Module,
    templates10: torch.Tensor,
    palette_ridge: Dict[str, np.ndarray],
    theta_override: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes anti-aliased glyph alpha `A (N, 32, 64, 1)` in `[0,1]`, Ridge `C_ink (N, 1, 1, 3)`,
    one-hot `(M_hard, ql_hard)`, and `theta_pred (N, 4)` using ZERO ground-truth labels!
    """
    N = len(dec_tuples)
    ql_hard = np.zeros((N, 3), dtype=np.float32)
    M_hard = np.zeros((N, 4, 11), dtype=np.float32)
    for i, ds in enumerate(dec_tuples):
        ql_hard[i, len(ds) - 2] = 1.0
        for j in range(4):
            M_hard[i, j, ds[j] if j < len(ds) else 10] = 1.0

    qlt = torch.from_numpy(ql_hard)
    Mt = torch.from_numpy(M_hard)
    if theta_override is not None:
        tht = torch.from_numpy(theta_override.astype(np.float32))
    else:
        tht = layout_net(torch.from_numpy(z_np.astype(np.float32)), qlt)

    w_slot, u_loc, v_loc = r023_exp1.compute_affine_slot_geometry(tht, qlt, 32, 64)
    grid = torch.stack([u_loc.reshape(N * 4, 32, 64), v_loc.reshape(N * 4, 32, 64)], dim=-1)
    tmpl_rep = templates10.unsqueeze(0).expand(N * 4, 10, 32, 20)
    sampled10 = F.grid_sample(tmpl_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(N, 4, 10, 32, 64)
    alpha = (w_slot.unsqueeze(2) * Mt[:, :, :10].view(N, 4, 10, 1, 1) * sampled10).sum(dim=(1, 2)).clamp(0.0, 1.0)
    A_np = alpha.numpy().astype(np.float64)[:, :, :, None]  # (N, 32, 64, 1)

    X_feat = np.concatenate([z_np, np.ones((N, 1), dtype=np.float64)], axis=1)
    pal = np.clip(X_feat @ palette_ridge["W_ridge_25x6"], 0.03, 0.97)
    c_ink = pal[:, 3:].reshape(N, 1, 1, 3)
    return A_np, c_ink, M_hard, ql_hard


def deterministic_ring_ghost_inpaint(R01: np.ndarray, A_np: np.ndarray, theta4_np: np.ndarray) -> np.ndarray:
    """`I5b` Zero-Training Deterministic Morphological Ghost-Removal Inpainter on frozen `R`:
    Identifies the active text bounding box + dilated glyph footprint in frozen `R01 (N, 32, 64, 3)` and fills it
    by smooth normalized Gaussian convolution from exterior non-text pixels of `R01` (`0` learned parameters!).
    """
    N = len(R01)
    ys = np.linspace(0.0, 1.0, 32)[None, :, None]
    xs = np.linspace(0.0, 1.0, 64)[None, None, :]
    cx = theta4_np[:, 0:1, None]
    cy = theta4_np[:, 1:2, None]
    wx = np.maximum(theta4_np[:, 2:3, None], 0.12)
    wy = np.maximum(theta4_np[:, 3:4, None], 0.15)
    box_hole = (np.abs(xs - cx) <= 1.06 * wx) & (np.abs(ys - cy) <= 1.06 * wy)

    out = np.empty_like(R01)
    for i in range(N):
        a_dil = ndimage.grey_dilation(A_np[i, :, :, 0], size=(5, 5)) > 0.06
        hole = box_hole[i] | a_dil
        valid = (~hole).astype(np.float64)
        if float(np.sum(valid)) < 24.0:
            valid[:] = 1.0
        w_blur = ndimage.gaussian_filter(valid, sigma=4.2, mode="nearest") + 1e-6
        inpainted = np.empty((32, 64, 3), dtype=np.float64)
        for c in range(3):
            num = ndimage.gaussian_filter(R01[i, :, :, c] * valid, sigma=4.2, mode="nearest")
            inpainted[:, :, c] = num / w_blur
        # Soft 1.5-px feather transition at hole boundary
        soft_h = ndimage.gaussian_filter(hole.astype(np.float64), sigma=1.2, mode="nearest")[:, :, None]
        out[i] = np.clip((1.0 - soft_h) * R01[i] + soft_h * inpainted, 0.0, 1.0)
    return out


def project_local_ring_contrast(
    B01: np.ndarray,
    A_np: np.ndarray,
    c_ink_base: np.ndarray,
    b_rgb_offset: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """Applies identical local ring luminance-contrast floor `kappa` (`Stage-3 Section 2.1`) to candidate ink RGB
    `c_cand = clip(c_ink_base + b_rgb_offset, 0.03, 0.97)` relative to local exterior ring mean of `B01`.
    Works identically for `I-5` (`B01 = R`), `I-5b` (`B01 = R_inpainted`), and `I-9` (`B01 = X_bg`).
    """
    N = len(B01)
    c_cand = np.clip(c_ink_base + b_rgb_offset.reshape(1, 1, 1, 3), 0.03, 0.97).copy()
    if kappa <= 1e-9:
        return c_cand

    w_luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    for i in range(N):
        a2d = A_np[i, :, :, 0]
        ring = (ndimage.grey_dilation(a2d, size=(7, 7)) > 0.06) & (a2d <= 0.06)
        if int(np.sum(ring)) >= 12:
            bg_mean = np.mean(B01[i][ring], axis=0)
        else:
            bg_mean = np.mean(B01[i], axis=(0, 1))
        l_bg = float(np.dot(bg_mean, w_luma))
        ci = c_cand[i, 0, 0]
        l_ink = float(np.dot(ci, w_luma))
        diff = l_ink - l_bg
        if abs(diff) < kappa:
            # Prefer preserving intended polarity if headroom allows; otherwise pick darker on bright bg, brighter on dark bg
            prefer_dark = (diff < 0.0 and l_bg - kappa >= 0.04) or (l_bg >= 0.50 and not (diff > 0.0 and l_bg + kappa <= 0.96))
            target_l = max(0.03, l_bg - kappa) if prefer_dark else min(0.97, l_bg + kappa)
            delta_l = target_l - l_ink
            c_cand[i, 0, 0] = np.clip(ci + delta_l, 0.03, 0.97)
    return c_cand


def fit_closed_form_4param_overlay_ols(
    B_ca: np.ndarray,
    A_ca: np.ndarray,
    C_ca: np.ndarray,
    X_gt_ca: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Exact Stage-3 Eq. (1) closed-form 4-parameter linear-MSE solver on `dev_cal`:
    `min_{lam, b_R, b_G, b_B} || B + lam * A * (C - B) + A * b - X_gt ||_2^2`.
    """
    Y = (X_gt_ca - B_ca).reshape(-1)
    D = (A_ca * (C_ca - B_ca)).reshape(-1, 1)
    N_pix = A_ca.shape[0] * A_ca.shape[1] * A_ca.shape[2]
    a_flat = A_ca.reshape(N_pix)
    Z_b = np.zeros((N_pix * 3, 3), dtype=np.float64)
    Z_b[0::3, 0] = a_flat
    Z_b[1::3, 1] = a_flat
    Z_b[2::3, 2] = a_flat
    Phi = np.concatenate([D, Z_b], axis=1)
    theta = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    lam_star = float(np.clip(theta[0], 0.0, 1.5))
    b_star = np.clip(theta[1:], -0.50, 0.50)
    return lam_star, b_star


def build_highfreq_residual_field(
    B01: np.ndarray,
    A_np: np.ndarray,
    C_ink: np.ndarray,
    sigma_blur: float,
) -> np.ndarray:
    """`I4` Zero-DC High-Frequency Glyph Residual `(A - G_sigma * A) * (C_ink - B_ring)`."""
    N = len(B01)
    H_res = np.empty_like(B01)
    for i in range(N):
        a2d = A_np[i, :, :, 0]
        a_low = ndimage.gaussian_filter(a2d, sigma=sigma_blur, mode="nearest")
        a_hf = (a2d - a_low)[:, :, None]
        ring = (ndimage.grey_dilation(a2d, size=(7, 7)) > 0.06) & (a2d <= 0.06)
        bg_m = np.mean(B01[i][ring], axis=0) if int(np.sum(ring)) >= 12 else np.mean(B01[i], axis=(0, 1))
        contrast_vec = C_ink[i, 0, 0] - bg_m
        if float(np.linalg.norm(contrast_vec)) < 0.35:
            l_bg = 0.299 * bg_m[0] + 0.587 * bg_m[1] + 0.114 * bg_m[2]
            contrast_vec = np.full(3, -0.55 if l_bg >= 0.50 else 0.55, dtype=np.float64)
        H_res[i] = a_hf * contrast_vec.reshape(1, 1, 3)
    return H_res


def calibrate_contrast_compositor_on_dev_cal(
    B_ca: np.ndarray,
    A_ca: np.ndarray,
    C_ca: np.ndarray,
    X_gt_ca: np.ndarray,
    R_ref_mse_whole: float,
    R_ref_mse_ink: float,
    gt_masks_ca: Dict[str, np.ndarray],
    teacher_a: nn.Module,
    ca_dec_strs: List[str],
    ca_true_strs: List[str],
    is_sroie_l34: bool,
) -> Dict[str, object]:
    """Identical `dev_cal` selection rule applied to `I-5` (`B = R`), `I-5b` (`B = R_inpainted`), and `I-9` (`B = X_bg`):
    Searches `(lam, kappa)` over `(OPACITY_CANDIDATES U {lam_ols}) x KAPPA_GRID` (with closed-form optimal RGB offset `b`
    at `kappa=0` or zero-mean residual offset), maximizing development `Teacher_A` `W_c` subject to whole-image AND
    ink-region pooled `PSNR` remaining within `-0.18 dB` of `I-0` (falling back to best Pareto trade-off `W_c - 8*max_drop_dB`
    if no grid point satisfies `-0.18 dB`). Zero access to any blind judge or `dev_eval`!
    """
    lam_ols, b_ols = fit_closed_form_4param_overlay_ols(B_ca, A_ca, C_ca, X_gt_ca)
    cand_lams = sorted({round(lam_ols, 4), *[float(x) for x in OPACITY_CANDIDATES]})
    d_eq_t = np.array([ca_dec_strs[i] == ca_true_strs[i] for i in range(len(ca_true_strs))], dtype=bool)
    s34_strs = [f"{v:03d}" for v in range(100, 1000)] + [f"{v:04d}" for v in range(1000, 10000)] if is_sroie_l34 else []

    @torch.inference_mode()
    def score_teacher_wc(u8_arr: np.ndarray) -> float:
        xt = torch.from_numpy(u8_arr).permute(0, 3, 1, 2).float() / 255.0
        lls, pls = [], []
        for xb in xt.split(256):
            ll, pl = teacher_a(xb)
            lls.append(ll.numpy().astype(np.float64))
            pls.append(pl.numpy().astype(np.float64))
        ll_np = np.concatenate(lls, axis=0)
        pl_np = np.concatenate(pls, axis=0)
        if is_sroie_l34:
            ll2 = ll_np[:, 1:3] - logsumexp(ll_np[:, 1:3], axis=1, keepdims=True)
            dg = pl_np[:, :, :10] - logsumexp(pl_np[:, :, :10], axis=2, keepdims=True)
            l_arr = np.array([len(s) for s in s34_strs], dtype=np.int32)
            d0 = np.array([int(s[0]) for s in s34_strs], dtype=np.int32)
            d1 = np.array([int(s[1]) for s in s34_strs], dtype=np.int32)
            d2 = np.array([int(s[2]) for s in s34_strs], dtype=np.int32)
            d3 = np.array([int(s[3]) if len(s) == 4 else 0 for s in s34_strs], dtype=np.int32)
            lp = ll2[:, l_arr - 3] + dg[:, 0, d0] + dg[:, 1, d1] + dg[:, 2, d2] + (l_arr == 4)[None, :] * dg[:, 3, d3]
            pr_strs = [s34_strs[int(k)] for k in np.argmax(lp, axis=1).tolist()]
        else:
            pL = np.argmax(ll_np, axis=1) + 2
            pD = np.argmax(pl_np[:, :, :10], axis=2)
            pr_strs = ["".join(str(int(pD[i, k])) for k in range(int(pL[i]))) for i in range(len(pL))]
        ok_on_dt = [pr_strs[i] == ca_dec_strs[i] for i in np.flatnonzero(d_eq_t).tolist()]
        return 100.0 * float(np.mean(ok_on_dt)) if ok_on_dt else 0.0

    psnr_ref_whole = -10.0 * math.log10(max(R_ref_mse_whole, 1e-12))
    psnr_ref_ink = -10.0 * math.log10(max(R_ref_mse_ink, 1e-12))

    best_feasible = None
    best_fallback = None
    grid_log = []
    ink_m = gt_masks_ca["ink"][:, :, :, None]
    ink_den = 3.0 * float(np.sum(ink_m))

    for kap in KAPPA_GRID:
        b_use = b_ols if kap == 0.0 else (0.35 * b_ols)
        c_proj = project_local_ring_contrast(B_ca, A_ca, C_ca, b_use, kap)
        for lam in cand_lams:
            x01 = np.clip(B_ca + lam * A_ca * (c_proj - B_ca), 0.0, 1.0)
            u8 = np.round(x01 * 255.0).astype(np.uint8)
            xf = u8.astype(np.float64) / 255.0
            diff2 = (xf - X_gt_ca) ** 2
            mse_w = float(np.mean(diff2))
            mse_i = float(np.sum(diff2 * ink_m) / max(ink_den, 1.0))
            pw = -10.0 * math.log10(max(mse_w, 1e-12))
            pi = -10.0 * math.log10(max(mse_i, 1e-12))
            wc_ta = score_teacher_wc(u8)
            drop_db = max(0.0, psnr_ref_whole - pw, psnr_ref_ink - pi)
            feasible = (pw >= psnr_ref_whole - 0.18) and (pi >= psnr_ref_ink - 0.18)
            rec = {
                "lambda": float(lam),
                "kappa": float(kap),
                "b_rgb": [float(v) for v in b_use.tolist()],
                "dev_cal_teacher_a_Wc_pct": round(wc_ta, 4),
                "dev_cal_psnr_pool_whole_db": round(pw, 4),
                "dev_cal_psnr_pool_ink_db": round(pi, 4),
                "feasible_within_0p18db": bool(feasible),
            }
            grid_log.append(rec)
            if feasible:
                key_f = (round(wc_ta, 4), round(pw + 0.5 * pi, 5))
                if best_feasible is None or key_f > best_feasible[0]:
                    best_feasible = (key_f, rec)
            key_fb = (round(wc_ta - 12.0 * drop_db, 4), round(pw, 5))
            if best_fallback is None or key_fb > best_fallback[0]:
                best_fallback = (key_fb, rec)

    chosen = best_feasible[1] if best_feasible is not None else best_fallback[1]  # type: ignore[index]
    return {
        "ols_4param_unconstrained": {"lambda_star": lam_ols, "b_rgb_star": [float(v) for v in b_ols.tolist()]},
        "locked_calibrated_params": chosen,
        "n_grid_evaluated": len(grid_log),
    }


def extract_gt_four_region_masks(x_gt_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Deterministic label-free reference segmentation of clean ground-truth target `x_gt_u8 (N, 32, 64, 3)`
    into an EXACT pairwise-disjoint 3-way partition `{ink, boundary_2px, background}` of `whole` (`32 x 64`):
      `ink + boundary_2px + background === 1` at every pixel!
    """
    N = len(x_gt_u8)
    x01 = x_gt_u8.astype(np.float64) / 255.0
    gray = 0.299 * x01[:, :, :, 0] + 0.587 * x01[:, :, :, 1] + 0.114 * x01[:, :, :, 2]

    ink = np.zeros((N, 32, 64), dtype=bool)
    bnd = np.zeros((N, 32, 64), dtype=bool)
    bg = np.zeros((N, 32, 64), dtype=bool)

    central_win = np.zeros((32, 64), dtype=bool)
    central_win[3:29, 4:60] = True
    struct_r2 = np.ones((5, 5), dtype=bool)  # radius-2 px Chebyshev 2-px boundary band

    for i in range(N):
        g = gray[i]
        loc_bg = ndimage.uniform_filter(g, size=9, mode="nearest")
        gx = ndimage.sobel(g, axis=1, mode="nearest")
        gy = ndimage.sobel(g, axis=0, mode="nearest")
        sal = np.abs(g - loc_bg) + 0.25 * np.hypot(gx, gy)
        thr = max(float(np.percentile(sal[central_win], 76.0)), 0.045)
        m_ink = (sal >= thr) & central_win
        if int(np.sum(m_ink)) < 32:
            thr2 = float(np.percentile(sal[central_win], 70.0))
            m_ink = (sal >= thr2) & central_win
        m_dil = ndimage.binary_dilation(m_ink, structure=struct_r2)
        m_bnd = m_dil & (~m_ink)
        m_bg = ~(m_ink | m_bnd)
        assert int(np.sum(m_ink)) + int(np.sum(m_bnd)) + int(np.sum(m_bg)) == 32 * 64
        ink[i] = m_ink
        bnd[i] = m_bnd
        bg[i] = m_bg

    return {
        "whole": np.ones((N, 32, 64), dtype=bool),
        "ink": ink,
        "boundary_2px": bnd,
        "background": bg,
    }


def compute_four_region_distortion(
    u8_pred: np.ndarray,
    u8_gt: np.ndarray,
    masks: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Computes exact 4-region pooled-MSE, `PSNR_pool`, `PSNR_mean`, and verifies partition conservation `< 1e-14`."""
    xp = u8_pred.astype(np.float64) / 255.0
    xg = u8_gt.astype(np.float64) / 255.0
    sq = np.mean((xp - xg) ** 2, axis=3)  # (N, 32, 64) channel-averaged squared error in [0, 1]

    summary: Dict[str, float] = {}
    per_item_num: Dict[str, np.ndarray] = {}
    per_item_den: Dict[str, np.ndarray] = {}

    tot_pix = float(sq.size)
    for rname in ("whole", "ink", "boundary_2px", "background"):
        m = masks[rname]
        num_i = np.sum(sq * m, axis=(1, 2))
        den_i = np.maximum(np.sum(m, axis=(1, 2)).astype(np.float64), 1.0)
        mse_pool = float(np.sum(num_i) / np.sum(m))
        psnr_pool = -10.0 * math.log10(max(mse_pool, 1e-12))
        mse_each = np.maximum(num_i / den_i, 1e-10)
        psnr_mean = float(np.mean(-10.0 * np.log10(mse_each)))
        summary[f"mse_pool_{rname}"] = mse_pool
        summary[f"psnr_pool_{rname}_db"] = psnr_pool
        summary[f"psnr_mean_{rname}_db"] = psnr_mean
        summary[f"pixel_share_{rname}_pct"] = 100.0 * float(np.sum(m)) / tot_pix
        per_item_num[rname] = num_i
        per_item_den[rname] = np.sum(m, axis=(1, 2)).astype(np.float64)

    # Verify exact partition conservation `MSE_whole == sum_r share_r * MSE_r`
    mse_reconstructed = sum(
        (summary[f"pixel_share_{r}_pct"] / 100.0) * summary[f"mse_pool_{r}"]
        for r in ("ink", "boundary_2px", "background")
    )
    part_err = abs(summary["mse_pool_whole"] - mse_reconstructed)
    assert part_err < 1e-14, f"4-region MSE partition conservation error: {part_err}"
    summary["partition_conservation_abs_err"] = part_err
    return summary, {
        **{f"num_{k}": v for k, v in per_item_num.items()},
        **{f"den_{k}": v for k, v in per_item_den.items()},
    }


def compute_5cell_from_strings(
    true_strs: List[str],
    dec_strs: List[str],
    read_strs: List[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, int | float]]:
    N = len(true_strs)
    dt = np.array([dec_strs[i] == true_strs[i] for i in range(N)], dtype=bool)
    dn = ~dt
    rd = np.array([read_strs[i] == dec_strs[i] for i in range(N)], dtype=bool)
    rt = np.array([read_strs[i] == true_strs[i] for i in range(N)], dtype=bool)

    c_dt_rd = int(np.sum(dt & rd))
    c_dt_rn = int(np.sum(dt & (~rd)))
    c_dn_rt = int(np.sum(dn & rt))
    c_dn_rd = int(np.sum(dn & rd))
    c_dn_ro = int(np.sum(dn)) - c_dn_rt - c_dn_rd
    assert c_dt_rd + c_dt_rn + c_dn_rt + c_dn_rd + c_dn_ro == N and c_dn_ro >= 0

    p_rx = (c_dt_rd + c_dt_rn) / float(N)
    wc = c_dt_rd / max(c_dt_rd + c_dt_rn, 1)
    u_resc = c_dn_rt / max(c_dn_rt + c_dn_rd + c_dn_ro, 1)
    w_wrong = c_dn_rd / max(c_dn_rt + c_dn_rd + c_dn_ro, 1)
    em_vis = (c_dt_rd + c_dn_rt) / float(N)
    res_err = abs(em_vis - (p_rx * wc + (1.0 - p_rx) * u_resc))
    assert res_err < 1e-14

    vecs = {
        "d_eq_t": dt.astype(np.float64),
        "d_ne_t": dn.astype(np.float64),
        "r_eq_t": rt.astype(np.float64),
        "r_eq_d": rd.astype(np.float64),
        "dt_and_rd": (dt & rd).astype(np.float64),
        "dn_and_rt": (dn & rt).astype(np.float64),
        "dn_and_rd": (dn & rd).astype(np.float64),
    }
    stats = {
        "n_items": N,
        "count_D_eq_T_and_R_eq_D": c_dt_rd,
        "count_D_eq_T_and_R_ne_D": c_dt_rn,
        "count_D_ne_T_and_R_eq_T": c_dn_rt,
        "count_D_ne_T_and_R_eq_D": c_dn_rd,
        "count_D_ne_T_and_R_other": c_dn_ro,
        "decoded_msg_em_pct": 100.0 * p_rx,
        "blind_pixel_em_pct": 100.0 * em_vis,
        "W_c_pct": 100.0 * wc,
        "U_rescue_pct": 100.0 * u_resc,
        "W_wrong_pct": 100.0 * w_wrong,
        "C_decision_fidelity_pct": 100.0 * float(np.mean(rd)),
        "H_copy_unconditional_pct": 100.0 * (c_dn_rd / float(N)),
        "identity_residual_abs": res_err,
    }
    return vecs, stats


# ---------------------------------------------------------------------------
# 4. Cluster Bootstrap Ratio Contrasts, Pooled-PSNR Delta CIs, and `80%` Absorption `C_80`
# ---------------------------------------------------------------------------
def build_cluster_weight_matrix(cluster_ids: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED_BOOT_20K) -> np.ndarray:
    uniq_c = np.unique(cluster_ids)
    n_c = len(uniq_c)
    c_to_pos = {int(c): i for i, c in enumerate(uniq_c.tolist())}
    item_c = np.array([c_to_pos[int(c)] for c in cluster_ids.tolist()], dtype=np.int32)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c), dtype=np.int32)
    mult = np.zeros((n_boot, n_c), dtype=np.float64)
    for b in range(n_boot):
        mult[b] = np.bincount(draws[b], minlength=n_c).astype(np.float64)
    return mult[:, item_c]


def boot_ratio_diff_and_c80(
    num_P: np.ndarray,
    num_A: np.ndarray,
    num_R: np.ndarray,
    den: np.ndarray,
    w_boot: np.ndarray,
    scale: float = 100.0,
    margin_gt: float = 0.0,
) -> Dict[str, object]:
    """Paired cluster-bootstrap difference `(U_P - U_A)` (testing `> margin_gt`) AND Stage-3 `80%` absorption
    `C_80 = (U_A - U_R) - 0.8 * (U_P - U_R)`.
    """
    den_sum = max(float(np.sum(den)), 1e-12)
    uP = scale * float(np.sum(num_P)) / den_sum
    uA = scale * float(np.sum(num_A)) / den_sum
    uR = scale * float(np.sum(num_R)) / den_sum

    b_den = np.maximum(w_boot @ den, 1e-12)
    b_uP = scale * (w_boot @ num_P) / b_den
    b_uA = scale * (w_boot @ num_A) / b_den
    b_uR = scale * (w_boot @ num_R) / b_den

    b_diff_PA = b_uP - b_uA
    lo_d, hi_d = np.quantile(b_diff_PA, [0.025, 0.975])
    lo95_1s = float(np.quantile(b_diff_PA, 0.05))
    p_gt_margin = float((np.sum(b_diff_PA <= margin_gt) + 1.0) / (len(b_diff_PA) + 1.0))

    b_c80 = (b_uA - b_uR) - 0.80 * (b_uP - b_uR)
    c80_pt = (uA - uR) - 0.80 * (uP - uR)
    c80_lo95_1s = float(np.quantile(b_c80, 0.05))
    c80_ci95 = [float(np.quantile(b_c80, 0.025)), float(np.quantile(b_c80, 0.975))]
    abs_frac = (uA - uR) / (uP - uR) if abs(uP - uR) > 1e-9 else 0.0
    return {
        "U_P": uP,
        "U_A": uA,
        "U_R": uR,
        "delta_P_minus_A": uP - uA,
        "delta_P_minus_A_ci95": [float(lo_d), float(hi_d)],
        "delta_P_minus_A_lower95_1sided": lo95_1s,
        "p_boot_P_minus_A_gt_margin": p_gt_margin,
        "margin_tested": margin_gt,
        "C80_point": c80_pt,
        "C80_ci95": c80_ci95,
        "C80_lower95_1sided": c80_lo95_1s,
        "assassin_absorption_fraction": abs_frac,
        "absorbed_80pct_statistically": bool(c80_lo95_1s >= 0.0),
    }


def boot_pooled_psnr_diff(
    num_mse_P: np.ndarray,
    num_mse_Ref: np.ndarray,
    den_pix: np.ndarray,
    w_boot: np.ndarray,
    noninferiority_db: float = -0.20,
) -> Dict[str, object]:
    """Paired cluster-bootstrap CI & one-sided non-inferiority p-value on `PSNR_pool(P) - PSNR_pool(Ref)`."""
    mseP = float(np.sum(num_mse_P) / np.sum(den_pix))
    mseR = float(np.sum(num_mse_Ref) / np.sum(den_pix))
    psnrP = -10.0 * math.log10(max(mseP, 1e-12))
    psnrR = -10.0 * math.log10(max(mseR, 1e-12))

    b_den = np.maximum(w_boot @ den_pix, 1.0)
    b_mseP = np.maximum((w_boot @ num_mse_P) / b_den, 1e-12)
    b_mseR = np.maximum((w_boot @ num_mse_Ref) / b_den, 1e-12)
    b_dpsnr = -10.0 * np.log10(b_mseP) - (-10.0 * np.log10(b_mseR))
    lo95, hi95 = np.quantile(b_dpsnr, [0.025, 0.975])
    lo95_1s = float(np.quantile(b_dpsnr, 0.05))
    p_gt_noninf = float((np.sum(b_dpsnr <= noninferiority_db) + 1.0) / (len(b_dpsnr) + 1.0))
    return {
        "psnr_P_db": psnrP,
        "psnr_Ref_db": psnrR,
        "delta_psnr_db": psnrP - psnrR,
        "ci95_db": [float(lo95), float(hi95)],
        "lower95_1sided_db": lo95_1s,
        "noninferiority_floor_db": noninferiority_db,
        "p_boot_gt_floor": p_gt_noninf,
    }


# ---------------------------------------------------------------------------
# 5. Dataset-Specific Phase A Training & Calibration Builder (`DS-057` & `DS-058 Native`)
# ---------------------------------------------------------------------------
def build_ds057_phase_a(r001_reader: nn.Module) -> Dict[str, object]:
    tr_raw = r021_exp1.load_wp_pool("dev_train")
    ca_pool = r021_exp1.load_wp_pool("dev_cal")
    m_tr_l24 = (tr_raw["plate_lens"] >= 2) & (tr_raw["plate_lens"] <= 4)
    tr_pool = {k: v[m_tr_l24].copy() for k, v in tr_raw.items()}

    vocab = r021_exp1.StringVocabulary11100()
    decoders = r022_exp1.BayesStringDecoders11100(vocab)
    true_idx_tr = np.array(
        [vocab.str_to_idx[tuple(int(x) for x in tr_pool["plate_digits_padded"][m, : int(tr_pool["plate_lens"][m])].tolist())] for m in range(len(tr_pool["plate_lens"]))],
        dtype=np.int32,
    )
    true_idx_ca = np.array(
        [vocab.str_to_idx[tuple(int(x) for x in ca_pool["plate_digits_padded"][m, : int(ca_pool["plate_lens"][m])].tolist())] for m in range(len(ca_pool["plate_lens"]))],
        dtype=np.int32,
    )
    ca_true_tuples = [vocab.strings[int(i)] for i in true_idx_ca.tolist()]
    ca_true_strs = ["".join(map(str, t)) for t in ca_true_tuples]

    x_tr_t = torch.from_numpy(tr_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    x_ca_t = torch.from_numpy(ca_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    L_tr_012 = torch.from_numpy(tr_pool["plate_lens"] - 2).long()
    Y_tr_pad4 = torch.from_numpy(tr_pool["plate_digits_padded"][:, :4]).long()

    F_tr = r021_exp1.extract_fc_tokens(r001_reader, x_tr_t)
    F_ca = r021_exp1.extract_fc_tokens(r001_reader, x_ca_t)

    # 5-fold plate-grouped OOF
    oof_log_ptx = np.zeros((len(x_tr_t), vocab.N), dtype=np.float64)
    rng_kf = np.random.default_rng(r024_exp1.SEED_READER)
    folds = list(np.array_split(rng_kf.permutation(len(x_tr_t)), 5))
    for fi, val_idx in enumerate(folds):
        tr_m = np.ones(len(x_tr_t), dtype=bool)
        tr_m[val_idx] = False
        g_f = r021_exp1.WholePlateGrammar11100(vocab, tr_pool["plate_lens"][tr_m], tr_pool["plate_digits_padded"][tr_m, :4])
        sub_h = r021_exp1.train_seq_head(F_tr[tr_m], L_tr_012[tr_m], Y_tr_pad4[tr_m], r024_exp1.SEED_READER + 10 + fi, epochs=42)
        with torch.inference_mode():
            ll_v, pl_v = [t.numpy().astype(np.float64) for t in sub_h(F_tr[val_idx])]
        lp_v = r021_exp1.logits_to_11100_loglik(ll_v, pl_v, vocab) + 0.35 * g_f.log_p_seq[None, :]
        lp_v -= logsumexp(lp_v, axis=1, keepdims=True)
        oof_log_ptx[val_idx] = lp_v

    oof_q_tr = np.exp(oof_log_ptx)
    oof_pred_idx = oof_q_tr.argmax(axis=1).astype(np.int32)
    oof_trans = r022_exp1.FactorizedOOFStringTransition11100(vocab, true_idx_tr, oof_pred_idx)
    M_tr_oof_np = (oof_q_tr @ decoders.I_pad4).reshape(len(x_tr_t), 4, 11)
    ql_tr_oof_np = oof_q_tr @ decoders.I_len3

    M_tr_hard_oof = np.zeros_like(M_tr_oof_np, dtype=np.float32)
    ql_tr_hard_oof = np.zeros_like(ql_tr_oof_np, dtype=np.float32)
    for i, idx_p in enumerate(oof_pred_idx.tolist()):
        ds = vocab.strings[int(idx_p)]
        ql_tr_hard_oof[i, len(ds) - 2] = 1.0
        for j in range(4):
            M_tr_hard_oof[i, j, ds[j] if j < len(ds) else 10] = 1.0

    gf16_mul = r021_codes.build_gf16_mul_table()
    _, cb_16_256 = r021_codes.build_nordstrom_robinson_16_256()
    smap_c3 = np.array([int(r022_codes.hash_c3_double_gf16_mds_256(s, gf16_mul)) for s in vocab.strings], dtype=np.int32)
    T_oof_c3 = oof_trans.project_static_maps({"C3": (256, smap_c3)})["C3"]

    grammar = r021_exp1.WholePlateGrammar11100(vocab, tr_pool["plate_lens"], tr_pool["plate_digits_padded"][:, :4])
    seq_head = r021_exp1.train_seq_head(F_tr, L_tr_012, Y_tr_pad4, r024_exp1.SEED_READER, epochs=48)
    teacher_a = r021_exp1.train_wholeplate_blind_reader(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)
    enc24, sdec24, _ = r021_exp1.train_wholeplate_codec24(F_tr, x_tr_t, L_tr_012, Y_tr_pad4, teacher_a)

    low_tr = F.adaptive_avg_pool2d(x_tr_t, (8, 16)).flatten(1)
    low_ca = F.adaptive_avg_pool2d(x_ca_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        z_tr = enc24(F_tr, low_tr).numpy().astype(np.float64)
        z_ca = enc24(F_ca, low_ca).numpy().astype(np.float64)
        ll_ca_tx, pl_ca_tx = [t.numpy().astype(np.float64) for t in seq_head(F_ca)]
    z_tr *= math.sqrt(24.0) / np.linalg.norm(z_tr, axis=1, keepdims=True)
    z_ca *= math.sqrt(24.0) / np.linalg.norm(z_ca, axis=1, keepdims=True)
    score24 = r021_exp1.train_wholeplate_score24(z_tr, tr_pool["plate_lens"] - 2, tr_pool["plate_digits_padded"][:, :4], steps=2400)

    z_tr_t = torch.from_numpy(z_tr.astype(np.float32))
    theta_gt_tr, fg_tr_t = r023_exp1.extract_self_supervised_ink_moments(x_tr_t)
    layout_net = r023_exp1.train_rx_layout_predictor(
        z_tr_t, torch.from_numpy(ql_tr_oof_np.astype(np.float32)), theta_gt_tr, seed=r024_exp1.SEED_LAYOUT
    )
    palette_ridge = r024_exp1.fit_direct_typesetter_palette_ridge(z_tr, x_tr_t, fg_tr_t)

    # Load exact frozen `R022` `B=24 C3 (16+8)` `dev_cal` likelihood calibration (`0` frontend retuning!)
    r22_lock = json.loads((R022_EXP1_DIR / "results" / "dev_cal_selection_lock.json").read_text(encoding="utf-8"))
    assert r22_lock.get("locked_before_dev_eval_touch") is True
    r22_arms = r22_lock["locked_arm_hyperparameters"]
    op_c1_lock = dict(r22_arms["B24__C1_Fading_BurstErasure__C3_ControlNR16_DoubleGF16_MDS_16D"])
    op_c0_lock = dict(r22_arms["B24__C0_AWGN__C3_ControlNR16_DoubleGF16_MDS_16D"])

    def fit_or_eval_frontend_channel(
        z_in: np.ndarray,
        ll_tx: np.ndarray,
        pl_tx: np.ndarray,
        is_fading: bool,
        op_lock: Dict[str, object],
        ch_seed: int,
        cal_bundle: Dict[str, object] | None = None,
    ) -> Dict[str, object]:
        lp_tx = r021_exp1.logits_to_11100_loglik(ll_tx, pl_tx, vocab) + 0.35 * grammar.log_p_seq[None, :]
        lp_tx -= logsumexp(lp_tx, axis=1, keepdims=True)
        ptx = np.exp(lp_tx)
        tx_idx = ptx.argmax(axis=1).astype(np.int32)
        prot_c, vis_c = r021_exp1.physical_placement_coords(24, 16)
        ep = round(float(op_lock["E_prot"]), 4)
        ev_rem = round(24.0 - ep, 4)
        best_al = float(op_lock["alpha_prot"])
        best_pm_tx = bool(op_lock["tx_posterior_marginal"])
        best_lam = float(op_lock["rx_mbr_lambda"])

        ch = r021_exp1.simulate_plate_channel(len(z_in), 24, is_fading, ch_seed)
        if cal_bundle is None:
            pca_p = r021_exp1.fit_pca24_subspace(z_tr, 8, ev_rem)
        else:
            pca_p = cal_bundle["pca_p"]  # type: ignore[assignment]

        pr_v = (z_in - pca_p["center"]) @ pca_p["axes"]  # type: ignore[index]
        u_v = pr_v * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_v, axis=1, keepdims=True), 1e-8))
        scb = cb_16_256 * math.sqrt(ep / 16.0)
        if best_pm_tx:
            oh = np.zeros((vocab.N, 256), dtype=np.float64)
            oh[np.arange(vocab.N), smap_c3] = 1.0
            m_tx = (ptx @ oh).argmax(axis=1).astype(np.int32)
        else:
            m_tx = smap_c3[tx_idx].astype(np.int32)

        x_frame = np.zeros((len(z_in), 24), dtype=np.float64)
        x_frame[:, prot_c] = scb[m_tx]
        x_frame[:, vis_c] = u_v
        e_tot = np.sum(x_frame ** 2, axis=1)
        e_err = float(np.max(np.abs(e_tot - 24.0)))
        ep_err = float(np.max(np.abs(np.sum(x_frame[:, prot_c] ** 2, axis=1) - ep)))
        ev_err = float(np.max(np.abs(np.sum(x_frame[:, vis_c] ** 2, axis=1) - ev_rem)))
        assert e_err < 1e-11 and ep_err < 1e-11 and ev_err < 1e-11

        yv = ch["H"][:, vis_c] * u_v + ch["noise"][:, vis_c]
        zm, zu = r021_exp1.reconstruct_visual_latents24(yv, ch["H"][:, vis_c], ch["sigma"], pca_p, score24)  # type: ignore[arg-type]
        evm = r021_exp1.eval_latent_seq24(zm, sdec24)
        evu = r021_exp1.eval_latent_seq24(zu, sdec24)
        snrv = np.mean((ch["H"][:, vis_c] / ch["sigma"][:, None]) ** 2, axis=1)
        sige = np.clip(1.0 / np.sqrt(np.maximum(snrv * (8.0 / 24.0), 0.14)), 0.35, 1.35)
        if cal_bundle is None:
            cal_v = r021_exp1.fit_visual_11100_calibrator(
                evm["ll_src"], evm["pl_src"], evu["ll_src"], evu["pl_src"], snrv, true_idx_ca, vocab, grammar
            )
        else:
            cal_v = cal_bundle["cal_v"]
        lpv = r021_exp1.apply_visual_11100_calibrator(
            evm["ll_src"], evm["pl_src"], evu["ll_src"], evu["pl_src"], snrv, cal_v, vocab, grammar  # type: ignore[arg-type]
        )

        yp = ch["H"][:, prot_c] * scb[m_tx] + ch["noise"][:, prot_c]
        lch = -np.sum((yp[:, None, :] - ch["H"][:, prot_c][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch["sigma"][:, None] ** 2))
        lch -= np.max(lch, axis=1, keepdims=True)
        tot_lp = lpv + best_al * np.log(np.clip(np.exp(lch) @ T_oof_c3.T, 1e-25, None))
        q_post = np.exp(tot_lp - logsumexp(tot_lp, axis=1, keepdims=True))
        exp_pad4 = decoders.precompute_expected_pad4_match(q_post)
        dec_idx = decoders.decode_joint_mbr(q_post, exp_pad4, best_lam)
        dec_tuples = [vocab.strings[int(k)] for k in dec_idx.tolist()]
        dec_strs = ["".join(map(str, t)) for t in dec_tuples]

        cond47 = r021_exp1.string_posteriors_to_cond47(q_post, vocab)
        z_den = r021_exp1.sample_score24(score24, zm, np.ones((len(z_in), 24)), sige, cond47, 1.0, zm)
        return {
            "z_den": z_den,
            "dec_tuples": dec_tuples,
            "dec_strs": dec_strs,
            "pca_p": pca_p,
            "cal_v": cal_v,
            "energy_audit": {
                "n_frames": int(len(x_frame)),
                "b_dim_symbols": 24,
                "d_prot_symbols": 16,
                "d_vis_symbols": 8,
                "E_prot": ep,
                "E_vis": ev_rem,
                "measured_mean_energy": float(np.mean(e_tot)),
                "max_abs_frame_energy_err": e_err,
                "max_abs_prot_energy_err": ep_err,
                "max_abs_vis_energy_err": ev_err,
            },
        }

    print("[R025-EXP1 DS-057 Phase A] Training I0 (T_HardMBR), I6 (4x LossSweep), I7 (TextBoost), I8/I9 (DedicatedBg)...", flush=True)
    r_i0 = r024_exp1.train_regime_matched_renderer(
        "glyph_canvas", "hard_mbr", teacher_a, x_tr_t, fg_tr_t, z_tr_t,
        M_tr_oof_np, ql_tr_oof_np, M_tr_hard_oof, ql_tr_hard_oof, M_tr_hard_oof, ql_tr_hard_oof,
        L_tr_012, Y_tr_pad4, layout_net, r024_exp1.SEED_RENDER_R024 + 11, epochs=36, lambda_ce=0.15,
    )
    r_i6_sweep = {}
    for li, lce in enumerate(LAMBDA_CE_SWEEP):
        r_i6_sweep[str(lce)] = train_weighted_joint_or_textboost_renderer(
            "glyph_canvas", teacher_a, x_tr_t, fg_tr_t, z_tr_t, M_tr_hard_oof, ql_tr_hard_oof,
            L_tr_012, Y_tr_pad4, layout_net, SEED_EXP1_DS057 + 20 + li, epochs=34, lambda_ce=lce, fg_extra_weight=2.0,
        )
    r_i7 = train_weighted_joint_or_textboost_renderer(
        "textboost", teacher_a, x_tr_t, fg_tr_t, z_tr_t, M_tr_hard_oof, ql_tr_hard_oof,
        L_tr_012, Y_tr_pad4, layout_net, SEED_EXP1_DS057 + 40, epochs=34, lambda_ce=1.20, fg_extra_weight=2.0,
    )
    bg_dec = train_dedicated_bg_decoder(
        x_tr_t, fg_tr_t, z_tr_t, ql_tr_oof_np, layout_net, SEED_EXP1_DS057 + 60, epochs=36
    )

    # Gate I-4 Controlled Target-Translation Uncertainty Renderers (`sigma in {0.0, 0.5, 1.0, 2.0} px`)
    print("[R025-EXP1 DS-057 Phase A] Training Gate I-4 controlled translation-jitter joint renderers (sigma in {0, 0.5, 1, 2} px)...", flush=True)
    jitter_joint_models: Dict[str, nn.Module] = {}
    for si, sig_px in enumerate(JITTER_SIGMA_PX_GRID):
        torch.manual_seed(SEED_EXP1_DS057 + 80 + si)
        gen_j = torch.Generator().manual_seed(SEED_EXP1_DS057 + 80 + si)
        mj = r023_exp1.ConditionalWholePlateRenderer(mode="glyph_canvas")
        ema_j = copy.deepcopy(mj).eval().requires_grad_(False)
        M_true = F.one_hot(Y_tr_pad4, num_classes=11).float()
        ql_true = F.one_hot(L_tr_012, num_classes=3).float()
        M_oof_t = torch.from_numpy(M_tr_hard_oof.astype(np.float32))
        ql_oof_t = torch.from_numpy(ql_tr_hard_oof.astype(np.float32))
        opt_j = torch.optim.AdamW(mj.parameters(), lr=2.8e-3, weight_decay=1e-4)
        sched_j = torch.optim.lr_scheduler.OneCycleLR(opt_j, max_lr=2.8e-3, epochs=26, steps_per_epoch=math.ceil(len(x_tr_t) / 128), pct_start=0.14)
        for _ in range(26):
            mj.train()
            for idx in torch.randperm(len(x_tr_t), generator=gen_j).split(128):
                opt_j.zero_grad(set_to_none=True)
                zb = z_tr_t[idx]
                zn = F.normalize(zb + torch.randn(zb.shape, generator=gen_j) * (torch.rand((len(idx), 1), generator=gen_j) * 0.95), dim=1) * math.sqrt(24.0)
                use_oof = (torch.rand((len(idx), 1, 1), generator=gen_j) < 0.35).float()
                Min = (1.0 - use_oof) * M_true[idx] + use_oof * M_oof_t[idx]
                qlin = (1.0 - use_oof.squeeze(-1)) * ql_true[idx] + use_oof.squeeze(-1) * ql_oof_t[idx]
                th_noisy = theta_gt_tr[idx].clone()
                if sig_px > 0.0:
                    th_noisy[:, 0] = (th_noisy[:, 0] + torch.randn(len(idx), generator=gen_j) * (sig_px / 64.0)).clamp(0.22, 0.78)
                    th_noisy[:, 1] = (th_noisy[:, 1] + torch.randn(len(idx), generator=gen_j) * (sig_px / 32.0)).clamp(0.26, 0.74)
                xh = mj(zn, Min, qlin, th_noisy)
                loss_j = r023_exp1.multiscale_pixel_and_edge_loss(xh, x_tr_t[idx], fg_tr_t[idx])
                llt, plt = teacher_a(xh)
                lce = F.cross_entropy(llt, L_tr_012[idx]) + 0.35 * sum(F.cross_entropy(plt[:, k], Y_tr_pad4[idx, k]) for k in range(4))
                (loss_j + 0.15 * lce).backward()
                opt_j.step()
                sched_j.step()
                with torch.no_grad():
                    for pe, pm in zip(ema_j.parameters(), mj.parameters()):
                        pe.lerp_(pm, 0.08)
                    for be, bm in zip(ema_j.buffers(), mj.buffers()):
                        be.copy_(bm)
        jitter_joint_models[str(sig_px)] = ema_j.eval().requires_grad_(False)

    # Calibrate `I3`, `I4`, `I5`, `I5b`, `I6`, `I9` strictly on `dev_cal` (`C1`)!
    fe_ca_c1 = fit_or_eval_frontend_channel(z_ca, ll_ca_tx, pl_ca_tx, True, op_c1_lock, r024_exp1.SEED_MAIN + 24 * 10 + 200 + 1, None)
    fe_ca_c0 = fit_or_eval_frontend_channel(z_ca, ll_ca_tx, pl_ca_tx, False, op_c0_lock, r024_exp1.SEED_MAIN + 24 * 10 + 100 + 1, None)
    x_gt_ca_u8 = ca_pool["wholeplate_rgb32x64"]
    x_gt_ca_01 = x_gt_ca_u8.astype(np.float64) / 255.0
    gt_masks_ca = extract_gt_four_region_masks(x_gt_ca_u8)

    A_ca, C_ca, M_hard_ca, ql_hard_ca = build_hard_glyph_alpha_and_ink(
        fe_ca_c1["z_den"], fe_ca_c1["dec_tuples"], layout_net, r_i0.templates10, palette_ridge  # type: ignore[arg-type]
    )
    with torch.inference_mode():
        zt_ca = torch.from_numpy(fe_ca_c1["z_den"].astype(np.float32))  # type: ignore[union-attr]
        Mt_ca = torch.from_numpy(M_hard_ca)
        qlt_ca = torch.from_numpy(ql_hard_ca)
        tht_ca = layout_net(zt_ca, qlt_ca)
        R_ca_u8 = (r_i0(zt_ca, Mt_ca, qlt_ca, tht_ca).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
        ql_bg_prior_ca = torch.from_numpy(np.mean(ql_tr_oof_np, axis=0, keepdims=True).astype(np.float32)).expand(len(zt_ca), 3)
        Xbg_ca_u8 = (bg_dec(zt_ca, layout_net(zt_ca, ql_bg_prior_ca)).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)

    R_ca_01 = R_ca_u8.astype(np.float64) / 255.0
    Xbg_ca_01 = Xbg_ca_u8.astype(np.float64) / 255.0
    R_inp_ca_01 = deterministic_ring_ghost_inpaint(R_ca_01, A_ca, tht_ca.numpy().astype(np.float64))

    dist_R_ca, _ = compute_four_region_distortion(R_ca_u8, x_gt_ca_u8, gt_masks_ca)

    # Fit `I3` (4-param OLS), `I4` (1-param high-freq residual), `I5`, `I5b`, `I9`, and select `I6` on `dev_cal`!
    lam_i3, b_i3 = fit_closed_form_4param_overlay_ols(R_ca_01, A_ca, C_ca, x_gt_ca_01)
    best_i4 = None
    for sig_hf in (1.0, 1.5, 2.0):
        H_ca = build_highfreq_residual_field(R_ca_01, A_ca, C_ca, sig_hf)
        gam_ols = float(np.clip(np.sum(H_ca * (x_gt_ca_01 - R_ca_01)) / max(float(np.sum(H_ca ** 2)), 1e-12), 0.25, 1.80))
        for gam_c in sorted({round(gam_ols, 4), 0.65, 0.95, 1.25}):
            u8_c = np.round(np.clip(R_ca_01 + gam_c * H_ca, 0.0, 1.0) * 255.0).astype(np.uint8)
            mse_c = float(np.mean((u8_c.astype(np.float64) / 255.0 - x_gt_ca_01) ** 2))
            if best_i4 is None or mse_c < best_i4[0]:
                best_i4 = (mse_c, {"sigma_blur": sig_hf, "gamma_star": gam_c, "gamma_unclipped_ols": gam_ols})

    cal_i5 = calibrate_contrast_compositor_on_dev_cal(
        R_ca_01, A_ca, C_ca, x_gt_ca_01, dist_R_ca["mse_pool_whole"], dist_R_ca["mse_pool_ink"],
        gt_masks_ca, teacher_a, fe_ca_c1["dec_strs"], ca_true_strs, False  # type: ignore[arg-type]
    )
    cal_i5b = calibrate_contrast_compositor_on_dev_cal(
        R_inp_ca_01, A_ca, C_ca, x_gt_ca_01, dist_R_ca["mse_pool_whole"], dist_R_ca["mse_pool_ink"],
        gt_masks_ca, teacher_a, fe_ca_c1["dec_strs"], ca_true_strs, False  # type: ignore[arg-type]
    )
    cal_i9 = calibrate_contrast_compositor_on_dev_cal(
        Xbg_ca_01, A_ca, C_ca, x_gt_ca_01, dist_R_ca["mse_pool_whole"], dist_R_ca["mse_pool_ink"],
        gt_masks_ca, teacher_a, fe_ca_c1["dec_strs"], ca_true_strs, False  # type: ignore[arg-type]
    )

    # Select best `I6` loss-weight point on `dev_cal` (`Teacher_A` W_c vs PSNR_pool_whole within -0.25 dB of I0)
    i6_cal_records = {}
    d_eq_t_ca = np.array([fe_ca_c1["dec_strs"][i] == ca_true_strs[i] for i in range(len(ca_true_strs))], dtype=bool)  # type: ignore[index]
    best_i6_key = str(LAMBDA_CE_SWEEP[0])
    best_i6_util = -1e9
    for lk, mod_i6 in r_i6_sweep.items():
        with torch.inference_mode():
            u8_6 = (mod_i6(zt_ca, Mt_ca, qlt_ca, tht_ca).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
            xt6 = torch.from_numpy(u8_6).permute(0, 3, 1, 2).float() / 255.0
            ll6, pl6 = teacher_a(xt6)
        pL6 = ll6.argmax(1).numpy() + 2
        pD6 = pl6[:, :, :10].argmax(2).numpy()
        pr6 = ["".join(str(int(pD6[i, k])) for k in range(int(pL6[i]))) for i in range(len(pL6))]
        wc6 = 100.0 * float(np.mean([pr6[i] == fe_ca_c1["dec_strs"][i] for i in np.flatnonzero(d_eq_t_ca).tolist()]))  # type: ignore[index]
        d6, _ = compute_four_region_distortion(u8_6, x_gt_ca_u8, gt_masks_ca)
        drop6 = max(0.0, dist_R_ca["psnr_pool_whole_db"] - d6["psnr_pool_whole_db"])
        util6 = wc6 - 12.0 * max(0.0, drop6 - 0.15)
        i6_cal_records[lk] = {
            "dev_cal_teacher_a_Wc_pct": round(wc6, 4),
            "dev_cal_psnr_pool_whole_db": round(d6["psnr_pool_whole_db"], 4),
            "dev_cal_psnr_pool_ink_db": round(d6["psnr_pool_ink_db"], 4),
        }
        if util6 > best_i6_util:
            best_i6_util = util6
            best_i6_key = lk

    return {
        "vocab": vocab,
        "decoders": decoders,
        "grammar": grammar,
        "seq_head": seq_head,
        "teacher_a": teacher_a,
        "enc24": enc24,
        "sdec24": sdec24,
        "score24": score24,
        "layout_net": layout_net,
        "palette_ridge": palette_ridge,
        "ql_bg_prior_vec": np.mean(ql_tr_oof_np, axis=0, keepdims=True).astype(np.float32),
        "fit_or_eval_frontend_channel": fit_or_eval_frontend_channel,
        "fe_ca_c1": fe_ca_c1,
        "fe_ca_c0": fe_ca_c0,
        "op_c1_lock": op_c1_lock,
        "op_c0_lock": op_c0_lock,
        "models": {
            "r_i0": r_i0,
            "r_i6_sweep": r_i6_sweep,
            "r_i7": r_i7,
            "bg_dec": bg_dec,
            "jitter_joint_models": jitter_joint_models,
        },
        "lock": {
            "I3_4param_ols": {"lambda_star": lam_i3, "b_rgb_star": [float(v) for v in b_i3.tolist()]},
            "I4_1param_hf": best_i4[1],  # type: ignore[index]
            "I5_frozen_calibrated_overlay": cal_i5,
            "I5b_frozen_morph_inpaint_overlay": cal_i5b,
            "I6_loss_weight_sweep": {"locked_lambda_ce": float(best_i6_key), "sweep_dev_cal": i6_cal_records},
            "I9_dedicated_bg_compositor": cal_i9,
        },
    }


def build_ds058_native_phase_a(r001_reader: nn.Module) -> Dict[str, object]:
    tr_pool = r024_exp2.load_ds058_pool("dev_train")
    ca_pool = r024_exp2.load_ds058_pool("dev_cal")
    vocab = r024_exp2.ReceiptVocabulary9900()
    vocab11100 = r021_exp1.StringVocabulary11100()
    map_9900_to_11100 = np.array([vocab11100.str_to_idx[t] for t in vocab.tuples], dtype=np.int32)

    tr_strs = ["".join(str(tr_pool["amount_digits_padded4"][i, j]) for j in range(int(tr_pool["amount_lens"][i]))) for i in range(len(tr_pool["amount_lens"]))]
    ca_strs = ["".join(str(ca_pool["amount_digits_padded4"][i, j]) for j in range(int(ca_pool["amount_lens"][i]))) for i in range(len(ca_pool["amount_lens"]))]
    priors = r024_exp2.ReceiptPriorSuite9900(vocab, tr_strs)

    gf16_mul = r021_codes.build_gf16_mul_table()
    _, cb_8_16 = r021_codes.build_ext_hamming_8_4_all16()
    _, cb_16_256 = r021_codes.build_nordstrom_robinson_16_256()
    static_maps_s34 = {
        "W4b": (16, np.array([int(r021_codes.hash_w4b_gf16(t, gf16_mul)) for t in vocab.tuples], dtype=np.int32)),
        "C3": (256, np.array([int(r022_codes.hash_c3_double_gf16_mds_256(t, gf16_mul)) for t in vocab.tuples], dtype=np.int32)),
    }

    print("[R025-EXP1 DS-058 Native Phase A] Fitting Native frontend + I0, I6 (4x LossSweep), I7 (TextBoost), I8/I9 (DedicatedBg)...", flush=True)
    pipe_nat = r024_exp2.build_view_pipeline_phase_a(
        "native", tr_pool, ca_pool, vocab, priors, r001_reader, static_maps_s34, cb_8_16, cb_16_256, False, r024_exp2.SEED_EXP2 + 500
    )

    x_tr_t = torch.from_numpy(tr_pool["native_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    L_tr_012 = torch.from_numpy(tr_pool["amount_lens"] - 2).long()
    Y_tr_pad4 = torch.from_numpy(tr_pool["amount_digits_padded4"]).long()
    low_tr = F.adaptive_avg_pool2d(x_tr_t, (8, 16)).flatten(1)
    F_tr = r021_exp1.extract_fc_tokens(r001_reader, x_tr_t)
    with torch.inference_mode():
        z_tr = pipe_nat["enc24"](F_tr, low_tr).numpy().astype(np.float64)  # type: ignore[operator]
        ll_tr, pl_tr = [t.numpy().astype(np.float64) for t in pipe_nat["seq_head"](F_tr)]  # type: ignore[operator]
    z_tr *= math.sqrt(24.0) / np.linalg.norm(z_tr, axis=1, keepdims=True)
    z_tr_t = torch.from_numpy(z_tr.astype(np.float32))

    ell_tr = r024_exp2.build_prior_free_visual_loglik(ll_tr, pl_tr, vocab, priors.log_emp_slot_prior, 1.0)
    p_tr = priors.score_strings(ell_tr, "unif", 0.0, True)
    pred_tr_idx = p_tr.argmax(axis=1)
    M_tr_oof = (p_tr @ vocab.I_pad4).reshape(len(x_tr_t), 4, 11)
    ql_tr_oof = p_tr @ vocab.I_len3
    M_tr_hard = np.zeros_like(M_tr_oof, dtype=np.float32)
    ql_tr_hard = np.zeros_like(ql_tr_oof, dtype=np.float32)
    for i, ip in enumerate(pred_tr_idx.tolist()):
        ds = vocab.tuples[int(ip)]
        ql_tr_hard[i, len(ds) - 2] = 1.0
        for j in range(4):
            M_tr_hard[i, j, ds[j] if j < len(ds) else 10] = 1.0

    theta_gt_tr, fg_tr_t = r023_exp1.extract_self_supervised_ink_moments(x_tr_t)
    layout_net = r023_exp1.train_rx_layout_predictor(
        z_tr_t, torch.from_numpy(ql_tr_oof.astype(np.float32)), theta_gt_tr, seed=SEED_EXP1_DS058 + 5
    )
    palette_ridge = r024_exp1.fit_direct_typesetter_palette_ridge(z_tr, x_tr_t, fg_tr_t)
    teacher_a: nn.Module = pipe_nat["teacher_a"]  # type: ignore[assignment]

    r_i0 = r024_exp1.train_regime_matched_renderer(
        "glyph_canvas", "hard_mbr", teacher_a, x_tr_t, fg_tr_t, z_tr_t,
        M_tr_oof, ql_tr_oof, M_tr_hard, ql_tr_hard, M_tr_hard, ql_tr_hard,
        L_tr_012, Y_tr_pad4, layout_net, SEED_EXP1_DS058 + 10, epochs=34, lambda_ce=0.15,
    )
    r_i6_sweep = {}
    for li, lce in enumerate(LAMBDA_CE_SWEEP):
        r_i6_sweep[str(lce)] = train_weighted_joint_or_textboost_renderer(
            "glyph_canvas", teacher_a, x_tr_t, fg_tr_t, z_tr_t, M_tr_hard, ql_tr_hard,
            L_tr_012, Y_tr_pad4, layout_net, SEED_EXP1_DS058 + 20 + li, epochs=32, lambda_ce=lce, fg_extra_weight=2.0,
        )
    r_i7 = train_weighted_joint_or_textboost_renderer(
        "textboost", teacher_a, x_tr_t, fg_tr_t, z_tr_t, M_tr_hard, ql_tr_hard,
        L_tr_012, Y_tr_pad4, layout_net, SEED_EXP1_DS058 + 40, epochs=32, lambda_ce=1.20, fg_extra_weight=2.0,
    )
    bg_dec = train_dedicated_bg_decoder(
        x_tr_t, fg_tr_t, z_tr_t, ql_tr_oof, layout_net, SEED_EXP1_DS058 + 60, epochs=34
    )

    cop_ca = pipe_nat["cal_ops"]["B24_C3_16p8__C1_Primary"]  # type: ignore[index]
    b_star = float(cop_ca["locked_beta_star"])
    pr_p4_ca = priors.score_strings(cop_ca["ell_tot_ca"], "full", b_star, True)
    dec_idx_ca = pr_p4_ca.argmax(axis=1)
    dec_tuples_ca = [vocab.tuples[int(k)] for k in dec_idx_ca.tolist()]
    dec_strs_ca = [vocab.strings[int(k)] for k in dec_idx_ca.tolist()]

    pr11100_ca = np.zeros((len(ca_strs), vocab11100.N), dtype=np.float64)
    pr11100_ca[:, map_9900_to_11100] = pr_p4_ca
    cond47_ca = r021_exp1.string_posteriors_to_cond47(pr11100_ca, vocab11100)
    z_den_ca = r021_exp1.sample_score24(
        pipe_nat["score24"], cop_ca["zm_ca"], np.ones((len(ca_strs), 24)), cop_ca["sige_ca"], cond47_ca, 1.0, cop_ca["zm_ca"]
    )

    x_gt_ca_u8 = ca_pool["native_rgb32x64"]
    x_gt_ca_01 = x_gt_ca_u8.astype(np.float64) / 255.0
    gt_masks_ca = extract_gt_four_region_masks(x_gt_ca_u8)
    A_ca, C_ca, M_hard_ca, ql_hard_ca = build_hard_glyph_alpha_and_ink(
        z_den_ca, dec_tuples_ca, layout_net, r_i0.templates10, palette_ridge
    )
    with torch.inference_mode():
        zt_ca = torch.from_numpy(z_den_ca.astype(np.float32))
        Mt_ca = torch.from_numpy(M_hard_ca)
        qlt_ca = torch.from_numpy(ql_hard_ca)
        tht_ca = layout_net(zt_ca, qlt_ca)
        R_ca_u8 = (r_i0(zt_ca, Mt_ca, qlt_ca, tht_ca).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
        ql_bg_p = torch.from_numpy(np.mean(ql_tr_oof, axis=0, keepdims=True).astype(np.float32)).expand(len(zt_ca), 3)
        Xbg_ca_u8 = (bg_dec(zt_ca, layout_net(zt_ca, ql_bg_p)).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)

    R_ca_01 = R_ca_u8.astype(np.float64) / 255.0
    Xbg_ca_01 = Xbg_ca_u8.astype(np.float64) / 255.0
    R_inp_ca_01 = deterministic_ring_ghost_inpaint(R_ca_01, A_ca, tht_ca.numpy().astype(np.float64))
    dist_R_ca, _ = compute_four_region_distortion(R_ca_u8, x_gt_ca_u8, gt_masks_ca)

    lam_i3, b_i3 = fit_closed_form_4param_overlay_ols(R_ca_01, A_ca, C_ca, x_gt_ca_01)
    best_i4 = None
    for sig_hf in (1.0, 1.5, 2.0):
        H_ca = build_highfreq_residual_field(R_ca_01, A_ca, C_ca, sig_hf)
        gam_ols = float(np.clip(np.sum(H_ca * (x_gt_ca_01 - R_ca_01)) / max(float(np.sum(H_ca ** 2)), 1e-12), 0.25, 1.80))
        for gam_c in sorted({round(gam_ols, 4), 0.65, 0.95, 1.25}):
            u8_c = np.round(np.clip(R_ca_01 + gam_c * H_ca, 0.0, 1.0) * 255.0).astype(np.uint8)
            mse_c = float(np.mean((u8_c.astype(np.float64) / 255.0 - x_gt_ca_01) ** 2))
            if best_i4 is None or mse_c < best_i4[0]:
                best_i4 = (mse_c, {"sigma_blur": sig_hf, "gamma_star": gam_c, "gamma_unclipped_ols": gam_ols})

    cal_i5 = calibrate_contrast_compositor_on_dev_cal(
        R_ca_01, A_ca, C_ca, x_gt_ca_01, dist_R_ca["mse_pool_whole"], dist_R_ca["mse_pool_ink"],
        gt_masks_ca, teacher_a, dec_strs_ca, ca_strs, True
    )
    cal_i5b = calibrate_contrast_compositor_on_dev_cal(
        R_inp_ca_01, A_ca, C_ca, x_gt_ca_01, dist_R_ca["mse_pool_whole"], dist_R_ca["mse_pool_ink"],
        gt_masks_ca, teacher_a, dec_strs_ca, ca_strs, True
    )
    cal_i9 = calibrate_contrast_compositor_on_dev_cal(
        Xbg_ca_01, A_ca, C_ca, x_gt_ca_01, dist_R_ca["mse_pool_whole"], dist_R_ca["mse_pool_ink"],
        gt_masks_ca, teacher_a, dec_strs_ca, ca_strs, True
    )

    s34_strs = vocab.strings
    d_eq_t_ca = np.array([dec_strs_ca[i] == ca_strs[i] for i in range(len(ca_strs))], dtype=bool)
    i6_cal_records = {}
    best_i6_key = str(LAMBDA_CE_SWEEP[0])
    best_i6_util = -1e9
    for lk, mod_i6 in r_i6_sweep.items():
        with torch.inference_mode():
            u8_6 = (mod_i6(zt_ca, Mt_ca, qlt_ca, tht_ca).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
            xt6 = torch.from_numpy(u8_6).permute(0, 3, 1, 2).float() / 255.0
            ll6, pl6 = [t.numpy().astype(np.float64) for t in teacher_a(xt6)]
        ll2 = ll6[:, 1:3] - logsumexp(ll6[:, 1:3], axis=1, keepdims=True)
        dg = pl6[:, :, :10] - logsumexp(pl6[:, :, :10], axis=2, keepdims=True)
        lp = ll2[:, vocab.lens - 3] + dg[:, 0, vocab.d0] + dg[:, 1, vocab.d1] + dg[:, 2, vocab.d2] + vocab.is_l4[None, :] * dg[:, 3, vocab.d3_clamped]
        pr6 = [s34_strs[int(k)] for k in np.argmax(lp, axis=1).tolist()]
        wc6 = 100.0 * float(np.mean([pr6[i] == dec_strs_ca[i] for i in np.flatnonzero(d_eq_t_ca).tolist()]))
        d6, _ = compute_four_region_distortion(u8_6, x_gt_ca_u8, gt_masks_ca)
        drop6 = max(0.0, dist_R_ca["psnr_pool_whole_db"] - d6["psnr_pool_whole_db"])
        util6 = wc6 - 12.0 * max(0.0, drop6 - 0.15)
        i6_cal_records[lk] = {
            "dev_cal_teacher_a_Wc_pct": round(wc6, 4),
            "dev_cal_psnr_pool_whole_db": round(d6["psnr_pool_whole_db"], 4),
            "dev_cal_psnr_pool_ink_db": round(d6["psnr_pool_ink_db"], 4),
        }
        if util6 > best_i6_util:
            best_i6_util = util6
            best_i6_key = lk

    return {
        "vocab": vocab,
        "vocab11100": vocab11100,
        "map_9900_to_11100": map_9900_to_11100,
        "priors": priors,
        "static_maps_s34": static_maps_s34,
        "cb_16_256": cb_16_256,
        "pipe_nat": pipe_nat,
        "layout_net": layout_net,
        "palette_ridge": palette_ridge,
        "ql_bg_prior_vec": np.mean(ql_tr_oof, axis=0, keepdims=True).astype(np.float32),
        "models": {
            "r_i0": r_i0,
            "r_i6_sweep": r_i6_sweep,
            "r_i7": r_i7,
            "bg_dec": bg_dec,
        },
        "lock": {
            "I3_4param_ols": {"lambda_star": lam_i3, "b_rgb_star": [float(v) for v in b_i3.tolist()]},
            "I4_1param_hf": best_i4[1],  # type: ignore[index]
            "I5_frozen_calibrated_overlay": cal_i5,
            "I5b_frozen_morph_inpaint_overlay": cal_i5b,
            "I6_loss_weight_sweep": {"locked_lambda_ce": float(best_i6_key), "sweep_dev_cal": i6_cal_records},
            "I9_dedicated_bg_compositor": cal_i9,
        },
    }


# ---------------------------------------------------------------------------
# 6. Render All 11 Paired Arms (+ Loss-Sweep Envelope) on Any Evaluation Condition
# ---------------------------------------------------------------------------
@torch.inference_mode()
def render_11_arms_u8(
    z_den: np.ndarray,
    dec_tuples: List[Tuple[int, ...]],
    layout_net: nn.Module,
    palette_ridge: Dict[str, np.ndarray],
    ql_bg_prior_vec: np.ndarray,
    models: Dict[str, object],
    lock_cfg: Dict[str, object],
) -> Dict[str, np.ndarray]:
    r_i0: nn.Module = models["r_i0"]  # type: ignore[assignment]
    r_i6_sweep: Dict[str, nn.Module] = models["r_i6_sweep"]  # type: ignore[assignment]
    r_i7: nn.Module = models["r_i7"]  # type: ignore[assignment]
    bg_dec: nn.Module = models["bg_dec"]  # type: ignore[assignment]

    A_np, C_np, M_hard, ql_hard = build_hard_glyph_alpha_and_ink(
        z_den, dec_tuples, layout_net, r_i0.templates10, palette_ridge  # type: ignore[arg-type]
    )
    zt = torch.from_numpy(z_den.astype(np.float32))
    Mt = torch.from_numpy(M_hard)
    qlt = torch.from_numpy(ql_hard)
    tht = layout_net(zt, qlt)
    ql_bg_t = torch.from_numpy(ql_bg_prior_vec).expand(len(zt), 3)
    tht_bg = layout_net(zt, ql_bg_t)

    u8_i0 = (r_i0(zt, Mt, qlt, tht).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    u8_i1 = r024_exp1.render_direct_template_typesetter_u8(
        z_den, dec_tuples, layout_net, r_i0.templates10, palette_ridge, pure_bw_constant_bg=False  # type: ignore[arg-type]
    )

    R01 = u8_i0.astype(np.float64) / 255.0
    # I2: 0-param frozen hard paste (with A-P's contrast-safe ink color)
    c_safe = project_local_ring_contrast(R01, A_np, C_np, np.zeros(3), 0.40)
    u8_i2 = np.round(np.clip((1.0 - A_np) * R01 + A_np * c_safe, 0.0, 1.0) * 255.0).astype(np.uint8)

    # I3: 4-param closed-form OLS shrinkage + RGB offset on frozen R
    lam3 = float(lock_cfg["I3_4param_ols"]["lambda_star"])  # type: ignore[index]
    b3 = np.array(lock_cfg["I3_4param_ols"]["b_rgb_star"], dtype=np.float64)  # type: ignore[index]
    u8_i3 = np.round(np.clip(R01 + lam3 * A_np * (C_np - R01) + A_np * b3.reshape(1, 1, 1, 3), 0.0, 1.0) * 255.0).astype(np.uint8)

    # I4: 1-param zero-DC high-frequency stroke residual on frozen R
    sig4 = float(lock_cfg["I4_1param_hf"]["sigma_blur"])  # type: ignore[index]
    gam4 = float(lock_cfg["I4_1param_hf"]["gamma_star"])  # type: ignore[index]
    H4 = build_highfreq_residual_field(R01, A_np, C_np, sig4)
    u8_i4 = np.round(np.clip(R01 + gam4 * H4, 0.0, 1.0) * 255.0).astype(np.uint8)

    # I5: dev_cal-calibrated contrast overlay on frozen R
    p5 = lock_cfg["I5_frozen_calibrated_overlay"]["locked_calibrated_params"]  # type: ignore[index]
    c5 = project_local_ring_contrast(R01, A_np, C_np, np.array(p5["b_rgb"], dtype=np.float64), float(p5["kappa"]))
    u8_i5 = np.round(np.clip(R01 + float(p5["lambda"]) * A_np * (c5 - R01), 0.0, 1.0) * 255.0).astype(np.uint8)

    # I5b: deterministic local ring-inpaint ghost removal + calibrated contrast overlay on frozen R
    R_inp01 = deterministic_ring_ghost_inpaint(R01, A_np, tht.numpy().astype(np.float64))
    p5b = lock_cfg["I5b_frozen_morph_inpaint_overlay"]["locked_calibrated_params"]  # type: ignore[index]
    c5b = project_local_ring_contrast(R_inp01, A_np, C_np, np.array(p5b["b_rgb"], dtype=np.float64), float(p5b["kappa"]))
    u8_i5b = np.round(np.clip(R_inp01 + float(p5b["lambda"]) * A_np * (c5b - R_inp01), 0.0, 1.0) * 255.0).astype(np.uint8)

    # I6: dev_cal-selected joint loss-weight renderer (+ all 4 sweep points for linear-MSE Pareto envelope!)
    lk_best = str(lock_cfg["I6_loss_weight_sweep"]["locked_lambda_ce"])  # type: ignore[index]
    u8_i6_all = {
        f"I6_Sweep_lam{lk.replace('.', 'p')}": (
            mod6(zt, Mt, qlt, tht).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0
        ).round().astype(np.uint8)
        for lk, mod6 in r_i6_sweep.items()
    }
    u8_i6_best = u8_i6_all[f"I6_Sweep_lam{lk_best.replace('.', 'p')}"]

    # I7: TextBoost raster-guided attention feature fusion (`702,243` params)
    u8_i7 = (r_i7(zt, Mt, qlt, tht).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)

    # I8 & I9: Dedicated 702,243-param self-supervised non-ink background decoder
    u8_bg_only = (bg_dec(zt, tht_bg).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    Xbg01 = u8_bg_only.astype(np.float64) / 255.0
    u8_i8 = np.round(np.clip((1.0 - A_np) * Xbg01 + A_np * C_np, 0.0, 1.0) * 255.0).astype(np.uint8)

    p9 = lock_cfg["I9_dedicated_bg_compositor"]["locked_calibrated_params"]  # type: ignore[index]
    c9 = project_local_ring_contrast(Xbg01, A_np, C_np, np.array(p9["b_rgb"], dtype=np.float64), float(p9["kappa"]))
    u8_i9 = np.round(np.clip(Xbg01 + float(p9["lambda"]) * A_np * (c9 - Xbg01), 0.0, 1.0) * 255.0).astype(np.uint8)

    return {
        "I0_Joint_THardMBR": u8_i0,
        "I1_DirectTemplate_AP": u8_i1,
        "I2_Frozen_HardPaste": u8_i2,
        "I3_Frozen_4ParamShrinkageRGB": u8_i3,
        "I4_Frozen_1ParamHighFreqResidual": u8_i4,
        "I5_Frozen_CalibratedContrastOverlay": u8_i5,
        "I5b_Frozen_MorphRingInpaintOverlay": u8_i5b,
        "I6_Joint_LossWeightBest": u8_i6_best,
        "I7_Joint_TextBoostAttnFusion": u8_i7,
        "I8_DedicatedBg_PlainAlpha": u8_i8,
        "I9_DedicatedBg_ContrastCompositor": u8_i9,
        **u8_i6_all,
    }


def compute_total_parameter_accounting(layout_net: nn.Module) -> Dict[str, Dict[str, int]]:
    n_conv = 702243
    n_lay = int(sum(p.numel() for p in layout_net.parameters()))
    n_ridge = 25 * 6  # 150 closed-form Ridge weights
    return {
        "I0_Joint_THardMBR": {"neural_renderer_params": n_conv, "layout_net_params": n_lay, "ridge_palette_params": 0, "overlay_cal_scalars": 0, "total_deployed_render_params": n_conv + n_lay},
        "I1_DirectTemplate_AP": {"neural_renderer_params": 0, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 0, "total_deployed_render_params": n_lay + n_ridge},
        "I2_Frozen_HardPaste": {"neural_renderer_params": n_conv, "new_retrained_neural_params": 0, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 0, "total_deployed_render_params": n_conv + n_lay + n_ridge},
        "I3_Frozen_4ParamShrinkageRGB": {"neural_renderer_params": n_conv, "new_retrained_neural_params": 0, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 4, "total_deployed_render_params": n_conv + n_lay + n_ridge + 4},
        "I4_Frozen_1ParamHighFreqResidual": {"neural_renderer_params": n_conv, "new_retrained_neural_params": 0, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 2, "total_deployed_render_params": n_conv + n_lay + n_ridge + 2},
        "I5_Frozen_CalibratedContrastOverlay": {"neural_renderer_params": n_conv, "new_retrained_neural_params": 0, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 5, "total_deployed_render_params": n_conv + n_lay + n_ridge + 5},
        "I5b_Frozen_MorphRingInpaintOverlay": {"neural_renderer_params": n_conv, "new_retrained_neural_params": 0, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 5, "total_deployed_render_params": n_conv + n_lay + n_ridge + 5},
        "I6_Joint_LossWeightBest": {"neural_renderer_params": n_conv, "layout_net_params": n_lay, "ridge_palette_params": 0, "overlay_cal_scalars": 1, "total_deployed_render_params": n_conv + n_lay + 1},
        "I7_Joint_TextBoostAttnFusion": {"neural_renderer_params": n_conv, "layout_net_params": n_lay, "ridge_palette_params": 0, "overlay_cal_scalars": 0, "total_deployed_render_params": n_conv + n_lay},
        "I8_DedicatedBg_PlainAlpha": {"neural_renderer_params": n_conv, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 0, "total_deployed_render_params": n_conv + n_lay + n_ridge},
        "I9_DedicatedBg_ContrastCompositor": {"neural_renderer_params": n_conv, "layout_net_params": n_lay, "ridge_palette_params": n_ridge, "overlay_cal_scalars": 5, "total_deployed_render_params": n_conv + n_lay + n_ridge + 5},
    }


# ---------------------------------------------------------------------------
# 7. Main Execution (`Phase A` Lock -> `Phase B` Evaluation & Subprocess Dual Blind Judges)
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    fw_start = verify_triple_holdout_firewalls()
    assert r021_exp1.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    judges_cert_p = ROUND_DIR / "results" / "isolated_r025_blind_judges_cert.json"
    if not judges_cert_p.exists():
        raise FileNotFoundError(f"Run isolated_r025_blind_judges.py --mode train_freeze first: {judges_cert_p}")
    print("[R025-EXP1 Preflight] Verified triple 0o400 holdouts & existence of dual blind judges cert (0 bytes read in Phase A).", flush=True)

    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = ROUND_DIR / "exp1_compositing_vs_frozen_overlay_and_fusion" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    r001_reader = r001_bb.Reader().eval().requires_grad_(False)
    r001_reader.load_state_dict(ckpt["models"][0])

    # =========================================================================
    # PHASE A (`dev_train` + `dev_cal` ONLY — `0` `dev_eval` bytes loaded!)
    # =========================================================================
    p57 = build_ds057_phase_a(r001_reader)
    p58 = build_ds058_native_phase_a(r001_reader)
    param_accounting = compute_total_parameter_accounting(p57["layout_net"])  # type: ignore[arg-type]

    # Historical Phase-A pre-evaluation lock (`dev_cal_selection_lock.json`) recorded `dev_cal` Teacher-A
    # readability only for the two contrast-projected frozen overlays (`I5` and `I5b`) and selected between them
    # prior to loading `dev_eval` (`I2..I4` unprojected closed-form baselines had distortion/scalar parameters locked
    # in Phase A without pre-evaluation `dev_cal` readability ranking; all 5 frozen candidates `I2..I5b` are audited
    # retrospectively in Phase B and `r025_stage5_forensic_addendum.json`).
    def pick_best_frozen_assassin(lock_d: Dict[str, object]) -> str:
        w5 = float(lock_d["I5_frozen_calibrated_overlay"]["locked_calibrated_params"]["dev_cal_teacher_a_Wc_pct"])  # type: ignore[index]
        w5b = float(lock_d["I5b_frozen_morph_inpaint_overlay"]["locked_calibrated_params"]["dev_cal_teacher_a_Wc_pct"])  # type: ignore[index]
        return "I5b_Frozen_MorphRingInpaintOverlay" if w5b >= w5 else "I5_Frozen_CalibratedContrastOverlay"

    locked_assassin_57 = pick_best_frozen_assassin(p57["lock"])  # type: ignore[arg-type]
    locked_assassin_58 = pick_best_frozen_assassin(p58["lock"])  # type: ignore[arg-type]

    lock_payload = {
        "round": "R025",
        "experiment_id": "R025-EXP1",
        "locked_before_dev_eval_touch": True,
        "isolated_blind_judges_touched_during_phase_a": False,
        "triple_holdout_firewalls_at_phase_a_lock": verify_triple_holdout_firewalls(),
        "parameter_accounting": param_accounting,
        "ds057_dev_cal_lock": {
            **p57["lock"],  # type: ignore[dict-item]
            "locked_primary_frozen_overlay_assassin": locked_assassin_57,
        },
        "ds058_native_dev_cal_lock": {
            **p58["lock"],  # type: ignore[dict-item]
            "locked_primary_frozen_overlay_assassin": locked_assassin_58,
        },
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(
        json.dumps(lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"[R025-EXP1 PHASE A LOCKED BEFORE DEV_EVAL TOUCH] "
        f"DS057_assassin={locked_assassin_57} | DS058_assassin={locked_assassin_58}",
        flush=True,
    )

    # =========================================================================
    # PHASE B (`dev_eval` Loaded FOR THE FIRST TIME!)
    # =========================================================================
    ev57 = r021_exp1.load_wp_pool("dev_eval")
    vocab57 = p57["vocab"]
    true57_tuples = [
        tuple(int(x) for x in ev57["plate_digits_padded"][m, : int(ev57["plate_lens"][m])].tolist())
        for m in range(len(ev57["plate_lens"]))
    ]
    true57_strs = ["".join(map(str, t)) for t in true57_tuples]
    x57_ev_u8 = ev57["wholeplate_rgb32x64"]
    x57_ev_t = torch.from_numpy(x57_ev_u8).permute(0, 3, 1, 2).float() / 255.0
    F57_ev = r021_exp1.extract_fc_tokens(r001_reader, x57_ev_t)
    low57_ev = F.adaptive_avg_pool2d(x57_ev_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        z57_ev = p57["enc24"](F57_ev, low57_ev).numpy().astype(np.float64)  # type: ignore[operator]
        ll57_tx, pl57_tx = [t.numpy().astype(np.float64) for t in p57["seq_head"](F57_ev)]  # type: ignore[operator]
    z57_ev *= math.sqrt(24.0) / np.linalg.norm(z57_ev, axis=1, keepdims=True)

    fe57_c1 = p57["fit_or_eval_frontend_channel"](z57_ev, ll57_tx, pl57_tx, True, p57["op_c1_lock"], r024_exp1.SEED_MAIN + 24 * 10 + 200 + 2, p57["fe_ca_c1"])  # type: ignore[operator]
    fe57_c0 = p57["fit_or_eval_frontend_channel"](z57_ev, ll57_tx, pl57_tx, False, p57["op_c0_lock"], r024_exp1.SEED_MAIN + 24 * 10 + 100 + 2, p57["fe_ca_c0"])  # type: ignore[operator]

    arms57_c1 = render_11_arms_u8(
        fe57_c1["z_den"], fe57_c1["dec_tuples"], p57["layout_net"], p57["palette_ridge"],
        p57["ql_bg_prior_vec"], p57["models"], p57["lock"],  # type: ignore[arg-type]
    )
    arms57_c0 = render_11_arms_u8(
        fe57_c0["z_den"], fe57_c0["dec_tuples"], p57["layout_net"], p57["palette_ridge"],
        p57["ql_bg_prior_vec"], p57["models"], p57["lock"],  # type: ignore[arg-type]
    )

    # Gate I-4 Controlled Target-Translation Uncertainty Sweep (`sigma in {0.0, 0.5, 1.0, 2.0} px`) on `DS-057 C1`
    theta_gt57_ev, _ = r023_exp1.extract_self_supervised_ink_moments(x57_ev_t)
    theta_gt57_np = theta_gt57_ev.numpy().astype(np.float64)
    jitter_recon_57: Dict[str, np.ndarray] = {}
    with torch.inference_mode():
        zt_c1 = torch.from_numpy(fe57_c1["z_den"].astype(np.float32))
        ql_bg_ev = torch.from_numpy(p57["ql_bg_prior_vec"]).expand(len(zt_c1), 3)  # type: ignore[arg-type]
        Xbg57_c1_01 = (
            p57["models"]["bg_dec"](zt_c1, p57["layout_net"](zt_c1, ql_bg_ev))  # type: ignore[index,operator]
            .clamp(0.0, 1.0)
            .permute(0, 2, 3, 1)
            .numpy()
            .astype(np.float64)
        )
    p9_57 = p57["lock"]["I9_dedicated_bg_compositor"]["locked_calibrated_params"]  # type: ignore[index]
    for si, sig_px in enumerate(JITTER_SIGMA_PX_GRID):
        rng_j = np.random.default_rng(SEED_EXP1_DS057 + 500 + si)
        th_j = theta_gt57_np.copy()
        if sig_px > 0.0:
            th_j[:, 0] = np.clip(th_j[:, 0] + rng_j.normal(0.0, sig_px / 64.0, size=len(th_j)), 0.22, 0.78)
            th_j[:, 1] = np.clip(th_j[:, 1] + rng_j.normal(0.0, sig_px / 32.0, size=len(th_j)), 0.26, 0.74)
        Aj, Cj, Mhj, qlhj = build_hard_glyph_alpha_and_ink(
            fe57_c1["z_den"], fe57_c1["dec_tuples"], p57["layout_net"],  # type: ignore[arg-type]
            p57["models"]["r_i0"].templates10, p57["palette_ridge"], theta_override=th_j,  # type: ignore[index,arg-type]
        )
        mj_net = p57["models"]["jitter_joint_models"][str(sig_px)]  # type: ignore[index]
        with torch.inference_mode():
            u8_jm = (
                mj_net(zt_c1, torch.from_numpy(Mhj), torch.from_numpy(qlhj), torch.from_numpy(th_j.astype(np.float32)))
                .clamp(0.0, 1.0)
                .permute(0, 2, 3, 1)
                .numpy()
                * 255.0
            ).round().astype(np.uint8)
        cj = project_local_ring_contrast(Xbg57_c1_01, Aj, Cj, np.array(p9_57["b_rgb"], dtype=np.float64), float(p9_57["kappa"]))
        u8_cm = np.round(np.clip(Xbg57_c1_01 + float(p9_57["lambda"]) * Aj * (cj - Xbg57_c1_01), 0.0, 1.0) * 255.0).astype(np.uint8)
        tag = str(sig_px).replace(".", "p")
        jitter_recon_57[f"JITTER__sig{tag}__Joint"] = u8_jm
        jitter_recon_57[f"JITTER__sig{tag}__Comp"] = u8_cm

    # Evaluate `DS-058 Native` (`B=24 C3 [16+8] · C1_Primary`, `830` amounts across `53` merchant clusters)
    ev58 = r024_exp2.load_ds058_pool("dev_eval")
    vocab58: r024_exp2.ReceiptVocabulary9900 = p58["vocab"]  # type: ignore[assignment]
    priors58: r024_exp2.ReceiptPriorSuite9900 = p58["priors"]  # type: ignore[assignment]
    true58_strs = [
        "".join(str(ev58["amount_digits_padded4"][i, j]) for j in range(int(ev58["amount_lens"][i])))
        for i in range(len(ev58["amount_lens"]))
    ]
    x58_ev_u8 = ev58["native_rgb32x64"]
    x58_ev_t = torch.from_numpy(x58_ev_u8).permute(0, 3, 1, 2).float() / 255.0
    F58_ev = r021_exp1.extract_fc_tokens(r001_reader, x58_ev_t)
    low58_ev = F.adaptive_avg_pool2d(x58_ev_t, (8, 16)).flatten(1)
    pipe_nat = p58["pipe_nat"]  # type: ignore[assignment]
    with torch.inference_mode():
        ll58_tx, pl58_tx = [t.numpy().astype(np.float64) for t in pipe_nat["seq_head"](F58_ev)]  # type: ignore[index,operator]
        z58_ev = pipe_nat["enc24"](F58_ev, low58_ev).numpy().astype(np.float64)  # type: ignore[index,operator]
    z58_ev *= math.sqrt(24.0) / np.linalg.norm(z58_ev, axis=1, keepdims=True)
    ell58_tx = r024_exp2.build_prior_free_visual_loglik(ll58_tx, pl58_tx, vocab58, priors58.log_emp_slot_prior, 1.0)
    tx58_ml_idx = ell58_tx.argmax(axis=1).astype(np.int32)

    cop58 = pipe_nat["cal_ops"]["B24_C3_16p8__C1_Primary"]  # type: ignore[index]
    prot58, vis58 = r021_exp1.physical_placement_coords(24, 16)
    ch58 = r021_exp1.simulate_plate_channel(len(z58_ev), 24, True, r024_exp2.SEED_EXP2 + 201 + 22)
    pca58 = cop58["pca_p"]
    pr58 = (z58_ev - pca58["center"]) @ pca58["axes"]
    u58 = pr58 * (math.sqrt(14.0) / np.maximum(np.linalg.norm(pr58, axis=1, keepdims=True), 1e-8))
    scb58 = p58["cb_16_256"] * math.sqrt(10.0 / 16.0)  # type: ignore[operator]
    smap58_c3 = p58["static_maps_s34"]["C3"][1]  # type: ignore[index]
    m58_tx = smap58_c3[tx58_ml_idx].astype(np.int32)

    x58_frame = np.zeros((len(z58_ev), 24), dtype=np.float64)
    x58_frame[:, prot58] = scb58[m58_tx]
    x58_frame[:, vis58] = u58
    e58_tot = np.sum(x58_frame ** 2, axis=1)
    e58_err = float(np.max(np.abs(e58_tot - 24.0)))
    ep58_err = float(np.max(np.abs(np.sum(x58_frame[:, prot58] ** 2, axis=1) - 10.0)))
    ev58_err = float(np.max(np.abs(np.sum(x58_frame[:, vis58] ** 2, axis=1) - 14.0)))
    assert e58_err < 1e-11 and ep58_err < 1e-11 and ev58_err < 1e-11

    yv58 = ch58["H"][:, vis58] * u58 + ch58["noise"][:, vis58]
    zm58, _ = r021_exp1.reconstruct_visual_latents24(yv58, ch58["H"][:, vis58], ch58["sigma"], pca58, pipe_nat["score24"])  # type: ignore[index]
    evm58 = r021_exp1.eval_latent_seq24(zm58, pipe_nat["sdec24"])  # type: ignore[index]
    ell_vis58 = r024_exp2.build_prior_free_visual_loglik(evm58["ll_src"], evm58["pl_src"], vocab58, priors58.log_emp_slot_prior, 1.0)
    yp58 = ch58["H"][:, prot58] * scb58[m58_tx] + ch58["noise"][:, prot58]
    lch58 = -np.sum((yp58[:, None, :] - ch58["H"][:, prot58][:, None, :] * scb58[None, :, :]) ** 2, axis=2) / (2.0 * (ch58["sigma"][:, None] ** 2))
    lch58 -= np.max(lch58, axis=1, keepdims=True)
    ell_prot58 = np.log(np.clip(np.exp(lch58) @ pipe_nat["C_tx_dict"]["C3"].T, 1e-30, None))  # type: ignore[index]
    ell_prot58 -= np.max(ell_prot58, axis=1, keepdims=True)
    ell_tot58 = float(cop58["gamma_vis"]) * ell_vis58 + float(cop58["alpha_prot"]) * ell_prot58
    pr_p4_58 = priors58.score_strings(ell_tot58, "full", float(cop58["locked_beta_star"]), True)
    dec58_idx = pr_p4_58.argmax(axis=1)
    dec58_tuples = [vocab58.tuples[int(k)] for k in dec58_idx.tolist()]
    dec58_strs = [vocab58.strings[int(k)] for k in dec58_idx.tolist()]

    snrv58 = np.mean((ch58["H"][:, vis58] / ch58["sigma"][:, None]) ** 2, axis=1)
    sige58 = np.clip(1.0 / np.sqrt(np.maximum(snrv58 * (8.0 / 24.0), 0.14)), 0.35, 1.35)
    pr11100_58 = np.zeros((len(true58_strs), p58["vocab11100"].N), dtype=np.float64)  # type: ignore[attr-defined]
    pr11100_58[:, p58["map_9900_to_11100"]] = pr_p4_58  # type: ignore[index]
    cond47_58 = r021_exp1.string_posteriors_to_cond47(pr11100_58, p58["vocab11100"])
    z58_den = r021_exp1.sample_score24(pipe_nat["score24"], zm58, np.ones((len(z58_ev), 24)), sige58, cond47_58, 1.0, zm58)  # type: ignore[index]

    arms58_c1 = render_11_arms_u8(
        z58_den, dec58_tuples, p58["layout_net"], p58["palette_ridge"],
        p58["ql_bg_prior_vec"], p58["models"], p58["lock"],  # type: ignore[arg-type]
    )

    # Seal both `dev_eval` reconstruction archives as `0o400` and invoke isolated dual-judge subprocess!
    recon57_p = RAW_OUT_DIR / "reconstructed_rgb_ds057_dev_eval.npz"
    recon58_p = RAW_OUT_DIR / "reconstructed_rgb_ds058_native_dev_eval.npz"
    for rp in (recon57_p, recon58_p):
        if rp.exists():
            os.chmod(rp, 0o600)
            rp.unlink()

    np.savez_compressed(
        recon57_p,
        **{f"C1__{k}": v for k, v in arms57_c1.items()},
        **{f"C0__{k}": v for k, v in arms57_c0.items()},
        **jitter_recon_57,
    )
    os.chmod(recon57_p, 0o400)
    np.savez_compressed(recon58_p, **{f"C1__{k}": v for k, v in arms58_c1.items()})
    os.chmod(recon58_p, 0o400)

    blind57_json = RAW_OUT_DIR / "blind_dual_judges_ds057_dev_eval.json"
    blind58_json = RAW_OUT_DIR / "blind_dual_judges_ds058_native_dev_eval.json"
    scorer_py = ROUND_DIR / "scripts" / "isolated_r025_blind_judges.py"

    for mode_arg, r_p, o_j in (
        ("score_ds057", recon57_p, blind57_json),
        ("score_ds058_native", recon58_p, blind58_json),
    ):
        subprocess.run(
            [sys.executable, "-B", str(scorer_py), "--mode", mode_arg, "--recon_npz", str(r_p), "--out_json", str(o_j)],
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
        )

    b57 = json.loads(blind57_json.read_text(encoding="utf-8"))
    b58 = json.loads(blind58_json.read_text(encoding="utf-8"))

    # =========================================================================
    # Summarize 4-Region Distortion, Dual-Judge 5-Cell Matrices, Envelope & Bootstrap Gates
    # =========================================================================
    MAIN_11_ARMS = [
        "I0_Joint_THardMBR",
        "I1_DirectTemplate_AP",
        "I2_Frozen_HardPaste",
        "I3_Frozen_4ParamShrinkageRGB",
        "I4_Frozen_1ParamHighFreqResidual",
        "I5_Frozen_CalibratedContrastOverlay",
        "I5b_Frozen_MorphRingInpaintOverlay",
        "I6_Joint_LossWeightBest",
        "I7_Joint_TextBoostAttnFusion",
        "I8_DedicatedBg_PlainAlpha",
        "I9_DedicatedBg_ContrastCompositor",
    ]
    SWEEP_KEYS = [f"I6_Sweep_lam{str(v).replace('.', 'p')}" for v in LAMBDA_CE_SWEEP]

    masks57_ev = extract_gt_four_region_masks(x57_ev_u8)
    masks58_ev = extract_gt_four_region_masks(x58_ev_u8)

    def summarize_condition(
        cond_prefix: str,
        arms_u8: Dict[str, np.ndarray],
        gt_u8: np.ndarray,
        gt_masks: Dict[str, np.ndarray],
        true_s: List[str],
        dec_s: List[str],
        blind_keys: Dict[str, Dict[str, object]],
    ) -> Tuple[Dict[str, Dict[str, object]], Dict[str, Dict[str, np.ndarray]]]:
        arm_table: Dict[str, Dict[str, object]] = {}
        arm_vecs: Dict[str, Dict[str, np.ndarray]] = {}
        for ak in MAIN_11_ARMS + SWEEP_KEYS:
            dist_s, dist_v = compute_four_region_distortion(arms_u8[ak], gt_u8, gt_masks)
            bk = blind_keys[f"{cond_prefix}__{ak}"]
            vp, sp = compute_5cell_from_strings(true_s, dec_s, bk["primary_pred_strings"])  # type: ignore[arg-type]
            vs, ss = compute_5cell_from_strings(true_s, dec_s, bk["secondary_pred_strings"])  # type: ignore[arg-type]
            agree_ps = 100.0 * float(np.mean([a == b for a, b in zip(bk["primary_pred_strings"], bk["secondary_pred_strings"])]))  # type: ignore[arg-type]
            arm_table[ak] = {
                "distortion_4region": dist_s,
                "primary_judge_5cell": sp,
                "secondary_bigru_judge_5cell": ss,
                "inter_judge_exact_string_agreement_pct": agree_ps,
            }
            arm_vecs[ak] = {
                **dist_v,
                **{f"prim_{k}": v for k, v in vp.items()},
                **{f"sec_{k}": v for k, v in vs.items()},
                "prim_str": np.array(bk["primary_pred_strings"], dtype="<U8"),
                "sec_str": np.array(bk["secondary_pred_strings"], dtype="<U8"),
            }
        return arm_table, arm_vecs

    tab57_c1, vec57_c1 = summarize_condition("C1", arms57_c1, x57_ev_u8, masks57_ev, true57_strs, fe57_c1["dec_strs"], b57["keys"])  # type: ignore[arg-type]
    tab57_c0, vec57_c0 = summarize_condition("C0", arms57_c0, x57_ev_u8, masks57_ev, true57_strs, fe57_c0["dec_strs"], b57["keys"])  # type: ignore[arg-type]
    tab58_c1, vec58_c1 = summarize_condition("C1", arms58_c1, x58_ev_u8, masks58_ev, true58_strs, dec58_strs, b58["keys"])

    # Compute Linear-MSE Randomized Mixture Upper Envelope of `{I0} U I6_Sweep` (`Gate I-3`)!
    def compute_linear_mse_envelope_wc_at_target_mse(
        tab_cond: Dict[str, Dict[str, object]], target_mse_whole: float
    ) -> Dict[str, float]:
        pts = [("I0_Joint_THardMBR", float(tab_cond["I0_Joint_THardMBR"]["distortion_4region"]["mse_pool_whole"]), float(tab_cond["I0_Joint_THardMBR"]["primary_judge_5cell"]["W_c_pct"]))]  # type: ignore[index]
        for sk in SWEEP_KEYS:
            pts.append((sk, float(tab_cond[sk]["distortion_4region"]["mse_pool_whole"]), float(tab_cond[sk]["primary_judge_5cell"]["W_c_pct"])))  # type: ignore[index]
        best_env = max((w for _, m, w in pts if m <= target_mse_whole + 1e-12), default=min(w for _, _, w in pts))
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                _, m1, w1 = pts[i]
                _, m2, w2 = pts[j]
                if (m1 <= target_mse_whole <= m2) or (m2 <= target_mse_whole <= m1):
                    if abs(m2 - m1) > 1e-12:
                        alpha = (target_mse_whole - m1) / (m2 - m1)
                        best_env = max(best_env, (1.0 - alpha) * w1 + alpha * w2)
        return {
            "target_mse_pool_whole": target_mse_whole,
            "joint_sweep_max_unconstrained_Wc_pct": max(w for _, _, w in pts),
            "joint_linear_mse_mixture_upper_envelope_Wc_at_I9_mse_pct": best_env,
        }

    env57_c1 = compute_linear_mse_envelope_wc_at_target_mse(
        tab57_c1, float(tab57_c1["I9_DedicatedBg_ContrastCompositor"]["distortion_4region"]["mse_pool_whole"])  # type: ignore[index]
    )
    env58_c1 = compute_linear_mse_envelope_wc_at_target_mse(
        tab58_c1, float(tab58_c1["I9_DedicatedBg_ContrastCompositor"]["distortion_4region"]["mse_pool_whole"])  # type: ignore[index]
    )

    # Bootstrap weights (`20,000` independent source clusters: `1,000` plates on DS-057, `53` merchant clusters on DS-058)
    w_boot57 = build_cluster_weight_matrix(np.arange(len(true57_strs), dtype=np.int32), N_BOOT, SEED_BOOT_20K)
    w_boot58 = build_cluster_weight_matrix(ev58["merchant_cluster_id"], N_BOOT, SEED_BOOT_20K + 7)

    # Gate I-4 Controlled Target-Translation Uncertainty Sweep Analysis (`sigma in {0, 0.5, 1.0, 2.0} px`)
    jitter_summary: Dict[str, object] = {}
    jitter_g_vecs: Dict[str, np.ndarray] = {}
    dt57_vec = vec57_c1["I0_Joint_THardMBR"]["prim_d_eq_t"]
    for sig_px in JITTER_SIGMA_PX_GRID:
        tag = str(sig_px).replace(".", "p")
        kj = f"JITTER__sig{tag}__Joint"
        kc = f"JITTER__sig{tag}__Comp"
        dj, _ = compute_four_region_distortion(jitter_recon_57[kj], x57_ev_u8, masks57_ev)
        dc, _ = compute_four_region_distortion(jitter_recon_57[kc], x57_ev_u8, masks57_ev)
        vj_p, sj_p = compute_5cell_from_strings(true57_strs, fe57_c1["dec_strs"], b57["keys"][kj]["primary_pred_strings"])  # type: ignore[arg-type]
        vc_p, sc_p = compute_5cell_from_strings(true57_strs, fe57_c1["dec_strs"], b57["keys"][kc]["primary_pred_strings"])  # type: ignore[arg-type]
        _, sj_s = compute_5cell_from_strings(true57_strs, fe57_c1["dec_strs"], b57["keys"][kj]["secondary_pred_strings"])  # type: ignore[arg-type]
        _, sc_s = compute_5cell_from_strings(true57_strs, fe57_c1["dec_strs"], b57["keys"][kc]["secondary_pred_strings"])  # type: ignore[arg-type]
        jitter_g_vecs[str(sig_px)] = vc_p["dt_and_rd"] - vj_p["dt_and_rd"]
        jitter_summary[str(sig_px)] = {
            "sigma_px": sig_px,
            "joint_primary_Wc_pct": sj_p["W_c_pct"],
            "comp_primary_Wc_pct": sc_p["W_c_pct"],
            "delta_Wc_comp_minus_joint_pp": float(sc_p["W_c_pct"]) - float(sj_p["W_c_pct"]),
            "joint_secondary_Wc_pct": sj_s["W_c_pct"],
            "comp_secondary_Wc_pct": sc_s["W_c_pct"],
            "joint_psnr_pool_whole_db": dj["psnr_pool_whole_db"],
            "comp_psnr_pool_whole_db": dc["psnr_pool_whole_db"],
            "joint_psnr_pool_boundary2px_db": dj["psnr_pool_boundary_2px_db"],
            "comp_psnr_pool_boundary2px_db": dc["psnr_pool_boundary_2px_db"],
        }

    # Bootstrap `g(1.0) - g(0.0) > +2.00 pp` interaction (`Gate I-4`)
    diff_g10_g00 = jitter_g_vecs["1.0"] - jitter_g_vecs["0.0"]
    b_den57_dt = np.maximum(w_boot57 @ dt57_vec, 1.0)
    b_inter_j = 100.0 * (w_boot57 @ diff_g10_g00) / b_den57_dt
    inter_pt = 100.0 * float(np.sum(diff_g10_g00)) / max(float(np.sum(dt57_vec)), 1.0)
    p_inter_gt2 = float((np.sum(b_inter_j <= 2.0) + 1.0) / (len(b_inter_j) + 1.0))
    jitter_interaction = {
        "delta_Wc_at_sigma0_pp": float(jitter_summary["0.0"]["delta_Wc_comp_minus_joint_pp"]),  # type: ignore[index]
        "abs_delta_Wc_at_sigma0_lt_1pp": abs(float(jitter_summary["0.0"]["delta_Wc_comp_minus_joint_pp"])) < 1.0,  # type: ignore[index]
        "interaction_g1p0_minus_g0p0_pp": inter_pt,
        "interaction_ci95_pp": [float(np.quantile(b_inter_j, 0.025)), float(np.quantile(b_inter_j, 0.975))],
        "interaction_lower95_1sided_pp": float(np.quantile(b_inter_j, 0.05)),
        "p_boot_interaction_gt_2pp": p_inter_gt2,
    }

    # =========================================================================
    # Confirmatory Hypothesis Components (`H1a_R025`, `H1b_R025`, `H1c_R025`)
    # =========================================================================
    def eval_dataset_gates(
        vec_d: Dict[str, Dict[str, np.ndarray]],
        w_b: np.ndarray,
        locked_ass: str,
    ) -> Dict[str, object]:
        v0 = vec_d["I0_Joint_THardMBR"]
        v1 = vec_d["I1_DirectTemplate_AP"]
        vA = vec_d[locked_ass]
        v5 = vec_d["I5_Frozen_CalibratedContrastOverlay"]
        v5b = vec_d["I5b_Frozen_MorphRingInpaintOverlay"]
        v6 = vec_d["I6_Joint_LossWeightBest"]
        v7 = vec_d["I7_Joint_TextBoostAttnFusion"]
        v9 = vec_d["I9_DedicatedBg_ContrastCompositor"]

        n_all = np.ones(len(v0["prim_d_eq_t"]), dtype=np.float64)
        dt_m = v0["prim_d_eq_t"]

        # H1a components: I9 vs I0 whole & ink PSNR (>= -0.20 dB), I9 vs I1 W_c (>= -2.00 pp) & EM (>= -1.00 pp)
        h1a_psnr_w = boot_pooled_psnr_diff(v9["num_whole"], v0["num_whole"], v0["den_whole"], w_b, -0.20)
        h1a_psnr_i = boot_pooled_psnr_diff(v9["num_ink"], v0["num_ink"], v0["den_ink"], w_b, -0.20)
        h1a_wc_vs_i1 = boot_ratio_diff_and_c80(v9["prim_dt_and_rd"], v1["prim_dt_and_rd"], v0["prim_dt_and_rd"], dt_m, w_b, 100.0, -2.00)
        h1a_em_vs_i1 = boot_ratio_diff_and_c80(v9["prim_r_eq_t"], v1["prim_r_eq_t"], v0["prim_r_eq_t"], n_all, w_b, 100.0, -1.00)

        # H1b components: I9 vs locked frozen overlay assassin AND across all 5 frozen overlays I2..I5b!
        h1b_prim_wc = boot_ratio_diff_and_c80(v9["prim_dt_and_rd"], vA["prim_dt_and_rd"], v0["prim_dt_and_rd"], dt_m, w_b, 100.0, 1.00)
        h1b_sec_wc = boot_ratio_diff_and_c80(v9["sec_dt_and_rd"], vA["sec_dt_and_rd"], v0["sec_dt_and_rd"], dt_m, w_b, 100.0, 0.00)
        h1b_psnr_w_vs_ass = boot_pooled_psnr_diff(v9["num_whole"], vA["num_whole"], v0["den_whole"], w_b, 0.0)
        h1b_psnr_i_vs_ass = boot_pooled_psnr_diff(v9["num_ink"], vA["num_ink"], v0["den_ink"], w_b, 0.0)
        frozen_5_arms = [
            "I2_Frozen_HardPaste",
            "I3_Frozen_4ParamShrinkageRGB",
            "I4_Frozen_1ParamHighFreqResidual",
            "I5_Frozen_CalibratedContrastOverlay",
            "I5b_Frozen_MorphRingInpaintOverlay",
        ]
        all_5_frozen_wc = {
            fk: boot_ratio_diff_and_c80(v9["prim_dt_and_rd"], vec_d[fk]["prim_dt_and_rd"], v0["prim_dt_and_rd"], dt_m, w_b, 100.0, 1.00)
            for fk in frozen_5_arms
        }
        h1b_vs_i5 = all_5_frozen_wc["I5_Frozen_CalibratedContrastOverlay"]
        h1b_vs_i5b = all_5_frozen_wc["I5b_Frozen_MorphRingInpaintOverlay"]

        # H1c components: I9 vs I6 (loss sweep) & I7 (TextBoost)
        h1c_vs_i6_wc = boot_ratio_diff_and_c80(v9["prim_dt_and_rd"], v6["prim_dt_and_rd"], v0["prim_dt_and_rd"], dt_m, w_b, 100.0, 1.00)
        h1c_vs_i6_psnr = boot_pooled_psnr_diff(v9["num_whole"], v6["num_whole"], v0["den_whole"], w_b, 0.20)
        h1c_vs_i7_wc = boot_ratio_diff_and_c80(v9["prim_dt_and_rd"], v7["prim_dt_and_rd"], v0["prim_dt_and_rd"], dt_m, w_b, 100.0, 1.00)
        h1c_vs_i7_psnr = boot_pooled_psnr_diff(v9["num_whole"], v7["num_whole"], v0["den_whole"], w_b, 0.20)

        return {
            "locked_frozen_assassin": locked_ass,
            "H1a": {
                "psnr_whole_I9_vs_I0": h1a_psnr_w,
                "psnr_ink_I9_vs_I0": h1a_psnr_i,
                "Wc_I9_vs_I1_AP": h1a_wc_vs_i1,
                "EM_I9_vs_I1_AP": h1a_em_vs_i1,
            },
            "H1b": {
                "primary_Wc_I9_vs_locked_assassin": h1b_prim_wc,
                "secondary_BiGRU_Wc_I9_vs_locked_assassin": h1b_sec_wc,
                "psnr_whole_I9_vs_locked_assassin": h1b_psnr_w_vs_ass,
                "psnr_ink_I9_vs_locked_assassin": h1b_psnr_i_vs_ass,
                "primary_Wc_I9_vs_I5": h1b_vs_i5,
                "primary_Wc_I9_vs_I5b": h1b_vs_i5b,
                "primary_Wc_I9_vs_all_5_frozen_overlays": all_5_frozen_wc,
            },
            "H1c": {
                "primary_Wc_I9_vs_I6": h1c_vs_i6_wc,
                "psnr_whole_I9_vs_I6": h1c_vs_i6_psnr,
                "primary_Wc_I9_vs_I7_TextBoost": h1c_vs_i7_wc,
                "psnr_whole_I9_vs_I7_TextBoost": h1c_vs_i7_psnr,
            },
        }

    gates57 = eval_dataset_gates(vec57_c1, w_boot57, locked_assassin_57)
    gates58 = eval_dataset_gates(vec58_c1, w_boot58, locked_assassin_58)

    # Joint composite p-values across BOTH datasets (intersection-union max p-value over required sub-conditions!)
    p_h1a = max(
        float(gates57["H1a"]["psnr_whole_I9_vs_I0"]["p_boot_gt_floor"]),  # type: ignore[index]
        float(gates57["H1a"]["psnr_ink_I9_vs_I0"]["p_boot_gt_floor"]),  # type: ignore[index]
        float(gates57["H1a"]["Wc_I9_vs_I1_AP"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates57["H1a"]["EM_I9_vs_I1_AP"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates58["H1a"]["psnr_whole_I9_vs_I0"]["p_boot_gt_floor"]),  # type: ignore[index]
        float(gates58["H1a"]["psnr_ink_I9_vs_I0"]["p_boot_gt_floor"]),  # type: ignore[index]
        float(gates58["H1a"]["Wc_I9_vs_I1_AP"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates58["H1a"]["EM_I9_vs_I1_AP"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
    )
    p_h1b = max(
        float(gates57["H1b"]["primary_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates57["H1b"]["secondary_BiGRU_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates57["H1b"]["psnr_whole_I9_vs_locked_assassin"]["p_boot_gt_floor"]),  # type: ignore[index]
        float(gates57["H1b"]["psnr_ink_I9_vs_locked_assassin"]["p_boot_gt_floor"]),  # type: ignore[index]
        max(float(v["p_boot_P_minus_A_gt_margin"]) for v in gates57["H1b"]["primary_Wc_I9_vs_all_5_frozen_overlays"].values()),  # type: ignore[index]
        float(gates58["H1b"]["primary_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates58["H1b"]["secondary_BiGRU_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates58["H1b"]["psnr_whole_I9_vs_locked_assassin"]["p_boot_gt_floor"]),  # type: ignore[index]
        float(gates58["H1b"]["psnr_ink_I9_vs_locked_assassin"]["p_boot_gt_floor"]),  # type: ignore[index]
        max(float(v["p_boot_P_minus_A_gt_margin"]) for v in gates58["H1b"]["primary_Wc_I9_vs_all_5_frozen_overlays"].values()),  # type: ignore[index]
    )
    p_i6_57 = min(
        float(gates57["H1c"]["primary_Wc_I9_vs_I6"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates57["H1c"]["psnr_whole_I9_vs_I6"]["p_boot_gt_floor"]),  # type: ignore[index]
    )
    p_i7_57 = min(
        float(gates57["H1c"]["primary_Wc_I9_vs_I7_TextBoost"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates57["H1c"]["psnr_whole_I9_vs_I7_TextBoost"]["p_boot_gt_floor"]),  # type: ignore[index]
    )
    p_i6_58 = min(
        float(gates58["H1c"]["primary_Wc_I9_vs_I6"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates58["H1c"]["psnr_whole_I9_vs_I6"]["p_boot_gt_floor"]),  # type: ignore[index]
    )
    p_i7_58 = min(
        float(gates58["H1c"]["primary_Wc_I9_vs_I7_TextBoost"]["p_boot_P_minus_A_gt_margin"]),  # type: ignore[index]
        float(gates58["H1c"]["psnr_whole_I9_vs_I7_TextBoost"]["p_boot_gt_floor"]),  # type: ignore[index]
    )
    p_h1c = max(
        p_i6_57,
        p_i7_57,
        p_i6_58,
        p_i7_58,
        p_inter_gt2,
        0.0 if jitter_interaction["abs_delta_Wc_at_sigma0_lt_1pp"] else 1.0,
    )

    holm_exp1 = r024_exp1.holm_step_down_adjust({"H1a_R025": p_h1a, "H1b_R025": p_h1b, "H1c_R025": p_h1c}, alpha=0.05)

    # =========================================================================
    # Export Complete Public Item-Level & Summary CSV Ledgers (`< 1.5 MB` each!)
    # =========================================================================
    def export_summary_csv() -> None:
        rows = []
        for ds_tag, ch_tag, tab in (
            ("DS057_WholePlate", "C1_Primary", tab57_c1),
            ("DS057_WholePlate", "C0_MatchedAWGN", tab57_c0),
            ("DS058_SROIE_Native", "C1_Primary", tab58_c1),
        ):
            for ak in MAIN_11_ARMS + SWEEP_KEYS:
                t = tab[ak]
                d4 = t["distortion_4region"]  # type: ignore[index]
                p5 = t["primary_judge_5cell"]  # type: ignore[index]
                s5 = t["secondary_bigru_judge_5cell"]  # type: ignore[index]
                rows.append({
                    "dataset": ds_tag,
                    "channel": ch_tag,
                    "arm": ak,
                    "n_items": p5["n_items"],
                    "decoded_msg_em_pct": round(float(p5["decoded_msg_em_pct"]), 4),
                    "primary_blind_em_pct": round(float(p5["blind_pixel_em_pct"]), 4),
                    "primary_Wc_pct": round(float(p5["W_c_pct"]), 4),
                    "primary_U_rescue_pct": round(float(p5["U_rescue_pct"]), 4),
                    "primary_W_wrong_pct": round(float(p5["W_wrong_pct"]), 4),
                    "primary_H_copy_pct": round(float(p5["H_copy_unconditional_pct"]), 4),
                    "secondary_bigru_em_pct": round(float(s5["blind_pixel_em_pct"]), 4),
                    "secondary_bigru_Wc_pct": round(float(s5["W_c_pct"]), 4),
                    "inter_judge_agree_pct": round(float(t["inter_judge_exact_string_agreement_pct"]), 4),
                    "psnr_pool_whole_db": round(float(d4["psnr_pool_whole_db"]), 4),
                    "psnr_pool_ink_db": round(float(d4["psnr_pool_ink_db"]), 4),
                    "psnr_pool_boundary2px_db": round(float(d4["psnr_pool_boundary_2px_db"]), 4),
                    "psnr_pool_background_db": round(float(d4["psnr_pool_background_db"]), 4),
                    "psnr_mean_whole_db": round(float(d4["psnr_mean_whole_db"]), 4),
                    "mse_pool_whole": round(float(d4["mse_pool_whole"]), 7),
                    "mse_pool_ink": round(float(d4["mse_pool_ink"]), 7),
                    "mse_pool_boundary2px": round(float(d4["mse_pool_boundary_2px"]), 7),
                    "mse_pool_background": round(float(d4["mse_pool_background"]), 7),
                })
        csv_p = out_dir / "dev_eval_11arms_4region_and_dual_judge_summary.csv"
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def export_item_ledger_csv(
        fname: str,
        cluster_ids: np.ndarray,
        true_s: List[str],
        dec_s: List[str],
        vec_d: Dict[str, Dict[str, np.ndarray]],
    ) -> None:
        short_map = {
            "I0_Joint_THardMBR": "I0",
            "I1_DirectTemplate_AP": "I1",
            "I2_Frozen_HardPaste": "I2",
            "I3_Frozen_4ParamShrinkageRGB": "I3",
            "I4_Frozen_1ParamHighFreqResidual": "I4",
            "I5_Frozen_CalibratedContrastOverlay": "I5",
            "I5b_Frozen_MorphRingInpaintOverlay": "I5b",
            "I6_Joint_LossWeightBest": "I6",
            "I7_Joint_TextBoostAttnFusion": "I7",
            "I8_DedicatedBg_PlainAlpha": "I8",
            "I9_DedicatedBg_ContrastCompositor": "I9",
        }
        v_ref = vec_d["I0_Joint_THardMBR"]
        fields = ["item_idx", "cluster_id", "true_str", "dec_str", "d_eq_t", "pix_ink", "pix_bnd2", "pix_bg"]
        for sk in short_map.values():
            fields.extend([f"{sk}_prim", f"{sk}_sec", f"{sk}_sq_whole", f"{sk}_sq_ink", f"{sk}_sq_bnd2", f"{sk}_sq_bg"])

        csv_p = out_dir / fname
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for i in range(len(true_s)):
                row: Dict[str, object] = {
                    "item_idx": i,
                    "cluster_id": int(cluster_ids[i]),
                    "true_str": true_s[i],
                    "dec_str": dec_s[i],
                    "d_eq_t": int(dec_s[i] == true_s[i]),
                    "pix_ink": int(v_ref["den_ink"][i]),
                    "pix_bnd2": int(v_ref["den_boundary_2px"][i]),
                    "pix_bg": int(v_ref["den_background"][i]),
                }
                for ak, sk in short_map.items():
                    va = vec_d[ak]
                    row[f"{sk}_prim"] = str(va["prim_str"][i])
                    row[f"{sk}_sec"] = str(va["sec_str"][i])
                    row[f"{sk}_sq_whole"] = round(float(va["num_whole"][i]), 5)
                    row[f"{sk}_sq_ink"] = round(float(va["num_ink"][i]), 5)
                    row[f"{sk}_sq_bnd2"] = round(float(va["num_boundary_2px"][i]), 5)
                    row[f"{sk}_sq_bg"] = round(float(va["num_background"][i]), 5)
                w.writerow(row)

    export_summary_csv()
    export_item_ledger_csv("ds057_c1_item_level_ledger.csv", np.arange(len(true57_strs), dtype=np.int32), true57_strs, fe57_c1["dec_strs"], vec57_c1)  # type: ignore[arg-type]
    export_item_ledger_csv("ds058_native_c1_item_level_ledger.csv", ev58["merchant_cluster_id"], true58_strs, dec58_strs, vec58_c1)

    fw_end = verify_triple_holdout_firewalls()
    summary_payload = {
        "round": "R025",
        "experiment_id": "R025-EXP1",
        "locked_before_dev_eval_touch": True,
        "triple_holdout_firewalls_start": fw_start,
        "triple_holdout_firewalls_end": fw_end,
        "verified_dual_blind_judges": {
            "ds057_primary_sha256": b57["verified_primary_checkpoint_sha256"],
            "ds057_secondary_bigru_sha256": b57["verified_secondary_checkpoint_sha256"],
            "ds057_recon_npz_sha256": b57["verified_recon_npz_sha256"],
            "ds058_native_primary_sha256": b58["verified_primary_checkpoint_sha256"],
            "ds058_native_secondary_bigru_sha256": b58["verified_secondary_checkpoint_sha256"],
            "ds058_native_recon_npz_sha256": b58["verified_recon_npz_sha256"],
        },
        "energy_audits": {
            "ds057_c1": fe57_c1["energy_audit"],
            "ds057_c0": fe57_c0["energy_audit"],
            "ds058_native_c1": {
                "n_frames": int(len(x58_frame)),
                "b_dim_symbols": 24,
                "d_prot_symbols": 16,
                "d_vis_symbols": 8,
                "measured_mean_energy": float(np.mean(e58_tot)),
                "max_abs_frame_energy_err": e58_err,
                "max_abs_prot_energy_err": ep58_err,
                "max_abs_vis_energy_err": ev58_err,
            },
        },
        "parameter_accounting": param_accounting,
        "ds057_c1_primary_table": tab57_c1,
        "ds057_c0_matched_awgn_table": tab57_c0,
        "ds058_native_c1_primary_table": tab58_c1,
        "joint_loss_sweep_linear_mse_upper_envelopes": {
            "ds057_c1": env57_c1,
            "ds058_native_c1": env58_c1,
        },
        "gate_I4_controlled_translation_uncertainty_sweep": {
            "per_sigma": jitter_summary,
            "interaction_test": jitter_interaction,
        },
        "confirmatory_gates": {
            "ds057_c1": gates57,
            "ds058_native_c1": gates58,
            "within_exp1_holm_preview": holm_exp1,
            "raw_composite_p_values_for_round_wide_6gate_holm": {
                "H1a_R025": p_h1a,
                "H1b_R025": p_h1b,
                "H1c_R025": p_h1c,
            },
        },
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R025-EXP1 COMPLETE in {time.time() - t0:.1f}s] "
        f"DS057_C1(I0 Wc={tab57_c1['I0_Joint_THardMBR']['primary_judge_5cell']['W_c_pct']:.2f}%/PSNR={tab57_c1['I0_Joint_THardMBR']['distortion_4region']['psnr_pool_whole_db']:.2f}dB, "
        f"Ass={tab57_c1[locked_assassin_57]['primary_judge_5cell']['W_c_pct']:.2f}%/PSNR={tab57_c1[locked_assassin_57]['distortion_4region']['psnr_pool_whole_db']:.2f}dB, "
        f"I9 Wc={tab57_c1['I9_DedicatedBg_ContrastCompositor']['primary_judge_5cell']['W_c_pct']:.2f}%/PSNR={tab57_c1['I9_DedicatedBg_ContrastCompositor']['distortion_4region']['psnr_pool_whole_db']:.2f}dB) | "
        f"DS058_Nat_C1(I0 Wc={tab58_c1['I0_Joint_THardMBR']['primary_judge_5cell']['W_c_pct']:.2f}%/PSNR={tab58_c1['I0_Joint_THardMBR']['distortion_4region']['psnr_pool_whole_db']:.2f}dB, "
        f"Ass={tab58_c1[locked_assassin_58]['primary_judge_5cell']['W_c_pct']:.2f}%/PSNR={tab58_c1[locked_assassin_58]['distortion_4region']['psnr_pool_whole_db']:.2f}dB, "
        f"I9 Wc={tab58_c1['I9_DedicatedBg_ContrastCompositor']['primary_judge_5cell']['W_c_pct']:.2f}%/PSNR={tab58_c1['I9_DedicatedBg_ContrastCompositor']['distortion_4region']['psnr_pool_whole_db']:.2f}dB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
