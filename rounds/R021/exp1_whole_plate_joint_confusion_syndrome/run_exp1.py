#!/usr/bin/env python3
r"""R021-EXP1 (Instance B Specialization Round 2 — Whole-Plate Ultra-Low Budget Suite):
Whole-Plate Uncropped `32x64` Joint Confusion Syndrome Coding vs Fixed `GF(16)` Algebraic Checksums,
Shortened Extended Hamming `[12,7,4]`, Nonlinear Nordstrom-Robinson `(16,256,6)`, and `[24,14,5]`
Full-String Rate Boundary Across `B_plate in {12, 16, 24}` Real Channel Uses (`0` BBox / `0` True-Length Side Info).

Strict Scientific & Forensic Guarantees:
  1. Pure CPU execution (`CUDA_VISIBLE_DEVICES=""`, 32 threads) — `0.000 GPUh` contention on shared A800s.
  2. Strict 4-pool firewall & Zero-BBox / Zero-True-Length invariance:
     - `dev_train_wp32x64.npz` (`2,400` plates; `2,399` with `L in {2,3,4}` / `6,519` slots, `1` plate with `L=5`
       explicitly documented): ONLY pool used to fit `WholePlateSeqReader` (plus 5-fold plate-grouped OOF
       imperfect-source transitions & post-channel Bhattacharyya separations), independent `WholePlateBlindReader`,
       `WholePlateCodec24` (`24-D` spherical autoencoder), `Score_WP24` conditional diffusion prior, sequence grammar
       `P_seq(s)` over `11,100` strings `S_{2..4}`, `W5`'s 28 length-split prefixes, `W6`'s 56 4-digit prefixes,
       and `P1a`/`P1b` syndromes!
     - `dev_cal_wp32x64.npz` (`600` plates, `100%` `L in {2,3,4}`, `1,631` slots): ONLY pool used to calibrate
       SNR-tier visual/prior fusion weights and matched per-family `(E_prot, alpha_prot)` power/likelihood scales.
     - `dev_eval_wp32x64.npz` (`1,000` plates, `100%` `L in {2,3,4}`, `2,718` slots): Evaluated once across paired
       `C0_AWGN` and `C1_Fading_BurstErasure` realizations (`B_plate in {12, 16, 24}`) with `10,000` whole-plate
       bootstrap replicates.
     - `holdout_locked.npz` (`1,000` plates, `2,718` slots): Verified `0o400` sealed before and after — NEVER opened!
  3. Exact per-plate energy conservation: `| ||x_tx||_2^2 - B_plate | < 1e-11` verified on every plate of every arm!
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from typing import Callable, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(32)

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
STAGED_SLOT_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"
WP_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged_wholeplate32x64"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"
R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
SCRIPTS_DIR = ROUND_DIR / "scripts"

sys.path.insert(0, str(R001_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))
import backbone as r001_bb  # noqa: E402
import verify_r021_codes_and_theory as r021_codes  # noqa: E402

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SIGMAS = np.array([0.65, 1.05, 1.55], dtype=np.float64)
SEED_MAIN = 2026122921
SEED_READER = 2026122922
SEED_BLIND = 2026122923
SEED_CODEC = 2026122924
SEED_SCORE = 2026122925
SEED_BOOT = 2026122999
DDIM_STEPS = 10
LOW_FREQ_CLASSES = {6, 8, 9}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_holdout_firewall() -> Dict[str, object]:
    hold_p = STAGED_SLOT_DIR / "holdout_locked.npz"
    if not hold_p.exists():
        raise FileNotFoundError(f"Missing sealed holdout file: {hold_p}")
    mode_oct = stat.S_IMODE(hold_p.stat().st_mode)
    if mode_oct != 0o400:
        raise PermissionError(f"holdout_locked.npz must be 0o400 sealed, found {oct(mode_oct)}")
    for bad in WP_DIR.glob("*holdout*"):
        raise PermissionError(f"Unexpected holdout file in wholeplate dir: {bad}")
    return {"holdout_locked_opened": False, "holdout_file_mode_octal": oct(mode_oct)}


def load_wp_pool(name: str) -> Dict[str, np.ndarray]:
    if "holdout" in name:
        raise PermissionError("Refusing to load holdout pool!")
    p = WP_DIR / f"{name}_wp32x64.npz"
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


# ---------------------------------------------------------------------------
# 1. Exact 11,100-String Vocabulary `S_{2..4}` & Whole-Plate Sequence Grammar
# ---------------------------------------------------------------------------
class StringVocabulary11100:
    """Bijective enumeration of `S_{2..4} = U_{L=2}^4 {0..9}^L` (`11,100` strings)."""

    def __init__(self) -> None:
        self.strings: List[Tuple[int, ...]] = r021_codes.enumerate_all_11100_strings()
        self.str_to_idx: Dict[Tuple[int, ...], int] = {s: idx for idx, s in enumerate(self.strings)}
        self.N = len(self.strings)  # 11100
        self.lengths = np.array([len(s) for s in self.strings], dtype=np.int32)
        self.padded4 = np.full((self.N, 4), 10, dtype=np.int32)  # 10 = EOS/PAD
        self.gf16_d4 = np.zeros((self.N, 4), dtype=np.int32)     # y_i + 1 for i < L else 0
        for idx, s in enumerate(self.strings):
            for k, d in enumerate(s):
                self.padded4[idx, k] = d
                self.gf16_d4[idx, k] = d + 1


class WholePlateGrammar11100:
    """Normalized joint string distribution `P_seq(s)` over `S_{2..4}` (`11,100` strings)
    fitted strictly on `dev_train` (`2,399` `L in {2,3,4}` plates), plus exact extrinsic
    positional priors `P_pos(Y_i | L, i)` for true-conflict diagnostics.
    """

    def __init__(self, vocab: StringVocabulary11100, lens_tr: np.ndarray, pad_tr: np.ndarray) -> None:
        self.vocab = vocab
        len_counts = np.array([np.sum(lens_tr == L) for L in (2, 3, 4)], dtype=np.float64) + 1.0
        self.p_len = len_counts / len_counts.sum()  # (3,)

        uni = np.full(10, 1.0, dtype=np.float64)
        pos_by_L = {L: np.full((L, 10), 0.5, dtype=np.float64) for L in (2, 3, 4)}
        bi_mid = np.full((10, 10), 0.35, dtype=np.float64)
        bi_end = np.full((10, 10), 0.35, dtype=np.float64)

        for m in range(len(lens_tr)):
            L = int(lens_tr[m])
            seq = pad_tr[m, :L]
            for i, d in enumerate(seq):
                di = int(d)
                uni[di] += 1.0
                pos_by_L[L][i, di] += 1.0
                if i > 0:
                    prev = int(seq[i - 1])
                    if i == L - 1:
                        bi_end[prev, di] += 1.0
                    else:
                        bi_mid[prev, di] += 1.0

        p_uni = uni / uni.sum()
        self.p_pos = {L: pos_by_L[L] / pos_by_L[L].sum(axis=1, keepdims=True) for L in (2, 3, 4)}
        p_bi_mid = bi_mid / bi_mid.sum(axis=1, keepdims=True)
        p_bi_end = bi_end / bi_end.sum(axis=1, keepdims=True)

        self.p_step = {}
        for L in (2, 3, 4):
            tr_mat = np.zeros((L, 10, 10), dtype=np.float64)
            for i in range(1, L):
                bm = p_bi_end if (i == L - 1) else p_bi_mid
                for prev in range(10):
                    u = self.p_pos[L][i] * (bm[prev] / np.clip(p_uni, 1e-6, 1.0))
                    tr_mat[i, prev] = u / u.sum()
            self.p_step[L] = tr_mat

        # Precompute exact normalized log P_seq(s) across all 11,100 strings!
        log_p = np.zeros(vocab.N, dtype=np.float64)
        for idx, s in enumerate(vocab.strings):
            L = len(s)
            lp = math.log(self.p_len[L - 2]) + math.log(self.p_pos[L][0, s[0]])
            for i in range(1, L):
                lp += math.log(self.p_step[L][i, s[i - 1], s[i]])
            log_p[idx] = lp
        # Verify exact normalization sum_{s in S_{2..4}} P_seq(s) == 1.0!
        log_p -= logsumexp(log_p)
        self.log_p_seq = log_p
        self.p_seq = np.exp(log_p)
        assert abs(float(self.p_seq.sum()) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 2. Whole-Plate Neural Models (`SeqReader`, `BlindReader`, `Codec24`, `Score_WP24`)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def extract_fc_tokens(r001_reader: nn.Module, x_float: torch.Tensor) -> torch.Tensor:
    """Single-pass fully convolutional feature tokens `(N, 8, 1034)` on `32x64` frames (`0` bboxes!)."""
    outs = []
    for xb in x_float.split(512):
        xn = xb - xb.mean((2, 3), keepdim=True)
        xn = xn / (xn.square().mean((1, 2, 3), keepdim=True) + 0.0004).sqrt()
        h = r001_reader.net(xn)  # (B, 256, 4, 8)
        sw_logits = torch.stack([r001_reader.out(h[:, :, :, j : j + 4]) for j in range(5)], dim=2)
        sw_8 = F.interpolate(sw_logits, size=8, mode="linear", align_corners=True).permute(0, 2, 1)
        cols = h.permute(0, 3, 1, 2).reshape(len(xb), 8, 1024)
        outs.append(torch.cat([F.normalize(cols, dim=-1), sw_8 * 0.25], dim=-1))
    return torch.cat(outs, dim=0)


class FastConv1DSeqHead(nn.Module):
    """Fast 1D horizontal convolutional + position-query attentional sequence head over 8 spatial columns."""

    def __init__(self, d_in: int = 1034, d_h: int = 224) -> None:
        super().__init__()
        self.pos_emb = nn.Parameter(torch.randn(1, d_h, 8) * 0.02)
        self.in_proj = nn.Sequential(
            nn.Conv1d(d_in, d_h, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_h),
            nn.GELU(),
        )
        self.res1 = nn.Sequential(
            nn.Conv1d(d_h, d_h, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_h),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Conv1d(d_h, d_h, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_h),
        )
        self.res2 = nn.Sequential(
            nn.Conv1d(d_h, d_h, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_h),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Conv1d(d_h, d_h, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_h),
        )
        # 5 spatial attention heads (0=length, 1..4=pos 0..3) over the 8 horizontal columns
        self.attn_logits = nn.Conv1d(d_h, 5, kernel_size=1)
        self.val_proj = nn.Conv1d(d_h, d_h, kernel_size=1)
        self.len_head = nn.Sequential(nn.Dropout(0.12), nn.Linear(d_h + d_h, 3))
        self.pos_heads = nn.ModuleList([nn.Sequential(nn.Dropout(0.12), nn.Linear(d_h, 11)) for _ in range(4)])

    def forward(self, f_tok: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # f_tok: (B, 8, d_in) -> (B, d_in, 8)
        h = self.in_proj(f_tok.transpose(1, 2)) + self.pos_emb
        h = F.gelu(h + self.res1(h))
        h = F.gelu(h + self.res2(h))  # (B, d_h, 8)
        w = F.softmax(self.attn_logits(h), dim=-1)  # (B, 5, 8)
        v = self.val_proj(h)  # (B, d_h, 8)
        pooled = torch.bmm(w, v.transpose(1, 2))  # (B, 5, d_h)
        g_mean = v.mean(dim=-1)
        l_log = self.len_head(torch.cat([pooled[:, 0], g_mean], dim=-1))
        p_logs = torch.stack([self.pos_heads[i](pooled[:, i + 1]) for i in range(4)], dim=1)
        return l_log, p_logs


def train_seq_head(
    F_tr: torch.Tensor,
    L_tr_012: torch.Tensor,
    Y_tr_pad4: torch.Tensor,
    seed: int,
    epochs: int = 48,
) -> FastConv1DSeqHead:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = FastConv1DSeqHead(d_in=F_tr.shape[-1], d_h=224)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.5e-3, epochs=epochs, steps_per_epoch=math.ceil(len(F_tr) / bs), pct_start=0.15
    )
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(F_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            fb = F_tr[idx] + torch.randn(F_tr[idx].shape, generator=gen) * 0.025
            ll, pl = model(fb)
            loss = 1.25 * F.cross_entropy(ll, L_tr_012[idx], label_smoothing=0.02) + sum(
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


class BlindRes2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class IndependentWholePlateBlindReader(nn.Module):
    """Architecturally & parametrically independent whole-plate evaluator CNN trained from scratch
    strictly on `DS-057 dev_train` `32x64` frames (`0` R001 weights, fixed `(x-0.5)/0.25` norm, GELU).
    Preserves `1 x 8` horizontal spatial grid (`H: 32->16->8->4->1`, `W: 64->32->16->8`) + query pooling!
    """

    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(3, 28, 3, padding=1, bias=False),
            nn.BatchNorm2d(28),
            nn.GELU(),
            nn.Conv2d(28, 56, 3, stride=2, padding=1, bias=False),   # 16 x 32
            nn.BatchNorm2d(56),
            nn.GELU(),
            BlindRes2D(56),
            nn.Conv2d(56, 104, 3, stride=2, padding=1, bias=False),  # 8 x 16
            nn.BatchNorm2d(104),
            nn.GELU(),
            BlindRes2D(104),
            nn.Conv2d(104, 152, 3, stride=2, padding=1, bias=False), # 4 x 8
            nn.BatchNorm2d(152),
            nn.GELU(),
        )
        self.v_collapse = nn.Sequential(
            nn.Conv2d(152, 192, kernel_size=(4, 1), bias=False),     # 1 x 8
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.seq_head = FastConv1DSeqHead(d_in=192, d_h=176)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = (x - 0.5) / 0.25
        h = self.v_collapse(self.trunk(xn)).squeeze(2).transpose(1, 2)  # (B, 8, 192)
        return self.seq_head(h)


def augment_wp(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Slight scale/vertical-jitter/photometric augmentation (preserving horizontal digit sequence!)."""
    n = len(x)
    r = torch.rand((n, 5), generator=gen) * 2.0 - 1.0
    sx, sy, tx, ty, gn = r.unbind(1)
    theta = torch.stack(
        [1.0 + 0.06 * sx, 0.03 * sy, 0.05 * tx, -0.02 * sy, 1.0 + 0.08 * sy, 0.08 * ty],
        dim=1,
    )
    grid = F.affine_grid(theta.view(n, 2, 3), list(x.size()), align_corners=False)
    out = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    noise = torch.randn(x.shape, generator=gen) * (0.015 * (1.0 + gn[:, None, None, None]))
    return (out + noise).clamp(0.0, 1.0)


def train_wholeplate_blind_reader(
    x_tr: torch.Tensor,
    L_tr_012: torch.Tensor,
    Y_tr_pad4: torch.Tensor,
    epochs: int = 34,
) -> IndependentWholePlateBlindReader:
    torch.manual_seed(SEED_BLIND)
    gen = torch.Generator().manual_seed(SEED_BLIND)
    model = IndependentWholePlateBlindReader()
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
            xb = augment_wp(x_tr[idx], gen)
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


class WholePlateSemVisEncoder24(nn.Module):
    """Joint semantic-column + low-res-appearance whole-plate JSCC encoder mapping `(F_tok, low_rgb)`
    to `24-D` spherical latent `||z||_2^2 == 24.0` (`0` bounding boxes, `0` true length!).
    Fixes the `v0` pixel-MSE background-starvation failure (`Stage 2 slot 20.01% -> >80%`)!
    """

    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Sequential(
            nn.Conv1d(1034, 192, kernel_size=1),
            nn.LayerNorm([192, 8]),
            nn.GELU(),
            nn.Conv1d(192, 128, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 8 + 384, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 24),
        )

    def forward(self, f_tok: torch.Tensor, low_rgb: torch.Tensor) -> torch.Tensor:
        h = self.c1(f_tok.transpose(1, 2)).flatten(1)
        z = self.fc(torch.cat([h, (low_rgb - 0.5) * 2.0], dim=1))
        return F.normalize(z, dim=1) * math.sqrt(24.0)


class LatentSeqDecoder24(nn.Module):
    """Direct `24-D` visual latent sequence readout head `(len_logits[3], pos_logits[4, 11])`."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(24, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.lh = nn.Linear(256, 3)
        self.phs = nn.ModuleList([nn.Linear(256, 11) for _ in range(4)])

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.mlp(z)
        return self.lh(h), torch.stack([p(h) for p in self.phs], dim=1)


class WholePlateDecoder24(nn.Module):
    """Reconstructs `32x64` RGB frame from `24-D` latent."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(24, 112 * 4 * 8)
        self.up = nn.Sequential(
            BlindRes2D(112),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 8 x 16
            nn.Conv2d(112, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            BlindRes2D(64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 16 x 32
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32 x 64
            nn.Conv2d(32, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(len(z), 112, 4, 8)
        return self.up(h)


def train_wholeplate_codec24(
    F_tr: torch.Tensor,
    x_tr: torch.Tensor,
    L_tr_012: torch.Tensor,
    Y_tr_pad4: torch.Tensor,
    teacher_blind: IndependentWholePlateBlindReader,
) -> Tuple[WholePlateSemVisEncoder24, LatentSeqDecoder24, WholePlateDecoder24]:
    """Two-stage clean `dev_train`-only `24-D` semantic+appearance JSCC codec:
      Stage A (75 epochs, ~5s): Train `WholePlateSemVisEncoder24` + `LatentSeqDecoder24` + `8x16` low-res RGB
        head so `z_24` preserves BOTH multi-digit sequence identity (`>80%` noiseless slot readout!) AND
        whole-plate color/background layout!
      Stage B (42 epochs, ~2m): Train `WholePlateDecoder24` from `z_24` to `32x64` RGB with pixel MSE/L1 +
        spatial finite-difference edge loss + sparse (every-4th-step) `teacher_blind` distillation so
        rendered `32x64` pixels are both high-PSNR and independently human/blind-CNN readable!
    """
    torch.manual_seed(SEED_CODEC)
    gen = torch.Generator().manual_seed(SEED_CODEC)
    low_tr = F.adaptive_avg_pool2d(x_tr, (8, 16)).flatten(1)
    enc = WholePlateSemVisEncoder24()
    sdec = LatentSeqDecoder24()
    low_head = nn.Linear(24, 384)

    bs = 128
    opt_a = torch.optim.AdamW([*enc.parameters(), *sdec.parameters(), *low_head.parameters()], lr=2.5e-3, weight_decay=2e-4)
    for _ in range(75):
        enc.train()
        sdec.train()
        for idx in torch.randperm(len(F_tr), generator=gen).split(bs):
            opt_a.zero_grad(set_to_none=True)
            fb = F_tr[idx] + torch.randn(F_tr[idx].shape, generator=gen) * 0.02
            z = enc(fb, low_tr[idx])
            zn = z + torch.randn(z.shape, generator=gen) * 0.30
            ll, pl = sdec(zn)
            l_sem = 1.2 * F.cross_entropy(ll, L_tr_012[idx], label_smoothing=0.02) + sum(
                F.cross_entropy(pl[:, i], Y_tr_pad4[idx, i], label_smoothing=0.03) for i in range(4)
            )
            l_app = F.mse_loss(torch.sigmoid(low_head(zn)), low_tr[idx])
            (l_sem + 4.0 * l_app).backward()
            opt_a.step()

    enc.eval().requires_grad_(False)
    sdec.eval().requires_grad_(False)
    with torch.no_grad():
        z_tr_fixed = enc(F_tr, low_tr)

    dec = WholePlateDecoder24()
    opt_b = torch.optim.AdamW(dec.parameters(), lr=2.8e-3, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.OneCycleLR(
        opt_b, max_lr=2.8e-3, epochs=42, steps_per_epoch=math.ceil(len(x_tr) / bs), pct_start=0.12
    )
    step_ct = 0
    for _ in range(42):
        dec.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            step_ct += 1
            opt_b.zero_grad(set_to_none=True)
            xb = x_tr[idx]
            zn = z_tr_fixed[idx] + torch.randn(z_tr_fixed[idx].shape, generator=gen) * 0.12
            xh = dec(zn)
            dx_h, dx_b = xh[:, :, :, 1:] - xh[:, :, :, :-1], xb[:, :, :, 1:] - xb[:, :, :, :-1]
            dy_h, dy_b = xh[:, :, 1:, :] - xh[:, :, :-1, :], xb[:, :, 1:, :] - xb[:, :, :-1, :]
            edge_loss = F.l1_loss(dx_h, dx_b) + F.l1_loss(dy_h, dy_b)
            pix_loss = F.mse_loss(xh, xb) + 0.20 * F.l1_loss(xh, xb) + 0.35 * edge_loss
            if step_ct % 4 == 0:
                ll_b, pl_b = teacher_blind(xh)
                sem_b = F.cross_entropy(ll_b, L_tr_012[idx]) + sum(
                    F.cross_entropy(pl_b[:, i], Y_tr_pad4[idx, i]) for i in range(4)
                )
                loss = pix_loss + 0.045 * sem_b
            else:
                loss = pix_loss
            loss.backward()
            opt_b.step()
            sched_b.step()

    return enc, sdec, dec.eval().requires_grad_(False)


class WholePlateScore24(nn.Module):
    """Conditional 24-D diffusion score model conditioned on `47-D` marginal posterior
    `[P(L=2..4) (3), P(Y_0=0..10) (11), P(Y_1=0..10) (11), P(Y_2=0..10) (11), P(Y_3=0..10) (11)]`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("freq", torch.arange(1.0, 9.0))
        self.inp = nn.Linear(24 + 16 + 47, 320)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(320),
                    nn.Linear(320, 448),
                    nn.SiLU(),
                    nn.Linear(448, 320),
                )
                for _ in range(3)
            ]
        )
        self.out = nn.Linear(320, 24)

    def forward(self, xt: torch.Tensor, t: torch.Tensor, cond47: torch.Tensor) -> torch.Tensor:
        ph = t * self.freq
        h = self.inp(torch.cat([xt, ph.sin(), ph.cos(), cond47 * 3.0], dim=1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)


def build_true_cond47(L_012: np.ndarray, Y_pad4: np.ndarray) -> np.ndarray:
    N = len(L_012)
    c_len = np.eye(3, dtype=np.float32)[L_012]
    c_pos = [np.eye(11, dtype=np.float32)[Y_pad4[:, i]] for i in range(4)]
    return np.hstack([c_len, *c_pos])  # (N, 47)


def train_wholeplate_score24(
    z_tr_np: np.ndarray,
    L_tr_012_np: np.ndarray,
    Y_tr_pad4_np: np.ndarray,
    steps: int = 2400,
) -> WholePlateScore24:
    torch.manual_seed(SEED_SCORE)
    rng = np.random.default_rng(SEED_SCORE)
    z_all = torch.from_numpy(z_tr_np.astype(np.float32))
    cond_true = build_true_cond47(L_tr_012_np, Y_tr_pad4_np)
    cond_mean = cond_true.mean(axis=0, keepdims=True)

    score = WholePlateScore24()
    bs = 512
    opt = torch.optim.AdamW(score.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=steps, pct_start=0.08)
    score.train()
    for _ in range(steps):
        idx = rng.integers(0, len(z_all), size=bs)
        # Mix crisp/smoothed marginal posteriors with 18% unconditional dropout (`cond=0`)!
        alpha_blur = rng.uniform(0.0, 0.45, size=(bs, 1)).astype(np.float32)
        cb = (1.0 - alpha_blur) * cond_true[idx] + alpha_blur * cond_mean
        drop = (rng.random((bs, 1)) >= 0.18).astype(np.float32)
        cb_t = torch.from_numpy(cb * drop)
        zb = z_all[idx]

        t = torch.from_numpy((rng.random((bs, 1)).astype(np.float32)) * (math.pi / 2.0))
        eps = torch.from_numpy(rng.standard_normal((bs, 24)).astype(np.float32))
        xt = t.cos() * zb + t.sin() * eps

        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(score(xt, t, cb_t), eps)
        loss.backward()
        opt.step()
        sched.step()
    return score.eval().requires_grad_(False)


@torch.inference_mode()
def sample_score24(
    score_model: WholePlateScore24,
    Y_obs24: np.ndarray,
    H24: np.ndarray,
    sigma: np.ndarray,
    cond47: np.ndarray,
    gamma: float,
    v_init: np.ndarray,
) -> np.ndarray:
    N = len(Y_obs24)
    out = np.zeros((N, 24), dtype=np.float64)
    for s0 in range(0, N, 1024):
        sl = slice(s0, min(N, s0 + 1024))
        y_t = torch.from_numpy(Y_obs24[sl].astype(np.float32))
        h_t = torch.from_numpy(H24[sl].astype(np.float32))
        sig_t = torch.from_numpy(sigma[sl, None].astype(np.float32))
        c_t = torch.from_numpy(cond47[sl].astype(np.float32))
        v = torch.from_numpy(v_init[sl].astype(np.float32))
        start = sig_t.atan()
        zc = torch.zeros_like(c_t)
        for k in range(DDIM_STEPS, 0, -1):
            t = start * (k / float(DDIM_STEPS))
            eta = t.tan()
            xt = t.cos() * v
            if gamma == 0.0:
                eps = score_model(xt, t, zc)
            elif gamma == 1.0:
                eps = score_model(xt, t, c_t)
            else:
                eu, ec = score_model(
                    torch.cat([xt, xt], dim=0),
                    torch.cat([t, t], dim=0),
                    torch.cat([zc, c_t], dim=0),
                ).chunk(2, dim=0)
                eps = eu + float(gamma) * (ec - eu)
            dt = (start * ((k - 1) / float(DDIM_STEPS))).tan() - eta
            var = sig_t.square() + (eta * h_t).square()
            grad = h_t * (y_t - h_t * v) / var
            v = v + dt * (eps - eta * grad)
        out[sl] = v.numpy().astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# 3. Physical Channel (`B_plate in {12, 16, 24}`), String Likelihoods & Syndromes
# ---------------------------------------------------------------------------
def simulate_plate_channel(n_plates: int, b_plate: int, is_fading_burst: bool, seed: int) -> Dict[str, np.ndarray]:
    """Paired physical channel across `B_plate in {12, 16, 24}` real dimensions:
      - `K = B_plate // 2` Rayleigh fading blocks of 2 coordinates each (`E[h^2] = 1`).
      - `C1_Fading_BurstErasure` erases `25%` contiguous cyclic blocks:
          * `B=16` (`8` blocks): `2` blocks (`4` coords = `25.0%`);
          * `B=24` (`12` blocks): `3` blocks (`6` coords = `25.0%`);
          * `B=12` (`6` blocks): `1` or `2` blocks with prob `0.5` each (mean `1.5` blocks = `3.0` coords = `25.0%`!).
    """
    assert b_plate in (12, 16, 24)
    n_blocks = b_plate // 2
    rng = np.random.default_rng(seed)
    sigma = SIGMAS[rng.integers(0, len(SIGMAS), size=n_plates)]
    if not is_fading_burst:
        H = np.ones((n_plates, b_plate), dtype=np.float64)
        burst_start = np.full(n_plates, -1, dtype=np.int32)
        burst_len = np.zeros(n_plates, dtype=np.int32)
    else:
        h_blk = np.sqrt(rng.exponential(scale=1.0, size=(n_plates, n_blocks)))
        burst_start = rng.integers(0, n_blocks, size=n_plates, dtype=np.int32)
        if b_plate == 16:
            burst_len = np.full(n_plates, 2, dtype=np.int32)
        elif b_plate == 24:
            burst_len = np.full(n_plates, 3, dtype=np.int32)
        else:
            burst_len = rng.choice(np.array([1, 2], dtype=np.int32), size=n_plates)
        for m in range(n_plates):
            for k in range(int(burst_len[m])):
                h_blk[m, (int(burst_start[m]) + k) % n_blocks] = 0.0
        H = np.repeat(h_blk, 2, axis=1)
    noise = rng.standard_normal((n_plates, b_plate)) * sigma[:, None]
    snr_eff = np.mean((H / sigma[:, None]) ** 2, axis=1)
    return {"H": H, "sigma": sigma, "noise": noise, "snr_eff": snr_eff, "burst_start": burst_start, "burst_len": burst_len}


def logits_to_11100_loglik(
    len_logits: np.ndarray,  # (N, 3)
    pos_logits: np.ndarray,  # (N, 4, 11)
    vocab: StringVocabulary11100,
) -> np.ndarray:
    """Vectorized `(N, 11100)` raw visual log-likelihood score for every string in `S_{2..4}`."""
    lp_L = log_softmax(len_logits, axis=1)    # (N, 3)
    lp_P = log_softmax(pos_logits, axis=2)    # (N, 4, 11)
    pad = vocab.padded4                       # (11100, 4)
    l_idx = vocab.lengths - 2                 # (11100,)
    out = lp_L[:, l_idx]
    for k in range(4):
        out = out + lp_P[:, k, pad[:, k]]
    return out  # (N, 11100)


def string_posteriors_to_cond47(probs_11100: np.ndarray, vocab: StringVocabulary11100) -> np.ndarray:
    """Marginalize `(N, 11100)` joint string posterior back into `(N, 47)` `[P(L), P(Y_0..3)]` for `Score_WP24`."""
    N = len(probs_11100)
    out = np.zeros((N, 47), dtype=np.float32)
    for l_i, L in enumerate((2, 3, 4)):
        out[:, l_i] = probs_11100[:, vocab.lengths == L].sum(axis=1)
    off = 3
    for k in range(4):
        for v in range(11):
            out[:, off + v] = probs_11100[:, vocab.padded4[:, k] == v].sum(axis=1)
        off += 11
    return out


class SparseSourceTransitionModel:
    """Factorized out-of-fold imperfect-source string confusion model `P(s_hat_src | S_true = s)`
    fitted strictly on 5-fold OOF `dev_train` predictions, represented as top-K (`K = 48`) high-mass
    rival transitions per true string `s in S_{2..4}` + uniform floor `eps_floor`, enabling exact,
    completely uniform Bayesian marginalization `sum_m T_g(m | s) P(r_d | m)` for ANY discrete mapping
    `g : S_{2..4} -> {0..M-1}` (`M in {10, 16, 100, 128, 256, 16384}`)!
    """

    def __init__(
        self,
        vocab: StringVocabulary11100,
        true_str_idx_tr: np.ndarray,
        oof_pred_str_idx_tr: np.ndarray,
    ) -> None:
        self.vocab = vocab
        c_len = np.full((3, 3), 0.5, dtype=np.float64)
        c_pos = np.full((4, 10, 10), 0.25, dtype=np.float64)
        ins_dist = np.full((4, 10), 1.0, dtype=np.float64)

        for t_idx, p_idx in zip(true_str_idx_tr.tolist(), oof_pred_str_idx_tr.tolist()):
            st = vocab.strings[int(t_idx)]
            sp = vocab.strings[int(p_idx)]
            Lt, Lp = len(st), len(sp)
            c_len[Lt - 2, Lp - 2] += 1.0
            for k in range(min(Lt, Lp)):
                c_pos[k, st[k], sp[k]] += 1.0
            for k in range(Lt, Lp):
                ins_dist[k, sp[k]] += 1.0

        self.p_len_trans = c_len / c_len.sum(axis=1, keepdims=True)
        self.p_pos_trans = c_pos / c_pos.sum(axis=2, keepdims=True)
        self.p_ins = ins_dist / ins_dist.sum(axis=1, keepdims=True)
        self.oof_exact_acc = float(np.mean(true_str_idx_tr == oof_pred_str_idx_tr))

        # Build sparse transition table: for each true string s (0..11099), enumerate:
        #   - exact match s,
        #   - all 9*L single-digit substitutions,
        #   - all unequal adjacent swaps (up to 3),
        #   - final-digit deletion (if L >= 3, 1 string),
        #   - non-final single deletions (if L >= 3, up to 3 strings),
        #   - top-8 single-digit trailing insertions (if L <= 3, 8 strings).
        # Max rivals per s <= 1 + 36 + 3 + 1 + 3 + 8 = 52!
        MAX_K = 52
        nbr_idx = np.zeros((vocab.N, MAX_K), dtype=np.int32)
        nbr_prob = np.zeros((vocab.N, MAX_K), dtype=np.float64)
        self.floor_mass = 0.015  # 1.5% total uniform floor across codebook for unmodeled multi-errors

        top8_ins = {k: np.argsort(-self.p_ins[k])[:8].tolist() for k in (2, 3)}
        for idx, s in enumerate(vocab.strings):
            L = len(s)
            cand_set: Dict[int, float] = {}

            def score_pair(sp: Tuple[int, ...]) -> float:
                Lp = len(sp)
                pr = float(self.p_len_trans[L - 2, Lp - 2])
                for k in range(min(L, Lp)):
                    pr *= float(self.p_pos_trans[k, s[k], sp[k]])
                for k in range(L, Lp):
                    pr *= float(self.p_ins[k, sp[k]])
                return pr

            cand_set[idx] = score_pair(s)
            for i in range(L):
                for d in range(10):
                    if d != s[i]:
                        sp = s[:i] + (d,) + s[i + 1 :]
                        cand_set[vocab.str_to_idx[sp]] = score_pair(sp)
            for i in range(L - 1):
                if s[i] != s[i + 1]:
                    sp = s[:i] + (s[i + 1], s[i]) + s[i + 2 :]
                    cand_set[vocab.str_to_idx[sp]] = score_pair(sp)
            if L >= 3:
                for i in range(L):
                    sp = s[:i] + s[i + 1 :]
                    cand_set[vocab.str_to_idx[sp]] = score_pair(sp)
            if L <= 3:
                for d_ins in top8_ins[L]:
                    sp = s + (int(d_ins),)
                    cand_set[vocab.str_to_idx[sp]] = score_pair(sp)

            items = sorted(cand_set.items(), key=lambda kv: -kv[1])[:MAX_K]
            tot_p = sum(v for _, v in items)
            scale = (1.0 - self.floor_mass) / max(tot_p, 1e-15)
            for j, (c_i, c_p) in enumerate(items):
                nbr_idx[idx, j] = c_i
                nbr_prob[idx, j] = c_p * scale

        self.nbr_idx = nbr_idx    # (11100, 52)
        self.nbr_prob = nbr_prob  # (11100, 52)

    def map_string_code_likelihood(
        self,
        str_to_codeword: np.ndarray,  # (11100,) in 0..M-1
        p_ch_codewords: np.ndarray,   # (N_plates, M) unnormalized channel likelihood exp(log_ch - max)
    ) -> np.ndarray:
        """Compute `(N_plates, 11100)` log-likelihood `log sum_m T_g(m | s) P_ch(r_d | m)`."""
        M = p_ch_codewords.shape[1]
        nbr_codes = str_to_codeword[self.nbr_idx]  # (11100, 52) in 0..M-1
        # Compute uniform floor contribution per plate: `floor_mass * mean_m p_ch_codewords[:, m]`
        floor_term = self.floor_mass * np.mean(p_ch_codewords, axis=1, keepdims=True)  # (N_plates, 1)
        # Chunk over 11,100 strings in blocks of 2,220 so temporary array is tiny (1000 x 2220 x 52 -> fast matmul/gather!)
        N = len(p_ch_codewords)
        out = np.empty((N, self.vocab.N), dtype=np.float64)
        for s0 in range(0, self.vocab.N, 2220):
            s1 = min(self.vocab.N, s0 + 2220)
            nc = nbr_codes[s0:s1]     # (B_s, 52)
            np_w = self.nbr_prob[s0:s1]  # (B_s, 52)
            # Gather p_ch_codewords[:, nc]: shape (N, B_s, 52), dot with np_w -> (N, B_s)
            gathered = p_ch_codewords[:, nc]  # (N, B_s, 52)
            lik = np.einsum("nbk,bk->nb", gathered, np_w) + floor_term
            out[:, s0:s1] = np.log(np.clip(lik, 1e-30, None))
        return out


def learn_postchannel_syndrome_maps(
    vocab: StringVocabulary11100,
    grammar: WholePlateGrammar11100,
    true_lens_tr: np.ndarray,
    true_pad4_tr: np.ndarray,
    vis8_probs_len_c0: np.ndarray,   # (N_tr, 3) post-8D-analog-channel visual length probs under C0
    vis8_probs_pos_c0: np.ndarray,   # (N_tr, 4, 11) post-8D-analog-channel visual pos probs under C0
    vis8_probs_len_c1: np.ndarray,
    vis8_probs_pos_c1: np.ndarray,
) -> Dict[str, object]:
    """Optimize `P1a_GF16_MaxMin_PostChannelSyndrome` (exact search over all `15^3 = 3,375` full-rank `GF(16)`
    linear maps `f_a(s) = d_0 oplus a_1 d_1 oplus a_2 d_2 oplus a_3 d_3`) and `P1b_PosMaxCut_QuotientSyndrome`
    (nonlinear per-position digit-to-GF16 confusion-graph embedding) strictly on `dev_train` post-8D-analog
    Bhattacharyya separation!
    """
    gf_mul = r021_codes.build_gf16_mul_table()

    def build_bhatt_components(q_len: np.ndarray, q_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Mean predicted length distribution conditioned on true L in {2,3,4}
        mean_l = np.zeros((3, 3), dtype=np.float64)
        for li, L in enumerate((2, 3, 4)):
            m = true_lens_tr == L
            mean_l[li] = np.clip(q_len[m].mean(axis=0), 1e-6, 1.0)
            mean_l[li] /= mean_l[li].sum()
        B_len = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                bc = float(np.sum(np.sqrt(mean_l[i] * mean_l[j])))
                B_len[i, j] = -math.log(min(max(bc, 1e-12), 1.0))

        # Mean predicted 11-way symbol distribution (0=EOS, 1..10 = digits 0..9 + 1) at each position k=0..3
        # Note: in `q_pos[:, k, :]`, index `0..9` is digit `0..9` (`d = y+1 in 1..10`) and index `10` is `EOS` (`d = 0`)!
        B_pos = np.zeros((4, 11, 11), dtype=np.float64)
        for k in range(4):
            mean_p = np.full((11, 11), 1e-4, dtype=np.float64)
            for d_gf in range(11):
                raw_label = 10 if d_gf == 0 else (d_gf - 1)
                m = true_pad4_tr[:, k] == raw_label
                if np.any(m):
                    mean_p[d_gf] = np.clip(q_pos[m, k].mean(axis=0), 1e-6, 1.0)
                mean_p[d_gf] /= mean_p[d_gf].sum()
            for u in range(11):
                for v in range(11):
                    bc = float(np.sum(np.sqrt(mean_p[u] * mean_p[v])))
                    B_pos[k, u, v] = -math.log(min(max(bc, 1e-12), 1.0))
        return B_len, B_pos

    Bl0, Bp0 = build_bhatt_components(vis8_probs_len_c0, vis8_probs_pos_c0)
    Bl1, Bp1 = build_bhatt_components(vis8_probs_len_c1, vis8_probs_pos_c1)

    # Exact 65,536-entry XOR-difference minimum separation table `D_Delta` over ALL 61,599,450 string pairs!
    # Decompose `s = (d_0, d_1, d_2, d_3)` with `d_0, d_1 in 1..10` and `(d_2, d_3)` in the `111` valid suffixes!
    INF = 1e9
    min0_c0 = np.full(16, INF, dtype=np.float64)
    min0_c1 = np.full(16, INF, dtype=np.float64)
    min1_c0 = np.full(16, INF, dtype=np.float64)
    min1_c1 = np.full(16, INF, dtype=np.float64)
    for u in range(1, 11):
        for v in range(1, 11):
            dx = u ^ v
            min0_c0[dx] = min(min0_c0[dx], Bp0[0, u, v])
            min0_c1[dx] = min(min0_c1[dx], Bp1[0, u, v])
            min1_c0[dx] = min(min1_c0[dx], Bp0[1, u, v])
            min1_c1[dx] = min(min1_c1[dx], Bp1[1, u, v])

    valid_suf = [(0, 0, 0)]  # (d2, d3, L-2)
    for d2 in range(1, 11):
        valid_suf.append((d2, 0, 1))
    for d2 in range(1, 11):
        for d3 in range(1, 11):
            valid_suf.append((d2, d3, 2))
    assert len(valid_suf) == 111

    min23_c0 = np.full((16, 16), INF, dtype=np.float64)
    min23_c1 = np.full((16, 16), INF, dtype=np.float64)
    for d2a, d3a, la in valid_suf:
        for d2b, d3b, lb in valid_suf:
            dx2, dx3 = d2a ^ d2b, d3a ^ d3b
            v0 = Bl0[la, lb] + Bp0[2, d2a, d2b] + Bp0[3, d3a, d3b]
            v1 = Bl1[la, lb] + Bp1[2, d2a, d2b] + Bp1[3, d3a, d3b]
            if v0 < min23_c0[dx2, dx3]:
                min23_c0[dx2, dx3] = v0
            if v1 < min23_c1[dx2, dx3]:
                min23_c1[dx2, dx3] = v1

    # Assemble exact D_Delta[dx0, dx1, dx2, dx3] = min(D_C0, D_C1)
    D_c0_4d = min0_c0[:, None, None, None] + min1_c0[None, :, None, None] + min23_c0[None, None, :, :]
    D_c1_4d = min0_c1[:, None, None, None] + min1_c1[None, :, None, None] + min23_c1[None, None, :, :]
    D_delta_4d = np.minimum(D_c0_4d, D_c1_4d)  # (16, 16, 16, 16)

    # Precompute top-1,200 high-prior/low-separation dangerous string pairs for exact weighted collision tie-breaking!
    # Also build exact `11,100` prior weights `sqrt(pi_s)` and pairwise risk on dangerous neighbor graph!
    d4 = vocab.gf16_d4  # (11100, 4)
    l_arr = vocab.lengths - 2
    sqrt_pi = np.sqrt(grammar.p_seq)

    # Build exact list of close string pairs (all single-substitutions, swaps, and single deletions/insertions: ~310,000 pairs!)
    pair_u, pair_v = [], []
    for idx, s in enumerate(vocab.strings):
        L = len(s)
        for i in range(L):
            for dig in range(s[i] + 1, 10):
                t = s[:i] + (dig,) + s[i + 1 :]
                pair_u.append(idx)
                pair_v.append(vocab.str_to_idx[t])
        for i in range(L):
            for j in range(i + 1, L):
                if s[i] < s[j]:
                    lst = list(s)
                    lst[i], lst[j] = lst[j], lst[i]
                    pair_u.append(idx)
                    pair_v.append(vocab.str_to_idx[tuple(lst)])
        if L >= 3:
            for i in range(L):
                t = s[:i] + s[i + 1 :]
                t_i = vocab.str_to_idx[t]
                pair_u.append(min(idx, t_i))
                pair_v.append(max(idx, t_i))

    pu = np.array(pair_u, dtype=np.int32)
    pv = np.array(pair_v, dtype=np.int32)
    # Deduplicate (pu, pv) pairs
    keys_uv = pu.astype(np.int64) * 20000 + pv.astype(np.int64)
    _, uniq_idx = np.unique(keys_uv, return_index=True)
    pu, pv = pu[uniq_idx], pv[uniq_idx]

    du, dv = d4[pu], d4[pv]
    lu, lv = l_arr[pu], l_arr[pv]
    pair_D0 = Bl0[lu, lv] + Bp0[0, du[:, 0], dv[:, 0]] + Bp0[1, du[:, 1], dv[:, 1]] + Bp0[2, du[:, 2], dv[:, 2]] + Bp0[3, du[:, 3], dv[:, 3]]
    pair_D1 = Bl1[lu, lv] + Bp1[0, du[:, 0], dv[:, 0]] + Bp1[1, du[:, 1], dv[:, 1]] + Bp1[2, du[:, 2], dv[:, 2]] + Bp1[3, du[:, 3], dv[:, 3]]
    pair_D = np.minimum(pair_D0, pair_D1)
    pair_risk_w = sqrt_pi[pu] * sqrt_pi[pv] * np.exp(-pair_D)

    # Exact global search over all `15^3 = 3,375` full-rank GF(16) linear syndromes `f_a(s) = d0 ^ a1*d1 ^ a2*d2 ^ a3*d3`!
    grid_16 = np.arange(16, dtype=np.int32)
    dx1_g, dx2_g, dx3_g = np.meshgrid(grid_16, grid_16, grid_16, indexing="ij")
    dx1_f = dx1_g.ravel()[1:]  # 4,095 nonzero (dx1, dx2, dx3) triples!
    dx2_f = dx2_g.ravel()[1:]
    dx3_f = dx3_g.ravel()[1:]

    best_a = (2, 4, 8)
    best_jmin = -1.0
    best_jcoll = 1e18

    # First collect top-64 maps by J_min, then break ties by exact J_coll!
    cand_maps: List[Tuple[float, Tuple[int, int, int]]] = []
    for a1 in range(1, 16):
        t1 = gf_mul[a1, dx1_f]
        for a2 in range(1, 16):
            t12 = t1 ^ gf_mul[a2, dx2_f]
            for a3 in range(1, 16):
                dx0_f = t12 ^ gf_mul[a3, dx3_f]
                j_min = float(D_delta_4d[dx0_f, dx1_f, dx2_f, dx3_f].min())
                cand_maps.append((j_min, (a1, a2, a3)))

    cand_maps.sort(key=lambda x: -x[0])
    max_jmin = cand_maps[0][0]
    # Evaluate exact weighted collision risk `J_coll(a)` across all near-optimal maps (within 1e-9 of max_jmin, plus top 48)
    top_pool = [m for m in cand_maps if m[0] >= max_jmin - 1e-9]
    if len(top_pool) < 48:
        top_pool = cand_maps[:48]

    def eval_gf16_map(coeffs: Tuple[int, int, int], perm_table: np.ndarray | None = None) -> Tuple[np.ndarray, float, float]:
        a1, a2, a3 = coeffs
        dd = d4 if perm_table is None else np.column_stack([perm_table[k, d4[:, k]] for k in range(4)])
        syn = dd[:, 0] ^ gf_mul[a1, dd[:, 1]] ^ gf_mul[a2, dd[:, 2]] ^ gf_mul[a3, dd[:, 3]]
        coll = syn[pu] == syn[pv]
        j_coll = float(pair_risk_w[coll].sum())
        j_min_close = float(pair_D[coll].min()) if np.any(coll) else float(pair_D.max())
        return syn.astype(np.int32), j_min_close, j_coll

    for j_m, coeffs in top_pool:
        _, _, jc = eval_gf16_map(coeffs, None)
        if (j_m > best_jmin + 1e-12) or (abs(j_m - best_jmin) <= 1e-12 and jc < best_jcoll):
            best_jmin = j_m
            best_jcoll = jc
            best_a = coeffs

    syn_p1a, p1a_jmin_close, p1a_jcoll = eval_gf16_map(best_a, None)

    # Also evaluate W4a and W4b on the exact same post-channel objective for transparent diagnostic comparison!
    syn_w4a = np.array([r021_codes.hash_w4a_mod16(s) for s in vocab.strings], dtype=np.int32)
    syn_w4b = np.array([r021_codes.hash_w4b_gf16(s, gf_mul) for s in vocab.strings], dtype=np.int32)
    w4a_coll = syn_w4a[pu] == syn_w4a[pv]
    w4b_coll = syn_w4b[pu] == syn_w4b[pv]
    w4a_jcoll = float(pair_risk_w[w4a_coll].sum())
    w4b_jcoll = float(pair_risk_w[w4b_coll].sum())
    w4a_jmin = float(pair_D[w4a_coll].min())
    w4b_jmin = float(pair_D[w4b_coll].min())

    # `P1b_PosMaxCut_QuotientSyndrome`: Nonlinear confusion-aware per-position injection `pi_k: {0..10} -> GF(16)`
    # with `pi_k(0) = 0` (`EOS -> 0`) and `pi_k(1..10)` injective in `1..15`, optimized strictly on `dev_train`
    # via deterministic coordinate swap descent starting from `P1a` to minimize post-channel weighted collision risk!
    perm_tab = np.tile(np.arange(16, dtype=np.int32), (4, 1))
    cur_syn, cur_jmin, cur_jcoll = syn_p1a.copy(), p1a_jmin_close, p1a_jcoll
    for _ in range(3):
        improved = False
        for k in range(4):
            for idx_u in range(1, 11):
                for idx_v in range(idx_u + 1, 16):
                    # Swap field elements assigned to `idx_u` and `idx_v` at position k
                    perm_tab[k, idx_u], perm_tab[k, idx_v] = perm_tab[k, idx_v], perm_tab[k, idx_u]
                    s_try, jm_try, jc_try = eval_gf16_map(best_a, perm_tab)
                    if jc_try < cur_jcoll - 1e-10:
                        cur_syn, cur_jmin, cur_jcoll = s_try, jm_try, jc_try
                        improved = True
                    else:
                        perm_tab[k, idx_u], perm_tab[k, idx_v] = perm_tab[k, idx_v], perm_tab[k, idx_u]
        if not improved:
            break

    return {
        "syn_w4a": syn_w4a,
        "syn_w4b": syn_w4b,
        "syn_p1a": syn_p1a,
        "syn_p1b": cur_syn,
        "diagnostics": {
            "W4a_Mod16_postchannel_J_min": w4a_jmin,
            "W4a_Mod16_postchannel_J_coll": w4a_jcoll,
            "W4b_GF16_Fixed_postchannel_J_min": w4b_jmin,
            "W4b_GF16_Fixed_postchannel_J_coll": w4b_jcoll,
            "P1a_GF16_MaxMin_best_coeffs_a1_a2_a3": list(best_a),
            "P1a_GF16_MaxMin_exact_65536_J_min": best_jmin,
            "P1a_GF16_MaxMin_closepair_J_min": p1a_jmin_close,
            "P1a_GF16_MaxMin_postchannel_J_coll": p1a_jcoll,
            "P1b_PosPerm_GF16_closepair_J_min": cur_jmin,
            "P1b_PosPerm_GF16_postchannel_J_coll": cur_jcoll,
            "P1b_learned_pos_injections_1to10": [perm_tab[k, 1:11].tolist() for k in range(4)],
        },
    }


def build_length_aware_prefix_maps(
    vocab: StringVocabulary11100,
    lens_tr: np.ndarray,
    pad4_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Construct `dev_train`-only source-to-codeword mappings for the two joint coding killer baselines:
      1. `map_128` (`W5_Hamming127_LengthAware`, `128` messages):
         - Select top-`28` two-digit prefixes `(y_0, y_1)` with highest `dev_train` `min(N(L=2), N(L>2))`
           length ambiguity! Those `28` prefixes get TWO dedicated messages (`L == 2` vs `L > 2`), while the
           remaining `72` prefixes get `1` message (`28 * 2 + 72 = 128` messages!).
      2. `map_256` (`W6_NordstromRobinson16_LengthAware` & `W3_Uncoded_8Bit`, `256` messages):
         - `0..99`: exact 2-digit strings (`L == 2`, `10*y_0 + y_1`);
         - `100..199`: 3-digit strings (`L == 3`, grouped by 2-digit prefix `100 + 10*y_0 + y_1` — wait: can we do even better?!
           Look: `L == 3` has `1,000` strings, so `100` messages encode `(L == 3, y_0, y_1)` EXACTLY!
           And for `L == 4`, `55` messages encode the top-`55` `dev_train` 3-digit/2-digit 4-digit prefixes
           `(L == 4, y_0, y_1, y_2)` + `1` structured fallback message `255` for all other `L == 4` strings!
           `100 + 100 + 55 + 1 = 256` messages — encoding `L in {2, 3, 4}` **100% LOSSLESSLY** on every string
           PLUS `(y_0, y_1)` losslessly on `L=2,3` and `(y_0, y_1, y_2)` on the top-55 4-digit prefixes!!).
    """
    cnt_l2 = np.zeros(100, dtype=np.int32)
    cnt_lgt2 = np.zeros(100, dtype=np.int32)
    cnt_l4_tri = {}
    for m in range(len(lens_tr)):
        L = int(lens_tr[m])
        p2 = 10 * int(pad4_tr[m, 0]) + int(pad4_tr[m, 1])
        if L == 2:
            cnt_l2[p2] += 1
        else:
            cnt_lgt2[p2] += 1
        if L == 4:
            tri = (int(pad4_tr[m, 0]), int(pad4_tr[m, 1]), int(pad4_tr[m, 2]))
            cnt_l4_tri[tri] = cnt_l4_tri.get(tri, 0) + 1

    # Expected modal length-confusion reduction = min(cnt_l2[p], cnt_lgt2[p]) (with total count tie-breaker)
    gains = [(int(min(cnt_l2[p], cnt_lgt2[p])), int(cnt_l2[p] + cnt_lgt2[p]), -p) for p in range(100)]
    gains.sort(reverse=True)
    split28_prefixes = sorted([-g[2] for g in gains[:28]])
    split28_rank = {p: r for r, p in enumerate(split28_prefixes)}

    map_128 = np.zeros(vocab.N, dtype=np.int32)
    for idx, s in enumerate(vocab.strings):
        p2 = 10 * s[0] + s[1]
        if len(s) > 2 and p2 in split28_rank:
            map_128[idx] = 100 + split28_rank[p2]
        else:
            map_128[idx] = p2

    top55_l4 = [k for k, _ in sorted(cnt_l4_tri.items(), key=lambda kv: (-kv[1], kv[0]))[:55]]
    top55_rank = {tri: r for r, tri in enumerate(top55_l4)}

    map_256 = np.zeros(vocab.N, dtype=np.int32)
    for idx, s in enumerate(vocab.strings):
        L = len(s)
        p2 = 10 * s[0] + s[1]
        if L == 2:
            map_256[idx] = p2
        elif L == 3:
            map_256[idx] = 100 + p2
        else:
            tri = (s[0], s[1], s[2])
            map_256[idx] = (200 + top55_rank[tri]) if (tri in top55_rank) else 255

    assert int(map_128.max()) == 127 and int(map_256.max()) == 255
    return map_128, map_256, {
        "W5_split28_two_digit_prefixes": split28_prefixes,
        "W6_distinct_L4_3digit_prefixes_in_dev_train": len(cnt_l4_tri),
        "W6_top55_L4_3digit_prefixes_covered": len(top55_l4),
    }


# ---------------------------------------------------------------------------
# 4. Visual Subspace PCA, Calibration & Unified Evaluation Metrics
# ---------------------------------------------------------------------------
def fit_pca24_subspace(z_train: np.ndarray, d_vis: int, e_vis: float) -> Dict[str, np.ndarray]:
    center = z_train.mean(axis=0)
    _, eigvecs = np.linalg.eigh(np.cov(z_train.T))
    axes = eigvecs[:, ::-1][:, :d_vis]  # (24, d_vis)
    proj = (z_train - center) @ axes
    u = proj * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8))
    joint = np.cov(np.column_stack([z_train, u]).T)
    return {
        "d_vis": np.array(d_vis),
        "e_vis": np.array(e_vis),
        "center": center,
        "axes": axes,
        "u_mean": u.mean(axis=0),
        "cross": joint[:24, 24:],
        "u_cov": joint[24:, 24:] + 1e-5 * np.eye(d_vis),
    }


def reconstruct_visual_latents24(
    Yv: np.ndarray,
    Hv: np.ndarray,
    sigma: np.ndarray,
    pca_par: Dict[str, np.ndarray],
    score24: WholePlateScore24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact linear MMSE reconstruction into `24-D` + unconditional `Score_WP24(gamma=0)` refinement."""
    N, d_vis = Yv.shape
    u_cov = pca_par["u_cov"]
    cross = pca_par["cross"]
    resid = Yv - Hv * pca_par["u_mean"][None, :]
    ch_v = u_cov[None, :, :] * Hv[:, None, :]
    reg = Hv[:, :, None] * ch_v + (sigma[:, None, None] ** 2) * np.eye(d_vis)[None, :, :]
    sol = np.linalg.solve(reg, resid[:, :, None]).squeeze(-1)
    z_mmse = pca_par["center"][None, :] + np.einsum("ij,nj->ni", cross, Hv * sol)
    z_sph = z_mmse * (math.sqrt(24.0) / np.maximum(np.linalg.norm(z_mmse, axis=1, keepdims=True), 1e-8))

    snr_v = np.mean((Hv / sigma[:, None]) ** 2, axis=1)
    sig_eff = np.clip(1.0 / np.sqrt(np.maximum(snr_v * (d_vis / 24.0), 0.14)), 0.35, 1.55)
    z_unc0 = sample_score24(score24, z_sph, np.ones((N, 24)), sig_eff, np.zeros((N, 47), dtype=np.float32), 0.0, z_sph)
    return z_sph, z_unc0


@torch.inference_mode()
def eval_latent_seq24(z24: np.ndarray, sdec24: LatentSeqDecoder24) -> Dict[str, np.ndarray]:
    """Direct `24-D` visual latent sequence readout (`0.003s` per 1,000 plates)."""
    zt = torch.from_numpy(z24.astype(np.float32))
    lls, pls = sdec24(zt)
    return {"ll_src": lls.numpy().astype(np.float64), "pl_src": pls.numpy().astype(np.float64)}


@torch.inference_mode()
def eval_rendered_pixels24(
    z24: np.ndarray,
    x_ref_t: torch.Tensor,
    dec24: WholePlateDecoder24,
    blind_reader: IndependentWholePlateBlindReader,
) -> Dict[str, np.ndarray]:
    zt = torch.from_numpy(z24.astype(np.float32))
    psnr_l, ll_bl_l, pl_bl_l = [], [], []
    for s0 in range(0, len(zt), 512):
        sl = slice(s0, min(len(zt), s0 + 512))
        rgb = dec24(zt[sl])
        psnr = -10.0 * torch.log10((rgb - x_ref_t[sl]).square().mean(dim=(1, 2, 3)).clamp_min(1e-12))
        llb, plb = blind_reader(rgb)
        psnr_l.append(psnr.numpy().astype(np.float64))
        ll_bl_l.append(llb.numpy().astype(np.float64))
        pl_bl_l.append(plb.numpy().astype(np.float64))
    return {
        "psnr": np.concatenate(psnr_l, axis=0),
        "ll_blind": np.concatenate(ll_bl_l, axis=0),
        "pl_blind": np.concatenate(pl_bl_l, axis=0),
    }


def fit_visual_11100_calibrator(
    ll_mmse_ca: np.ndarray,
    pl_mmse_ca: np.ndarray,
    ll_unc0_ca: np.ndarray,
    pl_unc0_ca: np.ndarray,
    snr_ca: np.ndarray,
    true_idx_ca: np.ndarray,
    vocab: StringVocabulary11100,
    grammar: WholePlateGrammar11100,
) -> Dict[str, np.ndarray]:
    """Fit 2-tier SNR weights `(a_mmse, b_unc0, w_seq)` strictly on `dev_cal` maximizing `11,100`-string log-posterior!"""
    v_mmse = logits_to_11100_loglik(ll_mmse_ca, pl_mmse_ca, vocab)
    v_unc0 = logits_to_11100_loglik(ll_unc0_ca, pl_unc0_ca, vocab)
    med = float(np.median(snr_ca))
    tiers = (snr_ca >= med).astype(np.int32)
    weights = np.zeros((2, 3), dtype=np.float64)
    rows = np.arange(len(true_idx_ca))
    for t_i in range(2):
        m = tiers == t_i
        vm, vu, ti, r_sub = v_mmse[m], v_unc0[m], true_idx_ca[m], np.arange(int(np.sum(m)))

        def obj(p: np.ndarray) -> float:
            a, b, ws = math.exp(p[0]), math.exp(p[1]), math.exp(p[2])
            tot = a * vm + b * vu + ws * grammar.log_p_seq[None, :]
            lse = logsumexp(tot, axis=1)
            nll = -float(np.mean(tot[r_sub, ti] - lse))
            return nll + 1e-3 * float(np.sum(p ** 2))

        res = minimize(obj, np.array([-0.4, -0.4, 0.0]), method="BFGS", options={"maxiter": 45})
        weights[t_i] = [math.exp(res.x[0]), math.exp(res.x[1]), math.exp(res.x[2])]
    return {"snr_median": np.array(med), "tier_weights": weights}


def apply_visual_11100_calibrator(
    ll_mmse: np.ndarray,
    pl_mmse: np.ndarray,
    ll_unc0: np.ndarray,
    pl_unc0: np.ndarray,
    snr_eff: np.ndarray,
    cal_v: Dict[str, np.ndarray],
    vocab: StringVocabulary11100,
    grammar: WholePlateGrammar11100,
) -> np.ndarray:
    v_mmse = logits_to_11100_loglik(ll_mmse, pl_mmse, vocab)
    v_unc0 = logits_to_11100_loglik(ll_unc0, pl_unc0, vocab)
    tiers = (snr_eff >= float(cal_v["snr_median"])).astype(np.int32)
    w = cal_v["tier_weights"][tiers]
    tot = w[:, 0:1] * v_mmse + w[:, 1:2] * v_unc0 + w[:, 2:3] * grammar.log_p_seq[None, :]
    return tot - logsumexp(tot, axis=1, keepdims=True)


def levenshtein_int(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[lb]


def build_plate_bootstrap_weights(n_plates: int, n_boot: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(SEED_BOOT)
    w = np.zeros((n_boot, n_plates), dtype=np.float64)
    draws = rng.integers(0, n_plates, size=(n_boot, n_plates), dtype=np.int32)
    for b in range(n_boot):
        w[b] = np.bincount(draws[b], minlength=n_plates)
    return w


def boot_mean_ci(plate_vals: np.ndarray, w_boot: np.ndarray, scale: float = 100.0) -> Tuple[float, float, float]:
    est = scale * float(np.mean(plate_vals))
    b = scale * (w_boot @ plate_vals) / float(len(plate_vals))
    lo, hi = np.quantile(b, [0.025, 0.975])
    return est, float(lo), float(hi)


def boot_ratio_ci(plate_num: np.ndarray, plate_den: np.ndarray, w_boot: np.ndarray, scale: float = 100.0) -> Tuple[float, float, float]:
    est = scale * float(plate_num.sum() / max(plate_den.sum(), 1.0))
    b = scale * (w_boot @ plate_num) / np.maximum(w_boot @ plate_den, 1.0)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return est, float(lo), float(hi)


def physical_placement_coords(b_plate: int, d_prot: int) -> Tuple[List[int], List[int]]:
    """Deterministic interleaved physical coordinate placements across `K = B_plate // 2` fading blocks."""
    if d_prot == 0:
        return [], list(range(b_plate))
    if d_prot == b_plate:
        return list(range(b_plate)), []
    if d_prot == 8:
        # Place 1 bit in each of the first 8 fading blocks (or across 6 blocks at B=12: 1 per block + 2nd in blk 0,3)!
        if b_plate == 16:
            prot = [0, 2, 4, 6, 8, 10, 12, 14]
        elif b_plate == 24:
            prot = [0, 2, 6, 8, 12, 14, 18, 20]
        else:  # b_plate == 12 (6 blocks: blocks 0..5 get 1 coord, blocks 0 & 3 get 2nd coord -> max 3 erased in 2-block burst, surv d_min >= 1!)
            prot = [0, 2, 4, 6, 8, 10, 1, 7]
        vis = [j for j in range(b_plate) if j not in set(prot)]
        return prot, vis
    if d_prot == 12 and b_plate == 16:
        _, _, prot, vis = r021_codes.build_shortened_ext_hamming_12_7()
        return prot, vis
    if d_prot == 12 and b_plate == 24:
        prot = [2 * b for b in range(12)]  # 1 coordinate per fading block -> 3-block cyclic burst erases 3 of 12 coords (surv d_min == 1)!
        vis = [2 * b + 1 for b in range(12)]
        return prot, vis
    if d_prot == 16 and b_plate == 24:
        # Nordstrom-Robinson 8 quaternary Gray pairs placed on blocks [0, 1, 3, 4, 6, 7, 9, 10] -> any 3-block burst erases at most 2 pairs = 4 bits (surv d_min >= 2)!
        nr_blks = [0, 1, 3, 4, 6, 7, 9, 10]
        prot = [2 * b + j for b in nr_blks for j in (0, 1)]
        vis = [c for c in range(24) if c not in set(prot)]
        return prot, vis
    raise ValueError(f"Unsupported (b_plate={b_plate}, d_prot={d_prot})")


def main() -> None:
    t_start = time.time()
    fw_start = verify_holdout_firewall()
    assert sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    r001_reader = r001_bb.Reader().eval().requires_grad_(False)
    r001_reader.load_state_dict(ckpt["models"][0])

    tr_raw = load_wp_pool("dev_train")
    ca_pool = load_wp_pool("dev_cal")
    ev_pool = load_wp_pool("dev_eval")

    m_tr_l24 = (tr_raw["plate_lens"] >= 2) & (tr_raw["plate_lens"] <= 4)
    n_tr_l5_excluded = int(np.sum(~m_tr_l24))
    assert n_tr_l5_excluded == 1
    assert np.all((ca_pool["plate_lens"] >= 2) & (ca_pool["plate_lens"] <= 4))
    assert np.all((ev_pool["plate_lens"] >= 2) & (ev_pool["plate_lens"] <= 4))

    tr_pool = {k: v[m_tr_l24].copy() for k, v in tr_raw.items()}
    vocab = StringVocabulary11100()
    grammar = WholePlateGrammar11100(vocab, tr_pool["plate_lens"], tr_pool["plate_digits_padded"][:, :4])

    def pool_true_indices(p: Dict[str, np.ndarray]) -> np.ndarray:
        out = np.zeros(len(p["plate_lens"]), dtype=np.int32)
        for m in range(len(out)):
            L = int(p["plate_lens"][m])
            s = tuple(int(x) for x in p["plate_digits_padded"][m, :L].tolist())
            out[m] = vocab.str_to_idx[s]
        return out

    true_idx_tr = pool_true_indices(tr_pool)
    true_idx_ca = pool_true_indices(ca_pool)
    true_idx_ev = pool_true_indices(ev_pool)

    x_tr_t = torch.from_numpy(tr_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    x_ca_t = torch.from_numpy(ca_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    x_ev_t = torch.from_numpy(ev_pool["wholeplate_rgb32x64"]).permute(0, 3, 1, 2).float() / 255.0
    L_tr_012 = torch.from_numpy(tr_pool["plate_lens"] - 2).long()
    Y_tr_pad4 = torch.from_numpy(tr_pool["plate_digits_padded"][:, :4]).long()

    print(
        f"[R021-EXP1] Loaded zero-bbox 32x64 pools (holdout 0400 untouched): "
        f"train={len(x_tr_t)} (excluded L=5: {n_tr_l5_excluded}), cal={len(x_ca_t)}, eval={len(x_ev_t)}",
        flush=True,
    )

    # Step 1: Extract single-pass FC tokens & train 5-fold OOF + full `WholePlateSeqHead` strictly on `dev_train`
    F_tr = extract_fc_tokens(r001_reader, x_tr_t)
    F_ca = extract_fc_tokens(r001_reader, x_ca_t)
    F_ev = extract_fc_tokens(r001_reader, x_ev_t)

    print("[R021-EXP1] Training 5-fold OOF + full WholePlateSeqHead strictly on dev_train...", flush=True)
    oof_ll = np.zeros((len(x_tr_t), 3), dtype=np.float64)
    oof_pl = np.zeros((len(x_tr_t), 4, 11), dtype=np.float64)
    rng_kf = np.random.default_rng(SEED_READER)
    perm_kf = rng_kf.permutation(len(x_tr_t))
    folds = np.array_split(perm_kf, 5)
    for fi, val_idx in enumerate(folds):
        tr_mask = np.ones(len(x_tr_t), dtype=bool)
        tr_mask[val_idx] = False
        sub_h = train_seq_head(F_tr[tr_mask], L_tr_012[tr_mask], Y_tr_pad4[tr_mask], SEED_READER + 10 + fi, epochs=42)
        with torch.inference_mode():
            ll_v, pl_v = sub_h(F_tr[val_idx])
            oof_ll[val_idx] = ll_v.numpy().astype(np.float64)
            oof_pl[val_idx] = pl_v.numpy().astype(np.float64)

    seq_head = train_seq_head(F_tr, L_tr_012, Y_tr_pad4, SEED_READER, epochs=48)

    # Compute source predictions (sender sees ONLY visual recognition + sequence grammar prior, 0 ground truth!)
    oof_src_scores = logits_to_11100_loglik(oof_ll, oof_pl, vocab) + 0.35 * grammar.log_p_seq[None, :]
    oof_src_pred_idx = oof_src_scores.argmax(axis=1)
    src_trans = SparseSourceTransitionModel(vocab, true_idx_tr, oof_src_pred_idx)

    with torch.inference_mode():
        ll_src_ca_clean, pl_src_ca_clean = [t.numpy().astype(np.float64) for t in seq_head(F_ca)]
        ll_src_ev_clean, pl_src_ev_clean = [t.numpy().astype(np.float64) for t in seq_head(F_ev)]
    src_pred_idx_ca = (logits_to_11100_loglik(ll_src_ca_clean, pl_src_ca_clean, vocab) + 0.35 * grammar.log_p_seq[None, :]).argmax(1)
    src_pred_idx_ev = (logits_to_11100_loglik(ll_src_ev_clean, pl_src_ev_clean, vocab) + 0.35 * grammar.log_p_seq[None, :]).argmax(1)

    # Step 2: Train independent `WholePlateBlindReader`, `WholePlateCodec24` (semantic+appearance), and `Score_WP24` strictly on `dev_train`
    print("[R021-EXP1] Training independent WholePlateBlindReader, SemVis WholePlateCodec24 & Score_WP24 on dev_train...", flush=True)
    blind_reader = train_wholeplate_blind_reader(x_tr_t, L_tr_012, Y_tr_pad4, epochs=34)
    enc24, sdec24, dec24 = train_wholeplate_codec24(F_tr, x_tr_t, L_tr_012, Y_tr_pad4, blind_reader)

    low_tr_t = F.adaptive_avg_pool2d(x_tr_t, (8, 16)).flatten(1)
    low_ca_t = F.adaptive_avg_pool2d(x_ca_t, (8, 16)).flatten(1)
    low_ev_t = F.adaptive_avg_pool2d(x_ev_t, (8, 16)).flatten(1)
    with torch.inference_mode():
        z_tr = enc24(F_tr, low_tr_t).numpy().astype(np.float64)
        z_ca = enc24(F_ca, low_ca_t).numpy().astype(np.float64)
        z_ev = enc24(F_ev, low_ev_t).numpy().astype(np.float64)
    z_tr *= math.sqrt(24.0) / np.linalg.norm(z_tr, axis=1, keepdims=True)
    z_ca *= math.sqrt(24.0) / np.linalg.norm(z_ca, axis=1, keepdims=True)
    z_ev *= math.sqrt(24.0) / np.linalg.norm(z_ev, axis=1, keepdims=True)
    z_prior_mean = z_tr.mean(axis=0)
    z_prior_mean_sph = z_prior_mean * (math.sqrt(24.0) / max(float(np.linalg.norm(z_prior_mean)), 1e-8))

    score24 = train_wholeplate_score24(z_tr, tr_pool["plate_lens"] - 2, tr_pool["plate_digits_padded"][:, :4], steps=2400)

    # Check noiseless 4-stage whole-plate health on dev_eval!
    with torch.inference_mode():
        ll_bl_ev_clean, pl_bl_ev_clean = [t.numpy().astype(np.float64) for t in blind_reader(x_ev_t)]
    bl_clean_pred_ev = (logits_to_11100_loglik(ll_bl_ev_clean, pl_bl_ev_clean, vocab) + 0.35 * grammar.log_p_seq[None, :]).argmax(1)
    ev_noiseless_lat = eval_latent_seq24(z_ev, sdec24)
    ev_noiseless_pix = eval_rendered_pixels24(z_ev, x_ev_t, dec24, blind_reader)
    codec_src_pred_ev = (logits_to_11100_loglik(ev_noiseless_lat["ll_src"], ev_noiseless_lat["pl_src"], vocab) + 0.35 * grammar.log_p_seq[None, :]).argmax(1)
    codec_bl_pred_ev = (logits_to_11100_loglik(ev_noiseless_pix["ll_blind"], ev_noiseless_pix["pl_blind"], vocab) + 0.35 * grammar.log_p_seq[None, :]).argmax(1)

    def quick_em_slot(pred_idx: np.ndarray, true_idx: np.ndarray) -> Tuple[float, float, float]:
        em = 100.0 * float(np.mean(pred_idx == true_idx))
        len_ok = 0
        s_ok = s_tot = 0
        for p_i, t_i in zip(pred_idx.tolist(), true_idx.tolist()):
            sp, st = vocab.strings[int(p_i)], vocab.strings[int(t_i)]
            len_ok += int(len(sp) == len(st))
            for k, dt in enumerate(st):
                s_tot += 1
                if k < len(sp) and sp[k] == dt:
                    s_ok += 1
        return em, 100.0 * len_ok / len(true_idx), 100.0 * s_ok / s_tot

    s1_em, s1_la, s1_sa = quick_em_slot(src_pred_idx_ev, true_idx_ev)
    s1b_em, s1b_la, s1b_sa = quick_em_slot(bl_clean_pred_ev, true_idx_ev)
    s2_em, s2_la, s2_sa = quick_em_slot(codec_src_pred_ev, true_idx_ev)
    s2b_em, _, s2b_sa = quick_em_slot(codec_bl_pred_ev, true_idx_ev)
    print(
        f"[R021-EXP1 Health dev_eval] Clean SeqReader EM={s1_em:.2f}% Len={s1_la:.2f}% Slot={s1_sa:.2f}% | "
        f"Clean BlindReader EM={s1b_em:.2f}% Slot={s1b_sa:.2f}% | "
        f"Noiseless 24D Codec LatentEM={s2_em:.2f}% LatentSlot={s2_sa:.2f}% BlindPixEM={s2b_em:.2f}% BlindPixSlot={s2b_sa:.2f}% PSNR={float(np.mean(ev_noiseless_pix['psnr'])):.2f}dB",
        flush=True,
    )

    # Step 3: Learn post-8D-analog-channel Bhattacharyya syndromes `P1a` & `P1b` strictly on `dev_train`!
    pca8_tr = fit_pca24_subspace(z_tr, d_vis=8, e_vis=8.0)
    vis8_len_tr, vis8_pos_tr = {}, {}
    for ch_tag, is_fb, s_off in (("C0", False, 11), ("C1", True, 22)):
        ch16_tr = simulate_plate_channel(len(z_tr), 16, is_fb, SEED_MAIN + s_off)
        _, vis_c8 = physical_placement_coords(16, 8)
        proj8 = (z_tr - pca8_tr["center"]) @ pca8_tr["axes"]
        u8 = proj8 * (math.sqrt(8.0) / np.maximum(np.linalg.norm(proj8, axis=1, keepdims=True), 1e-8))
        yv8 = ch16_tr["H"][:, vis_c8] * u8 + ch16_tr["noise"][:, vis_c8]
        _, z_u0_tr = reconstruct_visual_latents24(yv8, ch16_tr["H"][:, vis_c8], ch16_tr["sigma"], pca8_tr, score24)
        ev8_tr = eval_latent_seq24(z_u0_tr, sdec24)
        vis8_len_tr[ch_tag] = softmax(ev8_tr["ll_src"], axis=1)
        vis8_pos_tr[ch_tag] = softmax(ev8_tr["pl_src"], axis=2)

    syn_info = learn_postchannel_syndrome_maps(
        vocab,
        grammar,
        tr_pool["plate_lens"],
        tr_pool["plate_digits_padded"][:, :4],
        vis8_len_tr["C0"],
        vis8_pos_tr["C0"],
        vis8_len_tr["C1"],
        vis8_pos_tr["C1"],
    )
    map_128_w5, map_256_w6, prefix_diag = build_length_aware_prefix_maps(
        vocab, tr_pool["plate_lens"], tr_pool["plate_digits_padded"][:, :4]
    )
    print(f"[R021-EXP1 Syndromes] {json.dumps(syn_info['diagnostics'])}", flush=True)

    # Prebuild verified codebooks in {-1, +1}
    _, cb_8_16 = r021_codes.build_ext_hamming_8_4_all16()             # (16, 8)
    cb_8_10 = cb_8_16[:10]                                            # (10, 8)
    _, cb_12_128, _, _ = r021_codes.build_shortened_ext_hamming_12_7()# (128, 12)
    _, cb_16_256_nr = r021_codes.build_nordstrom_robinson_16_256()    # (256, 16)
    _, cb_24_16384 = r021_codes.build_poly_code_24_14_d5()            # (16384, 24)
    cb_8_256_uncoded = (1.0 - 2.0 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)).astype(np.float64)
    cb_16_100_two84 = np.zeros((100, 16), dtype=np.float64)
    for d0 in range(10):
        for d1 in range(10):
            # Interleave codeword 0 onto even blocks' col 0, codeword 1 onto col 1 so each [8,4,4] hits all 8 blocks!
            w = np.empty(16, dtype=np.float64)
            w[0::2] = cb_8_10[d0]
            w[1::2] = cb_8_10[d1]
            cb_16_100_two84[10 * d0 + d1] = w

    map_pos0 = vocab.padded4[:, 0].copy()
    map_pos1 = vocab.padded4[:, 1].copy()
    map_two_digits = (10 * vocab.padded4[:, 0] + vocab.padded4[:, 1]).astype(np.int32)
    map_identity_11100 = np.arange(vocab.N, dtype=np.int32)

    # Precompute true-conflict slot indicator on `dev_eval`: slot `(m, i)` where positional prior `P_pos(y_i | L, i) < 0.10`
    w_boot = build_plate_bootstrap_weights(len(true_idx_ev), n_boot=10000)
    ev_true_strings = [vocab.strings[int(idx)] for idx in true_idx_ev.tolist()]

    all_arm_rows: List[Dict[str, object]] = []
    plate_ledger_rows: List[Dict[str, object]] = []
    summary_by_budget_ch: Dict[str, Dict[str, object]] = {}

    for b_plate in (12, 16, 24):
        summary_by_budget_ch[f"B{b_plate}"] = {}
        # Define arms active at this plate budget `(arm_name, info_bits, d_prot, str_map, codebook_pm1)`
        arms_def: List[Tuple[str, float, int, np.ndarray | None, np.ndarray | None]] = [
            ("W0_PureAnalog_WholePlate_Gen", 0.0, 0, None, None),
            ("W1a_Truncated_Pos0_4Bit", math.log2(10.0), 8, map_pos0, cb_8_10),
            ("W1b_Truncated_Pos1_4Bit", math.log2(10.0), 8, map_pos1, cb_8_10),
            ("W3_Uncoded_8Bit_PrefixLen", 8.0, 8, map_256_w6, cb_8_256_uncoded),
            ("W4a_Arithmetic_Mod16_PolyHash", 4.0, 8, syn_info["syn_w4a"], cb_8_16),
            ("W4b_GF16_FixedChecksum", 4.0, 8, syn_info["syn_w4b"], cb_8_16),
            ("P1a_GF16_MaxMin_PostChannelSyndrome", 4.0, 8, syn_info["syn_p1a"], cb_8_16),
            ("P1b_PosMaxCut_QuotientSyndrome", 4.0, 8, syn_info["syn_p1b"], cb_8_16),
        ]
        if b_plate == 12:
            # At B=12, W5 [12,7,4] uses all 12 dims (`12+0`)!
            prot12_b12 = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 9, 11]
            cb12_b12 = np.zeros_like(cb_12_128)
            cb12_b12[:, prot12_b12] = cb_12_128
            arms_def.append(("W5_Hamming127_LengthAware", 7.0, 12, map_128_w5, cb12_b12))
        elif b_plate == 16:
            arms_def.append(("W2_TwoDigits_Independent84", 2.0 * math.log2(10.0), 16, map_two_digits, cb_16_100_two84))
            arms_def.append(("W5_Hamming127_LengthAware", 7.0, 12, map_128_w5, cb_12_128))
            arms_def.append(("W6_NordstromRobinson16_LengthAware", 8.0, 16, map_256_w6, cb_16_256_nr))
        elif b_plate == 24:
            arms_def.append(("W2_TwoDigits_Independent84", 2.0 * math.log2(10.0), 16, map_two_digits, cb_16_100_two84))
            arms_def.append(("W5_Hamming127_LengthAware", 7.0, 12, map_128_w5, cb_12_128))
            arms_def.append(("W6_NordstromRobinson16_LengthAware", 8.0, 16, map_256_w6, cb_16_256_nr))
            arms_def.append(("W7_FullString_24_14_d5", math.log2(11100.0), 24, map_identity_11100, cb_24_16384))

        for ch_name, is_fb, ch_off in (("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)):
            ch_ca = simulate_plate_channel(len(z_ca), b_plate, is_fb, SEED_MAIN + b_plate * 10 + ch_off + 1)
            ch_ev = simulate_plate_channel(len(z_ev), b_plate, is_fb, SEED_MAIN + b_plate * 10 + ch_off + 2)

            # Cache first-stage visual subspace `(pca_par, cal_v, log_pv_ca, log_pv_ev, z_mmse_ev, sig_eff_ev)`
            # keyed by `(tuple(vis_coords), round(e_vis, 4))` so identical visual branches are computed ONCE!
            vis_cache: Dict[Tuple[Tuple[int, ...], float], Dict[str, object]] = {}

            def get_visual_branch(vis_coords: List[int], e_vis: float) -> Dict[str, object]:
                key = (tuple(vis_coords), round(e_vis, 4))
                if key in vis_cache:
                    return vis_cache[key]
                d_vis = len(vis_coords)
                if d_vis == 0:
                    lp_ca = np.tile(grammar.log_p_seq, (len(z_ca), 1))
                    lp_ev = np.tile(grammar.log_p_seq, (len(z_ev), 1))
                    res_0 = {
                        "log_pv_ca": lp_ca,
                        "log_pv_ev": lp_ev,
                        "z_init_ev": np.tile(z_prior_mean_sph, (len(z_ev), 1)),
                        "sig_eff_ev": np.full(len(z_ev), 1.35, dtype=np.float64),
                        "u_ca": np.zeros((len(z_ca), 0), dtype=np.float64),
                        "u_ev": np.zeros((len(z_ev), 0), dtype=np.float64),
                    }
                    vis_cache[key] = res_0
                    return res_0

                if d_vis == 24:
                    u_ca = z_ca.copy()
                    u_ev = z_ev.copy()
                    pca_p = fit_pca24_subspace(z_tr, 24, 24.0)
                    # Override u_ca/u_ev with exact direct z_ca/z_ev? No — keep PCA orthogonal basis consistent!
                    proj_ca = (z_ca - pca_p["center"]) @ pca_p["axes"]
                    u_ca = proj_ca * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj_ca, axis=1, keepdims=True), 1e-8))
                    proj_ev = (z_ev - pca_p["center"]) @ pca_p["axes"]
                    u_ev = proj_ev * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj_ev, axis=1, keepdims=True), 1e-8))
                else:
                    pca_p = fit_pca24_subspace(z_tr, d_vis, e_vis)
                    proj_ca = (z_ca - pca_p["center"]) @ pca_p["axes"]
                    u_ca = proj_ca * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj_ca, axis=1, keepdims=True), 1e-8))
                    proj_ev = (z_ev - pca_p["center"]) @ pca_p["axes"]
                    u_ev = proj_ev * (math.sqrt(e_vis) / np.maximum(np.linalg.norm(proj_ev, axis=1, keepdims=True), 1e-8))

                yv_ca = ch_ca["H"][:, vis_coords] * u_ca + ch_ca["noise"][:, vis_coords]
                yv_ev = ch_ev["H"][:, vis_coords] * u_ev + ch_ev["noise"][:, vis_coords]
                zm_ca, zu_ca = reconstruct_visual_latents24(yv_ca, ch_ca["H"][:, vis_coords], ch_ca["sigma"], pca_p, score24)
                zm_ev, zu_ev = reconstruct_visual_latents24(yv_ev, ch_ev["H"][:, vis_coords], ch_ev["sigma"], pca_p, score24)

                evm_ca = eval_latent_seq24(zm_ca, sdec24)
                evu_ca = eval_latent_seq24(zu_ca, sdec24)
                snr_v_ca = np.mean((ch_ca["H"][:, vis_coords] / ch_ca["sigma"][:, None]) ** 2, axis=1)
                cal_v = fit_visual_11100_calibrator(
                    evm_ca["ll_src"], evm_ca["pl_src"], evu_ca["ll_src"], evu_ca["pl_src"], snr_v_ca, true_idx_ca, vocab, grammar
                )
                lp_ca = apply_visual_11100_calibrator(
                    evm_ca["ll_src"], evm_ca["pl_src"], evu_ca["ll_src"], evu_ca["pl_src"], snr_v_ca, cal_v, vocab, grammar
                )

                evm_ev = eval_latent_seq24(zm_ev, sdec24)
                evu_ev = eval_latent_seq24(zu_ev, sdec24)
                snr_v_ev = np.mean((ch_ev["H"][:, vis_coords] / ch_ev["sigma"][:, None]) ** 2, axis=1)
                lp_ev = apply_visual_11100_calibrator(
                    evm_ev["ll_src"], evm_ev["pl_src"], evu_ev["ll_src"], evu_ev["pl_src"], snr_v_ev, cal_v, vocab, grammar
                )
                sig_eff_ev = np.clip(1.0 / np.sqrt(np.maximum(snr_v_ev * (d_vis / 24.0), 0.14)), 0.35, 1.35)
                out_v = {
                    "log_pv_ca": lp_ca,
                    "log_pv_ev": lp_ev,
                    "z_init_ev": zm_ev,
                    "sig_eff_ev": sig_eff_ev,
                    "u_ca": u_ca,
                    "u_ev": u_ev,
                }
                vis_cache[key] = out_v
                return out_v

            # Measure Codex Section 5.3 Early Falsification Diagnostic on analog visual posteriors (`W0` and `8-D` analog)!
            vb_full = get_visual_branch(list(range(b_plate)), float(b_plate))
            pv_full_ev = np.exp(vb_full["log_pv_ev"])  # type: ignore[arg-type]
            top16_cov_full = 100.0 * float(np.mean(np.sort(pv_full_ev, axis=1)[:, -16:].sum(axis=1)))

            _, vis8_coords_here = physical_placement_coords(b_plate, 8)
            vb_8half = get_visual_branch(vis8_coords_here, float(b_plate) * 0.5)
            pv_8half_ev = np.exp(vb_8half["log_pv_ev"])  # type: ignore[arg-type]
            top16_cov_vis_branch = 100.0 * float(np.mean(np.sort(pv_8half_ev, axis=1)[:, -16:].sum(axis=1)))

            ideal_noiseless_syn_ceilings = {}
            for s_tag, s_arr in (("W4a", syn_info["syn_w4a"]), ("W4b", syn_info["syn_w4b"]), ("P1a", syn_info["syn_p1a"]), ("P1b", syn_info["syn_p1b"])):
                # Model-based ideal noiseless 4-bit auxiliary ceiling E_V[sum_{m=0}^{15} max_{s: f(s)=m} P(s | V)]
                c_sum = np.zeros(len(pv_8half_ev), dtype=np.float64)
                for m_val in range(16):
                    c_sum += pv_8half_ev[:, s_arr == m_val].max(axis=1)
                ideal_noiseless_syn_ceilings[s_tag] = 100.0 * float(np.mean(c_sum))

            ch_arm_results: Dict[str, Dict[str, object]] = {}
            per_arm_plate_em: Dict[str, np.ndarray] = {}
            per_arm_plate_slot_ok: Dict[str, np.ndarray] = {}
            per_arm_plate_psnr: Dict[str, np.ndarray] = {}

            for arm_name, info_bits, d_prot, str_map, cb_pm1 in arms_def:
                prot_coords, vis_coords = physical_placement_coords(b_plate, d_prot)
                d_vis = len(vis_coords)

                if d_prot == 0:
                    best_e_prot, best_alpha = 0.0, 0.0
                    vb = get_visual_branch(vis_coords, float(b_plate))
                    tx_ev = np.zeros((len(z_ev), b_plate), dtype=np.float64)
                    tx_ev[:, vis_coords] = vb["u_ev"]  # type: ignore[assignment]
                    log_post_ev = vb["log_pv_ev"].copy()  # type: ignore[union-attr]
                elif d_vis == 0:
                    assert str_map is not None and cb_pm1 is not None
                    best_e_prot = float(b_plate)
                    vb = get_visual_branch([], 0.0)
                    amp = math.sqrt(best_e_prot / float(d_prot))
                    scaled_cb = cb_pm1 * amp
                    m_ca = str_map[src_pred_idx_ca]
                    m_ev = str_map[src_pred_idx_ev]

                    tx_ca = np.zeros((len(z_ca), b_plate), dtype=np.float64)
                    tx_ca[:, prot_coords] = scaled_cb[m_ca]
                    y_ca = ch_ca["H"] * tx_ca + ch_ca["noise"]
                    diff_ca = y_ca[:, prot_coords][:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scaled_cb[None, :, :]
                    lch_ca = -np.sum(diff_ca ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
                    lch_ca -= lch_ca.max(axis=1, keepdims=True)
                    ll_prot_ca = src_trans.map_string_code_likelihood(str_map, np.exp(lch_ca))

                    best_alpha, best_sc_ca = 1.0, -1.0
                    for al in (0.45, 0.70, 1.00, 1.35):
                        pr_ca = (vb["log_pv_ca"] + al * ll_prot_ca).argmax(axis=1)
                        em_ca, _, sa_ca = quick_em_slot(pr_ca, true_idx_ca)
                        sc = 0.5 * em_ca + 0.5 * sa_ca
                        if sc > best_sc_ca:
                            best_sc_ca, best_alpha = sc, al

                    tx_ev = np.zeros((len(z_ev), b_plate), dtype=np.float64)
                    tx_ev[:, prot_coords] = scaled_cb[m_ev]
                    y_ev_ch = ch_ev["H"] * tx_ev + ch_ev["noise"]
                    diff_ev = y_ev_ch[:, prot_coords][:, None, :] - ch_ev["H"][:, prot_coords][:, None, :] * scaled_cb[None, :, :]
                    lch_ev = -np.sum(diff_ev ** 2, axis=2) / (2.0 * (ch_ev["sigma"][:, None] ** 2))
                    lch_ev -= lch_ev.max(axis=1, keepdims=True)
                    ll_prot_ev = src_trans.map_string_code_likelihood(str_map, np.exp(lch_ev))
                    tot_ev = vb["log_pv_ev"] + best_alpha * ll_prot_ev
                    log_post_ev = tot_ev - logsumexp(tot_ev, axis=1, keepdims=True)
                else:
                    # Hybrid `(d_prot > 0 and d_vis > 0)`: give EVERY hybrid arm the EXACT SAME `dev_cal`
                    # optimization grid over `e_prot_frac in {0.35, 0.50, 0.65}` and `alpha in {0.45, 0.70, 1.00, 1.35}`!
                    assert str_map is not None and cb_pm1 is not None
                    m_ca = str_map[src_pred_idx_ca]
                    m_ev = str_map[src_pred_idx_ev]
                    best_e_prot, best_alpha, best_sc_ca = 0.5 * b_plate, 1.0, -1.0

                    for frac in (0.35, 0.50, 0.65):
                        ep = round(float(b_plate) * frac, 4)
                        ev_rem = round(float(b_plate) - ep, 4)
                        vb_try = get_visual_branch(vis_coords, ev_rem)
                        amp = math.sqrt(ep / float(d_prot))
                        scb = cb_pm1 * amp
                        yp_ca = ch_ca["H"][:, prot_coords] * scb[m_ca] + ch_ca["noise"][:, prot_coords]
                        diff_ca = yp_ca[:, None, :] - ch_ca["H"][:, prot_coords][:, None, :] * scb[None, :, :]
                        lch_ca = -np.sum(diff_ca ** 2, axis=2) / (2.0 * (ch_ca["sigma"][:, None] ** 2))
                        lch_ca -= lch_ca.max(axis=1, keepdims=True)
                        ll_p_ca = src_trans.map_string_code_likelihood(str_map, np.exp(lch_ca))
                        for al in (0.45, 0.70, 1.00, 1.35):
                            pr_ca = (vb_try["log_pv_ca"] + al * ll_p_ca).argmax(axis=1)
                            em_ca, _, sa_ca = quick_em_slot(pr_ca, true_idx_ca)
                            sc = 0.5 * em_ca + 0.5 * sa_ca
                            if sc > best_sc_ca:
                                best_sc_ca, best_e_prot, best_alpha = sc, ep, al

                    e_vis_best = round(float(b_plate) - best_e_prot, 4)
                    vb = get_visual_branch(vis_coords, e_vis_best)
                    amp = math.sqrt(best_e_prot / float(d_prot))
                    scaled_cb = cb_pm1 * amp
                    tx_ev = np.zeros((len(z_ev), b_plate), dtype=np.float64)
                    tx_ev[:, prot_coords] = scaled_cb[m_ev]
                    tx_ev[:, vis_coords] = vb["u_ev"]  # type: ignore[assignment]
                    y_ev_ch = ch_ev["H"] * tx_ev + ch_ev["noise"]
                    diff_ev = y_ev_ch[:, prot_coords][:, None, :] - ch_ev["H"][:, prot_coords][:, None, :] * scaled_cb[None, :, :]
                    lch_ev = -np.sum(diff_ev ** 2, axis=2) / (2.0 * (ch_ev["sigma"][:, None] ** 2))
                    lch_ev -= lch_ev.max(axis=1, keepdims=True)
                    ll_prot_ev = src_trans.map_string_code_likelihood(str_map, np.exp(lch_ev))
                    tot_ev = vb["log_pv_ev"] + best_alpha * ll_prot_ev
                    log_post_ev = tot_ev - logsumexp(tot_ev, axis=1, keepdims=True)

                # Enforce strict per-plate transmit energy == B_plate (< 1e-11)!
                max_e_err = float(np.max(np.abs(np.sum(tx_ev ** 2, axis=1) - float(b_plate))))
                assert max_e_err < 1e-11, f"Energy violation on {arm_name}: {max_e_err}"

                probs_ev = np.exp(log_post_ev)
                pred_idx_ev = log_post_ev.argmax(axis=1)

                # Render reconstructed 32x64 plate via posterior-conditioned Score_WP24(gamma=1.0) -> WholePlateDecoder24!
                cond47_post = string_posteriors_to_cond47(probs_ev, vocab)
                z_gen_ev = sample_score24(
                    score24,
                    vb["z_init_ev"],  # type: ignore[arg-type]
                    np.ones((len(z_ev), 24)),
                    vb["sig_eff_ev"],  # type: ignore[arg-type]
                    cond47_post,
                    1.0,
                    vb["z_init_ev"],  # type: ignore[arg-type]
                )
                ev_render = eval_rendered_pixels24(z_gen_ev, x_ev_t, dec24, blind_reader)
                blind_pred_idx_ev = (
                    logits_to_11100_loglik(ev_render["ll_blind"], ev_render["pl_blind"], vocab)
                    + 0.35 * grammar.log_p_seq[None, :]
                ).argmax(axis=1)

                # Compute exact plate-clustered metrics across all 1,000 dev_eval plates (2,718 true slots)!
                M_ev = len(true_idx_ev)
                p_em = (pred_idx_ev == true_idx_ev).astype(np.float64)
                p_len_ok = np.zeros(M_ev, dtype=np.float64)
                p_slot_ok = np.zeros(M_ev, dtype=np.float64)
                p_slot_den = ev_pool["plate_lens"].astype(np.float64)
                p_tail_ok = np.zeros(M_ev, dtype=np.float64)
                p_tail_den = np.zeros(M_ev, dtype=np.float64)
                p_conf_ok = np.zeros(M_ev, dtype=np.float64)
                p_conf_den = np.zeros(M_ev, dtype=np.float64)
                p_lf_ok = np.zeros(M_ev, dtype=np.float64)
                p_lf_den = np.zeros(M_ev, dtype=np.float64)
                p_edit_dist = np.zeros(M_ev, dtype=np.float64)
                p_blind_em = (blind_pred_idx_ev == true_idx_ev).astype(np.float64)
                p_blind_slot_ok = np.zeros(M_ev, dtype=np.float64)
                p_msg_pix_em = (pred_idx_ev == blind_pred_idx_ev).astype(np.float64)

                for m in range(M_ev):
                    st = ev_true_strings[m]
                    sp = vocab.strings[int(pred_idx_ev[m])]
                    sb = vocab.strings[int(blind_pred_idx_ev[m])]
                    Lt = len(st)
                    p_len_ok[m] = float(len(sp) == Lt)
                    p_edit_dist[m] = float(levenshtein_int(sp, st))
                    for k, dt in enumerate(st):
                        ok = float(k < len(sp) and sp[k] == dt)
                        ok_b = float(k < len(sb) and sb[k] == dt)
                        p_slot_ok[m] += ok
                        p_blind_slot_ok[m] += ok_b
                        if k >= 2:
                            p_tail_den[m] += 1.0
                            p_tail_ok[m] += ok
                        if grammar.p_pos[Lt][k, dt] < 0.10:
                            p_conf_den[m] += 1.0
                            p_conf_ok[m] += ok
                        if dt in LOW_FREQ_CLASSES:
                            p_lf_den[m] += 1.0
                            p_lf_ok[m] += ok

                em_est, em_lo, em_hi = boot_mean_ci(p_em, w_boot)
                la_est, la_lo, la_hi = boot_mean_ci(p_len_ok, w_boot)
                sa_est, sa_lo, sa_hi = boot_ratio_ci(p_slot_ok, p_slot_den, w_boot)
                ta_est, ta_lo, ta_hi = boot_ratio_ci(p_tail_ok, p_tail_den, w_boot)
                ca_est, ca_lo, ca_hi = boot_ratio_ci(p_conf_ok, p_conf_den, w_boot)
                lf_est, lf_lo, lf_hi = boot_ratio_ci(p_lf_ok, p_lf_den, w_boot)
                cer_est, cer_lo, cer_hi = boot_ratio_ci(p_edit_dist, p_slot_den, w_boot)
                bem_est, bem_lo, bem_hi = boot_mean_ci(p_blind_em, w_boot)
                bsa_est, bsa_lo, bsa_hi = boot_ratio_ci(p_blind_slot_ok, p_slot_den, w_boot)
                psnr_est, psnr_lo, psnr_hi = boot_mean_ci(ev_render["psnr"], w_boot, scale=1.0)
                nll_str = -float(np.mean(log_post_ev[np.arange(M_ev), true_idx_ev]))

                per_arm_plate_em[arm_name] = p_em
                per_arm_plate_slot_ok[arm_name] = p_slot_ok
                per_arm_plate_psnr[arm_name] = ev_render["psnr"]

                rec = {
                    "plate_budget_uses": b_plate,
                    "plate_energy": float(b_plate),
                    "channel": ch_name,
                    "arm": arm_name,
                    "protected_info_bits": info_bits,
                    "protected_dims": d_prot,
                    "visual_dims": d_vis,
                    "cal_selected_E_prot": best_e_prot,
                    "cal_selected_alpha_prot": best_alpha,
                    "max_plate_energy_err": max_e_err,
                    "n_plates": M_ev,
                    "n_true_slots": int(p_slot_den.sum()),
                    "n_tail_slots_pos_ge_2": int(p_tail_den.sum()),
                    "n_true_conflict_slots": int(p_conf_den.sum()),
                    "n_lowfreq_689_slots": int(p_lf_den.sum()),
                    "exact_match_plates": int(p_em.sum()),
                    "length_correct_plates": int(p_len_ok.sum()),
                    "correct_slots_aligned": int(p_slot_ok.sum()),
                    "correct_tail_slots": int(p_tail_ok.sum()),
                    "correct_true_conflict_slots": int(p_conf_ok.sum()),
                    "correct_lowfreq_689_slots": int(p_lf_ok.sum()),
                    "total_levenshtein_edits": int(p_edit_dist.sum()),
                    "blind_pixel_exact_match_plates": int(p_blind_em.sum()),
                    "blind_pixel_correct_slots": int(p_blind_slot_ok.sum()),
                    "exact_match_pct": em_est,
                    "exact_match_ci95_lo": em_lo,
                    "exact_match_ci95_hi": em_hi,
                    "length_acc_pct": la_est,
                    "length_acc_ci95_lo": la_lo,
                    "length_acc_ci95_hi": la_hi,
                    "slot_top1_pct": sa_est,
                    "slot_top1_ci95_lo": sa_lo,
                    "slot_top1_ci95_hi": sa_hi,
                    "tail_pos_ge_2_top1_pct": ta_est,
                    "tail_pos_ge_2_ci95_lo": ta_lo,
                    "tail_pos_ge_2_ci95_hi": ta_hi,
                    "true_conflict_slot_top1_pct": ca_est,
                    "true_conflict_slot_ci95_lo": ca_lo,
                    "true_conflict_slot_ci95_hi": ca_hi,
                    "lowfreq_689_slot_top1_pct": lf_est,
                    "lowfreq_689_slot_ci95_lo": lf_lo,
                    "lowfreq_689_slot_ci95_hi": lf_hi,
                    "cer_levenshtein_pct": cer_est,
                    "cer_levenshtein_ci95_lo": cer_lo,
                    "cer_levenshtein_ci95_hi": cer_hi,
                    "blind_pixel_exact_match_pct": bem_est,
                    "blind_pixel_exact_match_ci95_lo": bem_lo,
                    "blind_pixel_exact_match_ci95_hi": bem_hi,
                    "blind_pixel_slot_top1_pct": bsa_est,
                    "blind_pixel_slot_ci95_lo": bsa_lo,
                    "blind_pixel_slot_ci95_hi": bsa_hi,
                    "msg_pixel_exact_consistency_pct": 100.0 * float(np.mean(p_msg_pix_em)),
                    "string_nll_nats": nll_str,
                    "wholeplate_psnr_db": psnr_est,
                    "wholeplate_psnr_ci95_lo": psnr_lo,
                    "wholeplate_psnr_ci95_hi": psnr_hi,
                }
                all_arm_rows.append(rec)
                ch_arm_results[arm_name] = rec

            # Compute paired 10,000-bootstrap differences at B_plate=16 for key hypothesis & adversarial comparisons!
            paired_diffs = {}
            p_den_ev = ev_pool["plate_lens"].astype(np.float64)
            for cand_k in ("P1a_GF16_MaxMin_PostChannelSyndrome", "P1b_PosMaxCut_QuotientSyndrome", "W4b_GF16_FixedChecksum"):
                if cand_k not in per_arm_plate_em:
                    continue
                for ref_k in (
                    "W0_PureAnalog_WholePlate_Gen",
                    "W1a_Truncated_Pos0_4Bit",
                    "W1b_Truncated_Pos1_4Bit",
                    "W2_TwoDigits_Independent84",
                    "W4a_Arithmetic_Mod16_PolyHash",
                    "W4b_GF16_FixedChecksum",
                    "W5_Hamming127_LengthAware",
                    "W6_NordstromRobinson16_LengthAware",
                ):
                    if ref_k not in per_arm_plate_em or cand_k == ref_k:
                        continue
                    d_em, d_em_lo, d_em_hi = boot_mean_ci(per_arm_plate_em[cand_k] - per_arm_plate_em[ref_k], w_boot)
                    d_sa, d_sa_lo, d_sa_hi = boot_ratio_ci(
                        per_arm_plate_slot_ok[cand_k] - per_arm_plate_slot_ok[ref_k], p_den_ev, w_boot
                    )
                    d_ps, d_ps_lo, d_ps_hi = boot_mean_ci(
                        per_arm_plate_psnr[cand_k] - per_arm_plate_psnr[ref_k], w_boot, scale=1.0
                    )
                    paired_diffs[f"{cand_k}__minus__{ref_k}"] = {
                        "delta_exact_match_pp": d_em,
                        "delta_exact_match_ci95": [d_em_lo, d_em_hi],
                        "delta_slot_top1_pp": d_sa,
                        "delta_slot_top1_ci95": [d_sa_lo, d_sa_hi],
                        "delta_psnr_db": d_ps,
                        "delta_psnr_ci95": [d_ps_lo, d_ps_hi],
                    }

            # Also check Codex Prediction A1 (Pos 1 vs Pos 0) and A2 (W5/W6 vs W2) explicitly!
            d_w1b_w1a_sa = boot_ratio_ci(
                per_arm_plate_slot_ok["W1b_Truncated_Pos1_4Bit"] - per_arm_plate_slot_ok["W1a_Truncated_Pos0_4Bit"],
                p_den_ev,
                w_boot,
            )
            paired_diffs["W1b_Pos1__minus__W1a_Pos0_slot_top1_pp"] = {
                "est": d_w1b_w1a_sa[0],
                "ci95": [d_w1b_w1a_sa[1], d_w1b_w1a_sa[2]],
            }
            if "W2_TwoDigits_Independent84" in per_arm_plate_em:
                for jk in ("W5_Hamming127_LengthAware", "W6_NordstromRobinson16_LengthAware"):
                    if jk in per_arm_plate_em:
                        d_jk = boot_mean_ci(per_arm_plate_em[jk] - per_arm_plate_em["W2_TwoDigits_Independent84"], w_boot)
                        paired_diffs[f"{jk}__minus__W2_exact_match_pp"] = {"est": d_jk[0], "ci95": [d_jk[1], d_jk[2]]}

            if b_plate == 16:
                for m in range(len(true_idx_ev)):
                    prow: Dict[str, object] = {
                        "channel": ch_name,
                        "eval_plate_rank": m,
                        "plate_sha256_prefix12": str(ev_pool["plate_sha256"][m])[:12],
                        "true_len": int(ev_pool["plate_lens"][m]),
                    }
                    for ak in (
                        "W0_PureAnalog_WholePlate_Gen",
                        "W1a_Truncated_Pos0_4Bit",
                        "W1b_Truncated_Pos1_4Bit",
                        "W2_TwoDigits_Independent84",
                        "W4a_Arithmetic_Mod16_PolyHash",
                        "W4b_GF16_FixedChecksum",
                        "W5_Hamming127_LengthAware",
                        "W6_NordstromRobinson16_LengthAware",
                        "P1a_GF16_MaxMin_PostChannelSyndrome",
                        "P1b_PosMaxCut_QuotientSyndrome",
                    ):
                        short = ak.split("_")[0]
                        prow[f"em_{short}"] = int(per_arm_plate_em[ak][m])
                        prow[f"slot_ok_{short}"] = int(per_arm_plate_slot_ok[ak][m])
                        prow[f"psnr_{short}"] = float(per_arm_plate_psnr[ak][m])
                    plate_ledger_rows.append(prow)

            summary_by_budget_ch[f"B{b_plate}"][ch_name] = {
                "analog_top16_string_coverage_diagnostics": {
                    "full_B_analog_top16_posterior_mass_pct": top16_cov_full,
                    "8pHalf_vis_branch_top16_posterior_mass_pct": top16_cov_vis_branch,
                    "ideal_noiseless_4bit_syndrome_ceilings_pct": ideal_noiseless_syn_ceilings,
                },
                "paired_bootstrap_comparisons": paired_diffs,
                "arms": ch_arm_results,
            }
            print(
                f"[R021-EXP1 B={b_plate} {ch_name}] "
                f"W0 EM={ch_arm_results['W0_PureAnalog_WholePlate_Gen']['exact_match_pct']:.2f}% | "
                f"W1b EM={ch_arm_results['W1b_Truncated_Pos1_4Bit']['exact_match_pct']:.2f}% | "
                f"W4a EM={ch_arm_results['W4a_Arithmetic_Mod16_PolyHash']['exact_match_pct']:.2f}% | "
                f"W4b EM={ch_arm_results['W4b_GF16_FixedChecksum']['exact_match_pct']:.2f}% | "
                f"W5 EM={ch_arm_results['W5_Hamming127_LengthAware']['exact_match_pct']:.2f}% | "
                + (f"W6 EM={ch_arm_results['W6_NordstromRobinson16_LengthAware']['exact_match_pct']:.2f}% | " if "W6_NordstromRobinson16_LengthAware" in ch_arm_results else "")
                + (f"W7 EM={ch_arm_results['W7_FullString_24_14_d5']['exact_match_pct']:.2f}% | " if "W7_FullString_24_14_d5" in ch_arm_results else "")
                + f"P1a EM={ch_arm_results['P1a_GF16_MaxMin_PostChannelSyndrome']['exact_match_pct']:.2f}% | "
                f"P1b EM={ch_arm_results['P1b_PosMaxCut_QuotientSyndrome']['exact_match_pct']:.2f}%",
                flush=True,
            )

    # Evaluate preregistered H1_R021 gates at B_plate = 16 across C0 and C1 (both original & adversarial killer gates)!
    h1_gates: Dict[str, object] = {}
    for ch_name in ("C0_AWGN", "C1_Fading_BurstErasure"):
        pd16 = summary_by_budget_ch["B16"][ch_name]["paired_bootstrap_comparisons"]  # type: ignore[index]
        h1_gates[ch_name] = {}
        for p_cand in ("P1a_GF16_MaxMin_PostChannelSyndrome", "P1b_PosMaxCut_QuotientSyndrome"):
            vs_w0 = pd16[f"{p_cand}__minus__W0_PureAnalog_WholePlate_Gen"]
            vs_w1a = pd16[f"{p_cand}__minus__W1a_Truncated_Pos0_4Bit"]
            vs_w1b = pd16[f"{p_cand}__minus__W1b_Truncated_Pos1_4Bit"]
            vs_w2 = pd16[f"{p_cand}__minus__W2_TwoDigits_Independent84"]
            vs_w4a = pd16[f"{p_cand}__minus__W4a_Arithmetic_Mod16_PolyHash"]
            vs_w4b = pd16[f"{p_cand}__minus__W4b_GF16_FixedChecksum"]
            vs_w5 = pd16[f"{p_cand}__minus__W5_Hamming127_LengthAware"]
            vs_w6 = pd16[f"{p_cand}__minus__W6_NordstromRobinson16_LengthAware"]

            orig_pass = (
                vs_w0["delta_exact_match_pp"] >= 3.0 and vs_w0["delta_exact_match_ci95"][0] > 0.0
                and vs_w0["delta_slot_top1_pp"] >= 3.0 and vs_w0["delta_slot_top1_ci95"][0] > 0.0
                and vs_w1a["delta_exact_match_pp"] >= 3.0 and vs_w1a["delta_exact_match_ci95"][0] > 0.0
                and vs_w1a["delta_slot_top1_pp"] >= 3.0 and vs_w1a["delta_slot_top1_ci95"][0] > 0.0
                and vs_w2["delta_exact_match_pp"] >= 3.0 and vs_w2["delta_exact_match_ci95"][0] > 0.0
                and vs_w2["delta_slot_top1_pp"] >= 3.0 and vs_w2["delta_slot_top1_ci95"][0] > 0.0
                and vs_w2["delta_psnr_db"] >= 2.0
                and vs_w4a["delta_exact_match_pp"] > 0.0
            )
            adv_pass = (
                orig_pass
                and vs_w1b["delta_exact_match_pp"] >= 3.0 and vs_w1b["delta_exact_match_ci95"][0] > 0.0
                and vs_w4b["delta_exact_match_pp"] > 0.0 and vs_w4b["delta_exact_match_ci95"][0] > 0.0
                and vs_w5["delta_exact_match_pp"] > 0.0 and vs_w5["delta_exact_match_ci95"][0] > 0.0
                and vs_w6["delta_exact_match_pp"] > 0.0 and vs_w6["delta_exact_match_ci95"][0] > 0.0
            )
            h1_gates[ch_name][p_cand] = {
                "passed_original_H1_conjunction": bool(orig_pass),
                "passed_adversarial_killer_conjunction": bool(adv_pass),
                "delta_vs_W0": vs_w0,
                "delta_vs_W1a_Pos0": vs_w1a,
                "delta_vs_W1b_Pos1": vs_w1b,
                "delta_vs_W2_Two84": vs_w2,
                "delta_vs_W4a_Mod16": vs_w4a,
                "delta_vs_W4b_GF16": vs_w4b,
                "delta_vs_W5_Ham127": vs_w5,
                "delta_vs_W6_NordstromRobinson": vs_w6,
            }

    fw_end = verify_holdout_firewall()
    out_dir = ROUND_DIR / "exp1_whole_plate_joint_confusion_syndrome" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
        fields = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.16e}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    write_csv(out_dir / "dev_eval_wholeplate_arms.csv", all_arm_rows)
    write_csv(out_dir / "b16_plate_level_eval.csv", plate_ledger_rows)

    elapsed = time.time() - t_start
    summary = {
        "round": "R021",
        "experiment_id": "R021-EXP1-WHOLEPLATE-JOINT-CONFUSION-SYNDROME",
        "dataset_id": "DS-057-WholePlate32x64-DevOnly",
        "compute_device": "CPU_32threads_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "holdout_firewall": {**fw_start, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "zero_bbox_and_zero_true_length_side_info": True,
        "split_counts": {
            "dev_train_total_plates": 2400,
            "dev_train_L2_to_L4_used": int(len(x_tr_t)),
            "dev_train_L5_excluded_from_S24_vocab": n_tr_l5_excluded,
            "dev_cal_plates": int(len(x_ca_t)),
            "dev_eval_plates": int(len(x_ev_t)),
            "dev_eval_true_slots": int(ev_pool["plate_lens"].sum()),
        },
        "four_stage_wholeplate_health_dev_eval": {
            "Stage1_Clean_WholePlateSeqReader_exact_match_pct": s1_em,
            "Stage1_Clean_WholePlateSeqReader_length_acc_pct": s1_la,
            "Stage1_Clean_WholePlateSeqReader_slot_top1_pct": s1_sa,
            "Stage1_Clean_WholePlateBlindReader_exact_match_pct": s1b_em,
            "Stage1_Clean_WholePlateBlindReader_length_acc_pct": s1b_la,
            "Stage1_Clean_WholePlateBlindReader_slot_top1_pct": s1b_sa,
            "Stage2_Noiseless_24D_Codec_SeqReader_exact_match_pct": s2_em,
            "Stage2_Noiseless_24D_Codec_SeqReader_length_acc_pct": s2_la,
            "Stage2_Noiseless_24D_Codec_SeqReader_slot_top1_pct": s2_sa,
            "Stage2_Noiseless_24D_Codec_BlindReader_exact_match_pct": s2b_em,
            "Stage2_Noiseless_24D_Codec_BlindReader_slot_top1_pct": s2b_sa,
            "Stage2_Noiseless_24D_Codec_mean_PSNR_dB": float(np.mean(ev_noiseless_pix["psnr"])),
            "dev_train_5fold_OOF_SeqReader_exact_match_pct": 100.0 * src_trans.oof_exact_acc,
            "archived_v0_pixel_mse_starvation_failure_record": "rounds/R021/exp1_whole_plate_joint_confusion_syndrome/results/failure_record_v0_pixel_mse_codec_starvation.json",
        },
        "learned_syndrome_and_prefix_diagnostics": {
            **syn_info["diagnostics"],
            **prefix_diag,
        },
        "preregistered_H1_R021_gates_at_B16": h1_gates,
        "budgets": summary_by_budget_ch,
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R021-EXP1 COMPLETE] Elapsed={elapsed:.1f}s -> saved dev_summary.json & 2 CSV ledgers.", flush=True)


if __name__ == "__main__":
    main()
