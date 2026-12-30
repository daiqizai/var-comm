#!/usr/bin/env python3
r"""R023-EXP2 (Instance B Specialization Round 4 — Partner Decision Value & Fixed-Pixel 3-Reader AURC):
1. Part A — Refuting Universal `H(J | K)` Dichotomy & Testing Instance-Specific Partner Decision Value
   `Delta_partner` Under Matched-Accuracy (`A_tx ~ 72%`) Heterogeneous Localized Stroke Occlusion:
     - `REG1_HomogHorizBlur`: Homogeneous horizontal blur (`beta* = 2.25`, low `H(J|K)`, intact partner);
     - `REG2_HeterogLocalStrokeOcc_Intact`: Instance-heterogeneous localized stroke-bar occlusion (`dev_cal`-matched
       `A_tx`, high `H(J|K)`, intact occluded partner `J = Y_(2)`, `0` occlusion mask leaked to receiver `Z_WZ`);
     - `REG3_HeterogLocalStrokeOcc_RandPartner` (Stage-3 Causal Control): Exact same `REG2` observation, Top-1 `K`,
       sorted posterior magnitudes, visual branch waveform, and receiver `Z_WZ`, with runner-up `J` conditionally
       randomized within `dev_train`-OOF `(K, margin_tertile)` strata before encoding & OOF RX transition refit!
   Evaluated across `(WZ0_None, WZ1_WeakOrthoVert, WZ2_MatchedOrthoVert) x (C0_AWGN, C1_Fading_BurstErasure)`
   with `WZ0`-blind frozen TX thresholds and `E_prot` (`0` WZ waveform drift!) against Stage-3's deadliest baseline
   `D3b_PartnerBlind16_8p8` (code-level physically blinded to all non-Top-1 identities!).

2. Part B — Crossed Fixed-Pixel 3-Reader Selective Risk (`AURC_[0.4, 1.0]` & Excess `eAURC_[0.4, 1.0]`):
     - Physically decouples `Reader_R001` (comm fusion), `Reader_OCR_Scorer` (independent `dev_train` depthwise-
       separable wide CNN calibrated on `dev_cal`, SOLELY providing `S_ocr`), and `Reader_Blind_Eval`
       (`IndependentBlindReader`, SOLELY judging pixel errors `e_i = 1{R_eval(x_hat_i) != T_i}`);
     - Archives fixed generated pixels under `G0 (gamma=1.0)`, `G3 (entropy-gated)`, and `G1 (gamma*=1.60)`,
       scoring identical pixels with `S_disc`, `S_ocr`, `S_joint`, and `S_disc_cubed_NegCtrl` (`|Delta AURC| == 0`).

Strict Stage-5 Forensic Guarantees Baked In:
  - Phase A loads ONLY `dev_train` & `dev_cal` and writes `dev_cal_selection_lock.json` BEFORE `dev_eval` is loaded!
  - All CSV files split `< 1.6 MB`, `0` `.pyc`, `allow_nan=False`, `0o400` `holdout_locked.npz` untouched!
"""

from __future__ import annotations

import copy
import csv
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
from scipy.special import log_softmax, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
RAW_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R023_exp2"
R001_CKPT = LOCAL_DIR / "raw_outputs" / "R001_exp1" / "ckpt" / "backbone.pt"

R001_DIR = WORKTREE / "rounds" / "R001" / "exp1_matched_posterior_surprisal"
R020_EXP2_DIR = WORKTREE / "rounds" / "R020" / "exp2_natural_multidigit_conflict_and_bipartition"
R021_SCRIPTS = WORKTREE / "rounds" / "R021" / "scripts"
R022_EXP2_DIR = WORKTREE / "rounds" / "R022" / "exp2_wyner_ziv_and_entropy_gated_diffusion"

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

r020_exp2 = _load_module_by_path("r020_exp2_mod", R020_EXP2_DIR / "run_exp2.py")
r022_exp2 = _load_module_by_path("r022_exp2_mod", R022_EXP2_DIR / "run_exp2.py")

EXPECTED_R001_CKPT_SHA256 = "fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a"
SEED_MAIN = 2026122961
SEED_OCC_BASE = 2026123060
SEED_WZ_BASE = 2026122970
SEED_OCR_SCORER = 2026123055
SEED_RAND_PARTNER = 2026123070
SEED_BOOT = 2026122999

BETA_TX_FROZEN = 2.25
AMBIG_MARGIN_FIXED = 0.35
LOW_FREQ_CLASSES = {6, 8, 9}
PROT_COORDS_8 = [0, 2, 4, 6, 8, 10, 12, 14]
VIS_COORDS_8 = [1, 3, 5, 7, 9, 11, 13, 15]


# ---------------------------------------------------------------------------
# 1. Third Independent Reader `Reader_OCR_Scorer` (SOLELY for `S_ocr`, decoupled from `Reader_Blind_Eval`!)
# ---------------------------------------------------------------------------
class SepWideBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 5, padding=2, groups=ch, bias=False)
        self.pw = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.pw(self.dw(x)))


class DepthwiseSeparableWideSlotReader(nn.Module):
    """Independent 3rd reader `Reader_OCR_Scorer` trained ONLY on `dev_train`:
      - Per-image Instance/RMS normalization + `5x5` depthwise-separable wide blocks + `GroupNorm` + `SiLU`
      - Concatenated global max + avg pooling head (distinct from BOTH `Reader_R001` and `Reader_Blind_Eval`).
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 40, 5, padding=2, bias=False),
            nn.GroupNorm(8, 40),
            nn.SiLU(),
            nn.Conv2d(40, 80, 3, stride=2, padding=1, bias=False),   # 16 x 16
            nn.GroupNorm(8, 80),
            nn.SiLU(),
            SepWideBlock(80),
            nn.Conv2d(80, 128, 3, stride=2, padding=1, bias=False),  # 8 x 8
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            SepWideBlock(128),
            nn.Conv2d(128, 160, 3, stride=2, padding=1, bias=False), # 4 x 4
            nn.GroupNorm(8, 160),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(320, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xm = x - x.mean(dim=(2, 3), keepdim=True)
        xn = xm / (xm.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-4).sqrt()
        h = self.stem(xn)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(pooled)


def train_ocr_scorer_reader(rgb_train_u8: np.ndarray, y_train: np.ndarray) -> DepthwiseSeparableWideSlotReader:
    torch.manual_seed(SEED_OCR_SCORER)
    gen = torch.Generator().manual_seed(SEED_OCR_SCORER)
    x = torch.from_numpy(rgb_train_u8).permute(0, 3, 1, 2).float() / 255.0
    y = torch.from_numpy(y_train).long()
    model = DepthwiseSeparableWideSlotReader()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    epochs = 26
    bs = 256
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.8e-3, epochs=epochs, steps_per_epoch=math.ceil(len(x) / bs), pct_start=0.15
    )
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            xb = r020_exp2.augment_cpu(x[idx], gen)
            loss = F.cross_entropy(model(xb), y[idx], label_smoothing=0.02)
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
# 2. Instance-Heterogeneous Localized Stroke-Bar Occlusion (`0` mask leakage to receiver!)
# ---------------------------------------------------------------------------
def degrade_crop_heterogeneous_stroke_occlusion(
    x_bchw: torch.Tensor,
    bar_halfwidth: float,
    glare_mix: float,
    seed: int,
) -> torch.Tensor:
    """Applies per-slot randomly oriented localized stroke-occlusion/glare bar (`4` stroke families:
    horizontal bar, vertical stem bar, main diagonal bar, anti-diagonal bar at random stroke offset)
    plus mild isotropic defocus (`sigma = 0.70 px`) so different instances of the same digit suffer
    distinct local stroke erasures (`3 <-> 8`, `5 <-> 6`, `1 <-> 7`, `0 <-> 8`, `4 <-> 9`, etc.).
    Both `Reader_R001` and `Encoder_R001` see ONLY this corrupted image (`0` clean visual bypass!).
    """
    N, _, H, W = x_bchw.shape
    rng = np.random.default_rng(seed)
    orient_type = rng.integers(0, 4, size=N)  # 0=horiz, 1=vert, 2=diag+, 3=diag-
    offset = rng.uniform(-0.48, 0.48, size=N).astype(np.float32)
    bright_polar = rng.choice(np.array([0.08, 0.92], dtype=np.float32), size=N)

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H, dtype=np.float32), np.linspace(-1.0, 1.0, W, dtype=np.float32), indexing="ij")
    proj = np.zeros((N, H, W), dtype=np.float32)
    for n in range(N):
        ot = int(orient_type[n])
        if ot == 0:
            proj[n] = yy - offset[n]
        elif ot == 1:
            proj[n] = xx - offset[n] * 0.80
        elif ot == 2:
            proj[n] = 0.7071 * (xx + yy) - offset[n] * 0.75
        else:
            proj[n] = 0.7071 * (xx - yy) - offset[n] * 0.75

    # Smooth localized bar mask `m_occ in [0, 1]`
    dist = np.abs(proj)
    mask_np = 1.0 / (1.0 + np.exp((dist - bar_halfwidth) / 0.055))
    mask_t = torch.from_numpy(mask_np[:, None, :, :])  # (N, 1, H, W)
    fill_t = torch.from_numpy(bright_polar[:, None, None, None]).expand_as(x_bchw)

    # Mild 3x3 isotropic defocus + localized glare/occlusion bar
    k1 = torch.tensor([0.22, 0.56, 0.22], dtype=torch.float32)
    k2 = torch.outer(k1, k1).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    xb = F.conv2d(F.pad(x_bchw, (1, 1, 1, 1), mode="reflect"), k2, groups=3)
    m_eff = (glare_mix * mask_t).clamp(0.0, 1.0)
    out = (1.0 - m_eff) * xb + m_eff * fill_t
    return out.clamp(0.0, 1.0)


@torch.inference_mode()
def extract_aniso_comm_obs(
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    pool: Dict[str, np.ndarray],
    beta: float,
    orientation: str,
    sigma_pix: float,
    noise_seed: int,
    include_clean_x: bool = False,
) -> Dict[str, np.ndarray]:
    """Extracts communication-branch observations using ONLY `Reader_R001` & `Encoder_R001`
    (`0` invocations of `Reader_Blind_Eval` or `Reader_OCR_Scorer`!).
    """
    reader_r001, enc_r001, _, _ = nets_r001
    x_clean = torch.from_numpy(pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    x_deg = r022_exp2.degrade_crop_anisotropic(x_clean, beta, orientation, sigma_pix, noise_seed)

    z_l, lgr_l = [], []
    for s0 in range(0, len(x_clean), 512):
        sl = slice(s0, min(len(x_clean), s0 + 512))
        xdb = x_deg[sl]
        z_l.append(enc_r001(xdb).numpy().astype(np.float64))
        lgr_l.append(reader_r001(xdb, False).numpy().astype(np.float64))

    z_deg = np.concatenate(z_l, axis=0)
    z_deg *= 4.0 / np.linalg.norm(z_deg, axis=1, keepdims=True)
    out: Dict[str, np.ndarray] = {
        "z_deg": z_deg,
        "logits_r001": np.concatenate(lgr_l, axis=0),
    }
    if include_clean_x:
        out["x_float"] = x_clean.numpy()
    return out


@torch.inference_mode()
def extract_heterog_occ_comm_obs(
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    pool: Dict[str, np.ndarray],
    bar_hw: float,
    glare_mix: float,
    seed: int,
    include_clean_x: bool = False,
) -> Dict[str, np.ndarray]:
    """Extracts heterogeneous-occlusion communication observations using ONLY `Reader_R001` & `Encoder_R001`
    (`0` invocations of `Reader_Blind_Eval` or `Reader_OCR_Scorer`!).
    """
    reader_r001, enc_r001, _, _ = nets_r001
    x_clean = torch.from_numpy(pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    x_deg = degrade_crop_heterogeneous_stroke_occlusion(x_clean, bar_hw, glare_mix, seed)

    z_l, lgr_l = [], []
    for s0 in range(0, len(x_clean), 512):
        sl = slice(s0, min(len(x_clean), s0 + 512))
        xdb = x_deg[sl]
        z_l.append(enc_r001(xdb).numpy().astype(np.float64))
        lgr_l.append(reader_r001(xdb, False).numpy().astype(np.float64))

    z_deg = np.concatenate(z_l, axis=0)
    z_deg *= 4.0 / np.linalg.norm(z_deg, axis=1, keepdims=True)
    out: Dict[str, np.ndarray] = {
        "z_deg": z_deg,
        "logits_r001": np.concatenate(lgr_l, axis=0),
    }
    if include_clean_x:
        out["x_float"] = x_clean.numpy()
    return out


@torch.inference_mode()
def eval_latents_r001_only(
    z_hat: np.ndarray,
    nets_r001: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
) -> Dict[str, np.ndarray]:
    """Decodes latents through `Decoder_R001` and reads ONLY `Reader_R001` (`0` `Reader_Blind_Eval` touch!)."""
    reader_r001, _, dec_r001, _ = nets_r001
    z_t = torch.from_numpy(z_hat.astype(np.float32))
    log_r001_l = []
    for s0 in range(0, len(z_hat), 512):
        rgb = dec_r001(z_t[s0 : min(len(z_hat), s0 + 512)])
        log_r001_l.append(reader_r001(rgb, False).numpy().astype(np.float64))
    return {"logits_r001": np.concatenate(log_r001_l, axis=0)}


@torch.inference_mode()
def render_fixed_rgb_f32_from_latents(z_hat: np.ndarray, dec_r001: nn.Module) -> np.ndarray:
    """Decodes latents into fixed `(N, 3, 32, 32)` `float32` RGB pixel arrays for `0o400` archival!"""
    z_t = torch.from_numpy(z_hat.astype(np.float32))
    outs = [dec_r001(z_t[s0 : min(len(z_hat), s0 + 512)]).numpy().astype(np.float32) for s0 in range(0, len(z_hat), 512)]
    return np.concatenate(outs, axis=0)


@torch.inference_mode()
def judge_archived_pixels_blind_eval(
    rgb_f32: np.ndarray,
    x_ref_np: np.ndarray,
    reader_blind_eval: nn.Module,
) -> Dict[str, np.ndarray]:
    """SOLE function permitted to invoke `Reader_Blind_Eval`, scoring archived fixed pixels in Phase B Part B!"""
    diff2 = np.mean((rgb_f32.astype(np.float64) - x_ref_np.astype(np.float64)) ** 2, axis=(1, 2, 3))
    psnr_vec = -10.0 * np.log10(np.clip(diff2, 1e-12, None))
    rgb_t = torch.from_numpy(rgb_f32)
    lb_l = [reader_blind_eval(rgb_t[s0 : min(len(rgb_t), s0 + 512)]).numpy().astype(np.float64) for s0 in range(0, len(rgb_t), 512)]
    return {
        "logits_blind": np.concatenate(lb_l, axis=0),
        "psnr": psnr_vec,
    }


def calibrate_heterog_occlusion_on_dev_cal(
    reader_r001: nn.Module,
    cal_pool: Dict[str, np.ndarray],
    target_acc_pct: float,
    seed_cal: int,
) -> Tuple[float, float, float]:
    x_clean = torch.from_numpy(cal_pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
    y_ca = cal_pool["slot_digit"]
    best = (1e9, 0.09, 0.75, 0.0)
    for gmix in (0.65, 0.75, 0.85, 0.92):
        for bhw in np.linspace(0.05, 0.28, 24):
            bhw_f = round(float(bhw), 3)
            xd = degrade_crop_heterogeneous_stroke_occlusion(x_clean, bhw_f, gmix, seed_cal)
            with torch.inference_mode():
                lg = torch.cat([reader_r001(xb, False) for xb in xd.split(512)], dim=0).numpy()
            acc = 100.0 * float(np.mean(lg.argmax(axis=1) == y_ca))
            diff = abs(acc - target_acc_pct)
            if diff < best[0]:
                best = (diff, bhw_f, gmix, acc)
    assert best[0] <= 1.0, f"Preregistration |Delta Acc_cal| <= 1.0 pp violated: {best[0]:.2f} pp"
    return best[1], best[2], best[3]


# ---------------------------------------------------------------------------
# 3. Encoders (`D3b_PartnerBlind16` Physically Blinded to Runner-Up!) & `AURC_[0.4, 1.0]`
# ---------------------------------------------------------------------------
def encode_partner_blind_split16(
    top1_k: np.ndarray,
    margin_12: np.ndarray,
    dl: float,
    split6_map: Dict[int, int],
) -> np.ndarray:
    """CODE-LEVEL PHYSICAL ISOLATION: Receives ONLY `(top1_k, margin_12)` — CANNOT inspect `J` or `q[:, d!=K]`!"""
    out = top1_k.copy().astype(np.int32)
    for n in range(len(top1_k)):
        k = int(top1_k[n])
        if float(margin_12[n]) < dl and k in split6_map:
            out[n] = split6_map[k]
    return out


def encode_unordered_pair16(
    top1_k: np.ndarray,
    runnerup_j: np.ndarray,
    margin_12: np.ndarray,
    dl: float,
    pair6_unord_map: Dict[Tuple[int, int], int],
) -> np.ndarray:
    out = top1_k.copy().astype(np.int32)
    for n in range(len(top1_k)):
        pr = (min(int(top1_k[n]), int(runnerup_j[n])), max(int(top1_k[n]), int(runnerup_j[n])))
        if float(margin_12[n]) < dl and pr in pair6_unord_map:
            out[n] = pair6_unord_map[pr]
    return out


def encode_ordered_partner16(
    top1_k: np.ndarray,
    runnerup_j: np.ndarray,
    margin_12: np.ndarray,
    dl: float,
    pair6_ord_map: Dict[Tuple[int, int], int],
) -> np.ndarray:
    out = top1_k.copy().astype(np.int32)
    for n in range(len(top1_k)):
        pr = (int(top1_k[n]), int(runnerup_j[n]))
        if float(margin_12[n]) < dl and pr in pair6_ord_map:
            out[n] = pair6_ord_map[pr]
    return out


def encode_q2o_ordered100(
    top1_k: np.ndarray,
    runnerup_j: np.ndarray,
    margin_12: np.ndarray,
    dl: float,
    p2r_90: Dict[Tuple[int, int], int],
) -> np.ndarray:
    out = top1_k.copy().astype(np.int32)
    for n in range(len(top1_k)):
        if float(margin_12[n]) < dl:
            out[n] = 10 + p2r_90[(int(top1_k[n]), int(runnerup_j[n]))]
    return out


def encode_q8_ordered190_from_kj(
    top1_k: np.ndarray,
    runnerup_j: np.ndarray,
    margin_12: np.ndarray,
    p2r_90: Dict[Tuple[int, int], int],
    d_hi: float,
    d_mid: float,
) -> np.ndarray:
    out = np.zeros(len(top1_k), dtype=np.int32)
    for n in range(len(top1_k)):
        k, j, mg = int(top1_k[n]), int(runnerup_j[n]), float(margin_12[n])
        if mg >= d_hi:
            out[n] = k
        elif mg >= d_mid:
            out[n] = 10 + p2r_90[(k, j)]
        else:
            out[n] = 100 + p2r_90[(k, j)]
    return out


def compute_aurc_and_eaurc_pct(
    errors_01: np.ndarray,
    scores: np.ndarray,
    c_min: float = 0.4,
    c_max: float = 1.0,
    n_grid: int = 61,
) -> Tuple[float, float, np.ndarray]:
    """Deterministic slot-index tie-breaking equivalent bit-for-bit to `np.lexsort((np.arange(N), scores))[::-1]`.
    Returns `(aurc_pct, excess_eaurc_pct, risk_curve_pct)`.
    """
    N = len(errors_01)
    # Stable mergesort on reversed array breaks equal-score ties by LARGER original index,
    # matching `np.lexsort((np.arange(N), scores))[::-1]` identically while ~3.5x faster for 10,000-draw bootstrap!
    order_desc = (N - 1) - np.argsort(-scores[::-1], kind="mergesort")
    err_sorted = errors_01[order_desc].astype(np.float64)
    err_oracle = np.sort(errors_01.astype(np.float64))

    covs = np.linspace(c_min, c_max, n_grid)
    cum_err = np.cumsum(err_sorted)
    cum_ora = np.cumsum(err_oracle)
    ks = np.maximum(np.round(covs * N).astype(np.int32), 1)
    ks_f = ks.astype(np.float64)
    risks = 100.0 * cum_err[ks - 1] / ks_f
    oracles = 100.0 * cum_ora[ks - 1] / ks_f
    # Exact uniform-grid trapezoidal rule on `n_grid` equally spaced points over `[c_min, c_max]`
    denom = float(n_grid - 1)
    aurc = float((0.5 * (risks[0] + risks[-1]) + np.sum(risks[1:-1])) / denom)
    diff_ro = risks - oracles
    eaurc = float((0.5 * (diff_ro[0] + diff_ro[-1]) + np.sum(diff_ro[1:-1])) / denom)
    return aurc, eaurc, risks


_BOOT_IDX_CACHE: Dict[Tuple[int, int, int, int], List[np.ndarray]] = {}


def _get_cached_plate_boot_indices(
    plate_offsets: np.ndarray,
    subset_mask: np.ndarray | None,
    n_boot: int,
    seed: int,
) -> List[np.ndarray]:
    key = (id(plate_offsets), 0 if subset_mask is None else id(subset_mask), n_boot, seed)
    cached = _BOOT_IDX_CACHE.get(key)
    if cached is not None:
        return cached
    n_plates = len(plate_offsets) - 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_plates, size=(n_boot, n_plates))
    plate_slices = []
    for m in range(n_plates):
        sl = np.arange(int(plate_offsets[m]), int(plate_offsets[m + 1]), dtype=np.int32)
        if subset_mask is not None:
            sl = sl[subset_mask[sl]]
        plate_slices.append(sl)
    idx_list = [
        np.concatenate([plate_slices[m] for m in draws[b] if len(plate_slices[m]) > 0])
        for b in range(n_boot)
    ]
    _BOOT_IDX_CACHE[key] = idx_list
    return idx_list


def plate_cluster_aurc_boot_ci(
    errors_01: np.ndarray,
    scores: np.ndarray,
    plate_idx: np.ndarray,
    plate_offsets: np.ndarray,
    subset_mask: np.ndarray | None,
    n_boot: int = 10000,
    seed: int = SEED_BOOT,
) -> Tuple[float, float, float, float, float, float]:
    """Plate-clustered bootstrap CIs for `(AURC_[0.4, 1.0], eAURC_[0.4, 1.0])`."""
    del plate_idx
    if subset_mask is not None:
        e_base = errors_01[subset_mask]
        s_base = scores[subset_mask]
    else:
        e_base, s_base = errors_01, scores
    aurc_pt, eaurc_pt, _ = compute_aurc_and_eaurc_pct(e_base, s_base)

    idx_list = _get_cached_plate_boot_indices(plate_offsets, subset_mask, n_boot, seed)
    aurc_b = np.zeros(n_boot, dtype=np.float64)
    eaurc_b = np.zeros(n_boot, dtype=np.float64)
    for b, idx_b in enumerate(idx_list):
        ab, eab, _ = compute_aurc_and_eaurc_pct(errors_01[idx_b], scores[idx_b])
        aurc_b[b] = ab
        eaurc_b[b] = eab

    a_lo, a_hi = np.quantile(aurc_b, [0.025, 0.975])
    ea_lo, ea_hi = np.quantile(eaurc_b, [0.025, 0.975])
    return aurc_pt, float(a_lo), float(a_hi), eaurc_pt, float(ea_lo), float(ea_hi)


def plate_cluster_paired_aurc_diff_ci(
    errors_a: np.ndarray,
    scores_a: np.ndarray,
    errors_b: np.ndarray,
    scores_b: np.ndarray,
    plate_offsets: np.ndarray,
    subset_mask: np.ndarray | None,
    n_boot: int = 10000,
    seed: int = SEED_BOOT,
) -> Dict[str, object]:
    if subset_mask is not None:
        ea0, sa0, eb0, sb0 = errors_a[subset_mask], scores_a[subset_mask], errors_b[subset_mask], scores_b[subset_mask]
    else:
        ea0, sa0, eb0, sb0 = errors_a, scores_a, errors_b, scores_b
    a_pt_a, ea_pt_a, _ = compute_aurc_and_eaurc_pct(ea0, sa0)
    a_pt_b, ea_pt_b, _ = compute_aurc_and_eaurc_pct(eb0, sb0)

    idx_list = _get_cached_plate_boot_indices(plate_offsets, subset_mask, n_boot, seed)
    da = np.zeros(n_boot, dtype=np.float64)
    dea = np.zeros(n_boot, dtype=np.float64)
    for b, idx_b in enumerate(idx_list):
        aa, eaa, _ = compute_aurc_and_eaurc_pct(errors_a[idx_b], scores_a[idx_b])
        ab, eab, _ = compute_aurc_and_eaurc_pct(errors_b[idx_b], scores_b[idx_b])
        da[b] = aa - ab
        dea[b] = eaa - eab

    return {
        "delta_aurc_0p4_1p0_pp": a_pt_a - a_pt_b,
        "delta_aurc_ci95": [float(np.quantile(da, 0.025)), float(np.quantile(da, 0.975))],
        "delta_eaurc_0p4_1p0_pp": ea_pt_a - ea_pt_b,
        "delta_eaurc_ci95": [float(np.quantile(dea, 0.025)), float(np.quantile(dea, 0.975))],
    }


def binary_calibration_stats(conf: np.ndarray, correct_01: np.ndarray) -> Tuple[float, float]:
    """10-bin binary confidence ECE (%) and Brier score on `[0, 1]`."""
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf >= b0) & (conf <= b1 if b1 == 1.0 else conf < b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(correct_01[m])) - float(np.mean(conf[m])))
    brier = float(np.mean((conf - correct_01) ** 2))
    return 100.0 * ece, brier


def main() -> None:
    t0 = time.time()
    fw_start = r022_exp2.verify_holdout_firewall()
    assert r020_exp2.sha256_file(R001_CKPT) == EXPECTED_R001_CKPT_SHA256

    out_dir = ROUND_DIR / "exp2_partner_decision_value_and_fixed_pixel_aurc" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PHASE A (`dev_train` + `dev_cal` ONLY — `0` `dev_eval` bytes loaded!)
    # =========================================================================
    train_pool = r020_exp2.load_dev_pool("dev_train")
    cal_pool = r020_exp2.load_dev_pool("dev_cal")

    ckpt = torch.load(R001_CKPT, map_location="cpu", weights_only=True)
    nets_r001 = (
        r001_bb.Reader().eval().requires_grad_(False),
        r001_bb.Encoder().eval().requires_grad_(False),
        r001_bb.Decoder().eval().requires_grad_(False),
        r001_bb.Score().eval().requires_grad_(False),
    )
    for m, w in zip(nets_r001, ckpt["models"], strict=True):
        m.load_state_dict(w)
    reader_r001 = nets_r001[0]

    print("[R023-EXP2 Phase A] Training 2 decoupled pixel readers on dev_train: Reader_Blind_Eval & Reader_OCR_Scorer...", flush=True)
    reader_blind_eval = r020_exp2.train_blind_reader(train_pool["slot_rgb_std"], train_pool["slot_digit"])
    reader_ocr_scorer = train_ocr_scorer_reader(train_pool["slot_rgb_std"], train_pool["slot_digit"])

    # Runtime physical-isolation counter verifying `Reader_Blind_Eval` has ZERO forward calls before Phase B Part B!
    blind_eval_call_counter = {"calls": 0}
    reader_blind_eval.register_forward_pre_hook(lambda *_args: blind_eval_call_counter.__setitem__("calls", blind_eval_call_counter["calls"] + 1))

    y_tr = train_pool["slot_digit"]
    y_ca = cal_pool["slot_digit"]
    n_plates_tr = len(train_pool["plate_lens"])
    pi_tr_frozen = (np.bincount(y_tr, minlength=10).astype(np.float64) + 1.0) / (len(y_tr) + 10.0)

    # Calibrate `Reader_OCR_Scorer` temperature strictly on clean `dev_cal` (`0` touch of `reader_blind_eval`!)
    with torch.inference_mode():
        x_ca_clean = torch.from_numpy(cal_pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
        ocr_ca_logits = torch.cat([reader_ocr_scorer(xb) for xb in x_ca_clean.split(512)], dim=0).numpy().astype(np.float64)
        x_tr_clean = torch.from_numpy(train_pool["slot_rgb_std"]).permute(0, 3, 1, 2).float() / 255.0
        z_tr_clean = np.concatenate([nets_r001[1](xb).numpy().astype(np.float64) for xb in x_tr_clean.split(512)], axis=0)
        z_tr_clean *= 4.0 / np.linalg.norm(z_tr_clean, axis=1, keepdims=True)
        clean_r001_logits_tr = np.concatenate([reader_r001(xb, False).numpy().astype(np.float64) for xb in x_tr_clean.split(512)], axis=0)
    q_clean_r001_tr = softmax(clean_r001_logits_tr, axis=1)
    t_ocr_cal = r022_exp2.fit_temperature_scalar(ocr_ca_logits, y_ca)

    # Step 1: Calibrate `REG2_HeterogLocalStrokeOcc` on `dev_cal` to match `REG1_HomogHorizBlur`'s `dev_cal` accuracy!
    tx_reg1_tr = extract_aniso_comm_obs(nets_r001, train_pool, BETA_TX_FROZEN, "horiz", 0.0, 0, False)
    tx_reg1_ca = extract_aniso_comm_obs(nets_r001, cal_pool, BETA_TX_FROZEN, "horiz", 0.0, 0, True)
    acc_reg1_ca = 100.0 * float(np.mean(tx_reg1_ca["logits_r001"].argmax(1) == y_ca))

    bar_hw_cal, glare_mix_cal, acc_reg2_ca = calibrate_heterog_occlusion_on_dev_cal(
        reader_r001, cal_pool, acc_reg1_ca, SEED_OCC_BASE + 1
    )
    tx_reg2_tr = extract_heterog_occ_comm_obs(nets_r001, train_pool, bar_hw_cal, glare_mix_cal, SEED_OCC_BASE + 0, False)
    tx_reg2_ca = extract_heterog_occ_comm_obs(nets_r001, cal_pool, bar_hw_cal, glare_mix_cal, SEED_OCC_BASE + 1, True)
    print(
        f"[R023-EXP2 Phase A Source Regimes Calibrated on dev_cal] "
        f"REG1_Homog={acc_reg1_ca:.2f}% | REG2_HeterogOcc(hw={bar_hw_cal}, mix={glare_mix_cal})={acc_reg2_ca:.2f}%",
        flush=True,
    )

    # Step 2: Genuine 5-Fold Plate-Grouped Cross-Fitting on `dev_train` (`0` held-out validation-fold label access!)
    rng_kf = np.random.default_rng(SEED_MAIN)
    plate_folds_tr = list(np.array_split(rng_kf.permutation(n_plates_tr), 5))
    fold_slot_indices: List[np.ndarray] = []
    nat_priors_tr_oof = np.zeros((len(y_tr), 10), dtype=np.float64)
    for val_plates in plate_folds_tr:
        tr_p_mask = np.ones(n_plates_tr, dtype=bool)
        tr_p_mask[val_plates] = False
        tr_sub = r022_exp2.subset_pool_by_plates(train_pool, np.where(tr_p_mask)[0])
        val_sub = r022_exp2.subset_pool_by_plates(train_pool, val_plates)
        s_val = val_sub["slot_indices_in_parent"]
        fold_slot_indices.append(s_val)
        gram_f = r020_exp2.HousePlateSequenceGrammar(tr_sub)
        # ZERO validation-fold ground-truth labels: neighbors provide ONLY unlabeled `Reader_R001` posteriors!
        nat_priors_tr_oof[s_val] = gram_f.extrinsic_priors(val_sub, q_clean_r001_tr[s_val])

    grammar = r020_exp2.HousePlateSequenceGrammar(train_pool)
    score_nat10 = r020_exp2.train_score_nat10(z_tr_clean, y_tr, nat_priors_tr_oof)

    def select_label_free_candidates(q_mat: np.ndarray) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[int]]:
        """Selects Top-6 unordered pairs (`P2u`), Top-6 ordered pairs (`P2o`), and Top-6 partner-blind
        Top-1 classes (`D3b`) STRICTLY from unlabeled source posterior confusion mass (`0` `y_tr` label access!).
        """
        od = np.argsort(q_mat, axis=1)
        c1, c2 = od[:, -1], od[:, -2]
        uw: Dict[Tuple[int, int], float] = {}
        ow: Dict[Tuple[int, int], float] = {}
        ce = np.zeros(10, dtype=np.float64)
        for n in range(len(q_mat)):
            k1, j2 = int(c1[n]), int(c2[n])
            p1, p2 = float(q_mat[n, k1]), float(q_mat[n, j2])
            mg = p1 - p2
            # Partner-blind uncertainty uses ONLY Top-1 mass `p1 * (1 - p1)` (`0` runner-up `j2` or `p2` dependence!)
            ce[k1] += p1 * (1.0 - p1)
            w_pair = (1.0 + float(mg < AMBIG_MARGIN_FIXED)) * (1.0 - mg) * p1 * p2
            pu = (min(k1, j2), max(k1, j2))
            po = (k1, j2)
            uw[pu] = uw.get(pu, 0.0) + w_pair
            ow[po] = ow.get(po, 0.0) + w_pair
        u6 = [k for k, _ in sorted(uw.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
        o6 = [k for k, _ in sorted(ow.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
        s6 = [int(c) for c in np.argsort(-ce)[:6]]
        return u6, o6, s6

    def build_label_free_oof_encoding_inputs(reg_label: str, logits_tr: np.ndarray, t_src_ca: float) -> Dict[str, object]:
        """100% ZERO `y_tr` TRAINING-LABEL DEPENDENCE (neither direct nor indirect via fold temperatures!):
        Uses ONLY unlabeled `logits_tr` and disjoint `dev_cal` temperature `t_src_ca` (`0` `y_tr` argument!).
        """
        q_tr_caltemp = softmax(logits_tr / t_src_ca, axis=1)
        pairs6_u, pairs6_o, split6_s = select_label_free_candidates(q_tr_caltemp)
        rng_rp = np.random.default_rng(SEED_RAND_PARTNER + (1 if "REG1" in reg_label else 2))
        j_rand_oof = np.zeros(len(logits_tr), dtype=np.int32)
        fold_cand_diag = []

        for fi, val_plates in enumerate(plate_folds_tr):
            tr_p_mask = np.ones(n_plates_tr, dtype=bool)
            tr_p_mask[val_plates] = False
            s_tr = r022_exp2.subset_pool_by_plates(train_pool, np.where(tr_p_mask)[0])["slot_indices_in_parent"]
            s_val = fold_slot_indices[fi]
            qf_tr = q_tr_caltemp[s_tr]
            qf_val = q_tr_caltemp[s_val]

            u6_f, o6_f, s6_f = select_label_free_candidates(qf_tr)
            od_tr = np.argsort(qf_tr, axis=1)
            od_val = np.argsort(qf_val, axis=1)
            k_f_tr, j_f_tr = od_tr[:, -1].astype(np.int32), od_tr[:, -2].astype(np.int32)
            k_f_val = od_val[:, -1].astype(np.int32)
            mg_f_tr = r022_exp2.posterior_top2_margin(qf_tr)
            mg_f_val = r022_exp2.posterior_top2_margin(qf_val)
            q33_f, q66_f = np.quantile(mg_f_tr, [1.0 / 3.0, 2.0 / 3.0])
            tier_f_tr = np.digitize(mg_f_tr, [q33_f, q66_f])
            tier_f_val = np.digitize(mg_f_val, [q33_f, q66_f])
            for kv in range(10):
                for tv in range(3):
                    pool_j = j_f_tr[(k_f_tr == kv) & (tier_f_tr == tv)]
                    if len(pool_j) == 0:
                        pool_j = np.array([d for d in range(10) if d != kv], dtype=np.int32)
                    m_v = (k_f_val == kv) & (tier_f_val == tv)
                    if np.any(m_v):
                        j_rand_oof[s_val[m_v]] = pool_j[rng_rp.integers(0, len(pool_j), size=int(np.sum(m_v)))]
            fold_cand_diag.append((u6_f, o6_f, s6_f, float(q33_f), float(q66_f)))

        return {
            "q_oof": q_tr_caltemp,
            "pairs6_u": pairs6_u,
            "pairs6_o": pairs6_o,
            "split6_s": split6_s,
            "j_rand_oof": j_rand_oof,
            "rng_rp": rng_rp,
            "fold_cand_diag": fold_cand_diag,
        }

    def build_regime_oof_state(reg_label: str, tx_tr_d: Dict[str, np.ndarray], tx_ca_d: Dict[str, np.ndarray]) -> Dict[str, object]:
        t_src_ca = r022_exp2.fit_temperature_scalar(tx_ca_d["logits_r001"], y_ca)
        q_ca = softmax(tx_ca_d["logits_r001"] / t_src_ca, axis=1)

        lf_state = build_label_free_oof_encoding_inputs(reg_label, tx_tr_d["logits_r001"], t_src_ca)
        # Re-run `build_label_free_oof_encoding_inputs` and assert 100% deterministic zero-`y_tr` invariance!
        lf_check = build_label_free_oof_encoding_inputs(reg_label, tx_tr_d["logits_r001"], t_src_ca)
        assert np.array_equal(lf_state["j_rand_oof"], lf_check["j_rand_oof"])  # type: ignore[arg-type]
        assert lf_state["fold_cand_diag"] == lf_check["fold_cand_diag"]

        q_oof: np.ndarray = lf_state["q_oof"]  # type: ignore[assignment]
        pairs6_u = lf_state["pairs6_u"]
        pairs6_o = lf_state["pairs6_o"]
        split6_s = lf_state["split6_s"]
        j_rand_oof: np.ndarray = lf_state["j_rand_oof"]  # type: ignore[assignment]
        rng_rp = lf_state["rng_rp"]  # type: ignore[assignment]
        fold_cand_diag = lf_state["fold_cand_diag"]  # type: ignore[assignment]

        f_recs = []
        for fi, s_val in enumerate(fold_slot_indices):
            u6_f, o6_f, s6_f, q33_f, q66_f = fold_cand_diag[fi]
            f_recs.append({
                "fold": fi,
                "t_src_cal_disjoint": t_src_ca,
                "oof_top1_pct": 100.0 * float(np.mean(q_oof[s_val].argmax(1) == y_tr[s_val])),
                "fold_tertile_cutoffs": [q33_f, q66_f],
                "fold_label_free_P2u_top6": [list(x) for x in u6_f],
                "fold_label_free_P2o_top6": [list(x) for x in o6_f],
                "fold_label_free_D3b_top6": s6_f,
            })

        mg_oof = r022_exp2.posterior_top2_margin(q_oof)
        mg_ca = r022_exp2.posterior_top2_margin(q_ca)
        od_oof = np.argsort(q_oof, axis=1)
        od_ca = np.argsort(q_ca, axis=1)
        k_oof, j_oof = od_oof[:, -1].astype(np.int32), od_oof[:, -2].astype(np.int32)
        k_ca, j_ca = od_ca[:, -1].astype(np.int32), od_ca[:, -2].astype(np.int32)

        # Fit `dev_train` `(K, margin_tertile)` conditional runner-up pools for `dev_cal` & `dev_eval` (`0` `y_tr` labels!)
        q33_mg, q66_mg = np.quantile(mg_oof, [1.0 / 3.0, 2.0 / 3.0])
        tier_tr_ct = np.digitize(mg_oof, [q33_mg, q66_mg])
        tier_ca = np.digitize(mg_ca, [q33_mg, q66_mg])

        full_rand_pools: Dict[Tuple[int, int], np.ndarray] = {}
        j_rand_ca = np.zeros_like(j_ca)
        for kv in range(10):
            for tv in range(3):
                pool_j = j_oof[(k_oof == kv) & (tier_tr_ct == tv)]
                if len(pool_j) == 0:
                    pool_j = np.array([d for d in range(10) if d != kv], dtype=np.int32)
                full_rand_pools[(kv, tv)] = pool_j
                m_c = (k_ca == kv) & (tier_ca == tv)
                if np.any(m_c):
                    j_rand_ca[m_c] = pool_j[rng_rp.integers(0, len(pool_j), size=int(np.sum(m_c)))]

        # Empirical OOF `H(J | K)` in bits & Top-2 recall on `dev_train`
        h_jk_oof = 0.0
        for kv in range(10):
            mk = k_oof == kv
            pk = float(np.mean(mk))
            if pk > 0:
                cnt_j = np.bincount(j_oof[mk], minlength=10).astype(np.float64)
                pj = cnt_j / cnt_j.sum()
                pj = pj[pj > 0]
                h_jk_oof += pk * float(-np.sum(pj * np.log2(pj)))

        return {
            "reg_label": reg_label,
            "q_oof": q_oof,
            "q_ca": q_ca,
            "t_src_ca": t_src_ca,
            "k_oof": k_oof,
            "j_oof": j_oof,
            "j_rand_oof": j_rand_oof,
            "mg_oof": mg_oof,
            "k_ca": k_ca,
            "j_ca": j_ca,
            "j_rand_ca": j_rand_ca,
            "mg_ca": mg_ca,
            "ambig_ca": mg_ca < AMBIG_MARGIN_FIXED,
            "mg_tertiles": (float(q33_mg), float(q66_mg)),
            "full_rand_pools": full_rand_pools,
            "pairs6_u": pairs6_u,
            "pairs6_o": pairs6_o,
            "split6_s": split6_s,
            "oof_H_J_given_K_bits": h_jk_oof,
            "oof_top1_pct": 100.0 * float(np.mean(k_oof == y_tr)),
            "oof_top2_recall_pct": 100.0 * float(np.mean((k_oof == y_tr) | (j_oof == y_tr))),
            "oof_runnerup_hit_given_top1_wrong_pct": 100.0 * float(np.mean(j_oof[k_oof != y_tr] == y_tr[k_oof != y_tr])),
            "fold_receipts": f_recs,
        }

    st_reg1 = build_regime_oof_state("REG1_HomogHorizBlur", tx_reg1_tr, tx_reg1_ca)
    st_reg2 = build_regime_oof_state("REG2_HeterogLocalStrokeOcc", tx_reg2_tr, tx_reg2_ca)

    (out_dir / "oof_fold_receipts.json").write_text(
        json.dumps({
            "round": "R023",
            "experiment_id": "R023-EXP2",
            "n_dev_train_plates": int(n_plates_tr),
            "n_dev_train_slots": int(len(y_tr)),
            "REG1_HomogHorizBlur": {k: st_reg1[k] for k in ("oof_top1_pct", "oof_top2_recall_pct", "oof_runnerup_hit_given_top1_wrong_pct", "oof_H_J_given_K_bits", "pairs6_u", "pairs6_o", "split6_s", "fold_receipts")},
            "REG2_HeterogLocalStrokeOcc": {k: st_reg2[k] for k in ("oof_top1_pct", "oof_top2_recall_pct", "oof_runnerup_hit_given_top1_wrong_pct", "oof_H_J_given_K_bits", "pairs6_u", "pairs6_o", "split6_s", "fold_receipts")},
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[R023-EXP2 OOF Partner Entropy] REG1 H(J|K)={st_reg1['oof_H_J_given_K_bits']:.3f}b | "
        f"REG2 H(J|K)={st_reg2['oof_H_J_given_K_bits']:.3f}b",
        flush=True,
    )

    # Step 3: Calibrate Receiver `WZ` Regimes (`WZ0, WZ1_WeakOrtho, WZ2_MatchedOrtho`) STRICTLY on `dev_cal`!
    beta_wz1, acc_ca_wz1, _ = r022_exp2.calibrate_wz_degradation_on_dev_cal(reader_r001, cal_pool, "ortho_vert", 55.0, 0.085, SEED_WZ_BASE + 11)
    beta_wz2, acc_ca_wz2, _ = r022_exp2.calibrate_wz_degradation_on_dev_cal(reader_r001, cal_pool, "ortho_vert", 72.1, 0.055, SEED_WZ_BASE + 21)
    wz_cfgs = [
        ("WZ0_None", None, 0.0, 0.0, 0),
        ("WZ1_WeakOrthoVert", "ortho_vert", beta_wz1, 0.085, 10),
        ("WZ2_MatchedOrthoVert", "ortho_vert", beta_wz2, 0.055, 20),
    ]
    z_mean_sph = z_tr_clean.mean(axis=0) * (4.0 / np.linalg.norm(z_tr_clean.mean(axis=0)))
    wz_cal_obs: Dict[str, Dict[str, object]] = {}

    def deblur_wz_lat(z_d: np.ndarray, jt_wz: np.ndarray, tr_m: np.ndarray) -> np.ndarray:
        zd = z_tr_clean.mean(axis=0)[None, :] + (
            np.linalg.solve(jt_wz[16:, 16:] + 1e-4 * np.eye(16), (z_d - tr_m[None, :]).T).T @ jt_wz[:16, 16:].T
        )
        return zd * (4.0 / np.maximum(np.linalg.norm(zd, axis=1, keepdims=True), 1e-8))

    for wz_name, orient, b_wz, spix, s_off in wz_cfgs:
        if orient is None:
            wz_cal_obs[wz_name] = {
                "ell_tr": np.zeros((len(y_tr), 10), dtype=np.float64),
                "ell_ca": np.zeros((len(y_ca), 10), dtype=np.float64),
                "z_rx_ca": np.tile(z_mean_sph, (len(y_ca), 1)),
            }
        else:
            obs_tr = extract_aniso_comm_obs(nets_r001, train_pool, b_wz, orient, spix, SEED_WZ_BASE + s_off + 0, False)
            obs_ca = extract_aniso_comm_obs(nets_r001, cal_pool, b_wz, orient, spix, SEED_WZ_BASE + s_off + 1, False)
            jt_wz = np.cov(np.column_stack([z_tr_clean, obs_tr["z_deg"]]).T)
            tr_m = obs_tr["z_deg"].mean(axis=0)
            ell_ca, t_z, eta_z, oof_tz = r022_exp2.fit_prior_corrected_wz_calibrator(
                obs_tr["logits_r001"], y_tr, plate_folds_tr, train_pool, pi_tr_frozen, obs_ca["logits_r001"], y_ca
            )
            ell_tr = r022_exp2.apply_prior_corrected_wz_loglik(obs_tr["logits_r001"], t_z, eta_z, pi_tr_frozen)
            wz_cal_obs[wz_name] = {
                "ell_tr": ell_tr,
                "ell_ca": ell_ca,
                "z_rx_ca": deblur_wz_lat(obs_ca["z_deg"], jt_wz, tr_m),
                "jt_wz": jt_wz,
                "tr_deg_mean": tr_m,
                "beta_wz": b_wz,
                "sigma_pix": spix,
                "t_z": t_z,
                "eta_z": eta_z,
                "oof_mean_t_z": oof_tz,
            }

    # Step 4: Static Codebooks, Channel Realizations on `dev_cal`, and `WZ0`-Blind Frozen TX Lock per Source Regime!
    _, cb16_84 = r021_codes.build_ext_hamming_8_4_all16()
    cb10_84 = cb16_84[:10]
    b_nr256, cb_nr256 = r021_codes.build_nordstrom_robinson_16_256()
    cb10_nr16 = r022_exp2.select_10_maxmin_codewords_from_nr256(b_nr256)
    cb100_nr16 = cb_nr256[:100]
    cb190_nr16 = cb_nr256[:190]
    _, p2r_90 = r022_exp2.build_ordered_pair_lookup()

    ch_ca_by_name = {
        "C0_AWGN": r020_exp2.simulate_channel(len(y_ca), False, SEED_MAIN + 101),
        "C1_Fading_BurstErasure": r020_exp2.simulate_channel(len(y_ca), True, SEED_MAIN + 201),
    }
    E_PROT_GRID = (6.5, 8.0, 9.5)
    DELTA_GRID = (0.15, 0.25, 0.35, 0.45)
    A_GRID = (0.65, 1.00, 1.35)
    CWZ_GRID_ACTIVE = (0.45, 0.80, 1.15, 1.50)
    TPOST_GRID = (0.80, 1.00, 1.25)

    def make_d2c_unit(q: np.ndarray, sharp: float = 1.65) -> np.ndarray:
        w = np.power(np.clip(q, 1e-9, 1.0), sharp)
        w /= w.sum(axis=1, keepdims=True)
        v = w @ cb10_84
        nrm = np.linalg.norm(v, axis=1, keepdims=True)
        return np.where(nrm >= 1e-4, v / np.maximum(nrm, 1e-8), cb10_84[q.argmax(axis=1)])

    def fit_vis_caches_on_cal(tx_tr_d: Dict[str, np.ndarray], tx_ca_d: Dict[str, np.ndarray]) -> Tuple[Dict[str, Dict[str, object]], Dict[Tuple[str, float], Dict[str, object]], np.ndarray]:
        jt16 = np.cov(np.column_stack([z_tr_clean, tx_tr_d["z_deg"]]).T)

        def _mmse16(y16: np.ndarray, h16: np.ndarray, sig: np.ndarray) -> np.ndarray:
            res = y16 - h16 * tx_tr_d["z_deg"].mean(0)[None, :]
            reg = h16[:, :, None] * ((jt16[16:, 16:] + 1e-5 * np.eye(16))[None, :, :] * h16[:, None, :]) + (sig[:, None, None] ** 2) * np.eye(16)[None, :, :]
            sol = np.linalg.solve(reg, res[:, :, None]).squeeze(-1)
            zh = z_tr_clean.mean(0)[None, :] + np.einsum("ij,nj->ni", jt16[:16, 16:], h16 * sol)
            return zh * (4.0 / np.maximum(np.linalg.norm(zh, axis=1, keepdims=True), 1e-8))

        v16_d: Dict[str, Dict[str, object]] = {}
        v8_d: Dict[Tuple[str, float], Dict[str, object]] = {}
        ctx0_ca = grammar.extrinsic_priors(cal_pool, None)

        for cn, ch_ca in ch_ca_by_name.items():
            y16_ca = ch_ca["H"] * tx_ca_d["z_deg"] + ch_ca["noise"]
            zm16_ca = _mmse16(y16_ca, ch_ca["H"], ch_ca["sigma"])
            se16_ca = np.clip(1.0 / np.sqrt(np.maximum(ch_ca["snr_eff"], 0.16)), 0.35, 1.55)
            zu16_ca = r022_exp2.sample_diffusion_10class_vec_gamma(score_nat10, zm16_ca, se16_ca, np.zeros((len(y_ca), 10)), np.zeros(len(y_ca)))
            em16 = eval_latents_r001_only(zm16_ca, nets_r001)
            eu16 = eval_latents_r001_only(zu16_ca, nets_r001)
            cp16 = r020_exp2.fit_visual_and_csimap_calibrators(em16["logits_r001"], eu16["logits_r001"], np.log(np.clip(ctx0_ca, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca)
            v16_d[cn] = {
                "zm_ca": zm16_ca, "sige_ca": se16_ca, "evm_ca": em16, "evu_ca": eu16, "cpar": cp16,
                "vis_raw_ca": r020_exp2.apply_rx4_raw_logits(em16["logits_r001"], eu16["logits_r001"], None, ch_ca["snr_eff"], cp16),
            }
            for ep in E_PROT_GRID:
                ev_rem = 16.0 - ep
                c_tr = tx_tr_d["z_deg"].mean(0)
                _, evs = np.linalg.eigh(np.cov(tx_tr_d["z_deg"].T))
                ax = evs[:, ::-1][:, :8]
                pr_tr = (tx_tr_d["z_deg"] - c_tr) @ ax
                u_tr = pr_tr * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_tr, axis=1, keepdims=True), 1e-8))
                jt8 = np.cov(np.column_stack([z_tr_clean, u_tr]).T)
                p8 = {"center": c_tr, "clean_center": z_tr_clean.mean(0), "axes": ax, "u_mean": u_tr.mean(0), "cross": jt8[:16, 16:], "u_cov": jt8[16:, 16:] + 1e-5 * np.eye(8)}

                pr_ca = (tx_ca_d["z_deg"] - c_tr) @ ax
                u8_ca = pr_ca * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_ca, axis=1, keepdims=True), 1e-8))
                yv8_ca = ch_ca["H"][:, VIS_COORDS_8] * u8_ca + ch_ca["noise"][:, VIS_COORDS_8]
                res8 = yv8_ca - ch_ca["H"][:, VIS_COORDS_8] * p8["u_mean"][None, :]
                reg8 = ch_ca["H"][:, VIS_COORDS_8][:, :, None] * (p8["u_cov"][None, :, :] * ch_ca["H"][:, VIS_COORDS_8][:, None, :]) + (ch_ca["sigma"][:, None, None] ** 2) * np.eye(8)[None, :, :]
                sol8 = np.linalg.solve(reg8, res8[:, :, None]).squeeze(-1)
                zm8_ca = p8["clean_center"][None, :] + np.einsum("ij,nj->ni", p8["cross"], ch_ca["H"][:, VIS_COORDS_8] * sol8)
                zm8_ca *= 4.0 / np.maximum(np.linalg.norm(zm8_ca, axis=1, keepdims=True), 1e-8)

                snrv_ca = np.mean((ch_ca["H"][:, VIS_COORDS_8] / ch_ca["sigma"][:, None]) ** 2, axis=1)
                se8_ca = np.clip(1.0 / np.sqrt(np.maximum(snrv_ca * 0.5, 0.16)), 0.35, 1.55)
                zu8_ca = r022_exp2.sample_diffusion_10class_vec_gamma(score_nat10, zm8_ca, se8_ca, np.zeros((len(y_ca), 10)), np.zeros(len(y_ca)))
                em8 = eval_latents_r001_only(zm8_ca, nets_r001)
                eu8 = eval_latents_r001_only(zu8_ca, nets_r001)
                cp8 = r020_exp2.fit_visual_and_csimap_calibrators(em8["logits_r001"], eu8["logits_r001"], np.log(np.clip(ctx0_ca, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca)
                v8_d[(cn, ep)] = {
                    "p8": p8, "u8_ca": u8_ca, "zm8_ca": zm8_ca, "sige8_ca": se8_ca, "evm_ca": em8, "evu_ca": eu8, "cpar": cp8,
                    "vis_raw_ca": r020_exp2.apply_rx4_raw_logits(em8["logits_r001"], eu8["logits_r001"], None, ch_ca["snr_eff"], cp8),
                }
        return v16_d, v8_d, jt16

    v16_reg1_ca, v8_reg1_ca, jt16_reg1 = fit_vis_caches_on_cal(tx_reg1_tr, tx_reg1_ca)
    v16_reg2_ca, v8_reg2_ca, jt16_reg2 = fit_vis_caches_on_cal(tx_reg2_tr, tx_reg2_ca)

    def discrete_ll(m_arr: np.ndarray, cb_pm1: np.ndarray, T_mat: np.ndarray, ch: Dict[str, np.ndarray], coords: List[int], ep: float) -> np.ndarray:
        scb = cb_pm1 * math.sqrt(ep / float(len(coords)))
        yp = ch["H"][:, coords] * scb[m_arr] + ch["noise"][:, coords]
        lch = -np.sum((yp[:, None, :] - ch["H"][:, coords][:, None, :] * scb[None, :, :]) ** 2, axis=2) / (2.0 * (ch["sigma"][:, None] ** 2))
        lch -= lch.max(axis=1, keepdims=True)
        return np.log(np.clip(np.exp(lch) @ T_mat.T, 1e-25, None))

    def cont8_ll(yp: np.ndarray, hp: np.ndarray, sig: np.ndarray, u_oof_u: np.ndarray, ep: float) -> np.ndarray:
        out_ll = np.zeros((len(yp), 10), dtype=np.float64)
        sc = math.sqrt(ep)
        for d in range(10):
            ud = u_oof_u[y_tr == d] * sc
            mu = ud.mean(0)
            cov = np.cov(ud.T) + 0.04 * np.eye(8)
            resid = yp - hp * mu[None, :]
            reg = hp[:, :, None] * (cov[None, :, :] * hp[:, None, :]) + (sig[:, None, None] ** 2) * np.eye(8)[None, :, :]
            _, logdet = np.linalg.slogdet(reg)
            sol = np.linalg.solve(reg, resid[:, :, None]).squeeze(-1)
            out_ll[:, d] = -0.5 * (logdet + np.sum(resid * sol, axis=1))
        out_ll -= out_ll.max(axis=1, keepdims=True)
        return out_ll

    def joint_fuse(vc: Dict[str, object] | None, ll_dig: np.ndarray, ell_wz: np.ndarray, pool: Dict[str, np.ndarray], ch: Dict[str, np.ndarray], ad: float, cw: float, tp: float, is_ca: bool) -> np.ndarray:
        extra = ad * ll_dig + cw * ell_wz
        if vc is None:
            q_nc = softmax(np.log(pi_tr_frozen)[None, :] + extra, axis=1)
            ctx = grammar.extrinsic_priors(pool, q_nc)
            return softmax((np.log(np.clip(ctx, 1e-12, 1.0)) + extra) / tp, axis=1)
        vr_k = "vis_raw_ca" if is_ca else "vis_raw_ev"
        km = "evm_ca" if is_ca else "evm_ev"
        ku = "evu_ca" if is_ca else "evu_ev"
        q_nc = softmax(vc[vr_k] + extra, axis=1)  # type: ignore[operator]
        ctx = grammar.extrinsic_priors(pool, q_nc)
        cpar = vc["cpar"]  # type: ignore[assignment]
        p_raw = r020_exp2.apply_rx4(vc[km]["logits_r001"], vc[ku]["logits_r001"], ctx, ch["snr_eff"], cpar["snr_quantiles"], cpar["w_rx4_mmse_unc0_ctx"], extra_log_lik=extra)  # type: ignore[index]
        return p_raw if abs(tp - 1.0) < 1e-6 else softmax(np.log(np.clip(p_raw, 1e-15, 1.0)) / tp, axis=1)

    def cal_obj(probs_ca: np.ndarray, amb_ca: np.ndarray) -> float:
        corr = (probs_ca.argmax(1) == y_ca).astype(np.float64)
        nll = -float(np.mean(np.log(np.clip(probs_ca[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
        return 0.50 * float(np.mean(corr)) + 0.50 * float(np.mean(corr[amb_ca])) - 0.04 * nll

    # Build Cross-Fitted Transitions & Lock WZ0-Blind TX + WZ-Specific RX for all 3 Regimes (`REG1`, `REG2`, `REG3_RandPartner`)
    regime_bundles_cal: Dict[str, Dict[str, object]] = {}
    locked_rx_all: Dict[str, Dict[str, float]] = {}
    locked_tx_all: Dict[str, Dict[str, object]] = {}

    for reg_key, base_st, v16_c, v8_c, use_rand_j in (
        ("REG1_HomogHorizBlur", st_reg1, v16_reg1_ca, v8_reg1_ca, False),
        ("REG2_HeterogLocalStrokeOcc_Intact", st_reg2, v16_reg2_ca, v8_reg2_ca, False),
        ("REG3_HeterogLocalStrokeOcc_RandPartner", st_reg2, v16_reg2_ca, v8_reg2_ca, True),
    ):
        k_oof = base_st["k_oof"]  # type: ignore[assignment]
        j_oof_use = base_st["j_rand_oof"] if use_rand_j else base_st["j_oof"]  # type: ignore[assignment]
        mg_oof = base_st["mg_oof"]  # type: ignore[assignment]
        k_ca = base_st["k_ca"]  # type: ignore[assignment]
        j_ca_use = base_st["j_rand_ca"] if use_rand_j else base_st["j_ca"]  # type: ignore[assignment]
        mg_ca = base_st["mg_ca"]  # type: ignore[assignment]
        amb_ca = base_st["ambig_ca"]  # type: ignore[assignment]

        p6u = base_st["pairs6_u"]  # type: ignore[assignment]
        p6o = base_st["pairs6_o"]  # type: ignore[assignment]
        s6d = base_st["split6_s"]  # type: ignore[assignment]
        u_map = {p: 10 + i for i, p in enumerate(p6u)}
        o_map = {p: 10 + i for i, p in enumerate(p6o)}
        s_map = {c: 10 + i for i, c in enumerate(s6d)}

        def xf_fixed(enc_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], n_st: int, eps: float = 0.25) -> np.ndarray:
            cnt = np.full((10, n_st), eps, dtype=np.float64)
            for s_val in fold_slot_indices:
                mv = enc_fn(k_oof[s_val], j_oof_use[s_val], mg_oof[s_val])
                yv = y_tr[s_val]
                for d in range(10):
                    if np.any(yv == d):
                        cnt[d] += np.bincount(mv[yv == d], minlength=n_st)
            return cnt / cnt.sum(axis=1, keepdims=True)

        # Note: `REG3_RandPartner` shares `REG2`'s frozen WZ0 transmitter thresholds & `E_prot` so ONLY `J -> J_rand` changes!
        if use_rand_j:
            prev_tx = locked_tx_all["REG2_HeterogLocalStrokeOcc_Intact"]
            dl_d3b = float(prev_tx["delta_D3b"])  # type: ignore[arg-type]
            dl_p2u = float(prev_tx["delta_P2u"])  # type: ignore[arg-type]
            dl_p2o = float(prev_tx["delta_P2o"])  # type: ignore[arg-type]
            dl_q2o = float(prev_tx["delta_Q2o"])  # type: ignore[arg-type]
            q8_pr = tuple(prev_tx["Q8_thresholds"])  # type: ignore[arg-type]
        else:
            ell0 = wz_cal_obs["WZ0_None"]["ell_ca"]  # type: ignore[assignment]
            dl_d3b, sc_d3b = 0.25, -1e9
            dl_p2u, sc_p2u = 0.25, -1e9
            dl_p2o, sc_p2o = 0.25, -1e9
            dl_q2o, sc_q2o = 0.25, -1e9
            for dl in DELTA_GRID:
                Td3 = xf_fixed(lambda k, _j, m: encode_partner_blind_split16(k, m, dl, s_map), 16)
                Tpu = xf_fixed(lambda k, j, m: encode_unordered_pair16(k, j, m, dl, u_map), 16)
                Tpo = xf_fixed(lambda k, j, m: encode_ordered_partner16(k, j, m, dl, o_map), 16)
                Tq2 = xf_fixed(lambda k, j, m: encode_q2o_ordered100(k, j, m, dl, p2r_90), 100, eps=0.08)

                md_c = encode_partner_blind_split16(k_ca, mg_ca, dl, s_map)
                mu_c = encode_unordered_pair16(k_ca, j_ca_use, mg_ca, dl, u_map)
                mo_c = encode_ordered_partner16(k_ca, j_ca_use, mg_ca, dl, o_map)
                mq2_c = encode_q2o_ordered100(k_ca, j_ca_use, mg_ca, dl, p2r_90)

                sd, su, so, sq2 = 0.0, 0.0, 0.0, 0.0
                for cn, ch_ca in ch_ca_by_name.items():
                    vc8 = v8_c[(cn, 8.0)]
                    sd += 0.5 * cal_obj(joint_fuse(vc8, discrete_ll(md_c, cb16_84, Td3, ch_ca, PROT_COORDS_8, 8.0), ell0, cal_pool, ch_ca, 1.0, 0.0, 1.0, True), amb_ca)
                    su += 0.5 * cal_obj(joint_fuse(vc8, discrete_ll(mu_c, cb16_84, Tpu, ch_ca, PROT_COORDS_8, 8.0), ell0, cal_pool, ch_ca, 1.0, 0.0, 1.0, True), amb_ca)
                    so += 0.5 * cal_obj(joint_fuse(vc8, discrete_ll(mo_c, cb16_84, Tpo, ch_ca, PROT_COORDS_8, 8.0), ell0, cal_pool, ch_ca, 1.0, 0.0, 1.0, True), amb_ca)
                    sq2 += 0.5 * cal_obj(joint_fuse(None, discrete_ll(mq2_c, cb100_nr16, Tq2, ch_ca, list(range(16)), 16.0), ell0, cal_pool, ch_ca, 1.0, 0.0, 1.0, True), amb_ca)
                if sd > sc_d3b:
                    sc_d3b, dl_d3b = sd, dl
                if su > sc_p2u:
                    sc_p2u, dl_p2u = su, dl
                if so > sc_p2o:
                    sc_p2o, dl_p2o = so, dl
                if sq2 > sc_q2o:
                    sc_q2o, dl_q2o = sq2, dl

            q8_pr, sc_q8 = (0.65, 0.25), -1e9
            for d_hi, d_mid in ((0.55, 0.20), (0.65, 0.25), (0.75, 0.35)):
                Tq8 = xf_fixed(lambda k, j, m: encode_q8_ordered190_from_kj(k, j, m, p2r_90, d_hi, d_mid), 190, eps=0.05)
                mq8_c = encode_q8_ordered190_from_kj(k_ca, j_ca_use, mg_ca, p2r_90, d_hi, d_mid)
                sq = sum(0.5 * cal_obj(joint_fuse(None, discrete_ll(mq8_c, cb190_nr16, Tq8, ch_ca_by_name[cn], list(range(16)), 16.0), ell0, cal_pool, ch_ca_by_name[cn], 1.0, 0.0, 1.0, True), amb_ca) for cn in ch_ca_by_name)
                if sq > sc_q8:
                    sc_q8, q8_pr = sq, (d_hi, d_mid)

        T_d1 = xf_fixed(lambda k, _j, _m: k, 10)
        T_d3b = xf_fixed(lambda k, _j, m: encode_partner_blind_split16(k, m, dl_d3b, s_map), 16)
        T_p2u = xf_fixed(lambda k, j, m: encode_unordered_pair16(k, j, m, dl_p2u, u_map), 16)
        T_p2o = xf_fixed(lambda k, j, m: encode_ordered_partner16(k, j, m, dl_p2o, o_map), 16)
        T_q2o = xf_fixed(lambda k, j, m: encode_q2o_ordered100(k, j, m, dl_q2o, p2r_90), 100, eps=0.08)
        T_q8 = xf_fixed(lambda k, j, m: encode_q8_ordered190_from_kj(k, j, m, p2r_90, q8_pr[0], q8_pr[1]), 190, eps=0.05)

        m_ca_by_arm = {
            "D1_Hard4Bit_CalibratedJoint_8p8": k_ca.copy(),
            "D3b_PartnerBlind16_8p8": encode_partner_blind_split16(k_ca, mg_ca, dl_d3b, s_map),
            "P2u_UnorderedPair16_8p8": encode_unordered_pair16(k_ca, j_ca_use, mg_ca, dl_p2u, u_map),
            "P2o_OrderedPartner16_8p8": encode_ordered_partner16(k_ca, j_ca_use, mg_ca, dl_p2o, o_map),
            "D1_NR16_FullDigital_16p0": k_ca.copy(),
            "Q2o_NR16_Ordered100_16p0": encode_q2o_ordered100(k_ca, j_ca_use, mg_ca, dl_q2o, p2r_90),
            "Q8_NR16_OrdPairConf190_16p0": encode_q8_ordered190_from_kj(k_ca, j_ca_use, mg_ca, p2r_90, q8_pr[0], q8_pr[1]),
        }
        u_d2c_oof = make_d2c_unit(base_st["q_oof"])  # type: ignore[arg-type]
        u_d2c_ca = make_d2c_unit(base_st["q_ca"])    # type: ignore[arg-type]

        # Freeze `E_prot` strictly on `WZ0_None dev_cal` (`REG3` inherits `REG2`'s frozen `E_prot`!)
        frozen_ep: Dict[Tuple[str, str], float] = {}
        if use_rand_j:
            prev_ep = locked_tx_all["REG2_HeterogLocalStrokeOcc_Intact"]["wz0_frozen_E_prot"]  # type: ignore[index]
            for cn in ch_ca_by_name:
                for ak in ("D0_Analog16_JointWZ", "D1_Hard4Bit_CalibratedJoint_8p8", "D3b_PartnerBlind16_8p8", "P2u_UnorderedPair16_8p8", "P2o_OrderedPartner16_8p8", "D2c_SoftHammingSuperpos_8p8", "D1_NR16_FullDigital_16p0", "Q2o_NR16_Ordered100_16p0", "Q8_NR16_OrdPairConf190_16p0"):
                    frozen_ep[(ak, cn)] = float(prev_ep[f"{ak}__{cn}"])  # type: ignore[index]
        else:
            ell0 = wz_cal_obs["WZ0_None"]["ell_ca"]  # type: ignore[assignment]
            for cn, ch_ca in ch_ca_by_name.items():
                for ak, cb_a, Tm_a in (
                    ("D1_Hard4Bit_CalibratedJoint_8p8", cb10_84, T_d1),
                    ("D3b_PartnerBlind16_8p8", cb16_84, T_d3b),
                    ("P2u_UnorderedPair16_8p8", cb16_84, T_p2u),
                    ("P2o_OrderedPartner16_8p8", cb16_84, T_p2o),
                ):
                    best_e = (-1e9, 8.0)
                    for ep in E_PROT_GRID:
                        ll_c = discrete_ll(m_ca_by_arm[ak], cb_a, Tm_a, ch_ca, PROT_COORDS_8, ep)
                        for ad in A_GRID:
                            sc = cal_obj(joint_fuse(v8_c[(cn, ep)], ll_c, ell0, cal_pool, ch_ca, ad, 0.0, 1.0, True), amb_ca)
                            if sc > best_e[0]:
                                best_e = (sc, ep)
                    frozen_ep[(ak, cn)] = best_e[1]

                best_ec = (-1e9, 8.0)
                for ep in E_PROT_GRID:
                    yp_c = ch_ca["H"][:, PROT_COORDS_8] * (u_d2c_ca * math.sqrt(ep)) + ch_ca["noise"][:, PROT_COORDS_8]
                    ll_c = cont8_ll(yp_c, ch_ca["H"][:, PROT_COORDS_8], ch_ca["sigma"], u_d2c_oof, ep)
                    for ad in A_GRID:
                        sc = cal_obj(joint_fuse(v8_c[(cn, ep)], ll_c, ell0, cal_pool, ch_ca, ad, 0.0, 1.0, True), amb_ca)
                        if sc > best_ec[0]:
                            best_ec = (sc, ep)
                frozen_ep[("D2c_SoftHammingSuperpos_8p8", cn)] = best_ec[1]
                frozen_ep[("D0_Analog16_JointWZ", cn)] = 0.0
                for ak16 in ("D1_NR16_FullDigital_16p0", "Q2o_NR16_Ordered100_16p0", "Q8_NR16_OrdPairConf190_16p0"):
                    frozen_ep[(ak16, cn)] = 16.0

        locked_tx_all[reg_key] = {
            "delta_D3b": dl_d3b,
            "delta_P2u": dl_p2u,
            "delta_P2o": dl_p2o,
            "delta_Q2o": dl_q2o,
            "Q8_thresholds": list(q8_pr),
            "wz0_frozen_E_prot": {f"{a}__{c}": v for (a, c), v in frozen_ep.items()},
        }

        # Calibrate RX fusion weights `(a_dig, c_wz, T_post)` strictly on `dev_cal`!
        p_ca_saved: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}
        for wz_name, _, _, _, _ in wz_cfgs:
            ell_ca = wz_cal_obs[wz_name]["ell_ca"]  # type: ignore[assignment]
            cw_grid = (0.0,) if wz_name == "WZ0_None" else CWZ_GRID_ACTIVE
            for cn, ch_ca in ch_ca_by_name.items():
                # D0 (`T_post = 1.0`)
                best0 = max(((cal_obj(joint_fuse(v16_c[cn], np.zeros((len(y_ca), 10)), ell_ca, cal_pool, ch_ca, 0.0, cw, 1.0, True), amb_ca), cw) for cw in cw_grid), key=lambda x: x[0])
                locked_rx_all[f"{reg_key}__{wz_name}__{cn}__D0_Analog16_JointWZ"] = {"E_prot": 0.0, "a_dig": 0.0, "c_wz": best0[1], "T_post": 1.0, "cal_score": best0[0]}

                for ak, cb_a, Tm_a, coords_a, is_8p8, is_cont in (
                    ("D1_Hard4Bit_CalibratedJoint_8p8", cb10_84, T_d1, PROT_COORDS_8, True, False),
                    ("D3b_PartnerBlind16_8p8", cb16_84, T_d3b, PROT_COORDS_8, True, False),
                    ("P2u_UnorderedPair16_8p8", cb16_84, T_p2u, PROT_COORDS_8, True, False),
                    ("P2o_OrderedPartner16_8p8", cb16_84, T_p2o, PROT_COORDS_8, True, False),
                    ("D2c_SoftHammingSuperpos_8p8", cb10_84, T_d1, PROT_COORDS_8, True, True),
                    ("D1_NR16_FullDigital_16p0", cb10_nr16, T_d1, list(range(16)), False, False),
                    ("Q2o_NR16_Ordered100_16p0", cb100_nr16, T_q2o, list(range(16)), False, False),
                    ("Q8_NR16_OrdPairConf190_16p0", cb190_nr16, T_q8, list(range(16)), False, False),
                ):
                    ep_b = frozen_ep[(ak, cn)]
                    vc = v8_c[(cn, ep_b)] if is_8p8 else None
                    if is_cont:
                        yp_c = ch_ca["H"][:, PROT_COORDS_8] * (u_d2c_ca * math.sqrt(ep_b)) + ch_ca["noise"][:, PROT_COORDS_8]
                        ll_c = cont8_ll(yp_c, ch_ca["H"][:, PROT_COORDS_8], ch_ca["sigma"], u_d2c_oof, ep_b)
                    else:
                        ll_c = discrete_ll(m_ca_by_arm[ak], cb_a, Tm_a, ch_ca, coords_a, ep_b)

                    best_f = (-1e9, 1.0, cw_grid[0])
                    for ad in A_GRID:
                        for cw in cw_grid:
                            sc = cal_obj(joint_fuse(vc, ll_c, ell_ca, cal_pool, ch_ca, ad, cw, 1.0, True), amb_ca)
                            if sc > best_f[0]:
                                best_f = (sc, ad, cw)
                    _, ad_b, cw_b = best_f
                    best_tp, best_nll = 1.0, 1e9
                    for tp in TPOST_GRID:
                        pt = joint_fuse(vc, ll_c, ell_ca, cal_pool, ch_ca, ad_b, cw_b, tp, True)
                        nll = -float(np.mean(np.log(np.clip(pt[np.arange(len(y_ca)), y_ca], 1e-12, 1.0))))
                        if nll < best_nll:
                            best_nll, best_tp = nll, tp
                    pca_fin = joint_fuse(vc, ll_c, ell_ca, cal_pool, ch_ca, ad_b, cw_b, best_tp, True)
                    locked_rx_all[f"{reg_key}__{wz_name}__{cn}__{ak}"] = {
                        "E_prot": ep_b, "a_dig": ad_b, "c_wz": cw_b, "T_post": best_tp, "cal_score": cal_obj(pca_fin, amb_ca)
                    }
                    if not use_rand_j and wz_name == "WZ2_MatchedOrthoVert" and cn == "C1_Fading_BurstErasure" and is_8p8:
                        p_ca_saved[(reg_key, wz_name, ak)] = {"p_ca": pca_fin, "zi_ca": vc["zm8_ca"], "se_ca": vc["sige8_ca"]}  # type: ignore[index]

        regime_bundles_cal[reg_key] = {
            "base_st": base_st,
            "use_rand_j": use_rand_j,
            "u_map": u_map, "o_map": o_map, "s_map": s_map,
            "T_d1": T_d1, "T_d3b": T_d3b, "T_p2u": T_p2u, "T_p2o": T_p2o, "T_q2o": T_q2o, "T_q8": T_q8,
            "u_d2c_oof": u_d2c_oof,
            "frozen_ep": frozen_ep,
            "p_ca_saved": p_ca_saved,
        }

    # Deterministically select `selected_partner_arm` (`P*` in `{P2u, P2o}`) and `selected_wz_target` (`WZ1` or `WZ2`) on `REG2 dev_cal`!
    p_cand_scores = {}
    for pk in ("P2u_UnorderedPair16_8p8", "P2o_OrderedPartner16_8p8"):
        p_cand_scores[pk] = 0.25 * sum(
            locked_rx_all[f"REG2_HeterogLocalStrokeOcc_Intact__{wn}__{cn}__{pk}"]["cal_score"]
            for wn in ("WZ1_WeakOrthoVert", "WZ2_MatchedOrthoVert")
            for cn in ("C0_AWGN", "C1_Fading_BurstErasure")
        )
    selected_partner_arm = max(p_cand_scores, key=lambda k: p_cand_scores[k])

    wz_adv_scores = {}
    for wn in ("WZ1_WeakOrthoVert", "WZ2_MatchedOrthoVert"):
        wz_adv_scores[wn] = 0.5 * sum(
            locked_rx_all[f"REG2_HeterogLocalStrokeOcc_Intact__{wn}__{cn}__{selected_partner_arm}"]["cal_score"]
            - locked_rx_all[f"REG2_HeterogLocalStrokeOcc_Intact__{wn}__{cn}__D3b_PartnerBlind16_8p8"]["cal_score"]
            for cn in ("C0_AWGN", "C1_Fading_BurstErasure")
        )
    selected_wz_target = max(wz_adv_scores, key=lambda k: wz_adv_scores[k])

    # Lock Part B `G3` entropy-gate params & `S_joint` fusion weight `alpha_cal` on `dev_cal` (`0` `reader_blind_eval` used for `S_joint`!)
    render_arms_part_b = [
        "D1_Hard4Bit_CalibratedJoint_8p8",
        "D3b_PartnerBlind16_8p8",
        selected_partner_arm,
        "D2c_SoftHammingSuperpos_8p8",
    ]
    locked_part_b_params: Dict[str, Dict[str, float]] = {}

    @torch.inference_mode()
    def ocr_scorer_probs_from_rgb_f32(rgb_f32: np.ndarray) -> np.ndarray:
        rgb_t = torch.from_numpy(rgb_f32)
        out_l = [reader_ocr_scorer(rgb_t[s0 : min(len(rgb_t), s0 + 1024)]).numpy().astype(np.float64) for s0 in range(0, len(rgb_t), 1024)]
        return softmax(np.concatenate(out_l, axis=0) / t_ocr_cal, axis=1)

    @torch.inference_mode()
    def ocr_scorer_probs_from_latents(z_lat: np.ndarray) -> np.ndarray:
        return ocr_scorer_probs_from_rgb_f32(render_fixed_rgb_f32_from_latents(z_lat, nets_r001[2]))

    for reg_k in ("REG1_HomogHorizBlur", "REG2_HeterogLocalStrokeOcc_Intact"):
        psav = regime_bundles_cal[reg_k]["p_ca_saved"]  # type: ignore[assignment]
        for ak in render_arms_part_b:
            sv_c = psav[(reg_k, "WZ2_MatchedOrthoVert", ak)]  # type: ignore[index]
            pca, zic, sec = sv_c["p_ca"], sv_c["zi_ca"], sv_c["se_ca"]
            ent_c = r022_exp2.posterior_entropy_nats(pca)

            # Tune `G3` `(gmax, hcut)` on `dev_cal` using `reader_ocr_scorer` (`0` `reader_blind_eval` coupling!)
            best_g3 = (-1e9, 1.3, 1.20)
            for gmax in (1.0, 1.3, 1.6):
                for hcut in (0.60, 0.90, 1.20, 1.50):
                    gv = gmax * np.clip(1.0 - ent_c / hcut, 0.0, 1.0)
                    zc = r022_exp2.sample_diffusion_10class_vec_gamma(score_nat10, zic, sec, pca, gv)
                    po = ocr_scorer_probs_from_latents(zc)
                    pr_o, cf_o = po.argmax(1), po.max(1)
                    sc_o = 100.0 * (float(np.mean(pr_o == y_ca)) + 0.5 * float(np.mean((pr_o == y_ca) & (cf_o >= 0.85))) - float(np.mean((pr_o != y_ca) & (cf_o >= 0.85))))
                    if sc_o > best_g3[0]:
                        best_g3 = (sc_o, gmax, hcut)

            # Tune `S_joint` weight `alpha_cal` on `G1` (`gamma = 1.60`) `dev_cal` minimizing `Reader_OCR_Scorer` proxy AURC (`0` `reader_blind_eval`!)
            zg1_c = r022_exp2.sample_diffusion_10class_vec_gamma(score_nat10, zic, sec, pca, np.full(len(y_ca), 1.60))
            po_g1 = ocr_scorer_probs_from_latents(zg1_c)
            err_proxy_ca = (po_g1.argmax(1) != y_ca).astype(np.float64)
            s_disc_c = np.clip(pca.max(1), 1e-12, 1.0)
            s_ocr_c = np.clip(po_g1.max(1), 1e-12, 1.0)
            best_al_j = min(
                (0.0, 0.25, 0.50, 0.75, 1.0),
                key=lambda al: compute_aurc_and_eaurc_pct(err_proxy_ca, al * np.log(s_disc_c) + (1.0 - al) * np.log(s_ocr_c))[0],
            )
            locked_part_b_params[f"{reg_k}__{ak}"] = {
                "G1_frozen_gamma_star": 1.60,
                "G3_gamma_max": best_g3[1],
                "G3_H_cut": best_g3[2],
                "S_joint_alpha_disc": float(best_al_j),
                "T_ocr_cal": t_ocr_cal,
            }

    cal_lock_payload = {
        "round": "R023",
        "experiment_id": "R023-EXP2",
        "locked_before_dev_eval_touch": True,
        "source_degradation_calibration_on_dev_cal": {
            "REG1_HomogHorizBlur": {"beta_tx": BETA_TX_FROZEN, "dev_cal_top1_pct": acc_reg1_ca},
            "REG2_HeterogLocalStrokeOcc": {"bar_halfwidth": bar_hw_cal, "glare_mix": glare_mix_cal, "dev_cal_top1_pct": acc_reg2_ca},
        },
        "wz_calibration_on_dev_cal": {
            "WZ1_WeakOrthoVert": {"beta": beta_wz1, "sigma_pix": 0.085, "dev_cal_top1_pct": acc_ca_wz1},
            "WZ2_MatchedOrthoVert": {"beta": beta_wz2, "sigma_pix": 0.055, "dev_cal_top1_pct": acc_ca_wz2},
        },
        "selected_partner_arm_on_dev_cal": selected_partner_arm,
        "dev_cal_partner_arm_scores": p_cand_scores,
        "selected_wz_target_on_dev_cal": selected_wz_target,
        "dev_cal_wz_partner_advantage": wz_adv_scores,
        "locked_tx_params_by_regime": locked_tx_all,
        "locked_rx_fusion_params": locked_rx_all,
        "locked_part_b_rendering_and_scoring_params": locked_part_b_params,
    }
    (out_dir / "dev_cal_selection_lock.json").write_text(json.dumps(cal_lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R023-EXP2 PHASE A LOCKED & PERSISTED BEFORE DEV_EVAL TOUCH] "
        f"P*={selected_partner_arm} | WZ_target={selected_wz_target}",
        flush=True,
    )

    # =========================================================================
    # PHASE B (`dev_eval` Loaded FOR THE FIRST TIME Under Pre-Locked TX, RX & Scoring!)
    # =========================================================================
    eval_pool = r020_exp2.load_dev_pool("dev_eval")
    y_ev = eval_pool["slot_digit"]
    n_plates_ev = len(eval_pool["plate_lens"])
    offsets_ev = eval_pool["plate_slot_offsets"]
    p_idx_ev = np.repeat(np.arange(n_plates_ev, dtype=np.int32), eval_pool["plate_lens"])
    w_boot = r020_exp2.build_plate_bootstrap_weights(n_plates_ev, n_boot=10000)
    all_ones = np.ones(len(y_ev), dtype=np.float64)
    all_bool = np.ones(len(y_ev), dtype=bool)
    lowfreq_ev = np.isin(y_ev, list(LOW_FREQ_CLASSES))

    tx_reg1_ev = extract_aniso_comm_obs(nets_r001, eval_pool, BETA_TX_FROZEN, "horiz", 0.0, 0, True)
    tx_reg2_ev = extract_heterog_occ_comm_obs(nets_r001, eval_pool, bar_hw_cal, glare_mix_cal, SEED_OCC_BASE + 2, True)

    wz_ev_obs: Dict[str, Dict[str, np.ndarray]] = {}
    for wz_name, orient, b_wz, spix, s_off in wz_cfgs:
        wc = wz_cal_obs[wz_name]
        if orient is None:
            wz_ev_obs[wz_name] = {
                "ell_ev": np.zeros((len(y_ev), 10), dtype=np.float64),
                "z_rx_ev": np.tile(z_mean_sph, (len(y_ev), 1)),
            }
        else:
            obs_ev = extract_aniso_comm_obs(nets_r001, eval_pool, b_wz, orient, spix, SEED_WZ_BASE + s_off + 2, False)
            wz_ev_obs[wz_name] = {
                "ell_ev": r022_exp2.apply_prior_corrected_wz_loglik(obs_ev["logits_r001"], float(wc["t_z"]), float(wc["eta_z"]), pi_tr_frozen),  # type: ignore[arg-type]
                "z_rx_ev": deblur_wz_lat(obs_ev["z_deg"], wc["jt_wz"], wc["tr_deg_mean"]),  # type: ignore[arg-type]
                "logits_r001_ev": obs_ev["logits_r001"],
            }

    ch_ev_by_name = {
        "C0_AWGN": r020_exp2.simulate_channel(len(y_ev), False, SEED_MAIN + 102),
        "C1_Fading_BurstErasure": r020_exp2.simulate_channel(len(y_ev), True, SEED_MAIN + 202),
    }

    def build_eval_vis_caches(tx_tr_d: Dict[str, np.ndarray], tx_ev_d: Dict[str, np.ndarray], v16_c: Dict[str, Dict[str, object]], v8_c: Dict[Tuple[str, float], Dict[str, object]], jt16: np.ndarray) -> Tuple[Dict[str, Dict[str, object]], Dict[Tuple[str, float], Dict[str, object]]]:
        v16_e, v8_e = {}, {}
        for cn, ch_ev in ch_ev_by_name.items():
            y16 = ch_ev["H"] * tx_ev_d["z_deg"] + ch_ev["noise"]
            res16 = y16 - ch_ev["H"] * tx_tr_d["z_deg"].mean(0)[None, :]
            reg16 = ch_ev["H"][:, :, None] * ((jt16[16:, 16:] + 1e-5 * np.eye(16))[None, :, :] * ch_ev["H"][:, None, :]) + (ch_ev["sigma"][:, None, None] ** 2) * np.eye(16)[None, :, :]
            sol16 = np.linalg.solve(reg16, res16[:, :, None]).squeeze(-1)
            zm16 = z_tr_clean.mean(0)[None, :] + np.einsum("ij,nj->ni", jt16[:16, 16:], ch_ev["H"] * sol16)
            zm16 *= 4.0 / np.maximum(np.linalg.norm(zm16, axis=1, keepdims=True), 1e-8)
            se16 = np.clip(1.0 / np.sqrt(np.maximum(ch_ev["snr_eff"], 0.16)), 0.35, 1.55)
            zu16 = r022_exp2.sample_diffusion_10class_vec_gamma(score_nat10, zm16, se16, np.zeros((len(y_ev), 10)), np.zeros(len(y_ev)))
            em16 = eval_latents_r001_only(zm16, nets_r001)
            eu16 = eval_latents_r001_only(zu16, nets_r001)
            cp16 = v16_c[cn]["cpar"]
            v16_e[cn] = {**v16_c[cn], "zm_ev": zm16, "sige_ev": se16, "evm_ev": em16, "evu_ev": eu16, "vis_raw_ev": r020_exp2.apply_rx4_raw_logits(em16["logits_r001"], eu16["logits_r001"], None, ch_ev["snr_eff"], cp16)}  # type: ignore[arg-type]

            for ep in E_PROT_GRID:
                p8 = v8_c[(cn, ep)]["p8"]  # type: ignore[assignment]
                ev_rem = 16.0 - ep
                pr_e = (tx_ev_d["z_deg"] - p8["center"]) @ p8["axes"]  # type: ignore[index]
                u8_e = pr_e * (math.sqrt(ev_rem) / np.maximum(np.linalg.norm(pr_e, axis=1, keepdims=True), 1e-8))
                yv8 = ch_ev["H"][:, VIS_COORDS_8] * u8_e + ch_ev["noise"][:, VIS_COORDS_8]
                res8 = yv8 - ch_ev["H"][:, VIS_COORDS_8] * p8["u_mean"][None, :]  # type: ignore[index]
                reg8 = ch_ev["H"][:, VIS_COORDS_8][:, :, None] * (p8["u_cov"][None, :, :] * ch_ev["H"][:, VIS_COORDS_8][:, None, :]) + (ch_ev["sigma"][:, None, None] ** 2) * np.eye(8)[None, :, :]  # type: ignore[index]
                sol8 = np.linalg.solve(reg8, res8[:, :, None]).squeeze(-1)
                zm8 = p8["clean_center"][None, :] + np.einsum("ij,nj->ni", p8["cross"], ch_ev["H"][:, VIS_COORDS_8] * sol8)  # type: ignore[index]
                zm8 *= 4.0 / np.maximum(np.linalg.norm(zm8, axis=1, keepdims=True), 1e-8)
                snrv = np.mean((ch_ev["H"][:, VIS_COORDS_8] / ch_ev["sigma"][:, None]) ** 2, axis=1)
                se8 = np.clip(1.0 / np.sqrt(np.maximum(snrv * 0.5, 0.16)), 0.35, 1.55)
                zu8 = r022_exp2.sample_diffusion_10class_vec_gamma(score_nat10, zm8, se8, np.zeros((len(y_ev), 10)), np.zeros(len(y_ev)))
                em8 = eval_latents_r001_only(zm8, nets_r001)
                eu8 = eval_latents_r001_only(zu8, nets_r001)
                cp8 = v8_c[(cn, ep)]["cpar"]
                v8_e[(cn, ep)] = {**v8_c[(cn, ep)], "u8_ev": u8_e, "zm8_ev": zm8, "sige8_ev": se8, "evm_ev": em8, "evu_ev": eu8, "vis_raw_ev": r020_exp2.apply_rx4_raw_logits(em8["logits_r001"], eu8["logits_r001"], None, ch_ev["snr_eff"], cp8)}  # type: ignore[arg-type]
        return v16_e, v8_e

    v16_reg1_ev, v8_reg1_ev = build_eval_vis_caches(tx_reg1_tr, tx_reg1_ev, v16_reg1_ca, v8_reg1_ca, jt16_reg1)
    v16_reg2_ev, v8_reg2_ev = build_eval_vis_caches(tx_reg2_tr, tx_reg2_ev, v16_reg2_ca, v8_reg2_ca, jt16_reg2)

    # Estimate Out-of-Sample Empirical `Delta_partner` & Source Diagnostics on `dev_eval` using `dev_train`-fitted nested tables!
    source_regime_diagnostics: Dict[str, object] = {}
    eval_inputs_by_reg: Dict[str, Dict[str, object]] = {}

    for reg_key, base_st, tx_ev_d, v16_e, v8_e in (
        ("REG1_HomogHorizBlur", st_reg1, tx_reg1_ev, v16_reg1_ev, v8_reg1_ev),
        ("REG2_HeterogLocalStrokeOcc_Intact", st_reg2, tx_reg2_ev, v16_reg2_ev, v8_reg2_ev),
        ("REG3_HeterogLocalStrokeOcc_RandPartner", st_reg2, tx_reg2_ev, v16_reg2_ev, v8_reg2_ev),
    ):
        use_rj = "RandPartner" in reg_key
        q_ev = softmax(tx_ev_d["logits_r001"] / float(base_st["t_src_ca"]), axis=1)  # type: ignore[arg-type]
        mg_ev = r022_exp2.posterior_top2_margin(q_ev)
        amb_ev = mg_ev < AMBIG_MARGIN_FIXED
        od_ev = np.argsort(q_ev, axis=1)
        k_ev = od_ev[:, -1].astype(np.int32)
        j_ev_true = od_ev[:, -2].astype(np.int32)

        q33_m, q66_m = base_st["mg_tertiles"]  # type: ignore[misc]
        tier_ev = np.digitize(mg_ev, [q33_m, q66_m])
        if use_rj:
            rng_ev_rp = np.random.default_rng(SEED_RAND_PARTNER + 99)
            j_ev_use = np.zeros_like(j_ev_true)
            fpools = base_st["full_rand_pools"]  # type: ignore[assignment]
            for kv in range(10):
                for tv in range(3):
                    pl = fpools[(kv, tv)]
                    mc = (k_ev == kv) & (tier_ev == tv)
                    if np.any(mc):
                        j_ev_use[mc] = pl[rng_ev_rp.integers(0, len(pl), size=int(np.sum(mc)))]
        else:
            j_ev_use = j_ev_true

        eval_inputs_by_reg[reg_key] = {
            "q_ev": q_ev, "mg_ev": mg_ev, "amb_ev": amb_ev, "k_ev": k_ev, "j_ev": j_ev_use,
            "tx_ev_d": tx_ev_d, "v16_e": v16_e, "v8_e": v8_e,
        }

        # Empirical `H(J | K)` & `dev_train`-fitted nested Bayes `Delta_partner` across `WZ0, WZ1, WZ2`
        h_jk_ev = 0.0
        for kv in range(10):
            mk = k_ev == kv
            pk = float(np.mean(mk))
            if pk > 0:
                cnt_j = np.bincount(j_ev_use[mk], minlength=10).astype(np.float64)
                pj = cnt_j / cnt_j.sum()
                pj = pj[pj > 0]
                h_jk_ev += pk * float(-np.sum(pj * np.log2(pj)))

        k_oof = base_st["k_oof"]  # type: ignore[assignment]
        j_oof_u = base_st["j_rand_oof"] if use_rj else base_st["j_oof"]  # type: ignore[assignment]
        tier_oof = np.digitize(base_st["mg_oof"], [q33_m, q66_m])  # type: ignore[arg-type]
        cnt_w = np.full((10, 3, 10), 0.35, dtype=np.float64)
        cnt_wj = np.full((10, 3, 10, 10), 0.12, dtype=np.float64)
        for n in range(len(y_tr)):
            cnt_w[k_oof[n], tier_oof[n], y_tr[n]] += 1.0
            cnt_wj[k_oof[n], tier_oof[n], j_oof_u[n], y_tr[n]] += 1.0
        log_pw = np.log(cnt_w / cnt_w.sum(axis=2, keepdims=True))
        log_pwj = np.log(cnt_wj / cnt_wj.sum(axis=3, keepdims=True))

        dp_by_wz = {}
        for wz_n in ("WZ0_None", "WZ1_WeakOrthoVert", "WZ2_MatchedOrthoVert"):
            ell_z = wz_ev_obs[wz_n]["ell_ev"]
            qw = softmax(log_pw[k_ev, tier_ev] + ell_z, axis=1)
            qwj = softmax(log_pwj[k_ev, tier_ev, j_ev_use] + ell_z, axis=1)
            dp_by_wz[wz_n] = {
                "estimated_Delta_partner_overall_pp": 100.0 * float(np.mean(qwj.max(1) - qw.max(1))),
                "estimated_Delta_partner_ambig_pp": 100.0 * float(np.mean(qwj[amb_ev].max(1) - qw[amb_ev].max(1))),
                "noiseless_W_only_ambig_acc_pct": 100.0 * float(np.mean(qw[amb_ev].argmax(1) == y_ev[amb_ev])),
                "noiseless_W_plus_J_ambig_acc_pct": 100.0 * float(np.mean(qwj[amb_ev].argmax(1) == y_ev[amb_ev])),
            }

        source_regime_diagnostics[reg_key] = {
            "n_slots_overall": int(len(y_ev)),
            "n_slots_high_ambiguity": int(np.sum(amb_ev)),
            "dev_eval_tx_top1_pct": 100.0 * float(np.mean(k_ev == y_ev)),
            "dev_eval_tx_top2_recall_pct": 100.0 * float(np.mean((k_ev == y_ev) | (j_ev_use == y_ev))),
            "runnerup_hit_given_top1_wrong_pct": 100.0 * float(np.mean(j_ev_use[k_ev != y_ev] == y_ev[k_ev != y_ev])),
            "empirical_H_J_given_K_bits_dev_eval": h_jk_ev,
            "margin_quantiles_q25_q50_q75": [float(x) for x in np.quantile(mg_ev, [0.25, 0.50, 0.75])],
            "estimated_Delta_partner_by_wz": dp_by_wz,
        }

    # Evaluate All 9 Arms Across `(REG1, REG2, REG3) x (WZ0, WZ1, WZ2) x (C0, C1)` (`162` rows)
    cls_rows: List[Dict[str, object]] = []
    plate_cls_by_reg: Dict[str, List[Dict[str, object]]] = {rk: [] for rk in eval_inputs_by_reg}
    slot_cls_by_reg_wz: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    classification_results: Dict[str, Dict[str, object]] = {}
    saved_eval_for_part_b: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    corr_vecs_global: Dict[Tuple[str, str, str, str], np.ndarray] = {}
    nll_vecs_global: Dict[Tuple[str, str, str, str], np.ndarray] = {}
    pev_global: Dict[Tuple[str, str, str, str], np.ndarray] = {}
    tx_wave_global: Dict[Tuple[str, str, str], np.ndarray] = {}

    for reg_key, ein in eval_inputs_by_reg.items():
        classification_results[reg_key] = {}
        rb = regime_bundles_cal[reg_key]
        lt_reg = locked_tx_all[reg_key]
        q_ev, mg_ev, amb_ev = ein["q_ev"], ein["mg_ev"], ein["amb_ev"]  # type: ignore[assignment]
        k_ev, j_ev = ein["k_ev"], ein["j_ev"]  # type: ignore[assignment]
        tx_ev_d, v16_e, v8_e = ein["tx_ev_d"], ein["v16_e"], ein["v8_e"]  # type: ignore[assignment]
        frozen_ep = rb["frozen_ep"]  # type: ignore[assignment]

        dl_d3b, dl_p2u, dl_p2o, dl_q2o = float(lt_reg["delta_D3b"]), float(lt_reg["delta_P2u"]), float(lt_reg["delta_P2o"]), float(lt_reg["delta_Q2o"])  # type: ignore[arg-type]
        q8_pr = tuple(lt_reg["Q8_thresholds"])  # type: ignore[arg-type]

        m_ev_by_arm = {
            "D1_Hard4Bit_CalibratedJoint_8p8": k_ev.copy(),
            "D3b_PartnerBlind16_8p8": encode_partner_blind_split16(k_ev, mg_ev, dl_d3b, rb["s_map"]),  # type: ignore[arg-type]
            "P2u_UnorderedPair16_8p8": encode_unordered_pair16(k_ev, j_ev, mg_ev, dl_p2u, rb["u_map"]),  # type: ignore[arg-type]
            "P2o_OrderedPartner16_8p8": encode_ordered_partner16(k_ev, j_ev, mg_ev, dl_p2o, rb["o_map"]),  # type: ignore[arg-type]
            "D1_NR16_FullDigital_16p0": k_ev.copy(),
            "Q2o_NR16_Ordered100_16p0": encode_q2o_ordered100(k_ev, j_ev, mg_ev, dl_q2o, p2r_90),
            "Q8_NR16_OrdPairConf190_16p0": encode_q8_ordered190_from_kj(k_ev, j_ev, mg_ev, p2r_90, q8_pr[0], q8_pr[1]),
        }
        u_d2c_ev = make_d2c_unit(q_ev)

        # Build WZ0-frozen physical TX waveforms once per `(arm, channel)` & assert bit-identity across WZ0/WZ1/WZ2!
        frozen_waveforms: Dict[Tuple[str, str], np.ndarray] = {}
        for cn in ("C0_AWGN", "C1_Fading_BurstErasure"):
            frozen_waveforms[("D0_Analog16_JointWZ", cn)] = tx_ev_d["z_deg"].copy()  # type: ignore[index]
            for ak, cb_a in (
                ("D1_Hard4Bit_CalibratedJoint_8p8", cb10_84),
                ("D3b_PartnerBlind16_8p8", cb16_84),
                ("P2u_UnorderedPair16_8p8", cb16_84),
                ("P2o_OrderedPartner16_8p8", cb16_84),
            ):
                ep_f = frozen_ep[(ak, cn)]
                tw = np.zeros((len(y_ev), 16), dtype=np.float64)
                tw[:, PROT_COORDS_8] = cb_a[m_ev_by_arm[ak]] * math.sqrt(ep_f / 8.0)
                tw[:, VIS_COORDS_8] = v8_e[(cn, ep_f)]["u8_ev"]  # type: ignore[index]
                frozen_waveforms[(ak, cn)] = tw
            ep_c = frozen_ep[("D2c_SoftHammingSuperpos_8p8", cn)]
            twc = np.zeros((len(y_ev), 16), dtype=np.float64)
            twc[:, PROT_COORDS_8] = u_d2c_ev * math.sqrt(ep_c)
            twc[:, VIS_COORDS_8] = v8_e[(cn, ep_c)]["u8_ev"]  # type: ignore[index]
            frozen_waveforms[("D2c_SoftHammingSuperpos_8p8", cn)] = twc
            frozen_waveforms[("D1_NR16_FullDigital_16p0", cn)] = cb10_nr16[m_ev_by_arm["D1_NR16_FullDigital_16p0"]].copy()
            frozen_waveforms[("Q2o_NR16_Ordered100_16p0", cn)] = cb100_nr16[m_ev_by_arm["Q2o_NR16_Ordered100_16p0"]].copy()
            frozen_waveforms[("Q8_NR16_OrdPairConf190_16p0", cn)] = cb190_nr16[m_ev_by_arm["Q8_NR16_OrdPairConf190_16p0"]].copy()
            for ak_fw, fw_arr in list(frozen_waveforms.items()):
                if ak_fw[1] == cn:
                    tx_wave_global[(reg_key, cn, ak_fw[0])] = fw_arr

        for wz_name, _, _, _, _ in wz_cfgs:
            classification_results[reg_key][wz_name] = {}
            ell_ev = wz_ev_obs[wz_name]["ell_ev"]
            s_cls_rows = [
                {
                    "eval_slot_idx": n,
                    "eval_plate_rank": int(p_idx_ev[n]),
                    "true_digit": int(y_ev[n]),
                    "is_ambig": int(amb_ev[n]),
                    "is_lowfreq": int(lowfreq_ev[n]),
                }
                for n in range(len(y_ev))
            ]
            for cn, ch_ev in ch_ev_by_name.items():
                arms_out_d: Dict[str, Dict[str, object]] = {}
                arm_specs_ev = [
                    ("D0_Analog16_JointWZ", 0, None, None, [], False, False),
                    ("D1_Hard4Bit_CalibratedJoint_8p8", 8, cb10_84, rb["T_d1"], PROT_COORDS_8, True, False),
                    ("D3b_PartnerBlind16_8p8", 8, cb16_84, rb["T_d3b"], PROT_COORDS_8, True, False),
                    ("P2u_UnorderedPair16_8p8", 8, cb16_84, rb["T_p2u"], PROT_COORDS_8, True, False),
                    ("P2o_OrderedPartner16_8p8", 8, cb16_84, rb["T_p2o"], PROT_COORDS_8, True, False),
                    ("D2c_SoftHammingSuperpos_8p8", 8, cb10_84, rb["T_d1"], PROT_COORDS_8, True, True),
                    ("D1_NR16_FullDigital_16p0", 16, cb10_nr16, rb["T_d1"], list(range(16)), False, False),
                    ("Q2o_NR16_Ordered100_16p0", 16, cb100_nr16, rb["T_q2o"], list(range(16)), False, False),
                    ("Q8_NR16_OrdPairConf190_16p0", 16, cb190_nr16, rb["T_q8"], list(range(16)), False, False),
                ]

                for ak, d_prot, cb_a, Tm_a, coords_a, is_8p8, is_cont in arm_specs_ev:
                    lpa = locked_rx_all[f"{reg_key}__{wz_name}__{cn}__{ak}"]
                    ep_b = float(lpa["E_prot"])
                    tx_cur = frozen_waveforms[(ak, cn)]
                    e_err = float(np.max(np.abs(np.sum(tx_cur ** 2, axis=1) - 16.0)))
                    assert e_err < 1e-11

                    if d_prot == 0:
                        pev = joint_fuse(v16_e[cn], np.zeros((len(y_ev), 10)), ell_ev, eval_pool, ch_ev, 0.0, lpa["c_wz"], 1.0, False)  # type: ignore[index]
                    elif is_cont:
                        vc = v8_e[(cn, ep_b)]  # type: ignore[index]
                        yp_e = ch_ev["H"][:, PROT_COORDS_8] * tx_cur[:, PROT_COORDS_8] + ch_ev["noise"][:, PROT_COORDS_8]
                        ll_e = cont8_ll(yp_e, ch_ev["H"][:, PROT_COORDS_8], ch_ev["sigma"], rb["u_d2c_oof"], ep_b)  # type: ignore[arg-type]
                        pev = joint_fuse(vc, ll_e, ell_ev, eval_pool, ch_ev, lpa["a_dig"], lpa["c_wz"], lpa["T_post"], False)
                    else:
                        vc = v8_e[(cn, ep_b)] if is_8p8 else None  # type: ignore[index]
                        ll_e = discrete_ll(m_ev_by_arm[ak], cb_a, Tm_a, ch_ev, coords_a, ep_b)  # type: ignore[arg-type]
                        pev = joint_fuse(vc, ll_e, ell_ev, eval_pool, ch_ev, lpa["a_dig"], lpa["c_wz"], lpa["T_post"], False)

                    pred = pev.argmax(1)
                    conf_v = pev.max(1)
                    corr = (pred == y_ev).astype(np.float64)
                    nll_v = -np.log(np.clip(pev[np.arange(len(y_ev)), y_ev], 1e-12, 1.0))
                    corr_vecs_global[(reg_key, wz_name, cn, ak)] = corr
                    nll_vecs_global[(reg_key, wz_name, cn, ak)] = nll_v
                    pev_global[(reg_key, wz_name, cn, ak)] = pev

                    cn_short = "c0" if cn == "C0_AWGN" else "c1"
                    sh_slot = ak.split("_")[0] + ("_NR16" if "NR16" in ak else "")
                    for n in range(len(y_ev)):
                        s_cls_rows[n][f"pred_{cn_short}_{sh_slot}"] = int(pred[n])
                        s_cls_rows[n][f"conf_{cn_short}_{sh_slot}"] = float(conf_v[n])

                    if reg_key in ("REG1_HomogHorizBlur", "REG2_HeterogLocalStrokeOcc_Intact") and wz_name == "WZ2_MatchedOrthoVert" and cn == "C1_Fading_BurstErasure" and ak in render_arms_part_b:
                        vc8 = v8_e[(cn, ep_b)]  # type: ignore[index]
                        saved_eval_for_part_b[(reg_key, ak)] = {"p_ev": pev, "zi_ev": vc8["zm8_ev"], "se_ev": vc8["sige8_ev"], "amb_ev": amb_ev, "tx_ev_d": tx_ev_d}  # type: ignore[dict-item]

                    ov_e, ov_l, ov_h = r020_exp2.plate_cluster_ratio_ci(corr, all_ones, p_idx_ev, w_boot)
                    am_e, am_l, am_h = r020_exp2.plate_cluster_ratio_ci(corr * amb_ev, amb_ev.astype(np.float64), p_idx_ev, w_boot)
                    lf_e, _, _ = r020_exp2.plate_cluster_ratio_ci(corr * lowfreq_ev, lowfreq_ev.astype(np.float64), p_idx_ev, w_boot)
                    pem = float(np.mean([np.all(pred[offsets_ev[m] : offsets_ev[m + 1]] == y_ev[offsets_ev[m] : offsets_ev[m + 1]]) for m in range(n_plates_ev)]))
                    ece10_val = r020_exp2.compute_ece10(pev, y_ev)
                    arm_role = "exploratory_untruncated_16p0_diagnostic" if ak == "Q2o_NR16_Ordered100_16p0" else "preregistered_primary_panel"

                    rec = {
                        "source_regime": reg_key,
                        "wz_regime": wz_name,
                        "channel": cn,
                        "arm": ak,
                        "arm_role": arm_role,
                        "protected_dims": d_prot,
                        "visual_dims": 16 - d_prot,
                        "wz0_frozen_E_prot": ep_b,
                        "max_slot_energy_err": e_err,
                        "n_plates": n_plates_ev,
                        "n_slots_overall": int(len(y_ev)),
                        "n_slots_high_ambiguity": int(np.sum(amb_ev)),
                        "overall_top1_pct": ov_e,
                        "overall_top1_ci95_lo": ov_l,
                        "overall_top1_ci95_hi": ov_h,
                        "high_src_ambiguity_top1_pct": am_e,
                        "high_src_ambiguity_ci95_lo": am_l,
                        "high_src_ambiguity_ci95_hi": am_h,
                        "lowfreq_689_top1_pct": lf_e,
                        "plate_exact_match_pct": 100.0 * pem,
                        "nll_10class_nats": float(np.mean(nll_v)),
                        "ece_10bin_pct": ece10_val,
                    }
                    cls_rows.append(rec)
                    arms_out_d[ak] = rec

                # Per-plate split ledger row
                for m in range(n_plates_ev):
                    s0, s1 = int(offsets_ev[m]), int(offsets_ev[m + 1])
                    am_m = amb_ev[s0:s1]
                    lf_m = lowfreq_ev[s0:s1]
                    prow: Dict[str, object] = {
                        "wz_regime": wz_name,
                        "channel": cn,
                        "eval_plate_rank": m,
                        "plate_len": int(eval_pool["plate_lens"][m]),
                        "n_ambig": int(np.sum(am_m)),
                        "n_lowfreq": int(np.sum(lf_m)),
                    }
                    for ak, _, _, _, _, _, _ in arm_specs_ev:
                        sh = ak.split("_")[0] + ("_NR16" if "NR16" in ak else "")
                        cv = corr_vecs_global[(reg_key, wz_name, cn, ak)][s0:s1]
                        prow[f"c_all_{sh}"] = int(np.sum(cv))
                        prow[f"c_amb_{sh}"] = int(np.sum(cv[am_m]))
                        prow[f"c_lf_{sh}"] = int(np.sum(cv[lf_m]))
                        prow[f"nll_{sh}"] = float(np.sum(nll_vecs_global[(reg_key, wz_name, cn, ak)][s0:s1]))
                    plate_cls_by_reg[reg_key].append(prow)

                # Paired bootstrap comparisons within `(reg_key, wz_name, cn)`
                pdiffs_c = {}
                for cand_a in ("P2u_UnorderedPair16_8p8", "P2o_OrderedPartner16_8p8", "D3b_PartnerBlind16_8p8", "D2c_SoftHammingSuperpos_8p8", "Q2o_NR16_Ordered100_16p0", "Q8_NR16_OrdPairConf190_16p0"):
                    for ref_a in ("D1_Hard4Bit_CalibratedJoint_8p8", "D3b_PartnerBlind16_8p8", "D1_NR16_FullDigital_16p0"):
                        if cand_a == ref_a:
                            continue
                        d_ov = r020_exp2.plate_cluster_paired_diff_ci(corr_vecs_global[(reg_key, wz_name, cn, cand_a)], corr_vecs_global[(reg_key, wz_name, cn, ref_a)], all_bool, p_idx_ev, w_boot)
                        d_am = r020_exp2.plate_cluster_paired_diff_ci(corr_vecs_global[(reg_key, wz_name, cn, cand_a)], corr_vecs_global[(reg_key, wz_name, cn, ref_a)], amb_ev, p_idx_ev, w_boot)
                        pdiffs_c[f"{cand_a}__minus__{ref_a}"] = {
                            "delta_overall_pp": d_ov[0], "delta_overall_ci95": [d_ov[1], d_ov[2]],
                            "delta_high_src_ambiguity_pp": d_am[0], "delta_high_src_ambiguity_ci95": [d_am[1], d_am[2]],
                        }
                classification_results[reg_key][wz_name][cn] = {"arms": arms_out_d, "paired_bootstrap_comparisons": pdiffs_c}
            slot_cls_by_reg_wz[(reg_key, wz_name)] = s_cls_rows

        print(
            f"  [R023-EXP2 Part A {reg_key} {selected_wz_target} C1 Ambig]: "
            f"D1={classification_results[reg_key][selected_wz_target]['C1_Fading_BurstErasure']['arms']['D1_Hard4Bit_CalibratedJoint_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"D3b_Blind={classification_results[reg_key][selected_wz_target]['C1_Fading_BurstErasure']['arms']['D3b_PartnerBlind16_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"P2u={classification_results[reg_key][selected_wz_target]['C1_Fading_BurstErasure']['arms']['P2u_UnorderedPair16_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"P2o={classification_results[reg_key][selected_wz_target]['C1_Fading_BurstErasure']['arms']['P2o_OrderedPartner16_8p8']['high_src_ambiguity_top1_pct']:.2f}% | "
            f"Q2o_NR16={classification_results[reg_key][selected_wz_target]['C1_Fading_BurstErasure']['arms']['Q2o_NR16_Ordered100_16p0']['high_src_ambiguity_top1_pct']:.2f}%",
            flush=True,
        )

    # Verify full physical waveform AND full `(2718, 10)` posterior matrix bit-identity (`np.array_equal`)
    # across ALL 5 partner-blind schemes (`D0, D1, D3b_PartnerBlind16, D2c, D1_NR16`) between `REG2` & `REG3`!
    for cn in ("C0_AWGN", "C1_Fading_BurstErasure"):
        for pb_arm in (
            "D0_Analog16_JointWZ",
            "D1_Hard4Bit_CalibratedJoint_8p8",
            "D3b_PartnerBlind16_8p8",
            "D2c_SoftHammingSuperpos_8p8",
            "D1_NR16_FullDigital_16p0",
        ):
            assert np.array_equal(
                tx_wave_global[("REG2_HeterogLocalStrokeOcc_Intact", cn, pb_arm)],
                tx_wave_global[("REG3_HeterogLocalStrokeOcc_RandPartner", cn, pb_arm)],
            ), f"Partner-blind TX waveform invariance violated on {pb_arm}!"
            for wz_n, _, _, _, _ in wz_cfgs:
                assert np.array_equal(
                    pev_global[("REG2_HeterogLocalStrokeOcc_Intact", wz_n, cn, pb_arm)],
                    pev_global[("REG3_HeterogLocalStrokeOcc_RandPartner", wz_n, cn, pb_arm)],
                ), f"Partner-blind posterior matrix invariance violated on {pb_arm}!"
                assert np.array_equal(
                    corr_vecs_global[("REG2_HeterogLocalStrokeOcc_Intact", wz_n, cn, pb_arm)],
                    corr_vecs_global[("REG3_HeterogLocalStrokeOcc_RandPartner", wz_n, cn, pb_arm)],
                ), f"Partner-blind correctness invariance violated on {pb_arm}!"

    # Causal Cross-Regime Contrasts (`REG2 - REG1` on fixed high-ambiguity AND overall, plus `REG2_Intact - REG3_RandPartner`)
    amb_reg1 = eval_inputs_by_reg["REG1_HomogHorizBlur"]["amb_ev"]  # type: ignore[assignment]
    amb_reg2 = eval_inputs_by_reg["REG2_HeterogLocalStrokeOcc_Intact"]["amb_ev"]  # type: ignore[assignment]

    def plate_cluster_diff_of_ratios_ci(
        num2: np.ndarray,
        mask2: np.ndarray,
        num1: np.ndarray,
        mask1: np.ndarray,
    ) -> Tuple[float, float, float]:
        m2 = mask2.astype(np.float64)
        m1 = mask1.astype(np.float64)
        pn2 = np.bincount(p_idx_ev, weights=num2 * m2, minlength=n_plates_ev)
        pd2 = np.bincount(p_idx_ev, weights=m2, minlength=n_plates_ev)
        pn1 = np.bincount(p_idx_ev, weights=num1 * m1, minlength=n_plates_ev)
        pd1 = np.bincount(p_idx_ev, weights=m1, minlength=n_plates_ev)
        est = 100.0 * (float(pn2.sum() / max(pd2.sum(), 1.0)) - float(pn1.sum() / max(pd1.sum(), 1.0)))
        b2 = 100.0 * (w_boot @ pn2) / np.maximum(w_boot @ pd2, 1.0)
        b1 = 100.0 * (w_boot @ pn1) / np.maximum(w_boot @ pd1, 1.0)
        lo, hi = np.quantile(b2 - b1, [0.025, 0.975])
        return est, float(lo), float(hi)

    causal_partner_contrasts: Dict[str, object] = {}
    for wz_n in ("WZ1_WeakOrthoVert", "WZ2_MatchedOrthoVert"):
        causal_partner_contrasts[wz_n] = {}
        for cn in ("C0_AWGN", "C1_Fading_BurstErasure"):
            g_reg2 = corr_vecs_global[("REG2_HeterogLocalStrokeOcc_Intact", wz_n, cn, selected_partner_arm)] - corr_vecs_global[("REG2_HeterogLocalStrokeOcc_Intact", wz_n, cn, "D3b_PartnerBlind16_8p8")]
            g_reg1 = corr_vecs_global[("REG1_HomogHorizBlur", wz_n, cn, selected_partner_arm)] - corr_vecs_global[("REG1_HomogHorizBlur", wz_n, cn, "D3b_PartnerBlind16_8p8")]
            int_vs_rand_p = corr_vecs_global[("REG2_HeterogLocalStrokeOcc_Intact", wz_n, cn, selected_partner_arm)] - corr_vecs_global[("REG3_HeterogLocalStrokeOcc_RandPartner", wz_n, cn, selected_partner_arm)]
            int_vs_rand_q2 = corr_vecs_global[("REG2_HeterogLocalStrokeOcc_Intact", wz_n, cn, "Q2o_NR16_Ordered100_16p0")] - corr_vecs_global[("REG3_HeterogLocalStrokeOcc_RandPartner", wz_n, cn, "Q2o_NR16_Ordered100_16p0")]

            c_het_hom_amb = plate_cluster_diff_of_ratios_ci(g_reg2, amb_reg2, g_reg1, amb_reg1)
            c_het_hom_ov = r020_exp2.plate_cluster_paired_diff_ci(g_reg2, g_reg1, all_bool, p_idx_ev, w_boot)
            c_ir_ov = r020_exp2.plate_cluster_paired_diff_ci(int_vs_rand_p, np.zeros_like(int_vs_rand_p), all_bool, p_idx_ev, w_boot)
            c_ir_am = r020_exp2.plate_cluster_paired_diff_ci(int_vs_rand_p, np.zeros_like(int_vs_rand_p), amb_reg2, p_idx_ev, w_boot)
            c_q2_am = r020_exp2.plate_cluster_paired_diff_ci(int_vs_rand_q2, np.zeros_like(int_vs_rand_q2), amb_reg2, p_idx_ev, w_boot)
            causal_partner_contrasts[wz_n][cn] = {
                "G_heterog_minus_G_homog_ambig_pp": c_het_hom_amb[0],
                "G_heterog_minus_G_homog_ambig_ci95": [c_het_hom_amb[1], c_het_hom_amb[2]],
                "G_heterog_minus_G_homog_overall_pp": c_het_hom_ov[0],
                "G_heterog_minus_G_homog_overall_ci95": [c_het_hom_ov[1], c_het_hom_ov[2]],
                "Pstar_intact_minus_randpartner_overall_pp": c_ir_ov[0],
                "Pstar_intact_minus_randpartner_overall_ci95": [c_ir_ov[1], c_ir_ov[2]],
                "Pstar_intact_minus_randpartner_ambig_pp": c_ir_am[0],
                "Pstar_intact_minus_randpartner_ambig_ci95": [c_ir_am[1], c_ir_am[2]],
                "Q2o_NR16_intact_minus_randpartner_ambig_pp": c_q2_am[0],
                "Q2o_NR16_intact_minus_randpartner_ambig_ci95": [c_q2_am[1], c_q2_am[2]],
            }

    # =========================================================================
    # Step 5: Part B — Crossed Fixed-Pixel 3-Reader Selective Risk (`AURC_[0.4, 1.0]` & `eAURC_[0.4, 1.0]`)
    # =========================================================================
    # STRICT EXCLUSIVE-ROLE ASSERTION: `Reader_Blind_Eval` had ZERO forward calls in Phase A and Part A!
    assert blind_eval_call_counter["calls"] == 0, (
        f"Reader_Blind_Eval exclusivity violated: called {blind_eval_call_counter['calls']} times before Part B!"
    )
    print("[R023-EXP2 Part B] Verified 0 upstream calls to Reader_Blind_Eval -> Running Crossed Fixed-Pixel 3-Reader Selective Risk (10,000-draw bootstrap)...", flush=True)
    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    archived_part_b_pixels: Dict[str, np.ndarray] = {}
    for reg_k in ("REG1_HomogHorizBlur", "REG2_HeterogLocalStrokeOcc_Intact"):
        for ak in render_arms_part_b:
            sv = saved_eval_for_part_b[(reg_k, ak)]
            pev, zie, see = sv["p_ev"], sv["zi_ev"], sv["se_ev"]
            lpb = locked_part_b_params[f"{reg_k}__{ak}"]
            ent_e = r022_exp2.posterior_entropy_nats(pev)
            gam_g3 = float(lpb["G3_gamma_max"]) * np.clip(1.0 - ent_e / float(lpb["G3_H_cut"]), 0.0, 1.0)
            for g_name, g_vec in (
                ("G0_StaticGamma1p00", np.ones(len(y_ev))),
                ("G3_EntropyGated", gam_g3),
                ("G1_StrongGamma1p60", np.full(len(y_ev), 1.60)),
            ):
                z_lat = r022_exp2.sample_diffusion_10class_vec_gamma(score_nat10, zie, see, pev, g_vec)
                archived_part_b_pixels[f"{reg_k}__{ak}__{g_name}"] = render_fixed_rgb_f32_from_latents(z_lat, nets_r001[2])

    part_b_npz_path = RAW_OUT_DIR / "reconstructed_rgb_part_b_dev_eval.npz"
    if part_b_npz_path.exists():
        os.chmod(part_b_npz_path, 0o600)
        part_b_npz_path.unlink()
    np.savez_compressed(part_b_npz_path, **archived_part_b_pixels)
    os.chmod(part_b_npz_path, 0o400)
    assert stat.S_IMODE(part_b_npz_path.stat().st_mode) == 0o400
    part_b_npz_sha256 = r020_exp2.sha256_file(part_b_npz_path)
    print(
        f"[R023-EXP2 Part B] Archived & sealed 0o400 {len(archived_part_b_pixels)} fixed generated pixel sets "
        f"(sha256={part_b_npz_sha256[:16]}...)",
        flush=True,
    )

    aurc_rows: List[Dict[str, object]] = []
    part_b_summary: Dict[str, object] = {}
    slot_aurc_ledgers: Dict[str, List[Dict[str, object]]] = {}
    slot_psnr_ledgers: Dict[str, List[Dict[str, object]]] = {}

    for reg_k in ("REG1_HomogHorizBlur", "REG2_HeterogLocalStrokeOcc_Intact"):
        part_b_summary[reg_k] = {"arms": {}, "paired_contrasts": {}}
        amb_r = saved_eval_for_part_b[(reg_k, "D1_Hard4Bit_CalibratedJoint_8p8")]["amb_ev"]
        s_ledger = [
            {"eval_slot_idx": n, "eval_plate_rank": int(p_idx_ev[n]), "true_digit": int(y_ev[n]), "is_ambig": int(amb_r[n])}
            for n in range(len(y_ev))
        ]
        s_psnr_ledger = [
            {"eval_slot_idx": n, "eval_plate_rank": int(p_idx_ev[n]), "true_digit": int(y_ev[n]), "is_ambig": int(amb_r[n])}
            for n in range(len(y_ev))
        ]
        err_cache: Dict[Tuple[str, str], np.ndarray] = {}
        corr_pix_cache: Dict[Tuple[str, str], np.ndarray] = {}
        score_cache: Dict[Tuple[str, str, str], np.ndarray] = {}
        psnr_cache: Dict[Tuple[str, str], float] = {}
        psnr_vec_cache: Dict[Tuple[str, str], np.ndarray] = {}

        for ak in render_arms_part_b:
            sv = saved_eval_for_part_b[(reg_k, ak)]
            pev, txd = sv["p_ev"], sv["tx_ev_d"]
            lpb = locked_part_b_params[f"{reg_k}__{ak}"]

            s_disc = np.clip(pev.max(axis=1), 1e-12, 1.0)
            s_disc_cubed = np.power(s_disc, 3.0)
            al_j = float(lpb["S_joint_alpha_disc"])
            atag = ak.split("_")[0]
            part_b_summary[reg_k]["arms"][ak] = {}  # type: ignore[index]

            for g_name in ("G0_StaticGamma1p00", "G3_EntropyGated", "G1_StrongGamma1p60"):
                gtag = g_name.split("_")[0]
                rgb_fixed = archived_part_b_pixels[f"{reg_k}__{ak}__{g_name}"]
                # 1) Ground-truth pixel error & clean-vs-recon PSNR judged EXCLUSIVELY by `reader_blind_eval` on archived pixels!
                ev_b = judge_archived_pixels_blind_eval(rgb_fixed, txd["x_float"], reader_blind_eval)  # type: ignore[index]
                pb_eval = softmax(ev_b["logits_blind"], axis=1)
                pix_corr = (pb_eval.argmax(1) == y_ev).astype(np.float64)
                pix_err = 1.0 - pix_corr
                psnr_vec = ev_b["psnr"]
                psnr_mean = float(np.mean(psnr_vec))
                err_cache[(ak, g_name)] = pix_err
                corr_pix_cache[(ak, g_name)] = pix_corr
                psnr_cache[(ak, g_name)] = psnr_mean
                psnr_vec_cache[(ak, g_name)] = psnr_vec

                # 2) Image-side confidence score computed EXCLUSIVELY by independent `reader_ocr_scorer` on the EXACT same archived pixels!
                p_ocr = ocr_scorer_probs_from_rgb_f32(rgb_fixed)
                s_ocr = np.clip(p_ocr.max(axis=1), 1e-12, 1.0)
                s_joint = np.exp(al_j * np.log(s_disc) + (1.0 - al_j) * np.log(s_ocr))

                for n in range(len(y_ev)):
                    s_ledger[n][f"err_{atag}_{gtag}"] = int(pix_err[n])
                    s_ledger[n][f"socr_{atag}_{gtag}"] = float(s_ocr[n])
                    s_psnr_ledger[n][f"psnr_{atag}_{gtag}"] = float(psnr_vec[n])
                if gtag == "G1":
                    for n in range(len(y_ev)):
                        s_ledger[n][f"sdisc_{atag}"] = float(s_disc[n])

                scores_map = {
                    "S_disc": s_disc,
                    "S_ocr": s_ocr,
                    "S_joint": s_joint,
                    "S_disc_cubed_NegCtrl": s_disc_cubed,
                }
                g_dict = {}
                for sc_name, sc_vec in scores_map.items():
                    score_cache[(ak, g_name, sc_name)] = sc_vec
                    a_all, a_all_l, a_all_h, ea_all, ea_all_l, ea_all_h = plate_cluster_aurc_boot_ci(pix_err, sc_vec, p_idx_ev, offsets_ev, None)
                    a_amb, a_amb_l, a_amb_h, ea_amb, ea_amb_l, ea_amb_h = plate_cluster_aurc_boot_ci(pix_err, sc_vec, p_idx_ev, offsets_ev, amb_r)
                    sc_clipped = np.clip(sc_vec, 0.0, 1.0)
                    ece_bin, brier_bin = binary_calibration_stats(sc_clipped, pix_corr)
                    signed_bias_pct = 100.0 * float(np.mean(sc_clipped - pix_corr))

                    r_row = {
                        "source_regime": reg_k,
                        "wz_regime": "WZ2_MatchedOrthoVert",
                        "channel": "C1_Fading_BurstErasure",
                        "arm": ak,
                        "render_policy": g_name,
                        "acceptance_score": sc_name,
                        "full_cov_blind_pixel_acc_overall_pct": 100.0 * float(np.mean(pix_corr)),
                        "full_cov_blind_pixel_acc_ambig_pct": 100.0 * float(np.mean(pix_corr[amb_r])),
                        "psnr_vs_clean_db": psnr_mean,
                        "aurc_0p4_1p0_overall_pct": a_all,
                        "aurc_0p4_1p0_overall_ci95_lo": a_all_l,
                        "aurc_0p4_1p0_overall_ci95_hi": a_all_h,
                        "eaurc_0p4_1p0_overall_pct": ea_all,
                        "eaurc_0p4_1p0_overall_ci95_lo": ea_all_l,
                        "eaurc_0p4_1p0_overall_ci95_hi": ea_all_h,
                        "aurc_0p4_1p0_ambig_pct": a_amb,
                        "aurc_0p4_1p0_ambig_ci95_lo": a_amb_l,
                        "aurc_0p4_1p0_ambig_ci95_hi": a_amb_h,
                        "eaurc_0p4_1p0_ambig_pct": ea_amb,
                        "eaurc_0p4_1p0_ambig_ci95_lo": ea_amb_l,
                        "eaurc_0p4_1p0_ambig_ci95_hi": ea_amb_h,
                        "pixel_correctness_signed_bias_pct": signed_bias_pct,
                        "pixel_correctness_ece10_pct": ece_bin,
                        "pixel_correctness_brier": brier_bin,
                    }
                    aurc_rows.append(r_row)
                    g_dict[sc_name] = r_row

                # Assert exact monotone-recalibration invariance (`S_disc` vs `S_disc^3` -> `0.0` AURC/eAURC drift,
                # while signed pixel calibration bias shifts by >= 10.0 pp across all 24 cells!)
                assert abs(g_dict["S_disc"]["aurc_0p4_1p0_overall_pct"] - g_dict["S_disc_cubed_NegCtrl"]["aurc_0p4_1p0_overall_pct"]) == 0.0
                assert abs(g_dict["S_disc"]["eaurc_0p4_1p0_overall_pct"] - g_dict["S_disc_cubed_NegCtrl"]["eaurc_0p4_1p0_overall_pct"]) == 0.0
                assert abs(g_dict["S_disc"]["pixel_correctness_signed_bias_pct"] - g_dict["S_disc_cubed_NegCtrl"]["pixel_correctness_signed_bias_pct"]) >= 10.0
                part_b_summary[reg_k]["arms"][ak][g_name] = g_dict  # type: ignore[index]

        slot_aurc_ledgers[reg_k] = s_ledger
        slot_psnr_ledgers[reg_k] = s_psnr_ledger

        fc_g1_g0 = r020_exp2.plate_cluster_paired_diff_ci(
            corr_pix_cache[(selected_partner_arm, "G1_StrongGamma1p60")],
            corr_pix_cache[(selected_partner_arm, "G0_StaticGamma1p00")],
            all_bool, p_idx_ev, w_boot,
        )
        fc_g1_g3 = r020_exp2.plate_cluster_paired_diff_ci(
            corr_pix_cache[(selected_partner_arm, "G1_StrongGamma1p60")],
            corr_pix_cache[(selected_partner_arm, "G3_EntropyGated")],
            all_bool, p_idx_ev, w_boot,
        )
        ps_g1_g0 = r020_exp2.plate_cluster_paired_diff_ci(
            psnr_vec_cache[(selected_partner_arm, "G1_StrongGamma1p60")],
            psnr_vec_cache[(selected_partner_arm, "G0_StaticGamma1p00")],
            all_bool, p_idx_ev, w_boot, scale=1.0,
        )
        ps_g1_g3 = r020_exp2.plate_cluster_paired_diff_ci(
            psnr_vec_cache[(selected_partner_arm, "G1_StrongGamma1p60")],
            psnr_vec_cache[(selected_partner_arm, "G3_EntropyGated")],
            all_bool, p_idx_ev, w_boot, scale=1.0,
        )

        # Decisive Fixed-Pixel & Rendering Contrasts on `selected_partner_arm`
        p_contrasts = {
            "full_cov_acc_G1_minus_G0_overall": {"delta_pp": fc_g1_g0[0], "ci95": [fc_g1_g0[1], fc_g1_g0[2]]},
            "full_cov_acc_G1_minus_G3_overall": {"delta_pp": fc_g1_g3[0], "ci95": [fc_g1_g3[1], fc_g1_g3[2]]},
            "rendering_G1_minus_G0_under_S_disc_overall": plate_cluster_paired_aurc_diff_ci(
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_disc")],
                err_cache[(selected_partner_arm, "G0_StaticGamma1p00")], score_cache[(selected_partner_arm, "G0_StaticGamma1p00", "S_disc")],
                offsets_ev, None,
            ),
            "rendering_G1_minus_G3_under_S_disc_overall": plate_cluster_paired_aurc_diff_ci(
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_disc")],
                err_cache[(selected_partner_arm, "G3_EntropyGated")], score_cache[(selected_partner_arm, "G3_EntropyGated", "S_disc")],
                offsets_ev, None,
            ),
            "fixed_pixel_G1_S_disc_minus_S_ocr_overall": plate_cluster_paired_aurc_diff_ci(
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_disc")],
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_ocr")],
                offsets_ev, None,
            ),
            "fixed_pixel_G1_S_disc_minus_S_ocr_ambig": plate_cluster_paired_aurc_diff_ci(
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_disc")],
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_ocr")],
                offsets_ev, amb_r,
            ),
            "fixed_pixel_G1_S_joint_minus_S_ocr_overall": plate_cluster_paired_aurc_diff_ci(
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_joint")],
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_ocr")],
                offsets_ev, None,
            ),
            "fixed_pixel_G1_S_joint_minus_S_disc_overall": plate_cluster_paired_aurc_diff_ci(
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_joint")],
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_disc")],
                offsets_ev, None,
            ),
            "encoder_uncertainty_G1_S_disc_Pstar_minus_D1_overall": plate_cluster_paired_aurc_diff_ci(
                err_cache[(selected_partner_arm, "G1_StrongGamma1p60")], score_cache[(selected_partner_arm, "G1_StrongGamma1p60", "S_disc")],
                err_cache[("D1_Hard4Bit_CalibratedJoint_8p8", "G1_StrongGamma1p60")], score_cache[("D1_Hard4Bit_CalibratedJoint_8p8", "G1_StrongGamma1p60", "S_disc")],
                offsets_ev, None,
            ),
            "delta_psnr_G1_minus_G0_db": psnr_cache[(selected_partner_arm, "G1_StrongGamma1p60")] - psnr_cache[(selected_partner_arm, "G0_StaticGamma1p00")],
            "delta_psnr_G1_minus_G0_ci95": [ps_g1_g0[1], ps_g1_g0[2]],
            "delta_psnr_G1_minus_G3_db": psnr_cache[(selected_partner_arm, "G1_StrongGamma1p60")] - psnr_cache[(selected_partner_arm, "G3_EntropyGated")],
            "delta_psnr_G1_minus_G3_ci95": [ps_g1_g3[1], ps_g1_g3[2]],
        }
        part_b_summary[reg_k]["paired_contrasts"] = p_contrasts  # type: ignore[index]

    # Evaluate Preregistered Confirmatory Gates `H2a_R023` & `H2b_R023` (Enforcing EVERY Preregistered Clause!)
    h2a_pass = True
    h2a_details = {}
    for cn in ("C0_AWGN", "C1_Fading_BurstErasure"):
        pd_t = classification_results["REG2_HeterogLocalStrokeOcc_Intact"][selected_wz_target][cn]["paired_bootstrap_comparisons"]  # type: ignore[index]
        cc_t = causal_partner_contrasts[selected_wz_target][cn]  # type: ignore[index]
        vs_d1 = pd_t[f"{selected_partner_arm}__minus__D1_Hard4Bit_CalibratedJoint_8p8"]
        vs_pb = pd_t[f"{selected_partner_arm}__minus__D3b_PartnerBlind16_8p8"]
        ch_ok = (
            vs_d1["delta_high_src_ambiguity_pp"] >= 2.00 and vs_d1["delta_high_src_ambiguity_ci95"][0] > 0.0
            and vs_pb["delta_high_src_ambiguity_pp"] >= 2.00 and vs_pb["delta_high_src_ambiguity_ci95"][0] > 0.0
            and vs_d1["delta_overall_ci95"][0] > -0.50 and vs_pb["delta_overall_ci95"][0] > -0.50
            and cc_t["G_heterog_minus_G_homog_ambig_ci95"][0] > 0.0
            and cc_t["Pstar_intact_minus_randpartner_ambig_ci95"][0] > 0.0
        )
        if not ch_ok:
            h2a_pass = False
        h2a_details[cn] = {"passed_channel": bool(ch_ok), "vs_D1": vs_d1, "vs_PartnerBlind16": vs_pb, "causal_contrasts": cc_t}

    def eval_h2b_regime_subgates(p_c: Dict[str, object]) -> Tuple[bool, bool, bool]:
        r_ok = bool(
            p_c["full_cov_acc_G1_minus_G0_overall"]["ci95"][0] > 0.0  # type: ignore[index]
            and p_c["full_cov_acc_G1_minus_G3_overall"]["ci95"][0] > 0.0  # type: ignore[index]
            and p_c["rendering_G1_minus_G0_under_S_disc_overall"]["delta_aurc_ci95"][1] < 0.0  # type: ignore[index]
            and p_c["rendering_G1_minus_G3_under_S_disc_overall"]["delta_aurc_ci95"][1] < 0.0  # type: ignore[index]
            and float(p_c["delta_psnr_G1_minus_G0_db"]) >= 0.0  # type: ignore[arg-type]
            and float(p_c["delta_psnr_G1_minus_G3_db"]) >= 0.0  # type: ignore[arg-type]
        )
        k_ok = bool(
            p_c["fixed_pixel_G1_S_disc_minus_S_ocr_overall"]["delta_aurc_0p4_1p0_pp"] <= -0.80  # type: ignore[index]
            and p_c["fixed_pixel_G1_S_disc_minus_S_ocr_overall"]["delta_aurc_ci95"][1] < 0.0  # type: ignore[index]
            and p_c["fixed_pixel_G1_S_disc_minus_S_ocr_overall"]["delta_eaurc_0p4_1p0_pp"] <= -0.80  # type: ignore[index]
            and p_c["fixed_pixel_G1_S_disc_minus_S_ocr_overall"]["delta_eaurc_ci95"][1] < 0.0  # type: ignore[index]
            and p_c["fixed_pixel_G1_S_disc_minus_S_ocr_ambig"]["delta_aurc_0p4_1p0_pp"] <= -0.80  # type: ignore[index]
            and p_c["fixed_pixel_G1_S_disc_minus_S_ocr_ambig"]["delta_aurc_ci95"][1] < 0.0  # type: ignore[index]
            and p_c["fixed_pixel_G1_S_disc_minus_S_ocr_ambig"]["delta_eaurc_0p4_1p0_pp"] <= -0.80  # type: ignore[index]
            and p_c["fixed_pixel_G1_S_disc_minus_S_ocr_ambig"]["delta_eaurc_ci95"][1] < 0.0  # type: ignore[index]
            and p_c["encoder_uncertainty_G1_S_disc_Pstar_minus_D1_overall"]["delta_eaurc_ci95"][1] < 0.0  # type: ignore[index]
        )
        return r_ok, k_ok, bool(r_ok and k_ok)

    pb_reg2_c = part_b_summary["REG2_HeterogLocalStrokeOcc_Intact"]["paired_contrasts"]  # type: ignore[index]
    pb_reg1_c = part_b_summary["REG1_HomogHorizBlur"]["paired_contrasts"]  # type: ignore[index]
    rend_ok, rank_ok, h2b_reg2_only = eval_h2b_regime_subgates(pb_reg2_c)
    rend_ok_reg1, rank_ok_reg1, h2b_reg1_only = eval_h2b_regime_subgates(pb_reg1_c)
    h2b_pass = bool(h2b_reg2_only and h2b_reg1_only)

    def write_csv_rows(path: Path, rows: List[Dict[str, object]], fmt: str = ".16e") -> None:
        fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            for r in rows:
                w.writerow({k: (format(float(v), fmt) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    write_csv_rows(out_dir / "dev_eval_partner_classification_arms.csv", cls_rows, ".16e")
    write_csv_rows(out_dir / "dev_eval_fixed_pixel_aurc_matrix.csv", aurc_rows, ".16e")
    write_csv_rows(out_dir / "plate_level_cls_reg1_homog.csv", plate_cls_by_reg["REG1_HomogHorizBlur"], ".14g")
    write_csv_rows(out_dir / "plate_level_cls_reg2_heterog_intact.csv", plate_cls_by_reg["REG2_HeterogLocalStrokeOcc_Intact"], ".14g")
    write_csv_rows(out_dir / "plate_level_cls_reg3_heterog_randpartner.csv", plate_cls_by_reg["REG3_HeterogLocalStrokeOcc_RandPartner"], ".14g")

    reg_short_map = {
        "REG1_HomogHorizBlur": "reg1",
        "REG2_HeterogLocalStrokeOcc_Intact": "reg2",
        "REG3_HeterogLocalStrokeOcc_RandPartner": "reg3",
    }
    wz_short_map = {
        "WZ0_None": "wz0",
        "WZ1_WeakOrthoVert": "wz1",
        "WZ2_MatchedOrthoVert": "wz2",
    }
    slot_cls_ledger_files = []
    for (rk_s, wzk_s), s_rows_cls in slot_cls_by_reg_wz.items():
        fname = f"slot_level_cls_{reg_short_map[rk_s]}_{wz_short_map[wzk_s]}.csv"
        write_csv_rows(out_dir / fname, s_rows_cls, ".16e")
        slot_cls_ledger_files.append(fname)

    write_csv_rows(out_dir / "slot_level_fixed_pixel_aurc_reg1.csv", slot_aurc_ledgers["REG1_HomogHorizBlur"], ".16e")
    write_csv_rows(out_dir / "slot_level_fixed_pixel_aurc_reg2.csv", slot_aurc_ledgers["REG2_HeterogLocalStrokeOcc_Intact"], ".16e")
    write_csv_rows(out_dir / "slot_level_fixed_pixel_psnr_reg1.csv", slot_psnr_ledgers["REG1_HomogHorizBlur"], ".16e")
    write_csv_rows(out_dir / "slot_level_fixed_pixel_psnr_reg2.csv", slot_psnr_ledgers["REG2_HeterogLocalStrokeOcc_Intact"], ".16e")

    fw_end = r022_exp2.verify_holdout_firewall()
    elapsed = time.time() - t0
    summary = {
        "round": "R023",
        "experiment_id": "R023-EXP2-PARTNER-DECISION-VALUE-AND-FIXED-PIXEL-3READER-AURC",
        "dataset_id": "DS-057-DevComparison",
        "compute_device": "CPU_0GPUh",
        "elapsed_wall_seconds": elapsed,
        "gpu_hours_used": 0.0,
        "holdout_firewall": {**fw_start, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "strict_pre_eval_lock_verified": True,
        "three_reader_role_separation_verified": {
            "comm_reader": "Reader_R001 (frozen R001 backbone)",
            "image_acceptance_scorer": "Reader_OCR_Scorer (DepthwiseSeparableWideSlotReader, dev_train + dev_cal T_ocr)",
            "pixel_error_evaluator": "Reader_Blind_Eval (IndependentBlindReader, zero Phase-A/Part-A calls & zero acceptance scoring)",
            "blind_eval_calls_before_part_b": 0,
            "blind_eval_calls_in_part_b": int(blind_eval_call_counter["calls"]),
        },
        "fixed_pixel_archive_integrity": {
            "archive_filename": "reconstructed_rgb_part_b_dev_eval.npz",
            "verified_archive_mode_octal": oct(stat.S_IMODE(part_b_npz_path.stat().st_mode)),
            "verified_archive_sha256": part_b_npz_sha256,
            "n_archived_sets": len(archived_part_b_pixels),
            "slots_per_set": int(len(y_ev)),
            "pixel_shape_per_set": [int(len(y_ev)), 3, 32, 32],
            "pixel_dtype": "float32",
        },
        "wz_blind_tx_and_partner_blind_reg2_reg3_invariance_verified": True,
        "granular_slot_cls_ledgers": slot_cls_ledger_files,
        "granular_slot_part_b_ledgers": [
            "slot_level_fixed_pixel_aurc_reg1.csv",
            "slot_level_fixed_pixel_aurc_reg2.csv",
            "slot_level_fixed_pixel_psnr_reg1.csv",
            "slot_level_fixed_pixel_psnr_reg2.csv",
        ],
        "source_regime_diagnostics_dev_eval": source_regime_diagnostics,
        "causal_partner_contrasts": causal_partner_contrasts,
        "preregistered_H2_R023_gates": {
            "selected_partner_arm": selected_partner_arm,
            "selected_wz_target": selected_wz_target,
            "H2a_partner_identity_beats_partner_blind_passed": bool(h2a_pass),
            "H2a_details": h2a_details,
            "H2b_decoupled_strong_render_and_disc_aurc_passed": bool(h2b_pass),
            "H2b_reg2_rendering_subgate_passed": bool(rend_ok),
            "H2b_reg2_fixed_pixel_ranking_subgate_passed": bool(rank_ok),
            "H2b_reg1_companion_rendering_subgate_passed": bool(rend_ok_reg1),
            "H2b_reg1_companion_ranking_subgate_passed": bool(rank_ok_reg1),
            "H2b_reg2_contrasts": pb_reg2_c,
            "H2b_reg1_companion_contrasts": pb_reg1_c,
        },
        "classification_results": classification_results,
        "fixed_pixel_selective_risk_part_b": part_b_summary,
    }
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R023-EXP2 COMPLETE] Elapsed={elapsed:.1f}s | H2a={h2a_pass} | H2b={h2b_pass} (rend_ok={rend_ok}, rank_ok={rank_ok})", flush=True)


if __name__ == "__main__":
    main()
