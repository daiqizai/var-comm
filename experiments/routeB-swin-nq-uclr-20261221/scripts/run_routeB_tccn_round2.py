"""Round-2 IEEE TCCN verification and symmetric baseline suite for Route B:
`Swin-NQ + 1-Step Bottleneck Latent Restorer (BLR) + Spatial-Variance Subband Routing`.

Preserves all Round-1 artifacts (`results_routeB_tccn_revision.json` and
`results_routeB_tccn_supplement.json`) unchanged while adding:
1. Uncertainty-free 36.65M primary `Ours_BLR_36M` (`tccn_ours_isodec_36m_nosigma.pt`)
   evaluated across all 7 AWGN SNRs, 4 QAM orders, Multi-CBR, nominal-N0, and
   single-checkpoint 3GPP multipath (zero Stage-2 fine-tuning).
2. Capacity-matched 36.65M `Swin_DeepJSCC_Q_16QAM_BLR`, `Swin_DeepJSCC_Q_64QAM_BLR`,
   and `Swin_VQ_16QAM_BLR` (all trained 6,600 steps on the identical image-batch
   and 55% AWGN / 25% SymInterleave / 20% Block schedule with uncertainty zeroed),
   plus VQ codebook perplexity / active-entry tracking across {1.1k, 2.2k, 4.4k, 6.6k}.
3. Balanced 1,500-step Stage-2 `Ours_BLR_Stage2_SymMix` (500 AWGN + 500 SymInterleave
   + 500 Routed-Block, warm-started from `Ours_BLR_36M`) solely for the 186k-param
   learned `SemHead` (`D'`) ablation without distribution bias against `A_sym`.
4. Exact physical `Matched-Eb/N0` (matched total frame energy) `Iso-Bit` benchmark
   alongside peak-PA-power-limited `Matched-Es/N0`.
5. Standard 5G-style 4-bit CRC-protected quantized digital CQI feedback (`A_hlp-Q`,
   `E'_Pol-Q`, `B_AMC-Q`, where both TX and RX sort subbands by the identical
   reported quantized CQI) alongside reciprocal TDD and unsynchronized analog
   reciprocity-mismatch sensitivity tests.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import beta
import torch
from torch import Tensor
import torch.nn.functional as F

import run_routeB_clean_overhaul as clean
import run_routeB_tccn_revision as rev
import run_routeB_tccn_supplement as sup
from swin_nq_routeB import formal_common as fc, trackB_models as tb

DEV = rev.DEV
OUT = rev.OUT
CELLS_R2 = OUT / "cells_r2"
R2_REPORT = clean.RESULTS_REPO_DIR / "results_routeB_tccn_round2.json"

D16_BLR = "Swin_DeepJSCC_Q_16QAM_BLR"
D64_BLR = "Swin_DeepJSCC_Q_64QAM_BLR"
VQ_BLR = "Swin_VQ_16QAM_BLR"
BLR_S2 = "Ours_BLR_Stage2_SymMix"

R2_FILES = {
    D16_BLR: "deepjscc_q_16qam_blr",
    D64_BLR: "deepjscc_q_64qam_blr",
    VQ_BLR: "vq_16qam_blr",
    BLR_S2: "ours_blr_stage2_symmix",
}
R2_FIXED = {
    **rev.FIXED,
    D16_BLR: 4,
    D64_BLR: 6,
    VQ_BLR: 4,
}
NO_UNCERT_MODELS = {rev.ISO, D16_BLR, D64_BLR, VQ_BLR, BLR_S2}

# Matched-Eb/N0 grid (dB): Es/N0 = Eb/N0 + 10*log10(bits_per_complex_symbol)
EB_N0_GRID = (-5, -2, 1, 4, 7, 10, 12)

# Multipath policy identifiers for unified Stage-1 evaluation
HLP_Q4 = "A_ChanHLP_QuantCQI4b_16Q"
PREFIX_VAR = "F_VarPrefix_NoisyRM14"
POLAR_EP = sup.POLAR_EP
POLAR_DP = "Dp_LearnedSemHead45b_CAPolar160"

D16_BLR_SYM = D16_BLR + "_SymInterleave"
VQ_BLR_SYM = VQ_BLR + "_SymInterleave"
NO_SYM = rev.NO + "_SymInterleave"
NO_POLAR = rev.NO + "_Ep_CAPolar160"


def setup_env() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1", "2", "3") or not sys.dont_write_bytecode:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to a single GPU id and pass python -B")
    for name, expected in (("HOME", "home"), ("CODEX_HOME", "codex"), ("TMPDIR", "tmp")):
        if os.environ.get(name) != "/root/.liulu-isolated/" + expected:
            raise RuntimeError(f"Isolation violation on {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    CELLS_R2.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)


def path_for_any(name: str) -> Path:
    if name in R2_FILES:
        return OUT / f"tccn_{R2_FILES[name]}.pt"
    return rev.path_for(name)


def passes_any(name: str) -> int:
    if name in (D16_BLR, D64_BLR, VQ_BLR, BLR_S2):
        return 1
    return rev.passes(name)


def attach_analytic_dpost(model: torch.nn.Module) -> None:
    """Attaches deterministic, zero-parameter 1D uniform-prior D_post lookup buffers
    to Stage-1 `Nested` models so parameter-free AMC / Top-K bit-loading baselines
    (`B`, `F_Var`, `E`) run directly on the single Stage-1 checkpoint."""
    if not hasattr(model, "d_post_table"):
        snr_grid, d_tab = model._build_unclamped_posterior_table(DEV)
        model.register_buffer("snr_table_grid", snr_grid, persistent=False)
        model.register_buffer("d_post_table", d_tab, persistent=False)


def make_model_any(name: str) -> torch.nn.Module:
    clean.seed_everything(rev.SEED)
    if name in (D16_BLR, D64_BLR):
        bits = R2_FIXED[name]
        model = clean.CleanFixedOrVQCodec(f"fixed_{1 << bits}qam", target_power=rev.TARGET, device=DEV)
        pts = torch.view_as_real(torch.from_numpy(fc.qam_constellation_3gpp(bits)[0]))
        model.register_buffer("constellation", pts.to(DEV))
        model.flow = fc.SwinLatentEndpointFlow320(
            hidden_dim=224, cond_in_dim=6, cond_dim=192, depth=4, has_cross_op=False
        ).to(DEV)
        model.use_flow = True
    elif name == VQ_BLR:
        model = clean.CleanFixedOrVQCodec("vq_16qam_flow", target_power=rev.TARGET, device=DEV)
        with torch.no_grad():
            model.vq_codebook.copy_(0.85 * model.gray_16qam)
    elif name == BLR_S2:
        model = rev.Nested(
            refiner_mode="res_nofm",
            demap_mode="soft",
            enable_scpba=True,
            target_power=rev.TARGET,
            device=DEV,
        )
    else:
        model = rev.make_model(name)
        if isinstance(model, rev.Nested):
            attach_analytic_dpost(model)
        return model

    model.tag = name
    for k in rev.RATES:
        model.register_buffer(f"ids{k}", torch.tensor(clean.CLEAN_TEMPLATES[k], device=DEV), persistent=False)
    return model


def load_model_any(name: str) -> torch.nn.Module:
    if name in rev.FILES:
        m = rev.load_model(name)
        if isinstance(m, rev.Nested):
            attach_analytic_dpost(m)
        return m
    ckpt_p = path_for_any(name)
    meta_p = ckpt_p.with_suffix(".json")
    assert ckpt_p.exists() and meta_p.exists(), f"Missing checkpoint {ckpt_p}"
    info = json.loads(meta_p.read_text())
    assert info["name"] == name and info["sha256"] == rev.sha(ckpt_p)
    m = make_model_any(name)
    m.load_state_dict(torch.load(ckpt_p, map_location=DEV, weights_only=True), strict=True)
    return m.eval()


@torch.autocast("cuda", enabled=False)
def quantize_any(m: torch.nn.Module, u: Tensor, order: Tensor, tau: float) -> tuple[Tensor, Tensor]:
    name = m.tag
    if name in (D16_BLR, D64_BLR, VQ_BLR):
        aux = u.new_zeros(())
        z = u / 0.72
        if name == VQ_BLR:
            code, points = m.vq_codebook, m.gray_16qam
        else:
            z = z / z.square().sum(-1).mean((1, 2), keepdim=True).clamp_min(1e-8).sqrt()[..., None]
            code = points = m.constellation
        dist = (z.unsqueeze(-2) - code).square().sum(-1)
        idx = dist.argmin(-1)
        tx = points[idx]
        if m.training:
            w = torch.softmax(-(2.5 if name == VQ_BLR else tau) * dist, -1)
            tx = rev.ste(tx, w @ points)
            if name == VQ_BLR:
                q = code[idx]
                aux = 0.10 * (F.mse_loss(q, z.detach()) + 0.25 * F.mse_loss(z, q.detach()))
            else:
                avg = w.mean((0, 1, 2)).clamp_min(1e-12)
                aux = 0.02 * (avg * (avg * len(points)).log()).sum()
            aux = aux + rev.power_reg(m.dual_lambda, tx.square().sum(-1).mean())
        return tx, aux
    return rev.quantize(m, u, order, tau)


@torch.autocast("cuda", enabled=False)
def demap_any(m: torch.nn.Module, y: Tensor, sig: Tensor, order: Tensor, ctrl: int = 0) -> tuple[Tensor, Tensor | None, Tensor | None]:
    name = m.tag
    s2 = sig[:, :, None, None]
    if name in (D16_BLR, D64_BLR):
        if ctrl:
            mask_c = (torch.arange(y.shape[2], device=DEV) >= y.shape[2] - ctrl)[None, None, :, None]
            y = y.masked_fill(mask_c, 0.0)
        return y, torch.zeros_like(y), None
    if name == VQ_BLR:
        dist = (y.unsqueeze(-2) - m.gray_16qam).square().sum(-1)
        p = torch.softmax(-dist / s2, -1)
        mu = p @ m.vq_codebook
        if ctrl:
            mask_c = (torch.arange(y.shape[2], device=DEV) >= y.shape[2] - ctrl)[None, None, :, None]
            mu = mu.masked_fill(mask_c, 0.0)
        return mu, torch.zeros_like(mu), None
    if name == BLR_S2:
        # Uncertainty-free BLR Stage-2: zero std & entropy identically to ISO
        old_tag = m.tag
        m.tag = rev.ISO
        try:
            return rev.demap(m, y, sig, order, ctrl)
        finally:
            m.tag = old_tag
    return rev.demap(m, y, sig, order, ctrl)


def restore_any(
    m: torch.nn.Module,
    recovered: Tensor,
    sigma: Tensor | None,
    snr: Tensor,
    spread: Tensor | None,
    bps: Tensor,
    dtype: torch.dtype,
    audit: dict[str, Any] | None = None,
) -> Tensor:
    b, k, h, w = recovered.shape
    ids = getattr(m, f"ids{k}")
    mu = m.post_res(recovered.to(dtype) * clean.CLEAN_RATE_RMS[k])
    z = mu.new_zeros(b, 320, h, w).index_copy(1, ids, mu)
    if audit is not None:
        audit["mu_sel"] = mu.detach().float()
    n_steps = passes_any(m.tag)
    if n_steps:
        if m.tag in NO_UNCERT_MODELS or sigma is None:
            sigmap = torch.zeros_like(z)
            sig_mean = torch.zeros_like(snr)
        else:
            sigmap = torch.ones_like(z).index_copy(1, ids, sigma.to(z.dtype))
            sig_mean = sigma.mean((1, 2, 3))
        active = torch.zeros_like(z).index_fill_(1, ids, 1)
        fading_flag = float(spread is not None)
        cond = torch.stack(
            (
                snr / 15.0,
                sig_mean,
                snr.new_full((b,), k / 96.0),
                bps / 8.0,
                snr.new_full((b,), fading_flag),
                torch.zeros_like(snr) if spread is None else spread,
            ),
            -1,
        )
        if audit is not None:
            audit["flow_input"] = (z, sigmap, active, cond)
        z = m.flow.integrate_2step(z, sigmap, active, cond, steps=n_steps)
    return fc.swin_decode_320(m.encoder, m.decoder, z, snr)


def codec_any(
    m: torch.nn.Module,
    x: Tensor,
    snr: float | Tensor,
    k: int,
    bits: int | str,
    g: torch.Generator,
    *,
    h: Tensor | None = None,
    layout: str = "block",
    matched: bool = True,
    eb_n0_db: float | None = None,
    tau: float = 10.0,
    audit: dict[str, Any] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Supports both matched Es/N0 (`eb_n0_db=None`) and exact matched Eb/N0 (`eb_n0_db=float`)."""
    b = len(x)
    if m.tag in R2_FIXED:
        bits = R2_FIXED[m.tag]
    if eb_n0_db is not None:
        assert isinstance(bits, int), "Matched Eb/N0 requires fixed integer bits per complex symbol"
        eff_es_db = float(eb_n0_db) + 10.0 * math.log10(float(bits))
        db = x.new_full((b,), eff_es_db)
    else:
        db = x.new_full((b,), float(snr)) if not torch.is_tensor(snr) else snr
    sb = db[:, None].expand(b, 16)
    if h is not None:
        sb = sb + 10.0 * h.abs().square().clamp_min(1e-5).log10()
    mod = sb.mean(1)
    z, sel, u = rev.encode(m, x, mod, k)
    frames = rev.pack(u)
    iq = frames.reshape(b, 16, -1, 2)
    if layout == "sym":
        iq = rev.interleave(iq)
    if bits == "mix":
        order = rev.order_mix(sb, g)
    elif bits == "adaptive":
        order = tb.choose_adaptive_qam_order(sb) // 2
    else:
        order = torch.full((b, 16), int(bits) // 2, dtype=torch.long, device=DEV)
    tx, aux = quantize_any(m, iq, order, tau)
    p = tx.square().sum(-1).mean((1, 2))
    n0 = rev.noise_power(p, db, matched)
    y, sig = rev.physical(tx, n0, g, h, h)
    rec, std, mu = demap_any(m, y, sig, order)
    if m.training and m.tag in (rev.VQ, VQ_BLR):
        rec = rev.ste(rec, 0.8 * rec + 0.2 * iq / 0.72)

    def inverse(t: Tensor) -> Tensor:
        if layout == "sym":
            t = rev.deinterleave(t)
        return rev.unpack(t.reshape_as(frames), u.shape)

    if audit is not None:
        audit.update(tx=tx, order=order, power=p, n0=n0, sel=sel.float(), mu=mu, std=std, layout=layout)
    spread = (sb.std(1) / 10.0).clamp(0, 2) if h is not None else None
    img = restore_any(
        m,
        inverse(rec),
        None if std is None else inverse(std),
        mod,
        spread,
        order.float().mean(1) * 2.0,
        z.dtype,
        audit,
    )
    return img, aux, p.detach()


@torch.no_grad()
def audit_vq_codebook(m: torch.nn.Module, kodak: list[Tensor], clean_imgs: Tensor | None = None) -> dict[str, Any]:
    """Computes VQ codebook active count, perplexity exp(H), min/mean NN distance,
    and per-codeword frequency across Kodak24 (and optionally Clean300)."""
    was_train = m.training
    m.eval()
    cb = m.vq_codebook.detach().float()
    dists_cb = torch.cdist(cb, cb)
    dists_cb.fill_diagonal_(1e9)
    min_pair = float(dists_cb.min().item())
    mean_nn = float(dists_cb.min(dim=1).values.mean().item())

    def _counts_on_list(tensors: list[Tensor], snr_db: float = 4.0) -> dict[str, Any]:
        counts = torch.zeros(16, dtype=torch.float64, device=DEV)
        for t in tensors:
            x = t.to(DEV)
            db = x.new_full((len(x),), snr_db)
            _, _, u = rev.encode(m, x, db, 32)
            iq = rev.pack(u).reshape(len(x), 16, -1, 2)
            z = iq / 0.72
            d = (z.unsqueeze(-2) - cb).square().sum(-1)
            idx = d.argmin(-1).reshape(-1)
            counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
        total = float(counts.sum().item())
        probs = (counts / max(total, 1.0)).cpu().numpy()
        nz = probs[probs > 0]
        perp = float(np.exp(-np.sum(nz * np.log(nz))))
        return dict(
            total_symbols=int(total),
            active_codes_gt0=int((probs > 0).sum()),
            active_codes_gt_1e3=int((probs > 1e-3).sum()),
            perplexity=perp,
            min_prob=float(probs.min()),
            max_prob=float(probs.max()),
            probs=[float(x) for x in probs],
        )

    out = dict(
        min_pairwise_dist=min_pair,
        mean_nn_dist=mean_nn,
        codebook_xy=cb.cpu().numpy().tolist(),
        kodak24_4db=_counts_on_list(kodak, 4.0),
        kodak24_10db=_counts_on_list(kodak, 10.0),
    )
    if clean_imgs is not None:
        batches = [b for b in clean_imgs.split(25)]
        out["clean300_4db"] = _counts_on_list(batches, 4.0)
        out["clean300_10db"] = _counts_on_list(batches, 10.0)
    if was_train:
        m.train()
    return out


@torch.no_grad()
def convergence_r2(model: torch.nn.Module, kodak: list[Tensor], lpips: torch.nn.Module) -> dict[str, Any]:
    model.eval()
    rows: dict[str, Any] = {}
    for db in (4, 10):
        scores = []
        for seed in clean.KODAK_SEEDS_3:
            values = []
            for i, t in enumerate(kodak):
                x = t.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y, _, power = codec_any(model, x, db, 32, R2_FIXED.get(model.tag, 4), rev.gen(seed * 100 + i))
                y = y.float().clamp(0, 1)
                mse_v = F.mse_loss(y, x)
                lp = lpips(2 * y - 1, 2 * x - 1).mean()
                values.append(torch.stack([fc.batch_psnr(y, x).mean(), lp, mse_v + 0.08 * lp, power.mean()]))
            scores.append(torch.stack(values))
        vals = torch.stack(scores).cpu().numpy()
        rows[str(db)] = {
            key: float(v)
            for key, v in zip(("psnr", "lpips", "composite_loss", "power"), vals.mean((0, 1), dtype=np.float64))
        }
    if model.tag == VQ_BLR:
        rows["vq_codebook"] = audit_vq_codebook(model, kodak)
    model.train()
    return rows


def schedule_stage2_symmix(n: int = 1500) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Balanced 500 AWGN + 500 SymInterleave + 500 Routed-Block Stage-2 schedule."""
    rng = np.random.default_rng(rev.SEED + 2)
    layouts = rng.permutation(np.repeat(["awgn", "sym", "routed_block"], [500, 500, 500]))
    ids = rng.integers(0, 15500, size=(n, 16))
    budgets = rng.choice([3.0, 4.0, 4.0, 5.0, 6.0], size=n)
    return np.full(n, 32), layouts, ids, budgets


def forward_routed_blr_train(
    model: torch.nn.Module,
    x: Tensor,
    snr: Tensor,
    h: Tensor,
    budget: float,
    g: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Trains `SemHead` via true end-to-end reconstruction gradients through `_allocate_convex_topk`
    soft bit-allocation probabilities `p_soft_sb` while keeping all uncertainty channels zeroed (`BLR`)."""
    sb = snr[:, None] + 10.0 * h.abs().square().clamp_min(1e-5).log10()
    mod = sb.mean(1)
    z, _, u = rev.encode(model, x, mod, 32)
    iq = rev.pack(u)
    wgt = model.sem_head(z).reshape(len(x), 16)
    perm = torch.zeros((len(x), 16), dtype=torch.long, device=DEV).scatter_(
        1, sb.argsort(dim=1, descending=True), wgt.argsort(dim=1, descending=True)
    )
    w_sb = wgt.gather(1, perm)
    order, p_soft_sb, _ = model._allocate_convex_topk(sb, w_sb, budget, 8, False)
    iq_sb = rev.gather_slots(iq, perm)
    tx, aux = quantize_any(model, iq_sb, order, 10.0)
    power = tx.square().sum(-1).mean((1, 2))
    n0 = rev.noise_power(power, snr, True)
    y_ch, sig = rev.physical(tx, n0, g, h, h)

    # Demap with STE soft-order mixture so SemHead receives exact reconstruction gradients
    with torch.autocast("cuda", enabled=False):
        s2 = sig[:, :, None, None]
        j = order - 1
        grid = model.pam_pad[j][:, :, None, None]
        centers = model.cube_pad[j][:, :, None, None]
        mask = model.valid_mask[j][:, :, None, None]
        prior = model.ema_priors[j].clamp_min(1e-5).log()[:, :, None, None]
        diff = (y_ch[..., None] - grid).square()
        p = torch.softmax((prior - diff / s2[..., None]).masked_fill(~mask, -1e9), -1)
        mu_ex = (p * centers).sum(-1)
        floor = 0.45 * model.delta_a[j].square()[:, :, None, None]
        p_g = torch.softmax((prior - diff / torch.maximum(s2, floor)[..., None]).masked_fill(~mask, -1e9), -1)
        mu = rev.ste(mu_ex, (p_g * centers).sum(-1))
        if p_soft_sb is not None:
            v = ((iq_sb.float().tanh() + 1.0) * 0.5).clamp(0.0, 1.0 - 1e-6)
            k4 = (16.0 * v).long()
            noise_det = (y_ch - tx).detach()
            mu_all4 = []
            for bo in (1, 2, 3, 4):
                Lo = 1 << bo
                kbo = k4 >> (4 - bo)
                so_h = model.pam_pad[bo - 1, kbo]
                yo = so_h + noise_det
                ac_o = model.pam_pad[bo - 1, :Lo]
                cc_o = model.cube_pad[bo - 1, :Lo]
                pio = model.ema_priors[bo - 1, :Lo].clamp_min(1e-5).log()
                s2_o = torch.maximum(s2, 0.45 * model.delta_a[bo - 1].square())
                lg_o = pio[None, None, None, None, :] - (yo.unsqueeze(-1) - ac_o[None, None, None, None, :]).square() / s2_o[..., None]
                po = torch.softmax(lg_o, dim=-1)
                mu_all4.append((po * cc_o[None, None, None, None, :]).sum(-1))
            mu_mix = (torch.stack(mu_all4, dim=-1).detach() * p_soft_sb[:, :, None, None, :]).sum(-1)
            mu = mu + (mu_mix - mu_mix.detach())
        zeros = torch.zeros_like(mu)
        inv = torch.atanh(mu.clamp(-0.975, 0.975)) / 0.72
        emb = model.order_emb(j)[:, :, None, None].expand(*mu.shape, 2)
        cf = torch.cat((torch.stack((mu, inv, zeros, zeros), -1), emb), -1)
        rec = model.coord_fuse(cf).squeeze(-1)

    unrouted = rev.unpack(rev.gather_slots(rec, perm.argsort(dim=1)), u.shape)
    spread = (sb.std(1) / 10.0).clamp(0, 2)
    bps = order.float().mean(1) * 2.0
    y = restore_any(model, unrouted, None, mod, spread, bps, z.dtype)
    return y, aux, power.detach()


def train_r2_model(name: str) -> None:
    assert name in R2_FILES, f"Unknown Round-2 model {name}"
    with rev.lock(f"train_r2_{R2_FILES[name]}"):
        rev.gpu_setup()
        final = path_for_any(name)
        if final.with_suffix(".json").exists() and final.exists():
            info = json.loads(final.with_suffix(".json").read_text())
            if info.get("sha256") == rev.sha(final):
                print(f"[Reuse] {name} verified sha256={info['sha256']}", flush=True)
                return

        training, _ = fc.load_imagenet_train_val()
        images = torch.from_numpy(np.array(training)).to(DEV)
        kodak = fc.load_kodak24_fullres()[2]
        lpips = fc.build_offline_lpips_loss(DEV)

        stage2 = name == BLR_S2
        model = make_model_any(name)
        n = 1500 if stage2 else rev.STEPS
        seed_used = rev.SEED + (2 if stage2 else 0)
        info: dict[str, Any] = dict(
            name=name,
            file=final.name,
            seed=seed_used,
            parameters=sum(p.numel() for p in model.parameters()),
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            steps=n,
            batch=16,
            flow_steps=passes_any(name),
            uncertainty_inputs=False,
            convergence={},
            trace=[],
        )
        if stage2:
            iso_p = rev.path_for(rev.ISO)
            info["warm_start_file"] = iso_p.name
            info["warm_start_sha256"] = rev.sha(iso_p)
            missing, extra = model.load_state_dict(torch.load(iso_p, map_location=DEV, weights_only=True), strict=False)
            assert not extra and all(k.startswith("sem_head.") or k in ("snr_table_grid", "d_post_table") for k in missing)

        groups: list[list[torch.nn.Parameter]] = [[], [], []]
        for key, param in model.named_parameters():
            if param.requires_grad:
                g_idx = 0 if key.startswith(("encoder.", "decoder.")) else (2 if key.startswith("sem_head.") else 1)
                groups[g_idx].append(param)
        lr = [1.8e-5, 1.2e-4, 6e-4] if stage2 else [3e-5, 2.2e-4]
        active_groups = [dict(params=p, lr=r) for p, r in zip(groups, lr) if p]
        active_lrs = [r for p, r in zip(groups, lr) if p]
        opt = torch.optim.AdamW(active_groups, weight_decay=1e-4, fused=True)

        if stage2:
            ks, layouts, ids, budgets = schedule_stage2_symmix(n)
        else:
            ks, layouts, ids, budgets = rev.schedule(n, False)
        info["k_counts"] = dict(Counter(map(str, ks)))
        info["channel_counts"] = dict(Counter(map(str, layouts)))
        info["batch_indices_sha256"] = hashlib.sha256(ids.tobytes()).hexdigest()
        ids_t = torch.from_numpy(ids).to(DEV)

        clean.seed_everything(seed_used)
        model.train()
        print(f"[Train R2] {name} params={info['parameters']} steps={n}", flush=True)
        tick = time.monotonic()
        stats = []
        params = [p for p in model.parameters() if p.requires_grad]

        for i in range(n):
            step = i + 1
            for group, initial in zip(opt.param_groups, active_lrs):
                group["lr"] = 2e-6 + (initial - 2e-6) * (1.0 + math.cos(math.pi * i / (n - 1))) / 2.0
            x = images.index_select(0, ids_t[i]).float().div_(255.0)
            g = rev.gen(seed_used * 10000 + step)
            snr = torch.empty(16, device=DEV).uniform_(-3.0, 19.0, generator=g)
            layout = str(layouts[i])
            h = None if layout == "awgn" else tb.sample_16subband_multipath_h(16, DEV, g)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if stage2 and layout == "routed_block":
                    y, aux, power = forward_routed_blr_train(model, x, snr, h, float(budgets[i]), g)
                else:
                    lay = "sym" if layout == "sym" else ("awgn" if layout == "awgn" else "block")
                    bits_arg = 4 if stage2 else "mix"
                    y, aux, power = codec_any(
                        model, x, snr, int(ks[i]), bits_arg, g, h=h, layout=lay, tau=2.0 + 8.0 * i / (n - 1)
                    )
                mse = F.mse_loss(y, x)
                lp = lpips(2.0 * y.float() - 1.0, 2.0 * x - 1.0).mean()
                loss = mse + 0.08 * lp + aux
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            stats.append(torch.stack([mse.detach(), lp.detach(), aux.detach(), power.mean(), norm.detach()]))
            if step in (1, 20) or step % 200 == 0 or step == n:
                means = torch.stack(stats).mean(0).cpu().tolist()
                if not np.isfinite(means).all():
                    raise FloatingPointError((name, step, means))
                row = dict(zip(("mse", "lpips", "aux", "power", "grad_norm"), means))
                row.update(step=step, count=len(stats), lr=[q["lr"] for q in opt.param_groups])
                info["trace"].append(row)
                stats.clear()
                print(name, step, "/", n, row, f"{time.monotonic() - tick:.1f}s", flush=True)
            if not stage2 and step in rev.MILESTONES:
                info["convergence"][str(step)] = convergence_r2(model, kodak, lpips)
                print(
                    "Kodak24",
                    name,
                    step,
                    {db: r["psnr"] for db, r in info["convergence"][str(step)].items() if db in ("4", "10")},
                    flush=True,
                )
            if step == n:
                rev.save(model.state_dict(), final)
                info["sha256"] = rev.sha(final)
        rev.save(info, final.with_suffix(".json"))
        print(f"[Saved R2] {final} sha256={info['sha256']}", flush=True)


# ==============================================================================
# Unified Multipath & 5G Quantized Digital CQI Feedback Evaluation
# ==============================================================================

def quantize_cqi_4bit(rx_sb_db: Tensor) -> tuple[Tensor, Tensor]:
    """4-bit uniform subband CQI over [-10, +20] dB (2.0 dB step, 16 levels in {0..15}),
    modeling CRC-protected digital subband CQI feedback in 5G NR FDD.
    Returns `(q_idx [Nf, 16] int64, reconstructed_snr_db [Nf, 16] float32)`."""
    q = torch.clamp(torch.floor((rx_sb_db + 10.0) / 2.0), 0.0, 15.0).long()
    rec_db = -10.0 + 2.0 * q.float() + 1.0
    return q, rec_db


def stable_cqi_rank_desc(q_idx: Tensor) -> Tensor:
    """Deterministic descending subband order from integer CQI `q_idx [Nf, 16]`,
    breaking ties identically at TX and RX by lower subband index `s`."""
    s_idx = torch.arange(16, device=q_idx.device, dtype=torch.long)[None, :]
    score = q_idx * 32 + (15 - s_idx)
    return score.argsort(dim=1, descending=True)


def mp_slots_r2(policy: str) -> int:
    if policy in (POLAR_EP, POLAR_DP):
        return 5
    if policy == PREFIX_VAR:
        return 4
    return rev.SLOTS.get(policy, 0)


def mp_bits_r2(policy: str) -> int:
    return {rev.REF64: 6, rev.REF256: 8}.get(policy, 4)


def mp_bps_r2(policy: str) -> float:
    return mp_bits_r2(policy) - mp_slots_r2(policy) / 128.0


def mp_codec_r2(
    m: torch.nn.Module,
    x: Tensor,
    db: float,
    profile: str,
    policy: str,
    seed: int,
    nmse: str | int = "Perfect",
    csi_mode: str = "TDD",  # "TDD" | "FDD_QuantCQI4b" | "FDD_AnalogMismatch"
    audit: dict[str, Any] | None = None,
) -> Tensor:
    """Unified multipath evaluator supporting:
    - Any Stage-1 or Stage-2 model (`ISO`, `NO`, `VQ_BLR`, `VQ`, `D16_BLR`, `D16`, `BLR_S2`)
    - Both RM(1,4) and 5G CRC-6-aided Polar (`CA-Polar-160`) 45-bit headers
    - Three CSI duplex modes: `TDD`, `FDD_QuantCQI4b` (CRC-protected 4-bit digital CQI where
      both TX and RX sort by identical reported CQI in `HLP_Q4`/`HLP`), and `FDD_AnalogMismatch`."""
    assert csi_mode in ("TDD", "FDD_QuantCQI4b", "FDD_AnalogMismatch")
    b = len(x)
    nf = b * x.shape[-2] * x.shape[-1] // 65536
    is_analog_fdd = csi_mode == "FDD_AnalogMismatch"
    nmse_arg = "Perfect" if nmse == "Perfect" else float(nmse)
    true, rx, tx_raw, eta = rev.csi(nf, profile, seed, nmse_arg, is_analog_fdd)
    nominal = 10.0 ** (-float(db) / 10.0)
    rx_sb = 10.0 * (rx.abs().square().clamp_min(1e-5) / (nominal + eta)).log10()

    if csi_mode == "FDD_QuantCQI4b":
        q_cqi, tx_sb = quantize_cqi_4bit(rx_sb)
        cqi_order_desc = stable_cqi_rank_desc(q_cqi)
    else:
        q_cqi = None
        tx_sb = 10.0 * (tx_raw.abs().square().clamp_min(1e-5) / (nominal + eta)).log10()
        cqi_order_desc = tx_sb.argsort(dim=1, descending=True)

    tx_db = tx_sb.reshape(b, -1).mean(1)
    rx_db = rx_sb.reshape(b, -1).mean(1)
    spread = (rx_sb.reshape(b, -1).std(1) / 10.0).clamp(0, 2)
    z, _, u = rev.encode(m, x, tx_db, 32)
    iq = rev.pack(u)

    base_pol = POLAR_EP if policy == NO_POLAR else (rev.SYM if policy in (D16_BLR_SYM, VQ_BLR_SYM, NO_SYM) else policy)
    ctrl = mp_slots_r2(base_pol)
    ndata = 256 - ctrl
    perm = torch.arange(16, device=DEV).expand(nf, -1)
    weights = torch.ones_like(tx_sb)
    interleaved = base_pol in (rev.SYM, rev.VQS, rev.DSYM, rev.REF64, rev.REF256)

    if interleaved:
        iq = rev.interleave(iq)
    elif base_pol in (rev.HLP, HLP_Q4):
        iq = rev.channel_pair(iq)
        if base_pol == HLP_Q4 or csi_mode == "FDD_QuantCQI4b":
            q_use, _ = quantize_cqi_4bit(rx_sb) if q_cqi is None else (q_cqi, tx_sb)
            ord_desc = stable_cqi_rank_desc(q_use)
            perm = ord_desc.argsort(dim=1)
        else:
            perm = tx_sb.argsort(dim=1, descending=True).argsort(dim=1)
    elif base_pol in (rev.EP, POLAR_EP, rev.IDEAL, rev.DP, POLAR_DP, rev.MIXED, rev.PREFIX, PREFIX_VAR):
        if base_pol in (rev.DP, POLAR_DP, rev.PREFIX):
            weights = rev.spatial_weights(m, z, u, rev.DP)
        else:
            weights = rev.spatial_weights(m, z, u, rev.EP)
        if base_pol not in (rev.PREFIX, PREFIX_VAR):
            sb_desc = cqi_order_desc if csi_mode == "FDD_QuantCQI4b" else tx_sb.argsort(dim=1, descending=True)
            perm = torch.zeros_like(perm).scatter_(1, sb_desc, weights.argsort(dim=1, descending=True))

    if base_pol in (rev.AMC, rev.B0, rev.MIXED, rev.PREFIX, PREFIX_VAR):
        order = m._allocate_convex_topk(tx_sb, weights.gather(1, perm), 4.0, ctrl)[0]
    else:
        order = torch.full_like(perm, mp_bits_r2(base_pol) // 2)

    tx_iq, _ = quantize_any(m, rev.gather_slots(iq, perm), order, 10.0)
    data = tx_iq[:, :, :ndata]
    power = (data.square().sum((1, 2, 3)) + 16.0 * ctrl) / 4096.0
    n0 = power * nominal
    y, sig = rev.physical(tx_iq, n0, rev.gen(seed), true, rx, eta)

    errors = 0
    if base_pol in (POLAR_EP, POLAR_DP):
        with torch.autocast("cuda", enabled=False):
            rx_perm, rx_order, errors, total = sup.transmit_control_header_capolar160(
                perm, true, rx, n0[:, None], eta, rev.gen(seed + 20000000)
            )
        assert total == nf
    elif ctrl and base_pol != rev.IDEAL:
        with torch.autocast("cuda", enabled=False):
            rx_perm, rx_order, errors, total = clean.transmit_control_header_rm14(
                perm,
                order,
                true,
                rx,
                n0[:, None],
                send_perm=base_pol in (rev.EP, rev.DP, rev.MIXED),
                perm_only=base_pol in (rev.EP, rev.DP),
                generator=rev.gen(seed + 20000000),
            )
        assert total == nf
    elif base_pol == rev.IDEAL:
        rx_perm, rx_order = perm, torch.full_like(perm, 2)
    else:
        rx_perm = torch.arange(16, device=DEV).expand(nf, -1)
        if base_pol in (rev.HLP, HLP_Q4):
            if base_pol == HLP_Q4 or csi_mode == "FDD_QuantCQI4b":
                # RX sorts by its OWN reported quantized CQI -> exact zero-overhead TX/RX synchronization!
                q_rx, _ = quantize_cqi_4bit(rx_sb) if q_cqi is None else (q_cqi, tx_sb)
                rx_perm = stable_cqi_rank_desc(q_rx).argsort(dim=1)
            else:
                rx_perm = rx_sb.argsort(dim=1, descending=True).argsort(dim=1)
        if base_pol == rev.B0:
            rx_order = m._allocate_convex_topk(rx_sb, torch.ones_like(rx_sb), 4.0, 0)[0]
        else:
            rx_order = torch.full_like(rx_perm, mp_bits_r2(base_pol) // 2)

    recovered, sigma, _ = demap_any(m, y, sig, rx_order, ctrl)

    def inverse(t: Tensor) -> Tensor:
        field = rev.gather_slots(t, rx_perm.argsort(dim=1))
        if interleaved:
            field = rev.deinterleave(field)
        elif base_pol in (rev.HLP, HLP_Q4):
            field = rev.channel_pair(field)
        return rev.unpack(field, u.shape)

    bps = (2.0 * ndata * rx_order.sum(1) + 32.0 * ctrl).float().reshape(b, -1).mean(1) / 4096.0
    if audit is not None:
        audit.update(
            tx=data,
            order=order,
            power=power,
            n0=n0,
            errors=errors,
            ctrl=ctrl,
            frames=nf,
            weights=weights,
            perm=perm,
            gains=true.abs().square(),
            billed=(2.0 * ndata * order.sum(1) + 32.0 * ctrl).float() / 4096.0,
        )
    return restore_any(
        m,
        inverse(recovered),
        None if sigma is None else inverse(sigma),
        rx_db,
        spread,
        bps,
        z.dtype,
        None,
    )


class BenchR2:
    def __init__(self) -> None:
        self.base = rev.Bench()
        self.r2_models: dict[str, torch.nn.Module] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.protocol = hashlib.sha256(Path(__file__).read_bytes().split(b"\n# REPORT ASSEMBLY")[0]).hexdigest()

    def model(self, name: str) -> torch.nn.Module:
        if name in (rev.ANALOG, rev.ADJ):
            return self.base.model(name)
        if name not in self.r2_models:
            self.r2_models[name] = load_model_any(name)
        return self.r2_models[name]

    def lineage(self, name: str) -> str:
        if name in R2_FILES:
            return rev.sha(path_for_any(name))
        return self.base.lineage_id(name)

    @torch.no_grad()
    def run_awgn(
        self,
        ds: str,
        name: str,
        db: float,
        *,
        k: int = 32,
        bits: int = 4,
        matched: bool = True,
        eb_n0_db: float | None = None,
    ) -> dict[str, Any]:
        # Delegate unmodified Round-1 models under standard Es/N0 directly to cached rev.Bench
        if name not in R2_FILES and eb_n0_db is None and name not in (rev.ISO, rev.NO):
            return self.base.run(ds, name, db, k=k, bits=bits, matched=matched)
        if name in (rev.ISO, rev.NO) and eb_n0_db is None and name in rev.FILES:
            # Reuse cached rev.Bench for standard Es/N0 ISO/NO cells as well!
            return self.base.run(ds, name, db, k=k, bits=bits, matched=matched)

        bits = R2_FIXED.get(name, bits)
        eff_es_db = float(eb_n0_db) + 10.0 * math.log10(float(bits)) if eb_n0_db is not None else float(db)
        key = dict(
            suite="r2_awgn",
            dataset=ds,
            model=name,
            k=k,
            snr_db=eff_es_db,
            eb_n0_db=eb_n0_db,
            bits_per_symbol=bits,
            matched=matched,
            lineage=self.lineage(name),
            protocol=self.protocol,
            inputs=self.base.dataset_id,
        )
        rid = rev.readable_id(key)
        if rid in self.records:
            return self.records[rid]
        cache = CELLS_R2 / f"{rid}.json"
        if cache.exists():
            rec = json.loads(cache.read_text())
            assert rec["key"] == key
            self.records[rid] = rec
            return rec

        t0 = time.monotonic()
        arr, targets, refs = self.base.dataset(ds)
        m = self.model(name)
        n = len(arr)
        powers, n0s, distances, seed_rows = [], [], [], []
        for seed in rev.SEEDS[ds]:
            results = []
            batches = targets if ds == rev.KODAK else targets.split(25)
            offset = 0
            for xb in batches:
                x = xb.to(DEV)
                seed_i = seed * 100 + offset if ds == rev.KODAK else seed + offset
                a: dict[str, Any] = {}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y, _, _ = codec_any(
                        m, x, eff_es_db, k, bits, rev.gen(seed_i), matched=matched, eb_n0_db=eb_n0_db, audit=a
                    )
                powers.append(a["power"])
                n0s.append(a["n0"])
                distances.append(rev.grid_distance(a["tx"], a["order"]))
                results.append(y.float().clamp(0, 1).cpu())
                offset += len(x)
            assert offset == n
            ev = self.base.evaluator.evaluate_dataset(results if ds == rev.KODAK else torch.cat(results), targets, refs)
            vals = ev["per_sample"]
            if ds != rev.CLEAN:
                vals["top1_agreement"] = vals.pop("top1")
                vals["top5_source_top1_inclusion"] = vals.pop("top5")
            seed_rows.append(vals)
        per = {met: np.mean([r[met] for r in seed_rows], axis=0).tolist() for met in seed_rows[0]}
        p_cat, n0_cat = torch.cat(powers).tolist(), torch.cat(n0s).tolist()
        pwr_sum = rev.power_summary(p_cat, n0_cat, float(torch.stack(distances).max()), eff_es_db, matched)
        if eb_n0_db is not None:
            eb_err = np.abs(10.0 * np.log10((np.asarray(p_cat) / bits) / np.asarray(n0_cat)) - float(eb_n0_db))
            assert float(eb_err.max()) < 5e-5, float(eb_err.max())
            pwr_sum["max_abs_ebn0_error_db"] = float(eb_err.max())
        record = dict(
            key=key,
            id=rid,
            means={met: float(np.mean(v)) for met, v in per.items()},
            per_sample=per,
            seeds=rev.SEEDS[ds],
            power=pwr_sum,
        )
        rev.save(record, cache)
        self.records[rid] = record
        print(
            f"[R2 AWGN] {ds} {name} k={k} b={bits} Es/N0={eff_es_db:.2f} Eb/N0={eb_n0_db} "
            f"PSNR={record['means']['psnr']:.4f} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        return record

    @torch.no_grad()
    def run_mp(
        self,
        ds: str,
        model_name: str,
        db: int,
        profile: str,
        policy: str,
        *,
        nmse: str | int = "Perfect",
        csi_mode: str = "TDD",
    ) -> dict[str, Any]:
        base_pol = POLAR_EP if policy == NO_POLAR else (rev.SYM if policy in (D16_BLR_SYM, VQ_BLR_SYM, NO_SYM) else policy)
        bps = mp_bps_r2(base_pol)
        key = dict(
            suite="r2_mp",
            dataset=ds,
            model=model_name,
            snr_db=db,
            profile=profile,
            policy=policy,
            bits_per_symbol=bps,
            csi_nmse_db=nmse,
            csi_mode=csi_mode,
            lineage=self.lineage(model_name),
            protocol=self.protocol,
            inputs=self.base.dataset_id,
        )
        rid = rev.readable_id(key)
        if rid in self.records:
            return self.records[rid]
        cache = CELLS_R2 / f"{rid}.json"
        if cache.exists():
            rec = json.loads(cache.read_text())
            assert rec["key"] == key
            self.records[rid] = rec
            return rec

        t0 = time.monotonic()
        arr, targets, refs = self.base.dataset(ds)
        m = self.model(model_name)
        n = len(arr)
        powers, n0s, distances, errors, seed_rows, roi = [], [], [], 0, [], []
        for seed in rev.SEEDS[ds]:
            results = []
            batches = targets if ds == rev.KODAK else targets.split(25)
            offset = 0
            for xb in batches:
                x = xb.to(DEV)
                seed_i = seed * 100 + offset if ds == rev.KODAK else seed + offset
                a: dict[str, Any] = {}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = mp_codec_r2(m, x, db, profile, policy, seed_i, nmse=nmse, csi_mode=csi_mode, audit=a)
                powers.append(a["power"])
                n0s.append(a["n0"])
                distances.append(rev.grid_distance(a["tx"], a["order"]))
                assert bool((a["billed"] == bps).all())
                errors += a["errors"]
                if (
                    ds == rev.KODAK
                    and offset == 22
                    and profile == "TDL-C"
                    and db == 8
                    and nmse == "Perfect"
                    and csi_mode == "TDD"
                    and model_name == rev.ISO
                    and policy in (rev.BLOCK, rev.SYM, rev.AMC, POLAR_EP, rev.EP)
                ):
                    yr = y.float().clamp(0, 1)[:, :, 188:324, 120:324]
                    xr = x[:, :, 188:324, 120:324]
                    roi.append(
                        dict(
                            seed=seed_i,
                            psnr=float(fc.batch_psnr(yr, xr).item()),
                            lpips=float(self.base.evaluator.lpips_net(2 * yr - 1, 2 * xr - 1).mean().item()),
                            full_psnr=float(fc.batch_psnr(y.float().clamp(0, 1), x).item()),
                            order_bits=(2 * a["order"]).tolist(),
                            slot_to_block=a["perm"].tolist(),
                            gain=a["gains"].tolist(),
                            weights=a["weights"].tolist(),
                            header_errors=a["errors"],
                        )
                    )
                results.append(y.float().clamp(0, 1).cpu())
                offset += len(x)
            assert offset == n
            ev = self.base.evaluator.evaluate_dataset(results if ds == rev.KODAK else torch.cat(results), targets, refs)
            vals = ev["per_sample"]
            if ds != rev.CLEAN:
                vals["top1_agreement"] = vals.pop("top1")
                vals["top5_source_top1_inclusion"] = vals.pop("top5")
            seed_rows.append(vals)

        per = {met: np.mean([r[met] for r in seed_rows], axis=0).tolist() for met in seed_rows[0]}
        p_cat, n0_cat = torch.cat(powers).tolist(), torch.cat(n0s).tolist()
        record: dict[str, Any] = dict(
            key=key,
            id=rid,
            means={met: float(np.mean(v)) for met, v in per.items()},
            per_sample=per,
            seeds=rev.SEEDS[ds],
            power=rev.power_summary(p_cat, n0_cat, float(torch.stack(distances).max()), db, True),
        )
        ctrl_slots = mp_slots_r2(base_pol)
        if ctrl_slots:
            cnt = len(p_cat)
            cp1 = 1.0 if errors == cnt else float(beta.ppf(0.95, errors + 1, cnt - errors))
            cp2 = 1.0 if errors == cnt else float(beta.ppf(0.975, errors + 1, cnt - errors))
            record["control"] = dict(
                errors=errors,
                frames=cnt,
                fer=errors / cnt,
                cp95_upper_one_sided=cp1,
                cp95_upper_two_sided=cp2,
                ideal_by_construction=base_pol == rev.IDEAL,
                reserved_slots=16 * ctrl_slots,
                code="CA-Polar(E=160,K=45+CRC6,L=16)" if base_pol in (POLAR_EP, POLAR_DP) else "RM(1,4)",
            )
        if roi:
            record["kodim23"] = roi
        rev.save(record, cache)
        self.records[rid] = record
        print(
            f"[R2 MP] {ds} {model_name} {policy} {profile} {db}dB {csi_mode} nmse={nmse} "
            f"PSNR={record['means']['psnr']:.4f} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        return record


# REPORT ASSEMBLY

def paired_ci_r2(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    assert list(a["seeds"]) == list(b["seeds"])
    assert a["key"]["dataset"] == b["key"]["dataset"]
    out = {}
    t_key = "top1" if a["key"]["dataset"] == rev.CLEAN else "top1_agreement"
    for metric in ("psnr", "lpips", "dists", "dino", t_key):
        diff = np.asarray(a["per_sample"][metric]) - np.asarray(b["per_sample"][metric])
        ci = fc.paired_bootstrap_ci(diff, num_boot=5000, seed=20261218)
        assert abs(ci["mean"] - (a["means"][metric] - b["means"][metric])) < 1e-8
        out[metric] = ci
    return out


def table_r2(rows: dict[str, dict[str, Any]], pairs: list[tuple[str, str]] = []) -> dict[str, Any]:
    return dict(
        rows={name: rev.summarize(v) for name, v in rows.items()},
        paired_ci95={f"{a} minus {b}": paired_ci_r2(rows[a], rows[b]) for a, b in pairs},
    )


def row_label_awgn(name: str, bits: int) -> str:
    if name == rev.ISO:
        return f"Ours_BLR_36M_{rev.MOD[bits]}"
    if name == rev.NO:
        return f"Ours_NoBLR_33M_{rev.MOD[bits]}"
    if name == rev.M1:
        return f"Ours_UCLR_N1_{rev.MOD[bits]}"
    return name


def build_awgn_blr_grid(bench: BenchR2, matched: bool = True) -> dict[str, Any]:
    specs = (
        [(rev.ISO, b) for b in rev.ORDERS]
        + [(rev.NO, b) for b in rev.ORDERS]
        + [(VQ_BLR, 4), (rev.VQ, 4), (D16_BLR, 4), (D64_BLR, 6), (rev.D16, 4), (rev.D64, 6), (rev.S16, 4), (rev.S64, 6)]
        + [(rev.FULL, 4), (rev.ADAPT, 4)]
        + ([(rev.ANALOG, 4), (rev.ADJ, 4)] if matched else [])
    )
    pairs = [
        # 36.65M BLR tier (strictly same parameter count & uncertainty-free!)
        ("Ours_BLR_36M_16QAM", VQ_BLR),
        ("Ours_BLR_36M_16QAM", rev.VQ),
        ("Ours_BLR_36M_16QAM", D16_BLR),
        ("Ours_BLR_36M_64QAM", D64_BLR),
        # 33.15M No-Restorer tier (strictly same parameter count!)
        ("Ours_NoBLR_33M_16QAM", rev.D16),
        ("Ours_NoBLR_33M_16QAM", rev.S16),
        ("Ours_NoBLR_33M_64QAM", rev.D64),
        ("Ours_NoBLR_33M_64QAM", rev.S64),
        # Cross-tier highlight: 33.15M quantizer alone vs 36.65M VQ+Restorer!
        ("Ours_NoBLR_33M_16QAM", VQ_BLR),
        ("Ours_NoBLR_33M_16QAM", rev.VQ),
    ]
    out: dict[str, Any] = {}
    for ds in (rev.NIMG if matched else (rev.KODAK, rev.CLEAN)):
        out[ds] = {}
        for db in (rev.SNR if matched and ds != rev.COCO else rev.SHORT):
            rows = {
                row_label_awgn(n, b): bench.run_awgn(ds, n, db, bits=b, matched=matched)
                for n, b in specs
            }
            out[ds][str(db)] = table_r2(rows, pairs)
    return out


def build_isobit_es_and_eb(bench: BenchR2) -> dict[str, Any]:
    out: dict[str, Any] = {"matched_es_n0": {}, "matched_eb_n0": {}}
    for budget, items in rev.ISO_BITS.items():
        meta = dict(
            bits_at_256=budget,
            bits_per_rgb_sample=budget / (3 * 65536),
            bits_per_pixel=budget / 65536,
            symbol_multipliers_vs_k32={f"{rev.MOD[bits]}_k{k}": k / 32.0 for k, bits in items},
        )
        g_es = dict(meta)
        g_eb = dict(meta)
        for ds in (rev.KODAK, rev.CLEAN):
            g_es[ds] = {}
            for db in rev.SNR:
                rows = {f"{rev.MOD[bits]}_k{k}": bench.run_awgn(ds, rev.ISO, db, k=k, bits=bits) for k, bits in items}
                g_es[ds][str(db)] = table_r2(rows, list(itertools.combinations(rows.keys(), 2)))
            g_eb[ds] = {}
            for eb in EB_N0_GRID:
                rows = {
                    f"{rev.MOD[bits]}_k{k}": bench.run_awgn(ds, rev.ISO, 0.0, k=k, bits=bits, eb_n0_db=float(eb))
                    for k, bits in items
                }
                g_eb[ds][str(eb)] = table_r2(rows, list(itertools.combinations(rows.keys(), 2)))
        out["matched_es_n0"][str(budget)] = g_es
        out["matched_eb_n0"][str(budget)] = g_eb
    return out


def build_multicbr_blr(bench: BenchR2) -> dict[str, Any]:
    specs = [
        (rev.ISO, 4),
        (rev.ISO, 8),
        (rev.NO, 4),
        (VQ_BLR, 4),
        (rev.VQ, 4),
        (D16_BLR, 4),
        (rev.D16, 4),
        (rev.S64, 6),
        (rev.ADAPT, 4),
    ]
    pairs = [
        ("Ours_BLR_36M_16QAM", VQ_BLR),
        ("Ours_BLR_36M_16QAM", D16_BLR),
        ("Ours_NoBLR_33M_16QAM", rev.D16),
    ]
    out: dict[str, Any] = {}
    for ds in (rev.KODAK, rev.CLEAN):
        out[ds] = {}
        for k in rev.RATES:
            out[ds][str(k)] = {}
            for db in (4, 10):
                rows = {row_label_awgn(n, b): bench.run_awgn(ds, n, db, k=k, bits=b) for n, b in specs}
                out[ds][str(k)][str(db)] = table_r2(rows, pairs)
    return out


STAGE1_MP_POLICIES = [
    (rev.D16, rev.DSYM),
    (rev.NO, NO_SYM),
    (rev.NO, NO_POLAR),
    (D16_BLR, D16_BLR_SYM),
    (VQ_BLR, VQ_BLR_SYM),
    (rev.VQ, rev.VQS),
    (rev.ISO, rev.BLOCK),
    (rev.ISO, rev.SYM),
    (rev.ISO, rev.HLP),
    (rev.ISO, HLP_Q4),
    (rev.ISO, rev.AMC),
    (rev.ISO, PREFIX_VAR),
    (rev.ISO, rev.MIXED),
    (rev.ISO, rev.EP),
    (rev.ISO, POLAR_EP),
    (rev.ISO, rev.IDEAL),
    (rev.ISO, rev.REF64),
    (rev.ISO, rev.REF256),
]


def build_multipath_stage1(bench: BenchR2) -> dict[str, Any]:
    pairs = [
        (POLAR_EP, rev.SYM),
        (POLAR_EP, rev.BLOCK),
        (POLAR_EP, rev.HLP),
        (POLAR_EP, HLP_Q4),
        (POLAR_EP, rev.AMC),
        (POLAR_EP, VQ_BLR_SYM),
        (POLAR_EP, D16_BLR_SYM),
        (NO_POLAR, NO_SYM),
        (NO_POLAR, rev.DSYM),
    ]
    out: dict[str, Any] = {}
    for ds in (rev.KODAK, rev.CLEAN):
        out[ds] = {}
        for prof in rev.PROFILES:
            out[ds][prof] = {}
            snrs = (4, 8, 12, 16) if (ds == rev.KODAK and prof == "TDL-C") else (8, 12)
            for db in snrs:
                rows = {
                    pol: bench.run_mp(ds, m_name, db, prof, pol, nmse="Perfect", csi_mode="TDD")
                    for m_name, pol in STAGE1_MP_POLICIES
                }
                out[ds][prof][str(db)] = table_r2(rows, pairs)
    return out


def build_multipath_stage2_ablation(bench: BenchR2) -> dict[str, Any]:
    """Balanced Stage-2 (`awgn:sym:routed_block = 500:500:500`) comparison isolating
    learned 186k-param `SemHead` (`D'`) vs zero-param spatial variance (`E'`)."""
    pols = [rev.SYM, rev.DP, rev.EP, POLAR_DP, POLAR_EP]
    pairs = [
        (rev.EP, rev.DP),
        (POLAR_EP, POLAR_DP),
        (POLAR_EP, rev.SYM),
    ]
    out: dict[str, Any] = {}
    for ds in (rev.KODAK, rev.CLEAN):
        out[ds] = {}
        snrs = (4, 8, 12, 16) if ds == rev.KODAK else (8, 12)
        for db in snrs:
            rows = {pol: bench.run_mp(ds, BLR_S2, db, "TDL-C", pol) for pol in pols}
            out[ds][str(db)] = table_r2(rows, pairs)
    return out


def build_imperfect_csi_three_modes(bench: BenchR2) -> dict[str, Any]:
    """Evaluates Stage-1 `ISO` across TDD, 5G 4-bit CRC-protected Quantized Digital CQI FDD,
    and Unsynchronized Analog Reciprocity Mismatch (-15 dB perturbation)."""
    pols = [rev.SYM, rev.HLP, HLP_Q4, rev.AMC, rev.EP, POLAR_EP]
    pairs = [
        (POLAR_EP, rev.SYM),
        (POLAR_EP, rev.HLP),
        (POLAR_EP, HLP_Q4),
    ]
    out: dict[str, Any] = {}
    for ds in (rev.KODAK, rev.CLEAN):
        out[ds] = {}
        for prof in ("TDL-C",):
            out[ds][prof] = {}
            for csi_mode in ("TDD", "FDD_QuantCQI4b", "FDD_AnalogMismatch"):
                out[ds][prof][csi_mode] = {}
                for nmse in rev.CSI_DB:
                    rows = {
                        pol: bench.run_mp(ds, rev.ISO, 8, prof, pol, nmse=nmse, csi_mode=csi_mode)
                        for pol in pols
                    }
                    out[ds][prof][csi_mode][str(nmse)] = table_r2(rows, pairs)
    return out


def build_kodim23_stage1(bench: BenchR2) -> dict[str, Any]:
    out = dict(model=rev.ISO, profile="TDL-C", snr_db=8, box_xyxy_exclusive=[120, 188, 324, 324], rows={})
    for pol in (rev.BLOCK, rev.SYM, rev.AMC, rev.EP, POLAR_EP):
        rec = bench.run_mp(rev.KODAK, rev.ISO, 8, "TDL-C", pol)
        roi = rec["kodim23"]
        assert len(roi) == 3
        out["rows"][pol] = dict(
            per_seed=roi,
            means={m: float(np.mean([r[m] for r in roi])) for m in ("psnr", "lpips", "full_psnr")},
        )
    return out


@torch.no_grad()
def build_power_and_latency_r2(bench: BenchR2) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    # 1. Power audit for new R2 models + ISO/NO
    pwr: dict[str, Any] = {}
    for ds in (rev.KODAK, rev.CLEAN):
        pwr[ds] = {}
        for name in (rev.ISO, rev.NO, VQ_BLR, D16_BLR, D64_BLR):
            pwr[ds][name] = {}
            orders = (R2_FIXED[name],) if name in R2_FIXED else rev.ORDERS
            for b in orders:
                rec = bench.run_awgn(ds, name, 10, k=32, bits=b, matched=True)
                pwr[ds][name][rev.MOD[b]] = rec["power"]

    # 2. Prior sensitivity on ISO (`Ours_BLR_36M`)
    m_iso = bench.model(rev.ISO)
    saved_ema = m_iso.ema_priors.detach().clone()
    max_dev = {
        mod: float((saved_ema[j, : (1 << (j + 1))] - 1.0 / (1 << (j + 1))).abs().max().item())
        for j, mod in enumerate(("QPSK", "16QAM", "64QAM", "256QAM"))
    }
    uni = torch.zeros_like(saved_ema)
    for j in range(4):
        L = 1 << (j + 1)
        uni[j, :L] = 1.0 / L
    _, targets, refs = bench.base.dataset(rev.KODAK)
    prior_check: dict[str, Any] = dict(max_abs_ema_minus_uniform=max_dev, kodak24={})
    for bits, mod in ((2, "QPSK"), (4, "16QAM"), (6, "64QAM"), (8, "256QAM")):
        prior_check["kodak24"][mod] = {}
        for db in (-2, 4, 10, 18):
            ema_rec = bench.run_awgn(rev.KODAK, rev.ISO, db, k=32, bits=bits, matched=True)
            m_iso.ema_priors.copy_(uni)
            seed_rows = []
            for seed in rev.SEEDS[rev.KODAK]:
                recs = []
                for idx, xb in enumerate(targets):
                    x = xb.to(DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y, _, _ = codec_any(m_iso, x, db, 32, bits, rev.gen(seed * 100 + idx), matched=True)
                    recs.append(y.float().clamp(0, 1).cpu())
                ev = bench.base.evaluator.evaluate_dataset(recs, targets, refs)
                seed_rows.append(ev["per_sample"])
            m_iso.ema_priors.copy_(saved_ema)
            uni_psnr = float(np.mean([r["psnr"] for r in seed_rows]))
            prior_check["kodak24"][mod][str(db)] = dict(
                ema_psnr=ema_rec["means"]["psnr"],
                uniform_psnr=uni_psnr,
                delta_psnr=ema_rec["means"]["psnr"] - uni_psnr,
            )

    # 3. Synchronized A800 latency audit (`256x256`, B=1, 50 runs after 10 warmup)
    x1 = bench.base.dataset(rev.CLEAN)[1][:1].to(DEV)

    def measure(fn) -> dict[str, Any]:
        samples = []
        for i in range(60):
            torch.cuda.synchronize(DEV)
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fn()
            torch.cuda.synchronize(DEV)
            if i >= 10:
                samples.append(1000.0 * (time.perf_counter() - t0))
        return dict(**rev.timing(samples), warmup=10, device=torch.cuda.get_device_name(0), k=32)

    lat: dict[str, Any] = {}
    for name in (rev.NO, rev.ISO, VQ_BLR, D16_BLR, rev.D16):
        m = bench.model(name)
        g = rev.gen(63000)
        lat[name] = measure(lambda m=m, g=g: codec_any(m, x1, 10, 32, 4, g)[0])
        if name == rev.ISO:
            aud: dict[str, Any] = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                codec_any(m, x1, 10, 32, 4, g, audit=aud)
            lat["BLR_N1_module"] = measure(lambda m=m, aud=aud: m.flow.integrate_2step(*aud["flow_input"], steps=1))
            lat["ISO_Ep_RM14"] = measure(
                lambda m=m: mp_codec_r2(m, x1, 8, "TDL-C", rev.EP, int(torch.randint(1, 10000000, ()).item()))
            )
            lat["ISO_Ep_CAPolar160"] = measure(
                lambda m=m: mp_codec_r2(m, x1, 8, "TDL-C", POLAR_EP, int(torch.randint(1, 10000000, ()).item()))
            )
    lat[rev.ADAPT] = json.loads((OUT / "bpg_latency.json").read_text())
    return pwr, prior_check, lat


def run_eval_r2() -> None:
    with rev.lock("eval_round2"):
        rev.gpu_setup()
        bench = BenchR2()

        # Verify all 4 new R2 checkpoints exist and collect training metadata
        training_r2 = {}
        conv_r2 = {}
        for name in R2_FILES:
            p = path_for_any(name)
            meta = json.loads(p.with_suffix(".json").read_text())
            assert meta["sha256"] == rev.sha(p)
            conv = meta.pop("convergence", {})
            if conv:
                conv_r2[name] = conv
            training_r2[name] = meta

        # Full VQ codebook audit on final 6,600-step Round-1 VQ and Round-2 VQ_BLR across Kodak24 & Clean300
        kodak_t = fc.load_kodak24_fullres()[2]
        clean_t = bench.base.dataset(rev.CLEAN)[1]
        vq_audit = {
            rev.VQ: audit_vq_codebook(bench.model(rev.VQ), kodak_t, clean_t),
            VQ_BLR: audit_vq_codebook(bench.model(VQ_BLR), kodak_t, clean_t),
        }

        print("[R2 Eval] 1/7 exp1_awgn_blr...", flush=True)
        awgn_blr = build_awgn_blr_grid(bench, matched=True)
        print("[R2 Eval] 2/7 nominal_unit_n0_blr...", flush=True)
        nom_blr = build_awgn_blr_grid(bench, matched=False)
        print("[R2 Eval] 3/7 exp2_iso_bit_es_and_eb...", flush=True)
        isobit_both = build_isobit_es_and_eb(bench)
        print("[R2 Eval] 4/7 exp3_multi_cbr_blr...", flush=True)
        multicbr = build_multicbr_blr(bench)
        print("[R2 Eval] 5/7 multipath_stage1_unified & kodim23...", flush=True)
        mp_s1 = build_multipath_stage1(bench)
        kod23 = build_kodim23_stage1(bench)
        print("[R2 Eval] 6/7 multipath_stage2_symmix_ablation & imperfect_csi_three_modes...", flush=True)
        mp_s2 = build_multipath_stage2_ablation(bench)
        imp_csi = build_imperfect_csi_three_modes(bench)
        print("[R2 Eval] 7/7 power, prior, latency...", flush=True)
        pwr, prior_check, lat = build_power_and_latency_r2(bench)

        doc = dict(
            status="COMPLETE",
            round1_revision_sha256=rev.sha(rev.REPORT),
            round1_supplement_sha256=rev.sha(sup.SUPP_REPORT),
            training_r2=training_r2,
            convergence_r2=conv_r2,
            vq_codebook_utilization=vq_audit,
            power_audit_r2=pwr,
            prior_sensitivity_iso=prior_check,
            latency_r2=lat,
            exp1_awgn_blr=awgn_blr,
            nominal_unit_n0_blr=nom_blr,
            exp2_iso_bit_es_and_eb=isobit_both,
            exp3_multi_cbr_blr=multicbr,
            multipath_stage1_unified=mp_s1,
            multipath_stage2_symmix_ablation=mp_s2,
            imperfect_csi_three_modes=imp_csi,
            kodim23_stage1_iso=kod23,
        )
        doc["verification"] = verify_doc_r2(doc)
        rev.save(doc, R2_REPORT)
        verify_r2_file(R2_REPORT)
        print(f"[R2 Complete] {R2_REPORT} sha256={rev.sha(R2_REPORT)}", flush=True)


def verify_doc_r2(doc: dict[str, Any]) -> dict[str, Any]:
    assert doc["round1_revision_sha256"] == rev.sha(rev.REPORT)
    assert doc["round1_supplement_sha256"] == rev.sha(sup.SUPP_REPORT)
    for name in R2_FILES:
        p = path_for_any(name)
        assert doc["training_r2"][name]["sha256"] == rev.sha(p)
    for vq_name in (rev.VQ, VQ_BLR):
        va = doc["vq_codebook_utilization"][vq_name]
        assert va["kodak24_4db"]["active_codes_gt0"] == 16
        assert va["clean300_4db"]["active_codes_gt0"] == 16

    indices = {n: np.random.default_rng(20261218).integers(0, n, size=(5000, n)) for n in rev.NIMG.values()}
    verified_cells: dict[str, dict[str, Any]] = {}
    tables = 0
    intervals = 0
    max_es_err = 0.0
    max_eb_err = 0.0

    def load_cell_any(rid: str) -> dict[str, Any]:
        if rid in verified_cells:
            return verified_cells[rid]
        p2 = CELLS_R2 / f"{rid}.json"
        p1 = OUT / "cells" / f"{rid}.json"
        path = p2 if p2.exists() else p1
        assert path.exists(), f"Missing cell cache {rid}"
        row = json.loads(path.read_text())
        assert row["id"] == rid
        verified_cells[rid] = row
        return row

    def walk(tree: Any) -> None:
        nonlocal tables, intervals, max_es_err, max_eb_err
        if not isinstance(tree, dict):
            return
        if "paired_ci95" not in tree or "rows" not in tree:
            for v in tree.values():
                walk(v)
            return
        tables += 1
        local_cells = {}
        for label, entry in tree["rows"].items():
            row = load_cell_any(entry["id"])
            local_cells[label] = row
            assert rev.summarize(row) == entry
            if row["key"].get("matched") and "power" in row and "max_abs_esn0_error_db" in row["power"]:
                max_es_err = max(max_es_err, float(row["power"]["max_abs_esn0_error_db"]))
            if "power" in row and "max_abs_ebn0_error_db" in row["power"]:
                max_eb_err = max(max_eb_err, float(row["power"]["max_abs_ebn0_error_db"]))
        for pair, metrics in tree["paired_ci95"].items():
            a, b = pair.split(" minus ")
            for metric, info in metrics.items():
                diff = np.subtract(local_cells[a]["per_sample"][metric], local_cells[b]["per_sample"][metric])
                n = len(diff)
                draws = diff[indices[n]].mean(axis=1)
                lo, hi = np.quantile(draws, [0.025, 0.975])
                assert abs(info["ci95_low"] - lo) < 1e-9 and abs(info["ci95_high"] - hi) < 1e-9
                assert abs(info["mean"] - diff.mean()) < 1e-9
                intervals += 1

    for section in (
        "exp1_awgn_blr",
        "nominal_unit_n0_blr",
        "exp2_iso_bit_es_and_eb",
        "exp3_multi_cbr_blr",
        "multipath_stage1_unified",
        "multipath_stage2_symmix_ablation",
        "imperfect_csi_three_modes",
    ):
        walk(doc[section])

    assert max_es_err < 5e-5 and max_eb_err < 5e-5
    return dict(
        unique_cells_verified=len(verified_cells),
        tables_verified=tables,
        paired_intervals_verified=intervals,
        max_abs_matched_esn0_error_db=max_es_err,
        max_abs_matched_ebn0_error_db=max_eb_err,
    )


def verify_r2_file(path: Path) -> None:
    def invalid(v: str) -> None:
        raise ValueError(f"Non-finite JSON constant {v}")

    doc = json.loads(path.read_text(), parse_constant=invalid)
    assert doc["status"] == "COMPLETE"
    v = verify_doc_r2(doc)
    assert doc["verification"] == v
    print(f"[Verified R2] {path} {v} sha256={rev.sha(path)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["train", "eval", "verify"], required=True)
    parser.add_argument("--model", choices=list(R2_FILES.keys()), default=None)
    args = parser.parse_args()
    setup_env()
    if args.phase == "train":
        if args.model:
            train_r2_model(args.model)
        else:
            for name in R2_FILES:
                train_r2_model(name)
                torch.cuda.empty_cache()
    elif args.phase == "eval":
        run_eval_r2()
    elif args.phase == "verify":
        verify_r2_file(R2_REPORT)


if __name__ == "__main__":
    main()
