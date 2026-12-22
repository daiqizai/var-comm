"""Phase-3 Hardened & Audit-Clean Master Training & Evaluation Suite for Track A (Swin-OMA-Flow).

Key Phase-3 Scientific & Engineering Guarantees:
  1. Strict Dataset Disjointness (`0/200` overlap between `ImageNet-Ext200` and `train_15k`, `val_500`,
     AND `calibration48` / `template.json` verified by SHA-256 and ImageNet IDs).
  2. Pre-Constructor RNG Seeding (`om.build_seeded_codec`) + Tensor-Equality Initialization Verification.
  3. Matched Pure-Image-MSE Convergence Objective Across All 5 Distortion-Mode Models:
     - `Subband-LMMSE`, `Hua-ICL (Gaussian, TWC 2026)`, `Hua-ICL (CAZAC ZC)`, `Ours-A1 (1-Ring ZC)`,
       and `Ours-A2 (4-Ring Gated OMA)` all converge under 100% Pure Image MSE (`w_sym -> 0` after warmup
       step 700/2200, and `.detach()` stop-gradient boundary on `unc_loss` verified by `autograd.grad`).
  4. Matched Perceptual & Flow Controls Across Stage-1B (`1,600` steps, `seed=20261241`):
     - `Hua_ICL_Perceptual_Flow`: Same 2-step Swin-Latent Flow + Rank-24 Decoder LoRA head on `Hua-ICL (Gaussian)`.
     - `Ours_OMA_DirectRefiner`: Exact 0-param-diff single-pass direct latent residual refiner (`fm_loss = 0`).
     - `Ours_Full_Swin_OMA_Flow`: Operator-guided 2-step velocity-matched Flow (`fm_loss > 0`, step-size
       randomization `{1, 2, 4}` for NFE stability, continuous `alpha in [0, 1]` with `alpha=0` bypass).
  5. Unified Single-Image & Dataset Variable-Length (`1008`-sym x `4*m` TBs) Causal CSI-RS 5G NR LDPC Path
     shared identically by quantitative tables and `figA4` visual plates.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
for _p in (THIS_DIR, THIS_DIR.parent / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from PIL import Image
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

import formal_common as fc
import oma_v2_models as om

CKPT_DIR = fc.CKPT_LOCAL
RES_DIR = fc.FORMAL_ROOT / "results"
for _d in (CKPT_DIR, RES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. Variable-Length 3GPP 5G NR LDPC Codec & Unified Causal CSI-RS BPG Engine
# ==============================================================================

class NRLDPCWordVar:
    """Exact `sym_len = 4 * (256 - R)` complex-symbol 3GPP 5G NR LDPC Transport Block codec."""

    def __init__(self, mcs: int, dl_lib: ct.CDLL, sym_len: int = 1008) -> None:
        fc._require_py3gpp()
        self.mcs = mcs
        self.LEN = sym_len
        self.q, self.r = fc.MCS_TABLE_3GPP[mcs]
        self.E = self.LEN * self.q
        self.mod = {2: "QPSK", 4: "16QAM", 6: "64QAM"}[self.q]
        prb_map = {1020: (12, 85), 1016: (8, 127), 1008: (8, 126), 992: (8, 124)}
        nprb, nre = prb_map.get(self.LEN, (8, max(1, self.LEN // 8)))
        self.A = int(fc.nr.nrTBS(self.mod, 1, nprb, nre, self.r / 1024.0))
        info = fc.nr.nrDLSCHInfo(self.A, self.r / 1024.0)
        assert info["C"] == 1
        self.bg = int(info["BGN"])
        self.poly = info["CRC"]
        self.B = self.A + int(info["L"])
        self.Z = int(info["Zc"])
        self.K = int(info["K"])
        self.N = int(info["N"])
        self.iLS = next(i for i, grp in enumerate(fc.getZarray()) if self.Z in grp)
        self.bm = fc._load_basegraph(self.iLS, self.bg)
        self.const, self.labels = fc.qam_constellation_3gpp(self.q)

        marked = np.arange(self.N, dtype=int)
        full_i = marked + 2 * self.Z
        marked[(full_i >= self.B) & (full_i < self.K)] = -1
        self.rm_map = fc.nr.nrRateMatchLDPC(marked[:, None], self.E, 0, self.mod, 1).astype(int).ravel()

        rows, cols = np.nonzero(self.bm >= 0)
        self.cols = np.ascontiguousarray(cols, dtype=np.int32)
        self.shifts = np.ascontiguousarray(self.bm[rows, cols] % self.Z, dtype=np.int32)
        self.start = np.ascontiguousarray(np.r_[0, np.cumsum(np.bincount(rows, minlength=len(self.bm)))], dtype=np.int32)
        self.decoder = dl_lib.nr_decode

    def encode_and_modulate(self, payload_bits: np.ndarray) -> np.ndarray:
        out = np.empty((len(payload_bits), self.LEN), dtype=np.complex64)
        weights = (1 << np.arange(self.q - 1, -1, -1)).astype(np.int32)
        for i, pb in enumerate(payload_bits):
            u = fc._crc_encode(pb, self.poly)
            v = np.zeros(self.K, dtype=np.uint8)
            v[: self.B] = u
            full = fc._encode_thangaraj(self.bm, self.Z, v).astype(np.uint8)
            coded = full[2 * self.Z :][self.rm_map]
            idx = coded.reshape(-1, self.q) @ weights
            out[i] = self.const[idx]
        return out

    def demap_and_decode(self, y_obs: np.ndarray, noise_var: np.ndarray) -> tuple[np.ndarray, int]:
        dists = np.abs(y_obs[..., None] - self.const[None, None, :]) ** 2
        llrs = np.stack(
            [
                dists[..., self.labels[:, b] == 1].min(axis=-1) - dists[..., self.labels[:, b] == 0].min(axis=-1)
                for b in range(self.q)
            ],
            axis=-1,
        )
        llrs = (llrs / np.maximum(noise_var[..., None], 1e-6)).reshape(len(y_obs), self.E).astype(np.float32)

        dec_payloads = np.zeros((len(y_obs), self.A), dtype=np.uint8)
        ok_count = 0
        map_idx = self.rm_map + 2 * self.Z
        for i in range(len(y_obs)):
            v = np.zeros(self.N + 2 * self.Z, dtype=np.float32)
            np.add.at(v, map_idx, np.clip(llrs[i], -50.0, 50.0))
            v[self.B : self.K] = 64.0
            self.decoder(v, self.Z, len(self.bm), self.start, self.cols, self.shifts, 20)
            u_hat = (v[: self.B] < 0.0).astype(np.uint8)
            p_hat = u_hat[: self.A]
            if np.array_equal(fc._crc_encode(p_hat, self.poly), u_hat):
                ok_count += 1
            dec_payloads[i] = p_hat
        return dec_payloads, ok_count


_NR_VAR_CACHE: dict[int, dict[int, NRLDPCWordVar]] = {}


def get_nr_var_codecs(nr_eng: fc.Authentic5GNRLDPCEngine, sym_len: int) -> dict[int, NRLDPCWordVar]:
    if sym_len not in _NR_VAR_CACHE:
        _NR_VAR_CACHE[sym_len] = {m: NRLDPCWordVar(m, nr_eng.dl, sym_len=sym_len) for m in fc.MCS_TABLE_3GPP}
    return _NR_VAR_CACHE[sym_len]


@torch.no_grad()
def eval_official_swinjscc_mcbr(
    swin_model: nn.Module,
    x: Tensor,
    condition_name: str,
    *,
    rate_k: int = 32,
    snr_db: float = 10.0,
    ibo_db: float = 2.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Official SwinJSCC (w/ SA&RA, fixed-support protocol adaptation, 100% payload = 4,096 syms/frame)
    with identical 16-subband frequency interleaving and 10-bit quantized AGC scalar."""
    b, _, h, w = x.shape
    hs, ws = h // 16, w // 16
    bh, bw = hs // 16, ws // 16
    m = rate_k // 32
    nf = b * m * bh * bw
    dev = x.device

    nom_snr = 13.0 if condition_name == "multipath_mismatch" else float(snr_db)
    snr_t = x.new_full((b, 1), nom_snr)
    z320 = fc.swin_encode_320(swin_model.encoder, swin_model.decoder, x, snr_t, rate_k=rate_k)
    ids_k = torch.tensor(fc.SWIN_TEMPLATES[rate_k], device=dev, dtype=torch.long)
    sel = z320.index_select(1, ids_k)

    tiles_flat = (
        sel.view(b, m, 32, bh, 16, bw, 16)
        .permute(0, 1, 3, 5, 4, 6, 2)
        .reshape(nf, 256, 16, 2)
        .permute(0, 2, 1, 3)
        .reshape(nf, 4096, 2)
    )
    inv_perm, fwd_restore = om._get_subband_interleave_perm(dev)
    tiles = tiles_flat.index_select(1, inv_perm).view(nf, om.N_SUBBANDS, om.N_SYMS_PER_SB, 2)
    sc = torch.complex(tiles[..., 0].float(), tiles[..., 1].float())
    amp_raw = sc.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()
    amp_q10 = om.quantize_frame_amp_10bit(amp_raw, training=False)
    s_unit = sc / amp_raw

    y_c, _ = om.apply_literature_named_channel(s_unit, condition_name, snr_db=snr_db, ibo_db=ibo_db, generator=generator)
    rec_c = y_c * amp_q10
    rec_iq = torch.stack([rec_c.real, rec_c.imag], dim=-1).reshape(nf, 4096, 2)
    tok_iq = rec_iq.index_select(1, fwd_restore).view(nf, 16, 256, 2).permute(0, 2, 1, 3).reshape(nf, 256, 32)
    y_sel = (
        tok_iq.view(b, m, bh, bw, 16, 16, 32)
        .permute(0, 1, 6, 2, 4, 3, 5)
        .reshape(b, rate_k, hs, ws)
        .to(dtype=z320.dtype)
    )
    full = z320.new_zeros((b, 320, hs, ws)).index_copy(1, ids_k, y_sel)
    return fc.swin_decode_320(swin_model.encoder, swin_model.decoder, full, snr_t)


@torch.no_grad()
def transmit_single_bpg_5gnr_pilot(
    nr_eng: fc.Authentic5GNRLDPCEngine,
    lad: list[dict[str, Any]],
    img_shape: tuple[int, int, int],
    device: torch.device,
    *,
    base_frames: int,
    rate_k: int = 32,
    n_probes_per_sb: int = 4,
    condition_name: str,
    snr_db: float = 10.0,
    ibo_db: float = 2.0,
    margin_db: float = 1.15,
    rng: np.random.Generator,
    gen: torch.Generator,
) -> tuple[Tensor, dict[str, Any]]:
    """Single-image causal CSI-RS pilot-sounded variable-length (`4*(256-R)`) 5G NR LDPC + BPG transmission.
    Shared identically between dataset tables and `figA4` visual plates."""
    m = rate_k // 32
    num_frames = base_frames * m
    n_data = om.N_SYMS_PER_SB - n_probes_per_sb
    sym_len = 4 * n_data
    num_tbs = 4 * num_frames
    total_payload_cap = num_tbs * sym_len
    var_codecs = get_nr_var_codecs(nr_eng, sym_len)
    zc_p = om.make_zadoff_chu_pilots_var(device, n_probes_per_sb=n_probes_per_sb)
    p_frames = zc_p.unsqueeze(0).expand(num_frames, -1, -1)

    ch_state = om.sample_literature_channel_state(num_frames, condition_name, device, generator=gen)
    if condition_name == "multipath_mismatch":
        pred_sinr = 10.0 ** (13.0 / 10.0)
    else:
        dummy_d = torch.complex(
            torch.randn((num_frames, om.N_SUBBANDS, n_data), device=device, generator=gen) * math.sqrt(0.5),
            torch.randn((num_frames, om.N_SUBBANDS, n_data), device=device, generator=gen) * math.sqrt(0.5),
        )
        probe_tx = torch.cat([p_frames, dummy_d], dim=-1)
        probe_tx = probe_tx / probe_tx.abs().square().mean(dim=(1, 2), keepdim=True).sqrt()
        probe_rx, _ = om.apply_literature_named_channel(
            probe_tx, condition_name, snr_db=snr_db, ibo_db=ibo_db, generator=gen, channel_state=ch_state,
        )
        _, _, ev0, _ = om.subband_robust_lmmse_var(p_frames, probe_rx[:, :, :n_probes_per_sb], probe_rx[:, :, n_probes_per_sb:])
        pred_sinr = ((1.0 - ev0.clamp(1e-4, 0.99)) / ev0.clamp(1e-4, 0.99)).cpu().numpy().reshape(-1)

    mcs = nr_eng.select_mcs_miesm(pred_sinr, margin_db=margin_db)
    w = var_codecs[mcs]
    cap_bits = num_tbs * w.A
    chosen_row = None
    for r_row in reversed(lad):
        if r_row["bits"] <= cap_bits:
            chosen_row = r_row
            break

    if chosen_row is None:
        return torch.full((1, *img_shape), 0.5, dtype=torch.float32), {
            "tb_bler": 1.0,
            "outage": 1.0,
            "source_rate_outage": 1.0,
            "crc_outage": 0.0,
            "coded_symbol_occupancy_pct": 0.0,
            "source_bit_utilization_pct": 0.0,
            "mcs": int(mcs),
        }

    n_used_tbs = max(1, math.ceil(chosen_row["bits"] / w.A))
    padded = np.zeros(num_tbs * w.A, dtype=np.uint8)
    padded[: chosen_row["bits"]] = chosen_row["bit_arr"]
    if num_tbs * w.A > chosen_row["bits"]:
        padded[chosen_row["bits"] :] = rng.integers(0, 2, size=num_tbs * w.A - chosen_row["bits"], dtype=np.uint8)

    qam_tbs = w.encode_and_modulate(padded.reshape(num_tbs, w.A))
    perm = np.arange(total_payload_cap).reshape(num_tbs, sym_len).T.reshape(-1)
    inv_perm = np.argsort(perm)
    s_flat = qam_tbs.reshape(-1)[perm]

    s_d = torch.from_numpy(s_flat).to(device).view(num_frames, om.N_SUBBANDS, n_data)
    tx_f = torch.cat([p_frames, s_d], dim=-1)
    tx_f = tx_f / tx_f.abs().square().mean(dim=(1, 2), keepdim=True).sqrt()
    rx_f, _ = om.apply_literature_named_channel(
        tx_f, condition_name, snr_db=snr_db, ibo_db=ibo_db, generator=gen, channel_state=ch_state,
    )
    s_eq, _, err_v, _ = om.subband_robust_lmmse_var(p_frames, rx_f[:, :, :n_probes_per_sb], rx_f[:, :, n_probes_per_sb:])
    gain = (1.0 - err_v.clamp(1e-4, 0.95)).unsqueeze(-1)
    s_unb = (s_eq / gain).reshape(-1).cpu().numpy()
    v_eff = (err_v / (1.0 - err_v.clamp(1e-4, 0.95))).unsqueeze(-1).expand_as(s_eq.real).reshape(-1).cpu().numpy().astype(np.float32)

    obs_tb = s_unb[inv_perm].reshape(num_tbs, sym_len)
    var_tb = v_eff[inv_perm].reshape(num_tbs, sym_len)
    dec_bits, n_ok = w.demap_and_decode(obs_tb[:n_used_tbs], var_tb[:n_used_tbs])
    tb_bler = 1.0 - (n_ok / float(n_used_tbs))
    src_util = 100.0 * float(chosen_row["bits"]) / float(max(cap_bits, 1))
    if n_ok == n_used_tbs and np.array_equal(dec_bits.reshape(-1)[: chosen_row["bits"]], chosen_row["bit_arr"]):
        rec = torch.from_numpy(chosen_row["rec_u8"]).unsqueeze(0).float().div_(255.0)
        outage, crc_out = 0.0, 0.0
    else:
        rec = torch.full((1, *img_shape), 0.5, dtype=torch.float32)
        outage, crc_out = 1.0, 1.0
    return rec, {
        "tb_bler": tb_bler,
        "outage": outage,
        "source_rate_outage": 0.0,
        "crc_outage": crc_out,
        "coded_symbol_occupancy_pct": 100.0,
        "source_bit_utilization_pct": src_util,
        "mcs": int(mcs),
    }


@torch.no_grad()
def eval_bpg_5gnr_pilot_mcbr(
    nr_eng: fc.Authentic5GNRLDPCEngine,
    ladders: list[list[dict[str, Any]]],
    targets_u8: list[np.ndarray] | np.ndarray,
    refs: dict[str, Any],
    evaluator: fc.FormalMetricEvaluator,
    *,
    base_frames: int,
    rate_k: int = 32,
    n_probes_per_sb: int = 4,
    condition_name: str,
    snr_db: float = 10.0,
    ibo_db: float = 2.0,
    margin_db: float = 1.15,
    seed: int = 9700,
) -> dict[str, Any]:
    dev = evaluator.device
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    recs: list[Tensor] = []
    blers, outages, src_outs, crc_outs, sym_occs, bit_utils = [], [], [], [], [], []
    for i, lad in enumerate(ladders):
        shp = tuple(targets_u8[i].shape)
        rec_i, st = transmit_single_bpg_5gnr_pilot(
            nr_eng, lad, shp, dev,
            base_frames=base_frames, rate_k=rate_k, n_probes_per_sb=n_probes_per_sb,
            condition_name=condition_name, snr_db=snr_db, ibo_db=ibo_db, margin_db=margin_db,
            rng=rng, gen=gen,
        )
        recs.append(rec_i)
        blers.append(st["tb_bler"])
        outages.append(st["outage"])
        src_outs.append(st["source_rate_outage"])
        crc_outs.append(st["crc_outage"])
        sym_occs.append(st["coded_symbol_occupancy_pct"])
        bit_utils.append(st["source_bit_utilization_pct"])

    if isinstance(targets_u8, list):
        gt_list = [torch.from_numpy(arr).unsqueeze(0).float().div_(255.0) for arr in targets_u8]
        ev = evaluator.evaluate_dataset(recs, gt_list, refs)
    else:
        ev = evaluator.evaluate_dataset(torch.cat(recs, dim=0), torch.from_numpy(targets_u8).float().div_(255.0), refs)

    ev["means"]["tb_bler"] = round(float(np.mean(blers)), 4)
    ev["means"]["outage_pct"] = round(float(np.mean(outages) * 100.0), 2)
    ev["means"]["source_rate_outage_pct"] = round(float(np.mean(src_outs) * 100.0), 2)
    ev["means"]["crc_outage_pct"] = round(float(np.mean(crc_outs) * 100.0), 2)
    ev["means"]["coded_symbol_occupancy_pct"] = round(float(np.mean(sym_occs)), 2)
    ev["means"]["source_bit_utilization_pct"] = round(float(np.mean(bit_utils)), 2)
    return ev


# ==============================================================================
# 2. Stage-1A (Matched Pure-Image-MSE Convergence) & Stage-1B (Matched Flow/Refiner)
# ==============================================================================

def train_stage1a_det_model(
    name: str,
    variant: str,
    train_mmap: np.ndarray,
    device: torch.device,
    *,
    fixed_zc_probes: bool = False,
    steps: int = 2200,
    batch_size: int = 16,
    seed: int = 20261234,
) -> om.SwinTrackACodecV2:
    # Set global RNG seed BEFORE constructing `SwinTrackACodecV2`!
    model = om.build_seeded_codec(seed, variant, use_flow=False, fixed_zc_probes=fixed_zc_probes, device=device)
    ckpt_p = CKPT_DIR / f"{name}.pt"
    if ckpt_p.exists():
        om.load_verified_ckpt(model, ckpt_p, device)
        model.eval()
        print(f"[Stage1A] Loaded lossless cached {name} ({ckpt_p.stat().st_size / 1e6:.1f} MB)", flush=True)
        return model

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    total_p = sum(p.numel() for p in model.parameters()) / 1e6
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[Stage1A] Meta-training Distortion-Mode Multi-CBR {name} (Total={total_p:.2f}M, Train={train_p:.2f}M, seed={seed}) for {steps} steps...", flush=True)

    backbone_params, front_params = [], []
    for pn, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pn.startswith(("encoder.", "decoder.")):
            backbone_params.append(p)
        else:
            front_params.append(p)

    groups = [{"params": backbone_params, "lr": 2.8e-5, "weight_decay": 1e-4}]
    if front_params:
        groups.append({"params": front_params, "lr": 3.0e-4, "weight_decay": 1e-4})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-6)
    rng = np.random.default_rng(seed)
    n_tr = len(train_mmap)
    t0 = time.time()
    model.train()

    rates = (32, 64, 96)
    rate_probs = (0.52, 0.24, 0.24)
    probe_choices = (1, 2, 4, 8)
    probe_probs = (0.08, 0.12, 0.68, 0.12)
    warmup_sym_steps = int(round(0.32 * steps))  # 704 steps warmup -> final 1,496 steps 100% Pure Image MSE!

    for step in range(1, steps + 1):
        idx = rng.integers(0, n_tr, size=batch_size)
        xb = torch.from_numpy(np.array(train_mmap[idx])).to(device, dtype=torch.float32).div_(255.0)
        rk = int(rng.choice(rates, p=rate_probs))
        rp = int(rng.choice(probe_choices, p=probe_probs))
        m_frames = rk // 32

        true_snr_img = torch.empty((batch_size,), device=device).uniform_(0.2, 18.5)
        nom_snr = torch.where(
            torch.rand((batch_size,), device=device) < 0.25,
            torch.empty((batch_size,), device=device).uniform_(4.0, 15.0),
            true_snr_img,
        )
        true_snr_nf = true_snr_img.unsqueeze(1).expand(batch_size, m_frames).reshape(-1)

        def _meta_ch(tx_f: Tensor) -> Tensor:
            y_f, _ = om.apply_meta_training_random_operator_v2(tx_f, true_snr_nf)
            return y_f

        w_sym = 0.12 * max(0.0, 1.0 - float(step) / float(max(warmup_sym_steps, 1)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, aud = model.forward_codec(
                xb, _meta_ch, rate_k=rk, n_probes_per_sb=rp, tx_nominal_snr_db=nom_snr,
                flow_steps=0, alpha=0.0, return_audit=True,
            )
            mse = F.mse_loss(rec, xb)
            # `unc_loss` is strictly stop-gradient detached from backbone/equalizer; `w_sym == 0` after warmup!
            loss = mse + w_sym * aud["sym_loss"] + 0.06 * aud["unc_loss"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

        if step % 440 == 0 or step == steps:
            psnr = float(fc.batch_psnr(rec.detach().float(), xb).mean().item())
            print(
                f"  [{name}] step {step:4d}/{steps} (k={rk}, R={rp}, w_sym={w_sym:.3f}) | mse={mse.item():.5f} "
                f"| sym={aud['sym_loss'].item():.4f} | unc={aud['unc_loss'].item():.4f} | psnr={psnr:.2f} dB | {time.time()-t0:.1f}s",
                flush=True,
            )

    meta_info = {"seed": seed, "steps": steps, "warmup_sym_steps": warmup_sym_steps}
    om.save_verified_ckpt(model, ckpt_p, head_only=False, use_fp16=False, meta=meta_info)
    print(f"[Stage1A] Saved lossless FP32 {ckpt_p.name} ({ckpt_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    model.eval()
    return model


def train_stage1b_flow_head(
    name: str,
    variant: str,
    flow_guidance: str,
    base_det_ckpt: Path,
    train_mmap: np.ndarray,
    lpips_loss_fn: nn.Module,
    device: torch.device,
    *,
    fixed_zc_probes: bool = False,
    steps: int = 1600,
    batch_size: int = 16,
    seed: int = 20261241,
    ref_init_sd: dict[str, Tensor] | None = None,
) -> om.SwinTrackACodecV2:
    assert base_det_ckpt.exists(), f"Missing base det ckpt: {base_det_ckpt}"
    # Construct model AFTER setting RNG seed!
    model = om.build_seeded_codec(
        seed, variant, use_flow=True, flow_guidance=flow_guidance, fixed_zc_probes=fixed_zc_probes, device=device,
    )
    if ref_init_sd is not None:
        # Copy shared head initialization tensors verbatim so `direct_refiner`, `full`, and `hua_flow` start from
        # bit-identical Flow/LoRA/Adapter initial weights!
        cur_sd = model.state_dict()
        head_prefixes = ("flow.", "op_flow_proj.", "perc_adapter.", "dummy_op_tokens")
        for k, v in ref_init_sd.items():
            if k.startswith(head_prefixes) or ".lora_" in k:
                cur_sd[k].copy_(v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
                assert torch.equal(cur_sd[k].cpu(), v.to(dtype=cur_sd[k].dtype)), f"Head copy failed on {k}"

    om.load_verified_ckpt(model, base_det_ckpt, device, expected_head_only=False)
    model.freeze_base_for_flow_stage()

    ckpt_p = CKPT_DIR / f"{name}.pt"
    if ckpt_p.exists():
        om.load_verified_ckpt(model, ckpt_p, device, expected_head_only=True)
        model.eval()
        print(f"[Stage1B] Loaded lossless cached head {name} ({ckpt_p.stat().st_size / 1e6:.2f} MB)", flush=True)
        return model

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    total_p = sum(p.numel() for p in model.parameters()) / 1e6
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[Stage1B] Training Perceptual Head {name} ({flow_guidance}, Total={total_p:.4f}M, TrainHead={train_p:.4f}M, seed={seed}) for {steps} steps...", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2.6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)
    rng = np.random.default_rng(seed)
    n_tr = len(train_mmap)
    t0 = time.time()

    model.eval()
    model.flow.train()
    model.op_flow_proj.train()
    model.perc_adapter.train()

    rates = (32, 64, 96)
    rate_probs = (0.55, 0.23, 0.22)
    nfe_choices = (1, 2, 4)
    nfe_probs = (0.15, 0.65, 0.20)

    for step in range(1, steps + 1):
        idx = rng.integers(0, n_tr, size=batch_size)
        xb = torch.from_numpy(np.array(train_mmap[idx])).to(device, dtype=torch.float32).div_(255.0)
        rk = int(rng.choice(rates, p=rate_probs))
        m_frames = rk // 32
        alpha_cur = 1.0 if rng.random() < 0.78 else float(rng.uniform(0.25, 0.95))
        fs_cur = 1 if flow_guidance == "direct_refiner" else int(rng.choice(nfe_choices, p=nfe_probs))

        true_snr_img = torch.empty((batch_size,), device=device).uniform_(0.2, 18.5)
        nom_snr = torch.where(
            torch.rand((batch_size,), device=device) < 0.25,
            torch.empty((batch_size,), device=device).uniform_(4.0, 15.0),
            true_snr_img,
        )
        true_snr_nf = true_snr_img.unsqueeze(1).expand(batch_size, m_frames).reshape(-1)

        def _meta_ch(tx_f: Tensor) -> Tensor:
            y_f, _ = om.apply_meta_training_random_operator_v2(tx_f, true_snr_nf)
            return y_f

        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, aud = model.forward_codec(
                xb, _meta_ch, rate_k=rk, n_probes_per_sb=4, tx_nominal_snr_db=nom_snr,
                flow_steps=fs_cur, alpha=alpha_cur, return_audit=True,
            )
            if flow_guidance != "direct_refiner":
                assert float(aud["fm_loss"].detach().item()) > 0.0 or step == 1, "fm_loss unexpectedly zero!"
            mse = F.mse_loss(rec, xb)
            lp = lpips_loss_fn(rec.float() * 2.0 - 1.0, xb * 2.0 - 1.0).mean()
            loss = mse + (0.024 * alpha_cur) * lp + 0.14 * aud["fm_loss"] + 0.10 * aud["lat_l1_loss"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step % 320 == 0 or step == steps:
            psnr = float(fc.batch_psnr(rec.detach().float(), xb).mean().item())
            print(
                f"  [{name}] step {step:4d}/{steps} (k={rk}, nfe={fs_cur}, a={alpha_cur:.2f}) | mse={mse.item():.5f} "
                f"| lpips={lp.item():.4f} | fm={aud['fm_loss'].item():.4f} | psnr={psnr:.2f} dB | {time.time()-t0:.1f}s",
                flush=True,
            )

    meta_info = {"seed": seed, "steps": steps, "base_det_ckpt": base_det_ckpt.name}
    om.save_verified_ckpt(model, ckpt_p, head_only=True, use_fp16=False, meta=meta_info)
    print(f"[Stage1B] Saved lossless FP32 head {ckpt_p.name} ({ckpt_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    model.eval()
    return model


# ==============================================================================
# 3. Diagnostic Experiments: Iso-SNR Operator Probe, Impulse Tracking & Latency
# ==============================================================================

@torch.no_grad()
def run_iso_snr_pca_and_impulse_diagnostics(
    oma_flow_model: om.SwinTrackACodecV2,
    im_u8: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    fam_specs = [
        ("Clean AWGN", "awgn", 10.0, 2.0),
        ("3GPP Rapp SSPA (IBO=1dB)", "rapp_sspa", 10.0, 1.0),
        ("Middleton Class-A (A=0.1)", "middleton_a", 10.0, 2.0),
        ("RF I/Q Imb. + Phase Noise", "iq_phasenoise", 10.0, 2.0),
        ("3GPP 16-SB Multipath", "multipath_mismatch", 10.0, 2.0),
    ]
    gen = torch.Generator(device=device).manual_seed(20261288)
    x_all = torch.from_numpy(im_u8).float().div_(255.0)
    feats_list, labels_list, sig_by_fam = [], [], {}

    for c_idx, (label_name, cname, snr_v, ibo_v) in enumerate(fam_specs):
        c_vecs, sigs = [], []
        for s in range(0, 200, 25):
            xb = x_all[s : s + 25].to(device)

            def _ch(tx_f: Tensor) -> Tensor:
                if cname == "multipath_mismatch":
                    st = om.sample_literature_channel_state(len(tx_f), "multipath_mismatch", device, generator=gen)
                    std = math.sqrt(0.5 * (10.0 ** (-10.0 / 10.0)))
                    w = torch.complex(
                        torch.randn(tx_f.shape, device=device, generator=gen) * std,
                        torch.randn(tx_f.shape, device=device, generator=gen) * std,
                    )
                    return st["H_sb"].unsqueeze(-1) * tx_f + w
                y_f, _ = om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=gen)
                return y_f

            _, aud = oma_flow_model.forward_codec(xb, _ch, rate_k=32, tx_nominal_snr_db=10.0, flow_steps=0, alpha=0.0, return_audit=True)
            c_vecs.append(aud["c_global"].float().cpu().numpy())
            sigs.extend(aud["sigma_ch"].float().cpu().tolist())

        arr = np.concatenate(c_vecs, axis=0)
        feats_list.append(arr)
        labels_list.append(np.full(200, c_idx, dtype=np.int64))
        sig_by_fam[label_name] = {
            "mean_sigma_ch": round(float(np.mean(sigs)), 4),
            "std_sigma_ch": round(float(np.std(sigs)), 4),
        }

    x_mat = np.concatenate(feats_list, axis=0)
    y_vec = np.concatenate(labels_list, axis=0)
    tr_mask = np.tile(np.r_[np.ones(120, dtype=bool), np.zeros(80, dtype=bool)], 5)
    te_mask = ~tr_mask
    mu_x = x_mat[tr_mask].mean(axis=0, keepdims=True)
    x_c = x_mat - mu_x
    y_oh = np.eye(5)[y_vec[tr_mask]]
    w_ridge = np.linalg.solve(x_c[tr_mask].T @ x_c[tr_mask] + 1.0 * np.eye(x_mat.shape[1]), x_c[tr_mask].T @ y_oh)
    preds = (x_c[te_mask] @ w_ridge).argmax(axis=1)
    acc = float((preds == y_vec[te_mask]).mean() * 100.0)

    # Fit 2D PCA and 4D Regularized Fisher LDA strictly on training split (`tr_mask`) and project held-out test split (`te_mask`)!
    _, s_svd, vt = np.linalg.svd(x_c[tr_mask], full_matrices=False)
    var_exp = (s_svd[:3] ** 2) / np.sum(s_svd ** 2)
    coords_2d_te = x_c[te_mask] @ vt[:2].T
    y_tr = y_vec[tr_mask]
    y_te = y_vec[te_mask]
    pca_points = {
        label_name: np.round(coords_2d_te[y_te == c_idx][:45], 4).tolist()
        for c_idx, (label_name, _, _, _) in enumerate(fam_specs)
    }

    cm_5x5 = np.zeros((5, 5), dtype=int)
    for yt, yp in zip(y_te, preds):
        cm_5x5[int(yt), int(yp)] += 1

    sw = np.zeros((x_mat.shape[1], x_mat.shape[1]), dtype=np.float64)
    sb = np.zeros((x_mat.shape[1], x_mat.shape[1]), dtype=np.float64)
    xc_tr = x_c[tr_mask].astype(np.float64)
    xc_te = x_c[te_mask].astype(np.float64)
    for c_idx in range(5):
        xc_c = xc_tr[y_tr == c_idx]
        mc_c = xc_c.mean(axis=0, keepdims=True)
        sw += (xc_c - mc_c).T @ (xc_c - mc_c)
        sb += len(xc_c) * (mc_c.T @ mc_c)
    sw_reg = sw / len(xc_tr) + 1e-2 * np.eye(x_mat.shape[1])
    sb_n = sb / len(xc_tr)
    ew, vw = np.linalg.eigh(sw_reg)
    sw_inv_sqrt = vw @ np.diag(1.0 / np.sqrt(ew)) @ vw.T
    el, vl = np.linalg.eigh(sw_inv_sqrt @ sb_n @ sw_inv_sqrt)
    ord_l = np.argsort(el)[::-1]
    w_lda = sw_inv_sqrt @ vl[:, ord_l[:4]]
    zl_tr = xc_tr @ w_lda
    for d_i, ref_c in [(0, 1), (1, 4), (2, 3), (3, 0)]:
        if zl_tr[y_tr == ref_c, d_i].mean() < 0.0:
            w_lda[:, d_i] *= -1.0
    zl_tr = xc_tr @ w_lda
    zl_te = xc_te @ w_lda
    lda_ratio = el[ord_l[:4]] / np.sum(el[ord_l[:4]])

    cents_3d = np.stack([zl_tr[y_tr == c_i, :3].mean(axis=0) for c_i in range(5)])
    pr_3d = ((zl_te[:, None, :3] - cents_3d[None, :, :]) ** 2).sum(axis=-1).argmin(axis=1)
    acc_lda_3d = float((pr_3d == y_te).mean() * 100.0)

    zb_tr = np.c_[zl_tr, np.ones(len(zl_tr))]
    zb_te = np.c_[zl_te, np.ones(len(zl_te))]
    reg_m = 1e-2 * np.eye(5)
    reg_m[-1, -1] = 0.0
    w_l4 = np.linalg.solve(zb_tr.T @ zb_tr + reg_m, zb_tr.T @ np.eye(5)[y_tr])
    acc_lda_4d = float(((zb_te @ w_l4).argmax(axis=1) == y_te).mean() * 100.0)

    lda_points = {
        label_name: np.round(zl_te[y_te == c_idx][:45], 4).tolist()
        for c_idx, (label_name, _, _, _) in enumerate(fam_specs)
    }

    g_imp = torch.Generator(device=device).manual_seed(20261299)
    x_one = x_all[:1].to(device)
    captured: dict[str, Tensor] = {}

    def _cap_mid(tx_f: Tensor) -> Tensor:
        y_f, meta = om.apply_literature_named_channel(
            tx_f, "middleton_a", snr_db=8.0, generator=g_imp, return_impulse_energy=True,
        )
        captured["data_noise_amp"] = meta["noise_energy"][:, :, 4:].sqrt()
        return y_f

    _, aud_imp = oma_flow_model.forward_codec(x_one, _cap_mid, rate_k=32, tx_nominal_snr_db=8.0, flow_steps=2, alpha=1.0, return_audit=True)
    gt_amp = captured["data_noise_amp"].reshape(-1).float().cpu().numpy()
    pred_sig = aud_imp["sigma_sym_raw"].reshape(-1).float().cpu().numpy()

    win_len = 160
    best_s, best_var = 0, -1.0
    for s0 in range(0, len(gt_amp) - win_len, 40):
        v = float(np.std(gt_amp[s0 : s0 + win_len]))
        if v > best_var:
            best_var = v
            best_s = s0

    gt_clip = np.clip(gt_amp, 0.0, 2.5)
    corr_r_trace_raw = float(np.corrcoef(gt_amp[best_s : best_s + win_len], pred_sig[best_s : best_s + win_len])[0, 1])
    corr_r_trace_clip = float(np.corrcoef(gt_clip[best_s : best_s + win_len], pred_sig[best_s : best_s + win_len])[0, 1])
    corr_r_all_clip = float(np.corrcoef(gt_clip, pred_sig)[0, 1])

    return {
        "iso_snr_db": 10.0,
        "linear_probe_5class_acc_pct": round(acc, 2),
        "pca_explained_variance_ratio": [round(float(var_exp[0]), 4), round(float(var_exp[1]), 4), round(float(var_exp[2]), 4)],
        "lda_discriminant_power_ratio": [round(float(v), 4) for v in lda_ratio],
        "lda_3d_nearest_centroid_acc_pct": round(acc_lda_3d, 2),
        "lda_4d_linear_acc_pct": round(acc_lda_4d, 2),
        "confusion_matrix_5x5_heldout": cm_5x5.tolist(),
        "sigma_ch_by_family": sig_by_fam,
        "pca_2d_points_heldout": pca_points,
        "lda_4d_points_heldout": lda_points,
        "impulse_localization": {
            "pearson_r_trace_160_raw": round(corr_r_trace_raw, 4),
            "pearson_r_trace_160_clipped": round(corr_r_trace_clip, 4),
            "pearson_r_all_4032_syms_clipped": round(corr_r_all_clip, 4),
            "trace_160_gt_noise_amp": np.round(gt_amp[best_s : best_s + win_len], 4).tolist(),
            "trace_160_pred_sigma_sym": np.round(pred_sig[best_s : best_s + win_len], 4).tolist(),
        },
    }


@torch.no_grad()
def run_complexity_and_latency_benchmark(
    swin_official: nn.Module,
    meta_lmmse: om.SwinTrackACodecV2,
    hua_icl_gauss: om.SwinTrackACodecV2,
    ours_full: om.SwinTrackACodecV2,
    nr_eng: fc.Authentic5GNRLDPCEngine,
    im_u8: np.ndarray,
    k_u8: list[np.ndarray],
    device: torch.device,
    ours_direct: om.SwinTrackACodecV2 | None = None,
) -> dict[str, Any]:
    """Component-level synchronized TX/RX codec processing latency on NVIDIA A800 + CPU libbpg/C-LDPC."""
    x256 = torch.from_numpy(im_u8[:1]).float().div_(255.0).to(device)
    x768 = torch.from_numpy(k_u8[0]).unsqueeze(0).float().div_(255.0).to(device)
    snr_t = torch.tensor([10.0], device=device)

    def _bench_tx_rx(encode_fn, decode_fn, n_warm: int = 8, n_rep: int = 30) -> tuple[float, float]:
        for _ in range(n_warm):
            pkt = encode_fn()
            _ = decode_fn(pkt)
        torch.cuda.synchronize(device)
        t_tx, t_rx = [], []
        for _ in range(n_rep):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            pkt = encode_fn()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            _ = decode_fn(pkt)
            torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            t_tx.append((t1 - t0) * 1000.0)
            t_rx.append((t2 - t1) * 1000.0)
        return round(float(np.median(t_tx)), 2), round(float(np.median(t_rx)), 2)

    def _bench_codec_v2(mdl: om.SwinTrackACodecV2, x_in: Tensor, flow_steps: int, alpha: float) -> tuple[float, float]:
        b, _, h, w = x_in.shape
        hs, ws = h // 16, w // 16
        ids32 = torch.tensor(fc.SWIN_NESTED_96[:32], device=device, dtype=torch.long)

        def _tx():
            z320 = fc.swin_encode_320(mdl.encoder, mdl.decoder, x_in, snr_t, rate_k=32)
            z_sel = z320.index_select(1, ids32)
            s_data, amp_q10, grid_meta = om.pack_kch_to_frames(z_sel, rate_k=32, n_probes_per_sb=4, training=False)
            nf = s_data.shape[0]
            if mdl.variant in ("oma", "oma_frozen4ring", "oma_2ring_conjorth"):
                p_base, slot_ids = mdl.oma.get_unit_probes(4, device=device)
                p_sb = p_base.unsqueeze(0).expand(nf, -1, -1)
            elif mdl.variant == "hua_icl_gauss":
                p_sb = om.make_gaussian_pilots_batch(nf, device, 4, training=False)
                slot_ids = [0, 1, 2, 3]
            elif mdl.variant == "hua_icl_4ring":
                p_base, slot_ids = om.make_fixed_4ring_pilots_var(device, 4)
                p_sb = p_base.unsqueeze(0).expand(nf, -1, -1)
            else:
                p_base = om.make_zadoff_chu_pilots_var(device, 4)
                p_sb = p_base.unsqueeze(0).expand(nf, -1, -1)
                slot_ids = [0, 1, 2, 3]
            tx_f = torch.cat([p_sb, s_data], dim=-1)
            tx_f = tx_f / tx_f.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()
            return (tx_f, p_sb, amp_q10, grid_meta, slot_ids)

        def _rx(pkt):
            tx_f, p_sb, amp_q10, grid_meta, slot_ids = pkt
            yp_sb, yd_sb = tx_f[:, :, :4], tx_f[:, :, 4:]
            if mdl.variant == "subband_lmmse":
                s_hat, _, err_var, est_snr_nf = om.subband_robust_lmmse_var(p_sb, yp_sb, yd_sb)
                sigma_sym = err_var.sqrt().unsqueeze(-1).expand_as(s_hat.real)
                sigma_ch_nf = err_var.mean(dim=-1).sqrt()
                c_op_img = None
            elif mdl.variant in ("hua_icl_zc", "hua_icl_gauss", "hua_icl_4ring"):
                s_hat, sigma_sym, est_snr_nf = mdl.icl_eq(p_sb, yp_sb, yd_sb)
                sigma_ch_nf = sigma_sym.mean(dim=(1, 2))
                c_op_img = None
            else:
                out = mdl.oma(p_sb, yp_sb, yd_sb, slot_ids=slot_ids)
                s_hat, sigma_sym = out["s_hat"], out["sigma_sym"]
                est_snr_nf, sigma_ch_nf = out["est_snr_db"], out["sigma_ch"]
                c_op_img = out["c_op"].mean(dim=0, keepdim=True)

            zk_hat, sig_k = om.unpack_frames_to_kch(s_hat, sigma_sym, amp_q10, grid_meta)
            est_snr_img = est_snr_nf.mean().view(1)
            sigma_ch_img = sigma_ch_nf.mean().view(1)
            z_0 = zk_hat.new_zeros((1, 320, hs, ws)).index_copy(1, ids32, zk_hat)
            if mdl.use_flow and flow_steps > 0 and alpha > 0.0:
                sigma_map = zk_hat.new_ones((1, 320, hs, ws)).index_copy(1, ids32, sig_k)
                active_mask = zk_hat.new_zeros((1, 320, hs, ws))
                active_mask[:, ids32] = 1.0
                if mdl.flow_guidance == "direct_refiner":
                    sig_in = z_0.new_ones((1, 320, hs, ws)).index_fill(1, ids32, 0.25)
                    cop_in = mdl.dummy_op_tokens.to(dtype=z_0.dtype)
                    cond_vec = torch.stack([est_snr_img / 15.0, torch.full_like(sigma_ch_img, 0.25), torch.full_like(sigma_ch_img, 0.25), torch.tensor([32.0 / 96.0], device=device)], dim=-1)
                    t_zero = torch.zeros((1,), device=device, dtype=torch.float32)
                    z_fl = z_0 + mdl.flow.velocity(z_0, t_zero, z_0, sig_in, active_mask, cond_vec, op_tokens=cop_in)
                else:
                    cond_vec = torch.stack([est_snr_img / 15.0, sigma_ch_img, sig_k.mean().view(1), torch.tensor([32.0 / 96.0], device=device)], dim=-1)
                    cop_in = mdl.op_flow_proj(c_op_img.float()).to(dtype=z_0.dtype) if c_op_img is not None else mdl.dummy_op_tokens.to(dtype=z_0.dtype)
                    z_fl = mdl.flow.integrate_2step(z_0, sigma_map, active_mask, cond_vec, op_tokens=cop_in, steps=flow_steps)
                z_perc = mdl.perc_adapter.refine_latent(z_fl, cond_vec)
                z_dec = (1.0 - alpha) * z_0 + alpha * z_perc
                om.set_decoder_lora_alpha(mdl.decoder, float(alpha))
                x_out = fc.swin_decode_320(mdl.encoder, mdl.decoder, z_dec, est_snr_img)
                om.set_decoder_lora_alpha(mdl.decoder, 0.0)
                return x_out
            if mdl.use_flow:
                om.set_decoder_lora_alpha(mdl.decoder, 0.0)
            return fc.swin_decode_320(mdl.encoder, mdl.decoder, z_0, est_snr_img)

        return _bench_tx_rx(_tx, _rx)

    def _bench_official_full(x_in: Tensor) -> tuple[float, float]:
        b, _, h, w = x_in.shape
        hs, ws = h // 16, w // 16
        bh, bw = hs // 16, ws // 16
        nf = b * bh * bw
        ids32 = torch.tensor(fc.SWIN_TEMPLATES[32], device=device, dtype=torch.long)
        inv_perm, fwd_restore = om._get_subband_interleave_perm(device)

        def _tx():
            z320 = fc.swin_encode_320(swin_official.encoder, swin_official.decoder, x_in, snr_t, rate_k=32)
            sel = z320.index_select(1, ids32)
            tiles_flat = sel.view(b, 1, 32, bh, 16, bw, 16).permute(0, 1, 3, 5, 4, 6, 2).reshape(nf, 256, 16, 2).permute(0, 2, 1, 3).reshape(nf, 4096, 2)
            tiles = tiles_flat.index_select(1, inv_perm).view(nf, 16, 256, 2)
            sc = torch.complex(tiles[..., 0].float(), tiles[..., 1].float())
            amp_raw = sc.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()
            amp_q10 = om.quantize_frame_amp_10bit(amp_raw, training=False)
            return (sc / amp_raw, amp_q10)

        def _rx(pkt):
            y_c, amp_q10 = pkt
            rec_c = y_c * amp_q10
            rec_iq = torch.stack([rec_c.real, rec_c.imag], dim=-1).reshape(nf, 4096, 2)
            tok_iq = rec_iq.index_select(1, fwd_restore).view(nf, 16, 256, 2).permute(0, 2, 1, 3).reshape(nf, 256, 32)
            y_sel = tok_iq.view(b, 1, bh, bw, 16, 16, 32).permute(0, 1, 6, 2, 4, 3, 5).reshape(b, 32, hs, ws)
            full = y_sel.new_zeros((1, 320, hs, ws)).index_copy(1, ids32, y_sel)
            return fc.swin_decode_320(swin_official.encoder, swin_official.decoder, full, snr_t)

        return _bench_tx_rx(_tx, _rx)

    def _bench_real_bpg_5gnr(arr_chw: np.ndarray, num_tbs: int, qp_fit: int, n_rep: int = 8) -> tuple[float, float]:
        bpg_tmp = fc.RUNTIME_LOCAL / "bpg_bench"
        bpg_tmp.mkdir(parents=True, exist_ok=True)
        src_png = bpg_tmp / "bench_in.png"
        out_bpg = bpg_tmp / "bench.bpg"
        dec_bpg = bpg_tmp / "bench_dec.bpg"
        out_png = bpg_tmp / "bench_out.png"
        Image.fromarray(arr_chw.transpose(1, 2, 0)).save(src_png)
        import shutil as _shutil
        env_bpg = os.environ.get("BPG_TOOLS_PREFIX", "").strip()
        if env_bpg and (Path(env_bpg) / "bin/bpgenc").exists():
            bpgenc_bin = str(Path(env_bpg) / "bin/bpgenc")
            bpgdec_bin = str(Path(env_bpg) / "bin/bpgdec")
            bpg_env = dict(os.environ, LD_LIBRARY_PATH=str(Path(env_bpg) / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        elif _shutil.which("bpgenc") and _shutil.which("bpgdec"):
            bpgenc_bin = str(_shutil.which("bpgenc"))
            bpgdec_bin = str(_shutil.which("bpgdec"))
            bpg_env = dict(os.environ)
        elif fc._pfs_ok(fc.PFS_ARCHIVE / "runtime/bpg-tools/bin/bpgenc"):
            bpg_pfx = fc.PFS_ARCHIVE / "runtime/bpg-tools"
            bpgenc_bin = str(bpg_pfx / "bin/bpgenc")
            bpgdec_bin = str(bpg_pfx / "bin/bpgdec")
            bpg_env = dict(os.environ, LD_LIBRARY_PATH=str(bpg_pfx / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        else:
            bpg_pfx = fc.MB_RUNTIME / "bpg-tools"
            bpgenc_bin = str(bpg_pfx / "bin/bpgenc")
            bpgdec_bin = str(bpg_pfx / "bin/bpgdec")
            bpg_env = dict(os.environ, LD_LIBRARY_PATH=str(bpg_pfx / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        var_c = get_nr_var_codecs(nr_eng, 1008)[14]
        rng_nr = np.random.default_rng(77)

        t_tx_list, t_rx_list = [], []
        for _ in range(n_rep):
            dec_bpg.unlink(missing_ok=True)
            t0 = time.perf_counter()
            subprocess.run(
                [bpgenc_bin, "-q", str(qp_fit), "-m", "1", "-f", "420", "-e", "jctvc", "-o", str(out_bpg), str(src_png)],
                env=bpg_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            raw_bytes = out_bpg.read_bytes()
            bits = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8))
            cap = num_tbs * var_c.A
            assert len(bits) <= cap, f"BPG QP={qp_fit} exceeded MCS-14 capacity: {len(bits)} > {cap}"
            u_b = np.zeros(cap, dtype=np.uint8)
            u_b[: len(bits)] = bits
            if cap > len(bits):
                u_b[len(bits) :] = rng_nr.integers(0, 2, size=cap - len(bits), dtype=np.uint8)
            s_m = var_c.encode_and_modulate(u_b.reshape(num_tbs, var_c.A))
            t1 = time.perf_counter()
            dec_u, n_ok = var_c.demap_and_decode(s_m, np.full(s_m.shape, 0.05, dtype=np.float32))
            assert n_ok == num_tbs, f"NR LDPC CRC failure in timing benchmark: {n_ok}/{num_tbs}"
            dec_bytes = np.packbits(dec_u.reshape(-1)[: len(bits)]).tobytes()
            assert dec_bytes == raw_bytes, "Decoded BPG byte round-trip mismatch!"
            dec_bpg.write_bytes(dec_bytes)
            subprocess.run(
                [bpgdec_bin, "-o", str(out_png), str(dec_bpg)],
                env=bpg_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            t2 = time.perf_counter()
            t_tx_list.append((t1 - t0) * 1000.0)
            t_rx_list.append((t2 - t1) * 1000.0)
        return round(float(np.median(t_tx_list)), 2), round(float(np.median(t_rx_list)), 2)

    swin_p = sum(p.numel() for p in swin_official.parameters()) / 1e6
    oma_front_p = sum(p.numel() for p in ours_full.oma.parameters()) / 1e6
    flow_p = (sum(p.numel() for p in ours_full.flow.parameters()) + sum(p.numel() for p in ours_full.op_flow_proj.parameters())) / 1e6
    lora_p = sum(
        m.lora_a.weight.numel() + m.lora_b.weight.numel()
        for m in ours_full.decoder.modules()
        if isinstance(m, om._AlphaLoRALinear)
    ) / 1e6
    perc_p = (sum(p.numel() for p in ours_full.perc_adapter.parameters()) + ours_full.dummy_op_tokens.numel()) / 1e6 + lora_p
    hua_p = sum(p.numel() for p in hua_icl_gauss.icl_eq.parameters()) / 1e6

    rows = {
        "_hardware_manifest": {
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "bpg_codec": "libbpg 0.9.8 CPU CLI + compiled C 20-iter layered min-sum 5G NR LDPC",
        }
    }
    bench_specs = [
        ("BPG_5GNR_PilotLMMSE", lambda: _bench_real_bpg_5gnr(im_u8[0], 4, 41, 8), lambda: _bench_real_bpg_5gnr(k_u8[0], 24, 43, 5), 0.0, 0, 0.0),
        ("Official_SwinJSCC_Std", lambda: _bench_official_full(x256), lambda: _bench_official_full(x768), round(swin_p, 2), 0, 0.0),
        ("Meta_SwinJSCC_SubbandLMMSE", lambda: _bench_codec_v2(meta_lmmse, x256, 0, 0.0), lambda: _bench_codec_v2(meta_lmmse, x768, 0, 0.0), round(swin_p, 2), 0, 0.0),
        ("Hua_ICL_Gauss_Swin", lambda: _bench_codec_v2(hua_icl_gauss, x256, 0, 0.0), lambda: _bench_codec_v2(hua_icl_gauss, x768, 0, 0.0), round(swin_p + hua_p, 2), 0, round(hua_p, 2)),
        ("Ours_OMA_Det_Alpha0 (0-Step)", lambda: _bench_codec_v2(ours_full, x256, 0, 0.0), lambda: _bench_codec_v2(ours_full, x768, 0, 0.0), round(swin_p + oma_front_p, 2), 128, round(oma_front_p, 2)),
    ]
    if ours_direct is not None:
        bench_specs.append(
            ("Ours_OMA_DirectRefiner (1-Pass)", lambda: _bench_codec_v2(ours_direct, x256, 1, 1.0), lambda: _bench_codec_v2(ours_direct, x768, 1, 1.0), round(swin_p + oma_front_p + flow_p + perc_p, 2), 128, round(oma_front_p + flow_p + perc_p, 2))
        )
    bench_specs.extend([
        ("Ours_Swin_OMA_Flow_1Step", lambda: _bench_codec_v2(ours_full, x256, 1, 1.0), lambda: _bench_codec_v2(ours_full, x768, 1, 1.0), round(swin_p + oma_front_p + flow_p + perc_p, 2), 128, round(oma_front_p + flow_p + perc_p, 2)),
        ("Ours_Swin_OMA_Flow_2Step (Default)", lambda: _bench_codec_v2(ours_full, x256, 2, 1.0), lambda: _bench_codec_v2(ours_full, x768, 2, 1.0), round(swin_p + oma_front_p + flow_p + perc_p, 2), 128, round(oma_front_p + flow_p + perc_p, 2)),
        ("Ours_Swin_OMA_Flow_4Step", lambda: _bench_codec_v2(ours_full, x256, 4, 1.0), lambda: _bench_codec_v2(ours_full, x768, 4, 1.0), round(swin_p + oma_front_p + flow_p + perc_p, 2), 128, round(oma_front_p + flow_p + perc_p, 2)),
        ("Ref_50Step_SameFlow_Euler", lambda: _bench_codec_v2(ours_full, x256, 50, 1.0), lambda: _bench_codec_v2(ours_full, x768, 50, 1.0), round(swin_p + oma_front_p + flow_p + perc_p, 2), 128, round(oma_front_p + flow_p + perc_p, 2)),
    ])
    for label, fn256, fn768, tot_m, tx_extra_params, rx_extra_m in bench_specs:
        tx256, rx256 = fn256()
        tx768, rx768 = fn768()
        rows[label] = {
            "total_params_M": tot_m,
            "tx_active_probe_floats": tx_extra_params,
            "rx_extra_params_M": rx_extra_m,
            "img256_tx_ms": tx256,
            "img256_rx_ms": rx256,
            "img256_total_ms": round(tx256 + rx256, 2),
            "kodak768x512_tx_ms": tx768,
            "kodak768x512_rx_ms": rx768,
            "kodak768x512_total_ms": round(tx768 + rx768, 2),
        }
    return rows


# ==============================================================================
# 4. Complete 9-Experiment Evaluation Orchestrator (`eval_all`)
# ==============================================================================

@torch.no_grad()
def run_exp_a11_mechanism_attribution(device: torch.device) -> dict[str, Any]:
    """Exp A11: Pilot x Receiver Factorial Controls, Frozen vs Learned Multi-Ring Probing,
    2-Ring Conjugate-Orthogonal Pilot Gram Analysis, WL-DA Sub-Component Ablation,
    Clean-Payload Second-Order Circularity / Gate Audit, and Gaussian Pilot-Bank Seed Sensitivity."""
    t0 = time.time()
    print("[ExpA11] Loading datasets, metrics, and factorial checkpoints...", flush=True)
    _, k_u8, k_t = fc.load_kodak24_fullres()
    im_u8, im_lbl, _ = fc.load_imagenet_ext200(200)
    evaluator = fc.FormalMetricEvaluator(device)
    k_refs = evaluator.precompute_references(k_u8)
    im_refs = evaluator.precompute_references(im_u8, gt_labels=im_lbl)

    meta_lmmse = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, device=device).eval()
    om.load_verified_ckpt(meta_lmmse, CKPT_DIR / "meta_lmmse_mcbr.pt", device)

    hua_icl_gauss = om.build_seeded_codec(20261234, "hua_icl_gauss", use_flow=False, device=device).eval()
    om.load_verified_ckpt(hua_icl_gauss, CKPT_DIR / "hua_icl_gauss_mcbr.pt", device)

    hua_icl_zc = om.build_seeded_codec(20261234, "hua_icl_zc", use_flow=False, device=device).eval()
    om.load_verified_ckpt(hua_icl_zc, CKPT_DIR / "hua_icl_zc_mcbr.pt", device)

    hua_icl_4ring = om.build_seeded_codec(20261234, "hua_icl_4ring", use_flow=False, device=device).eval()
    om.load_verified_ckpt(hua_icl_4ring, CKPT_DIR / "hua_icl_4ring_mcbr.pt", device)

    ours_a1_zc = om.build_seeded_codec(20261234, "oma", use_flow=False, fixed_zc_probes=True, device=device).eval()
    om.load_verified_ckpt(ours_a1_zc, CKPT_DIR / "ours_a1_zc_det_mcbr.pt", device)

    ours_2ring_co = om.build_seeded_codec(20261234, "oma_2ring_conjorth", use_flow=False, device=device).eval()
    om.load_verified_ckpt(ours_2ring_co, CKPT_DIR / "ours_2ring_conjorth_det_mcbr.pt", device)

    ours_frozen4 = om.build_seeded_codec(20261234, "oma_frozen4ring", use_flow=False, device=device).eval()
    om.load_verified_ckpt(ours_frozen4, CKPT_DIR / "ours_frozen4ring_det_mcbr.pt", device)

    ours_a2_4ring = om.build_seeded_codec(20261234, "oma", use_flow=False, fixed_zc_probes=False, device=device).eval()
    om.load_verified_ckpt(ours_a2_4ring, CKPT_DIR / "ours_a2_4ring_det_mcbr.pt", device)

    # 1) Analytical Pilot WL-Gram Conditioning & Radial Geometry Table (R = 4)
    def _gram_stats(p_in: Tensor, tx_floats: int) -> dict[str, Any]:
        p3 = p_in.unsqueeze(0) if p_in.ndim == 2 else p_in
        g11 = p3.abs().square().sum(dim=-1)
        g12 = (p3.conj() * p3.conj()).sum(dim=-1)
        rho = g12.abs() / g11.clamp_min(1e-8)
        det_ratio = (1.0 - rho.square()).clamp(0.0, 1.0)
        slot_r = [round(float(p3[:, :, r].abs().mean().item()), 4) for r in range(p3.shape[-1])]
        return {
            "slot_mean_radii": slot_r,
            "trainable_tx_floats": int(tx_floats),
            "mean_norm_pseudo_corr": round(float(rho.mean().item()), 4),
            "max_norm_pseudo_corr": round(float(rho.max().item()), 4),
            "mean_wl_gram_det_ratio": round(float(det_ratio.mean().item()), 4),
            "min_wl_gram_det_ratio": round(float(det_ratio.min().item()), 4),
        }

    pilot_gram_table = {
        "1Ring_CAZAC_ZC": _gram_stats(om.make_zadoff_chu_pilots_var(device, 4), 0),
        "Gaussian_SharedSeed": _gram_stats(om.make_gaussian_pilots_batch(18, device, 4, training=False, seed_base=20260501), 0),
        "Gaussian_MC144_Diagnostic": _gram_stats(om.make_gaussian_pilots_batch(144, device, 4, training=False, seed_base=20260501), 0),
        "2Ring_ConjOrth_Frozen": _gram_stats(ours_2ring_co.oma.get_unit_probes(4, device)[0], 0),
        "4Ring_Staggered_Frozen": _gram_stats(ours_frozen4.oma.get_unit_probes(4, device)[0], 0),
        "4Ring_Staggered_Learned": _gram_stats(ours_a2_4ring.oma.get_unit_probes(4, device)[0], 128),
    }

    k_gt = [xt.to(device) for xt in k_t]
    k_groups: dict[tuple[int, int], list[int]] = {}
    for i, xt in enumerate(k_gt):
        k_groups.setdefault((int(xt.shape[-2]), int(xt.shape[-1])), []).append(i)

    def _eval_kodak_fn(fn_batch, seeds: tuple[int, ...] = (7201, 7202, 7203, 7204, 7205)) -> dict[str, Any]:
        per_sd = []
        for sd in seeds:
            g = torch.Generator(device=device).manual_seed(sd)
            recs: list[Tensor] = [torch.empty(0)] * len(k_gt)
            for _, idxs in k_groups.items():
                for s in range(0, len(idxs), 3):
                    sub = idxs[s : s + 3]
                    xb = torch.cat([k_gt[i] for i in sub], dim=0)
                    yb = fn_batch(xb, g)
                    for j, orig_i in enumerate(sub):
                        recs[orig_i] = yb[j : j + 1]
            per_sd.append(evaluator.evaluate_dataset(recs, k_gt, k_refs))
        keys = list(per_sd[0]["means"].keys())
        p_img = {k: np.mean([ps["per_sample"][k] for ps in per_sd], axis=0).tolist() for k in keys}
        return {"means": {k: round(float(np.mean(p_img[k])), 4) for k in keys}, "per_sample": p_img}

    def _eval_im200_fn(fn_batch, seed: int = 8201) -> dict[str, Any]:
        x_all = torch.from_numpy(im_u8).float().div_(255.0)
        g = torch.Generator(device=device).manual_seed(seed)
        recs = [fn_batch(x_all[s : min(s + 25, len(x_all))].to(device), g).cpu() for s in range(0, len(x_all), 25)]
        return evaluator.evaluate_dataset(torch.cat(recs, dim=0), x_all, im_refs)

    canonical_suite = [
        ("C1_Clean_AWGN_10dB", "awgn", 10.0, 2.0),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "rapp_sspa", 12.0, 1.0),
        ("C3_Middleton_ClassA_8dB", "middleton_a", 8.0, 2.0),
        ("C4_RF_IQImb_PhaseNoise_10dB", "iq_phasenoise", 10.0, 2.0),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "multipath_mismatch", 4.0, 2.0),
    ]

    # 2) Pilot x Receiver Factorial Controls across C1-C5
    print("[ExpA11] Evaluating 8-model Pilot x Receiver Factorial across C1-C5...", flush=True)
    factorial_models = [
        ("Meta_SwinJSCC_SubbandLMMSE", meta_lmmse),
        ("Hua_ICL_Gauss_Swin", hua_icl_gauss),
        ("Hua_ICL_ZC_Swin", hua_icl_zc),
        ("Hua_ICL_4Ring_Swin", hua_icl_4ring),
        ("Ours_A1_OMA_1RingZC_Det", ours_a1_zc),
        ("Ours_2Ring_ConjOrth_Det", ours_2ring_co),
        ("Ours_Frozen4Ring_Det", ours_frozen4),
        ("Ours_A2_OMA_4Ring_Det", ours_a2_4ring),
    ]
    fact_k, fact_i, fact_ci_k, fact_ci_i = {}, {}, {}, {}
    fact_pairs = [
        ("Learned4Ring_minus_Frozen4Ring_OMA", "Ours_A2_OMA_4Ring_Det", "Ours_Frozen4Ring_Det"),
        ("Frozen4Ring_minus_2RingConjOrth_OMA", "Ours_Frozen4Ring_Det", "Ours_2Ring_ConjOrth_Det"),
        ("Frozen4Ring_minus_1RingZC_OMA", "Ours_Frozen4Ring_Det", "Ours_A1_OMA_1RingZC_Det"),
        ("2RingConjOrth_minus_1RingZC_OMA", "Ours_2Ring_ConjOrth_Det", "Ours_A1_OMA_1RingZC_Det"),
        ("Hua4Ring_minus_HuaZC", "Hua_ICL_4Ring_Swin", "Hua_ICL_ZC_Swin"),
        ("Hua4Ring_minus_HuaGauss", "Hua_ICL_4Ring_Swin", "Hua_ICL_Gauss_Swin"),
        ("OursFrozen4Ring_minus_Hua4Ring", "Ours_Frozen4Ring_Det", "Hua_ICL_4Ring_Swin"),
        ("OursLearned4Ring_minus_Hua4Ring", "Ours_A2_OMA_4Ring_Det", "Hua_ICL_4Ring_Swin"),
    ]
    for tag_c, cname, snr_v, ibo_v in canonical_suite:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        rk_map, ri_map = {}, {}
        for m_tag, mdl in factorial_models:
            fn = lambda xb, g, m=mdl: m.forward_codec(
                xb,
                lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=0, alpha=0.0,
            )
            rk_map[m_tag] = _eval_kodak_fn(fn)
            ri_map[m_tag] = _eval_im200_fn(fn)
        fact_k[tag_c] = {m: v["means"] for m, v in rk_map.items()}
        fact_i[tag_c] = {m: v["means"] for m, v in ri_map.items()}
        fact_ci_k[tag_c] = {
            p_name: {
                met: fc.paired_bootstrap_ci(np.array(rk_map[ma]["per_sample"][met]) - np.array(rk_map[mb]["per_sample"][met]))
                for met in ("psnr", "msssim", "lpips")
            }
            for p_name, ma, mb in fact_pairs
        }
        fact_ci_i[tag_c] = {
            p_name: {
                met: fc.paired_bootstrap_ci(np.array(ri_map[ma]["per_sample"][met]) - np.array(ri_map[mb]["per_sample"][met]))
                for met in ("psnr", "top1")
            }
            for p_name, ma, mb in fact_pairs
        }
        print(
            f"  [Fact {tag_c}] Kodak PSNR: Hua(Gauss/ZC/4R)="
            f"{fact_k[tag_c]['Hua_ICL_Gauss_Swin']['psnr']:.2f}/"
            f"{fact_k[tag_c]['Hua_ICL_ZC_Swin']['psnr']:.2f}/"
            f"{fact_k[tag_c]['Hua_ICL_4Ring_Swin']['psnr']:.2f} | "
            f"OMA(1R-ZC/2R-CO/Froz4R/Lrn4R)="
            f"{fact_k[tag_c]['Ours_A1_OMA_1RingZC_Det']['psnr']:.2f}/"
            f"{fact_k[tag_c]['Ours_2Ring_ConjOrth_Det']['psnr']:.2f}/"
            f"{fact_k[tag_c]['Ours_Frozen4Ring_Det']['psnr']:.2f}/"
            f"{fact_k[tag_c]['Ours_A2_OMA_4Ring_Det']['psnr']:.2f}",
            flush=True,
        )

    # 3) WL-DA Sub-Component Decomposition + Empirical Gate Activation Audit across C1-C5
    print("[ExpA11] Running WL-DA 5-mode decomposition & clean-payload circularity / gate audit...", flush=True)
    wlda_modes = [
        ("LMMSE_Anchor_Only", "lmmse_only"),
        ("ClosedForm_2x2_PilotWLGram_Only", "wl_gram_closedform"),
        ("ClosedForm_WLDA_NoNeural", "wlda_closedform"),
        ("Neural_OMA_Without_WLDA", "oma_no_wlda"),
        ("Full_Ours_Det", "full"),
    ]
    wlda_k, wlda_i, wlda_ci_k = {}, {}, {}
    gate_stats_by_ch = {}
    wlda_pairs = [
        ("PilotWLGram_minus_LMMSEAnchor", "ClosedForm_2x2_PilotWLGram_Only", "LMMSE_Anchor_Only"),
        ("ClosedFormWLDA_minus_LMMSEAnchor", "ClosedForm_WLDA_NoNeural", "LMMSE_Anchor_Only"),
        ("ClosedFormWLDA_minus_PilotWLGram", "ClosedForm_WLDA_NoNeural", "ClosedForm_2x2_PilotWLGram_Only"),
        ("OMAWithoutWLDA_minus_LMMSEAnchor", "Neural_OMA_Without_WLDA", "LMMSE_Anchor_Only"),
        ("FullOMA_minus_OMAWithoutWLDA", "Full_Ours_Det", "Neural_OMA_Without_WLDA"),
        ("FullOMA_minus_ClosedFormWLDA", "Full_Ours_Det", "ClosedForm_WLDA_NoNeural"),
    ]
    for tag_c, cname, snr_v, ibo_v in canonical_suite:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        wk_map, wi_map = {}, {}
        g_list, eta_list = [], []
        for m_lbl, eq_m in wlda_modes:
            def _fn_w(xb: Tensor, g: torch.Generator, em: str = eq_m) -> Tensor:
                if em == "full":
                    yb, aud = ours_a2_4ring.forward_codec(
                        xb,
                        lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                        rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=0, alpha=0.0,
                        eq_mode=em, return_audit=True,
                    )
                    g_list.extend(aud["g_wl_nf"].detach().float().cpu().tolist())
                    eta_list.extend(aud["eta_da_abs_nf"].detach().float().cpu().tolist())
                    return yb
                return ours_a2_4ring.forward_codec(
                    xb,
                    lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                    rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=0, alpha=0.0, eq_mode=em,
                )

            wk_map[m_lbl] = _eval_kodak_fn(_fn_w)
            wi_map[m_lbl] = _eval_im200_fn(
                lambda xb, g, em=eq_m: ours_a2_4ring.forward_codec(
                    xb,
                    lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                    rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=0, alpha=0.0, eq_mode=em,
                )
            )
        wlda_k[tag_c] = {m: v["means"] for m, v in wk_map.items()}
        wlda_i[tag_c] = {m: v["means"] for m, v in wi_map.items()}
        wlda_ci_k[tag_c] = {
            p_name: {
                met: fc.paired_bootstrap_ci(np.array(wk_map[ma]["per_sample"][met]) - np.array(wk_map[mb]["per_sample"][met]))
                for met in ("psnr", "lpips")
            }
            for p_name, ma, mb in wlda_pairs
        }
        g_arr = np.array(g_list, dtype=np.float64)
        e_arr = np.array(eta_list, dtype=np.float64)
        gate_stats_by_ch[tag_c] = {
            "num_frames": int(len(g_arr)),
            "mean_eta_da_abs": round(float(np.mean(e_arr)), 4),
            "p95_eta_da_abs": round(float(np.percentile(e_arr, 95)), 4),
            "frac_gate_nonzero_pct": round(float(np.mean(g_arr > 0.0) * 100.0), 2),
            "frac_gate_saturated_pct": round(float(np.mean(g_arr >= 0.99) * 100.0), 2),
            "mean_g_wl": round(float(np.mean(g_arr)), 4),
        }
        print(
            f"  [WLDA {tag_c}] Kodak PSNR: LMMSE={wlda_k[tag_c]['LMMSE_Anchor_Only']['psnr']:.2f} "
            f"| 2x2Gram={wlda_k[tag_c]['ClosedForm_2x2_PilotWLGram_Only']['psnr']:.2f} "
            f"| ClosedWLDA={wlda_k[tag_c]['ClosedForm_WLDA_NoNeural']['psnr']:.2f} "
            f"| NoWLDA_OMA={wlda_k[tag_c]['Neural_OMA_Without_WLDA']['psnr']:.2f} "
            f"| Full={wlda_k[tag_c]['Full_Ours_Det']['psnr']:.2f} "
            f"(g_wl>0: {gate_stats_by_ch[tag_c]['frac_gate_nonzero_pct']:.1f}%, mean_g={gate_stats_by_ch[tag_c]['mean_g_wl']:.3f})",
            flush=True,
        )

    # 4) Clean Transmitted SwinJSCC Payload Second-Order Circularity & Noise-Free Identity Gate Audit
    def _audit_clean_circularity(x_batches: list[Tensor]) -> dict[str, Any]:
        s_list, g_id_list, eta_id_list = [], [], []
        for xb in x_batches:
            _, aud = ours_a2_4ring.forward_codec(
                xb, lambda tx_f: tx_f, rate_k=32, n_probes_per_sb=4,
                tx_nominal_snr_db=10.0, flow_steps=0, alpha=0.0, return_audit=True,
            )
            s_list.append(aud["s_payload_clean"].detach().cpu())
            g_id_list.extend(aud["g_wl_nf"].detach().float().cpu().tolist())
            eta_id_list.extend(aud["eta_da_abs_nf"].detach().float().cpu().tolist())
        s_all = torch.cat(s_list, dim=0)  # [Nf, 16, 252]
        sb_pwr = s_all.abs().square().mean(dim=(0, 2)).numpy()
        c2_sb = (s_all * s_all).mean(dim=-1)  # [Nf, 16]
        c2_sb_abs = c2_sb.abs().numpy()
        half_wb_c2_abs = (0.5 * c2_sb.mean(dim=-1).abs()).numpy()
        g_id_arr = np.array(g_id_list, dtype=np.float64)
        e_id_arr = np.array(eta_id_list, dtype=np.float64)
        return {
            "num_frames": int(s_all.shape[0]),
            "subband_power_min": round(float(np.min(sb_pwr)), 4),
            "subband_power_max": round(float(np.max(sb_pwr)), 4),
            "subband_power_std_16sb": round(float(np.std(sb_pwr)), 4),
            "per_subband_c2_abs_mean": round(float(np.mean(c2_sb_abs)), 4),
            "per_subband_c2_abs_p95": round(float(np.percentile(c2_sb_abs, 95)), 4),
            "half_wideband_c2_abs_mean": round(float(np.mean(half_wb_c2_abs)), 4),
            "half_wideband_c2_abs_p95": round(float(np.percentile(half_wb_c2_abs, 95)), 4),
            "half_wideband_c2_abs_max": round(float(np.max(half_wb_c2_abs)), 4),
            "identity_channel_eta_da_abs_mean": round(float(np.mean(e_id_arr)), 4),
            "identity_channel_eta_da_abs_p95": round(float(np.percentile(e_id_arr, 95)), 4),
            "identity_channel_eta_da_abs_max": round(float(np.max(e_id_arr)), 4),
            "identity_channel_gate_nonzero_pct": round(float(np.mean(g_id_arr > 0.0) * 100.0), 2),
        }

    k_batches = [torch.cat([k_gt[i] for i in idxs[s : s + 3]], dim=0) for _, idxs in k_groups.items() for s in range(0, len(idxs), 3)]
    x_im_all = torch.from_numpy(im_u8).float().div_(255.0)
    im_batches = [x_im_all[s : s + 25].to(device) for s in range(0, 200, 25)]
    clean_circ = {
        "gate_threshold_eta0": 0.042,
        "kodak24": _audit_clean_circularity(k_batches),
        "imagenet_ext200": _audit_clean_circularity(im_batches),
        "canonical_channels_kodak24_gate_activity": gate_stats_by_ch,
    }
    print(
        f"  [CleanCirc] Kodak24 0.5*|mean_b c2|: mean={clean_circ['kodak24']['half_wideband_c2_abs_mean']:.4f}, "
        f"p95={clean_circ['kodak24']['half_wideband_c2_abs_p95']:.4f}, "
        f"identity g_wl>0={clean_circ['kodak24']['identity_channel_gate_nonzero_pct']:.2f}% | "
        f"ImageNet-Ext200 mean={clean_circ['imagenet_ext200']['half_wideband_c2_abs_mean']:.4f}, "
        f"p95={clean_circ['imagenet_ext200']['half_wideband_c2_abs_p95']:.4f}, "
        f"identity g_wl>0={clean_circ['imagenet_ext200']['identity_channel_gate_nonzero_pct']:.2f}%",
        flush=True,
    )

    # 5) Independent Gaussian Pilot-Bank Realization Sensitivity for Hua-ICL (Gaussian)
    bank_seeds = (20260501, 20261501, 20262501, 20263501, 20264501)
    gauss_bank_sens = {}
    for tag_c, cname, snr_v, ibo_v in [
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "rapp_sspa", 12.0, 1.0),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "multipath_mismatch", 4.0, 2.0),
    ]:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        psnrs = []
        for b_sd in bank_seeds:
            ev_b = _eval_kodak_fn(
                lambda xb, g, bs=b_sd: hua_icl_gauss.forward_codec(
                    xb,
                    lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                    rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=0, alpha=0.0, gauss_seed_base=bs,
                )
            )
            psnrs.append(round(float(ev_b["means"]["psnr"]), 4))
        gauss_bank_sens[tag_c] = {
            "pilot_bank_seeds": list(bank_seeds),
            "kodak24_psnr_per_bank_seed": psnrs,
            "mean_psnr": round(float(np.mean(psnrs)), 4),
            "std_psnr": round(float(np.std(psnrs)), 4),
            "min_psnr": round(float(np.min(psnrs)), 4),
            "max_psnr": round(float(np.max(psnrs)), 4),
        }
        print(
            f"  [GaussBankSens {tag_c}] 5 pilot banks PSNR={psnrs} (mean={gauss_bank_sens[tag_c]['mean_psnr']:.4f} +- {gauss_bank_sens[tag_c]['std_psnr']:.4f})",
            flush=True,
        )

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "pilot_gram_conditioning_R4": pilot_gram_table,
        "pilot_receiver_factorial": {
            "kodak24": fact_k,
            "imagenet_ext200": fact_i,
            "kodak24_paired_bootstrap_ci95": fact_ci_k,
            "imagenet_paired_bootstrap_ci95": fact_ci_i,
        },
        "wlda_subcomponent_ablation": {
            "kodak24": wlda_k,
            "imagenet_ext200": wlda_i,
            "kodak24_paired_bootstrap_ci95": wlda_ci_k,
        },
        "clean_payload_circularity_and_gate_audit": clean_circ,
        "gaussian_pilot_bank_seed_sensitivity": gauss_bank_sens,
    }


@torch.no_grad()
def run_full_phase3_evaluation(device: torch.device) -> None:
    t0_all = time.time()
    print("[EvalAll] Loading calibration-disjoint datasets, 8-metric evaluator, 5G NR LDPC & lossless FP32 checkpoints...", flush=True)
    _, k_u8, k_t = fc.load_kodak24_fullres()
    im_u8, im_lbl, im_ids = fc.load_imagenet_ext200(200)
    co_u8, co_caps, _ = fc.load_coco256_val200(200)

    # Programmatically verify 0/200 calibration48 & train/val overlap!
    cal_ids, cal_h = fc.load_calibration48_manifest()
    im_h = {hashlib.sha256(np.ascontiguousarray(im_u8[i])).hexdigest() for i in range(len(im_u8))}
    assert len(im_h & cal_h) == 0 and len(set(im_ids) & cal_ids) == 0, "Calibration48 overlap detected!"

    evaluator = fc.FormalMetricEvaluator(device)
    k_refs = evaluator.precompute_references(k_u8)
    im_refs = evaluator.precompute_references(im_u8, gt_labels=im_lbl)
    co_refs = evaluator.precompute_references(co_u8, captions=co_caps)

    nr_eng = fc.Authentic5GNRLDPCEngine()
    k_lad = nr_eng.get_bpg_ladders(k_u8, "kodak24")
    im_lad = nr_eng.get_bpg_ladders(list(im_u8), "imagenet_ext200_v3_clean")
    co_lad = nr_eng.get_bpg_ladders(list(co_u8), "coco256_val200")

    swin_official = fc.build_official_swinjscc(pretrained=True, device=device).eval()

    meta_lmmse = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, device=device).eval()
    om.load_verified_ckpt(meta_lmmse, CKPT_DIR / "meta_lmmse_mcbr.pt", device)

    hua_icl_gauss = om.build_seeded_codec(20261234, "hua_icl_gauss", use_flow=False, device=device).eval()
    om.load_verified_ckpt(hua_icl_gauss, CKPT_DIR / "hua_icl_gauss_mcbr.pt", device)

    hua_icl_zc = om.build_seeded_codec(20261234, "hua_icl_zc", use_flow=False, device=device).eval()
    om.load_verified_ckpt(hua_icl_zc, CKPT_DIR / "hua_icl_zc_mcbr.pt", device)

    hua_perc_flow = om.build_seeded_codec(20261241, "hua_icl_gauss", use_flow=True, flow_guidance="hua_flow", device=device).eval()
    om.load_verified_ckpt(hua_perc_flow, CKPT_DIR / "hua_icl_gauss_mcbr.pt", device)
    om.load_verified_ckpt(hua_perc_flow, CKPT_DIR / "hua_icl_gauss_flow_head.pt", device)

    ours_a1_zc_det = om.build_seeded_codec(20261234, "oma", use_flow=False, fixed_zc_probes=True, device=device).eval()
    om.load_verified_ckpt(ours_a1_zc_det, CKPT_DIR / "ours_a1_zc_det_mcbr.pt", device)

    ours_a3_direct = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="direct_refiner", fixed_zc_probes=False, device=device).eval()
    om.load_verified_ckpt(ours_a3_direct, CKPT_DIR / "ours_a2_4ring_det_mcbr.pt", device)
    om.load_verified_ckpt(ours_a3_direct, CKPT_DIR / "ours_a3_direct_refiner_head.pt", device)

    ours_full = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="full", fixed_zc_probes=False, device=device).eval()
    om.load_verified_ckpt(ours_full, CKPT_DIR / "ours_a2_4ring_det_mcbr.pt", device)
    om.load_verified_ckpt(ours_full, CKPT_DIR / "ours_full_oma_flow_head.pt", device)

    p_direct = sum(p.numel() for p in ours_a3_direct.parameters())
    p_full = sum(p.numel() for p in ours_full.parameters())
    assert p_direct == p_full, f"Flow vs DirectRefiner param parity broken: {p_direct} != {p_full}"
    p_a1 = sum(p.numel() for p in ours_a1_zc_det.parameters())
    p_a2 = sum(p.numel() for k, p in ours_full.named_parameters() if not (k.startswith(("flow.", "op_flow_proj.", "perc_adapter.", "dummy_op_tokens")) or ".lora_" in k))
    assert p_a2 - p_a1 == 256, f"Expected exact 256 stored probe-bank param diff between A2 and A1, got {p_a2 - p_a1}"

    k_gt = [xt.to(device) for xt in k_t]
    k_groups: dict[tuple[int, int], list[int]] = {}
    for i, xt in enumerate(k_gt):
        k_groups.setdefault((int(xt.shape[-2]), int(xt.shape[-1])), []).append(i)

    # 5 independent channel seeds on Kodak24 for rock-solid paired Bootstrap CIs!
    def _eval_kodak_fn(fn_batch, seeds: tuple[int, ...] = (7201, 7202, 7203, 7204, 7205)) -> dict[str, Any]:
        per_sd = []
        for sd in seeds:
            g = torch.Generator(device=device).manual_seed(sd)
            recs: list[Tensor] = [torch.empty(0)] * len(k_gt)
            for _, idxs in k_groups.items():
                for s in range(0, len(idxs), 3):
                    sub = idxs[s : s + 3]
                    xb = torch.cat([k_gt[i] for i in sub], dim=0)
                    yb = fn_batch(xb, g)
                    for j, orig_i in enumerate(sub):
                        recs[orig_i] = yb[j : j + 1]
            per_sd.append(evaluator.evaluate_dataset(recs, k_gt, k_refs))
        keys = list(per_sd[0]["means"].keys())
        p_img = {k: np.mean([ps["per_sample"][k] for ps in per_sd], axis=0).tolist() for k in keys}
        return {"means": {k: round(float(np.mean(p_img[k])), 4) for k in keys}, "per_sample": p_img}

    def _eval_256_fn(u8_arr: np.ndarray, refs_d: dict[str, Any], fn_batch, seed: int = 8201) -> dict[str, Any]:
        x_all = torch.from_numpy(u8_arr).float().div_(255.0)
        g = torch.Generator(device=device).manual_seed(seed)
        recs = [fn_batch(x_all[s : min(s + 25, len(x_all))].to(device), g).cpu() for s in range(0, len(x_all), 25)]
        return evaluator.evaluate_dataset(torch.cat(recs, dim=0), x_all, refs_d)

    def _eval_condition_bundle(
        cname: str,
        snr_v: float,
        ibo_v: float = 2.0,
        *,
        rate_k: int = 32,
        n_probes: int = 4,
        include_ablations: bool = False,
        eval_coco: bool = False,
    ) -> dict[str, Any]:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        out_k: dict[str, Any] = {}
        out_i: dict[str, Any] = {}
        out_c: dict[str, Any] = {}

        out_k["BPG_5GNR_PilotLMMSE"] = eval_bpg_5gnr_pilot_mcbr(
            nr_eng, k_lad, k_u8, k_refs, evaluator, base_frames=6, rate_k=rate_k,
            n_probes_per_sb=n_probes, condition_name=cname, snr_db=snr_v, ibo_db=ibo_v,
            seed=9700 + int(snr_v * 10 + ibo_v + rate_k + n_probes),
        )
        out_i["BPG_5GNR_PilotLMMSE"] = eval_bpg_5gnr_pilot_mcbr(
            nr_eng, im_lad, im_u8, im_refs, evaluator, base_frames=1, rate_k=rate_k,
            n_probes_per_sb=n_probes, condition_name=cname, snr_db=snr_v, ibo_db=ibo_v,
            seed=9800 + int(snr_v * 10 + ibo_v + rate_k + n_probes),
        )
        if eval_coco:
            out_c["BPG_5GNR_PilotLMMSE"] = eval_bpg_5gnr_pilot_mcbr(
                nr_eng, co_lad, co_u8, co_refs, evaluator, base_frames=1, rate_k=rate_k,
                n_probes_per_sb=n_probes, condition_name=cname, snr_db=snr_v, ibo_db=ibo_v,
                seed=9900 + int(snr_v * 10 + ibo_v + rate_k),
            )

        out_k["Official_SwinJSCC_Std"] = _eval_kodak_fn(
            lambda xt, g: eval_official_swinjscc_mcbr(swin_official, xt, cname, rate_k=rate_k, snr_db=snr_v, ibo_db=ibo_v, generator=g)
        )
        out_i["Official_SwinJSCC_Std"] = _eval_256_fn(
            im_u8, im_refs,
            lambda xb, g: eval_official_swinjscc_mcbr(swin_official, xb, cname, rate_k=rate_k, snr_db=snr_v, ibo_db=ibo_v, generator=g),
        )
        if eval_coco:
            out_c["Official_SwinJSCC_Std"] = _eval_256_fn(
                co_u8, co_refs,
                lambda xb, g: eval_official_swinjscc_mcbr(swin_official, xb, cname, rate_k=rate_k, snr_db=snr_v, ibo_db=ibo_v, generator=g),
            )

        specs = [
            ("Meta_SwinJSCC_SubbandLMMSE", meta_lmmse, 0, 0.0, False),
            ("Hua_ICL_Gauss_Swin", hua_icl_gauss, 0, 0.0, False),
            ("Hua_ICL_Perceptual_Flow", hua_perc_flow, 2, 1.0, False),
            ("Ours_A2_OMA_4Ring_Det", ours_full, 0, 0.0, False),
            ("Ours_Full_Swin_OMA_Flow", ours_full, 2, 1.0, False),
        ]
        if include_ablations:
            specs.extend([
                ("Hua_ICL_ZC_Swin", hua_icl_zc, 0, 0.0, False),
                ("Ours_A1_OMA_1RingZC_Det", ours_a1_zc_det, 0, 0.0, False),
                ("Ours_A3_OMA_DirectRefiner", ours_a3_direct, 1, 1.0, False),
                ("Ours_OMA_PermutedProbes", ours_full, 2, 1.0, True),
            ])

        for tag, mdl, fs, alp, perm in specs:
            fn = lambda xb, g, m=mdl, f=fs, a=alp, pm=perm: m.forward_codec(
                xb,
                lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                rate_k=rate_k, n_probes_per_sb=n_probes, tx_nominal_snr_db=nom,
                flow_steps=f, alpha=a, permute_probes=pm,
            )
            out_k[tag] = _eval_kodak_fn(fn)
            out_i[tag] = _eval_256_fn(im_u8, im_refs, fn)
            if eval_coco and not perm and tag not in ("Hua_ICL_ZC_Swin", "Ours_A1_OMA_1RingZC_Det", "Ours_A3_OMA_DirectRefiner"):
                out_c[tag] = _eval_256_fn(co_u8, co_refs, fn)

        return {"kodak": out_k, "imagenet": out_i, "coco": out_c}

    # --- Exp A1: Clean AWGN {1, 4, 7, 10, 13, 18} dB ---
    print("[EvalAll] Running Exp A1: Clean AWGN SNR sweep {1, 4, 7, 10, 13, 18} dB...", flush=True)
    awgn_k, awgn_i = {}, {}
    for snr in (1, 4, 7, 10, 13, 18):
        sk = str(snr)
        b_res = _eval_condition_bundle("awgn", float(snr))
        awgn_k[sk] = {m: v["means"] for m, v in b_res["kodak"].items()}
        awgn_i[sk] = {m: v["means"] for m, v in b_res["imagenet"].items()}
        print(
            f"  [AWGN {snr:2d}dB] Kodak PSNR: Off={awgn_k[sk]['Official_SwinJSCC_Std']['psnr']:.2f} "
            f"| OursDet={awgn_k[sk]['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} "
            f"| LMMSE={awgn_k[sk]['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} "
            f"| HuaGauss={awgn_k[sk]['Hua_ICL_Gauss_Swin']['psnr']:.2f} "
            f"| OursFlow={awgn_k[sk]['Ours_Full_Swin_OMA_Flow']['psnr']:.2f} (LP={awgn_k[sk]['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} vs HuaFlow={awgn_k[sk]['Hua_ICL_Perceptual_Flow']['lpips']:.4f})",
            flush=True,
        )

    # --- Exp A2: 3GPP Rapp SSPA + AM/PM IBO Sweep {0, 1, 2, 4, 6} dB @ 12 dB ---
    print("[EvalAll] Running Exp A2: 3GPP Rapp SSPA IBO sweep {0, 1, 2, 4, 6} dB @ 12 dB...", flush=True)
    rapp_k, rapp_i = {}, {}
    for ibo in (0, 1, 2, 4, 6):
        ik = f"IBO_{ibo}dB"
        b_res = _eval_condition_bundle("rapp_sspa", 12.0, ibo_v=float(ibo))
        rapp_k[ik] = {m: v["means"] for m, v in b_res["kodak"].items()}
        rapp_i[ik] = {m: v["means"] for m, v in b_res["imagenet"].items()}
        print(
            f"  [Rapp {ik}] Kodak PSNR: OursDet={rapp_k[ik]['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} "
            f"| HuaGauss={rapp_k[ik]['Hua_ICL_Gauss_Swin']['psnr']:.2f} | LMMSE={rapp_k[ik]['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} "
            f"|| LPIPS: OursFlow={rapp_k[ik]['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} vs HuaFlow={rapp_k[ik]['Hua_ICL_Perceptual_Flow']['lpips']:.4f} "
            f"|| Top1: OursFlow={rapp_i[ik]['Ours_Full_Swin_OMA_Flow']['top1']:.1f}% vs HuaFlow={rapp_i[ik]['Hua_ICL_Perceptual_Flow']['top1']:.1f}%",
            flush=True,
        )

    # --- Exp A3: Middleton Class-A Sweep {4, 8, 12} dB ---
    print("[EvalAll] Running Exp A3: Middleton Class-A (A=0.1, Gamma=0.01) SNR sweep {4, 8, 12} dB...", flush=True)
    mid_k, mid_i = {}, {}
    for snr in (4, 8, 12):
        sk = f"SNR_{snr}dB"
        b_res = _eval_condition_bundle("middleton_a", float(snr))
        mid_k[sk] = {m: v["means"] for m, v in b_res["kodak"].items()}
        mid_i[sk] = {m: v["means"] for m, v in b_res["imagenet"].items()}
        print(
            f"  [Mid-A {sk}] Kodak PSNR: OursDet={mid_k[sk]['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} "
            f"| HuaGauss={mid_k[sk]['Hua_ICL_Gauss_Swin']['psnr']:.2f} | LMMSE={mid_k[sk]['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f} "
            f"|| LPIPS: OursFlow={mid_k[sk]['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} vs HuaFlow={mid_k[sk]['Hua_ICL_Perceptual_Flow']['lpips']:.4f}",
            flush=True,
        )

    # --- Exp A4: Canonical 5-Impairment Full 3-Dataset Table + Complete Ablations + Paired CIs ---
    print("[EvalAll] Running Exp A4: Canonical 5-Impairment 3-Dataset Suite + Matched Controls + Bootstrap CIs...", flush=True)
    canonical_suite = [
        ("C1_Clean_AWGN_10dB", "awgn", 10.0, 2.0),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "rapp_sspa", 12.0, 1.0),
        ("C3_Middleton_ClassA_8dB", "middleton_a", 8.0, 2.0),
        ("C4_RF_IQImb_PhaseNoise_10dB", "iq_phasenoise", 10.0, 2.0),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "multipath_mismatch", 4.0, 2.0),
    ]
    suite_k, suite_i, suite_c = {}, {}, {}
    ci_k, ci_i = {}, {}
    for tag_c, cname, snr_v, ibo_v in canonical_suite:
        b_res = _eval_condition_bundle(cname, snr_v, ibo_v, include_ablations=True, eval_coco=True)
        rk, ri, rc = b_res["kodak"], b_res["imagenet"], b_res["coco"]
        suite_k[tag_c] = {m: v["means"] for m, v in rk.items()}
        suite_i[tag_c] = {m: v["means"] for m, v in ri.items()}
        suite_c[tag_c] = {m: v["means"] for m, v in rc.items()}

        ck_cur, ci_cur = {}, {}
        pairs = [
            ("OursDet_minus_HuaGauss", "Ours_A2_OMA_4Ring_Det", "Hua_ICL_Gauss_Swin"),
            ("OursDet_minus_HuaZC", "Ours_A2_OMA_4Ring_Det", "Hua_ICL_ZC_Swin"),
            ("OursDet_minus_SubbandLMMSE", "Ours_A2_OMA_4Ring_Det", "Meta_SwinJSCC_SubbandLMMSE"),
            ("OursDet4Ring_minus_OursDet1RingZC", "Ours_A2_OMA_4Ring_Det", "Ours_A1_OMA_1RingZC_Det"),
            ("OursFlow_minus_HuaPercFlow", "Ours_Full_Swin_OMA_Flow", "Hua_ICL_Perceptual_Flow"),
            ("OursFlow_minus_HuaGauss", "Ours_Full_Swin_OMA_Flow", "Hua_ICL_Gauss_Swin"),
            ("OursFlow_minus_DirectRefiner", "Ours_Full_Swin_OMA_Flow", "Ours_A3_OMA_DirectRefiner"),
            ("OursFlow_minus_SubbandLMMSE", "Ours_Full_Swin_OMA_Flow", "Meta_SwinJSCC_SubbandLMMSE"),
            ("OursFlow_minus_OfficialSwin", "Ours_Full_Swin_OMA_Flow", "Official_SwinJSCC_Std"),
        ]
        for p_name, m_a, m_b in pairs:
            ck_cur[p_name] = {
                met: fc.paired_bootstrap_ci(np.array(rk[m_a]["per_sample"][met]) - np.array(rk[m_b]["per_sample"][met]))
                for met in ("psnr", "msssim", "lpips", "dists", "clip_i", "dino")
            }
            ci_cur[p_name] = {
                met: fc.paired_bootstrap_ci(np.array(ri[m_a]["per_sample"][met]) - np.array(ri[m_b]["per_sample"][met]))
                for met in ("psnr", "lpips", "dino", "top1")
            }
        ci_k[tag_c] = ck_cur
        ci_i[tag_c] = ci_cur
        print(
            f"  [{tag_c}] Kodak PSNR: OursDet={suite_k[tag_c]['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} "
            f"(1RingZC={suite_k[tag_c]['Ours_A1_OMA_1RingZC_Det']['psnr']:.2f}, HuaGauss={suite_k[tag_c]['Hua_ICL_Gauss_Swin']['psnr']:.2f}, "
            f"HuaZC={suite_k[tag_c]['Hua_ICL_ZC_Swin']['psnr']:.2f}, LMMSE={suite_k[tag_c]['Meta_SwinJSCC_SubbandLMMSE']['psnr']:.2f}) "
            f"| LPIPS: OursFlow={suite_k[tag_c]['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} vs DirectRef={suite_k[tag_c]['Ours_A3_OMA_DirectRefiner']['lpips']:.4f} "
            f"vs HuaPercFlow={suite_k[tag_c]['Hua_ICL_Perceptual_Flow']['lpips']:.4f}",
            flush=True,
        )

    # --- Exp A5: Continuous Single-Model Distortion-Perception Trajectory alpha in {0.0, 0.25, 0.50, 0.75, 1.0} ---
    print("[EvalAll] Running Exp A5: Single-Model Continuous RDP Trajectory alpha in {0, 0.25, 0.5, 0.75, 1.0}...", flush=True)
    rdp_sweep = {}
    for tag_c, cname, snr_v, ibo_v in [
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "rapp_sspa", 12.0, 1.0),
        ("C3_Middleton_ClassA_8dB", "middleton_a", 8.0, 2.0),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "multipath_mismatch", 4.0, 2.0),
    ]:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        rdp_k, rdp_i = {}, {}
        for alp in (0.0, 0.25, 0.50, 0.75, 1.0):
            ak = f"alpha_{alp:.2f}"
            fs = 0 if alp == 0.0 else 2
            fn = lambda xb, g, a=alp, f=fs: ours_full.forward_codec(
                xb,
                lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=f, alpha=a,
            )
            rdp_k[ak] = _eval_kodak_fn(fn)["means"]
            rdp_i[ak] = _eval_256_fn(im_u8, im_refs, fn)["means"]
        rdp_sweep[tag_c] = {"kodak24": rdp_k, "imagenet_ext200": rdp_i}

    # --- Exp A6: Jointly-Trained Multi-CBR Operation CBR in {1/48, 1/24, 1/16} ---
    print("[EvalAll] Running Exp A6: Multi-CBR Operation {1/48 (k=32), 1/24 (k=64), 1/16 (k=96)}...", flush=True)
    multi_cbr = {}
    mc_keep = (
        "BPG_5GNR_PilotLMMSE",
        "Official_SwinJSCC_Std",
        "Meta_SwinJSCC_SubbandLMMSE",
        "Hua_ICL_Gauss_Swin",
        "Hua_ICL_Perceptual_Flow",
        "Ours_A2_OMA_4Ring_Det",
        "Ours_Full_Swin_OMA_Flow",
    )
    for tag_c, cname, snr_v, ibo_v in [
        ("C1_Clean_AWGN_10dB", "awgn", 10.0, 2.0),
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "rapp_sspa", 12.0, 1.0),
        ("C3_Middleton_ClassA_8dB", "middleton_a", 8.0, 2.0),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "multipath_mismatch", 4.0, 2.0),
    ]:
        cbr_k, cbr_i = {}, {}
        for rk, cbr_lbl in [(32, "CBR_1_48"), (64, "CBR_1_24"), (96, "CBR_1_16")]:
            if rk == 32:
                cbr_k[cbr_lbl] = {m: suite_k[tag_c][m] for m in mc_keep}
                cbr_i[cbr_lbl] = {m: suite_i[tag_c][m] for m in mc_keep}
            else:
                b_res = _eval_condition_bundle(cname, snr_v, ibo_v, rate_k=rk, n_probes=4)
                cbr_k[cbr_lbl] = {m: b_res["kodak"][m]["means"] for m in mc_keep}
                cbr_i[cbr_lbl] = {m: b_res["imagenet"][m]["means"] for m in mc_keep}
            print(
                f"  [MultiCBR {tag_c} {cbr_lbl}] Kodak PSNR/LPIPS: OursDet={cbr_k[cbr_lbl]['Ours_A2_OMA_4Ring_Det']['psnr']:.2f} "
                f"| OursFlow={cbr_k[cbr_lbl]['Ours_Full_Swin_OMA_Flow']['psnr']:.2f}/{cbr_k[cbr_lbl]['Ours_Full_Swin_OMA_Flow']['lpips']:.4f} "
                f"| HuaFlow={cbr_k[cbr_lbl]['Hua_ICL_Perceptual_Flow']['psnr']:.2f}/{cbr_k[cbr_lbl]['Hua_ICL_Perceptual_Flow']['lpips']:.4f}",
                flush=True,
            )
        multi_cbr[tag_c] = {"kodak24": cbr_k, "imagenet_ext200": cbr_i}

    # --- Exp A7: Probe Overhead Budget Sweep {16, 32, 64, 128} & Flow Step Sweep {0, 1, 2, 4, 8} ---
    print("[EvalAll] Running Exp A7: Probe Overhead {16, 32, 64, 128} & Flow NFE {0, 1, 2, 4, 8} Sweeps...", flush=True)
    probe_sweep = {}
    for tag_c, cname, snr_v, ibo_v in [
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "rapp_sspa", 12.0, 1.0),
        ("C4_RF_IQImb_PhaseNoise_10dB", "iq_phasenoise", 10.0, 2.0),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "multipath_mismatch", 4.0, 2.0),
    ]:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        pk, pi = {}, {}
        for rp in (1, 2, 4, 8):
            tot_p = 16 * rp
            lbl_p = f"probes_{tot_p}"
            row_k, row_i = {}, {}
            for m_tag, mdl, fs, alp in [
                ("Hua_ICL_Gauss_Swin", hua_icl_gauss, 0, 0.0),
                ("Ours_A2_OMA_4Ring_Det", ours_full, 0, 0.0),
                ("Ours_Full_Swin_OMA_Flow", ours_full, 2, 1.0),
            ]:
                fn = lambda xb, g, m=mdl, f=fs, a=alp, r_use=rp: m.forward_codec(
                    xb,
                    lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                    rate_k=32, n_probes_per_sb=r_use, tx_nominal_snr_db=nom, flow_steps=f, alpha=a,
                )
                row_k[m_tag] = _eval_kodak_fn(fn)["means"]
                row_i[m_tag] = _eval_256_fn(im_u8, im_refs, fn)["means"]
            pk[lbl_p] = row_k
            pi[lbl_p] = row_i
        probe_sweep[tag_c] = {"kodak24": pk, "imagenet_ext200": pi}

    nfe_sweep = {}
    for tag_c, cname, snr_v, ibo_v in [
        ("C2_3GPP_Rapp_SSPA_IBO1dB", "rapp_sspa", 12.0, 1.0),
        ("C5_3GPP_Multipath_Mismatch_13to4dB", "multipath_mismatch", 4.0, 2.0),
    ]:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        nk, ni = {}, {}
        for nfe in (0, 1, 2, 4, 8):
            alp = 0.0 if nfe == 0 else 1.0
            fn = lambda xb, g, f=nfe, a=alp: ours_full.forward_codec(
                xb,
                lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=f, alpha=a,
            )
            nk[f"NFE_{nfe}"] = _eval_kodak_fn(fn)["means"]
            ni[f"NFE_{nfe}"] = _eval_256_fn(im_u8, im_refs, fn)["means"]
        nfe_sweep[tag_c] = {"kodak24": nk, "imagenet_ext200": ni}

    # --- Exp A8: Component-Level Synchronized Hardware Latency ---
    print("[EvalAll] Running Exp A8: Synchronized Codec Processing Latency Benchmark on A800...", flush=True)
    complexity_table = run_complexity_and_latency_benchmark(
        swin_official, meta_lmmse, hua_icl_gauss, ours_full, nr_eng, im_u8, k_u8, device, ours_direct=ours_a3_direct,
    )

    # --- Exp A9: Iso-SNR 10.0 dB Operator Probe & Held-Out PCA + Impulse Localization + 4-Ring Geometry ---
    print("[EvalAll] Running Exp A9: Iso-SNR 10.0 dB Operator Probe, Held-Out PCA & Impulse Tracking...", flush=True)
    diag_pca_imp = run_iso_snr_pca_and_impulse_diagnostics(ours_full, im_u8, device)
    p_learned, _ = ours_full.oma.get_unit_probes(4, device=device)
    p_np = p_learned.detach().cpu().numpy()
    probe_geometry = {
        "mean_power": round(float(np.mean(np.abs(p_np) ** 2)), 6),
        "radii_per_ring_mean": [round(float(np.mean(np.abs(p_np[:, r]))), 4) for r in range(4)],
        "active_probe_floats": 128,
        "stored_bank_floats": 256,
        "probes_iq_64": np.round(np.stack([p_np.real.ravel(), p_np.imag.ravel()], axis=-1), 5).tolist(),
    }
    print(
        f"  [Diagnostics] Iso-SNR 5-class Acc={diag_pca_imp['linear_probe_5class_acc_pct']:.2f}%, "
        f"Impulse r_all={diag_pca_imp['impulse_localization']['pearson_r_all_4032_syms_clipped']:.4f}, "
        f"Radii={probe_geometry['radii_per_ring_mean']}",
        flush=True,
    )

    # --- Exp A10: In-Band [32, 10, 12] BCH-Subcode Coded 10-Bit AGC Verification ---
    print("[EvalAll] Running Exp A10: In-Band [32, 10, 12] BCH-Subcode vs Uncoded vs Ideal 10-Bit AGC Verification...", flush=True)
    _, d_min_rm = om.get_rm32_10_12_qpsk_codebook(device)
    agc_verify: dict[str, Any] = {
        "code_spec": "Minimum-distance-optimal [32, 10, 12] binary linear subcode of extended primitive BCH [32, 11, 12] (g=0x1626d5 + overall even parity, d_min=12) over 16 QPSK symbols (1 sym/subband, 0.391% extra punctured payload budget, 1.953% combined pilot+header overhead)",
        "verified_min_hamming_distance": int(d_min_rm),
        "channels": {},
    }
    for tag_c, cname, snr_v, ibo_v in canonical_suite:
        nom = 13.0 if cname == "multipath_mismatch" else snr_v
        ch_agc: dict[str, Any] = {}
        for mode_tag, agc_m in [
            ("Ideal_OutOfBand_10bit", "ideal_10bit"),
            ("InBand_Uncoded_10bit_QPSK", "inband_uncoded_5sym"),
            ("InBand_RM32_10_12_QPSK", "inband_rm32_16sym"),
        ]:
            m_entry: dict[str, Any] = {}
            for m_lbl, fs, alp in [("Ours_Det_Alpha0", 0, 0.0), ("Ours_Flow_Alpha1", 2, 1.0)]:
                ok_k, tot_k = [0], [0]

                def _fn_k(xb: Tensor, g: torch.Generator, f=fs, a=alp, am=agc_m) -> Tensor:
                    yb, aud = ours_full.forward_codec(
                        xb,
                        lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                        rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=f, alpha=a,
                        agc_mode=am, return_audit=True,
                    )
                    ok_k[0] += int(aud["agc_exact_ok"])
                    tot_k[0] += int(aud["agc_total_frames"])
                    return yb

                rk_m = _eval_kodak_fn(_fn_k)["means"]
                her_k = round(100.0 * (1.0 - ok_k[0] / float(max(tot_k[0], 1))), 4)

                ok_i, tot_i = [0], [0]

                def _fn_i(xb: Tensor, g: torch.Generator, f=fs, a=alp, am=agc_m) -> Tensor:
                    yb, aud = ours_full.forward_codec(
                        xb,
                        lambda tx_f: om.apply_literature_named_channel(tx_f, cname, snr_db=snr_v, ibo_db=ibo_v, generator=g)[0],
                        rate_k=32, n_probes_per_sb=4, tx_nominal_snr_db=nom, flow_steps=f, alpha=a,
                        agc_mode=am, return_audit=True,
                    )
                    ok_i[0] += int(aud["agc_exact_ok"])
                    tot_i[0] += int(aud["agc_total_frames"])
                    return yb

                ri_m = _eval_256_fn(im_u8, im_refs, _fn_i)["means"]
                her_i = round(100.0 * (1.0 - ok_i[0] / float(max(tot_i[0], 1))), 4)
                m_entry[m_lbl] = {
                    "kodak24_her_pct": her_k,
                    "kodak24_frames": tot_k[0],
                    "kodak24_psnr": rk_m["psnr"],
                    "kodak24_lpips": rk_m["lpips"],
                    "imagenet_her_pct": her_i,
                    "imagenet_frames": tot_i[0],
                    "imagenet_psnr": ri_m["psnr"],
                    "imagenet_lpips": ri_m["lpips"],
                    "imagenet_top1": ri_m["top1"],
                }
            ch_agc[mode_tag] = m_entry
        agc_verify["channels"][tag_c] = ch_agc
        rm_det = ch_agc["InBand_RM32_10_12_QPSK"]["Ours_Det_Alpha0"]
        id_det = ch_agc["Ideal_OutOfBand_10bit"]["Ours_Det_Alpha0"]
        un_det = ch_agc["InBand_Uncoded_10bit_QPSK"]["Ours_Det_Alpha0"]
        print(
            f"  [InBandAGC {tag_c}] RM32 HER={rm_det['kodak24_her_pct']:.3f}% (PSNR={rm_det['kodak24_psnr']:.2f} vs Ideal={id_det['kodak24_psnr']:.2f}) "
            f"| Uncoded HER={un_det['kodak24_her_pct']:.2f}% (PSNR={un_det['kodak24_psnr']:.2f})",
            flush=True,
        )

    summary_out = {
        "protocol": {
            "backbone": "Official DIV2K-pretrained SwinJSCC-Base (w/ SA&RA, 33.07M, fixed-support protocol adaptation)",
            "train_dataset": "ImageNet-15.5k (15,500 x 256x256), generic held-out-law meta-training operators",
            "eval_datasets": [
                "Kodak24 (768x512 / 512x768 full-res, 5 independent channel draws per condition)",
                "ImageNet-Ext200 (256x256, 1000-class GT, 0/200 SHA-256 overlap with train_15k, val_500 & calibration48)",
                "COCO2017-Val200 (256x256, human captions)",
            ],
            "calibration48_overlap_imagenet_ext200": 0,
            "imagenet_ext200_first5_ids": im_ids[:5],
            "kodak24_channel_seeds": [7201, 7202, 7203, 7204, 7205],
            "multi_cbr_supported": ["1/48 (k=32)", "1/24 (k=64)", "1/16 (k=96)"],
            "agc_header": "10-bit log2-quantized frame AGC scalar (0.0383 dB step, assumed protected control signaling)",
            "ablation_parity": {
                "seed_stage1a_pre_constructor": 20261234,
                "seed_stage1b_pre_constructor": 20261241,
                "ours_a1_zc_det_params": int(p_a1),
                "ours_a2_4ring_det_params": int(p_a2),
                "ours_a3_direct_refiner_params": int(p_direct),
                "ours_full_oma_flow_params": int(p_full),
                "hua_icl_perceptual_flow_params": int(sum(p.numel() for p in hua_perc_flow.parameters())),
            },
            "elapsed_eval_sec": round(time.time() - t0_all, 1),
        },
        "exp_a1_clean_awgn": {"kodak24": awgn_k, "imagenet_ext200": awgn_i},
        "exp_a2_3gpp_rapp_ibo_sweep": {"kodak24": rapp_k, "imagenet_ext200": rapp_i},
        "exp_a3_middleton_classA_sweep": {"kodak24": mid_k, "imagenet_ext200": mid_i},
        "exp_a4_canonical_5impairment_suite": {
            "kodak24": suite_k,
            "imagenet_ext200": suite_i,
            "coco256_val200": suite_c,
            "kodak24_paired_bootstrap_ci95": ci_k,
            "imagenet_paired_bootstrap_ci95": ci_i,
        },
        "exp_a5_rdp_pareto_curve": rdp_sweep,
        "exp_a6_multi_cbr": multi_cbr,
        "exp_a7_overhead_and_nfe_sweeps": {"probe_overhead_sweep": probe_sweep, "flow_nfe_sweep": nfe_sweep},
        "exp_a8_complexity_and_latency": complexity_table,
        "exp_a9_operator_pca_and_impulse": diag_pca_imp,
        "exp_a10_inband_agc_coding": agc_verify,
        "exp_a11_mechanism_attribution": run_exp_a11_mechanism_attribution(device),
        "learned_probe_geometry": probe_geometry,
    }
    out_p = RES_DIR / "results_trackA_phase3_complete.json"
    fc.save_json(summary_out, out_p)
    print(f"[EvalAll] COMPLETE in {(time.time() - t0_all) / 60.0:.2f} min! Saved {out_p}", flush=True)


# ==============================================================================
# 5. CLI Entry Point & Isolated Deterministic Smoke Verification
# ==============================================================================

def run_smoke_test(device: torch.device) -> None:
    torch.manual_seed(20260001)
    torch.cuda.manual_seed_all(20260001)
    np.random.seed(20260001)
    print("[Smoke] Running isolated gradient, dataset-disjointness, CAZAC all-lag, puncturing & seed-parity checks...", flush=True)

    # 1) Dataset 0/200 calibration48 disjointness check via repository-bundled SHA-256 manifest
    cal_ids, cal_h = fc.load_calibration48_manifest()
    assert len(cal_ids) == 48 and len(cal_h) == 48
    if fc.has_imagenet_ext200():
        im_u8, _, im_ids = fc.load_imagenet_ext200(200)
        im_h = {hashlib.sha256(np.ascontiguousarray(im_u8[i])).hexdigest() for i in range(len(im_u8))}
        assert len(im_h & cal_h) == 0 and len(set(im_ids) & cal_ids) == 0, "Calibration48 overlap not zero!"
        cal_msg = "cal48_overlap=0/200"
    else:
        cal_msg = "cal48_manifest=48_verified(ext200_unmounted)"

    # 2) Even-length CAZAC Zadoff-Chu across EVERY nonzero cyclic lag (1..N-1)
    for rp in (1, 2, 4, 8):
        zc = om.make_zadoff_chu_pilots_var(device, rp).reshape(-1)
        n_tot = zc.numel()
        max_side = max(float((zc.conj() * torch.roll(zc, lag)).sum().abs().item()) / float(n_tot) for lag in range(1, n_tot))
        assert max_side < 1e-6, f"CAZAC normalized sidelobe > 1e-6 for R={rp}: {max_side}"

    # 3) Frame packing & puncturing on non-constant random tensors across all 12 (rate, probe) configs
    for rk in (32, 64, 96):
        for rp in (1, 2, 4, 8):
            z = torch.randn((2, rk, 16, 16), device=device) * 1.3 + 0.4
            s_d, amp_q, meta = om.pack_kch_to_frames(z, rate_k=rk, n_probes_per_sb=rp, training=False)
            sig = torch.full(s_d.shape, 0.1, device=device)
            z_rec, _ = om.unpack_frames_to_kch(s_d, sig, amp_q, meta)
            frac_zero = float((z_rec == 0.0).float().mean().item())
            exp_zero = float(rp) / 256.0
            assert abs(frac_zero - exp_zero) < 1e-6, f"Puncturing zero-fraction mismatch k={rk}, R={rp}: {frac_zero} vs {exp_zero}"

    # 4) Verify Gated OMA at step-0 initialization equals Subband-LMMSE AND isolated `unc_loss` has zero leak into MSE net!
    use_pre = fc.has_swin_pretrained_ckpt()
    x = torch.rand((2, 3, 256, 256), device=device)
    mdl_lmmse = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, pretrained=use_pre, device=device).eval()
    mdl_oma = om.build_seeded_codec(20261234, "oma", use_flow=False, fixed_zc_probes=True, pretrained=use_pre, device=device).eval()
    g_a = torch.Generator(device=device).manual_seed(555)
    g_b = torch.Generator(device=device).manual_seed(555)
    y_lm = mdl_lmmse.forward_codec(x, lambda f: om.apply_literature_named_channel(f, "awgn", snr_db=10.0, generator=g_a)[0], rate_k=32, flow_steps=0, alpha=0.0)
    y_om = mdl_oma.forward_codec(x, lambda f: om.apply_literature_named_channel(f, "awgn", snr_db=10.0, generator=g_b)[0], rate_k=32, flow_steps=0, alpha=0.0)
    init_diff = float((y_lm - y_om).abs().max().item())
    assert init_diff < 1e-6, f"Step-0 Gated OMA does not preserve exact Subband-LMMSE floor: diff={init_diff}"

    mdl_oma.train()
    rec_a, aud_a = mdl_oma.forward_codec(
        x, lambda f: om.apply_meta_training_random_operator_v2(f, torch.tensor([8.0, 12.0], device=device))[0],
        rate_k=32, flow_steps=0, alpha=0.0, return_audit=True,
    )
    g_unc_ch, g_unc_sym, g_leak_symnet, g_leak_enc = torch.autograd.grad(
        aud_a["unc_loss"],
        [mdl_oma.oma.unc_ch_head[-1].weight, mdl_oma.oma.unc_sym_head[-1].weight, mdl_oma.oma.sym_net[0].weight, mdl_oma.encoder.layers[2].blocks[0].mlp.fc1.weight],
        retain_graph=True,
        allow_unused=True,
    )
    assert g_unc_ch is not None and float(g_unc_ch.abs().max().item()) > 0.0, "Zero unc_ch_head grad!"
    assert g_unc_sym is not None and float(g_unc_sym.abs().max().item()) > 0.0, "Zero unc_sym_head grad!"
    assert g_leak_symnet is None and g_leak_enc is None, "unc_loss leaked gradients into MSE equalizer or encoder!"

    # 5) Verify pre-constructor seed parity & isolated `fm_loss` velocity gradient
    mdl_dir = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="direct_refiner", pretrained=use_pre, device=device)
    mdl_fl = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="full", pretrained=use_pre, device=device)
    assert sum(p.numel() for p in mdl_dir.parameters()) == sum(p.numel() for p in mdl_fl.parameters())
    for k_sd, t_sd in mdl_dir.state_dict().items():
        assert torch.equal(t_sd, mdl_fl.state_dict()[k_sd]), f"Pre-constructor seed parity failed on {k_sd}!"

    tmp_p = fc.RUNTIME_LOCAL / "_smoke_base_v3.pt"
    try:
        mdl_oma.eval()
        om.save_verified_ckpt(mdl_oma, tmp_p, head_only=False, use_fp16=False)
        try:
            om.load_verified_ckpt(mdl_fl, tmp_p, device)
            raise AssertionError("Fail-closed loader did not reject fixed_zc mismatch!")
        except ValueError:
            pass
        mdl_oma_4r = om.build_seeded_codec(20261234, "oma", use_flow=False, fixed_zc_probes=False, pretrained=use_pre, device=device).eval()
        om.save_verified_ckpt(mdl_oma_4r, tmp_p, head_only=False, use_fp16=False)
        om.load_verified_ckpt(mdl_fl, tmp_p, device)
    finally:
        tmp_p.unlink(missing_ok=True)
        (CKPT_DIR / "_smoke_base_v3.pt").unlink(missing_ok=True)
    mdl_fl.freeze_base_for_flow_stage()
    mdl_fl.eval()
    mdl_fl.flow.train()
    mdl_fl.op_flow_proj.train()
    mdl_fl.perc_adapter.train()

    _, aud_b = mdl_fl.forward_codec(
        x, lambda f: om.apply_meta_training_random_operator_v2(f, torch.tensor([8.0, 12.0], device=device))[0],
        rate_k=32, flow_steps=2, alpha=1.0, return_audit=True,
    )
    g_fm_only = torch.autograd.grad(aud_b["fm_loss"], [mdl_fl.flow.out_proj.weight])[0]
    assert float(g_fm_only.abs().max().item()) > 0.0, "Isolated fm_loss gradient is zero!"

    print(
        f"[Smoke] ALL PHASE-3 CHECKS VERIFIED (pretrained={use_pre}): {cal_msg}, CAZAC_all_lags<1e-6, "
        f"LMMSE_init_floor_diff={init_diff:.1e}, unc_leak=None, isolated_fm_grad={g_fm_only.abs().max().item():.2e}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=(
            "smoke",
            "train_baselines",
            "train_ours",
            "train_a11_frozen4ring",
            "train_a11_2ring_conjorth",
            "train_a11_hua4ring",
            "train_all",
            "eval_all",
            "update_diag_a9",
            "update_exp_a11",
        ),
    )
    ap.add_argument("--steps_det", type=int, default=2200)
    ap.add_argument("--steps_flow", type=int, default=1600)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.stage == "smoke":
        run_smoke_test(device)
        return
    if args.stage == "update_diag_a9":
        im_u8, _, _ = fc.load_imagenet_ext200(200)
        ours_full = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="full", fixed_zc_probes=False, device=device).eval()
        om.load_verified_ckpt(ours_full, CKPT_DIR / "ours_a2_4ring_det_mcbr.pt", device)
        om.load_verified_ckpt(ours_full, CKPT_DIR / "ours_full_oma_flow_head.pt", device)
        diag_a9 = run_iso_snr_pca_and_impulse_diagnostics(ours_full, im_u8, device)
        out_p = RES_DIR / "results_trackA_phase3_complete.json"
        res_obj = json.loads(out_p.read_text())
        res_obj["exp_a9_operator_pca_and_impulse"] = diag_a9
        fc.save_json(res_obj, out_p)
        print(
            f"[UpdateDiagA9] Updated {out_p}: 5-class Acc={diag_a9['linear_probe_5class_acc_pct']:.2f}%, "
            f"3D LDA Acc={diag_a9['lda_3d_nearest_centroid_acc_pct']:.2f}%, 4D LDA Acc={diag_a9['lda_4d_linear_acc_pct']:.2f}%",
            flush=True,
        )
        return
    if args.stage == "update_exp_a11":
        exp_a11 = run_exp_a11_mechanism_attribution(device)
        out_p = RES_DIR / "results_trackA_phase3_complete.json"
        res_obj = json.loads(out_p.read_text())
        res_obj["exp_a11_mechanism_attribution"] = exp_a11
        fc.save_json(res_obj, out_p)
        print(f"[UpdateExpA11] Updated {out_p} in {exp_a11['elapsed_sec']:.1f}s!", flush=True)
        return

    if args.stage in (
        "train_baselines",
        "train_ours",
        "train_a11_frozen4ring",
        "train_a11_2ring_conjorth",
        "train_a11_hua4ring",
        "train_all",
    ):
        train_mmap, _ = fc.load_imagenet_train_val()
    else:
        train_mmap = None

    if args.stage == "train_a11_frozen4ring":
        train_stage1a_det_model("ours_frozen4ring_det_mcbr", "oma_frozen4ring", train_mmap, device, steps=args.steps_det, seed=20261234)
        return
    if args.stage == "train_a11_2ring_conjorth":
        train_stage1a_det_model("ours_2ring_conjorth_det_mcbr", "oma_2ring_conjorth", train_mmap, device, steps=args.steps_det, seed=20261234)
        return
    if args.stage == "train_a11_hua4ring":
        train_stage1a_det_model("hua_icl_4ring_mcbr", "hua_icl_4ring", train_mmap, device, steps=args.steps_det, seed=20261234)
        return

    if args.stage in ("train_baselines", "train_all"):
        train_stage1a_det_model("meta_lmmse_mcbr", "subband_lmmse", train_mmap, device, steps=args.steps_det, seed=20261234)
        train_stage1a_det_model("hua_icl_gauss_mcbr", "hua_icl_gauss", train_mmap, device, steps=args.steps_det, seed=20261234)
        train_stage1a_det_model("hua_icl_zc_mcbr", "hua_icl_zc", train_mmap, device, steps=args.steps_det, seed=20261234)
        if args.stage == "train_all":
            train_stage1a_det_model("hua_icl_4ring_mcbr", "hua_icl_4ring", train_mmap, device, steps=args.steps_det, seed=20261234)

    if args.stage in ("train_ours", "train_all"):
        train_stage1a_det_model("ours_a1_zc_det_mcbr", "oma", train_mmap, device, fixed_zc_probes=True, steps=args.steps_det, seed=20261234)
        if args.stage == "train_all":
            train_stage1a_det_model("ours_2ring_conjorth_det_mcbr", "oma_2ring_conjorth", train_mmap, device, steps=args.steps_det, seed=20261234)
            train_stage1a_det_model("ours_frozen4ring_det_mcbr", "oma_frozen4ring", train_mmap, device, steps=args.steps_det, seed=20261234)
        train_stage1a_det_model("ours_a2_4ring_det_mcbr", "oma", train_mmap, device, fixed_zc_probes=False, steps=args.steps_det, seed=20261234)

        lpips_fn = fc.build_offline_lpips_loss(device)
        ref_head_model = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="full", fixed_zc_probes=False, device="cpu")
        ref_init_sd = {k: v.detach().cpu().clone() for k, v in ref_head_model.state_dict().items()}
        del ref_head_model

        base_oma_ckpt = CKPT_DIR / "ours_a2_4ring_det_mcbr.pt"
        train_stage1b_flow_head(
            "ours_a3_direct_refiner_head", "oma", "direct_refiner",
            base_oma_ckpt, train_mmap, lpips_fn, device, steps=args.steps_flow, seed=20261241, ref_init_sd=ref_init_sd,
        )
        train_stage1b_flow_head(
            "ours_full_oma_flow_head", "oma", "full",
            base_oma_ckpt, train_mmap, lpips_fn, device, steps=args.steps_flow, seed=20261241, ref_init_sd=ref_init_sd,
        )
        if args.stage == "train_all":
            train_stage1b_flow_head(
                "hua_icl_gauss_flow_head", "hua_icl_gauss", "hua_flow",
                CKPT_DIR / "hua_icl_gauss_mcbr.pt", train_mmap, lpips_fn, device, steps=args.steps_flow, seed=20261241, ref_init_sd=ref_init_sd,
            )

    if args.stage == "train_baselines":
        # If `train_baselines` runs separately before/in-parallel, train `hua_icl_gauss_flow_head` right after `hua_icl_gauss_mcbr`!
        lpips_fn = fc.build_offline_lpips_loss(device)
        ref_head_model = om.build_seeded_codec(20261241, "oma", use_flow=True, flow_guidance="full", fixed_zc_probes=False, device="cpu")
        ref_init_sd = {k: v.detach().cpu().clone() for k, v in ref_head_model.state_dict().items()}
        del ref_head_model
        train_stage1b_flow_head(
            "hua_icl_gauss_flow_head", "hua_icl_gauss", "hua_flow",
            CKPT_DIR / "hua_icl_gauss_mcbr.pt", train_mmap, lpips_fn, device, steps=args.steps_flow, seed=20261241, ref_init_sd=ref_init_sd,
        )

    if args.stage == "eval_all":
        run_full_phase3_evaluation(device)


if __name__ == "__main__":
    main()
