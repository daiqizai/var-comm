#!/usr/bin/env python3
"""No-Mercy Audit Probe 2: Dir-6B BayesVAR-d16 Causal & Classical Stress Test at CBR=1/512 (384 syms) & CBR=1/256 (768 syms).

Tests on `common500` (N=500, 3 seeds `1001, 2002, 3003` paired):
  1. `bayesvar_proposed`          : Full Wireless-Posterior Guided VAR-d16 (`logits_prior - tau_b * dist_sq`, blend=0.85).
  2. `bayesvar_pure_discrete_w1`  : Pure discrete VAR-d16 tokens (`ar_blend = 1.0`, zero continuous skip).
  3. `bayesvar_free_halluc_tau0`  : Coarse scales 0..anchor_si locked to wireless `f_coarse`, fine scales `tau_b = 0`
                                    (pure unconditional/class-soft VAR-d16 hallucination ignoring fine wireless residual!).
  4. `bayesvar_nearest_vq_novar`  : Multi-scale VQ codebook quantization across all 10 scales (`dist_sq.argmin`),
                                    ZERO VAR-d16 Transformer prior! (Isolates codebook snapping vs causal AR prior!)
  5. `bayesvar_ar_off`            : Continuous wireless `f_coarse` decoded directly by frozen VQ-VAE (`use_ar=False`).
  6. `oracle_swin_genie_perc`     : Loss-matched (L1+MSE+LPIPS) & pyramid-matched SwinJSCC with EXACT Genie CSI + 100% DoF!
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/VAR_COMM.dir2-swinjscc-mismatch-v1")
for sub in (
    "experiments/dir6-matched-breakthroughs-20261123/src",
    "experiments/dir6-matched-breakthroughs-20261123/scripts",
    "experiments/dir5-otfs-genvar-20261122/src",
    "experiments/dir4-rf1bit-noma-20261122/src",
    "experiments/dir3-mimo-holorate-20261121/src",
    "experiments/swinjscc-mismatch-zpac-20261120/src",
):
    sys.path.insert(0, str(REPO / sub))

from dir2_zpac.datasets import load_split_u8
from dir2_zpac.hygiene import admit_gpu, configure_runtime_env, configure_torch_determinism, save_json, verify_no_links
from dir2_zpac.models import load_swinjscc_backbone
from dir2_zpac.phy_v2 import sample_correlated_rbs
from dir5_og.genvar_ultralow_blind import N_UL_RBS
from dir6_mb.bayes_var_ultralow import (
    PATCH_NUMS_10,
    BayesVARTransceiver,
    PerceptualSwinUltraLowTransceiver,
    load_frozen_vae_and_var_d16,
    ultralow_dir6_geometry,
)
from evaluate_dir6_matched import Full5MetricEvaluator, SWIN_AWGN_CKPT

CKPT_DIR6 = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/liulu/var_comm/dir6_matched_breakthroughs_v1")
OUT_DIR = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/analysis/var_comm_nomercy_audit_20261201/dir6b")
TMP_DIR = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-tmp/liulu/liulu-var-comm/nomercy_audit_20261201/dir6b")


@torch.no_grad()
def run_var_ablation_modes(
    model: BayesVARTransceiver,
    f_coarse: torch.Tensor,
    cr_hat_db: torch.Tensor,
    alive_frac: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """From the EXACT SAME wireless `f_coarse`, run all 5 VQ/VAR causal variants."""
    var_model = model._var_ref[0]
    assert var_model is not None
    B, C, H, W = f_coarse.shape
    f_obs = f_coarse.float()
    cb_weight = model.vae.quantize.embedding.weight.float()
    cb_norm_sq = cb_weight.square().sum(dim=-1)[None, None, :]
    SN = len(PATCH_NUMS_10)

    # 1. Nearest-VQ only (NO VAR-d16 Transformer!)
    f_vq = f_obs.new_zeros(B, C, H, W)
    for si, pn in enumerate(PATCH_NUMS_10):
        res_curr = f_obs - f_vq
        res_pn = F.interpolate(res_curr, size=(pn, pn), mode="area") if pn < H else res_curr
        r_flat = res_pn.permute(0, 2, 3, 1).reshape(B, pn * pn, C)
        dist_sq = r_flat.square().sum(dim=-1, keepdim=True) + cb_norm_sq - 2.0 * torch.matmul(r_flat, cb_weight.t())
        idx_Bl = dist_sq.argmin(dim=-1)
        h_BChw = model.vae.quantize.embedding(idx_Bl).transpose(1, 2).reshape(B, C, pn, pn)
        f_vq, _ = model.vae.quantize.get_next_autoregressive_input(si, SN, f_vq, h_BChw)
    f_nearest_vq = 0.15 * f_obs + 0.85 * f_vq

    # 2. Coarse-Anchored Free VAR Hallucination (`tau_fine = 0` on si > anchor_si!)
    cls_probs = F.softmax(model.rx_cls_head(f_obs), dim=-1)
    emb_table = var_model.class_emb.weight.float()
    sos = cond_BD = 0.50 * torch.matmul(cls_probs, emb_table[:1000]) + 0.50 * emb_table[1000:1001].expand(B, -1)
    lvl_pos = var_model.lvl_embed(var_model.lvl_1L) + var_model.pos_1LC
    next_token_map = (
        sos.unsqueeze(1).expand(B, var_model.first_l, -1)
        + var_model.pos_start.expand(B, var_model.first_l, -1)
        + lvl_pos[:, : var_model.first_l]
    )
    anchor_si = 3 if model.cbr_denom == 512 else 5
    f_free = f_obs.new_zeros(B, C, H, W)
    cur_L = 0
    for b in var_model.blocks:
        b.attn.kv_caching(True)
    try:
        for si, pn in enumerate(PATCH_NUMS_10):
            cur_L += pn * pn
            cond_BD_or_gss = var_model.shared_ada_lin(cond_BD)
            x = next_token_map
            for b in var_model.blocks:
                x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
            logits_prior = var_model.get_logits(x, cond_BD)
            if si <= anchor_si:
                res_curr = f_obs - f_free
                res_pn = F.interpolate(res_curr, size=(pn, pn), mode="area") if pn < H else res_curr
                r_flat = res_pn.permute(0, 2, 3, 1).reshape(B, pn * pn, C)
                dist_sq = r_flat.square().sum(dim=-1, keepdim=True) + cb_norm_sq - 2.0 * torch.matmul(r_flat, cb_weight.t())
                idx_Bl = dist_sq.argmin(dim=-1)
            else:
                # tau_fine = 0: ignore fine wireless observation, pure VAR prior argmax!
                idx_Bl = logits_prior.argmax(dim=-1)
            h_BChw = model.vae.quantize.embedding(idx_Bl).transpose(1, 2).reshape(B, C, pn, pn)
            f_free, next_map_2d = model.vae.quantize.get_next_autoregressive_input(si, SN, f_free, h_BChw)
            if si != SN - 1:
                next_tok = next_map_2d.view(B, C, -1).transpose(1, 2)
                next_token_map = var_model.word_embed(next_tok) + lvl_pos[:, cur_L : cur_L + PATCH_NUMS_10[si + 1] ** 2]
    finally:
        for b in var_model.blocks:
            b.attn.kv_caching(False)
    f_free_blend = 0.15 * f_obs + 0.85 * f_free

    # 3 & 4. Proposed Wireless-Posterior (`ar_blend=0.85`) & Pure Discrete (`ar_blend=1.0`)
    f_pure_w1 = model.posterior_var_complete(f_coarse, cr_hat_db, alive_frac, ar_blend=1.0)
    f_prop = 0.15 * f_obs + 0.85 * f_pure_w1

    return {
        "bayesvar_ar_off": model.decode_fhat_to_01(f_obs),
        "bayesvar_nearest_vq_novar": model.decode_fhat_to_01(f_nearest_vq),
        "bayesvar_free_halluc_tau0": model.decode_fhat_to_01(f_free_blend),
        "bayesvar_pure_discrete_w1": model.decode_fhat_to_01(f_pure_w1),
        "bayesvar_proposed": model.decode_fhat_to_01(f_prop),
    }


@torch.inference_mode()
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    configure_runtime_env(TMP_DIR / "cache", num_threads=4)
    gpu_info = admit_gpu(min_free_mib=12000)
    configure_torch_determinism(1001)
    device = torch.device("cuda:0")
    t0 = time.time()

    evaluator = Full5MetricEvaluator(device)
    vae, var_d16 = load_frozen_vae_and_var_d16(device=device, load_var=True)
    backbone = load_swinjscc_backbone(SWIN_AWGN_CKPT, model_mode="SwinJSCC_w/_SA", c_bottleneck=96, device=device)

    imgs_u8 = load_split_u8("common500", allow_holdout=True).images_u8
    N = imgs_u8.shape[0]
    ref_dino = evaluator.extract_ref_dino(imgs_u8)

    fenc_list, stems_list = [], []
    enc = backbone.encoder
    for s in range(0, N, 32):
        xb = imgs_u8[s : s + 32].to(device=device, dtype=torch.float32) / 255.0
        fenc_list.append(vae.quant_conv(vae.encoder(xb * 2.0 - 1.0)).cpu())
        xs = enc.patch_embed(xb)
        for layer in enc.layers:
            xs = layer(xs)
        stems_list.append(enc.norm(xs).cpu())
    fenc_all = torch.cat(fenc_list, dim=0)
    stems_all = torch.cat(stems_list, dim=0)

    seeds = [1001, 2002, 3003]
    arms = [
        "bayesvar_proposed",
        "bayesvar_pure_discrete_w1",
        "bayesvar_free_halluc_tau0",
        "bayesvar_nearest_vq_novar",
        "bayesvar_ar_off",
        "oracle_swin_genie_perc",
    ]
    summary = {"gpu": gpu_info, "split": "common500", "num_images": N, "seeds": seeds, "cbrs": {}}

    for cbr_d in (512, 256):
        _, n_b, _, _ = ultralow_dir6_geometry(cbr_d)
        bvar_models, sgen_models = {}, {}
        for sd in seeds:
            bm = BayesVARTransceiver(vae, var_d16, cbr_denom=cbr_d).to(device)
            ck_b = torch.load(CKPT_DIR6 / f"bayes_var_cbr{cbr_d}" / f"seed_{sd}" / "best_indist.pt", map_location="cpu", weights_only=True)
            bm.load_state_dict(ck_b["model_state"], strict=False)
            bm.attach_var_model(var_d16)
            bm.eval()
            bvar_models[sd] = bm

            sm = PerceptualSwinUltraLowTransceiver(backbone, cbr_denom=cbr_d, method="swin_genie_perc").to(device)
            ck_s = torch.load(CKPT_DIR6 / f"swin_genie_perc_cbr{cbr_d}" / f"seed_{sd}" / "best_indist.pt", map_location="cpu", weights_only=True)
            sm.load_state_dict(ck_s["model_state"], strict=False)
            sm.eval()
            sgen_models[sd] = sm

        cbr_res = {}
        for cond_name, snr_v, erase_half in [
            ("rayleigh_4db", 4.0, False),
            ("rayleigh_13db", 13.0, False),
            ("erase50_10db_ood", 10.0, True),
        ]:
            mats = {a: {m: np.zeros((len(seeds), N), dtype=np.float64) for m in ("psnr_db", "dists", "lpips_alex", "dinov2_cos")} for a in arms}
            for si, sd in enumerate(seeds):
                gen = torch.Generator(device="cpu").manual_seed(910000 + cbr_d * 13 + sd * 29 + int(round(snr_v * 10)) + (77 if erase_half else 0))
                hr_all, hi_all = sample_correlated_rbs(N, N_UL_RBS, 0.85, generator=gen, device="cpu")
                eps_all = torch.randn((N, N_UL_RBS, n_b, 2), generator=gen)
                amask_all = torch.ones((N, N_UL_RBS), dtype=torch.float32)
                if erase_half:
                    amask_all[:, 2:6] = 0.0

                for st in range(0, N, 25):
                    en = min(N, st + 25)
                    tgt = imgs_u8[st:en].to(device=device, dtype=torch.float32) / 255.0
                    fb = fenc_all[st:en].to(device)
                    sb = stems_all[st:en].to(device)
                    rd = ref_dino[st:en]
                    h_ovr = torch.stack([hr_all[st:en], hi_all[st:en]], dim=-1).to(device)
                    eb = eps_all[st:en].to(device)
                    ab = amask_all[st:en].to(device)

                    out_base = bvar_models[sd].forward_from_fenc(
                        fb, snr_v, alive_rb_mask=ab, h_rb_override=h_ovr, standard_noise_iq=eb, decode_pixels=False, use_ar=False
                    )
                    recs = run_var_ablation_modes(bvar_models[sd], out_base["f_coarse"], out_base["c_r_hat_db"], out_base["alive_frac"])
                    out_swin = sgen_models[sd].forward_ultralow(sb, snr_v, alive_rb_mask=ab, h_rb_override=h_ovr, standard_noise_iq=eb, input_is_stem=True)
                    recs["oracle_swin_genie_perc"] = out_swin["recon"]

                    for a_name, r_img in recs.items():
                        ev = evaluator.evaluate_batch(tgt, r_img, rd)
                        for m in ("psnr_db", "dists", "lpips_alex", "dinov2_cos"):
                            mats[a_name][m][si, st:en] = ev[m]

            cond_out = {"arms": {}, "paired_vs_proposed": {}}
            rng_bs = np.random.default_rng(20261202)
            bs_idx = rng_bs.integers(0, N, size=(5000, N))
            for a in arms:
                cond_out["arms"][a] = {m: float(mats[a][m].mean()) for m in ("psnr_db", "dists", "lpips_alex", "dinov2_cos")}
                if a != "bayesvar_proposed":
                    cond_out["paired_vs_proposed"][a] = {}
                    for m in ("psnr_db", "dists", "lpips_alex", "dinov2_cos"):
                        diff = mats["bayesvar_proposed"][m].mean(axis=0) - mats[a][m].mean(axis=0)
                        lo, hi = np.quantile(diff[bs_idx].mean(axis=1), [0.025, 0.975])
                        cond_out["paired_vs_proposed"][a][m] = {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)]}
            cbr_res[cond_name] = cond_out
            print(
                f"[CBR=1/{cbr_d} {cond_name}] "
                f"Prop DISTS={cond_out['arms']['bayesvar_proposed']['dists']:.4f} DINO={cond_out['arms']['bayesvar_proposed']['dinov2_cos']:.4f} PSNR={cond_out['arms']['bayesvar_proposed']['psnr_db']:.2f} | "
                f"Tau0(FreeVAR) DISTS={cond_out['arms']['bayesvar_free_halluc_tau0']['dists']:.4f} DINO={cond_out['arms']['bayesvar_free_halluc_tau0']['dinov2_cos']:.4f} PSNR={cond_out['arms']['bayesvar_free_halluc_tau0']['psnr_db']:.2f} | "
                f"NearVQ DISTS={cond_out['arms']['bayesvar_nearest_vq_novar']['dists']:.4f} DINO={cond_out['arms']['bayesvar_nearest_vq_novar']['dinov2_cos']:.4f} | "
                f"AR=OFF DISTS={cond_out['arms']['bayesvar_ar_off']['dists']:.4f} DINO={cond_out['arms']['bayesvar_ar_off']['dinov2_cos']:.4f} | "
                f"GenieSwin DISTS={cond_out['arms']['oracle_swin_genie_perc']['dists']:.4f} DINO={cond_out['arms']['oracle_swin_genie_perc']['dinov2_cos']:.4f}",
                flush=True,
            )
        summary["cbrs"][f"1/{cbr_d}"] = cbr_res

    summary["elapsed_sec"] = time.time() - t0
    save_json(OUT_DIR / "dir6b_nomercy_summary.json", summary)
    verify_no_links([OUT_DIR])
    print(f"Saved {OUT_DIR / 'dir6b_nomercy_summary.json'} in {summary['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
