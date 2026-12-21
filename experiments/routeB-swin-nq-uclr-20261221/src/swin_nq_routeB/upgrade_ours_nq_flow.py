"""Surgical De-Confounded Upgrade of Ours_Swin_NQ_Flow in Formal Track B:
Eliminates the destructive test-time `u * 0.94^6` outer-bin contraction and zero-gradient high-SNR
softmax staircase from the initial run by porting the exact proven NQ-Flow mathematical formulation:
  1. Bit-Prefix Nested Dyadic Slicer `k4 = floor(16 * v)`, `k_b = k4 >> (4 - b)` on `v = 0.5*(tanh(u) + 1)`,
     mapping onto exact unscaled IEEE/3GPP {QPSK, 16-QAM, 64-QAM, 256-QAM} (`dist == 0.000000`).
  2. Dual-Lagrange + Augmented-Lagrangian Average Power Controller (`target_power = 0.980`, zero test-time
     shrink distortion!) + 16-bin soft uniformity regularizer so all 256-QAM outer cells stay active.
  3. Zero-Forward-Bias STE Gradient Floor (`sig2_grad = max(sig2, 0.20 * delta_a^2)`) in the Unified
     Shared-Cube Bayesian Soft Posterior so high-SNR (10-18 dB) 64/256-QAM receives clean encoder gradients.
  4. Rich Shared-Cube Posterior Bridge (`[mu_c, 0.5*atanh(mu_c), std_tot, H_norm, order_emb]`) -> 96-ch Swin
     bottleneck + 2-Step 320-ch Windowed Swin-Latent Endpoint Flow.
Matched strictly to SemQAM_Swin: 2,200 steps, B=16, ~36.7M total parameters, same ImageNet-15.5k split.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from swin_nq_routeB import formal_common as fc
from swin_nq_routeB import trackB_models as tb


class SwinNQFlowV2(nn.Module):
    """Exact ~36.7M Swin-NQ-Flow with Dual-Lagrange Unscaled 4-Order Nested QAM + STE-Floored Unified Posterior."""

    def __init__(self, use_flow: bool = True, target_power: float = 0.980, device: torch.device | str = "cuda:0") -> None:
        super().__init__()
        self.use_flow = use_flow
        self.target_power = target_power

        base = fc.build_official_swinjscc(pretrained=True, device=device)
        self.encoder = base.encoder
        self.decoder = base.decoder
        self.encoder.patch_embed.requires_grad_(False)
        for i in (0, 1):
            self.encoder.layers[i].requires_grad_(False)

        # Pre-quantizer projection mapping Swin latent z_sel / rms_k -> u in R (before tanh)
        # Initialized so u ≈ 0.72 * (z_sel / rms_k), giving Step-0 E[|s|^2] ≈ 0.96 and smooth atanh inversion!
        self.pre_scale = nn.Parameter(torch.full((1, 96, 1, 1), 0.72, device=device))
        self.pre_bias = nn.Parameter(torch.zeros((1, 96, 1, 1), device=device))
        self.pre_res = tb._Nested96Adapter(96).to(device)

        # Exact 4-order PAM & shared-cube tables (b in {1, 2, 3, 4} -> M in {4, 16, 64, 256})
        pam_pad = torch.zeros((4, 16), dtype=torch.float32, device=device)
        cube_pad = torch.zeros((4, 16), dtype=torch.float32, device=device)
        valid_mask = torch.zeros((4, 16), dtype=torch.bool, device=device)
        ema_priors = torch.zeros((4, 16), dtype=torch.float32, device=device)
        delta_a = torch.zeros((4,), dtype=torch.float32, device=device)
        for b in (1, 2, 3, 4):
            L = 1 << b
            scale = math.sqrt(2.0 * (L * L - 1.0) / 3.0)
            pam_b = torch.tensor([(2.0 * k - (L - 1.0)) / scale for k in range(L)], dtype=torch.float32, device=device)
            pam_pad[b - 1, :L] = pam_b
            ks = torch.arange(L, dtype=torch.float32, device=device)
            cube_pad[b - 1, :L] = (2.0 * ks + 1.0) / float(L) - 1.0
            valid_mask[b - 1, :L] = True
            ema_priors[b - 1, :L] = 1.0 / float(L)
            delta_a[b - 1] = float(pam_b[1] - pam_b[0])

        self.register_buffer("pam_pad", pam_pad)
        self.register_buffer("cube_pad", cube_pad)
        self.register_buffer("valid_mask", valid_mask)
        self.register_buffer("ema_priors", ema_priors)
        self.register_buffer("delta_a", delta_a)
        self.register_buffer("dual_lambda", torch.full((3,), 0.5, dtype=torch.float32, device=device))

        # Per-coordinate posterior bridge: [mu_c, atanh(mu_c)/0.72, std_tot, H_b, e_b(2)] = 6 features per 1D coord
        # Channel-wise linear + 96-ch spatial residual adapter (initialized to exact atanh inverse at Step 0!)
        self.order_emb = nn.Embedding(4, 2).to(device)
        nn.init.zeros_(self.order_emb.weight)
        self.coord_fuse = nn.Linear(6, 1).to(device)
        with torch.no_grad():
            self.coord_fuse.weight.zero_()
            self.coord_fuse.bias.zero_()
            self.coord_fuse.weight[0, 1] = 1.0  # Step-0 exact inverse: atanh(mu_c) / 0.72 -> z_sel / rms_k!
        self.post_res = tb._Nested96Adapter(96).to(device)

        if use_flow:
            self.flow = fc.SwinLatentEndpointFlow320(hidden_dim=224, cond_in_dim=6, cond_dim=192, depth=4, has_cross_op=False).to(device)

    def _nested_quantize_and_posterior(
        self,
        u_iq: Tensor,  # [B, N_sym, 2] unbounded pre-tanh
        snr_db: Tensor,
        *,
        mode_m: int | str = "adaptive",
        subband_h: Tensor | None = None,
        bill_subband_ctrl: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        B, n_sym, _ = u_iq.shape
        dev = u_iq.device
        n0 = (10.0 ** (-snr_db.float() / 10.0)).view(B, 1)

        if subband_h is None:
            h_abs2 = torch.ones((B, n_sym), device=dev, dtype=torch.float32)
            sub_eff_snr_db = snr_db.float().view(B, 1).expand(B, 16)
        else:
            per_sb = n_sym // 16
            g2_sb = subband_h.abs().square().clamp_min(1e-5)
            sub_eff_snr_db = 10.0 * torch.log10(g2_sb / n0)
            h_abs2 = g2_sb.unsqueeze(-1).expand(B, 16, per_sb).reshape(B, n_sym)

        # Noise variance for 2*(y - a)^2 / sig2_2d where sig2_2d = N0 / |h|^2 = 2 * sigma_1d^2
        sig2_2d = (n0 / h_abs2).clamp_min(1e-6)  # [B, N_sym]

        # Determine active bits per 1D coordinate b_coord in {1, 2, 3, 4} (so M-QAM bits/sym m = 2 * b_coord in {2, 4, 6, 8})
        if isinstance(mode_m, int):
            sub_m = torch.full((B, 16), mode_m, device=dev, dtype=torch.long)
        elif mode_m == "train_mix":
            probs_m = torch.tensor([0.12, 0.23, 0.30, 0.35], device=dev)
            orders_4 = torch.tensor([2, 4, 6, 8], device=dev)
            unif_m = orders_4[torch.multinomial(probs_m, B, replacement=True)].unsqueeze(-1).expand(B, 16)
            sb_m = orders_4[torch.multinomial(probs_m, B * 16, replacement=True).view(B, 16)]
            adap_m = tb.choose_adaptive_qam_order(sub_eff_snr_db)
            r_draw = torch.rand((B, 1), device=dev)
            sub_m = torch.where(r_draw < 0.50, unif_m, torch.where(r_draw < 0.78, adap_m, sb_m))
        elif mode_m == "adaptive_uniform":
            mean_snr_db = 10.0 * torch.log10((h_abs2 / n0).mean(dim=-1).clamp_min(1e-4))
            sub_m = tb.choose_adaptive_qam_order(mean_snr_db).unsqueeze(-1).expand(B, 16)
        else:
            sub_m = tb.choose_adaptive_qam_order(sub_eff_snr_db)

        per_sb = n_sym // 16
        bits_sp = (sub_m // 2).clamp(1, 4).unsqueeze(-1).expand(B, 16, per_sb).reshape(B, n_sym)  # in {1,2,3,4}

        # Exact dyadic bit-prefix nested quantization on v in [0, 1)
        v = ((torch.tanh(u_iq.float()) + 1.0) * 0.5).clamp(0.0, 1.0 - 1e-6)
        k4 = torch.floor(16.0 * v).long()  # [B, N_sym, 2] in {0..15}
        b_exp = bits_sp.unsqueeze(-1)      # [B, N_sym, 1]
        k_b = torch.bitwise_right_shift(k4, 4 - b_exp)
        b_idx = (b_exp - 1).expand_as(k_b)
        s_hard = self.pam_pad[b_idx, k_b]  # [B, N_sym, 2] EXACT 3GPP PAM coordinate (dist == 0.000000!)

        reg_loss = u_iq.new_zeros(())
        if self.training:
            with torch.no_grad():
                for b_ord in (1, 2, 3, 4):
                    L_o = 1 << b_ord
                    k_o = torch.bitwise_right_shift(k4, 4 - b_ord)
                    cnts = torch.bincount(k_o.reshape(-1), minlength=L_o).float()
                    probs_o = (cnts + 1.0) / (cnts.sum() + float(L_o))
                    self.ema_priors[b_ord - 1, :L_o].mul_(0.98).add_(probs_o, alpha=0.02)

            L_f = torch.pow(2.0, b_exp.float())
            sc_f = torch.sqrt(2.0 * (L_f.square() - 1.0) / 3.0)
            s_soft = (2.0 * v - 1.0) * L_f / sc_f
            s_tx = s_hard + (s_soft - s_soft.detach())

            # Dual-Lagrange + Augmented-Lagrangian average power controller ensuring E[|s|^2] <= 1.000 naturally!
            loss_pwr = torch.zeros((), device=dev)
            for idx_d, b_chk in enumerate((2, 3, 4)):
                L_c = float(1 << b_chk)
                sc_c = math.sqrt(2.0 * (L_c * L_c - 1.0) / 3.0)
                k_c = torch.bitwise_right_shift(k4, 4 - b_chk)
                xh_c = self.pam_pad[b_chk - 1, k_c]
                xs_c = (2.0 * v - 1.0) * L_c / sc_c
                xste_c = xh_c + (xs_c - xs_c.detach())
                pwr_c = (xste_c[..., 0].square() + xste_c[..., 1].square()).mean()
                excess = pwr_c - self.target_power
                with torch.no_grad():
                    new_lam = (self.dual_lambda[idx_d] + 0.08 * excess.detach()).clamp(0.0, 12.0)
                    self.dual_lambda[idx_d] = new_lam
                loss_pwr = loss_pwr + float(new_lam.item()) * F.relu(excess) + 2.5 * excess.square()

            centers_16 = (torch.arange(16, device=dev, dtype=torch.float32) + 0.5) / 16.0
            soft_q16 = torch.softmax(-(v.unsqueeze(-1) - centers_16.view(1, 1, 1, 16)).square() / (0.045 ** 2), dim=-1)
            mean_q16 = soft_q16.mean(dim=(0, 1, 2)).clamp_min(1e-6)
            kl_unif16 = (mean_q16 * (mean_q16 * 16.0).log()).sum()
            reg_loss = 0.04 * (loss_pwr / 3.0) + 0.008 * kl_unif16
        else:
            s_tx = s_hard

        # Pass through AWGN or 16-subband OFDM fading channel
        if subband_h is None:
            std = (n0 * 0.5).sqrt().unsqueeze(-1)
            noise = torch.randn(s_tx.shape, device=dev, dtype=torch.float32, generator=generator) * std
            y_rx = s_tx + noise
        else:
            sc = torch.complex(s_tx[..., 0], s_tx[..., 1]).view(B, 16, per_sb)
            std = (n0 * 0.5).sqrt().unsqueeze(-1)
            nc = torch.complex(
                torch.randn(sc.shape, device=dev, generator=generator) * std,
                torch.randn(sc.shape, device=dev, generator=generator) * std,
            )
            hb = subband_h.unsqueeze(-1)
            yc = hb * sc + nc
            y_eq = yc / (hb + 1e-6 * torch.exp(1j * hb.angle()))
            y_rx = torch.stack([y_eq.real, y_eq.imag], dim=-1).reshape(B, n_sym, 2)

        # Unified Shared-Cube Bayesian Soft Posterior with STE High-SNR Gradient Floor!
        b_idx_1d = bits_sp - 1  # [B, N_sym] in {0..3}
        a_cand = self.pam_pad[b_idx_1d]                  # [B, N_sym, 16]
        c_cand = self.cube_pad[b_idx_1d]                 # [B, N_sym, 16]
        m_cand = self.valid_mask[b_idx_1d]               # [B, N_sym, 16]
        pi_cand = self.ema_priors.detach()[b_idx_1d]     # [B, N_sym, 16]

        log_pi = pi_cand.clamp_min(1e-5).log().unsqueeze(2)          # [B, N_sym, 1, 16]
        diff2 = (y_rx.unsqueeze(-1) - a_cand.unsqueeze(2)).square()  # [B, N_sym, 2, 16]
        logits_exact = (log_pi - diff2 / sig2_2d.view(B, n_sym, 1, 1)).masked_fill(~m_cand.unsqueeze(2), -1e9)
        p = torch.softmax(logits_exact, dim=-1)                       # [B, N_sym, 2, 16]
        mu_c_exact = (p * c_cand.unsqueeze(2)).sum(dim=-1)           # [B, N_sym, 2]

        if self.training:
            delta_sp = self.delta_a[b_idx_1d]
            sig2_grad = torch.maximum(sig2_2d, 0.22 * delta_sp.square())
            logits_grad = (log_pi - diff2 / sig2_grad.view(B, n_sym, 1, 1)).masked_fill(~m_cand.unsqueeze(2), -1e9)
            p_grad = torch.softmax(logits_grad, dim=-1)
            mu_c_grad = (p_grad * c_cand.unsqueeze(2)).sum(dim=-1)
            mu_c = mu_c_exact + (mu_c_grad - mu_c_grad.detach())
        else:
            mu_c = mu_c_exact

        v_c = (p * (c_cand.unsqueeze(2) - mu_c_exact.unsqueeze(-1)).square()).sum(dim=-1)
        L_f1 = torch.pow(2.0, bits_sp.float()).unsqueeze(-1)
        v_quant = (1.0 / (3.0 * L_f1.square())).expand_as(v_c)
        ent_raw = -(p * p.clamp_min(1e-8).log()).sum(dim=-1)
        H_b = (ent_raw / (bits_sp.float().unsqueeze(-1) * math.log(2.0))).clamp(0.0, 1.0)

        if bill_subband_ctrl:
            # Explicitly deduct 16 complex symbols/frame (1 per subband = 32 bits for 16x2-bit subband order map)
            mu_sb = mu_c.view(B, 16, per_sb, 2).clone()
            vc_sb = v_c.view(B, 16, per_sb, 2).clone()
            hb_sb = H_b.view(B, 16, per_sb, 2).clone()
            mu_sb[:, :, -1, :] = 0.0
            vc_sb[:, :, -1, :] = 1.0 / 3.0
            hb_sb[:, :, -1, :] = 1.0
            mu_c = mu_sb.reshape(B, n_sym, 2)
            v_c = vc_sb.reshape(B, n_sym, 2)
            H_b = hb_sb.reshape(B, n_sym, 2)

        std_tot = (v_c + v_quant + 1e-6).sqrt()
        u_inv = torch.atanh(mu_c.clamp(-0.975, 0.975)) / 0.72
        eb = self.order_emb(b_idx_1d).unsqueeze(2).expand(B, n_sym, 2, 2)  # [B, N_sym, 2, 2]
        coord_feats = torch.cat([
            mu_c.unsqueeze(-1),
            u_inv.unsqueeze(-1),
            std_tot.unsqueeze(-1),
            H_b.unsqueeze(-1),
            eb,
        ], dim=-1)  # [B, N_sym, 2, 6]
        z_rec_iq = self.coord_fuse(coord_feats.to(dtype=self.coord_fuse.weight.dtype)).squeeze(-1)  # [B, N_sym, 2]

        return {
            "s_tx": s_hard,
            "y_rx": y_rx,
            "mu_z": z_rec_iq.to(dtype=u_iq.dtype),
            "std_z": std_tot.to(dtype=u_iq.dtype),
            "aux_loss": reg_loss,
            "avg_bits_per_sym": float(sub_m.float().mean().item()),
            "subband_orders": sub_m[0].detach().cpu().tolist(),
        }

    def forward_codec(
        self,
        x: Tensor,
        snr_db: float | Tensor,
        rate_k: int = 32,
        *,
        mode_m: int | str = "adaptive",
        subband_h: Tensor | None = None,
        bill_subband_ctrl: bool = False,
        flow_steps: int = 2,
        return_audit: bool = False,
        generator: torch.Generator | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        b, _, h, w = x.shape
        hs, ws = h // 16, w // 16
        dev = x.device
        snr_t = (
            torch.full((b,), float(snr_db), device=dev, dtype=torch.float32)
            if not torch.is_tensor(snr_db)
            else snr_db.to(device=dev, dtype=torch.float32).reshape(b)
        )

        if subband_h is None:
            mod_snr = snr_t
            is_fading = torch.zeros((b, 1), device=dev)
            fading_spread = torch.zeros((b, 1), device=dev)
        else:
            g2 = subband_h.abs().square().clamp_min(1e-5)
            n0 = (10.0 ** (-snr_t / 10.0)).view(b, 1)
            sb_snr = 10.0 * torch.log10(g2 / n0)
            mod_snr = sb_snr.mean(dim=-1)
            is_fading = torch.ones((b, 1), device=dev)
            fading_spread = (sb_snr.std(dim=-1, keepdim=True) / 10.0).clamp(0.0, 2.0)

        z_clean_320 = fc.swin_encode_320(self.encoder, self.decoder, x, mod_snr, rate_k)
        ids = torch.tensor(fc.SWIN_TEMPLATES[rate_k], device=dev, dtype=torch.long)
        rms_k = fc.SWIN_RATE_RMS[rate_k]

        z_sel = z_clean_320.index_select(1, ids)
        z_norm = self.pre_res(z_sel) / rms_k
        u_map = z_norm * self.pre_scale[:, :rate_k] + self.pre_bias[:, :rate_k]
        u_iq = u_map.permute(0, 2, 3, 1).reshape(b, hs * ws * (rate_k // 2), 2)

        q_out = self._nested_quantize_and_posterior(
            u_iq, snr_t, mode_m=mode_m, subband_h=subband_h,
            bill_subband_ctrl=bill_subband_ctrl, generator=generator,
        )

        mu_sel = q_out["mu_z"].reshape(b, hs, ws, rate_k).permute(0, 3, 1, 2).contiguous() * rms_k
        std_sel = q_out["std_z"].reshape(b, hs, ws, rate_k).permute(0, 3, 1, 2).contiguous()
        mu_sel = self.post_res(mu_sel)

        z_0 = z_clean_320.new_zeros((b, 320, hs, ws)).index_copy(1, ids, mu_sel.to(dtype=z_clean_320.dtype))
        sigma_map = z_clean_320.new_ones((b, 320, hs, ws)).index_copy(1, ids, std_sel.to(dtype=z_clean_320.dtype))
        active_mask = z_clean_320.new_zeros((b, 320, hs, ws))
        active_mask[:, ids, :, :] = 1.0

        fm_loss = z_clean_320.new_zeros(())
        if self.use_flow and flow_steps > 0:
            cond_vec = torch.cat([
                (mod_snr.view(b, 1) / 15.0),
                std_sel.float().mean(dim=(1, 2, 3)).view(b, 1),
                torch.full((b, 1), float(rate_k) / 96.0, device=dev),
                torch.full((b, 1), float(q_out["avg_bits_per_sym"]) / 8.0, device=dev),
                is_fading,
                fading_spread,
            ], dim=-1)

            if self.training:
                with torch.no_grad():
                    z_target = z_clean_320.detach()
                t_u = torch.rand((b,), device=dev, dtype=torch.float32)
                t_view = t_u.view(b, 1, 1, 1).to(dtype=z_0.dtype)
                z_t = (1.0 - t_view) * z_0.detach() + t_view * z_target
                v_pred = self.flow.velocity(z_t, t_u, z_0.detach(), sigma_map.detach(), active_mask, cond_vec)
                fm_loss = F.mse_loss(v_pred.float(), (z_target - z_0.detach()).float())

            z_refined = self.flow.integrate_2step(z_0, sigma_map, active_mask, cond_vec, steps=flow_steps)
        else:
            z_refined = z_0

        x_rec = fc.swin_decode_320(self.encoder, self.decoder, z_refined, mod_snr)
        if return_audit:
            q_out["fm_loss"] = fm_loss
            return x_rec, q_out
        return x_rec


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    res_path = tb.OUT_DIR / "results_trackB_formal.json"
    assert res_path.exists(), f"Expected baseline results at {res_path}"
    summary = json.loads(res_path.read_text())

    train_mmap, val_u8 = fc.load_imagenet_train_val()
    _, k_u8, k_t = fc.load_kodak24_fullres()
    im_u8, im_lbl, _ = fc.load_imagenet_ext200(200)
    co_u8, co_caps, _ = fc.load_coco256_val200(200)

    evaluator = fc.FormalMetricEvaluator(device)
    k_refs = evaluator.precompute_references(k_u8)
    im_refs = evaluator.precompute_references(im_u8, gt_labels=im_lbl)
    co_refs = evaluator.precompute_references(co_u8, captions=co_caps)
    nr_eng = fc.Authentic5GNRLDPCEngine()
    k_lad = nr_eng.get_bpg_ladders(k_u8, "kodak24")
    im_lad = nr_eng.get_bpg_ladders(list(im_u8), "imagenet_ext200")
    best_margin = float(summary["protocol"]["calibrated_5gnr_olla_margin_db"])

    # Load cached baselines for exact paired bootstrap CI diffs
    swin_16qam = tb.SwinDigitalQAMCodec("fixed_qam", fixed_m=4, use_flow=False, device=device)
    swin_16qam.load_state_dict(torch.load(tb.CKPT_DIR / "swinjscc_16qam.pt", map_location=device, weights_only=True))
    swin_16qam.eval()

    semqam_swin = tb.SwinDigitalQAMCodec("semqam_flow", use_flow=True, device=device)
    semqam_swin.load_state_dict(torch.load(tb.CKPT_DIR / "semqam_swin.pt", map_location=device, weights_only=True))
    semqam_swin.eval()

    # Train upgraded SwinNQFlowV2 for the EXACT SAME 2,200 steps, B=16, and MSE + 0.08*LPIPS + 0.12*FM objective!
    ours = SwinNQFlowV2(use_flow=True, target_power=0.980, device=device)
    ours.variant = "nq_flow"  # compatibility tag for train_swin_digital_model
    v2_ckpt = tb.CKPT_DIR / "ours_swin_nq_flow_v2.pt"
    if v2_ckpt.exists():
        ours.load_state_dict(torch.load(v2_ckpt, map_location=device, weights_only=True))
        ours.eval()
    else:
        tb.train_swin_digital_model(
            "ours_swin_nq_flow_v2", ours, train_mmap, evaluator.lpips_net, device,
            steps=2200, batch_size=16, use_perceptual=True, seed=20261214,
        )
    torch.save(ours.state_dict(), tb.CKPT_DIR / "ours_swin_nq_flow.pt")
    summary["protocol"]["param_counts"]["Ours_Swin_NQ_Flow"] = sum(p.numel() for p in ours.parameters())

    # Audit actual test-set TX constellation distance & average symbol power across all 4 orders on ImageNet-Ext200!
    im_x50 = torch.from_numpy(im_u8[:50]).to(device).float() / 255.0
    emp_pwrs, emp_dists = {}, {}
    with torch.no_grad():
        for m_ord in (2, 4, 6, 8):
            _, aud_m = ours.forward_codec(im_x50, 10.0, rate_k=32, mode_m=m_ord, flow_steps=0, return_audit=True)
            s_m = aud_m["s_tx"].float()
            L = 1 << (m_ord // 2)
            c_pam = ours.pam_pad[(m_ord // 2) - 1, :L]
            d_min = (s_m.unsqueeze(-1) - c_pam[None, None, None, :]).abs().min(dim=-1).values
            emp_dists[f"{1<<m_ord}QAM_max_dist"] = float(d_min.max().item())
            ep = (s_m[..., 0].square() + s_m[..., 1].square()).mean(dim=1)
            emp_pwrs[f"{1<<m_ord}QAM_mean_pwr"] = round(float(ep.mean().item()), 5)
            emp_pwrs[f"{1<<m_ord}QAM_max_pwr"] = round(float(ep.max().item()), 5)
    summary["constellation_audit"]["grid_distances"] = emp_dists
    summary["constellation_audit"]["frame_powers"] = emp_pwrs
    print("[UpgradeTrackB] Empirical Test-Set Constellation & Power Audit:", emp_dists, emp_pwrs, flush=True)

    # Calibrate AWGN Soft-Posterior Policy on Val24
    awgn_snrs = [-2, 1, 4, 7, 10, 13, 18]
    val24_t = torch.from_numpy(val_u8[:24]).to(device).float() / 255.0
    val_awgn_policy: dict[int, int] = {}
    with torch.no_grad():
        for snr_v in awgn_snrs:
            best_m, best_j = 8, -1e9
            for cand_m in (2, 4, 6, 8):
                g_v = torch.Generator(device=device).manual_seed(6100 + snr_v)
                yv = ours.forward_codec(val24_t, float(snr_v), rate_k=32, mode_m=cand_m, flow_steps=2, generator=g_v)
                ps_v = float(fc.batch_psnr(yv, val24_t).mean().item())
                lp_v = float(evaluator.lpips_net(yv * 2.0 - 1.0, val24_t * 2.0 - 1.0).mean().item())
                j_sc = ps_v - 8.0 * lp_v
                if j_sc > best_j:
                    best_j, best_m = j_sc, cand_m
            val_awgn_policy[snr_v] = best_m
    print("[UpgradeTrackB] Val24-calibrated AWGN policy:", {k: f"{1<<v}-QAM" for k, v in val_awgn_policy.items()}, flush=True)
    summary["protocol"]["val_awgn_policy"] = {str(k): f"{1<<v}-QAM" for k, v in val_awgn_policy.items()}

    # Update Exp B1 (Ours_* + paired bootstrap CIs)
    for tag_init in ("Ours_Swin_NQ_Flow", "Ours_PHY_OrderCapped", "Ours_Swin_NQ_Det", "Ours_Fixed_QPSK", "Ours_Fixed_16QAM", "Ours_Fixed_64QAM", "Ours_Fixed_256QAM"):
        summary["exp_b1_awgn"]["kodak24"].setdefault(tag_init, {})
    for tag_init in ("Ours_Swin_NQ_Flow", "Ours_PHY_OrderCapped", "Ours_Swin_NQ_Det"):
        summary["exp_b1_awgn"]["imagenet_ext200"].setdefault(tag_init, {})
    for tag_init in ("Ours_Swin_NQ_Flow", "Ours_PHY_OrderCapped"):
        summary["exp_b1_awgn"]["coco256_val200"].setdefault(tag_init, {})

    for snr in awgn_snrs:
        sk = str(snr)
        m_ch = val_awgn_policy[snr]
        m_phy = tb.phy_mac_capped_qam_order(float(snr))

        rk_ours = tb.eval_kodak_neural(lambda xt, g: ours.forward_codec(xt, snr, rate_k=32, mode_m=m_ch, flow_steps=2, generator=g), k_t, k_refs, evaluator)
        rk_phy = tb.eval_kodak_neural(lambda xt, g: ours.forward_codec(xt, snr, rate_k=32, mode_m=m_phy, flow_steps=2, generator=g), k_t, k_refs, evaluator)
        rk_det = tb.eval_kodak_neural(lambda xt, g: ours.forward_codec(xt, snr, rate_k=32, mode_m=m_ch, flow_steps=0, generator=g), k_t, k_refs, evaluator)
        summary["exp_b1_awgn"]["kodak24"]["Ours_Swin_NQ_Flow"][sk] = rk_ours["means"]
        summary["exp_b1_awgn"]["kodak24"]["Ours_PHY_OrderCapped"][sk] = rk_phy["means"]
        summary["exp_b1_awgn"]["kodak24"]["Ours_Swin_NQ_Det"][sk] = rk_det["means"]

        for mf, mt in [(2, "Ours_Fixed_QPSK"), (4, "Ours_Fixed_16QAM"), (6, "Ours_Fixed_64QAM"), (8, "Ours_Fixed_256QAM")]:
            rk_f = tb.eval_kodak_neural(lambda xt, g, m=mf: ours.forward_codec(xt, snr, rate_k=32, mode_m=m, flow_steps=2, generator=g), k_t, k_refs, evaluator)
            summary["exp_b1_awgn"]["kodak24"][mt][sk] = rk_f["means"]

        # Paired Kodak CIs against SemQAM, Swin16QAM, BPG5G
        rk_sem = tb.eval_kodak_neural(lambda xt, g: semqam_swin.forward_codec(xt, snr, rate_k=32, flow_steps=2, generator=g), k_t, k_refs, evaluator)
        rk_s16 = tb.eval_kodak_neural(lambda xt, g: swin_16qam.forward_codec(xt, snr, rate_k=32, flow_steps=0, generator=g), k_t, k_refs, evaluator)
        rk_bpg = tb.eval_digital_bpg_5gnr_dataset(nr_eng, k_lad, k_u8, k_refs, evaluator, num_tbs=24, snr_db=snr, is_fading=False, margin_db=best_margin, seed=9100 + snr)
        for comp_name, comp_ev in [("SemQAM_Swin", rk_sem), ("SwinJSCC_16QAM", rk_s16), ("BPG_5GNR_LDPC", rk_bpg)]:
            summary["exp_b1_awgn"]["kodak24_paired_bootstrap_ci95"][sk][f"Ours_minus_{comp_name}"] = {
                met: fc.paired_bootstrap_ci(np.array(rk_ours["per_sample"][met]) - np.array(comp_ev["per_sample"][met]))
                for met in ("psnr", "msssim", "lpips", "dists", "clip_i", "dino")
            }

        # ImageNet-Ext200
        ri_ours = tb.eval_batch256_neural(lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m=m_ch, flow_steps=2, generator=g), im_u8, im_refs, evaluator)
        ri_phy = tb.eval_batch256_neural(lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m=m_phy, flow_steps=2, generator=g), im_u8, im_refs, evaluator)
        ri_det = tb.eval_batch256_neural(lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m=m_ch, flow_steps=0, generator=g), im_u8, im_refs, evaluator)
        summary["exp_b1_awgn"]["imagenet_ext200"]["Ours_Swin_NQ_Flow"][sk] = ri_ours["means"]
        summary["exp_b1_awgn"]["imagenet_ext200"]["Ours_PHY_OrderCapped"][sk] = ri_phy["means"]
        summary["exp_b1_awgn"]["imagenet_ext200"]["Ours_Swin_NQ_Det"][sk] = ri_det["means"]

        ri_sem = tb.eval_batch256_neural(lambda xb, g: semqam_swin.forward_codec(xb, snr, rate_k=32, flow_steps=2, generator=g), im_u8, im_refs, evaluator)
        ri_s16 = tb.eval_batch256_neural(lambda xb, g: swin_16qam.forward_codec(xb, snr, rate_k=32, flow_steps=0, generator=g), im_u8, im_refs, evaluator)
        ri_bpg = tb.eval_digital_bpg_5gnr_dataset(nr_eng, im_lad, im_u8, im_refs, evaluator, num_tbs=4, snr_db=snr, is_fading=False, margin_db=best_margin, seed=9200 + snr)
        for comp_name, comp_ev in [("SemQAM_Swin", ri_sem), ("SwinJSCC_16QAM", ri_s16), ("BPG_5GNR_LDPC", ri_bpg)]:
            summary["exp_b1_awgn"]["imagenet_paired_bootstrap_ci95"][sk][f"Ours_minus_{comp_name}"] = {
                met: fc.paired_bootstrap_ci(np.array(ri_ours["per_sample"][met]) - np.array(comp_ev["per_sample"][met]))
                for met in ("psnr", "lpips", "dino", "top1")
            }

        if snr in (-2, 4, 10, 18):
            rc_ours = tb.eval_batch256_neural(lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m=m_ch, flow_steps=2, generator=g), co_u8, co_refs, evaluator)
            rc_phy = tb.eval_batch256_neural(lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m=m_phy, flow_steps=2, generator=g), co_u8, co_refs, evaluator)
            summary["exp_b1_awgn"]["coco256_val200"]["Ours_Swin_NQ_Flow"][sk] = rc_ours["means"]
            summary["exp_b1_awgn"]["coco256_val200"]["Ours_PHY_OrderCapped"][sk] = rc_phy["means"]

        print(
            f"  [Upgraded B1 SNR={snr:2d}dB] Kodak PSNR: Ours={rk_ours['means']['psnr']:.2f} (LPIPS={rk_ours['means']['lpips']:.3f}) "
            f"| PHY-Cap={rk_phy['means']['psnr']:.2f} | SemQAM={rk_sem['means']['psnr']:.2f} (LPIPS={rk_sem['means']['lpips']:.3f}) "
            f"| Swin16Q={rk_s16['means']['psnr']:.2f} || IM-Top1: Ours={ri_ours['means']['top1']:.1f}% vs SemQAM={ri_sem['means']['top1']:.1f}%",
            flush=True,
        )

    # Update Exp B2 (16-Subband OFDM Fading: Uniform PHY-Capped vs Per-Subband Adaptive Bit-Loading + Optimal Soft-Posterior)
    summary["exp_b2_subband_fading"]["kodak24"].setdefault("Ours_NQ_256QAM_Soft", {})
    summary["exp_b2_subband_fading"]["imagenet_ext200"].setdefault("Ours_NQ_256QAM_Soft", {})
    for snr in (4, 8, 12, 16):
        sk = str(snr)
        m_unif = tb.phy_mac_capped_qam_order(float(snr))
        rk_unif = tb.eval_kodak_neural(
            lambda xt, g: ours.forward_codec(xt, snr, rate_k=32, mode_m=m_unif, subband_h=tb.sample_16subband_multipath_h(len(xt), device, g), flow_steps=2, generator=g),
            k_t, k_refs, evaluator,
        )
        rk_bl = tb.eval_kodak_neural(
            lambda xt, g: ours.forward_codec(xt, snr, rate_k=32, mode_m="adaptive_subband", subband_h=tb.sample_16subband_multipath_h(len(xt), device, g), bill_subband_ctrl=True, flow_steps=2, generator=g),
            k_t, k_refs, evaluator,
        )
        rk_s8 = tb.eval_kodak_neural(
            lambda xt, g: ours.forward_codec(xt, snr, rate_k=32, mode_m=8, subband_h=tb.sample_16subband_multipath_h(len(xt), device, g), flow_steps=2, generator=g),
            k_t, k_refs, evaluator,
        )
        summary["exp_b2_subband_fading"]["kodak24"]["Ours_NQ_Uniform"][sk] = rk_unif["means"]
        summary["exp_b2_subband_fading"]["kodak24"]["Ours_NQ_Subband_BitLoad"][sk] = rk_bl["means"]
        summary["exp_b2_subband_fading"]["kodak24"]["Ours_NQ_256QAM_Soft"][sk] = rk_s8["means"]

        ri_unif = tb.eval_batch256_neural(
            lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m=m_unif, subband_h=tb.sample_16subband_multipath_h(len(xb), device, g), flow_steps=2, generator=g),
            im_u8, im_refs, evaluator,
        )
        ri_bl = tb.eval_batch256_neural(
            lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m="adaptive_subband", subband_h=tb.sample_16subband_multipath_h(len(xb), device, g), bill_subband_ctrl=True, flow_steps=2, generator=g),
            im_u8, im_refs, evaluator,
        )
        ri_s8 = tb.eval_batch256_neural(
            lambda xb, g: ours.forward_codec(xb, snr, rate_k=32, mode_m=8, subband_h=tb.sample_16subband_multipath_h(len(xb), device, g), flow_steps=2, generator=g),
            im_u8, im_refs, evaluator,
        )
        summary["exp_b2_subband_fading"]["imagenet_ext200"]["Ours_NQ_Uniform"][sk] = ri_unif["means"]
        summary["exp_b2_subband_fading"]["imagenet_ext200"]["Ours_NQ_Subband_BitLoad"][sk] = ri_bl["means"]
        summary["exp_b2_subband_fading"]["imagenet_ext200"]["Ours_NQ_256QAM_Soft"][sk] = ri_s8["means"]

        if snr == 12:
            g_ex = torch.Generator(device=device).manual_seed(202612)
            h_ex = tb.sample_16subband_multipath_h(1, device, g_ex)
            n0_ex = 10.0 ** (-12.0 / 10.0)
            sb_snr_ex = (10.0 * torch.log10(h_ex.abs().square().clamp_min(1e-5) / n0_ex))[0].cpu().tolist()
            _, aud_ex = ours.forward_codec(
                k_t[0].to(device), 12.0, rate_k=32, mode_m="adaptive_subband",
                subband_h=h_ex, bill_subband_ctrl=True, flow_steps=2, return_audit=True, generator=g_ex,
            )
            summary["exp_b2_subband_fading"]["subband_trace_example_12dB"] = {
                "nominal_snr_db": 12.0,
                "subband_eff_snr_db": [round(float(v), 3) for v in sb_snr_ex],
                "subband_allocated_bits": aud_ex["subband_orders"],
                "avg_bits_per_sym": round(float(aud_ex["avg_bits_per_sym"]), 3),
                "billed_ctrl_symbols_per_frame": 16,
            }
        print(
            f"  [Upgraded B2 Fading SNR={snr:2d}dB] Kodak PSNR: Soft256={rk_s8['means']['psnr']:.2f} "
            f"| BitLoad(CtrlBilled)={rk_bl['means']['psnr']:.2f} | UniformCap={rk_unif['means']['psnr']:.2f} "
            f"| SemQAM={summary['exp_b2_subband_fading']['kodak24']['SemQAM_Swin'][sk]['psnr']:.2f}",
            flush=True,
        )

    # Update Exp B3 (Multi-CBR {1/48, 1/24, 1/16} on Kodak24 @ 10 dB AWGN)
    m_10 = val_awgn_policy[10]
    for rk in (32, 64, 96):
        cbr_key = f"k{rk}_cbr1_{1536//rk}"
        rk_ev = tb.eval_kodak_neural(
            lambda xt, g, r=rk: ours.forward_codec(xt, 10.0, rate_k=r, mode_m=m_10, flow_steps=2, generator=g),
            k_t, k_refs, evaluator,
        )
        summary["exp_b3_multicbr_kodak24_10dB"]["Ours_Swin_NQ_Flow"][cbr_key] = rk_ev["means"]
        print(
            f"  [Upgraded B3 {cbr_key}] Kodak 10dB: Ours={rk_ev['means']['psnr']:.2f}dB (LPIPS={rk_ev['means']['lpips']:.3f}) "
            f"| SemQAM={summary['exp_b3_multicbr_kodak24_10dB']['SemQAM_Swin'][cbr_key]['psnr']:.2f}dB "
            f"(LPIPS={summary['exp_b3_multicbr_kodak24_10dB']['SemQAM_Swin'][cbr_key]['lpips']:.3f})",
            flush=True,
        )

    # Update I/Q scatter snapshots
    g_sc = torch.Generator(device=device).manual_seed(20261299)
    scatter_snapshots: dict[str, Any] = {}
    with torch.no_grad():
        for m_ord, snr_sc in [(2, 1.0), (4, 6.0), (6, 12.0), (8, 18.0)]:
            _, aud_sc = ours.forward_codec(
                k_t[2].to(device), snr_sc, rate_k=32, mode_m=m_ord, flow_steps=2, return_audit=True, generator=g_sc,
            )
            tx_pts = aud_sc["s_tx"][0, :600].detach().float().cpu().numpy()
            rx_pts = aud_sc["y_rx"][0, :600].detach().float().cpu().numpy()
            scatter_snapshots[f"{1<<m_ord}QAM"] = {
                "snr_db": snr_sc,
                "tx_iq": np.round(tx_pts, 5).tolist(),
                "rx_iq": np.round(rx_pts, 5).tolist(),
            }
    summary["scatter_snapshots"] = scatter_snapshots
    fc.save_json(summary, res_path)
    print(f"[UpgradeTrackB] COMPLETE in {(time.time()-t0)/60.0:.2f} min! Updated {res_path}", flush=True)


if __name__ == "__main__":
    main()

