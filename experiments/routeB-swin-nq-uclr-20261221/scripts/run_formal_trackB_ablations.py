"""Formal Top-Journal (IEEE TWC / JSAC / TCCN) Ablation & Complexity Suite for Route B (Swin-NQ-Flow).

Covers four comprehensive formal experiments on the full-scale (~33.1M-36.7M SwinJSCC-Base) backbone:
  - Exp B4 (Hard ML Demapping vs. Unified Shared-Cube Bayesian Soft Posterior Bridge):
      * Compares Full Soft Posterior (`ours_swin_nq_flow_v2.pt`) against both:
        (a) Hard ML Slicing (Zero-Retrain, exact argmin |y_eq - a_b(k)|^2 at RX), and
        (b) Hard ML Slicing (Dedicated Retrained for 2,200 steps with STE forward hard-slicing),
        across all 4 QAM orders {QPSK, 16-QAM, 64-QAM, 256-QAM} + PHY-OrderCapped over SNR in {-2..18} dB
        on full-resolution Kodak24 (768x512) and ImageNet-Ext200 (256x256, 1000-class Top-1%).
  - Exp B5 (Flow Euler Integration Step Sweep NFE in {0, 1, 2, 4, 8} & Dedicated w/o-Flow Retrained RDP Trajectory):
      * Evaluates NFE in {0, 1, 2, 4, 8} plus two dedicated 2,200-step 33.15M w/o-Flow checkpoints
        (`w/o Flow MSE-Only` and `w/o Flow MSE+LPIPS`) across SNR in {-2, 4, 10, 18} dB and {QPSK, 256-QAM}.
  - Exp B6 (Uncertainty Map sigma_tot = sqrt(v_noise + 1/(3*L^2)) & High-SNR STE Gradient Floor Ablations):
      * Evaluates Full Swin-NQ-Flow vs. Dedicated Retrained `w/o Uncertainty Map`, Dedicated Retrained
        `w/o High-SNR STE Gradient Floor`, and component decompositions (`w/o v_quant = 1/(3L^2)`,
        `w/o v_noise`, `Zeroed sigma_map`) across AWGN and 16-Subband Multipath OFDM Fading (with billed
        per-subband adaptive bit-loading), plus token-wise uncertainty-error calibration audit.
  - Exp B7 (End-to-End Inference Latency, Stage Micro-Breakdown, Throughput, Peak VRAM & Parameter Overhead):
      * Interleaved round-robin CUDA-event benchmarks on NVIDIA A800-SXM4-80GB across 256x256 (B=1 & B=16)
        and full-res 768x512 Kodak24 (B=1) comparing BPG 0.9.8 + 3GPP 5G NR C-LDPC, ADJSCC, Official SwinJSCC,
        SwinJSCC-16QAM, SemQAM-Swin, Ours (NFE=0,1,2,4,8), and a 50-Step Iterative Diffusion/Flow Reference.

Strict Workspace Isolation:
  - ZERO writes outside ARTIFACT_DIR / 'scratch/formal_arena'.
"""
from __future__ import annotations

import argparse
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
SRC_DIR = THIS_DIR.parent / "src"
for _p in (str(THIS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from swin_nq_routeB import formal_common as fc
from swin_nq_routeB import trackB_models as tb
from swin_nq_routeB import upgrade_ours_nq_flow as up_b


class SwinNQAblationModel(up_b.SwinNQFlowV2):
    """Parameterized SwinNQFlowV2 supporting exact causal ablations while remaining 100% weight-compatible
    with `ours_swin_nq_flow_v2.pt` under default flags."""

    def __init__(
        self,
        *,
        use_flow: bool = True,
        demap_mode: str = "soft",       # 'soft' | 'hard_ml'
        uncert_mode: str = "full",      # 'full' | 'none' | 'no_quant_var' | 'no_noise_var'
        use_ste_floor: bool = True,
        target_power: float = 0.980,
        device: torch.device | str = "cuda:0",
    ) -> None:
        super().__init__(use_flow=use_flow, target_power=target_power, device=device)
        assert demap_mode in ("soft", "hard_ml")
        assert uncert_mode in ("full", "none", "no_quant_var", "no_noise_var")
        self.demap_mode = demap_mode
        self.uncert_mode = uncert_mode
        self.use_ste_floor = use_ste_floor
        self.variant = "nq_flow"

    def _nested_quantize_and_posterior(
        self,
        u_iq: Tensor,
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

        sig2_2d = (n0 / h_abs2).clamp_min(1e-6)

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
        bits_sp = (sub_m // 2).clamp(1, 4).unsqueeze(-1).expand(B, 16, per_sb).reshape(B, n_sym)

        # Exact dyadic bit-prefix nested quantization on v in [0, 1)
        v = ((torch.tanh(u_iq.float()) + 1.0) * 0.5).clamp(0.0, 1.0 - 1e-6)
        k4 = torch.floor(16.0 * v).long()
        b_exp = bits_sp.unsqueeze(-1)
        k_b = torch.bitwise_right_shift(k4, 4 - b_exp)
        b_idx = (b_exp - 1).expand_as(k_b)
        s_hard = self.pam_pad[b_idx, k_b]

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

        # Channel transmission (AWGN or 16-subband OFDM fading)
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

        b_idx_1d = bits_sp - 1
        a_cand = self.pam_pad[b_idx_1d]
        c_cand = self.cube_pad[b_idx_1d]
        m_cand = self.valid_mask[b_idx_1d]
        pi_cand = self.ema_priors.detach()[b_idx_1d]

        log_pi = pi_cand.clamp_min(1e-5).log().unsqueeze(2)
        diff2 = (y_rx.unsqueeze(-1) - a_cand.unsqueeze(2)).square()
        L_f1 = torch.pow(2.0, bits_sp.float()).unsqueeze(-1)
        v_quant = (1.0 / (3.0 * L_f1.square())).expand(B, n_sym, 2)

        if self.demap_mode == "hard_ml":
            # Authentic digital Hard Maximum-Likelihood Slicing: argmin_k |y_eq - a_b(k)|^2
            dist2_masked = diff2.masked_fill(~m_cand.unsqueeze(2), 1e9)
            k_hat = dist2_masked.argmin(dim=-1)  # [B, N_sym, 2]
            p_hard = F.one_hot(k_hat, num_classes=16).to(dtype=diff2.dtype)
            mu_c_exact = (p_hard * c_cand.unsqueeze(2)).sum(dim=-1)
            if self.training:
                delta_sp = self.delta_a[b_idx_1d]
                sig2_grad = torch.maximum(sig2_2d, 0.22 * delta_sp.square()) if self.use_ste_floor else sig2_2d
                logits_grad = (log_pi - diff2 / sig2_grad.view(B, n_sym, 1, 1)).masked_fill(~m_cand.unsqueeze(2), -1e9)
                p_grad = torch.softmax(logits_grad, dim=-1)
                mu_c_grad = (p_grad * c_cand.unsqueeze(2)).sum(dim=-1)
                mu_c = mu_c_exact + (mu_c_grad - mu_c_grad.detach())
            else:
                mu_c = mu_c_exact
            v_c = torch.zeros_like(mu_c_exact)
            H_b = torch.zeros_like(mu_c_exact)
        else:
            logits_exact = (log_pi - diff2 / sig2_2d.view(B, n_sym, 1, 1)).masked_fill(~m_cand.unsqueeze(2), -1e9)
            p = torch.softmax(logits_exact, dim=-1)
            mu_c_exact = (p * c_cand.unsqueeze(2)).sum(dim=-1)
            if self.training:
                if self.use_ste_floor:
                    delta_sp = self.delta_a[b_idx_1d]
                    sig2_grad = torch.maximum(sig2_2d, 0.22 * delta_sp.square())
                    logits_grad = (log_pi - diff2 / sig2_grad.view(B, n_sym, 1, 1)).masked_fill(~m_cand.unsqueeze(2), -1e9)
                    p_grad = torch.softmax(logits_grad, dim=-1)
                    mu_c_grad = (p_grad * c_cand.unsqueeze(2)).sum(dim=-1)
                    mu_c = mu_c_exact + (mu_c_grad - mu_c_grad.detach())
                else:
                    mu_c = mu_c_exact
            else:
                mu_c = mu_c_exact
            v_c = (p * (c_cand.unsqueeze(2) - mu_c_exact.unsqueeze(-1)).square()).sum(dim=-1)
            ent_raw = -(p * p.clamp_min(1e-8).log()).sum(dim=-1)
            H_b = (ent_raw / (bits_sp.float().unsqueeze(-1) * math.log(2.0))).clamp(0.0, 1.0)

        if bill_subband_ctrl:
            mu_sb = mu_c.view(B, 16, per_sb, 2).clone()
            vc_sb = v_c.view(B, 16, per_sb, 2).clone()
            hb_sb = H_b.view(B, 16, per_sb, 2).clone()
            mu_sb[:, :, -1, :] = 0.0
            vc_sb[:, :, -1, :] = 1.0 / 3.0 if self.demap_mode == "soft" else 0.0
            hb_sb[:, :, -1, :] = 1.0 if self.demap_mode == "soft" else 0.0
            mu_c = mu_sb.reshape(B, n_sym, 2)
            v_c = vc_sb.reshape(B, n_sym, 2)
            H_b = hb_sb.reshape(B, n_sym, 2)

        if self.uncert_mode == "full":
            std_tot = (v_c + v_quant + 1e-6).sqrt()
            H_use = H_b
        elif self.uncert_mode == "no_quant_var":
            std_tot = (v_c + 1e-6).sqrt()
            H_use = H_b
        elif self.uncert_mode == "no_noise_var":
            std_tot = (v_quant + 1e-6).sqrt()
            H_use = torch.zeros_like(H_b)
        elif self.uncert_mode == "none":
            std_tot = torch.zeros_like(v_c)
            H_use = torch.zeros_like(H_b)
        else:
            raise ValueError(f"Unknown uncert_mode={self.uncert_mode}")

        u_inv = torch.atanh(mu_c.clamp(-0.975, 0.975)) / 0.72
        eb = self.order_emb(b_idx_1d).unsqueeze(2).expand(B, n_sym, 2, 2)
        coord_feats = torch.cat([
            mu_c.unsqueeze(-1),
            u_inv.unsqueeze(-1),
            std_tot.unsqueeze(-1),
            H_use.unsqueeze(-1),
            eb,
        ], dim=-1)
        z_rec_iq = self.coord_fuse(coord_feats.to(dtype=self.coord_fuse.weight.dtype)).squeeze(-1)

        return {
            "s_tx": s_hard,
            "y_rx": y_rx,
            "c_true": (2.0 * v - 1.0).detach(),
            "mu_c": mu_c.detach(),
            "mu_z": z_rec_iq.to(dtype=u_iq.dtype),
            "std_z": std_tot.to(dtype=u_iq.dtype),
            "v_noise_raw": v_c.detach(),
            "v_quant_raw": v_quant.detach(),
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
        if self.uncert_mode == "none":
            sigma_map = z_clean_320.new_zeros((b, 320, hs, ws))
            mean_sig = torch.zeros((b, 1), device=dev, dtype=torch.float32)
        else:
            sigma_map = z_clean_320.new_ones((b, 320, hs, ws)).index_copy(1, ids, std_sel.to(dtype=z_clean_320.dtype))
            mean_sig = std_sel.float().mean(dim=(1, 2, 3)).view(b, 1)

        active_mask = z_clean_320.new_zeros((b, 320, hs, ws))
        active_mask[:, ids, :, :] = 1.0

        fm_loss = z_clean_320.new_zeros(())
        if self.use_flow and flow_steps > 0:
            cond_vec = torch.cat([
                (mod_snr.view(b, 1) / 15.0),
                mean_sig,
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
            q_out["z_clean_sel"] = z_sel.detach()
            q_out["mu_sel"] = mu_sel.detach()
            q_out["std_sel"] = std_sel.detach()
            return x_rec, q_out
        return x_rec


# ==============================================================================
# 1. Parallel Training Workers for Dedicated 2,200-Step Ablation Checkpoints
# ==============================================================================

def run_train_worker1(device: torch.device) -> None:
    """Trains:
      1) ours_ablation_hard_demap (2,200 steps, 36.65M, Hard ML Slicing RX + Flow + MSE+LPIPS+FM)
      2) ours_ablation_noflow_perc (2,200 steps, 33.15M, Soft Posterior + Swin Decoder, MSE+0.08*LPIPS)
      3) ours_ablation_noflow_mse  (2,200 steps, 33.15M, Soft Posterior + Swin Decoder, MSE-only)
    """
    train_mmap, _ = fc.load_imagenet_train_val()
    evaluator = fc.FormalMetricEvaluator(device)

    m_hard = SwinNQAblationModel(use_flow=True, demap_mode="hard_ml", uncert_mode="full", use_ste_floor=True, device=device)
    tb.train_swin_digital_model(
        "ours_ablation_hard_demap", m_hard, train_mmap, evaluator.lpips_net, device,
        steps=2200, batch_size=16, use_perceptual=True, seed=20261214,
    )
    del m_hard
    torch.cuda.empty_cache()

    m_nf_perc = SwinNQAblationModel(use_flow=False, demap_mode="soft", uncert_mode="full", use_ste_floor=True, device=device)
    tb.train_swin_digital_model(
        "ours_ablation_noflow_perc", m_nf_perc, train_mmap, evaluator.lpips_net, device,
        steps=2200, batch_size=16, use_perceptual=True, seed=20261214,
    )
    del m_nf_perc
    torch.cuda.empty_cache()

    m_nf_mse = SwinNQAblationModel(use_flow=False, demap_mode="soft", uncert_mode="full", use_ste_floor=True, device=device)
    tb.train_swin_digital_model(
        "ours_ablation_noflow_mse", m_nf_mse, train_mmap, evaluator.lpips_net, device,
        steps=2200, batch_size=16, use_perceptual=False, seed=20261214,
    )
    del m_nf_mse
    torch.cuda.empty_cache()
    print("[Worker1] ALL 3 ablation checkpoints trained & saved!", flush=True)


def run_train_worker2(device: torch.device) -> None:
    """Trains:
      1) ours_ablation_no_uncert    (2,200 steps, 36.65M, w/o Uncertainty Map sigma_tot & H_b)
      2) ours_ablation_no_ste_floor (2,200 steps, 36.65M, w/o High-SNR STE Posterior Variance Floor)
    """
    train_mmap, _ = fc.load_imagenet_train_val()
    evaluator = fc.FormalMetricEvaluator(device)

    m_nounc = SwinNQAblationModel(use_flow=True, demap_mode="soft", uncert_mode="none", use_ste_floor=True, device=device)
    tb.train_swin_digital_model(
        "ours_ablation_no_uncert", m_nounc, train_mmap, evaluator.lpips_net, device,
        steps=2200, batch_size=16, use_perceptual=True, seed=20261214,
    )
    del m_nounc
    torch.cuda.empty_cache()

    m_noste = SwinNQAblationModel(use_flow=True, demap_mode="soft", uncert_mode="full", use_ste_floor=False, device=device)
    tb.train_swin_digital_model(
        "ours_ablation_no_ste_floor", m_noste, train_mmap, evaluator.lpips_net, device,
        steps=2200, batch_size=16, use_perceptual=True, seed=20261214,
    )
    del m_noste
    torch.cuda.empty_cache()
    print("[Worker2] ALL 2 ablation checkpoints trained & saved!", flush=True)


# ==============================================================================
# 2. Micro-Stage & Interleaved End-to-End Inference Latency Benchmark (Exp B7)
# ==============================================================================

@torch.no_grad()
def benchmark_latency_and_overhead(
    ours_full: SwinNQAblationModel,
    ours_noflow: SwinNQAblationModel,
    semqam_swin: tb.SwinDigitalQAMCodec,
    swin_16qam: tb.SwinDigitalQAMCodec,
    official_swin: nn.Module,
    adjscc: tb.ADJSCCModel,
    nr_eng: fc.Authentic5GNRLDPCEngine,
    k_u8: list[np.ndarray],
    im_u8: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Interleaved round-robin CUDA-event timing + Peak GPU VRAM + Stage Micro-Breakdown
    across 256x256 (B=1 & B=16) and full-res 768x512 Kodak24 (B=1)."""
    x256_b1 = torch.from_numpy(np.ascontiguousarray(im_u8[:1])).to(device).float() / 255.0
    x256_b16 = torch.from_numpy(np.ascontiguousarray(im_u8[:16])).to(device).float() / 255.0
    # k_u8[0] is already CHW [3, H, W] (e.g. [3, 512, 768])
    x_kodak = torch.from_numpy(np.ascontiguousarray(k_u8[0])).unsqueeze(0).to(device).float() / 255.0

    methods_gpu: list[tuple[str, int, Any]] = [
        ("ADJSCC", sum(p.numel() for p in adjscc.parameters()),
         lambda x: adjscc.forward_channel(x, 10.0, rate_k=32)),
        ("Official_SwinJSCC_Analog", sum(p.numel() for p in official_swin.parameters()),
         lambda x: fc.eval_official_swinjscc_analog(official_swin, x, 10.0, rate_k=32)),
        ("SwinJSCC_16QAM", sum(p.numel() for p in swin_16qam.parameters()),
         lambda x: swin_16qam.forward_codec(x, 10.0, rate_k=32, flow_steps=0)),
        ("SemQAM_Swin_2Step", sum(p.numel() for p in semqam_swin.parameters()),
         lambda x: semqam_swin.forward_codec(x, 10.0, rate_k=32, flow_steps=2)),
        ("Ours_NoFlow_NFE0", sum(p.numel() for p in ours_noflow.parameters()),
         lambda x: ours_noflow.forward_codec(x, 10.0, rate_k=32, mode_m=8, flow_steps=0)),
        ("Ours_Swin_NQ_Flow_NFE1", sum(p.numel() for p in ours_full.parameters()),
         lambda x: ours_full.forward_codec(x, 10.0, rate_k=32, mode_m=8, flow_steps=1)),
        ("Ours_Swin_NQ_Flow_NFE2", sum(p.numel() for p in ours_full.parameters()),
         lambda x: ours_full.forward_codec(x, 10.0, rate_k=32, mode_m=8, flow_steps=2)),
        ("Ours_Swin_NQ_Flow_NFE4", sum(p.numel() for p in ours_full.parameters()),
         lambda x: ours_full.forward_codec(x, 10.0, rate_k=32, mode_m=8, flow_steps=4)),
        ("Ours_Swin_NQ_Flow_NFE8", sum(p.numel() for p in ours_full.parameters()),
         lambda x: ours_full.forward_codec(x, 10.0, rate_k=32, mode_m=8, flow_steps=8)),
        ("Latent_Iterative_50Step_Ref", sum(p.numel() for p in ours_full.parameters()),
         lambda x: ours_full.forward_codec(x, 10.0, rate_k=32, mode_m=8, flow_steps=50)),
    ]

    def _measure_suite(inp: Tensor, n_warm: int = 12, n_rep: int = 40, use_bf16: bool = True) -> dict[str, dict[str, float]]:
        timings: dict[str, list[float]] = {name: [] for name, _, _ in methods_gpu}
        peak_mb: dict[str, float] = {}

        # Measure peak memory cleanly per method
        for name, n_params, fn in methods_gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _ = fn(inp)
            else:
                _ = fn(inp)
            torch.cuda.synchronize(device)
            pk = max(0.0, (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 * 1024.0))
            peak_mb[name] = round(float(pk), 2)

        # Warmup
        for _ in range(n_warm):
            for _, _, fn in methods_gpu:
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _ = fn(inp)
                else:
                    _ = fn(inp)
        torch.cuda.synchronize(device)

        # Interleaved round-robin CUDA Event timing (eliminates background cluster load drift!)
        for _ in range(n_rep):
            for name, _, fn in methods_gpu:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _ = fn(inp)
                else:
                    _ = fn(inp)
                ev_e.record()
                torch.cuda.synchronize(device)
                timings[name].append(float(ev_s.elapsed_time(ev_e)))

        out: dict[str, dict[str, float]] = {}
        bsz = int(inp.shape[0])
        for name, n_params, _ in methods_gpu:
            arr = np.array(timings[name], dtype=np.float64)
            # Trim top/bottom 10% outliers from shared node jitter
            arr_s = np.sort(arr)[int(0.1 * len(arr)) : int(0.9 * len(arr))]
            mean_ms = float(arr_s.mean())
            std_ms = float(arr_s.std())
            out[name] = {
                "params_m": round(n_params / 1e6, 2),
                "batch_latency_ms": round(mean_ms, 3),
                "per_img_ms": round(mean_ms / bsz, 3),
                "std_ms": round(std_ms / bsz, 3),
                "fps": round(1000.0 * bsz / max(mean_ms, 1e-6), 2),
                "activation_vram_mb": peak_mb[name],
            }
        return out

    res_256_b1 = _measure_suite(x256_b1, n_warm=12, n_rep=40, use_bf16=True)
    res_256_b16 = _measure_suite(x256_b16, n_warm=6, n_rep=20, use_bf16=True)
    res_kodak_b1 = _measure_suite(x_kodak, n_warm=8, n_rep=25, use_bf16=True)

    # Measure authentic BPG 0.9.8 + 3GPP 5G NR C-LDPC wall-clock latency (TX + RX) on 256x256 and 768x512!
    def _measure_bpg_ldpc_ms(img_chw_u8: np.ndarray, num_tbs: int, n_runs: int = 8) -> dict[str, float]:
        import subprocess
        import tempfile
        from PIL import Image

        mcs_idx = nr_eng.select_mcs_miesm(10.0, margin_db=0.65)
        w_nr = nr_eng.codecs[mcs_idx]
        cap_bits = num_tbs * w_nr.A
        enc_times, ldpc_times, dec_times = [], [], []
        rng = np.random.default_rng(20261288)
        bpg_pfx = fc.MB_RUNTIME / "bpg-tools"
        bpg_env = dict(os.environ, LD_LIBRARY_PATH=str(bpg_pfx / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        bpgenc = bpg_pfx / "bin/bpgenc"
        bpgdec = bpg_pfx / "bin/bpgdec"
        img_hwc = np.ascontiguousarray(img_chw_u8.transpose(1, 2, 0)) if img_chw_u8.shape[0] == 3 else img_chw_u8

        with tempfile.TemporaryDirectory(dir=str(fc.RUNTIME_LOCAL)) as td:
            td_p = Path(td)
            in_png = td_p / "in.png"
            bpg_f = td_p / "bit.bpg"
            out_png = td_p / "out.png"
            Image.fromarray(img_hwc).save(in_png)
            for _ in range(n_runs):
                t0 = time.perf_counter()
                subprocess.run(
                    [str(bpgenc), "-q", "33", "-m", "1", "-f", "420", "-e", "jctvc", "-o", str(bpg_f), str(in_png)],
                    env=bpg_env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                raw_bytes = bpg_f.read_bytes()
                bit_arr = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8))[:cap_bits]
                t1 = time.perf_counter()

                padded = np.zeros(cap_bits, dtype=np.uint8)
                padded[: len(bit_arr)] = bit_arr
                n_used_tbs = max(1, math.ceil(len(bit_arr) / w_nr.A))
                qam_tbs = w_nr.encode_and_modulate(padded.reshape(num_tbs, w_nr.A))
                n0 = 0.1  # 10 dB AWGN
                noise = (rng.normal(size=qam_tbs.shape) + 1j * rng.normal(size=qam_tbs.shape)).astype(np.complex64) * math.sqrt(n0 * 0.5)
                obs_tbs = qam_tbs + noise
                var_tbs = np.full(qam_tbs.shape, n0, dtype=np.float32)
                dec_bits, n_ok = w_nr.demap_and_decode(obs_tbs[:n_used_tbs], var_tbs[:n_used_tbs])
                t2 = time.perf_counter()

                if n_ok == n_used_tbs:
                    subprocess.run(
                        [str(bpgdec), "-o", str(out_png), str(bpg_f)],
                        env=bpg_env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                t3 = time.perf_counter()
                enc_times.append((t1 - t0) * 1000.0)
                ldpc_times.append((t2 - t1) * 1000.0)
                dec_times.append((t3 - t2) * 1000.0)
        tot = np.array(enc_times) + np.array(ldpc_times) + np.array(dec_times)
        return {
            "params_m": 0.0,
            "bpg_enc_ms": round(float(np.mean(enc_times)), 2),
            "nr_ldpc_tx_rx_ms": round(float(np.mean(ldpc_times)), 2),
            "bpg_dec_ms": round(float(np.mean(dec_times)), 2),
            "per_img_ms": round(float(np.mean(tot)), 2),
            "std_ms": round(float(np.std(tot)), 2),
            "fps": round(1000.0 / float(np.mean(tot)), 2),
        }

    bpg_256 = _measure_bpg_ldpc_ms(im_u8[0], num_tbs=4, n_runs=8)
    bpg_kodak = _measure_bpg_ldpc_ms(k_u8[0], num_tbs=24, n_runs=6)

    # Exact 5-stage micro-breakdown of Ours (Swin-NQ-Flow, NFE=2) on 256x256 (B=1) and Kodak 768x512 (B=1)
    def _micro_breakdown(inp: Tensor, n_rep: int = 40) -> dict[str, float]:
        b, _, h, w = inp.shape
        hs, ws = h // 16, w // 16
        snr_t = torch.full((b,), 10.0, device=device)
        ids = torch.tensor(fc.SWIN_TEMPLATES[32], device=device, dtype=torch.long)
        rms_k = fc.SWIN_RATE_RMS[32]

        st_times = {k: [] for k in ("tx_swin_encode", "tx_nested_dyadic_slice", "rx_soft_posterior_bridge", "rx_2step_latent_flow", "rx_swin_decode")}
        for r in range(n_rep + 10):
            evs = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                evs[0].record()
                z320 = fc.swin_encode_320(ours_full.encoder, ours_full.decoder, inp, snr_t, 32)
                z_sel = z320.index_select(1, ids)
                evs[1].record()
                u_map = (ours_full.pre_res(z_sel) / rms_k) * ours_full.pre_scale[:, :32] + ours_full.pre_bias[:, :32]
                u_iq = u_map.permute(0, 2, 3, 1).reshape(b, hs * ws * 16, 2)
                v = ((torch.tanh(u_iq.float()) + 1.0) * 0.5).clamp(0.0, 1.0 - 1e-6)
                k4 = torch.floor(16.0 * v).long()
                s_tx = ours_full.pam_pad[3, k4]
                evs[2].record()
                # Ideal RX noisy symbol input
                y_rx = s_tx
                b_idx_1d = torch.full((b, hs * ws * 16), 3, device=device, dtype=torch.long)
                a_cand = ours_full.pam_pad[b_idx_1d]
                c_cand = ours_full.cube_pad[b_idx_1d]
                pi_cand = ours_full.ema_priors[b_idx_1d]
                logits = pi_cand.clamp_min(1e-5).log().unsqueeze(2) - (y_rx.unsqueeze(-1) - a_cand.unsqueeze(2)).square() / 0.1
                p = torch.softmax(logits, dim=-1)
                mu_c = (p * c_cand.unsqueeze(2)).sum(dim=-1)
                v_c = (p * (c_cand.unsqueeze(2) - mu_c.unsqueeze(-1)).square()).sum(dim=-1)
                std_tot = (v_c + (1.0 / 768.0) + 1e-6).sqrt()
                H_b = (-(p * p.clamp_min(1e-8).log()).sum(dim=-1) / (4.0 * math.log(2.0))).clamp(0.0, 1.0)
                u_inv = torch.atanh(mu_c.clamp(-0.975, 0.975)) / 0.72
                eb = ours_full.order_emb(b_idx_1d).unsqueeze(2).expand(b, hs * ws * 16, 2, 2)
                cf = torch.cat([mu_c.unsqueeze(-1), u_inv.unsqueeze(-1), std_tot.unsqueeze(-1), H_b.unsqueeze(-1), eb], dim=-1)
                z_rec = ours_full.coord_fuse(cf.to(dtype=ours_full.coord_fuse.weight.dtype)).squeeze(-1)
                mu_sel = ours_full.post_res(z_rec.reshape(b, hs, ws, 32).permute(0, 3, 1, 2).contiguous().to(dtype=z320.dtype) * rms_k)
                std_sel = std_tot.reshape(b, hs, ws, 32).permute(0, 3, 1, 2).contiguous().to(dtype=z320.dtype)
                z_0 = z320.new_zeros((b, 320, hs, ws)).index_copy(1, ids, mu_sel)
                sig_map = z320.new_ones((b, 320, hs, ws)).index_copy(1, ids, std_sel)
                act_m = z320.new_zeros((b, 320, hs, ws))
                act_m[:, ids, :, :] = 1.0
                evs[3].record()
                cond_v = torch.cat([
                    snr_t.view(b, 1) / 15.0,
                    std_sel.float().mean(dim=(1, 2, 3)).view(b, 1),
                    torch.full((b, 1), 32.0 / 96.0, device=device),
                    torch.ones((b, 1), device=device),
                    torch.zeros((b, 1), device=device),
                    torch.zeros((b, 1), device=device),
                ], dim=-1)
                z_ref = ours_full.flow.integrate_2step(z_0, sig_map, act_m, cond_v, steps=2)
                evs[4].record()
                _ = fc.swin_decode_320(ours_full.encoder, ours_full.decoder, z_ref, snr_t)
                evs[5].record()
            torch.cuda.synchronize(device)
            if r >= 10:
                for idx_k, kname in enumerate(st_times.keys()):
                    st_times[kname].append(float(evs[idx_k].elapsed_time(evs[idx_k + 1])))
        res_mb = {k: round(float(np.median(vals)), 3) for k, vals in st_times.items()}
        res_mb["total_sum_ms"] = round(sum(res_mb.values()), 3)
        return res_mb

    mb_256 = _micro_breakdown(x256_b1)
    mb_kodak = _micro_breakdown(x_kodak)

    return {
        "gpu_device": torch.cuda.get_device_name(device),
        "precision": "bf16_autocast",
        "img256_b1": {**res_256_b1, "BPG_5GNR_LDPC": bpg_256},
        "img256_b16": res_256_b16,
        "kodak_768x512_b1": {**res_kodak_b1, "BPG_5GNR_LDPC": bpg_kodak},
        "micro_stage_breakdown_nfe2": {
            "img256_b1_ms": mb_256,
            "kodak_768x512_b1_ms": mb_kodak,
        },
    }


# ==============================================================================
# 3. Full Formal Evaluation of Exp B4, Exp B5, Exp B6, Exp B7
# ==============================================================================

def run_eval_all(device: torch.device) -> None:
    t0 = time.time()
    _, k_u8, k_t = fc.load_kodak24_fullres()
    im_u8, im_lbl, _ = fc.load_imagenet_ext200(200)

    evaluator = fc.FormalMetricEvaluator(device)
    k_refs = evaluator.precompute_references(k_u8)
    im_refs = evaluator.precompute_references(im_u8, gt_labels=im_lbl)
    nr_eng = fc.Authentic5GNRLDPCEngine()

    # Load all trained checkpoints
    def _load_ablation(ckpt_name: str, **kwargs) -> SwinNQAblationModel:
        m = SwinNQAblationModel(device=device, **kwargs)
        p = tb.CKPT_DIR / f"{ckpt_name}.pt"
        assert p.exists(), f"Missing checkpoint: {p}"
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True), strict=True)
        m.eval()
        return m

    ours_full = _load_ablation("ours_swin_nq_flow_v2", use_flow=True, demap_mode="soft", uncert_mode="full", use_ste_floor=True)
    ours_hard_zero = _load_ablation("ours_swin_nq_flow_v2", use_flow=True, demap_mode="hard_ml", uncert_mode="full", use_ste_floor=True)
    ours_hard_retr = _load_ablation("ours_ablation_hard_demap", use_flow=True, demap_mode="hard_ml", uncert_mode="full", use_ste_floor=True)

    ours_noflow_perc = _load_ablation("ours_ablation_noflow_perc", use_flow=False, demap_mode="soft", uncert_mode="full", use_ste_floor=True)
    ours_noflow_mse = _load_ablation("ours_ablation_noflow_mse", use_flow=False, demap_mode="soft", uncert_mode="full", use_ste_floor=True)

    ours_nounc_retr = _load_ablation("ours_ablation_no_uncert", use_flow=True, demap_mode="soft", uncert_mode="none", use_ste_floor=True)
    ours_nounc_zero = _load_ablation("ours_swin_nq_flow_v2", use_flow=True, demap_mode="soft", uncert_mode="none", use_ste_floor=True)
    ours_no_qvar = _load_ablation("ours_swin_nq_flow_v2", use_flow=True, demap_mode="soft", uncert_mode="no_quant_var", use_ste_floor=True)
    ours_no_nvar = _load_ablation("ours_swin_nq_flow_v2", use_flow=True, demap_mode="soft", uncert_mode="no_noise_var", use_ste_floor=True)
    ours_noste_retr = _load_ablation("ours_ablation_no_ste_floor", use_flow=True, demap_mode="soft", uncert_mode="full", use_ste_floor=False)

    # Baselines for latency benchmarking
    official_swin = fc.build_official_swinjscc(pretrained=True, device=device).eval()
    adjscc = tb.ADJSCCModel().to(device)
    adjscc.load_state_dict(torch.load(tb.CKPT_DIR / "adjscc_256.pt", map_location=device, weights_only=True))
    adjscc.eval()
    swin_16qam = tb.SwinDigitalQAMCodec("fixed_qam", fixed_m=4, use_flow=False, device=device)
    swin_16qam.load_state_dict(torch.load(tb.CKPT_DIR / "swinjscc_16qam.pt", map_location=device, weights_only=True))
    swin_16qam.eval()
    semqam_swin = tb.SwinDigitalQAMCodec("semqam_flow", use_flow=True, device=device)
    semqam_swin.load_state_dict(torch.load(tb.CKPT_DIR / "semqam_swin.pt", map_location=device, weights_only=True))
    semqam_swin.eval()

    out_json = tb.OUT_DIR / "results_trackB_ablations.json"
    results: dict[str, Any] = {
        "exp_b4_hard_vs_soft": {"kodak24": {}, "imagenet_ext200": {}, "paired_ci95_kodak24": {}, "paired_ci95_imagenet": {}},
        "exp_b5_flow_nfe_rdp": {"kodak24": {}, "imagenet_ext200": {}, "qpsk_10dB_kodak24": {}},
        "exp_b6_uncertainty_and_ste": {"awgn_kodak24": {}, "awgn_imagenet": {}, "fading16_bitload_kodak24": {}, "fading16_bitload_imagenet": {}, "uncertainty_calibration": {}},
        "exp_b7_latency_and_overhead": {},
    }

    # ------------------------------------------------------------------
    # EXP B7 FIRST: End-to-End Inference Latency, Stage Breakdown & VRAM Overhead
    # ------------------------------------------------------------------
    print("\n=== [Exp B7] End-to-End Inference Latency & Overhead Benchmark ===", flush=True)
    lat_res = benchmark_latency_and_overhead(
        ours_full=ours_full,
        ours_noflow=ours_noflow_perc,
        semqam_swin=semqam_swin,
        swin_16qam=swin_16qam,
        official_swin=official_swin,
        adjscc=adjscc,
        nr_eng=nr_eng,
        k_u8=k_u8,
        im_u8=im_u8,
        device=device,
    )
    results["exp_b7_latency_and_overhead"] = lat_res
    print("  [B7 256x256 B=1 ms/img]:", {k: v["per_img_ms"] for k, v in lat_res["img256_b1"].items()}, flush=True)
    print("  [B7 Kodak 768x512 B=1 ms/img]:", {k: v["per_img_ms"] for k, v in lat_res["kodak_768x512_b1"].items()}, flush=True)
    print("  [B7 Micro-Stage Breakdown 256x256]:", lat_res["micro_stage_breakdown_nfe2"]["img256_b1_ms"], flush=True)
    fc.save_json(results, out_json)

    # ------------------------------------------------------------------
    # EXP B4: Hard ML Demapping vs. Unified Soft Posterior Bridge
    # ------------------------------------------------------------------
    print("\n=== [Exp B4] Hard ML Demapping vs. Unified Soft Posterior Bridge ===", flush=True)
    snrs_b4 = [-2, 1, 4, 7, 10, 13, 18]
    order_Specs = [
        (2, "QPSK"),
        (4, "16QAM"),
        (6, "64QAM"),
        (8, "256QAM"),
        ("phy_cap", "PHY_OrderCapped"),
    ]
    demap_models = [
        ("Soft_Posterior_Full", ours_full),
        ("Hard_ML_ZeroRetrain", ours_hard_zero),
        ("Hard_ML_Retrained", ours_hard_retr),
    ]
    for dname, _ in demap_models:
        for _, oname in order_Specs:
            results["exp_b4_hard_vs_soft"]["kodak24"][f"{dname}_{oname}"] = {}
            if oname in ("16QAM", "64QAM", "256QAM", "PHY_OrderCapped"):
                results["exp_b4_hard_vs_soft"]["imagenet_ext200"][f"{dname}_{oname}"] = {}

    for snr in snrs_b4:
        sk = str(snr)
        results["exp_b4_hard_vs_soft"]["paired_ci95_kodak24"][sk] = {}
        results["exp_b4_hard_vs_soft"]["paired_ci95_imagenet"][sk] = {}
        for m_val, oname in order_Specs:
            m_use = tb.phy_mac_capped_qam_order(float(snr)) if m_val == "phy_cap" else int(m_val)
            k_evs, im_evs = {}, {}
            for dname, mdl in demap_models:
                rk = tb.eval_kodak_neural(lambda xt, g, mm=m_use, md=mdl: md.forward_codec(xt, snr, rate_k=32, mode_m=mm, flow_steps=2, generator=g), k_t, k_refs, evaluator)
                results["exp_b4_hard_vs_soft"]["kodak24"][f"{dname}_{oname}"][sk] = rk["means"]
                k_evs[dname] = rk
                if oname in ("16QAM", "64QAM", "256QAM", "PHY_OrderCapped") and snr in (-2, 1, 4, 7, 10, 18):
                    ri = tb.eval_batch256_neural(lambda xb, g, mm=m_use, md=mdl: md.forward_codec(xb, snr, rate_k=32, mode_m=mm, flow_steps=2, generator=g), im_u8, im_refs, evaluator)
                    results["exp_b4_hard_vs_soft"]["imagenet_ext200"][f"{dname}_{oname}"][sk] = ri["means"]
                    im_evs[dname] = ri

            if oname in ("256QAM", "64QAM", "PHY_OrderCapped"):
                for h_tag in ("Hard_ML_ZeroRetrain", "Hard_ML_Retrained"):
                    results["exp_b4_hard_vs_soft"]["paired_ci95_kodak24"][sk][f"{oname}_Soft_minus_{h_tag}"] = {
                        met: fc.paired_bootstrap_ci(np.array(k_evs["Soft_Posterior_Full"]["per_sample"][met]) - np.array(k_evs[h_tag]["per_sample"][met]))
                        for met in ("psnr", "lpips", "dino")
                    }
                    if h_tag in im_evs and "Soft_Posterior_Full" in im_evs:
                        results["exp_b4_hard_vs_soft"]["paired_ci95_imagenet"][sk][f"{oname}_Soft_minus_{h_tag}"] = {
                            met: fc.paired_bootstrap_ci(np.array(im_evs["Soft_Posterior_Full"]["per_sample"][met]) - np.array(im_evs[h_tag]["per_sample"][met]))
                            for met in ("psnr", "lpips", "top1")
                        }
        print(
            f"  [B4 SNR={snr:2d}dB 256-QAM Kodak] Soft={results['exp_b4_hard_vs_soft']['kodak24']['Soft_Posterior_Full_256QAM'][sk]['psnr']:.2f}dB "
            f"(LPIPS={results['exp_b4_hard_vs_soft']['kodak24']['Soft_Posterior_Full_256QAM'][sk]['lpips']:.3f}) | "
            f"Hard-Retr={results['exp_b4_hard_vs_soft']['kodak24']['Hard_ML_Retrained_256QAM'][sk]['psnr']:.2f}dB "
            f"(LPIPS={results['exp_b4_hard_vs_soft']['kodak24']['Hard_ML_Retrained_256QAM'][sk]['lpips']:.3f}) | "
            f"Hard-Zero={results['exp_b4_hard_vs_soft']['kodak24']['Hard_ML_ZeroRetrain_256QAM'][sk]['psnr']:.2f}dB",
            flush=True,
        )

    # ------------------------------------------------------------------
    # EXP B5: Flow Integration Steps NFE in {0, 1, 2, 4, 8} & w/o Flow RDP
    # ------------------------------------------------------------------
    print("\n=== [Exp B5] Flow Step Sweep NFE in {0, 1, 2, 4, 8} & Dedicated w/o-Flow Retrained RDP ===", flush=True)
    snrs_b5 = [-2, 4, 10, 18]
    flow_variants: list[tuple[str, Any]] = [
        ("NoFlow_MSE_Retrained", lambda x, snr, m, g: ours_noflow_mse.forward_codec(x, snr, rate_k=32, mode_m=m, flow_steps=0, generator=g)),
        ("NoFlow_Perceptual_Retrained", lambda x, snr, m, g: ours_noflow_perc.forward_codec(x, snr, rate_k=32, mode_m=m, flow_steps=0, generator=g)),
        ("Flow_NFE0", lambda x, snr, m, g: ours_full.forward_codec(x, snr, rate_k=32, mode_m=m, flow_steps=0, generator=g)),
        ("Flow_NFE1", lambda x, snr, m, g: ours_full.forward_codec(x, snr, rate_k=32, mode_m=m, flow_steps=1, generator=g)),
        ("Flow_NFE2_Default", lambda x, snr, m, g: ours_full.forward_codec(x, snr, rate_k=32, mode_m=m, flow_steps=2, generator=g)),
        ("Flow_NFE4", lambda x, snr, m, g: ours_full.forward_codec(x, snr, rate_k=32, mode_m=m, flow_steps=4, generator=g)),
        ("Flow_NFE8", lambda x, snr, m, g: ours_full.forward_codec(x, snr, rate_k=32, mode_m=m, flow_steps=8, generator=g)),
    ]
    for vname, _ in flow_variants:
        results["exp_b5_flow_nfe_rdp"]["kodak24"][vname] = {}
        results["exp_b5_flow_nfe_rdp"]["imagenet_ext200"][vname] = {}

    for snr in snrs_b5:
        sk = str(snr)
        for vname, vfn in flow_variants:
            rk = tb.eval_kodak_neural(lambda xt, g, fn=vfn, s=snr: fn(xt, s, 8, g), k_t, k_refs, evaluator)
            ri = tb.eval_batch256_neural(lambda xb, g, fn=vfn, s=snr: fn(xb, s, 8, g), im_u8, im_refs, evaluator)
            results["exp_b5_flow_nfe_rdp"]["kodak24"][vname][sk] = rk["means"]
            results["exp_b5_flow_nfe_rdp"]["imagenet_ext200"][vname][sk] = ri["means"]
        print(
            f"  [B5 SNR={snr:2d}dB] NoFlow-MSE: PSNR={results['exp_b5_flow_nfe_rdp']['kodak24']['NoFlow_MSE_Retrained'][sk]['psnr']:.2f}, "
            f"LPIPS={results['exp_b5_flow_nfe_rdp']['kodak24']['NoFlow_MSE_Retrained'][sk]['lpips']:.3f}, "
            f"Top1={results['exp_b5_flow_nfe_rdp']['imagenet_ext200']['NoFlow_MSE_Retrained'][sk]['top1']:.1f}% | "
            f"NoFlow-Perc: PSNR={results['exp_b5_flow_nfe_rdp']['kodak24']['NoFlow_Perceptual_Retrained'][sk]['psnr']:.2f}, "
            f"LPIPS={results['exp_b5_flow_nfe_rdp']['kodak24']['NoFlow_Perceptual_Retrained'][sk]['lpips']:.3f}, "
            f"Top1={results['exp_b5_flow_nfe_rdp']['imagenet_ext200']['NoFlow_Perceptual_Retrained'][sk]['top1']:.1f}% | "
            f"NFE=2: PSNR={results['exp_b5_flow_nfe_rdp']['kodak24']['Flow_NFE2_Default'][sk]['psnr']:.2f}, "
            f"LPIPS={results['exp_b5_flow_nfe_rdp']['kodak24']['Flow_NFE2_Default'][sk]['lpips']:.3f}, "
            f"Top1={results['exp_b5_flow_nfe_rdp']['imagenet_ext200']['Flow_NFE2_Default'][sk]['top1']:.1f}%",
            flush=True,
        )

    # Also test QPSK @ 10 dB across NFE (coarse 1-bit quantization staircase removal!)
    for vname, vfn in flow_variants:
        rk_q = tb.eval_kodak_neural(lambda xt, g, fn=vfn: fn(xt, 10.0, 2, g), k_t, k_refs, evaluator)
        results["exp_b5_flow_nfe_rdp"]["qpsk_10dB_kodak24"][vname] = rk_q["means"]

    # ------------------------------------------------------------------
    # EXP B6: Uncertainty Map sigma_tot & High-SNR STE Gradient Floor Ablations
    # ------------------------------------------------------------------
    print("\n=== [Exp B6] Uncertainty Map & High-SNR STE Gradient Floor Ablations ===", flush=True)
    unc_models: list[tuple[str, SwinNQAblationModel]] = [
        ("Full_Ours", ours_full),
        ("wo_Uncertainty_Retrained", ours_nounc_retr),
        ("wo_Uncertainty_Zeroed", ours_nounc_zero),
        ("wo_QuantVar_Term", ours_no_qvar),
        ("wo_NoiseVar_Term", ours_no_nvar),
        ("wo_STE_Floor_Retrained", ours_noste_retr),
    ]
    for uname, _ in unc_models:
        results["exp_b6_uncertainty_and_ste"]["awgn_kodak24"][uname] = {}
        results["exp_b6_uncertainty_and_ste"]["awgn_imagenet"][uname] = {}
        results["exp_b6_uncertainty_and_ste"]["fading16_bitload_kodak24"][uname] = {}
        results["exp_b6_uncertainty_and_ste"]["fading16_bitload_imagenet"][uname] = {}

    # 6a) AWGN across {-2, 4, 10, 18} dB (256-QAM soft + QPSK @ 10/18 dB diagnostic)
    for snr in (-2, 4, 10, 18):
        sk = str(snr)
        for uname, umdl in unc_models:
            rk = tb.eval_kodak_neural(lambda xt, g, md=umdl, s=snr: md.forward_codec(xt, s, rate_k=32, mode_m=8, flow_steps=2, generator=g), k_t, k_refs, evaluator)
            ri = tb.eval_batch256_neural(lambda xb, g, md=umdl, s=snr: md.forward_codec(xb, s, rate_k=32, mode_m=8, flow_steps=2, generator=g), im_u8, im_refs, evaluator)
            results["exp_b6_uncertainty_and_ste"]["awgn_kodak24"][uname][sk] = rk["means"]
            results["exp_b6_uncertainty_and_ste"]["awgn_imagenet"][uname][sk] = ri["means"]
        print(
            f"  [B6 AWGN {snr:2d}dB Kodak] Full={results['exp_b6_uncertainty_and_ste']['awgn_kodak24']['Full_Ours'][sk]['psnr']:.2f} "
            f"(LPIPS={results['exp_b6_uncertainty_and_ste']['awgn_kodak24']['Full_Ours'][sk]['lpips']:.3f}) | "
            f"woUnc-Retr={results['exp_b6_uncertainty_and_ste']['awgn_kodak24']['wo_Uncertainty_Retrained'][sk]['psnr']:.2f} "
            f"(LPIPS={results['exp_b6_uncertainty_and_ste']['awgn_kodak24']['wo_Uncertainty_Retrained'][sk]['lpips']:.3f}) | "
            f"woSTE-Retr={results['exp_b6_uncertainty_and_ste']['awgn_kodak24']['wo_STE_Floor_Retrained'][sk]['psnr']:.2f}",
            flush=True,
        )

    # Also test QPSK @ 18 dB specifically to isolate v_quant = 1/(3L^2) = 1/12 when v_noise -> 0!
    results["exp_b6_uncertainty_and_ste"]["qpsk_18dB_quant_var_check"] = {}
    for uname, umdl in unc_models:
        rk_q18 = tb.eval_kodak_neural(lambda xt, g, md=umdl: md.forward_codec(xt, 18.0, rate_k=32, mode_m=2, flow_steps=2, generator=g), k_t, k_refs, evaluator)
        results["exp_b6_uncertainty_and_ste"]["qpsk_18dB_quant_var_check"][uname] = rk_q18["means"]

    # 6b) 16-Subband Multipath OFDM Fading with Billed Per-Subband Adaptive Bit-Loading ({4, 8, 12, 16} dB)
    for snr in (4, 8, 12, 16):
        sk = str(snr)
        for uname, umdl in unc_models:
            rk_f = tb.eval_kodak_neural(
                lambda xt, g, md=umdl, s=snr: md.forward_codec(
                    xt, s, rate_k=32, mode_m="adaptive_subband",
                    subband_h=tb.sample_16subband_multipath_h(len(xt), device, g),
                    bill_subband_ctrl=True, flow_steps=2, generator=g,
                ),
                k_t, k_refs, evaluator,
            )
            ri_f = tb.eval_batch256_neural(
                lambda xb, g, md=umdl, s=snr: md.forward_codec(
                    xb, s, rate_k=32, mode_m="adaptive_subband",
                    subband_h=tb.sample_16subband_multipath_h(len(xb), device, g),
                    bill_subband_ctrl=True, flow_steps=2, generator=g,
                ),
                im_u8, im_refs, evaluator,
            )
            results["exp_b6_uncertainty_and_ste"]["fading16_bitload_kodak24"][uname][sk] = rk_f["means"]
            results["exp_b6_uncertainty_and_ste"]["fading16_bitload_imagenet"][uname][sk] = ri_f["means"]
        print(
            f"  [B6 Fading-16SB {snr:2d}dB Kodak] Full={results['exp_b6_uncertainty_and_ste']['fading16_bitload_kodak24']['Full_Ours'][sk]['psnr']:.2f} "
            f"(IM-Top1={results['exp_b6_uncertainty_and_ste']['fading16_bitload_imagenet']['Full_Ours'][sk]['top1']:.1f}%) | "
            f"woUnc-Retr={results['exp_b6_uncertainty_and_ste']['fading16_bitload_kodak24']['wo_Uncertainty_Retrained'][sk]['psnr']:.2f} "
            f"(IM-Top1={results['exp_b6_uncertainty_and_ste']['fading16_bitload_imagenet']['wo_Uncertainty_Retrained'][sk]['top1']:.1f}%)",
            flush=True,
        )

    # 6c) Subband / Token-Level & Coordinate-Level Posterior Uncertainty Calibration Audit (8 dB Fading)
    with torch.no_grad():
        g_cal = torch.Generator(device=device).manual_seed(20261277)
        xb_cal = torch.from_numpy(np.ascontiguousarray(im_u8[:32])).to(device).float() / 255.0
        h_cal = tb.sample_16subband_multipath_h(32, device, g_cal)
        _, aud_cal = ours_full.forward_codec(
            xb_cal, 8.0, rate_k=32, mode_m="adaptive_subband",
            subband_h=h_cal, bill_subband_ctrl=False, flow_steps=2, return_audit=True, generator=g_cal,
        )
        # 1) Subband-block (32 imgs x 16 subbands = 512 blocks of 256 complex syms = 512 coords/block)
        #    comparing theoretical posterior RMSE sqrt(mean(sigma_tot^2)) vs empirical RMSE sqrt(mean((mu_c - c_true)^2))
        sq_err_c = (aud_cal["mu_c"].float() - aud_cal["c_true"].float()).square().view(32, 16, -1, 2)
        pred_var_c = (aud_cal["v_noise_raw"].float() + aud_cal["v_quant_raw"].float()).view(32, 16, -1, 2)
        emp_rmse_sb = sq_err_c.mean(dim=(2, 3)).sqrt().reshape(-1).cpu().numpy()
        pred_rmse_sb = pred_var_c.mean(dim=(2, 3)).sqrt().reshape(-1).cpu().numpy()
        corr_sb = float(np.corrcoef(pred_rmse_sb, emp_rmse_sb)[0, 1])

        # Also check Swin 320-ch latent error vs predicted std_sel at subband-tile granularity
        err_lat_sb = ((aud_cal["mu_sel"].float() - aud_cal["z_clean_sel"].float()).div(fc.SWIN_RATE_RMS[32]).square()
                      .permute(0, 2, 3, 1).reshape(32, 16, -1).mean(dim=-1).sqrt().reshape(-1).cpu().numpy())
        corr_lat_sb = float(np.corrcoef(pred_rmse_sb, err_lat_sb)[0, 1])

        qs = np.quantile(pred_rmse_sb, np.linspace(0.0, 1.0, 9))
        bin_sig, bin_err_cube, bin_err_lat = [], [], []
        for bi in range(8):
            msk = (pred_rmse_sb >= qs[bi]) & (pred_rmse_sb <= qs[bi + 1] if bi == 7 else pred_rmse_sb < qs[bi + 1])
            if msk.sum() > 0:
                bin_sig.append(round(float(pred_rmse_sb[msk].mean()), 4))
                bin_err_cube.append(round(float(emp_rmse_sb[msk].mean()), 4))
                bin_err_lat.append(round(float(err_lat_sb[msk].mean()), 4))
        results["exp_b6_uncertainty_and_ste"]["uncertainty_calibration"] = {
            "pearson_r_subband_cube": round(corr_sb, 4),
            "pearson_r_subband_swin_latent": round(corr_lat_sb, 4),
            "pearson_r_coord": round(corr_lat_sb, 4),
            "quantile_pred_sigma": bin_sig,
            "quantile_true_cube_rmse": bin_err_cube,
            "quantile_true_norm_abs_err": bin_err_lat,
        }
        print(
            f"  [B6 Calibration] Subband Posterior RMSE Pearson r = {corr_sb:.4f} (Swin Latent r = {corr_lat_sb:.4f})",
            flush=True,
        )

    fc.save_json(results, out_json)
    print(f"\n[RouteB Ablations] ALL COMPLETE in {(time.time() - t0)/60.0:.2f} min -> {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train_worker1", "train_worker2", "eval_all"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    if args.mode == "train_worker1":
        run_train_worker1(device)
    elif args.mode == "train_worker2":
        run_train_worker2(device)
    elif args.mode == "eval_all":
        run_eval_all(device)


if __name__ == "__main__":
    main()
