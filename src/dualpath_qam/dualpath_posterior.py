"""Factorized 64-QAM Posterior Risk Decomposition, Centered Norm-Collapse Ratio, and Dual-Path Routing."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def simulate_64qam_channel_loglik(
    tx_codes: torch.Tensor,
    const_64: torch.Tensor,
    snr_db: float,
    fading: str = "rayleigh_block",
    seed: int = 101,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate two 64-QAM symbols per 12-bit token over AWGN or 16-subband Rayleigh fading."""
    dev = tx_codes.device
    b_sz, length = tx_codes.shape
    sym1 = (tx_codes >> 6) & 63
    sym2 = tx_codes & 63
    x1 = const_64[sym1]
    x2 = const_64[sym2]

    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    sigma_1d = math.sqrt(1.0 / (2.0 * snr_lin))
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    if fading == "awgn":
        h1 = torch.ones((b_sz, length, 1), device=dev)
        h2 = torch.ones((b_sz, length, 1), device=dev)
    elif fading == "rayleigh_block":
        m_sub = 16
        hr = torch.randn((b_sz, m_sub), device=dev, generator=gen)
        hi = torch.randn((b_sz, m_sub), device=dev, generator=gen)
        h_sub = torch.sqrt(0.5 * (hr.square() + hi.square())).clamp_min(1e-4)
        idx_l = torch.arange(length, device=dev)
        h1 = h_sub[:, idx_l % m_sub].unsqueeze(-1)
        h2 = h_sub[:, (idx_l + 8) % m_sub].unsqueeze(-1)
    else:
        raise ValueError(f"Unsupported fading={fading}")

    y1 = h1 * x1 + torch.randn_like(x1, generator=gen) * sigma_1d
    y2 = h2 * x2 + torch.randn_like(x2, generator=gen) * sigma_1d

    d1_sq = (y1.unsqueeze(2) - h1.unsqueeze(2) * const_64[None, None, :, :]).square().sum(dim=-1)
    d2_sq = (y2.unsqueeze(2) - h2.unsqueeze(2) * const_64[None, None, :, :]).square().sum(dim=-1)
    return F.log_softmax(-snr_lin * d1_sq, dim=-1), F.log_softmax(-snr_lin * d2_sq, dim=-1)


def pack_tokens_to_bits(tx_codes: torch.Tensor) -> np.ndarray:
    """Serialize `[N, L]` 12-bit token codes (MSB to LSB) -> `[N, 12*L]` uint8 bits."""
    tc = tx_codes.cpu().numpy().astype(np.int64)
    n_batch, length = tc.shape
    bits = np.zeros((n_batch, 12 * length), dtype=np.uint8)
    for j in range(12):
        bits[:, j::12] = ((tc >> (11 - j)) & 1).astype(np.uint8)
    return bits


def app_llrs_to_vq_loglik(
    app_llrs: np.ndarray,
    enc_map_t: torch.Tensor,
    tau_app: float = 2.0,
) -> torch.Tensor:
    """Map `[N, 12*L]` calibrated post-LDPC bit APP LLRs (positive = bit 0) -> `[N, L, 4096]` token log-likelihoods."""
    dev = enc_map_t.device
    l_cal = torch.from_numpy(app_llrs).float().to(dev).div(float(tau_app)).clamp(-35.0, 35.0)
    n_tok = l_cal.shape[1] // 12
    l_tok = l_cal.reshape(-1, n_tok, 12)
    l_s1, l_s2 = l_tok[:, :, :6], l_tok[:, :, 6:]

    vals = torch.arange(64, device=dev).unsqueeze(1)
    shifts = torch.arange(5, -1, -1, device=dev).unsqueeze(0)
    sgn_mat = 0.5 * (1.0 - 2.0 * ((vals >> shifts) & 1).float())

    lp1 = F.log_softmax(torch.einsum("nlb,sb->nls", l_s1, sgn_mat), dim=-1)
    lp2 = F.log_softmax(torch.einsum("nlb,sb->nls", l_s2, sgn_mat), dim=-1)
    return lp1[:, :, (enc_map_t >> 6) & 63] + lp2[:, :, enc_map_t & 63]


@torch.no_grad()
def centered_posterior_norm_ratio(
    cb_vq: torch.Tensor,
    dec_map_t: torch.Tensor,
    log_p1: torch.Tensor,
    log_p2: torch.Tensor,
) -> float:
    """Compute Proposition 3.1 Eq. (3.14) centered posterior norm ratio `||E[e_tilde|y]||_2 / E[||e_tilde||_2|y]` in [0, 1]."""
    cb_c = cb_vq - cb_vq.mean(dim=0, keepdim=True)
    norms_c = cb_c.norm(dim=-1)
    cb_grid = cb_c[dec_map_t].reshape(64, 64, -1)
    nm_grid = norms_c[dec_map_t].reshape(64, 64)
    p1, p2 = log_p1.exp(), log_p2.exp()
    e_bar = torch.einsum("nlc,nlcd->nld", p1, torch.einsum("nlf,cfd->nlcd", p2, cb_grid))
    norm_bar = torch.einsum("nlc,nlc->nl", p1, torch.einsum("nlf,cf->nlc", p2, nm_grid)).clamp_min(1e-8)
    return float((e_bar.norm(dim=-1) / norm_bar).mean().item())


@torch.no_grad()
def posterior_risk_decomposition(
    cb_grid_64x64xd: torch.Tensor,
    p_ab_64x64: torch.Tensor,
) -> tuple[float, float, float]:
    """Verify Proposition 3.1 Eq. (3.9) exact decomposition `R_total == R_inter + R_intra`."""
    p_a = p_ab_64x64.sum(dim=-1)  # [64]
    valid = p_a > 1e-12
    p_b_given_a = torch.zeros_like(p_ab_64x64)
    p_b_given_a[valid] = p_ab_64x64[valid] / p_a[valid].unsqueeze(-1)

    mu_a = torch.einsum("ab,abd->ad", p_b_given_a, cb_grid_64x64xd)  # [64, D]
    mu = torch.einsum("a,ad->d", p_a, mu_a)

    r_tot = float((p_ab_64x64.unsqueeze(-1) * (cb_grid_64x64xd - mu[None, None, :]).square()).sum().item())
    r_inter = float((p_a.unsqueeze(-1) * (mu_a - mu[None, :]).square()).sum().item())
    r_intra = float((p_ab_64x64.unsqueeze(-1) * (cb_grid_64x64xd - mu_a[:, None, :]).square()).sum().item())
    return r_tot, r_inter, r_intra


@torch.no_grad()
def dualpath_token_routing(
    ch_loglik_vq: torch.Tensor,
    var_logits: torch.Tensor | None,
    cb_vq: torch.Tensor,
    *,
    prior_weight: float = 0.80,
    kv_soft: bool = False,
    dec_soft: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Proposition 3.2 Eq. (3.22) Dual-Path Token Routing:
    Returns `(idx_map, h_for_kv, h_for_decoder)` where `kv_soft=False, dec_soft=True` routes discrete on-codebook
    MAP embeddings to VAR's causal KV-cache while routing conditional MMSE posterior expectations to VQVAE's decoder.
    """
    log_post = ch_loglik_vq if var_logits is None else (ch_loglik_vq + prior_weight * F.log_softmax(var_logits, dim=-1))
    idx_map = log_post.argmax(dim=-1)
    h_hard = cb_vq[idx_map]
    if kv_soft or dec_soft:
        post_p = F.softmax(log_post, dim=-1)
        h_soft = post_p @ cb_vq
    else:
        h_soft = h_hard
    return idx_map, (h_soft if kv_soft else h_hard), (h_soft if dec_soft else h_hard)
