"""Unit tests verifying Propositions 3.1 & 3.2, 64x64 QAP lattice bijection, and Dual-Path manifold properties."""

from __future__ import annotations

import numpy as np
import torch

from dualpath_qam import (
    app_llrs_to_vq_loglik,
    build_3gpp_64qam_bit_tables,
    build_codebook_index_maps,
    build_square_16qam_gray,
    build_square_64qam_gray,
    centered_posterior_norm_ratio,
    compute_1step_qam_neighbor_distortion,
    dualpath_token_routing,
    pack_tokens_to_bits,
    posterior_risk_decomposition,
    simulate_64qam_channel_loglik,
)


def test_constellation_unit_energy_and_4096_bijection_invertibility() -> None:
    c64, _ = build_square_64qam_gray("cpu")
    c16 = build_square_16qam_gray("cpu")
    assert abs(float(c64.square().sum(dim=-1).mean().item()) - 1.0) < 1e-6
    assert abs(float(c16.square().sum(dim=-1).mean().item()) - 1.0) < 1e-6

    cu, btab = build_3gpp_64qam_bit_tables(c64)
    assert cu.shape == (64, 2) and btab.shape == (64, 6)
    assert abs(float(cu.square().sum(dim=-1).mean().item()) - 1.0) < 1e-6

    # Exhaustive 64-label verification against 3GPP TS 38.211 Section 5.1.5 closed-form Eq. (5.1.5-1)
    inv_sqrt42 = 1.0 / np.sqrt(42.0)
    for u in range(64):
        b = [(u >> (5 - k)) & 1 for k in range(6)]
        s = [1.0 - 2.0 * bit for bit in b]
        exp_i = s[0] * (4.0 - s[2] * (2.0 - s[4])) * inv_sqrt42
        exp_q = s[1] * (4.0 - s[3] * (2.0 - s[5])) * inv_sqrt42
        assert abs(float(cu[u, 0].item()) - exp_i) < 1e-6
        assert abs(float(cu[u, 1].item()) - exp_q) < 1e-6
    # Specific spot-check: 000000 -> (+3 + 3j)/sqrt(42), 001111 -> (+7 + 7j)/sqrt(42)
    assert abs(float(cu[0b000000, 0].item()) - 3.0 * inv_sqrt42) < 1e-6
    assert abs(float(cu[0b001111, 0].item()) - 7.0 * inv_sqrt42) < 1e-6

    # Create structured 4096x32 synthetic codebook with cluster geometry -> verify Const2D slashes 1-step QAM distortion!
    rng = np.random.default_rng(123)
    centers = rng.standard_normal((64, 32)) * 2.0
    cb = (centers[:, None, :] + rng.standard_normal((64, 64, 32)) * 0.4).reshape(4096, 32).astype(np.float32)
    # Shuffle codebook order randomly to mimic unaligned pretrained VQVAE indices
    perm_rand = rng.permutation(4096)
    cb = cb[perm_rand]

    maps = build_codebook_index_maps(cb, sym1_swaps=3000, sym2_swaps=1000)
    for mname, (enc, dec) in maps.items():
        assert len(np.unique(enc)) == 4096 and len(np.unique(dec)) == 4096
        assert np.array_equal(dec[enc], np.arange(4096))
        assert np.array_equal(enc[dec], np.arange(4096))

    d_nat = compute_1step_qam_neighbor_distortion(cb, maps["native"][1])["avg_1step_sq_err"]
    d_c2d = compute_1step_qam_neighbor_distortion(cb, maps["const2d_64x64"][1])["avg_1step_sq_err"]
    assert d_c2d < 0.55 * d_nat


def test_proposition_3_1_risk_decomposition_and_centered_norm_bounds() -> None:
    torch.manual_seed(31)
    cb_grid = torch.randn(64, 64, 32, dtype=torch.float64)
    raw = torch.rand(64, 64, dtype=torch.float64)
    p_ab = raw / raw.sum()
    r_tot, r_1, r_2 = posterior_risk_decomposition(cb_grid, p_ab)
    assert abs(r_tot - (r_1 + r_2)) < 1e-9

    # Jensen norm ratio lies in [0, 1], approaches 0 under uniform posterior, and beats Native under Const2D at 12 dB!
    rng = np.random.default_rng(77)
    centers = rng.standard_normal((64, 32)) * 2.2
    cb_np = (centers[:, None, :] + rng.standard_normal((64, 64, 32)) * 0.35).reshape(4096, 32)[rng.permutation(4096)].astype(np.float32)
    maps = build_codebook_index_maps(cb_np, sym1_swaps=2500, sym2_swaps=800)
    cb_t = torch.from_numpy(cb_np)
    c64, _ = build_square_64qam_gray("cpu")
    toks = torch.randint(0, 4096, (16, 32))

    enc_nat, dec_nat = torch.from_numpy(maps["native"][0]), torch.from_numpy(maps["native"][1])
    enc_c2d, dec_c2d = torch.from_numpy(maps["const2d_64x64"][0]), torch.from_numpy(maps["const2d_64x64"][1])

    lp1_n, lp2_n = simulate_64qam_channel_loglik(enc_nat[toks], c64, snr_db=12.0, fading="rayleigh_block", seed=5)
    lp1_c, lp2_c = simulate_64qam_channel_loglik(enc_c2d[toks], c64, snr_db=12.0, fading="rayleigh_block", seed=5)
    eta_nat = centered_posterior_norm_ratio(cb_t, dec_nat, lp1_n, lp2_n)
    eta_c2d = centered_posterior_norm_ratio(cb_t, dec_c2d, lp1_c, lp2_c)
    assert 0.0 <= eta_nat <= 1.0 and 0.0 <= eta_c2d <= 1.0
    assert eta_c2d > eta_nat + 0.15


def test_proposition_3_2_dualpath_off_codebook_convex_hull_and_mmse_optimality() -> None:
    """Verify Proposition 3.2:
    1) Unit-sphere codebook vectors are extreme points -> non-degenerate soft expectation lies strictly off-codebook;
    2) Dual-Path keeps `h_kv` strictly on-codebook while `h_dec` achieves strictly lower conditional expected MSE!
    """
    torch.manual_seed(99)
    cb = torch.nn.functional.normalize(torch.randn(4096, 32), dim=-1)  # every point is an extreme point of conv(E)!
    ch_ll = torch.randn(8, 16, 4096) * 1.8
    var_logits = torch.randn(8, 16, 4096) * 1.2

    idx_map, h_kv, h_dec = dualpath_token_routing(ch_ll, var_logits, cb, prior_weight=0.8, kv_soft=False, dec_soft=True)

    # 1) KV path is 100% on-codebook (min distance to codebook == 0), while Soft-Dec path is strictly off-codebook (> 0)!
    dist_kv = (h_kv.unsqueeze(2) - cb[None, None, :, :]).norm(dim=-1).amin(dim=-1)
    dist_dec = (h_dec.unsqueeze(2) - cb[None, None, :, :]).norm(dim=-1).amin(dim=-1)
    assert float(dist_kv.max().item()) < 1e-6
    assert float(dist_dec.min().item()) > 1e-3

    # 2) Orthogonality Eq. (3.18): E[||e - h_kv||^2 | G] == E[||e - h_dec||^2 | G] + ||h_kv - h_dec||^2
    post_p = torch.softmax(ch_ll + 0.8 * torch.log_softmax(var_logits, dim=-1), dim=-1)
    risk_soft = (post_p * (cb[None, None, :, :] - h_dec.unsqueeze(2)).square().sum(dim=-1)).sum(dim=-1)
    risk_hard = (post_p * (cb[None, None, :, :] - h_kv.unsqueeze(2)).square().sum(dim=-1)).sum(dim=-1)
    gap = (h_kv - h_dec).square().sum(dim=-1)
    assert torch.allclose(risk_hard, risk_soft + gap, atol=1e-5)

    # 3) Bit serialization & factorized APP-LLR inversion check
    toks = torch.randint(0, 4096, (4, 91))
    enc_id = torch.arange(4096)
    bits = pack_tokens_to_bits(toks)
    high_conf_llrs = (1.0 - 2.0 * bits.astype(np.float32)) * 25.0
    vq_ll = app_llrs_to_vq_loglik(high_conf_llrs, enc_id, tau_app=1.0)
    assert torch.equal(vq_ll.argmax(dim=-1), toks)
