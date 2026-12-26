"""Unit tests verifying Propositions 2.1 & 2.2, unit energy across all (tau, rho) & alpha, and Safe-SIC."""

from __future__ import annotations

import math
import numpy as np
import torch

from hda_genbc import (
    analog_lmmse_distortion_theory,
    build_dct_matrix,
    build_radial_frequency_order,
    compose_orthogonal_waveform,
    compose_superposition_waveform,
    compute_fusion_lambda,
    crc_gated_sic_analog_estimate,
    dct2d_pack,
    dct2d_unpack,
    pack_55tokens_to_660bits,
    qpsk_modulate_bits,
    qpsk_mutual_information_bits,
    unpack_660bits_to_ms0to4,
)


def test_dct2d_exact_roundtrip_and_token_bit_bijection() -> None:
    torch.manual_seed(11)
    f_lat = torch.randn(6, 32, 16, 16)
    F16 = build_dct_matrix(16)
    order = build_radial_frequency_order(16)
    x_all, rms = dct2d_pack(f_lat, F16, order, n_real_dims=8192)
    assert abs(float(2.0 * x_all.square().mean().item()) - 1.0) < 1e-5
    f_rec = dct2d_unpack(x_all, rms, F16, order, n_real_dims=8192)
    assert torch.allclose(f_lat, f_rec, atol=1e-4)

    ms = [torch.randint(0, 4096, (6, sz)) for sz in (1, 4, 9, 16, 25)]
    bits = pack_55tokens_to_660bits(ms)
    assert bits.shape == (6, 660)
    ms_rec = unpack_660bits_to_ms0to4(bits)
    for a, b in zip(ms, ms_rec):
        assert torch.equal(a, b)


def test_superposition_and_15_orthogonal_waveforms_unit_energy() -> None:
    rng = np.random.default_rng(2026)
    bits_4096 = rng.integers(0, 2, size=(32, 4096), dtype=np.uint8)
    xd = qpsk_modulate_bits(bits_4096)
    torch.manual_seed(2026)
    F16 = build_dct_matrix(16)
    order = build_radial_frequency_order(16)
    xr_4096, _ = dct2d_pack(torch.randn(32, 32, 16, 16), F16, order, 4096)

    for alpha in (0.50, 0.62, 0.72, 0.82, 0.90):
        x_sup = compose_superposition_waveform(xd, xr_4096, alpha)
        e_c = float(2.0 * x_sup.square().mean().item())
        assert abs(e_c - 1.0) < 1.5e-2

    for tau in (0.25, 0.375, 0.50, 0.625, 0.75):
        d_dig = int(round(tau * 2048)) * 2
        d_ana = 4096 - d_dig
        xd_o = qpsk_modulate_bits(rng.integers(0, 2, size=(32, d_dig), dtype=np.uint8))
        xr_o, _ = dct2d_pack(torch.randn(32, 32, 16, 16), F16, order, d_ana)
        for rho in (0.50, 0.70, 0.85):
            x_orth = compose_orthogonal_waveform(xd_o, xr_o, tau, rho)
            assert x_orth.shape == (32, 4096)
            e_c = float(2.0 * x_orth.square().mean().item())
            assert abs(e_c - 1.0) < 1e-4


def test_proposition_2_1_qpsk_mi_and_high_snr_truncation_floor() -> None:
    assert abs(qpsk_mutual_information_bits(0.0)) < 1e-9
    c_low = qpsk_mutual_information_bits(1.0)
    c_high = qpsk_mutual_information_bits(25.0)
    assert 0.8 < c_low < 1.2
    assert 1.98 < c_high <= 2.001

    # Decaying power spectrum across 8192 DCT modes: full d=4096 superposition beats m_o=2048 orthogonal at high SNR
    idx = np.arange(1, 8193, dtype=np.float64)
    variances = 1.0 / (idx ** 0.85)
    d_sup = analog_lmmse_distortion_theory(variances, m_kept=4096, power_scale_p=0.28, gamma_s=100.0)
    d_orth = analog_lmmse_distortion_theory(variances, m_kept=2048, power_scale_p=0.60, gamma_s=100.0)
    assert d_sup < d_orth


def test_proposition_2_2_qpsk_error_doubling_and_crc_gated_safe_sic() -> None:
    """Verify Eq. (2.18) 2*alpha / 4*alpha ungated SIC error power vs Safe-SIC elimination on C=0."""
    alpha = 0.72
    d_true = qpsk_modulate_bits(np.array([[0, 0]], dtype=np.uint8))  # [+1/sqrt(2), +1/sqrt(2)]
    d_1flip = qpsk_modulate_bits(np.array([[1, 0]], dtype=np.uint8))
    d_2flip = qpsk_modulate_bits(np.array([[1, 1]], dtype=np.uint8))

    err_1 = float(alpha * (d_true - d_1flip).square().sum().item())
    err_2 = float(alpha * (d_true - d_2flip).square().sum().item())
    assert abs(err_1 - 2.0 * alpha) < 1e-6
    assert abs(err_2 - 4.0 * alpha) < 1e-6

    torch.manual_seed(55)
    xr = torch.randn(16, 4096) / math.sqrt(2.0)
    b_tx = np.zeros((16, 4096), dtype=np.uint8)
    xd_tx = qpsk_modulate_bits(b_tx)
    xd_corrupt = qpsk_modulate_bits(np.ones((16, 4096), dtype=np.uint8))  # 100% flipped codeword on failed CRC!
    h = torch.ones_like(xr)
    y = h * compose_superposition_waveform(xd_tx, xr, alpha)
    crc_fail = np.zeros(16, dtype=bool)

    xh_ungated = crc_gated_sic_analog_estimate(y, h, xd_corrupt, crc_fail, alpha, snr_lin=4.0, crc_gated=False)
    xh_safe = crc_gated_sic_analog_estimate(y, h, xd_corrupt, crc_fail, alpha, snr_lin=4.0, crc_gated=True)
    mse_ungated = float((xh_ungated - xr).square().mean().item())
    mse_safe = float((xh_safe - xr).square().mean().item())
    assert mse_safe < 0.25 * mse_ungated

    lam = compute_fusion_lambda(torch.tensor([0.0, 2.2, 22.0]), beta=2.2)
    assert abs(float(lam[0]) - 0.0) < 1e-6 and abs(float(lam[1]) - 0.5) < 1e-6 and float(lam[2]) > 0.90
