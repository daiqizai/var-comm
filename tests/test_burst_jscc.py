"""Unit tests verifying Propositions 1.1 & 1.2, energy conservation, Parseval ICI identity, and Rapp SSPA."""

from __future__ import annotations

import math
import numpy as np
import torch

from burst_jscc import (
    apply_block_hadamard_real,
    apply_rapp_sspa,
    complex_to_real_unit,
    cp_ofdm_modulate,
    empirical_kurtosis,
    fwht_lastdim,
    generate_multipath_and_async_burst,
    invert_block_hadamard_real,
    pass_multipath_time_domain,
    pre_fft_complex_mad_bayes_mmse,
    real_to_complex_unit,
    strip_cp,
)


def test_fwht_and_ofdm_unit_energy_and_invertibility() -> None:
    torch.manual_seed(42)
    x = torch.randn(8, 2048) / math.sqrt(2.0)
    perm = torch.randperm(2048)
    inv_perm = torch.argsort(perm)
    s = apply_block_hadamard_real(x, block_L=256, perm_pre=perm)
    x_rec = invert_block_hadamard_real(s, block_L=256, inv_perm_pre=inv_perm)
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert abs(float(s.square().mean() / x.square().mean()) - 1.0) < 1e-6

    sc = real_to_complex_unit(s)
    X_fd = sc.reshape(8, 4, 256)
    x_cp = cp_ofdm_modulate(X_fd, n_cp=16)
    x_body = strip_cp(x_cp, n_sym=4, n_fft=256, n_cp=16)
    assert abs(float(x_body.abs().square().mean() / X_fd.abs().square().mean()) - 1.0) < 1e-5
    assert torch.allclose(complex_to_real_unit(sc), s, atol=1e-6)


def test_proposition_1_1_kurtosis_scaling_law() -> None:
    """Verify Proposition 1.1: under i.i.d. heavy-tailed inputs, (kappa_L - 3) == (kappa_1 - 3) / L."""
    torch.manual_seed(2026)
    # Laplace-like heavy-tailed samples (theoretical kurtosis = 6.0, excess kurtosis = 3.0)
    u1 = torch.distributions.Laplace(0.0, 1.0).sample((64, 4096))
    k1 = empirical_kurtosis(u1)
    assert k1 > 5.4
    for L in (4, 16, 64, 256):
        uL = fwht_lastdim(u1.reshape(64, 4096 // L, L)).reshape(64, 4096)
        kL = empirical_kurtosis(uL)
        pred = 3.0 + (k1 - 3.0) / float(L)
        assert abs(kL - pred) < 0.12, f"L={L}: empirical={kL:.3f} vs theoretical={pred:.3f}"


def test_proposition_1_2_complex_median_and_parseval_ici_identity() -> None:
    """Verify Proposition 1.2:
    1) median(|y|^2) / ln(2) -> V for CN(0, V)
    2) Diagonal time-domain weighting W induces uniform diagonal mean(w) and off-diagonal row energy Var_t(w_t).
    """
    torch.manual_seed(99)
    V_true = 2.75
    n_samples = 200_000
    y = torch.complex(torch.randn(n_samples), torch.randn(n_samples)) * math.sqrt(0.5 * V_true)
    v_hat = float(y.abs().square().median().item()) / math.log(2.0)
    assert abs(v_hat - V_true) / V_true < 0.015

    N = 64
    w = torch.rand(N, dtype=torch.float64)
    n_idx = torch.arange(N, dtype=torch.float64)
    F = torch.exp(-2j * math.pi * n_idx[:, None] * n_idx[None, :] / N) / math.sqrt(float(N))
    A = F @ torch.diag(w.to(torch.complex128)) @ F.conj().T

    w_bar = float(w.mean().item())
    var_w = float(((w - w.mean()).square().mean()).item())
    diag_vals = torch.diag(A).real
    assert torch.allclose(diag_vals, torch.full_like(diag_vals, w_bar), atol=1e-10)

    off_diag_mask = ~torch.eye(N, dtype=torch.bool)
    row_ici = A.abs().square().masked_select(off_diag_mask).reshape(N, N - 1).sum(dim=-1)
    assert torch.allclose(row_ici, torch.full_like(row_ici, var_w), atol=1e-10)


def test_end_to_end_burst_suppression_and_sspa_calibration() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(7)
    x_clean = torch.randn(4, 32768) / math.sqrt(2.0)
    perm_p = torch.randperm(32768)
    inv_p = torch.argsort(perm_p)
    s_had = apply_block_hadamard_real(x_clean, 256, perm_p)
    from burst_jscc import standard_fd_mmse
    perm_sub = torch.randperm(16384)
    inv_sub = torch.argsort(perm_sub)
    X_fd = real_to_complex_unit(s_had)[:, perm_sub].reshape(4, 64, 256)
    x_cp = cp_ofdm_modulate(X_fd, n_cp=16)

    # Fixed calibration gain on SSPA preserves ensemble radiated power ~ 1.0
    x_pa_cal, g_fixed = apply_rapp_sspa(x_cp[:2], ibo_db=4.0, fixed_post_gain=None)
    x_pa_tst, _ = apply_rapp_sspa(x_cp[2:], ibo_db=4.0, fixed_post_gain=g_fixed)
    assert abs(float(x_pa_cal.abs().square().mean()) - 1.0) < 1e-4
    assert abs(float(x_pa_tst.abs().square().mean()) - 1.0) < 0.03

    h_taps, H_fd, n_td, j_td, n0 = generate_multipath_and_async_burst(
        4, snr_bg_db=15.0, p_burst=0.20, sir_active_db=-18.0, seed=123, device=dev
    )
    y_body = strip_cp(pass_multipath_time_domain(x_cp, h_taps) + n_td + j_td)
    X_van = standard_fd_mmse(y_body, H_fd, n0)
    x_van = invert_block_hadamard_real(complex_to_real_unit(X_van.reshape(4, 16384)[:, inv_sub]), 256, inv_p)
    mse_van = float((x_van - x_clean).square().mean().item())

    X_hat, _ = pre_fft_complex_mad_bayes_mmse(y_body, H_fd, n0)
    x_rec = invert_block_hadamard_real(complex_to_real_unit(X_hat.reshape(4, 16384)[:, inv_sub]), 256, inv_p)
    mse_prop = float((x_rec - x_clean).square().mean().item())
    assert mse_van > 3.0
    assert mse_prop < 0.25 and mse_prop < 0.05 * mse_van
