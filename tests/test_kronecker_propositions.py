"""Numerical checks of Propositions 1–3 with synthetic tokens and a small real DiT."""
import pytest
import torch
from zca_rae.dit import DiT

from kronecker_rae.basis import (
    RECT, STAIR, KroneckerSpatialSpectralChannel, analysis, covariance_eigenbasis,
    dct_1d, dct_2d, rectangular_support, staircase_support, synthesis,
)
from kronecker_rae.bridge import (
    AnisotropicBridgeCovAlignDiT, ConditionalCovAlignDiT,
    posterior_endpoint, sample_anisotropic_posterior_bridge,
)
from kronecker_rae.lmmse import Slot, rayleigh, zero_decode_machine_metrics


def test_parseval():
    f = dct_1d(16, dtype=torch.float64)
    x = torch.randn(32, 12, dtype=f.dtype)
    covariance = x.T @ x
    values, u = covariance_eigenbasis(covariance)
    torch.testing.assert_close(u @ values.diag() @ u.T, covariance)
    for matrix in (u, f, dct_2d(dtype=f.dtype)):
        torch.testing.assert_close(matrix @ matrix.T, torch.eye(len(matrix), dtype=f.dtype))
    y = torch.randn(3, 256, len(u), dtype=f.dtype)
    coeff = analysis(y, f, u)
    torch.testing.assert_close(y, synthesis(coeff, f, u))
    torch.testing.assert_close(y.square().sum(), coeff.square().sum())


def test_dc_is_the_entire_pooled_map():
    spatial = dct_2d(dtype=torch.float64)
    # Each row corresponds to synthesizing a single spatial impulse.
    pooled = spatial.mean(dim=1)
    assert pooled[0] == 1/16
    torch.testing.assert_close(pooled[1:], torch.zeros(255, dtype=pooled.dtype), atol=1e-15, rtol=0)
    # Keeping more detail, even all 255 frequencies, cannot increase pooled rank.
    u = torch.linalg.qr(torch.randn(8, 8, dtype=pooled.dtype)).Q
    for rank in (1, 5, 8):
        dc = pooled[0] * u[:, :rank]
        detail = torch.kron(pooled[1:].view(1, -1), u.contiguous())
        assert torch.linalg.matrix_rank(torch.cat((dc, detail), 1), atol=1e-12) == rank
    tokens = torch.randn(3, 256, 8, dtype=pooled.dtype)
    s = analysis(tokens, dct_1d(16, dtype=pooled.dtype), u)
    torch.testing.assert_close(tokens.mean(1), s[:, 0, 0] @ u.T / 16)


@pytest.mark.parametrize("budget", STAIR)
def test_budget_and_power(budget):
    g, r_sp, r_dc = STAIR[budget]
    order = torch.randperm(768)
    rect = rectangular_support(*RECT[budget], order)
    stair = staircase_support(g, r_sp, r_dc, order)
    assert len(rect.unique()) == len(stair.unique()) == 2 * budget
    torch.testing.assert_close(stair[:r_dc], order[:r_dc])
    assert (stair[r_dc:] >= 768).all()
    assert (g*g - 1)*r_sp + r_dc == 2*budget
    kron = KroneckerSpatialSpectralChannel(
        dct_1d(16), torch.eye(768), torch.rand(16, 16, 768), order, torch.rand(768)
    )
    support = kron.allocate(g, r_sp, r_dc)
    torch.testing.assert_close(stair, support.idx)
    torch.testing.assert_close(support.p.mean(), torch.tensor(1.))


def test_zero_gate_identity_and_paired_channel():
    kron = KroneckerSpatialSpectralChannel(
        dct_1d(16), torch.eye(8), torch.ones(16, 16, 8), torch.arange(8), torch.ones(8)
    )
    x = torch.randn(2, 256, 8)
    a = kron.allocate(8, 4, 8)
    slot = Slot(x, a.b, 4, 22)
    assert (slot.h[:, :32] == slot.h[:, :1]).all()
    rx, _ = rayleigh(a, kron.to_kronecker(x), slot, 4)
    assert rx[2].count_nonzero() == 2 * a.b * len(x)
    dit = DiT(in_dim=8, hidden=32, depth=1, heads=4)
    # Use nonzero weights so the identity genuinely depends on out_gate.
    torch.nn.init.normal_(dit.final_layer.linear.weight)
    net = AnisotropicBridgeCovAlignDiT(ConditionalCovAlignDiT(dit))
    assert net.net.cond_token_proj[-1].weight.count_nonzero() == 0
    assert net.net.cond_global_mlp[-1].weight.count_nonzero() == 0
    assert net.net.dit.blocks[0].attn.qkv.lora_A.shape[0] == 16
    assert net.out_gate.count_nonzero() == 0
    for nfe in (0, 1, 6):
        y = sample_anisotropic_posterior_bridge(net, kron, *rx, steps=nfe)
        assert torch.equal(y, rx[0])
    scores = zero_decode_machine_metrics(x, x)
    assert scores["zd_top1_acc"].min() == scores["zd_seg_iou"].min() == 1


@pytest.mark.parametrize("tau", [0., .4, .85, 1.])
def test_posterior_covariance_and_subspace_distortion(tau):
    gen = torch.Generator().manual_seed(19)
    n = 80000
    prior = torch.tensor([1., 2., 3., 4.])
    gamma = torch.tensor([0., .2, .65, 1.])
    v = prior * (1 - gamma)
    kron = KroneckerSpatialSpectralChannel(
        dct_1d(2), torch.eye(1), prior.view(2, 2, 1), torch.arange(1), torch.ones(1)
    )
    mean = (gamma * prior).sqrt() * torch.randn(n, 4, generator=gen)
    clean = mean + v.sqrt() * torch.randn(n, 4, generator=gen)
    tokens = kron.from_kronecker(mean.reshape(n, 2, 2, 1))
    endpoint = posterior_endpoint(kron, tokens, gamma.view(1, 2, 2, 1).expand(n,-1,-1,-1),
                                  tau, generator=gen)
    sample = kron.to_kronecker(endpoint).flatten(1)
    if tau == 1:
        torch.testing.assert_close(sample.T.cov(), prior.diag(), rtol=.02, atol=.04)
    for group in ([0], [1, 2], [0, 2, 3]):
        variance = (sample - mean)[:, group].var(0).sum()
        distortion = (sample - clean)[:, group].square().sum(1).mean()
        torch.testing.assert_close(variance, tau**2 * v[group].sum(), rtol=.02, atol=1e-6)
        torch.testing.assert_close(distortion, (1 + tau**2)*v[group].sum(), rtol=.02, atol=1e-6)
