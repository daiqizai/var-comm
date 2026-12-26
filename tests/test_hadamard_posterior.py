import pytest
import torch

from nr_soft_ddcm.hadamard_posterior import (
    dense_posterior,
    fwht_lastdim,
    fwht_posterior,
    hadamard_soft_posterior_from_llrs,
    int_to_bits_lsb,
    z_gamma,
)


@pytest.mark.parametrize("width", [1, 4, 8, 10])
def test_proposition_1(width):
    rng = torch.Generator().manual_seed(42)
    llr = torch.randn(3, 5, width + 1, generator=rng) * 3
    idx, sign = llr[..., :-1], llr[..., -1]
    mean, _, mass = hadamard_soft_posterior_from_llrs(idx, sign)
    dense = dense_posterior(idx, sign)
    for result in (mean, fwht_posterior(idx, sign), z_gamma(idx, sign, 0)):
        assert (result - dense).abs().max().item() < 1e-5
    torch.testing.assert_close(mass, llr.abs().sigmoid().prod(-1))
    torch.testing.assert_close(fwht_lastdim(fwht_lastdim(mean)), mean, atol=1e-6, rtol=1e-5)


def test_proposition_2_by_enumeration():
    k = 16
    llr = torch.randn(7, 5, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    llr[0] = 0
    idx, sign = llr[:, :-1], llr[:, -1]
    mean, rho, _ = hadamard_soft_posterior_from_llrs(idx, sign)
    energy = sign.div(2).tanh().square() * (1 + idx.div(2).tanh().square()).prod(-1)
    torch.testing.assert_close(mean.square().sum(-1), energy)
    torch.testing.assert_close(k * rho.square(), energy)

    # Evaluate the conditional risk independently over all 2K signed atoms.
    labels = int_to_bits_lsb(torch.arange(2 * k), 5)
    rows = labels[:k, :-1]
    atoms = (1 - 2 * ((labels[:, :-1] @ rows.T + labels[:, -1:]) % 2)).double()
    probability = ((1 - 2 * labels) * llr[:, None, :]).sigmoid().prod(-1)
    hard = atoms[probability.argmax(1)]
    torch.testing.assert_close(z_gamma(idx, sign, 1), hard)
    previous = energy
    for gamma in (0, 0.125, 0.5, 0.75, 1):
        estimate = z_gamma(idx, sign, gamma)
        torch.testing.assert_close(estimate, torch.lerp(mean, hard, float(gamma)))
        mse = ((estimate[:, None] - atoms).square().sum(-1) * probability).sum(-1)
        torch.testing.assert_close(mse, k - energy + gamma**2 * (hard - mean).square().sum(-1))
        restored = estimate.square().sum(-1)
        assert (restored >= previous - 1e-12).all()
        previous = restored
