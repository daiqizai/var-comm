"""The matched filter projects isotropic CSI error onto a single direction."""
import pytest
import torch

from kronecker_rae.lmmse import complex_lmmse


@pytest.mark.parametrize("nr", [1, 2])
def test_directional_cancellation(nr):
    h = torch.tensor([1+2j, 3-1j], dtype=torch.complex128)[:nr]
    y = torch.tensor([.1-2j, .4+.1j], dtype=h.dtype)[:nr]
    p, error, n0 = 1.3, .23, .05
    estimate, gamma = complex_lmmse(y, h, p, error, n0)
    q = h.abs().square().sum()
    # Direct vector LMMSE via the full observation covariance.
    cov = p * h.outer(h.conj()) + (p*error + n0)*torch.eye(nr, dtype=h.dtype)
    w = torch.linalg.solve(cov, p**.5*h)
    torch.testing.assert_close(estimate, w.conj() @ y)
    torch.testing.assert_close(gamma, (w.conj() @ (p**.5*h)).real)
    assert gamma == pytest.approx(float(p*q / (p*q + p*error + n0)))
    assert complex_lmmse(y, torch.zeros_like(h), p, error, n0) == (0, 0)


@pytest.mark.parametrize("nr", [1, 2])
def test_active_mse(nr):
    gen = torch.Generator().manual_seed(520 + nr)

    def cn(width):
        return torch.randn(100000, width, dtype=torch.complex64, generator=gen)

    e, n0 = .28, .06
    h = cn(nr) * (1-e)**.5
    u = cn(1)
    p = torch.linspace(.25, 1.75, len(u))
    y = (h + e**.5 * cn(nr)) * p[:, None].sqrt() * u + n0**.5 * cn(nr)
    aware, gamma = complex_lmmse(y, h, p, e, n0)
    naive, _ = complex_lmmse(y, h, p, 0., n0)
    mse = (aware - u[:, 0]).abs().square().mean()
    assert mse < (naive - u[:, 0]).abs().square().mean()
    torch.testing.assert_close(mse, (1 - gamma).mean(), rtol=.015, atol=0)
