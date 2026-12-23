"""Asset-free Step 1 invariants. Run in the Track A environment."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import run_step1_v3_validation as run
import wlda_bussgang_v3 as v

CPU = torch.device("cpu")


def test_triangle_and_quantiles():
    powers = v.quantile_powers()
    assert np.all(np.diff(powers) > 0) and powers.max() <= 1.98
    for u in (powers, [0, 0, 2, 2], [.25, .75, 1, 2], [1]*4):
        assert abs(np.dot(u, np.exp(2j*v.co_phases(u)))) < 1e-7
    with pytest.raises(ValueError):
        v.co_phases([.2, .3, 1., 2.5])
    for r in [1, 2, 4, 8]:
        p = v.pilots(False, r, CPU)
        torch.testing.assert_close(p.abs().square().mean(-1), torch.ones(16))
        if r > 1:
            assert p.square().mean(-1).abs().max() < 1e-6


@pytest.mark.parametrize("k,r", [(32, 1), (64, 2), (96, 4), (32, 8)])
def test_unitary_packet(k, r):
    z = torch.randn(2, k, 16, 32)
    s, amp, meta = v.om.pack_kch_to_frames(z, k, r)
    t, a, g = v.pack(z, k, r)
    assert torch.equal(s.abs(), t.abs()) and torch.equal(s, v.rotate(t, True))
    assert torch.equal(a, amp) and g == meta
    sigma = torch.rand_like(s.real)
    actual = v.unpack(t, sigma, a, g)
    expected = v.om.unpack_frames_to_kch(s, sigma, amp, meta)
    assert all(torch.equal(u, w) for u, w in zip(actual, expected))


@pytest.mark.parametrize("r", [1, 2, 4, 8])
def test_step_zero_and_detached_readout(r):
    model = v.FastWLDABussgangFrontendV3()
    p = v.pilots(False, r, CPU).expand(3, -1, -1)
    yp = (p+.2*p.conj()+.1*torch.randn_like(p)).requires_grad_()  # keep sigma above its floor
    x = torch.randn(3, 16, 252, dtype=torch.complex64, requires_grad=True)
    y = x+.2*x.conj()
    output = model(p, yp, y)
    anchor = v.wl_anchor(p, yp, y, *model.tau)
    assert torch.equal(output["s_hat"], anchor["s_lmmse_adaptive"]+anchor["ds_wl_raw"])
    assert anchor["ds_wl_raw"].abs().mean() > 0
    assert output["c_op"].shape == (3, 8, 192)
    assert output["c_global"].shape == (3, 128)
    assert output["c_sb"].shape == (3, 16, 128)
    (output["sigma_sym"].mean()+output["sigma_ch"].mean()).backward()
    assert yp.grad is None and x.grad is None
    assert all(p.grad is None for k, p in model.named_parameters() if not k.startswith("unc."))
    assert model.unc[-1].bias.grad.abs().max() > 0
    output["s_hat"].abs().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(yp.grad).all()


def test_noise_dof_and_smoothing():
    torch.manual_seed(777)
    for r in (2, 3, 4, 8):
        p = torch.polar(torch.ones(16, r), torch.arange(r)*torch.pi/r).expand(1024, -1, -1)
        y = p+.3*torch.randn_like(p)
        o = v.wl_anchor(p, y, y, .02, .04)
        assert abs(float(o["n0_wl"].mean())-.09) < .003
    p = v.pilots(False, 4, CPU).unsqueeze(0)
    phase = torch.exp(1j*torch.arange(16).square().view(1, 16, 1))
    assert v.wl_anchor(p, p*phase, p, .02, .04)["blend"].item() == 0
    assert v.wl_anchor(p, p, p, .02, .04)["blend"].item() == 1


def test_gaussian_quadrature():
    rng = np.random.default_rng(987)
    for total in (4, 64):
        u = rng.exponential(size=(50000, total))
        u = (total*u/u.sum(axis=1, keepdims=True))[:, :4]
        def fn(x):
            return run.gain(x, "Rapp", 1)
        x = (u*fn(u)).sum(1)/u.sum(1)
        mu, var, inv = run.gaussian_ls(fn, total)
        assert abs(mu-x.mean()) < .003
        assert abs(var-x.var()) < .002
        assert abs(inv-(1/u.sum(1)).mean()) < .004


def test_mirror_and_unitary_ofdm():
    x = torch.randn(2, 16, 256, dtype=torch.complex64)
    mu, nu = run.iq_coefficients(20)
    assert abs(abs(mu/nu)**2-100) < 1e-5
    y = torch.fft.ifft(x, dim=1, norm="ortho")
    actual = torch.fft.fft(mu*y+nu*y.conj(), dim=1, norm="ortho")
    torch.testing.assert_close(actual, mu*x+nu*x.flip(1).roll(1, 1).conj())


def test_chu_dual_domain():
    p = v.pilots(False, 4, CPU)
    ratio = p.conj().square().sum(-1).abs()/p.abs().square().sum(-1)
    assert ratio.max() < 1e-7
    x = torch.fft.ifft(p, dim=0, norm="ortho")
    assert (x.abs()-torch.tensor(v.quantile_powers()).sqrt()).abs().max() < 1e-6
    for pa in (lambda t: run.nonlinear(t, "Rapp", 1),
               lambda t: t*v.saleh_gain(t.abs().square(), 1)):
        assert (torch.fft.fft(pa(x), dim=0, norm="ortho")-pa(p)).abs().max() < 1e-6
    for ibo in (0, 1, 3, 6):
        assert v.saleh_gain(0., ibo) == 1


def test_gate_protected_smoothing():
    gen = torch.Generator().manual_seed(1002)
    p = v.pilots(False, 4, CPU).expand(512, -1, -1)
    x = torch.randn(512, 16, 252, dtype=torch.complex64, generator=gen)
    tx = torch.cat([p, x/x.abs().square().mean((1, 2), keepdim=True).sqrt()], -1)
    for name, snr in [("multipath_mismatch", 4), ("iq_phasenoise", 10)]:
        y, _ = v.om.apply_literature_named_channel(tx, name, snr_db=snr, generator=gen)
        a = v.wl_anchor(p, y[..., :4], y[..., 4:], .02483233, .04966466)
        blend = a["blend"].mean()
        assert blend > .90 if snr == 4 else blend < .02
        e = a["err"]
        expected = 10*torch.log10(((1-e).clamp_min(1e-4)/e).mean(-1))
        torch.testing.assert_close(a["snr"], expected.clamp(-2, 18))
