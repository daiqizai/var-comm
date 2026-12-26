"""Small, deterministic integration checks that do not download model weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nr_soft_ddcm.ddcm_trajectory import SCHEDULES, Trajectory, reconstruct_from_post_llrs
from nr_soft_ddcm.metrics import paired_bootstrap_ci
from nr_soft_ddcm.phy_ofdm_3gpp import (
    Wideband3GPPNRChannel,
    air_interface_nr_mimo,
    build_3gpp_qam_constellation,
    build_nr_type1_dmrs_positions,
    demap_heteroscedastic_logsumexp_llrs,
    rayleigh_16qam,
    rayleigh_qpsk,
    wiener_2d_estimate_nr_channel,
)


@pytest.mark.parametrize(
    "spec,payload", list(zip(SCHEDULES, [1408, 1280, 960, 1152])) + [((9, 7, 16), 411)]
)
def test_clean_trajectory_mirrors_encoder(spec, payload):
    # Isolate packetization and trajectory dynamics with a zero noise predictor.
    def predictor(x, times, encoder_hidden_states):
        return SimpleNamespace(sample=torch.zeros_like(x))

    class Schedule:
        alphas_cumprod = torch.linspace(1.0, 0.1, 29)

        def set_timesteps(self, total, device):
            self.timesteps = torch.arange(total, 0, -1, device=device)

    vae = SimpleNamespace(
        config=SimpleNamespace(scaling_factor=1.0),
        encode=lambda x: SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: x)),
    )
    traj = Trajectory((vae, predictor, torch.zeros(1, 1, 1), Schedule()), spec)
    images = torch.rand(1, 4, 64, 64, generator=torch.Generator().manual_seed(42))
    bits, clean = traj.encode(images)
    assert bits.shape == (1, 3, payload)
    post = 36.0 * (1.0 - 2 * bits)
    rx = reconstruct_from_post_llrs(
        post,
        predictor,
        traj.emb,
        traj.alpha,
        traj.ts,
        active=traj.active,
        blocks=traj.m,
        gamma_rdp=0.75,
    )
    torch.testing.assert_close(rx, clean, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("q,channel", [(2, rayleigh_qpsk), (4, rayleigh_16qam)])
def test_constellation_and_paired_channel(q, channel):
    points, labels = build_3gpp_qam_constellation(q)
    assert np.mean(abs(points) ** 2) == pytest.approx(1.0)
    bits = labels.reshape(1, -1)
    np.testing.assert_array_equal(channel(bits, 60, 101) < 0, bits)
    np.testing.assert_array_equal(channel(bits, 1, 101), channel(bits, 1, 101))
    y = points[None, :, None] * np.array([1.0, 0.6j])
    h = np.broadcast_to([1.0, 0.6j], y.shape)
    variance = np.linspace(0.01, 0.1, len(points))[None]
    actual = demap_heteroscedastic_logsumexp_llrs(y, h, 0.25, variance, q, points, labels)
    v = 0.25 + variance.T * abs(points) ** 2
    d = abs(y[0, :, None, :] - h[0, :, None, :] * points[None, :, None]) ** 2
    likelihood = np.exp(-d.sum(-1) / v) / v**2
    expected = np.log(likelihood @ (1 - labels)) - np.log(likelihood @ labels)
    np.testing.assert_allclose(actual.reshape(-1, q), expected.clip(-45, 45), atol=2e-5)


def test_tdlc_dmrs_wiener():
    channel = Wideband3GPPNRChannel(nt=2, nr=2, n_prb=3, device="cpu")
    assert channel.num_taps == 24
    rng = torch.Generator().manual_seed(202)
    cb = channel.sample_batch(2, snr_db=25.0, velocity_kmh=60.0, generator=rng)
    pilots, data = build_nr_type1_dmrs_positions()
    assert pilots == [[2], [11]] and len(data) == 12
    symbols = torch.ones((2, 2, 12, 3, 12), dtype=torch.complex64)
    rx = air_interface_nr_mimo(symbols, cb["h_sc"], cb["n0"], pilots, data, generator=rng)
    estimate, selected, error = wiener_2d_estimate_nr_channel(rx)
    assert estimate.shape == cb["h_sc"].shape
    torch.testing.assert_close(estimate[:, data], selected)
    assert ((error > 0) & (error <= 0.5)).all()
    truth = cb["h_sc"][:, data] / np.sqrt(2)
    assert (selected - truth).abs().square().mean() < truth.abs().square().mean()


def test_paired_resampling_preserves_per_image_offsets():
    x = np.arange(24) ** 2
    result = paired_bootstrap_ci(x + 3, x)
    assert result["ci95_low"] == result["mean"] == result["ci95_high"] == 3
