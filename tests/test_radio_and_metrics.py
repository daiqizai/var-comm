"""CPU integration checks for the radio and baseline implementations."""
import numpy as np
import torch

from kronecker_rae import phy_ofdm_3gpp as phy
from kronecker_rae.ldpc import SoftNR3GPPLDPCBlock, load_ldpc_c_lib
from kronecker_rae.metrics import paired_bootstrap_ci, batch_msssim


def test_nr_clean_round_trip():
    library = load_ldpc_c_lib()
    rng = np.random.default_rng(11)
    for size, budget in [(512, 1024), (2664, 2048)]:
        block = SoftNR3GPPLDPCBlock(size, budget, library)
        bits = rng.integers(0, 2, size=(2, size), dtype=np.uint8)
        coded = block.encode_batch(bits)
        _, hard, crc = block.decode_soft_batch(25. * (1 - 2. * coded))
        assert crc.all()
        np.testing.assert_array_equal(hard, bits)


def test_dual_dmrs():
    channel = phy.Wideband3GPPNRChannel(nr=2, device="cpu")
    cb = channel.sample_batch(2, snr_db=4., velocity_kmh=60.)
    pilots, data = phy.build_nr_type1_dmrs_positions()
    assert pilots == [[2], [11]] and len(data) == 12
    tx = torch.ones(2, 1, 12, 29, 12, dtype=torch.complex64)
    obs = phy.air_interface_nr_mimo(tx, cb["h_sc"], cb["n0"], pilots, data)
    full, est, err = phy.wiener_2d_estimate_nr_channel(obs)
    assert full.shape == cb["h_sc"].shape
    assert est.shape == (2, 12, 29, 12, 2, 1)
    assert (err > 0).all() and (err < 1).all()
    assert (est - cb["h_sc"][:, data]).abs().square().mean() < .5


def test_single_dmrs():
    h, est, err, noise, n0 = phy.single_dmrs_tdlc(4, 2, 12, 3, "cpu")
    assert h.shape == est.shape == noise.shape == (4, 13*27*12, 2)
    assert len(err) == 4212 and (err > 0).all() and (err < 1).all()
    torch.testing.assert_close(noise.abs().square().mean(), torch.tensor(n0), rtol=.03, atol=0)
    assert abs(err.mean().item() - .109) < .003


def test_paired_bootstrap_and_msssim():
    x = np.arange(40)
    ci = paired_bootstrap_ci(x + 2, x)
    assert ci["ci95_low"] == ci["mean"] == ci["ci95_high"] == 2
    image = torch.rand(2, 3, 64, 64)
    torch.testing.assert_close(batch_msssim(image, image), torch.ones(2))
