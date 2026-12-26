import numpy as np
import pytest

from nr_soft_ddcm.ldpc_3gpp import LDPCBlock, apply_calib_model


@pytest.mark.parametrize(
    "payload,n_re,q,bg,poly",
    [(1408, 2048, 2, 2, "16"), (4608, 4096, 2, 1, "24A"), (1408, 1024, 4, 2, "16")],
)
def test_round_trip_and_lifted_checks(payload, n_re, q, bg, poly):
    block = LDPCBlock(payload, n_re, q=q)
    assert (block.bg, block.poly) == (bg, poly)
    bits = np.random.default_rng(123).integers(0, 2, (2, payload), dtype=np.uint8)
    full = 1.0 - 2 * block.encode_full(bits[0])
    assert block.compute_full_syndrome_fraction(full) == 0
    full[0] *= -1  # flip a normally punctured systematic variable
    assert block.compute_full_syndrome_fraction(full) > 0
    decoded = block.decode_with_syndrome_batch(25.0 * (1.0 - 2 * block.encode_batch(bits)))
    assert decoded["crc_ok"].all()
    assert not decoded["eta_synd"].any()
    np.testing.assert_array_equal(decoded["hard"], bits)


def test_rv2_recovery_at_minus_two_db():
    block = LDPCBlock(1408, 2048)
    assert block.Z == 144
    offset = 25 * block.Z
    # Remove the 2Z puncture and undo the QPSK bit interleaver.
    indices = (block.v_idx_rv2 - 2 * block.Z).reshape(-1, 2).T.flatten()
    np.testing.assert_array_equal(indices, np.arange(offset, offset + 2048))
    rng = np.random.default_rng(13)
    bits = rng.integers(0, 2, block.A)

    def observe(coded):
        # Coherent unit-gain QPSK, one real noise sample per bit after sqrt(2) rescaling.
        n0 = 10**0.2
        return 2 * (1.0 - 2 * coded + rng.normal(0, np.sqrt(n0), len(coded))) / n0

    rv0 = observe(block.encode_batch(bits[None])[0])
    rv2 = observe(block.encode_rv2(bits))
    initial = block.decode_with_syndrome_batch(rv0[None])
    assert not initial["crc_ok"][0] and initial["eta_synd"][0] > 0
    assert np.any(initial["hard"][0] != bits)
    final = block.combine(rv0, rv2)
    assert final["crc_ok"][0] and final["eta_synd"][0] == 0
    np.testing.assert_array_equal(final["hard"][0], bits)


def test_crc_gates_calibration():
    fit = dict(M1_tau0=0.5, M2_weights_a0_a1_az=[0, -1, 0], M3_weights_b0_b1_b2_bz=[0, -1, -2, 0])
    raw = np.array([[-2.0, 2.0], [-2.0, 2.0]])
    dec = dict(
        raw_app=raw,
        hard=raw < 0,
        crc_ok=np.array([True, False]),
        eta_synd=np.array([0.0, 0.2]),
        mean_abs_l=np.array([2.0, 2.0]),
    )
    for model, scale in zip(
        ("M0_Uncalibrated", "M1_Scalar", "M2_Syndrome", "M3_Syndrome_Dispersion"),
        (1, 0.5, np.exp(-0.2), np.exp(-0.4)),
    ):
        result = apply_calib_model(model, fit, dec)
        np.testing.assert_allclose(result[0], [-36, 36])
        np.testing.assert_allclose(result[1], raw[1] * scale)
