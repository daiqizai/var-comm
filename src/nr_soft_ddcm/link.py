"""Three-stage packet transport and one optional incremental-redundancy round."""

import numpy as np

from .ldpc_3gpp import LDPCBlock, apply_calib_model
from .phy_ofdm_3gpp import demap, fade, qpsk, rayleigh_qpsk

SLOT, HARQ, RGB = 6144, 1024, 3 * 512 * 512
UEP, UNIFORM = (2688, 2048, 1408), (2048,) * 3


def blocks_for(payload, allocation, lib):
    blocks = [LDPCBlock(payload, n, lib) for n in allocation]
    assert len(blocks) == 3 and sum(b.E for b in blocks) == 2 * SLOT
    return blocks


def encode_slot(bits, blocks):
    return np.concatenate([b.encode_batch(bits[:, s]) for s, b in enumerate(blocks)], axis=1)


def decode_slot(llrs, blocks, fit, model="M3_Syndrome_Dispersion"):
    channels = np.split(llrs, np.cumsum([b.E for b in blocks])[:-1], axis=1)
    dec = [b.decode_with_syndrome_batch(c) for b, c in zip(blocks, channels)]
    post = np.stack([apply_calib_model(model, fit, d) for d in dec], 1)
    return channels, post, np.column_stack([d["crc_ok"] for d in dec])


def retransmit(bits, blocks, initial, targets, snr, seed, fit):
    """One target per image. A negative target means ACK. Preserve each arm's RV0 state."""
    channels, first_post, first_ok = initial
    post, ok = first_post.copy(), first_ok.copy()
    for i in np.flatnonzero(targets >= 0):
        s = targets[i]
        assert not first_ok[i, s]
        # Independent round, paired by original image index even for disjoint NACK sets.
        rng = np.random.default_rng([seed, int(i), 2])
        rv2 = blocks[s].encode_rv2(bits[i, s])
        joint = blocks[s].combine(channels[s][i], demap(*fade(qpsk(rv2), snr, rng)))
        post[i, s] = apply_calib_model("M3_Syndrome_Dispersion", fit, joint)[0]
        ok[i, s] = joint["crc_ok"][0]
    return post, ok, targets >= 0


def transmit_stages(stage_bits, blocks_3, snr_db, seed, tau_app):
    """Scalar Cal16 calibration on failed blocks, saturated hard decisions on success."""
    coded = encode_slot(stage_bits, blocks_3)
    if coded.shape[1] != SLOT * 2:
        raise ValueError("Expected one 6144-RE QPSK slot")
    channel = rayleigh_qpsk(coded, snr_db, seed)
    _, app, ok = decode_slot(channel, blocks_3, {"M1_tau0": tau_app}, "M1_Scalar")
    return app, ok
