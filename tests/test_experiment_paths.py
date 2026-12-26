"""Small end-to-end checks across module boundaries without pretrained weights."""
from types import SimpleNamespace

import pytest
import torch
from zca_rae.dit import DiT
from zca_rae.whitening import Whitener

from kronecker_rae.basis import KroneckerSpatialSpectralChannel, dct_1d
from kronecker_rae.bridge import AnisotropicBridgeCovAlignDiT, ConditionalCovAlignDiT
from kronecker_rae.experiments import rdp, training
from kronecker_rae.lmmse import Slot, rayleigh


def channel(width):
    return KroneckerSpatialSpectralChannel(
        dct_1d(16), torch.eye(width), .5 + torch.rand(16, 16, width),
        torch.randperm(width), torch.rand(width),
    )


@pytest.mark.parametrize("isotropic", [False, True])
def test_adapter_backward(isotropic):
    kron = channel(8)
    a = kron.allocate(8, 4)
    y = torch.randn(3, 256, 8)
    coeff = kron.to_kronecker(y)
    snr = torch.tensor([1., 5., 10.])
    rx, _ = rayleigh(a, coeff, Slot(y, a.b, 0, 121), snr)
    base = DiT(in_dim=8, hidden=32, depth=1, heads=4)
    torch.nn.init.normal_(base.final_layer.linear.weight, std=.02)
    net = ConditionalCovAlignDiT(base)
    if isotropic:
        loss, projected = training.flow_objective(net, kron, y, rx, paired=True)
        target = net.dit.final_layer.linear.lora_B
    else:
        net = AnisotropicBridgeCovAlignDiT(net)
        loss, projected = training.bridge_objective(net, kron, y, coeff, rx)
        target = net.out_gate
    assert projected.shape == y.shape
    loss.backward()
    assert target.grad.abs().sum() > 0
    assert base.input_proj.weight.grad is None


def test_perceptual_gradient_protocol():
    w = Whitener(dict(variant="diag", mu=torch.zeros(3), W=torch.eye(3), W_inv=torch.eye(3)))
    m = SimpleNamespace(
        w=w, rae=SimpleNamespace(decode=lambda z: z.transpose(1, 2).reshape(-1, 3, 4, 4)),
        ev=SimpleNamespace(lpips_fn=lambda a, b: (a-b).square()),
    )
    projected = torch.rand(2, 16, 3, requires_grad=True)
    x = torch.rand(2, 3, 4, 4)
    assert not training.image_loss(m, projected, x).requires_grad
    training.image_loss(m, projected, x, backprop=True).backward()
    assert projected.grad.abs().sum() > 0


@pytest.mark.parametrize("pca", [True, False])
def test_ofdm_permutation_and_ideal_recovery(pca):
    m = SimpleNamespace(kron=channel(768), dev=torch.device("cpu"))
    coeff = torch.randn(2, 16, 16, 768)
    perm = torch.randperm(rdp.DATA_RE)[:rdp.PAYLOAD]
    packet = rdp.pack_slot(m.kron, coeff, perm, pca)
    payload = packet.grid.flatten(1)[:, perm]
    h = torch.ones(2, rdp.PAYLOAD, 2, dtype=torch.complex64)
    rx, reliability = rdp.recover(m, packet, payload[..., None]*h, h, 0., 0., 12.)
    assert reliability["mean"] == 1.
    assert rx[2].count_nonzero() == len(coeff) * 2 * rdp.PAYLOAD
    # Unit-RMS normalization at the transmitter is deliberately unsignalled.
    recovered = rx[1][..., packet.idx].flatten(1)
    original = coeff[..., packet.idx].flatten(1)
    cosine = torch.cosine_similarity(original, recovered)
    torch.testing.assert_close(cosine, torch.ones_like(cosine))
