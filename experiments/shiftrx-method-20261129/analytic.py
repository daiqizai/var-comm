"""Matched conventional receiver for the single-user, block-constant 64-QAM link."""
import math

import torch


def analytic_logits(y, pilot, noise_variance, levels, labels, pilot_power, data_amplitude=None):
    """Return log(P(bit=1)/P(bit=0)) in I-MSB-first, then Q-MSB-first order.

    Correlate each block with its public signature to estimate its complex gain.
    Use the configured data amplitude and a uniform 8-PAM prior for demapping.
    Neither the transmitted image's normalization nor its data are RX inputs.
    """
    if y.ndim != 3 or pilot.shape != y.shape[-2:] or not 0 < pilot_power < 1:
        raise ValueError("Expected a complex frame and one public pilot grid")
    pilot_amplitude = math.sqrt(pilot_power)
    if data_amplitude is None:
        data_amplitude = math.sqrt(1.0 - pilot_power)
    pilot_energy = pilot.abs().square().mean(-1, keepdim=True)
    channel = (y * pilot.conj()).mean(-1, keepdim=True) / (pilot_amplitude * pilot_energy)
    residual = y - channel * (pilot_amplitude * pilot)
    matched = residual * channel.conj()
    gain_power = channel.abs().square()
    variance = torch.as_tensor(noise_variance, device=y.device, dtype=y.real.dtype)
    variance = variance.reshape(-1, 1, 1, 1).clamp_min(1e-12)
    amplitude = data_amplitude * levels.reshape(1, 1, 1, -1)
    planes = []
    for component in (matched.real, matched.imag):
        # Omitting a common likelihood offset also avoids division by a faded gain.
        scores = (2 * component[..., None] * amplitude -
                  gain_power[..., None] * amplitude.square()) / variance
        for bit in labels.bool().unbind(-1):
            planes.append(torch.logsumexp(scores[..., bit], -1) -
                          torch.logsumexp(scores[..., ~bit], -1))
    return torch.stack(planes, dim=1)
