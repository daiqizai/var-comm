"""Digital superposition and a grouped time/frequency shift receiver.

This implementation uses the project's rectangular block-fading grid. A grid
axis does not imply physical OFDM modulation, a cyclic prefix or a delay
profile. The receiver gets only the noisy grid, public pilot and noise level.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


ROWS, COLS = 32, 384
PILOT_POWER = 0.20


def public_pilot(device):
    """Fixed balanced BPSK reference, superimposed on every data coordinate."""
    rng = torch.Generator(device="cpu").manual_seed(29112917)
    signs = torch.cat((torch.ones(COLS // 2), -torch.ones(COLS // 2)))
    pilot = torch.stack([signs[torch.randperm(COLS, generator=rng)] for _ in range(ROWS)])
    return pilot.to(device=device, dtype=torch.complex64)


def pam_levels(device):
    return torch.arange(-7, 8, 2, device=device, dtype=torch.float32) / math.sqrt(42)


def gray_labels(device):
    k = torch.arange(8, device=device)
    g = k.bitwise_xor(k >> 1)
    return ((g[:, None] >> torch.arange(2, -1, -1, device=device)) & 1).float()


def bits_from_symbols(base):
    """Re/Im Gray labels, each in MSB-first order; shape B x 6 x rows x columns."""
    iq = torch.view_as_real(base.contiguous())
    index = ((iq * math.sqrt(42) + 7) / 2).round().long().clamp(0, 7)
    bits = gray_labels(base.device)[index].flatten(-2)
    return bits.permute(0, 3, 1, 2).contiguous()


def symbols_from_logits(logits):
    """Hard bit decisions followed by the inverse Gray mapping."""
    bits = (logits > 0).permute(0, 2, 3, 1).reshape(*logits.shape[0:1], *logits.shape[2:], 2, 3)
    g = 4 * bits[..., 0].long() + 2 * bits[..., 1].long() + bits[..., 2].long()
    index = g ^ (g >> 1) ^ (g >> 2)
    return torch.view_as_complex(pam_levels(logits.device)[index].contiguous())


def make_frame(base, pilot, pilot_power=PILOT_POWER):
    """Keep a fixed pilot amplitude and charge the actual data/pilot cross term.

    The positive root of E[|a * base + sqrt(P) * pilot|^2] = 1 is computed
    at the transmitter per frame. The receiver does not receive this gain.
    """
    if not 0.0 < pilot_power < 1.0:
        raise ValueError("pilot power must be strictly between zero and one")
    probe = math.sqrt(pilot_power) * pilot
    source_energy = base.abs().square().mean((1, 2))
    cross = (base.conj() * probe).real.mean((1, 2))
    gain = ((cross.square() + source_energy * (1 - pilot_power)).sqrt() - cross) / source_energy
    return base * gain[:, None, None] + probe


def shift_groups(x):
    """Zero-extend the boundaries; move disjoint channel groups one grid cell."""
    g = x.shape[-1] // 8
    left, right, up, down, stay = torch.split(x, [g, g, g, g, x.shape[-1] - 4 * g], dim=-1)
    return torch.cat((
        F.pad(left[:, :, 1:], (0, 0, 0, 1)),
        F.pad(right[:, :, :-1], (0, 0, 1, 0)),
        F.pad(up[:, 1:], (0, 0, 0, 0, 0, 1)),
        F.pad(down[:, :-1], (0, 0, 0, 0, 1, 0)),
        stay,
    ), dim=-1)


class ShiftBlock(nn.Module):
    def __init__(self, width, use_shift):
        super().__init__()
        self.use_shift = use_shift
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        mixed = shift_groups(x) if self.use_shift else x
        return x + self.mlp(self.norm(mixed))


class ShiftReceiver(nn.Module):
    """Frame-level bit logits from a trainable two-axis shift residual stack."""
    def __init__(self, use_shift=True, width=32, depth=4):
        super().__init__()
        self.input_conv = nn.Conv2d(5, width, kernel_size=3, padding=1)
        self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.Sequential(*(ShiftBlock(width, use_shift) for _ in range(depth)))
        self.output_norm = nn.LayerNorm(width)
        self.output_conv = nn.Conv2d(width, 6, kernel_size=3, padding=1)

    def forward(self, y, pilot, noise_variance):
        expanded = pilot.expand_as(y)
        variance = noise_variance.reshape(-1, 1, 1).expand_as(y.real)
        features = torch.stack((y.real, y.imag, expanded.real, expanded.imag, variance), 1)
        x = self.input_conv(features).permute(0, 2, 3, 1)
        x = self.blocks(self.input_norm(x))
        return self.output_conv(self.output_norm(x).permute(0, 3, 1, 2))
