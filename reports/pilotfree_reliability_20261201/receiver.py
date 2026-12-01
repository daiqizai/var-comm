"""Physical observations and small one-tap reliability-conditioned front ends."""
import math

import torch
from torch import nn


PILOTS = [0, 96, 192, 288]
GROUPS = 8


def db(power):
    return 10 * torch.log10(power.clamp_min(1e-10))


def channel_draw(n, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    def complex_normal(shape):
        iq = torch.randn(*shape, 2, generator=rng, device="cuda")
        return torch.view_as_complex(iq) / math.sqrt(2)
    h = complex_normal((n, 32))
    for index in range(1, 32):
        h[:, index] = .85*h[:, index-1] + math.sqrt(1-.85**2)*h[:, index]
    return h, complex_normal((n, 32, 384))


def pilot_transmit(tx, power):
    mask = torch.ones(384, dtype=torch.bool, device=tx.device)
    mask[PILOTS] = False
    remaining = tx[..., mask]
    scale = ((384-4*power)/380 / remaining.abs().square().mean((1,2))).sqrt()
    result = tx * scale[:, None, None]
    result[..., PILOTS] = math.sqrt(power)
    assert (result.abs().square().mean((1,2))-1).abs().max() < 2e-5
    return result


def observe(tx, h, noise, n0):
    return tx*h.unsqueeze(-1) + noise*n0.sqrt()


def features(y, template, pilot_power=None):
    # All moments use the actual received signal and a fixed population template.
    obs = y
    prior = template
    if pilot_power is not None:
        pilots = y[..., PILOTS]
        h = pilots.mean(-1) / math.sqrt(pilot_power)
        n0 = (pilots - pilots.mean(-1, keepdim=True)).abs().square().mean((1,2))*4/3
        obs = y.clone()
        obs[..., PILOTS] = 0
        prior = template.clone()
        prior[..., PILOTS] = 0
    y_group = obs.reshape(len(y),32,GROUPS,-1)
    mu_group = prior.reshape(1,32,GROUPS,-1)
    cross = (y_group*mu_group.conj()).mean(-1)
    energy = y_group.abs().square().mean(-1)
    power = energy.mean(-1)
    if pilot_power is None:
        h = cross.mean(-1)/mu_group.abs().square().mean((-1,-2)).clamp_min(1e-5)
        supplied = torch.zeros_like(power)
    else:
        supplied = db(h.abs().square()/n0[:,None].clamp_min(1e-6))
    feat = torch.cat((db(energy).clamp(-35,35)/12,
                      cross.real, cross.imag, h.real.unsqueeze(-1), h.imag.unsqueeze(-1),
                      (db(power.mean(1, keepdim=True)).expand_as(power)/12).unsqueeze(-1)), dim=-1)
    return feat, h, power, obs, supplied


class LocalNet(nn.Module):
    def __init__(self, channels, outputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3*channels,64), nn.GELU(),
                                 nn.Linear(64,48), nn.GELU(), nn.Linear(48,outputs))

    def forward(self, x):
        prev = torch.cat((x[:,:1], x[:,:-1]),1)
        following = torch.cat((x[:,1:], x[:,-1:]),1)
        return self.net(torch.cat((prev,x,following),-1))


class Equalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust = LocalNet(28,4)
        nn.init.zeros_(self.adjust.net[-1].weight)
        nn.init.zeros_(self.adjust.net[-1].bias)

    def forward(self, bundle, state_db, template, pilot=False):
        feat,h,power,obs,_ = bundle
        state = state_db.clamp(-35,35)/12
        a = self.adjust(torch.cat((feat,state.unsqueeze(-1)),dim=-1))
        initial = h.conj() / power.clamp_min(.05)
        gain = initial * (1 + .9*torch.tanh(a[...,0])) + torch.complex(a[...,1],a[...,2])
        residual = obs - h.unsqueeze(-1)*template
        result = template*(1 + .5*torch.tanh(a[...,3:4])) + gain.unsqueeze(-1)*residual
        if pilot:
            # These coordinates carry a known pilot and no payload information.
            result = result.clone()
            result[..., PILOTS] = template[..., PILOTS]
        return result
