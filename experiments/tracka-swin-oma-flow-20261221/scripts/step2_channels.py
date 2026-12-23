"""Held-out V3.1 channel laws and shared evaluation grid."""
import math
import torch
import run_step1_v3_validation as s1
from run_step1_v3_validation import om, v

KODAK, EXT, COCO = "Kodak24", "ImageNet_Ext200", "COCO2017_Val200"
DRAWS = {KODAK: list(range(7201, 7206)), EXT: [8201, 8202, 8203], COCO: [8201, 8202, 8203]}
CORE = tuple(s1.SUITE)
SWEEPS = dict(AWGN=[1, 4, 7, 10, 13, 18], Rapp=[0, 1, 2, 4, 6], Middleton=[4, 8, 12],
              IRR=[12, 16, 20, 24, 28, 32], stale=[4, 7, 10, 13, 16], Saleh=[0, 1, 3, 6],
              drift=[0, 15, 30, 45])
ALIAS = {"AWGN10": "C1", "Rapp1": "C2", "Middleton8": "C3", "stale13": "C5", "drift0": "C1"}
EXTRA = tuple(f"{a}{x}" for a, xs in SWEEPS.items() for x in xs if f"{a}{x}" not in ALIAS) + (
    "OFDM_Rapp", "OFDM_IQ")
RATES = ((64, 4), (96, 4), (32, 1), (32, 2), (32, 8))


def grid(dataset):
    for c in CORE:
        yield c, 32, 4
    if dataset == KODAK:
        for c in EXTRA:
            yield c, 32, 4
        for k, r in RATES:
            for c in CORE:
                yield c, k, r


def spec(cond):
    if cond in CORE:
        return s1.SUITE[cond]
    for prefix, values in SWEEPS.items():
        if cond.startswith(prefix):
            x = int(cond[len(prefix):])
            if x not in values:
                raise ValueError(cond)
            return dict(AWGN=("awgn", x, 2), Rapp=("rapp_sspa", 12, x),
                        Middleton=("middleton_a", x, 2), IRR=("iq_phasenoise", 10, 2),
                        stale=("multipath_mismatch", 4, 2), Saleh=("Saleh", 12, x),
                        drift=("drift", 10, 2))[prefix]
    return {"OFDM_Rapp": ("OFDM_Rapp", 12, 1), "OFDM_IQ": ("iq_phasenoise", 10, 2)}[cond]


def nominal(cond):
    if cond.startswith("stale"):
        return int(cond[5:])
    return 13 if cond == "C5" else spec(cond)[1]


def gain(u, family, ibo):
    if family == "Saleh":
        return v.saleh_gain(u, ibo)
    return s1.gain(u, family, ibo)


def theory():
    return s1.theory(gain, (0, 1, 3, 6))


def channel(x, cond, gen, state=None):
    name, snr, ibo = spec(cond)
    if cond.startswith("IRR") or cond == "OFDM_IQ":
        if state is None:
            state = om.sample_literature_channel_state(len(x), name, x.device, gen)
        mu, nu = s1.iq_coefficients(None if cond == "OFDM_IQ" else int(cond[3:]))
        mirror = x.flip(1).roll(1, 1) if cond == "OFDM_IQ" else x
        z = torch.exp(1j*state["theta"])*(mu*x+nu*mirror.conj())
    elif name == "Saleh":
        z = x*v.saleh_gain(x.abs().square(), ibo)
    elif name == "OFDM_Rapp":
        t = torch.fft.ifft(x, dim=1, norm="ortho")
        z = torch.fft.fft(s1.nonlinear(t, "Rapp", ibo), dim=1, norm="ortho")
    elif name == "drift":
        angle = math.radians(int(cond[5:]))*torch.arange(256, device=x.device)/255
        z = x*torch.exp(1j*angle)
    else:
        return om.apply_literature_named_channel(x, name, snr_db=snr, ibo_db=ibo,
                                                  generator=gen, channel_state=state)[0]
    assert x.shape[1:] == (16, 256) and (x.abs().square().mean((1, 2))-1).abs().max() < 1e-5
    noise = torch.complex(*[torch.randn(x.shape, generator=gen, device=x.device) for _ in range(2)])
    return z + noise*math.sqrt(.5*10**(-snr/10))
