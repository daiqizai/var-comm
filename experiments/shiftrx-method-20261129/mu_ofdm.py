"""Two-user NOSIP receiver check with serialized cyclic-prefix OFDM and a multipath uplink.

The waveform is shared by all receivers. A channel draw is the independent
evaluation unit. Image coding, synchronization acquisition and outer FEC are
outside this bit-level experiment.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from digital import ShiftBlock


SYMBOLS, TONES, CP = 8, 64, 8
USERS, ANTENNAS = 2, 2
DELAYS = (0, 1, 3, 5)
TAP_POWERS = (.55, .25, .15, .05)
USER_PATH_POWERS = (1., 10 ** (-3 / 10))
PILOT_POWER = .20
SNRS = (4, 10)
STEPS, BATCH, VALIDATION, HELDOUT = 1200, 12, 32, 64
SEEDS = dict(init=291271, qualification=291272, train=291273, validation=291274,
             heldout=291275, bootstrap=291276, pilot=291277)


def generator(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def cn(shape, rng, device):
    iq = torch.randn((*shape, 2), generator=rng, device=device)
    return torch.view_as_complex(iq) / math.sqrt(2)


def public_pilots(device):
    # Both users occupy every RE. Distinct balanced Walsh sequences across
    # OFDM symbols allow a despreading baseline on each subcarrier.
    t = torch.arange(SYMBOLS)
    codes = torch.stack((1 - 2 * ((t // 2) % 2), 1 - 2 * (t % 2))).float()
    gen = generator(SEEDS["pilot"], "cpu")
    row = torch.cat((torch.ones(TONES // 2), -torch.ones(TONES // 2)))
    signs = torch.stack([row[torch.randperm(TONES, generator=gen)] for _ in range(USERS)])
    pilots = codes[:, :, None] * signs[:, None, :]
    assert torch.all(pilots.sum(1) == 0) and torch.all((pilots[0] * pilots[1]).sum(0) == 0)
    return pilots.to(device=device, dtype=torch.complex64)


def transmit(bits, pilot):
    # Gray QPSK: one sign bit for each Cartesian coordinate.
    data = torch.complex(2 * bits[:, :, 0] - 1, 2 * bits[:, :, 1] - 1) / math.sqrt(2)
    grid = math.sqrt(1 - PILOT_POWER) * data + math.sqrt(PILOT_POWER) * pilot
    useful = torch.fft.ifft(grid, dim=-1, norm="ortho")
    physical = torch.cat((useful[..., -CP:], useful), dim=-1).flatten(-2)
    gain = physical.abs().square().mean(-1, keepdim=True).rsqrt()
    return physical * gain, grid * gain.unsqueeze(-1)


def propagate(stream, taps):
    # Linear convolution crosses contiguous OFDM symbols. The CP protects
    # the retained samples; it is neither discarded nor free at transmission.
    y = stream.new_zeros((len(stream), ANTENNAS, stream.shape[-1]))
    for i, delay in enumerate(DELAYS):
        shifted = stream[..., :stream.shape[-1] - delay]
        y[..., delay:] += torch.einsum("bru,bul->brl", taps[..., i], shifted)
    return y


def demodulate(stream):
    useful = stream.unflatten(-1, (SYMBOLS, TONES + CP))[..., CP:]
    return torch.fft.fft(useful, dim=-1, norm="ortho")


def simulate(count, snr, pilot, rng, audit=False):
    device = pilot.device
    bits = torch.randint(2, (count, USERS, 2, SYMBOLS, TONES), generator=rng, device=device).float()
    stream, scaled_grid = transmit(bits, pilot)
    taps = cn((count, ANTENNAS, USERS, len(DELAYS)), rng, device)
    tap_scale = torch.tensor(TAP_POWERS, device=device).sqrt()
    path_scale = torch.tensor(USER_PATH_POWERS, device=device).sqrt()
    taps *= path_scale[:, None] * tap_scale
    clean = propagate(stream, taps)
    variance = torch.full((count,), 10 ** (-snr / 10), device=device)
    noise = cn(clean.shape, rng, device) * variance[:, None, None].sqrt()
    y = demodulate(clean + noise)
    err = (stream.abs().square().mean(-1) - 1).abs().max()
    if err.item() > 2e-5:
        raise ValueError("Physical transmit power outside tolerance")
    if audit:
        impulse = taps.new_zeros((count, ANTENNAS, USERS, TONES))
        impulse[..., list(DELAYS)] = taps
        h = torch.fft.fft(impulse, dim=-1)
        spectral = torch.einsum("bruk,butk->brtk", h, scaled_grid)
        residual = (demodulate(clean) - spectral).abs().max().item()
        noisy_residual = (y - (spectral + demodulate(noise))).abs().max().item()
        assert max(residual, noisy_residual) < 3e-5
        return dict(max_cp_included_power_error=err.item(), max_clean_fft_error=residual,
                    max_noisy_fft_error=noisy_residual, count=count)
    return y, variance, bits


class Receiver(nn.Module):
    def __init__(self, shifted):
        super().__init__()
        width = 32
        self.front = nn.Conv2d(2 * ANTENNAS + 2 * USERS + 1, width, 3, padding=1)
        self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.Sequential(*(ShiftBlock(width, shifted) for _ in range(4)))
        self.output_norm = nn.LayerNorm(width)
        self.out = nn.Conv2d(width, USERS * 2, 3, padding=1)

    def forward(self, y, pilot, nv):
        known = pilot.unsqueeze(0).expand(len(y), -1, -1, -1)
        noise = nv[:, None, None, None].expand(-1, 1, SYMBOLS, TONES)
        features = torch.cat((y.real, y.imag, known.real, known.imag, noise), dim=1)
        x = self.input_norm(self.front(features).permute(0, 2, 3, 1))
        x = self.output_norm(self.blocks(x)).permute(0, 3, 1, 2)
        return self.out(x).unflatten(1, (USERS, 2))


def ls_mmse(y, pilot, nv):
    # With block-static taps, LS separates the signatures along OFDM time.
    # DFT smoothing keeps all delays through the public CP bound. The estimated
    # response absorbs the unknown per-frame transmit normalization.
    h = torch.einsum("brtk,utk->bruk", y, pilot.conj()) / (SYMBOLS * math.sqrt(PILOT_POWER))
    impulse = torch.fft.ifft(h, dim=-1)
    impulse[..., CP + 1:] = 0
    h = torch.fft.fft(impulse, dim=-1)
    rx = y - math.sqrt(PILOT_POWER) * torch.einsum("bruk,utk->brtk", h, pilot)
    matrix = math.sqrt(1 - PILOT_POWER) * h.permute(0, 3, 1, 2)
    hermitian = matrix.transpose(-2, -1).conj()
    eye = torch.eye(USERS, device=y.device, dtype=y.dtype)
    estimate = torch.linalg.solve(hermitian @ matrix + nv[:, None, None, None] * eye,
                                  hermitian @ rx.permute(0, 3, 1, 2))
    symbols = estimate.permute(0, 2, 3, 1)
    return torch.stack((symbols.real, symbols.imag), dim=2)


def csv_file(path, records):
    with path.open("x", newline="") as writer:
        table = csv.DictWriter(writer, fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)


@torch.no_grad()
def banks(n, pilot, seed):
    rng = generator(seed, pilot.device)
    return {s: [simulate(8, s, pilot, rng) for _ in range(n // 8)] for s in SNRS}


def weight_sha(net):
    return hashlib.sha256(b"".join(t.detach().cpu().contiguous().numpy().tobytes()
                                  for t in net.state_dict().values())).hexdigest()


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    begin = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEEDS["init"])
    device = torch.device("cuda:0")
    pilot = public_pilots(device)
    rng = generator(SEEDS["qualification"], device)
    qualification = simulate(16, 4, pilot, rng, audit=True)
    (out / "qualification.json").write_text(json.dumps(qualification, indent=2) + "\n")
    nets = {name: Receiver(shifted).to(device) for name, shifted in (("shift", True), ("no_shift", False))}
    nets["no_shift"].load_state_dict(nets["shift"].state_dict())
    optim = {name: torch.optim.Adam(net.parameters(), lr=.0015) for name, net in nets.items()}
    train = generator(SEEDS["train"], device)
    validation = banks(VALIDATION, pilot, SEEDS["validation"])
    best = {}
    history = []
    for step in range(1, STEPS + 1):
        y, nv, bits = simulate(BATCH, SNRS[(step - 1) % len(SNRS)], pilot, train)
        for name, net in nets.items():
            optim[name].zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(y, pilot, nv), bits)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at {name}:{step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            optim[name].step()
        if step % 200 == 0:
            for name, net in nets.items():
                with torch.no_grad():
                    losses = [F.binary_cross_entropy_with_logits(net(v, pilot, n), labels).item()
                              for batches in validation.values() for v, n, labels in batches]
                score = float(np.mean(losses))
                history.append(dict(step=step, method=name, validation_bce=score))
                if name not in best or score < best[name][0]:
                    best[name] = (score, step, copy.deepcopy(net.state_dict()))
            print("trained", step, flush=True)
    csv_file(out / "validation.csv", history)
    frozen = {}
    for name, net in nets.items():
        score, step, weights = best[name]
        net.load_state_dict(weights)
        net.eval()
        frozen[name] = dict(step=step, validation_bce=score, parameter_sha256=weight_sha(net))
    (out / "freeze.json").write_text(json.dumps(frozen, indent=2) + "\n")

    events = []
    samples = {}
    with torch.no_grad():
        for snr, batches in banks(HELDOUT, pilot, SEEDS["heldout"]).items():
            for batch_i, (y, nv, bits) in enumerate(batches):
                outputs = {name: net(y, pilot, nv) for name, net in nets.items()}
                outputs["ls_mmse"] = ls_mmse(y, pilot, nv)
                for name, scores in outputs.items():
                    errors = ((scores > 0) != bits.bool()).sum(dim=(2, 3, 4)).cpu().numpy()
                    for i, counts in enumerate(errors):
                        for user, errors_u in enumerate(counts):
                            nbits = 2 * SYMBOLS * TONES
                            events.append(dict(snr=snr, channel=batch_i * len(y) + i, user=user,
                                               method=name, bit_errors=int(errors_u), bits=nbits))
                            samples.setdefault((snr, user, name), []).append(float(errors_u / nbits))
    csv_file(out / "events.csv", events)
    bank = np.random.default_rng(SEEDS["bootstrap"]).integers(0, HELDOUT, size=(5000, HELDOUT))
    summaries = []
    for snr in SNRS:
        for user in (0, 1, "mean"):
            scores = {}
            for name in ("shift", "no_shift", "ls_mmse"):
                per_user = np.array([samples[(snr, u, name)] for u in range(USERS)])
                assert per_user.shape == (USERS, HELDOUT)
                scores[name] = per_user.mean(axis=0) if user == "mean" else per_user[user]
            for base in ("no_shift", "ls_mmse"):
                scores["shift_minus_" + base] = scores["shift"] - scores[base]
            for contrast, values in scores.items():
                lo, hi = np.quantile(values[bank].mean(axis=1), [.025, .975])
                summaries.append(dict(snr=snr, user=user, contrast=contrast, ber_or_delta=values.mean(),
                                      lower95=lo, upper95=hi, channels=HELDOUT))
    csv_file(out / "summary.csv", summaries)
    receipt = dict(seeds=SEEDS, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                   wall_seconds=time.monotonic() - begin, frame="2 users, 2 RX, synchronous QPSK OFDM",
                   ofdm_symbols=SYMBOLS, fft=TONES, cp=CP, physical_samples_per_user=SYMBOLS*(TONES+CP),
                   qpsk_bits_per_user=2*SYMBOLS*TONES, uncoded=True, data_occupies_all_tones=True,
                   pilot_nominal_power=PILOT_POWER, per_user_mean_energy_including_cp=1,
                   tap_delays=DELAYS, tap_relative_powers=TAP_POWERS, mean_user_link_powers=USER_PATH_POWERS,
                   snr_definition="Strong-user mean power / complex time-sample noise variance per RX antenna",
                   access="Both senders active; constant independent frequency-selective links within each frame",
                   receiver_information="received noisy samples, both public pilots, configured noise variance",
                   ls_assumptions="static over 8 symbols; delay extent at most CP; unit prior symbol variance",
                   image_scores=0, training_steps_each=STEPS, training_batch=BATCH, validation_channels_per_snr=VALIDATION,
                   held_channels_per_snr=HELDOUT, held_bits_per_user_snr=HELDOUT*2*SYMBOLS*TONES,
                   first_order_adaptation=False, paired_resamples=5000, qualification=qualification, freeze=frozen)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
