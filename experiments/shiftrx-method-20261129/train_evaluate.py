"""Fit digital receivers on development sources, freeze and evaluate real images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from analytic import analytic_logits
from digital import (COLS, PILOT_POWER, ROWS, ShiftReceiver, bits_from_symbols,
                     gray_labels, make_frame, pam_levels, public_pilot, symbols_from_logits)

BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
PARENT = BASE / "code/liulu/analysis/var_comm_inband_image_frontiers_20261128"
sys.path.insert(0, str(PARENT))
from single_link import batches, draw_identity, draws, iq, power, rgb
from study import (BACKBONE, CFG, SNAP, admit_gpu, configure_runtime_env,
                   configure_torch_determinism, digest, quality, rows, save,
                   scorer, seed_everything, source)
from dir2_zpac.models import load_swinjscc_backbone
from dir2_zpac.universal_blind_v4 import UniversalBlindTransceiverV4


TRAIN_IMAGES, TRAIN_STEPS, BATCH_SIZE = 192, 1200, 8
ARMS = ("shift", "no_shift")
SNRS = (4, 10)


def initialize(out):
    previous_ledger = PARENT / "ledger.json"
    assert digest(previous_ledger) == "e1187d501c5f3dce88ae8f0af7dd487e7ab1fc97f23b21b098ba27181a881b9f"
    assert digest(SNAP / "manifest.json") == CFG["snapshot"] and digest(BACKBONE) == CFG["swin"]
    for rel, sha in json.loads((SNAP / "manifest.json").read_text())["files"].items():
        assert digest(SNAP / rel) == sha
    gpu_id = int(os.environ["CUDA_VISIBLE_DEVICES"])
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        cores.setdefault(tuple((topo / f).read_text().strip() for f in ("physical_package_id", "core_id")), cpu)
    physical = list(cores.values())
    chosen = [physical[(gpu_id * 4 + i) % len(physical)] for i in range(4)]
    os.sched_setaffinity(0, chosen)
    cache = BASE / "liberai-tmp/liulu/liulu-var-comm/shiftrx_method_20261129_v1/learned_cache"
    configure_runtime_env(cache, num_threads=4)
    gpu = admit_gpu(gpu_id, min_free_mib=16000)
    configure_torch_determinism(4)
    seed_everything(29112903)
    torch.cuda.set_per_process_memory_fraction(.22)
    save(out / "identity.json", dict(gpu=gpu, cpu=chosen, torch=torch.__version__, cuda=torch.version.cuda,
         matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
         snapshot=CFG["snapshot"], backbone=CFG["swin"], parent_ledger=digest(previous_ledger),
         start=time.time(), source_map="frozen_qam64", rx_source_amplitude="public native decoder estimate"))


@torch.inference_mode()
def encode_source(model, images):
    bank = []
    for sl in batches(len(images)):
        stem = model.extract_encoder_stem(rgb(images, sl))
        q = model.encode_blind_tx(stem)
        assert q.shape == (stem.shape[0], ROWS * COLS, 2)
        raw = torch.view_as_complex(q.contiguous()).reshape(-1, ROWS, COLS)
        reconstructed = symbols_from_logits(bits_from_symbols(raw) * 2 - 1)
        assert torch.equal(raw, reconstructed)
        bank.append(raw.cpu())
    return torch.cat(bank)


def decode_source(model, payload):
    return model.decode_blind_rx(iq(payload))[0].clamp(0, 1)


def waveform(base, pilot):
    tx = make_frame(base, pilot)
    assert (power(tx) - 1).abs().max().item() < 4e-5
    return tx


def mean_data_amplitude(base, pilot):
    tx = waveform(base, pilot)
    centered = tx - PILOT_POWER**.5 * pilot
    gains = (centered * base.conj()).real.mean((1, 2)) / power(base)
    assert gains.min() > 0
    return float(gains.mean())


def received(tx, bank, sl, snr):
    h, n = (arr[sl].cuda() for arr in bank[:2])
    variance = tx.real.new_full((len(tx),), 10 ** (-snr / 10))
    return tx * h[:, :, None] + n * variance.sqrt()[:, None, None], variance


def train_observation(frames, bits, pilot, rng):
    index = torch.randint(len(frames), (BATCH_SIZE,), device=frames.device, generator=rng)
    tx, target = frames[index], bits[index]
    def gaussian(shape):
        pair = torch.randn((*shape, 2), device=tx.device, generator=rng) / (2**.5)
        return torch.view_as_complex(pair)
    g = gaussian((len(tx), ROWS))
    rho = CFG["siso"]["rho"]
    h = g.clone()
    for row in range(1, ROWS):
        h[:, row] = rho * h[:, row - 1] + (1 - rho**2)**.5 * g[:, row]
    high = torch.randint(2, (len(tx),), device=tx.device, generator=rng)
    snr = SNRS[0] + (SNRS[1] - SNRS[0]) * high.float()
    variance = torch.pow(10., -.1 * snr)
    y = h[:, :, None] * tx + variance.sqrt()[:, None, None] * gaussian(tx.shape)
    # Waveform power and fading are defined on the full frame before cropping.
    # Fresh contiguous windows train the same fully convolutional model used on the full test grid.
    col = torch.randint(COLS - 96 + 1, (1,), device=tx.device, generator=rng).item()
    return y[:, :, col:col + 96], pilot[:, col:col + 96], variance, target[:, :, :, col:col + 96]


@torch.inference_mode()
def validation(networks, base, pilot, bank):
    curves = {name: [] for name in networks}
    for snr in SNRS:
        for sl in batches(len(base)):
            q = base[sl].cuda()
            y, variance = received(waveform(q, pilot), bank, sl, snr)
            truth = bits_from_symbols(q)
            for name, net in networks.items():
                logits = net(y, pilot, variance)
                curves[name].append(float(F.binary_cross_entropy_with_logits(logits, truth)))
    return {key: float(np.mean(ce)) for key, ce in curves.items()}


def fit(base, pilot, out, weights):
    networks = {name: ShiftReceiver(use_shift=name == "shift").cuda() for name in ARMS}
    networks["no_shift"].load_state_dict(networks["shift"].state_dict())
    params = {name: sum(p.numel() for p in net.parameters()) for name, net in networks.items()}
    assert len(set(params.values())) == 1
    rng = torch.Generator(device="cuda").manual_seed(29112914)
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
                  for name, net in networks.items()}
    frame = waveform(base[:TRAIN_IMAGES].cuda(), pilot)
    bits = bits_from_symbols(base[:TRAIN_IMAGES].cuda())
    dev = base[TRAIN_IMAGES:]
    dev_bank = draws(len(dev), 29112909)
    best, history = {}, []
    for step in range(1, TRAIN_STEPS + 1):
        y, signature, var, target = train_observation(frame, bits, pilot, rng)
        losses = {}
        for name, net in networks.items():
            net.train()
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(y, signature, var), target)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses[name] = dict(bce=float(loss.detach()), grad=float(grad))
        if step == 1 or step % 100 == 0:
            print("trained", step, losses, flush=True)
        if step % 200 == 0:
            for net in networks.values():
                net.eval()
            current = validation(networks, dev, pilot, dev_bank)
            for name, bce in current.items():
                history.append(dict(step=step, arm=name, train_bce=losses[name]["bce"], validation_bce=bce))
                if name not in best or bce < best[name]["bce"]:
                    path = weights / f"{name}_step{step}.pt"
                    with path.open("xb") as f:
                        torch.save(networks[name].state_dict(), f)
                    best[name] = dict(bce=bce, step=step, file=path.name, sha256=digest(path))
            print("validation", step, current, flush=True)
    for name, net in networks.items():
        path = weights / best[name]["file"]
        assert digest(path) == best[name]["sha256"]
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False)
    rows(out / "training_history.csv", history)
    gain = mean_data_amplitude(base[:TRAIN_IMAGES].cuda(), pilot)
    freeze = dict(parameters=params, fitted_sources=TRAIN_IMAGES, dev_sources=len(dev), best=best,
                  fixed_training_steps=TRAIN_STEPS, development_draw=draw_identity(dev_bank),
                  data_amplitude= gain, public_pilot_sha256=hashlib.sha256(pilot.cpu().numpy().tobytes()).hexdigest(),
                  pilot_power=PILOT_POWER, model_selection="minimum held-out bit BCE, then earliest checkpoint")
    save(out / "freeze.json", freeze)
    return networks, gain


@torch.inference_mode()
def evaluate(networks, codec, images, base, ids, pilot, gain, out):
    metric = scorer()
    clean, events, identities = [], [], {}
    levels, labels = pam_levels("cuda"), gray_labels("cuda")
    for sl in batches(len(images)):
        p, d = quality(rgb(images, sl), decode_source(codec, base[sl].cuda()), metric)
        clean.extend(dict(source=i, source_id=ids[i], psnr=float(a), dists=float(b))
                     for i, a, b in zip(range(sl.start, sl.stop), p, d))
    rows(out / "clean_source_scores.csv", clean)
    for draw in CFG["seeds"]:
        bank = draws(len(ids), draw)
        identities[str(draw)] = draw_identity(bank)
        for snr in SNRS:
            for sl in batches(len(images)):
                x = rgb(images, sl)
                q = base[sl].cuda()
                tx = waveform(q, pilot)
                truth = bits_from_symbols(q).bool()
                y, variance = received(tx, bank, sl, snr)
                energies = power(tx).cpu().tolist()
                for arm in (*ARMS, "analytic"):
                    if arm == "analytic":
                        logits = analytic_logits(y, pilot, variance, levels, labels, PILOT_POWER,
                                                 data_amplitude=gain)
                    else:
                        logits = networks[arm](y, pilot, variance)
                    assert logits.shape == truth.shape and torch.isfinite(logits).all()
                    decoded = decode_source(codec, symbols_from_logits(logits))
                    p, d = quality(x, decoded, metric)
                    error = ((logits > 0) != truth).sum((1, 2, 3)).cpu().tolist()
                    for j, i in enumerate(range(sl.start, sl.stop)):
                        events.append(dict(arm=arm, snr=snr, draw=draw, source=i, source_id=ids[i],
                                           psnr=float(p[j]), dists=float(d[j]), energy=energies[j],
                                           bit_errors=error[j], bit_count=ROWS * COLS * 6))
            print("evaluated", draw, snr, flush=True)
    assert identities == json.loads((PARENT / "frontend/test_banks.json").read_text())
    assert len(events) == len(ids) * 2 * 2 * 3
    rows(out / "common500_events.csv", events)
    save(out / "test_banks.json", identities)
    save(out / "complete.json", dict(image_events=len(events), unique_test_frames=len(ids) * 4,
         clean_images=len(clean), training_updated_receivers=2, receiver_updates=2 * TRAIN_STEPS,
         maximum_energy_error=max(abs(r["energy"] - 1) for r in events),
         wall_seconds=time.time() - json.loads((out / "identity.json").read_text())["start"],
         peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20))


def main(out, checkpoints):
    out.mkdir(parents=True, exist_ok=False)
    checkpoints.mkdir(parents=True, exist_ok=False)
    initialize(out)
    backbone = load_swinjscc_backbone(BACKBONE, model_mode="SwinJSCC_w/_SA", c_bottleneck=96, device="cuda:0")
    codec = UniversalBlindTransceiverV4(backbone, method="frozen_qam64").cuda().eval().requires_grad_(False)
    del backbone
    pilot = public_pilot("cuda")
    dev, _ = source("val256", out)
    assert len(dev) == 256
    q = encode_source(codec, dev)
    receivers, gain = fit(q, pilot, out, checkpoints)
    del q, dev
    images, ids = source("common500", out)
    assert len(ids) == 500
    evaluate(receivers, codec, images, encode_source(codec, images), ids, pilot, gain, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    args = parser.parse_args()
    main(args.out, args.checkpoints)
