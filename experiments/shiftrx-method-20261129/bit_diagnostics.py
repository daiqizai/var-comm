"""Post-hoc attribution of the existing 64-QAM decisions; no image decoder calls."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from paired_analysis import bootstrap_weights, bounds, load_parent
from train_evaluate import (ARMS, BACKBONE, PARENT, PILOT_POWER, SNRS, ShiftReceiver,
                            UniversalBlindTransceiverV4, analytic_logits, batches, bits_from_symbols,
                            digest, draw_identity, draws, encode_source, gray_labels, initialize,
                            load_swinjscc_backbone, pam_levels, public_pilot, received, rows, save,
                            symbols_from_logits, waveform)
from dir2_zpac.datasets import load_split_u8


METRICS = ("sign_ber", "middle_ber", "last_ber", "symbol_nmse", "centered_iq_correlation")


def measure(true_q, decided_q, errors):
    # Gray label of ascending PAM index: bit zero is the sign of each real coordinate.
    by_bit = errors.reshape(len(errors), 2, 3, *errors.shape[-2:]).sum((1, 3, 4))
    plane_ber = by_bit.double() / (2 * true_q.shape[1] * true_q.shape[2])
    x, y = true_q.to(torch.complex128), decided_q.to(torch.complex128)
    nmse = (y-x).abs().square().sum((1, 2)) / x.abs().square().sum((1, 2))
    x = x-x.mean((1, 2), keepdim=True)
    y = y-y.mean((1, 2), keepdim=True)
    denom = (x.abs().square().sum((1, 2)) * y.abs().square().sum((1, 2))).sqrt()
    if not (denom > 0).all():
        raise ValueError("Centered IQ correlation undefined on a constant waveform")
    correlation = (x.conj() * y).real.sum((1, 2)) / denom
    return by_bit.sum(1).cpu(), torch.cat((plane_ber, nmse[:, None], correlation[:, None]), 1).cpu().numpy()


@torch.inference_mode()
def main(trial, checkpoints, out):
    started = time.monotonic()
    complete = json.loads((trial / "complete.json").read_text())
    assert complete["image_events"] == 6000
    freeze = json.loads((trial / "freeze.json").read_text())
    src = json.loads((trial / "common500.json").read_text())
    arms = (*ARMS, "analytic")
    with (trial / "common500_events.csv").open(newline="") as f:
        formal = {(r["arm"], int(r["draw"]), int(r["snr"]), int(r["source"])): int(r["bit_errors"])
                  for r in csv.DictReader(f)}
    assert len(formal) == 6000
    out.mkdir(parents=True, exist_ok=False)
    initialize(out)
    old_src, spec = load_parent(PARENT)
    assert src["ids"] == old_src["ids"] and src["pixels"] == old_src["pixels"]
    weights = bootstrap_weights(spec)
    backbone = load_swinjscc_backbone(BACKBONE, model_mode="SwinJSCC_w/_SA", c_bottleneck=96, device="cuda:0")
    codec = UniversalBlindTransceiverV4(backbone, method="frozen_qam64").cuda().eval()
    del backbone
    models = {}
    for arm in ARMS:
        cp = checkpoints / freeze["best"][arm]["file"]
        assert digest(cp) == freeze["best"][arm]["sha256"]
        models[arm] = ShiftReceiver(use_shift=arm == "shift").cuda().eval()
        models[arm].load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
    data = load_split_u8("common500", allow_holdout=True)
    assert data.source_ids == src["ids"]
    assert [hashlib.sha256(im.contiguous().numpy().tobytes()).hexdigest() for im in data.images_u8] == src["pixels"]
    base = encode_source(codec, data.images_u8)
    del codec
    pilot, levels, labels = public_pilot("cuda"), pam_levels("cuda"), gray_labels("cuda")
    assert hashlib.sha256(pilot.cpu().numpy().tobytes()).hexdigest() == freeze["public_pilot_sha256"]
    seeds = (281101, 281102)
    banks = json.loads((trial / "test_banks.json").read_text())
    paired = np.full((len(SNRS), len(arms), len(seeds), len(base), len(METRICS)), np.nan)
    for sd, seed in enumerate(seeds):
        bank = draws(len(base), seed)
        assert draw_identity(bank) == banks[str(seed)]
        for si, snr in enumerate(SNRS):
            for sl in batches(len(base)):
                q = base[sl].cuda()
                y, variance = received(waveform(q, pilot), bank, sl, snr)
                bits = bits_from_symbols(q).bool()
                for ai, arm in enumerate(arms):
                    if arm == "analytic":
                        logits = analytic_logits(y, pilot, variance, levels, labels, PILOT_POWER,
                                                 data_amplitude=freeze["data_amplitude"])
                    else:
                        logits = models[arm](y, pilot, variance)
                    err = (logits > 0) != bits
                    total, numbers = measure(q, symbols_from_logits(logits), err)
                    for i, val in zip(range(sl.start, sl.stop), total.tolist()):
                        assert val == formal.pop((arm, seed, snr, i)), (arm, seed, snr, i, val)
                    paired[si, ai, sd, sl, :] = numbers
    assert not formal and np.isfinite(paired).all()
    averages = paired.mean(axis=2)
    summary, contrasts, source_means = [], [], []
    for si, snr in enumerate(SNRS):
        for ai, arm in enumerate(arms):
            for i, values in enumerate(averages[si, ai]):
                source_means.append(dict(snr=snr, arm=arm, source=i, source_id=src["ids"][i],
                                         **dict(zip(METRICS, values.tolist()))))
            for mi, metric in enumerate(METRICS):
                mean, low, hi = bounds(averages[si, ai, :, mi], weights)
                summary.append(dict(snr=snr, arm=arm, metric=metric, sources=len(base),
                                    mean=mean, lower95=low, upper95=hi))
                for bi in range(ai + 1, len(arms)):
                    delta, low, hi = bounds(averages[si, ai, :, mi] - averages[si, bi, :, mi], weights)
                    contrasts.append(dict(snr=snr, first=arm, second=arms[bi], metric=metric, sources=len(base),
                                          delta=delta, lower95=low, upper95=hi))
    rows(out / "summary.csv", summary)
    rows(out / "paired.csv", contrasts)
    rows(out / "source_means.csv", source_means)
    save(out / "diagnostics.json", dict(
        purpose="Post-hoc bit/symbol attribution for the existing formal image receiver results",
        image_encodes_replayed=500, new_image_decodes=0, new_image_metric_calls=0, new_training_steps=0,
        frame_arm_error_counts_exact=6000, coordinate_labels_per_image=73728, physical_frames_replayed=2000,
        gray_planes="Each plane pools real and imaginary 8-PAM Gray labels in most-significant-first order. The first bit identifies sign. Gray index errors are not additive physical-error contributions.",
        symbol_nmse="sum |decided_Q - transmitted_Q|^2 / sum |transmitted_Q|^2 before superposition",
        centered_iq_correlation="Real inner product of the centered complex source and decided constellations divided by the product of their centered L2 norms. Computed per frame; preserves sign and phase alignment.",
        inference="Source averages over the paired draws; pointwise bootstrap intervals. Observational diagnostic, not a controlled mechanism intervention.",
        freeze_sha256=digest(trial / "freeze.json"), events_sha256=digest(trial / "common500_events.csv"),
        bootstrap_weights_sha256=spec["weights_sha256"]["500"], elapsed_seconds=time.monotonic() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("trial", "checkpoints", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    main(args.trial, args.checkpoints, args.out)
