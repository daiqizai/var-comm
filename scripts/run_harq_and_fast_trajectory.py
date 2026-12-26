#!/usr/bin/env python3
"""Paired stage-selective IR-HARQ and end-to-end timing over four schedules."""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from nr_soft_ddcm.baselines import (
    bpg_harq_trial,
    build_bpg_payloads,
)
from nr_soft_ddcm.datasets import (
    load_ext100,
    load_kodak24_512,
)
from nr_soft_ddcm.ddcm_trajectory import (
    SCHEDULES,
    Trajectory,
    decode_sd_latents,
    load_frozen_sd15,
)
from nr_soft_ddcm.env import RESULTS
from nr_soft_ddcm.experiment import atomic_json_dump
from nr_soft_ddcm.ldpc_3gpp import (
    load_ldpc_c_lib,
    verify_syndrome_zero_on_clean_codeword,
)
from nr_soft_ddcm.link import (
    HARQ,
    RGB,
    SLOT,
    UEP,
    UNIFORM,
    blocks_for,
    decode_slot,
    encode_slot,
    retransmit,
)
from nr_soft_ddcm.metrics import (
    FrozenEvaluator,
    Metrics,
    Rich8Evaluator,
    summarize,
)
from nr_soft_ddcm.phy_ofdm_3gpp import (
    demap,
    fade,
    qpsk,
    rayleigh_qpsk,
)

OUTPUT = RESULTS / "harq_and_fast_trajectory.json"
ONCE = "OneShot_Adaptive_SoftDDCM"
DETAIL = "Stage3_Triggered_RV2_SoftDDCM"
COARSE = "Proposed_Stage1_Gated_RV2_SoftDDCM"
BPG = "BPG_5GNR_RV2_HARQ"
BPG_A = {-4: 1024, -2: 1024, 0: 1024, 2: 1408, 4: 2048}


def wireless_scores(traj, metrics, bits, post, ok, trigger):
    re = SLOT + HARQ * trigger
    scores = dict(p_harq=trigger, expected_re=re, cbr_eff=re / RGB)
    for s in range(3):
        # Report the paper's CRC-based BLER and independently audit actual payload errors.
        scores[f"stage{s + 1}_post_bler"] = ~ok[:, s]
        scores[f"stage{s + 1}_payload_error"] = np.any((post[:, s] < 0) != bits[:, s], axis=1)
    for gamma in (0.0, 0.75):
        rec = torch.cat(
            [traj.reconstruct(post[i : i + 25], gamma) for i in range(0, len(post), 25)]
        )
        scores.update({f"gamma{gamma}_{k}": v for k, v in metrics(rec).items()})
    return scores


def run_d8(traj, bits, metrics, lib, fit, snrs, seeds):
    capacities = sorted({3 * BPG_A[s] // 8 for s in snrs})
    bpg = build_bpg_payloads(metrics.images, capacities)
    result = {}
    for snr in snrs:
        allocation = UEP if snr < 2.0 else UNIFORM
        blocks = blocks_for(traj.payload, allocation, lib)
        coded = encode_slot(bits, blocks)
        bpg_blocks = blocks_for(BPG_A[snr], UNIFORM, lib)
        entries = bpg[3 * BPG_A[snr] // 8]
        trials = {name: [] for name in (ONCE, DETAIL, COARSE, BPG)}
        for seed in seeds:
            ch = rayleigh_qpsk(coded, snr, seed)
            initial = decode_slot(ch, blocks, fit)
            no_harq = np.zeros(len(bits), dtype=bool)
            trials[ONCE].append(wireless_scores(traj, metrics, bits, *initial[1:], no_harq))
            for name, stage in ((DETAIL, 2), (COARSE, 0)):
                target = np.where(initial[2][:, stage], -1, stage)
                final = retransmit(bits, blocks, initial, target, snr, seed, fit)
                trials[name].append(wireless_scores(traj, metrics, bits, *final))
            trials[BPG].append(bpg_harq_trial(entries, bpg_blocks, snr, seed, metrics, fit))

        # Bootstrap paired images after averaging repeated channel trials within each image.
        avg = {
            name: {k: np.mean([r[k] for r in runs], axis=0, dtype=np.float64) for k in runs[0]}
            for name, runs in trials.items()
        }
        counts = {name: [int(r["p_harq"].sum()) for r in runs] for name, runs in trials.items()}
        result[f"{snr}dB"] = dict(
            allocation=allocation,
            seeds=seeds,
            images=len(bits),
            bpg_bits_per_cb=BPG_A[snr],
            triggers_per_seed=counts,
            arms={name: summarize(v) for name, v in avg.items()},
            proposed_minus={ref: summarize(avg[COARSE], avg[ref]) for ref in (ONCE, DETAIL)},
        )
        print(f"D8 {len(bits)} images {snr} dB, triggers {counts}", flush=True)
    return result


def timed(fn, batch):
    samples = []
    for i in range(3 + 10):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - start) / batch
        if i >= 3:
            samples.append(elapsed)
    return dict(mean_ms_per_image=float(np.mean(samples)), samples_ms_per_image=samples)


def benchmark(traj, images, blocks, fit):
    """Time complete endpoints with the intervening channel simulation outside both timers."""

    def tx():
        bits, _ = traj.encode(images)
        return qpsk(encode_slot(bits, blocks))

    def rx(gamma):
        llrs = np.stack([demap(*obs) for obs in observations])
        _, post, _ = decode_slot(llrs, blocks, fit)
        return traj.reconstruct(post, gamma)

    observations = [
        fade(row, 4, np.random.default_rng(101 * 10007 + i * 131)) for i, row in enumerate(tx())
    ]
    n = len(images)
    return dict(
        tx=timed(tx, n), rx_gamma0=timed(lambda: rx(0.0), n), rx_gamma075=timed(lambda: rx(0.75), n)
    )


def run_d9(traj, bits, clean, metrics, lib, fit, kodak):
    result = dict(clean_ceiling=summarize(metrics(clean)), seed=101, wireless={})
    for snr in [0, 4] if kodak else [4]:
        allocation = UEP if snr < 2.0 else UNIFORM
        blocks = blocks_for(traj.payload, allocation, lib)
        ch = rayleigh_qpsk(encode_slot(bits, blocks), snr, 101)
        _, post, ok = decode_slot(ch, blocks, fit)
        scores = wireless_scores(traj, metrics, bits, post, ok, np.zeros(len(bits), dtype=bool))
        result["wireless"][f"{snr}dB"] = dict(allocation=allocation, metrics=summarize(scores))
        if kodak and snr == 4:
            result["latency"] = {
                f"batch_{n}": benchmark(traj, metrics.images[:n], blocks, fit) for n in (1, 4)
            }
    return result


@torch.no_grad()
def main():
    start = time.perf_counter()
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    cal = json.loads((RESULTS / "syndrome_and_coco100.json").read_text())
    fit = cal["exp_d2_syndrome_app_calibration"]["cal16_fitted_parameters"]
    assert len(fit["M3_weights_b0_b1_b2_bz"]) == 4
    lib = load_ldpc_c_lib()
    verify_syndrome_zero_on_clean_codeword(lib)
    models = load_frozen_sd15(device)
    rich = Rich8Evaluator(FrozenEvaluator(device), device)
    output = dict(
        gpu=gpu,
        cal16_fitted_parameters=fit,
        initial_re=SLOT,
        rv2_re=HARQ,
        feedback="Ideal slow-SNR bit and CRC ACK/NACK, excluded from forward REs",
        channel="Four Rayleigh subbands per slot, independent RV2 paired by image and seed",
        bpg="D5 rates held below -2 dB, first failed CB of three, gray 0.5 on outage",
        source_mean_fallback="Additional BPG scores using D5's untransmitted source mean on outage",
        latency="Kodak 4 dB, RGB to QPSK and received I/Q to RGB, 3 warmups and 10 timed batches",
        bootstrap="5000 paired image resamples after averaging seeds",
        exp_d8={},
        exp_d9={},
    )
    for dataset in ("Kodak24", "ImageNet-Ext100"):
        kodak = dataset == "Kodak24"
        images, labels = (load_kodak24_512(device), None) if kodak else load_ext100(device)
        assert images.shape == (24 if kodak else 100, 3, 512, 512)
        metrics = Metrics(rich, images, labels)
        for spec in SCHEDULES:
            traj = Trajectory(models, spec)
            traj.meta.update(n_re=SLOT, cbr=SLOT / RGB, C=1, BGN=2)
            name = f"Sched_{spec[0]}step"
            print(f"{dataset} {name}", flush=True)
            chunks = [traj.encode(x) for x in images.split(25)]
            bits = np.concatenate([b for b, _ in chunks])
            clean = torch.cat([decode_sd_latents(traj.vae, z) for _, z in chunks])
            if spec[0] == 28:
                snrs = [-4, -2, 0, 2, 4] if kodak else [-2, 0, 2]
                seeds = [101, 202, 303] if kodak else [101]
                output["exp_d8"][dataset] = run_d8(traj, bits, metrics, lib, fit, snrs, seeds)
            row = output["exp_d9"].setdefault(name, dict(config=traj.meta))
            row[dataset] = run_d9(traj, bits, clean, metrics, lib, fit, kodak)
    output["elapsed_sec"] = time.perf_counter() - start
    atomic_json_dump(OUTPUT, output)
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
