"""Development-BCE-selected training extension from the two frozen 1,200-step receivers."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F

import train_evaluate as base
from digital import COLS, ROWS, ShiftReceiver, bits_from_symbols, public_pilot, symbols_from_logits


INITIAL = 1200
EXTRA = 3600
VALIDATE_EVERY = 600
BATCH_SEED = 29112924
LR_START, LR_END = 0.0007, 0.0002
PROTOCOL = {
    "trigger": "both original selections at step 1200, with falling final validation BCE",
    "starting_step": INITIAL, "extra_steps_per_arm": EXTRA, "maximum_total_step": INITIAL + EXTRA,
    "fit_sources": 192, "validation_sources": 64, "validation_draw": 29112909,
    "batch_seed": BATCH_SEED, "batch_size": 8, "shared_batch_across_arms": True,
    "optimizer": "fresh AdamW, weight decay 0.0001; gradient norm clip 1",
    "learning_rate": [LR_START, LR_END], "schedule": "cosine, inclusive over 3600 updates",
    "validation_every": VALIDATE_EVERY, "selection": "minimum validation bit BCE, earliest on ties",
    "test": "score changed selections after both freezes; reuse original analytic, clean and retained-arm outputs",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_selections(initial, weights):
    freeze = read(initial / "freeze.json")
    assert freeze["fixed_training_steps"] == INITIAL and freeze["fitted_sources"] == 192 and freeze["dev_sources"] == 64
    with (initial / "training_history.csv").open(newline="") as fp:
        history = list(csv.DictReader(fp))
    for arm in base.ARMS:
        best = freeze["best"][arm]
        path = weights / best["file"]
        assert best["step"] == INITIAL and base.digest(path) == best["sha256"]
        own = sorted((r for r in history if r["arm"] == arm), key=lambda r: int(r["step"]))
        assert int(own[-1]["step"]) == INITIAL and float(own[-1]["validation_bce"]) == best["bce"]
        assert best["bce"] < float(own[-2]["validation_bce"])
    return freeze


def fit(q, pilot, initial, initial_weights, weights, out):
    frozen = original_selections(initial, initial_weights)
    pilot_hash = hashlib.sha256(pilot.cpu().numpy().tobytes()).hexdigest()
    assert frozen["public_pilot_sha256"] == pilot_hash
    frame = base.waveform(q[:base.TRAIN_IMAGES].cuda(), pilot)
    bits = bits_from_symbols(q[:base.TRAIN_IMAGES].cuda())
    dev = q[base.TRAIN_IMAGES:]
    bank = base.draws(len(dev), PROTOCOL["validation_draw"])
    assert base.draw_identity(bank) == frozen["development_draw"]
    networks, optimizers, locations, best = {}, {}, {}, {}
    for arm in base.ARMS:
        net = ShiftReceiver(use_shift=arm == "shift").cuda()
        best[arm] = dict(frozen["best"][arm], stage="initial")
        locations[arm] = initial_weights / best[arm]["file"]
        net.load_state_dict(torch.load(locations[arm], map_location="cpu", weights_only=True))
        assert sum(p.numel() for p in net.parameters()) == frozen["parameters"][arm]
        networks[arm] = net
        optimizers[arm] = torch.optim.AdamW(net.parameters(), lr=LR_START, weight_decay=.0001)
    rng = torch.Generator(device="cuda").manual_seed(BATCH_SEED)
    history = []
    for offset in range(EXTRA):
        step = INITIAL + offset + 1
        lr = LR_END + .5 * (LR_START - LR_END) * (1 + math.cos(math.pi * offset / (EXTRA - 1)))
        y, signature, noise, target = base.train_observation(frame, bits, pilot, rng)
        losses = {}
        for arm, net in networks.items():
            net.train()
            optimizer = optimizers[arm]
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(y, signature, noise), target)
            assert torch.isfinite(loss), (arm, step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses[arm] = float(loss.detach())
        if step % 100 == 0:
            print("training", step, lr, losses, flush=True)
        if (offset + 1) % VALIDATE_EVERY == 0:
            for net in networks.values():
                net.eval()
            scores = base.validation(networks, dev, pilot, bank)
            for arm, bce in scores.items():
                assert math.isfinite(bce)
                history.append(dict(step=step, arm=arm, lr=lr, train_bce=losses[arm], validation_bce=bce))
                if bce < best[arm]["bce"]:
                    path = weights / f"{arm}_step{step}.pt"
                    with path.open("xb") as fp:
                        torch.save(networks[arm].state_dict(), fp)
                    best[arm] = dict(bce=bce, step=step, file=path.name, sha256=base.digest(path), stage="extension")
                    locations[arm] = path
            print("validation", step, scores, flush=True)
    for arm, net in networks.items():
        assert base.digest(locations[arm]) == best[arm]["sha256"]
        net.load_state_dict(torch.load(locations[arm], map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False)
    base.rows(out / "training_history.csv", history)
    base.save(out / "freeze.json", dict(initial=frozen["best"], best=best, parameters=frozen["parameters"],
              selected_using="validation BCE only", fitted_sources=192, dev_sources=64, fixed_training_steps=4800,
              development_draw=frozen["development_draw"], public_pilot_sha256=pilot_hash,
              data_amplitude=frozen["data_amplitude"], pilot_power=frozen["pilot_power"],
              original_freeze_sha256=base.digest(initial / "freeze.json")))
    return {arm: net for arm, net in networks.items() if best[arm]["stage"] == "extension"}


@torch.inference_mode()
def evaluate(initial, out, codec, pilot, changed):
    complete = read(initial / "complete.json")
    assert complete["image_events"] == 6000 and complete["clean_images"] == 500
    images, ids = base.source("common500", out)
    assert len(ids) == 500 and read(initial / "common500.json") == read(out / "common500.json")
    with (initial / "common500_events.csv").open(newline="") as fp:
        all_original = list(csv.DictReader(fp))
    expected = {(int(s), int(d), i) for s in base.SNRS for d in base.CFG["seeds"] for i in range(len(ids))}
    for arm in (*base.ARMS, "analytic"):
        selected = [r for r in all_original if r["arm"] == arm]
        assert len(selected) == len(expected)
        assert {(int(r["snr"]), int(r["draw"]), int(r["source"])) for r in selected} == expected
        assert all(ids[int(r["source"])] == r["source_id"] for r in selected)
    assert len(all_original) == 6000
    reuse = [r for r in all_original if r["arm"] not in changed]
    events = list(reuse)
    banks = read(initial / "test_banks.json")
    assert banks == read(base.PARENT / "frontend/test_banks.json")
    if changed:
        metric = base.scorer()
        payload = base.encode_source(codec, images)
        for draw in base.CFG["seeds"]:
            bank = base.draws(len(ids), draw)
            assert base.draw_identity(bank) == banks[str(draw)]
            for snr in base.SNRS:
                for sl in base.batches(len(images)):
                    x = base.rgb(images, sl)
                    q = payload[sl].cuda()
                    tx = base.waveform(q, pilot)
                    y, variance = base.received(tx, bank, sl, snr)
                    truth = bits_from_symbols(q).bool()
                    energies = base.power(tx).cpu().tolist()
                    for arm, net in changed.items():
                        logits = net(y, pilot, variance)
                        assert logits.shape == truth.shape and torch.isfinite(logits).all()
                        p, d = base.quality(x, base.decode_source(codec, symbols_from_logits(logits)), metric)
                        error = ((logits > 0) != truth).sum((1, 2, 3)).cpu().tolist()
                        for j, i in enumerate(range(sl.start, sl.stop)):
                            events.append(dict(arm=arm, snr=snr, draw=draw, source=i, source_id=ids[i],
                                               psnr=float(p[j]), dists=float(d[j]), energy=energies[j],
                                               bit_errors=error[j], bit_count=ROWS * COLS * 6))
                print("evaluated", draw, snr, list(changed), flush=True)
    assert len(events) == 6000
    base.rows(out / "common500_events.csv", events)
    shutil.copyfile(initial / "clean_source_scores.csv", out / "clean_source_scores.csv")
    assert base.digest(out / "clean_source_scores.csv") == base.digest(initial / "clean_source_scores.csv")
    base.save(out / "test_banks.json", banks)
    base.save(out / "complete.json", dict(image_events=len(events), new_image_events=len(events)-len(reuse),
              reused_image_events=len(reuse), reused_by_arm={arm: 2000 for arm in (*base.ARMS, "analytic") if arm not in changed},
              clean_images=500, reused_clean_images=500, extra_receiver_updates=EXTRA*2,
              replayed_unique_test_frames=len(expected) if changed else 0, scored_arms=list(changed),
              original_events_sha256=base.digest(initial / "common500_events.csv"),
              clean_sha256=base.digest(out / "clean_source_scores.csv"), peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
              maximum_energy_error=max(abs(float(r["energy"])-1) for r in events),
              wall_seconds=time.time()-read(out / "identity.json")["start"]))


def main(initial, initial_weights, out, weights):
    assert len({p.resolve() for p in (initial, initial_weights, out, weights)}) == 4
    assert initial.is_dir() and initial_weights.is_dir()
    assert not out.exists() and not weights.exists()
    out.mkdir(exist_ok=False, parents=True)
    weights.mkdir(exist_ok=False, parents=True)
    base.save(out / "extension_protocol.json", PROTOCOL)
    base.initialize(out)
    before, current = read(initial / "identity.json"), read(out / "identity.json")
    for k in ("torch", "cuda", "matmul_tf32", "cudnn_tf32", "snapshot", "backbone", "parent_ledger", "source_map"):
        assert before[k] == current[k], k
    backbone = base.load_swinjscc_backbone(base.BACKBONE, model_mode="SwinJSCC_w/_SA", c_bottleneck=96, device="cuda:0")
    codec = base.UniversalBlindTransceiverV4(backbone, method="frozen_qam64").cuda().eval().requires_grad_(False)
    pilot = public_pilot("cuda")
    development, _ = base.source("val256", out)
    assert len(development) == 256 and read(out / "val256.json") == read(initial / "val256.json")
    q = base.encode_source(codec, development)
    changed = fit(q, pilot, initial, initial_weights, weights, out)
    del q, development
    evaluate(initial, out, codec, pilot, changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "initial-checkpoints", "out", "checkpoints"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    main(args.initial, args.initial_checkpoints, args.out, args.checkpoints)
