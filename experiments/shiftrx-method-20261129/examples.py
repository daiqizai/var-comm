"""Replay fixed display examples from the completed image trial's frozen weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch

from train_evaluate import (ARMS, BACKBONE, PILOT_POWER, SNRS, UniversalBlindTransceiverV4,
                            ShiftReceiver, analytic_logits, decode_source, digest, draw_identity,
                            draws, encode_source, gray_labels, initialize, load_swinjscc_backbone,
                            pam_levels, public_pilot, quality, received, rgb, save, scorer,
                            symbols_from_logits, waveform)
from dir2_zpac.datasets import load_split_u8


SELECTED = (0, 1)
DRAW = 281101
COLUMNS = ("original", "clean", "analytic", "no_shift", "shift")
LABELS = ("Original", "Clean 64-QAM", "Conventional", "Without shift", "With shift")


def read_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_sheet(panels, metadata, out):
    width, left, tile, step = 1040, 16, 185, 203
    rows_high = 245
    canvas = Image.new("RGB", (width, 62 + 4 * rows_high), "white")
    pen = ImageDraw.Draw(canvas)
    pen.text((left, 7), "Fixed image examples | First channel draw | PSNR (dB) / DISTS", fill="black", font=font(18))
    for index, label in enumerate(LABELS):
        pen.text((left + index * step, 37), label, fill="black", font=font(15))
    for row, (source, snr) in enumerate((i, s) for i in SELECTED for s in SNRS):
        y = 62 + row * rows_high
        info = metadata[(source, snr, "original")]
        pen.text((left, y), f"{info['source_id']}  |  {snr} dB", fill="black", font=font(15))
        for col, arm in enumerate(COLUMNS):
            key = (source, snr, arm)
            im = Image.fromarray(panels[key], mode="RGB")
            canvas.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (left + col * step, y + 23))
            record = metadata[key]
            if record["psnr"] is not None:
                pen.text((left + col * step, y + tile + 27),
                         f"{record['psnr']:.2f} / {record['dists']:.3f}", fill="black", font=font(14))
    canvas.save(out / "examples.png")


@torch.inference_mode()
def main(trial, checkpoints, out):
    assert json.loads((trial / "complete.json").read_text())["image_events"] == 6000
    freeze = json.loads((trial / "freeze.json").read_text())
    sources = json.loads((trial / "common500.json").read_text())
    expected = {(int(r["source"]), int(r["snr"]), r["arm"]): r
                for r in read_table(trial / "common500_events.csv")
                if int(r["draw"]) == DRAW and int(r["source"]) in SELECTED}
    clean = {int(r["source"]):r for r in read_table(trial / "clean_source_scores.csv")}
    assert len(expected) == 12
    out.mkdir(parents=True, exist_ok=False)
    initialize(out)
    backbone = load_swinjscc_backbone(BACKBONE, model_mode="SwinJSCC_w/_SA", c_bottleneck=96, device="cuda:0")
    codec = UniversalBlindTransceiverV4(backbone, method="frozen_qam64").cuda().eval()
    del backbone
    models = {}
    for name in ARMS:
        cp = checkpoints / freeze["best"][name]["file"]
        assert digest(cp) == freeze["best"][name]["sha256"]
        model = ShiftReceiver(use_shift=name == "shift").cuda().eval()
        model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        models[name] = model
    data = load_split_u8("common500", allow_holdout=True)
    assert data.source_ids == sources["ids"]
    batch = slice(0, 8)
    pixels = data.images_u8[batch]
    for i, u8 in enumerate(pixels):
        assert hashlib.sha256(u8.contiguous().numpy().tobytes()).hexdigest() == sources["pixels"][i]
    x = rgb(pixels, batch)
    base = encode_source(codec, pixels).cuda()
    bank = draws(len(sources["ids"]), DRAW)
    assert draw_identity(bank) == json.loads((trial / "test_banks.json").read_text())[str(DRAW)]
    pilot = public_pilot("cuda")
    assert hashlib.sha256(pilot.cpu().numpy().tobytes()).hexdigest() == freeze["public_pilot_sha256"]
    tx = waveform(base, pilot)
    metric = scorer()
    clean_image = decode_source(codec, base)
    clean_scores = quality(x, clean_image, metric)
    panels, records = {}, {}
    max_difference = {"psnr": 0., "dists": 0.}
    for snr in SNRS:
        y, variance = received(tx, bank, batch, snr)
        values = {"original": (x, None), "clean": (clean_image, clean_scores)}
        for arm in ("analytic", *ARMS):
            if arm == "analytic":
                logits = analytic_logits(y, pilot, variance, pam_levels("cuda"), gray_labels("cuda"),
                                         PILOT_POWER, data_amplitude=freeze["data_amplitude"])
            else:
                logits = models[arm](y, pilot, variance)
            image = decode_source(codec, symbols_from_logits(logits))
            values[arm] = image, quality(x, image, metric)
        for arm, (image, scores) in values.items():
            for i in SELECTED:
                array = image[i].detach().cpu().contiguous().numpy()
                display = (image[i].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
                key = (i, snr, arm)
                p, d = (float(scores[0][i]), float(scores[1][i])) if scores is not None else (None, None)
                if scores is not None:
                    ref = clean[i] if arm == "clean" else expected[key]
                    dp, dd = abs(float(ref["psnr"]) - p), abs(float(ref["dists"]) - d)
                    max_difference["psnr"] = max(max_difference["psnr"], dp)
                    max_difference["dists"] = max(max_difference["dists"], dd)
                    assert dp < .0003 and dd < 2e-5, (key, p, d, ref)
                records[key] = dict(source=i, source_id=sources["ids"][i], source_sha256=sources["pixels"][i],
                                    draw=DRAW, snr=snr, arm=arm, psnr=p, dists=d,
                                    native_chw_float32=hashlib.sha256(array.tobytes()).hexdigest(),
                                    display_hwc_uint8=hashlib.sha256(display.tobytes()).hexdigest())
                panels[key] = display
    make_sheet(panels, records, out)
    save(out / "examples_manifest.json", dict(
        selection="First two source IDs in registered common500 order, first draw, both SNRs, independent of scores",
        original_batch_indices=list(range(8)), shown_indices=list(SELECTED), mean_power=1,
        actual_source_encodes=8, actual_image_decodes=56, actual_metric_pairs=56, new_training_steps=0,
        score_tolerances={"psnr":.0003, "dists":2e-5}, max_observed_score_difference=max_difference,
        sheet_sha256=digest(out / "examples.png"), comparison_sha256=digest(trial / "common500_events.csv"),
        freeze_sha256=digest(trial / "freeze.json"), panels=list(records.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("trial", "checkpoints", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    a = parser.parse_args()
    main(a.trial, a.checkpoints, a.out)
