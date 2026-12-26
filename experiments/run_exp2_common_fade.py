"""Controlled shared-fade experiment. Reuse Exp 1 global codec, no retraining."""

import json
import math

import torch

from l1l2_core.channels import cn, equalize
from l1l2_core.grouping import Layout, calibrate, differential, haar, joint_lmmse
from l1l2_core.metrics import Evaluator
from l1l2_core.models import normalize
from l1l2_core.wave import (
    CACHE,
    OUT,
    aggregate,
    encode,
    images,
    load_model,
    log,
    references,
    save,
    score,
    setup,
)

STD = "Interleaved-StandardLMMSE"
COV = "Interleaved-CovAwareLMMSE"
HAAR = "OrthogonalHaar-Interleaved"
RANDOM = "RandomGrouping"
POS = "CommonFade-PosCorr"
NEG = "CommonFade-NegCorr"
JOINT = "CommonFade-CovAwareLMMSE"


def propagation(z, seed, n0, error, rho):
    """Same underlying draws across SNR, CSI quality, rho and receiver variants."""
    gen = torch.Generator(device=z.device).manual_seed(seed)
    a = cn(z.shape[:2], z.device, gen) * math.sqrt(1 - error)
    u = cn(z.shape[:2], z.device, gen)
    v = cn((len(z), 1), z.device, gen)
    e = math.sqrt(error * (1 - rho)) * u + math.sqrt(error * rho) * v
    noise = cn(z.shape, z.device, gen) * math.sqrt(n0)
    return a, e, noise


def receivers(z, layout, cal, seed, n0, error, rho):
    """z in native source order. Equivariantly couple the noise in the sign control."""
    x = layout.group(z)
    a, e, n = propagation(x, seed, n0, error, rho)
    for method, blocks in [
        (STD, layout.spread),
        (HAAR, layout.spread),
        (RANDOM, layout.random),
        (POS, layout.same),
        (NEG, layout.same),
    ]:
        tx = x
        if method == HAAR:
            tx = layout.group(haar(z, layout.grid))
        if method == NEG:
            tx = x * layout.sign
        ah, ee = a[:, blocks], e[:, blocks]
        y = (ah + ee) * tx + (n * layout.sign if method == NEG else n)
        w, r = equalize(y, ah, n0, error)
        if method == HAAR:
            w = layout.group(haar(layout.flatten(w), layout.grid, inverse=True))
            r = layout.group(haar(layout.flatten(r), layout.grid, inverse=True, variance=True))
        if method == NEG:
            w = w * layout.sign
        yield method, w, r
        if method in (STD, POS):
            cov_rho = rho if method == STD else 1.0
            wc = joint_lmmse(y, ah, n0, error, cov_rho, *cal)
            yield COV if method == STD else JOINT, wc, r


def sign_probe(z, layout, seed, n0, error, rho):
    x = layout.group(z)
    _, e, _ = propagation(x, seed, n0, error, rho)
    same, spread = e[:, layout.same], e[:, layout.spread]
    cross = (x[..., ::2] * x[..., 1::2].conj()).real.mean((1, 2))
    data = {}
    for sign, label in [(1, "positive"), (layout.sign, "flipped")]:
        p = x * sign
        measured = differential(spread * p) - differential(same * p)
        expected = 2 * error * (1 - rho) * cross * (1 if label == "positive" else -1)
        data[label] = {"observed": measured.mean().item(), "predicted": expected.mean().item()}
    return data


def compare(model, ev, x, ref, z, layout, scale, cal, key):
    error = 0 if key["nmse"] == "perfect" else 10 ** (key["nmse"] / 10)
    n0, rho, seed = 10 ** (-key["snr"] / 10), key["rho"], key["seed"]
    data = {}
    positive = positive_rel = None
    for method, w, r in receivers(z, layout, cal, seed, n0, error, rho):
        if method == NEG:
            # The Tx flip and receiver inverse commute with the scalar channel.
            # Compare exact outputs before reusing the deterministic image scores.
            assert torch.equal(w, positive) and torch.equal(r, positive_rel)
            data[method] = data[POS].copy()
        else:
            if method == POS:
                positive, positive_rel = w, r
            data[method] = score(
                model, ev, x, ref, layout.flatten(w) * scale, layout.flatten(r), full=False
            )
        err = w - layout.group(z)
        data[method]["diff_mse"] = differential(err)
        data[method]["signed_diff_mse"] = differential(err * layout.sign if method == NEG else err)
    tag = "_".join(str(v) for v in key.values())
    result = aggregate(data, POS, "exp2_" + tag)
    result["pre_eq_sign_probe"] = sign_probe(z, layout, seed, n0, error, rho)
    m = result["means"]
    best = min([STD, COV, HAAR, RANDOM], key=lambda k: m[k]["lpips_alex"])
    gain = 1 - m[POS]["lpips_alex"] / m[best]["lpips_alex"]
    result["screen"] = {
        "best": best,
        "relative_lpips_gain": gain,
        "passes_image_screen": bool(
            gain >= 0.03 and result["paired_95"][best]["lpips_alex"][1] < 0
        ),
    }
    return dict(**key, **result)


@torch.inference_mode()
def main():
    setup()
    path = OUT / "exp2_common_fade.json"
    result = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "design": "L=16. Raw error correlation across blocks within each image. Sign probe in Tx frame. diff_mse in native frame.",
            "L": 16,
            "cal_count": 256,
            "metadata": {},
            "cells": [],
        }
    )
    ev = Evaluator()
    train = images("cal")
    for codec in ["frozen", "global"]:
        model = load_model(codec)
        cal = encode(model, train)
        scale = cal.abs().square().mean(1).sqrt().mean().item() if codec == "frozen" else 1.0
        config, mu, cov = calibrate(normalize(cal), model.grid(256))
        log(codec, config)
        result["metadata"][codec] = dict(config, scale=scale)
        for j, name in enumerate(
            ["test150", "coco120", "kodak512" if codec == "frozen" else "kodak256"]
        ):
            x = images(name).cuda()
            ref = references(ev, x)
            z = normalize(encode(model, x))
            layout = Layout(model.grid(x.shape[-1]), config, z.device)
            for snr in (4, 10, 18, 24):
                for nmse in ("perfect", -20, -10, -5):
                    for rho in (0.0, 0.5, 1.0):
                        key = {
                            "codec": codec,
                            "dataset": name,
                            "snr": snr,
                            "nmse": nmse,
                            "rho": rho,
                            "seed": 1870 + j,
                        }
                        base_key = dict(key, rho=0.0) if (nmse == "perfect" and rho) else key
                        cache_tag = "exp2_" + "_".join(str(v) for v in base_key.values())
                        if (CACHE / f"{cache_tag}.npz").exists() and any(
                            all(row[k] == v for k, v in key.items()) for row in result["cells"]
                        ):
                            continue
                        result["cells"] = [
                            row
                            for row in result["cells"]
                            if not all(row[k] == v for k, v in key.items())
                        ]
                        if nmse == "perfect" and rho:
                            # e=0 identically, so rho is unidentifiable. Use the same draw.
                            row = next(
                                r
                                for r in result["cells"]
                                if all(r[k] == v for k, v in dict(key, rho=0.0).items())
                            )
                            row = dict(row, rho=rho, identical_to_rho_zero=True)
                        else:
                            row = compare(model, ev, x, ref, z, layout, scale, (mu, cov), key)
                        result["cells"].append(row)
                        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                        save(path, result)
                        log(len(result["cells"]), key, row["screen"])
    assert len(result["cells"]) == 288


if __name__ == "__main__":
    main()
