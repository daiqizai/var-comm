"""Fixed orthogonal routing, equal draws, equal channel uses and four UNet evaluations."""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from l1l2_core.ddim import Restore
from l1l2_core.metrics import Evaluator
from l1l2_core.models import pack, unpack
from l1l2_core.wave import (
    CACHE,
    OUT,
    encode,
    images,
    load_model,
    log,
    references,
    save,
    setup,
)
from l1l2_core.wave2 import finish, physical, record

NAMES = [
    "RawChannel+WienerLMMSE",
    "RawChannel+ScalarDDIM",
    "RawChannel+ChannelPrecisionDDIM",
    "SubbandRouted+ChannelPrecisionDDIM",
    "SubbandRouted+SourceChannelPrecisionDDIM",
    "SubbandRouted+PermutedSourcePrecision",
    "SubbandRouted+WienerLMMSE",
]
CONSISTENT = "--consistent" in sys.argv
if CONSISTENT:
    NAMES.extend(["SubbandRouted+ScalarDDIM", "RawChannel+IsotropicDDIM"])
FILE = "exp5_subband_mimo_diff.json"


def calibrate(z):
    # Compute transform in FP64 on CPU to preserve orthogonality.
    flat = z.permute(0, 2, 3, 1).reshape(-1, 4).double().cpu()
    _, axes = torch.linalg.eigh(torch.cov(flat.T))
    haar = (
        torch.tensor(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float64
        )
        / 2
    )
    mat = torch.kron(axes.T.contiguous(), haar)
    codes = F.pixel_unshuffle(z, 2).permute(0, 2, 3, 1).reshape(-1, 16).double().cpu() @ mat.T
    energy = codes.square().mean(0)
    idx = energy.argsort(descending=True)
    return mat[idx].float().to(z.device), energy[idx].tolist()


def project(x, mat):
    b = F.pixel_unshuffle(x, 2)
    return torch.einsum("ij,bjhw->bihw", mat, b)


def inverse(x, mat):
    return F.pixel_shuffle(torch.einsum("ji,bjhw->bihw", mat, x), 2)


def reconstruct(z, s, n0, eps, scale, mat, ddim):
    gain = s.repeat_interleave(4, 1)[:, :, None, None].clamp_min(1e-7)
    v = n0 * scale**2 / (2 * gain.square())
    rms = (2 * z.square().mean((1, 2, 3), keepdim=True)).sqrt()
    for routed in (False, True):
        b = mat if routed else torch.eye(16, device=z.device)

        def tx(x, b=b):
            return project(x, b)

        def rx(u, b=b):
            return inverse(u, b)

        # Real and imaginary coordinates are paired within each mode. Unit complex energy.
        obs = tx(z) * (scale / rms) + eps * v.sqrt()
        wiener = rx(obs * gain.square() / (gain.square() + n0))
        yield 6 if routed else 0, wiener
        if CONSISTENT and routed:
            yield 7, ddim(obs, v, tx, rx, "scalar")
        if CONSISTENT and not routed:
            # Isotropic approximation after Wiener shrinkage. Normalization
            # matches the mean posterior reliability across the four modes.
            rel = (gain.square() / (gain.square() + n0)).mean(1, keepdim=True)
            yield 8, ddim(wiener / rel, (1 - rel) / rel, mode="scalar")
        for i, mode in (
            [(3, "channel"), (4, "source"), (5, "permuted")]
            if routed
            else [(1, "scalar"), (2, "channel")]
        ):
            yield i, ddim(obs, v, tx, rx, mode, consistent=CONSISTENT)


@torch.inference_mode()
def main():
    setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    vae = load_model("frozen")
    ddim = Restore()
    ev = Evaluator()
    cal = unpack(encode(vae, images("cal")[:240]), 32, 32)
    scale = (2 * cal.square().mean((1, 2, 3))).sqrt().mean().item()
    matrix, energy = calibrate(cal)
    torch.testing.assert_close(
        matrix @ matrix.T, torch.eye(16, device="cuda"), atol=1e-6, rtol=1e-6
    )
    result = {
        "matrix": matrix.tolist(),
        "energy": energy,
        "scale": scale,
        "steps": 4,
        "calibration": 240,
        "precision": "RMS normalized posterior anchor with local 3x3 predicted coefficient energy",
        "cells": [],
    }
    if CONSISTENT and "--resume" in sys.argv:
        saved = json.loads((CACHE / "e5c.json").read_text())
        assert all(saved[k] == result[k] for k in ("matrix", "scale", "steps"))
        result = saved
    for j, name in enumerate(["kodak512", "test150"]):
        x = images(name).cuda()
        size = x.shape[-1]
        z = unpack(encode(vae, x), size // 8, size // 8)
        ref = references(ev, x)
        eps = torch.randn(
            F.pixel_unshuffle(z, 2).shape,
            generator=torch.Generator(device="cuda").manual_seed(321 + j),
            device="cuda",
        )
        for kind in ["Rayleigh", "Kron0.85"]:
            s = physical(kind, len(x), 600 + j)
            for snr in [0, 6, 12]:
                if any(
                    (r["dataset"], r["channel"], r["snr"]) == (name, kind, snr)
                    for r in result["cells"]
                ):
                    continue
                pieces = {m: [] for m in NAMES}
                plate = {}
                for start in range(0, len(x), 8):
                    sl = slice(start, start + 8)
                    for i, code in reconstruct(
                        z[sl], s[sl], 10 ** (-snr / 10), eps[sl], scale, matrix, ddim
                    ):
                        y = vae.decode(pack(code), None, size)
                        pieces[NAMES[i]].append(ev(x[sl], y, ref[sl], full=False))
                        if name == "kodak512" and kind == "Kron0.85" and snr == 6 and start == 0:
                            plate[NAMES[i]] = y[0].cpu().numpy()
                if plate:
                    np.savez(
                        CACHE / ("kodak_consistent.npz" if CONSISTENT else "kodak_plate.npz"),
                        reference=x[0].cpu().numpy(),
                        **plate,
                    )
                data = {
                    m: {k: torch.cat([item[k] for item in seq]) for k in seq[0]}
                    for m, seq in pieces.items()
                }
                row = record(
                    ("e5c_" if CONSISTENT else "e5_") + f"{name}_{kind}_{snr}",
                    data,
                    NAMES[4],
                    dataset=name,
                    channel=kind,
                    snr=snr,
                )
                result["cells"].append(row)
                log(name, kind, snr, [round(v["lpips_alex"], 4) for v in row["means"].values()])
                finish("cache/e5c.json" if CONSISTENT else FILE, result)
    if CONSISTENT:
        full = json.loads((OUT / FILE).read_text())
        full["consistent"] = result
        save(OUT / FILE, full)


if __name__ == "__main__":
    main()
