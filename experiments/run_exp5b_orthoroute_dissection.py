"""Eight paired transforms. Per-stream normalization has an explicit blind-Rx sensitivity check."""

import argparse
import json

import torch
from run_exp5_subband_mimo_diff import calibrate, inverse, project

from l1l2_core.ddim import Restore
from l1l2_core.metrics import Evaluator
from l1l2_core.models import pack, unpack
from l1l2_core.wave import OUT, encode, images, load_model, log, references, save, setup
from l1l2_core.wave2 import physical, record

FILE = OUT / "exp5b_orthoroute_dissection.json"
NAMES = [
    "RawIdentity",
    "RandomOrthogonal16",
    "ChannelPCAOnly",
    "SpatialHaarOnly",
    "JointKLT-EqualStreamPower",
    "JointKLT-NaturalEnergy",
    "JointKLT-ClosedFormMMSEPower",
    "JointKLT-AntiSorted",
]
POWER = (4, 6)
NAT = NAMES[5]


def mmse_power(s, lam, n0):
    """Solve all active-set breakpoints analytically, including unsorted ratios."""
    gain = s.double()
    a = lam.double().sqrt() / gain.clamp_min(1e-15)
    b = n0 / gain.square().clamp_min(1e-30)
    order = (b / a).argsort(1)
    levels = (4 + b.gather(1, order).cumsum(1)) / a.gather(1, order).cumsum(1)
    t = levels.amin(1, keepdim=True)
    return (t * a - b).clamp_min(0).to(s.dtype)


def transforms(cal):
    joint, _ = calibrate(cal)
    flat = cal.permute(0, 2, 3, 1).reshape(-1, 4).double().cpu()
    _, axes = torch.linalg.eigh(torch.cov(flat.T))
    axes = axes.flip(1).T.contiguous()
    eye = torch.eye(4, dtype=torch.double)
    haar = (
        torch.tensor(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.double
        )
        / 2
    )
    # Reorder Haar outputs by spatial frequency, keeping channels together.
    spatial = torch.kron(eye, haar).view(4, 4, 16).transpose(0, 1).reshape(16, 16)
    q, r = torch.linalg.qr(
        torch.randn(16, 16, dtype=torch.double, generator=torch.Generator().manual_seed(31415))
    )
    random = q * r.diagonal().sign()
    mats = [
        torch.eye(16),
        random,
        torch.kron(axes, eye),
        spatial,
        joint,
        joint,
        joint,
        joint.view(4, 4, 16).flip(0).reshape(16, 16),
    ]
    return [m.float().to(cal.device) for m in mats]


def band_power(u):
    e = u.reshape(len(u), 4, -1).square().mean(2)
    return e / e.mean(1, keepdim=True)


def expand(x):
    return x.repeat_interleave(4, dim=1)[:, :, None, None]


def receive(code, rms, scale, s, n0, eps, lam, action, blind=False):
    """Inputs are normalized by image RMS. Receiver restores a common calibrated scale.
    The two explicit power policies also invert the relative gain of each band.
    """
    actual = band_power(code)
    if action == 4:
        p = torch.ones_like(s)
    elif action == 6:
        p = mmse_power(s, lam, n0)
    else:
        p = actual
    is_power = action in POWER
    # In the rescaled cases, p is exact per image. Without metadata the inverse
    # can use only the training-set estimate of the relative band energies.
    prior = (lam.expand_as(s) if blind else actual) if is_power else lam.expand_as(s)
    g = s.clamp_min(1e-7)
    base = code * (scale / rms.clamp_min(1e-12))
    if is_power:
        active = actual > 0
        p = torch.where(active, p, 0)
        safe_prior = prior.clamp_min(1e-18)
        safe_actual = actual.clamp_min(1e-18)
        ratio = torch.where(active, p / safe_prior, 0)
        gain = g * ratio.sqrt()
        inv_scale = torch.where(active, (safe_prior / safe_actual).sqrt(), 0)
        base = base * expand(inv_scale)
    else:
        gain = g
    # Inactive modes receive pure noise, with zero Wiener gain. A finite
    # large variance implements alpha -> 0 for the shared DDIM initializer.
    v = expand(n0 * scale**2 / (2 * gain.square().clamp_min(1e-18)))
    obs = torch.where(expand(gain > 0), base, 0) + eps * v.sqrt()
    # Unit Tx-symbol prior matches Wave 2. Also evaluate a band-aware Wiener
    # receiver so unequal natural energy is not penalized by a unit prior.
    denom = g.square() * (p if is_power else torch.ones_like(g))
    w = obs * expand(denom / (denom + n0))
    sig = g.square() * (p if is_power else prior)
    matched = obs * expand(sig / (sig + n0))
    return w, matched, obs, v, p


def decode(vae, ev, x, ref, z):
    size = x.size(-1)
    y = vae.decode(pack(z), None, size)
    return ev(x, y, ref, full=False)


def evaluate_cell(vae, ddim, ev, x, z, ref, eps, s, n0, mats, priors, scale):
    data = {"Wiener": {}, "DDIM": {}}
    bs = 8 if x.size(-1) == 512 else 16
    for i, (name, mat, lam) in enumerate(zip(NAMES, mats, priors)):
        parts = {k: [] for k in data}

        def tx(a, mat=mat):
            return project(a, mat)

        def rx(a, mat=mat):
            return inverse(a, mat)

        for start in range(0, len(x), bs):
            sl = slice(start, start + bs)
            b = z[sl]
            rms = (2 * b.square().mean((1, 2, 3), keepdim=True)).sqrt()
            code = tx(b)

            def metric(latent, sl=sl):
                return decode(vae, ev, x[sl], ref[sl], latent)

            w, matched, obs, v, p = receive(code, rms, scale, s[sl], n0, eps[sl], lam, i)
            linear = metric(rx(w))
            gen = metric(ddim(obs, v, tx, rx, "scalar"))
            prior_stats = linear.copy() if i in POWER else metric(rx(matched))
            if i in POWER:
                wb, _, ob, vb, _ = receive(code, rms, scale, s[sl], n0, eps[sl], lam, i, blind=True)
                blindw = metric(rx(wb))
                blindg = metric(ddim(ob, vb, tx, rx, "scalar"))
            else:
                blindw, blindg = linear.copy(), gen.copy()
            for method, stats, control in [("Wiener", linear, blindw), ("DDIM", gen, blindg)]:
                stats.update({"blind_" + k: v for k, v in control.items()})
                if method == "Wiener":
                    stats.update({"prior_" + k: v for k, v in prior_stats.items()})
                stats.update({f"p{k + 1}": p[:, k] for k in range(4)})
                stats["active_modes"] = (p > 0).sum(1).float()
                parts[method].append(stats)
        for method, seq in parts.items():
            data[method][name] = {k: torch.cat([a[k] for a in seq]) for k in seq[0]}
    return data


@torch.inference_mode()
def main(resume):
    setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    vae = load_model("frozen")
    ddim = Restore()
    ev = Evaluator()
    cal = unpack(encode(vae, images("cal")[:240]), 32, 32)
    scale = (2 * cal.square().mean((1, 2, 3))).sqrt().mean().item()
    mats = transforms(cal)
    priors = [band_power(project(cal, m)).mean(0, keepdim=True) for m in mats]
    result = {
        "calibration": 240,
        "scale": scale,
        "steps": 4,
        "seed_random_orthogonal": 31415,
        "matrices": {n: m.tolist() for n, m in zip(NAMES, mats)},
        "calibration_power": {n: p[0].tolist() for n, p in zip(NAMES, priors)},
        "design": "Natural minus comparator. Exact relative inverse for equal/MMSE. blind_ uses only calibration. prior_ matches Wiener to calibrated natural power.",
        "cells": [],
    }
    if resume and FILE.exists():
        saved = json.loads(FILE.read_text())
        assert all(result[k] == saved[k] for k in result if k != "cells")
        result = saved
    done = {r["tag"] for r in result["cells"]}
    log("calibration", result["calibration_power"])
    for j, name in enumerate(["kodak512", "test150", "coco120"]):
        x = images(name).cuda()
        size = x.shape[-1]
        z = unpack(encode(vae, x), size // 8, size // 8)
        ref = references(ev, x)
        eps = torch.randn(
            (len(z), 16, size // 16, size // 16),
            generator=torch.Generator(device="cuda").manual_seed(321 + j),
            device="cuda",
        )
        for kind in ("Rayleigh", "Kron0.85", "Rician"):
            s = physical(kind, len(x), 600 + j)
            for snr in (0, 6, 12):
                tag = f"e5b_{name}_{kind}_{snr}"
                if tag + "_DDIM" in done:
                    continue
                data = evaluate_cell(
                    vae, ddim, ev, x, z, ref, eps, s, 10 ** (-snr / 10), mats, priors, scale
                )
                for method, stats in data.items():
                    row = record(
                        tag + "_" + method,
                        stats,
                        NAT,
                        dataset=name,
                        channel=kind,
                        snr=snr,
                        receiver=method,
                    )
                    result["cells"].append(row)
                result["peak_reserved_bytes"] = max(
                    result.get("peak_reserved_bytes", 0), torch.cuda.max_memory_reserved()
                )
                save(FILE, result)
                log(
                    tag,
                    len(result["cells"]),
                    [round(float(v["lpips_alex"]), 3) for v in row["means"].values()],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args().resume)
