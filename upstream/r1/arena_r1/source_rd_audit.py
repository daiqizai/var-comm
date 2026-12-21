"""Cache decoded source clips, then score and integrate on common support."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from arena_r1.codec_r1 import decode, encode, i420_8, options, payload, rgb, yuv
from arena_r1.dataset_r1 import EXTRA, HERE, SPECS, dump, frames, names

CACHE = Path(os.environ["RT"]) / "rd"
CACHE.mkdir(exist_ok=True)
SUITES = ("hd720", "xiph120")
CONV = {f"{c}_{p}_zl": (c, p) for c in ("x265", "x264") for p in ("veryslow", "medium", "ultrafast")}
CONV.update({f"VVC_vvenc_{p}_ldp": ("vvenc", p) for p in ("medium", "fast")})
NEURAL = ["DCVC-RT_" + k for k in ("Monolithic", "Progressive_Full", "Progressive_BaseMAP")]


def qps(method):
    return (8, 20, 32, 44, 54, 63) if method in NEURAL else (22, 27, 32, 37, 42, 48)


def jobs(methods):
    for suite in SUITES:
        for name in names(suite):
            for method in methods:
                for q in qps(method):
                    yield suite, name, method, q


def path(job):
    return CACHE / "_".join(map(str, job))


@lru_cache(2)
def originals(suite, name):
    return np.stack(list(map(yuv, frames(suite, name))))


def save(job, rec, bits, **meta):
    np.save(path(job).with_suffix(".npy"), rec)
    dump(path(job).with_suffix(".json"), dict(frame_bits=bits, **meta))


def conventional(job):
    suite, name, method, qp = job
    meta = path(job).with_suffix(".json")
    if meta.exists() and (method.startswith("VVC") or "annexb_bits" in json.loads(meta.read_text())):
        return
    if name in EXTRA and not (HERE / "data/hd720_manifest.json").exists():
        raise FileNotFoundError("Run dataset_r1.py first")
    c, p = CONV[method]
    gop = SPECS[suite][1]
    src = originals(suite, name)
    out = []
    bits = []
    wire = []
    for j in range(0, len(src), gop):
        packets = encode(src[j : j + gop], c, p, gop, qp)
        wire.extend(8 * len(pkt) for pkt in packets)
        packets = [payload(pkt, c) for pkt in packets]
        out.append(i420_8(decode(packets, c)))
        bits.extend([8 * len(pkt) for pkt in packets])
    rec = np.concatenate(out)
    if meta.exists():
        assert wire == json.loads(meta.read_text())["frame_bits"]
        assert np.array_equal(rec, np.load(path(job).with_suffix(".npy")))
        dump(meta, dict(frame_bits=bits, annexb_bits=wire))
    else:
        save(job, rec, bits, annexb_bits=wire)
    print(job, flush=True)


def run_conv():
    from multiprocessing import Pool

    tasks = [j for j in jobs(CONV) if not path(j).with_suffix(".json").exists()]
    if not tasks:
        return
    tasks.sort(key=lambda j: (j[1] in EXTRA, CONV[j[2]][0] != "vvenc", j[0], -j[-1]))
    with Pool(int(os.getenv("WORKERS", 36))) as pool:
        for _ in pool.imap_unordered(conventional, tasks):
            pass


def neural():
    if all(path(j).with_suffix(".json").exists() for j in jobs(NEURAL)):
        return
    from arena_r1.dcvc_r1 import S2WNVCCodec, rgb2ycbcr, rgb8, tensor, torch

    model = S2WNVCCodec()
    with torch.no_grad():
        for suite, name, _, q in jobs(NEURAL[:1]):
            batch = [(suite, name, m, q) for m in NEURAL]
            if all(path(j).with_suffix(".json").exists() for j in batch):
                continue
            src = frames(suite, name)
            model.size = tuple(src.shape[1:3])
            seq = rgb2ycbcr(tensor(src.copy()))
            full, base, mono_bits, base_bits, split_bits = [], [], [], [], []
            for j, x in enumerate(seq.split(1)):
                if j % SPECS[suite][1] == 0:
                    f = b = None
                f, m, a, e = model.packets(x, f, q)
                b, size = model.packets(x, b, q, True)
                full.append(f.frame)
                base.append(b.frame)
                mono_bits.append(m * 8)
                split_bits.append([a * 8, e * 8])
                base_bits.append(size * 8)
            rec = rgb8(torch.cat(full))
            save(batch[0], rec, mono_bits)
            save(batch[1], rec, [sum(v) for v in split_bits], packet_bits=split_bits)
            save(batch[2], rgb8(torch.cat(base)), base_bits)
            print(batch[0], flush=True)


METRICS = ["psnr_y", "psnr_yuv611", "psnr_rgb", "ms_ssim", "lpips"]
METHODS = [*NEURAL, *CONV]


def measure():
    if all(path(j).with_suffix(".metrics").exists() for j in jobs(METHODS)):
        return
    import lpips
    import torch
    from pytorch_msssim import ms_ssim

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.42)
    model = lpips.LPIPS(net="alex", verbose=False).eval().cuda()

    def cuda(x):
        return torch.from_numpy(np.ascontiguousarray(x)).cuda().float()

    @lru_cache(3)
    def source(s, n):
        a = np.array(frames(s, n), copy=True)
        return cuda(a).permute(0, 3, 1, 2).contiguous(), cuda(originals(s, n)).flatten(1)

    def psnr(e):
        return 10 * torch.log10(65025 / e.square().flatten(1).mean(1).clamp_min(1.0e-10))

    pending = {
        j: path(j).with_suffix(".metrics")
        for j in jobs(METHODS)
        if not path(j).with_suffix(".metrics").exists()
    }
    with torch.inference_mode():
        while pending:
            keys = {p.stem for p in CACHE.glob("*.json")}
            ready = [j for j in pending if path(j).name in keys]
            if not ready:
                raise FileNotFoundError(f"Missing decoded data for {next(iter(pending))}")
            for job in ready:
                s, n, m, q = job
                src, y0 = source(s, n)
                p = path(job)
                rec = np.load(p.with_suffix(".npy"))
                if m in NEURAL:
                    y1 = np.stack(list(map(yuv, rec)))
                else:
                    y1 = rec
                    rec = np.stack(list(map(rgb, rec)))
                T, H, W, _ = rec.shape
                y, u, v = (y0 - cuda(y1).flatten(1)).split([H * W, H * W // 4, H * W // 4], dim=1)
                Y = psnr(y)
                weighted = (6 * Y + psnr(u) + psnr(v)) / 8
                dst = cuda(rec).permute(0, 3, 1, 2).contiguous()
                rgbscore = psnr(src - dst)
                batch = 12 if H == 720 else 60
                sim, percept = [], []
                for x, z in zip(src.split(batch), dst.split(batch)):
                    sim.append(ms_ssim(x / 255, z / 255, data_range=1, size_average=False))
                    percept.append(model(x / 127.5 - 1, z / 127.5 - 1).flatten())
                scores = (
                    torch.stack([Y, weighted, rgbscore, torch.cat(sim), torch.cat(percept)])
                    .cpu()
                    .numpy()
                )
                dump(pending.pop(job), dict(zip(METRICS, scores.mean(axis=1, dtype=float).tolist())))
                if len(pending) % 10 == 0:
                    print(len(pending), "remaining", flush=True)


REFERENCES = ("x265_veryslow_zl", "VVC_vvenc_medium_ldp")
DOMAINS = METRICS[:3]


def bd(test, reference, metric):
    """Integrate monotone PCHIP curves in log(rate), using no extrapolation."""
    from scipy.interpolate import PchipInterpolator

    def frontier(curve):
        points = []
        for x, y in sorted([(np.log(r["bpp"]), r[metric]) for r in curve], key=lambda p: (p[0], -p[1])):
            if not points or y > points[-1][1]:
                points.append((x, y))
        return np.asarray(points)

    a, b = frontier(test), frontier(reference)
    out = {"points": [len(a), len(b)]}
    for k, label in enumerate(("bd_psnr_db", "bd_rate_pct")):
        low = max(a[0, k], b[0, k])
        high = min(a[-1, k], b[-1, k])
        axis = "quality_support_db" if k else "rate_support_bpp"
        if low >= high:
            out[label] = out[axis] = None
            continue
        out[axis] = [low, high] if k else np.exp([low, high]).tolist()
        areas = [
            PchipInterpolator(c[:, k], c[:, 1 - k], extrapolate=False).integrate(low, high)
            for c in (a, b)
        ]
        delta = float((areas[0] - areas[1]) / (high - low))
        out[label] = float(100 * np.expm1(delta)) if k else delta
    return out


def mean(values):
    return float(np.mean(values, dtype=float))


def make_curves(rows):
    result = {}
    for m in METHODS:
        result[m] = []
        for q in qps(m):
            group = [r for r in rows if r["method"] == m and r["qp"] == q]
            result[m].append(dict(qp=q, **{k: mean([g[k] for g in group]) for k in ["bpp", *METRICS]}))
    return result


def comparisons(curves):
    return {
        ref: {m: {k: bd(c, curves[ref], k) for k in DOMAINS} for m, c in curves.items()}
        for ref in REFERENCES
    }


def gap(curves, rows):
    out = []
    for mono, full, base in zip(*(curves[m] for m in NEURAL)):
        q = mono["qp"]

        def total(m):
            return sum(sum(r["frame_bits"]) for r in rows if r["method"] == m and r["qp"] == q)

        assert all(full[k] == mono[k] for k in METRICS)
        extra = total(NEURAL[1]) - total(NEURAL[0])
        n = sum(len(r["frame_bits"]) for r in rows if r["method"] == NEURAL[0] and r["qp"] == q)
        out.append(
            dict(
                qp=q,
                extra_bits=extra,
                header_bits=64 * n,
                rans_delta_bits=extra - 64 * n,
                extra_bytes_per_frame=extra / (8 * n),
                extra_pct=extra * 100 / total(NEURAL[0]),
                full_minus_base={k: full[k] - base[k] for k in METRICS},
            )
        )
    return out


def report():
    import shlex

    import av

    rows = []
    configs = {}
    for job in jobs(METHODS):
        suite, name, m, q = job
        p = path(job)
        meta = json.loads(p.with_suffix(".json").read_text())
        scores = json.loads(p.with_suffix(".metrics").read_text())
        t, gop = SPECS[suite]
        assert len(meta["frame_bits"]) == t
        assert all(x > 0 and x % 8 == 0 for x in meta["frame_bits"])
        pixels = t * (720 * 1280 if suite == "hd720" else 256**2)
        if m in CONV:
            if m.startswith("x"):
                assert "annexb_bits" in meta
            meta.setdefault("annexb_bits", meta["frame_bits"])
            c, preset = CONV[m]
            opt = options(c, preset, gop, q)
            if c == "vvenc":
                size = "1280x720" if suite == "hd720" else "256x256"
                opt = shlex.join(
                    [
                        "vvencFFapp",
                        *opt,
                        "-s",
                        size,
                        "-f",
                        str(gop),
                        "-i",
                        "-",
                        "-b",
                        "/proc/self/fd/{fd}",
                    ]
                )
            configs.setdefault(suite, {}).setdefault(m, {})[q] = opt
        rows.append(
            dict(
                suite=suite,
                name=name,
                method=m,
                qp=q,
                gop=gop,
                bpp=sum(meta["frame_bits"]) / pixels,
                **scores,
                **meta,
            )
        )
    curves, bd_all, per_clip, gaps = {}, {}, {}, {}
    for suite in SUITES:
        subset = [r for r in rows if r["suite"] == suite]
        curves[suite] = make_curves(subset)
        bd_all[suite] = comparisons(curves[suite])
        gaps[suite] = gap(curves[suite], subset)
        per_clip[suite] = {
            n: comparisons(make_curves([r for r in subset if r["name"] == n])) for n in names(suite)
        }
    info = dict(
        pyav=av.__version__,
        vvenc="1.14.0",
        encoder_options=configs,
        neural=dict(
            weights=["cvpr2025_image.pth.tar", "cvpr2025_video.pth.tar"],
            qps=qps(NEURAL[0]),
            monolithic_header=0,
            progressive_bytes_per_header=4,
            split_after=1,
            stage_count={"I": 4, "P": 2},
            base_history="closed-loop conditional means",
        ),
        scoring="Frame-average PSNR in dB. I420 (6Y+U+V)/8. RGB8 MS-SSIM and AlexNet LPIPS. Equal clip means.",
        rate="Actual bytes. Omit encoder identification SEI. Original Annex B lengths retained. No wireless framing.",
        integration="PCHIP, natural log bpp, pairwise intersection on increasing frontier, null for no support.",
        curves=curves,
        bd=bd_all,
        bd_per_clip=per_clip,
        packetization=gaps,
        clips=rows,
    )
    dump(HERE / "source_rd_r1.json", info)
    lines = [
        "# Error-free source coding",
        "",
        "Each suite uses every frame at native resolution. Quality is averaged over frames and then clips. Rates use the actual byte counts and original pixel count. The six QPs are fixed, so the realized ranges depend on the content.",
        "",
        "I420 PSNR uses the weighted mean of component PSNRs in dB, with weights 6, 1 and 1. Conventional YUV scores use decoded planes directly. VVC 10-bit samples are rounded to eight bits. RGB MS-SSIM and AlexNet LPIPS use the same RGB8 reconstruction as RGB PSNR.",
        "",
        "Annex B includes parameter sets at each GOP. Only the optional encoder identification SEI is removed. The JSON retains original lengths. DCVC-RT monolithic counts raw rANS bytes. Each progressive packet carries a four-byte header. The enhancement includes all remaining stages, three on I frames and one on P frames. BaseMAP feeds its own conditional-mean reconstructions into later predictions.",
        "",
    ]

    def fmt(v):
        return "—" if v is None else f"{v:+.3f}"

    for s in SUITES:
        lines.extend(
            [
                f"## {s} · {len(names(s))} clips × {SPECS[s][0]} frames · GOP {SPECS[s][1]}",
                "",
                "### Packetization and reconstruction gaps",
                "",
                "Overhead is Full minus monolithic. Quality differences are Full minus BaseMAP at the same QP. A negative LPIPS difference favors Full.",
                "",
                "| QP | Extra bytes/frame | Extra rate (%) | ΔY (dB) | ΔYUV (dB) | ΔRGB (dB) | ΔMS-SSIM | ΔLPIPS |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for v in gaps[s]:
            lines.append(
                f"| {v['qp']} | {v['extra_bytes_per_frame']:.3f} | {v['extra_pct']:.3f} | "
                + " | ".join(f"{v['full_minus_base'][k]:+.5f}" for k in METRICS)
                + " |"
            )
        for ref in REFERENCES:
            lines.extend(
                [
                    "",
                    f"### BD relative to `{ref}`",
                    "",
                    "Each pair uses its common support. Negative BD-rate and positive BD-PSNR favor the row codec. A dash indicates no overlap. The JSON gives the integration bounds and per-clip estimates.",
                    "",
                    "| Codec | Y rate (%) | Y (dB) | YUV rate (%) | YUV (dB) | RGB rate (%) | RGB (dB) |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for m, metrics in bd_all[s][ref].items():
                lines.append(
                    f"| {m} | "
                    + " | ".join(
                        fmt(metrics[k][v]) for k in DOMAINS for v in ("bd_rate_pct", "bd_psnr_db")
                    )
                    + " |"
                )
        lines.extend(
            [
                "",
                "### Measured points",
                "",
                "| Codec | QP | bpp | Y (dB) | YUV (dB) | RGB (dB) | MS-SSIM | LPIPS |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m, pts in curves[s].items():
            for r in pts:
                lines.append(
                    f"| {m} | {r['qp']} | {r['bpp']:.6f} | "
                    + " | ".join(f"{r[k]:.5f}" for k in METRICS)
                    + " |"
                )
        lines.append("")
    (HERE / "source_rd_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument(
        "stage", choices=("all", "conv", "neural", "score", "report"), nargs="?", default="all"
    )
    stage = cli.parse_args().stage
    for name, fn in [("conv", run_conv), ("neural", neural), ("score", measure), ("report", report)]:
        if stage in ("all", name):
            fn()
