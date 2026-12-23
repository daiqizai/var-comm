"""Step-2 physical experiments. One immutable cache record per model/seed/cell."""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

import run_step2_multiseed_suite as suite
from run_step2_multiseed_suite import W, Z, H, G, R, CTX, BLIND, GH, HH, CACHE
import step2_channels as ch
import step2_digital as nr
from step2_channels import s1, v, om, CORE, KODAK, EXT, COCO

fc, D = v.fc, v.DEVICE
METRICS = ("PSNR", "MS-SSIM", "LPIPS-Alex", "LPIPS-VGG", "DISTS")
TASK = {KODAK: "DINOv2", EXT: "Top1_pct", COCO: "CLIP-T"}
AGC = ("BCH_soft", "BCH_hard", "Rep3")
STATIC = ("LMMSE", "Official_LMMSE", "Official_genie", "Tuned_genie", "Dynamic", "Nested", "ZC_Bussgang")
PRIMARY = (*suite.ARMS, "WLDA", *STATIC[:4], *s1.DIGITAL)


class Cell(NamedTuple):
    ds: str
    cond: str
    tag: str
    i: int
    k: int = 32
    r: int = 4
    alpha: float = 1.

    @property
    def path(self):
        return CACHE/("cell_"+"_".join(map(str, self))+".npz")

    @property
    def full(self):
        return (self.cond in CORE and (self.k, self.r) == (32, 4)
                and self.tag not in AGC and self.tag != "Ramp")

    @property
    def model(self):
        if self.tag in AGC or self.tag in ("Ramp", "WLDA"):
            return W
        if self.tag in ("Tuned_genie", "ZC_Bussgang"):
            return "LMMSE"
        if self.tag in STATIC and self.tag != "LMMSE":
            return "Official"
        return self.tag


def tags(ds, c, k, r):
    if c in CORE and (k, r) == (32, 4):
        yield from PRIMARY
        if c == "C1":
            yield from ("Dynamic", "Nested")
        if c == "C2":
            yield "ZC_Bussgang"
            if ds == KODAK:
                yield "Ramp"
        yield from AGC
    else:
        yield from (W, Z, H, R, G, CTX, "LMMSE", "WLDA", *s1.DIGITAL)
        if c in ("OFDM_Rapp", "OFDM_IQ"):
            yield "Ramp"
        if c.startswith(("Saleh", "Rapp")):
            yield "ZC_Bussgang"


def cells():
    for ds in ch.DRAWS:
        for c, k, r in ch.grid(ds):
            for tag in tags(ds, c, k, r):
                for i in range(1 if tag in STATIC or tag in s1.DIGITAL else 3):
                    yield Cell(ds, c, tag, i, k, r)
            if ds == KODAK and c in CORE and (k, r) == (32, 4):
                for i in range(3):
                    for alpha in (.25, .5, .75):
                        yield Cell(ds, c, CTX, i, alpha=alpha)


@functools.lru_cache(None)
def digest(path):
    return v.sha(path)


@functools.lru_cache(None)
def sources():
    return {**nr.identity(), "evaluation": v.sha(__file__), "official": v.sha(fc.get_swin_pretrained_ckpt()),
            "meta_lmmse": v.sha(suite.ROOT/"checkpoints/meta_lmmse_mcbr.pt")}


def fingerprint(cell):
    ids = [sources(), cell, ch.DRAWS[cell.ds]]
    if cell.model in suite.ARMS:
        for tag in {cell.model, suite.BASE.get(cell.model, cell.model)}:
            ids.append((tag, digest(suite.checkpoint(tag, cell.i))))
        ids[3:] = sorted(ids[3:])
    if cell.tag in s1.DIGITAL:
        ids.append(digest(nr.path(cell.ds, cell.cond, cell.k, cell.r)))
    return hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()


def read(cell):
    with np.load(cell.path) as record:
        if str(record["fingerprint"]) != fingerprint(cell):
            raise ValueError(f"Stale receipt at {cell.path}")
        data = {k: record[k] for k in record.files if k != "fingerprint"}
    shape = len(ch.DRAWS[cell.ds]), 24 if cell.ds == KODAK else 200
    assert data["scores"].shape == (*shape, 6 if cell.full else 1)
    assert all(np.isfinite(a).all() for a in data.values())
    return data


def save(cell, **data):
    tmp = cell.path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, fingerprint=fingerprint(cell), **data)
    tmp.replace(cell.path)
    return read(cell)


class Dataset:
    def __init__(self, ds, metric):
        self.name = ds
        self.kodak = ds == KODAK
        if self.kodak:
            _, self.raw, _ = fc.load_kodak24_fullres()
        elif ds == EXT:
            self.raw, labels, _ = fc.load_imagenet_ext200()
            self.labels = torch.as_tensor(labels, device=D)
        else:
            self.raw, captions, _ = fc.load_coco256_val200()
            self.text = metric.encode_captions(captions)
        self.metric = metric
        groups = {}
        for i, x in enumerate(self.raw):
            groups.setdefault(x.shape, []).append(i)
        size = 3 if self.kodak else 25
        self.batches = []
        self.dino = {}
        for group in groups.values():
            for j in range(0, len(group), size):
                ix = group[j:j+size]
                x = torch.from_numpy(np.stack([self.raw[i] for i in ix])).to(D).float()/255
                self.batches.append((ix, x))
                if self.kodak:
                    self.dino[ix[0]] = self.feature(x)

    def feature(self, x):
        m = self.metric
        if self.name == EXT:
            with torch.autocast("cuda", dtype=torch.float16):
                return m.conv(m.conv_tf(x)).float().argmax(-1)
        if self.name == COCO:
            z = fc.tvf.resize(x, 224, interpolation=fc.InterpolationMode.BICUBIC, antialias=True)
            z = fc.tvf.normalize(fc.tvf.center_crop(z, [224, 224]), [0.48145466, 0.4578275, 0.40821073],
                                 [0.26862954, 0.26130258, 0.27577711])
            return F.normalize(m.clip_jit.encode_image(z.to(next(m.clip_jit.parameters()).dtype)).float(), dim=-1)
        z = fc.tvf.normalize(F.interpolate(x, (224, 224), mode="bicubic", align_corners=False),
                             [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        with torch.autocast("cuda", dtype=torch.float16):
            return F.normalize(m.dino.forward_features(z)["x_norm_clstoken"].float(), dim=-1)

    def score(self, ix, y, x, full):
        y = y.clamp(0, 1)
        psnr = fc.batch_psnr(y, x)
        if not full:
            return psnr[:, None]
        feat = self.feature(y)
        if self.kodak:
            task = (feat*self.dino[ix[0]]).sum(-1)
        elif self.name == EXT:
            task = (feat == self.labels[ix]).float()*100
        else:
            task = (feat*self.text[ix]).sum(-1)
        lp = [fn(y*2-1, x*2-1).flatten() for fn in (self.metric.lpips_net, self.metric.vgg)]
        dists = self.metric.dists_net(y, x, require_grad=False, batch_average=False).flatten()
        return torch.stack([psnr, fc.batch_msssim(y, x), *lp, dists, task], -1)


def make_metrics():
    import lpips
    local = fc.SEMTRACK_ROOT/"runtime/torch"
    if (local/"hub/checkpoints/vgg16-397923af.pth").exists():
        os.environ.setdefault("TORCH_HOME", str(local))
    m = fc.FormalMetricEvaluator(D)
    m.vgg = lpips.LPIPS(net="vgg", version="0.1", pretrained=True, verbose=False).to(D).eval()
    m.vgg.requires_grad_(False)
    return m


@functools.lru_cache(None)
def model(tag, i):
    if tag in ("Official", "LMMSE"):
        m = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, device=D)
        if tag == "LMMSE":
            om.load_verified_ckpt(m, v.CKPT/"meta_lmmse_mcbr.pt", D, expected_head_only=False)
    else:
        meta = torch.load(suite.checkpoint(tag, i), map_location="cpu", weights_only=True)["manifest"]
        cal = meta["calibration"]
        assert cal["n"] == 500 and cal["tau_high"] == 2*cal["tau_low"]
        m = suite.build(tag, i, cal)
        suite.restore(m, tag, i, cal)
    return m.eval()


def official_awgn(m, x, gen, dynamic):
    # Reference-only ideal gain and support, as in the official AWGN channel.
    b, _, h, w = x.shape
    snr = x.new_full((b,), 10.)
    fc.resize_swin_backbone(m.encoder, m.decoder, h, w)
    if dynamic:
        tokens, mask = m.encoder(x, 10., 32, "SwinJSCC_w/_SAandRA")
        assert torch.all(mask[:, 0].sum(-1) == 32)
        z = tokens.transpose(1, 2).reshape(b, 320, h//16, w//16)
        ids = torch.where(mask[:, 0].bool())[1].view(b, 32)
    else:
        z = fc.swin_encode_320(m.encoder, m.decoder, x, snr, 32)
        ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=D).expand(b, -1)
    ids = ids[:, :, None, None].expand(-1, -1, h//16, w//16)
    sel = z.gather(1, ids)
    amp = (2*sel.square().mean((1, 2, 3), True)).sqrt()
    noise = torch.randn(sel.shape, device=D, generator=gen)*math.sqrt(.05)
    y = torch.zeros_like(z).scatter(1, ids, sel+noise*amp)
    return fc.swin_decode_320(m.encoder, m.decoder, y, snr)


@functools.lru_cache(None)
def bussgang(family, ibo):
    u, w = s1.roots_laguerre(256)
    a = ch.gain(u, family, ibo)
    h = complex(w@(u*a))
    return h, float(w@(u*abs(a)**2)-abs(h)**2)


def known_pa(m, x, c, gen):
    family = "Saleh" if c.startswith("Saleh") else "Rapp"
    _, snr, ibo = ch.spec(c)
    h, distortion = bussgang(family, ibo)
    nom = x.new_full((len(x),), snr)
    z = fc.swin_encode_320(m.encoder, m.decoder, x, nom, 32)
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=D)
    s, amp, grid = om.pack_kch_to_frames(z.index_select(1, ids))
    p = v.pilots(True, 4, D).expand(len(s), -1, -1)
    y = ch.channel(torch.cat([p, s], -1), c, gen)
    _, ls, _, _ = om.subband_robust_lmmse_var(p, y[..., :4], y[..., 4:])
    a = ls[..., None]*h/complex(ch.gain(1., family, ibo))
    sh = a.conj()*y[..., 4:]/(a.abs().square()+distortion+10**(-snr/10))
    sel, _ = om.unpack_frames_to_kch(sh, torch.zeros_like(sh.real), amp, grid)
    return fc.swin_decode_320(m.encoder, m.decoder, torch.zeros_like(z).index_copy(1, ids, sel), nom)


def header_encode(idx, mode):
    if mode != "Rep3":
        return om.encode_inband_agc_qpsk(idx, "inband_rm32_16sym", idx.device)
    base = om.encode_inband_agc_qpsk(idx, "inband_uncoded_5sym", idx.device)
    return torch.cat([base[:, ::3][:, :5].repeat(1, 3, 1), base[:, -1:]], 1)


def header_decode(y, sigma, mode):
    if mode == "BCH_soft":
        return om.decode_inband_agc_qpsk(y, sigma, "inband_rm32_16sym")
    if mode == "BCH_hard":
        cb, _ = om.get_rm32_10_12_qpsk_codebook(y.device)
        # Integer correlations give exact Hamming ties. Argmax chooses the lowest index.
        return (y.real.sign()@cb.real.sign().T + y.imag.sign()@cb.imag.sign().T).argmax(-1)
    weighted = y/sigma.square().clamp(.01, 2.25)
    bits = torch.view_as_real(weighted[:, :15].reshape(-1, 3, 5).sum(1)).flatten(1) < 0
    return (bits.long() << torch.arange(10, device=y.device)).sum(-1)


def agc(m, x, c, gen, mode):
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=D)
    nom = x.new_full((len(x),), ch.nominal(c))
    z = fc.swin_encode_320(m.encoder, m.decoder, x, nom, 32)
    s, amp, grid = v.pack(z.index_select(1, ids), 32, 5)
    idx = om.amp_to_10bit_index(amp)
    p = v.pilots(False, 4, D).expand(len(s), -1, -1)
    y = ch.channel(torch.cat([p, header_encode(idx, mode), s], -1), c, gen)
    a = m.oma(p, y[..., :4], y[..., 4:])
    sh, sigma = a["s_hat"], a["sigma_sym"]
    decoded = header_decode(sh[:, :, 0], sigma[:, :, 0], mode)
    sel, _ = v.unpack(sh[..., 1:], sigma[..., 1:], om.index_10bit_to_amp(decoded), grid)
    snr = a["est_snr_db"].reshape(len(x), -1).mean(1)
    rec = fc.swin_decode_320(m.encoder, m.decoder, torch.zeros_like(z).index_copy(1, ids, sel), snr)
    return rec, {"header_errors": (decoded != idx).reshape(len(x), -1)}


def forward(cell, m, x, gen):
    ds, c, tag, i, k, r, alpha = cell
    if tag in ("Dynamic", "Nested"):
        return official_awgn(m, x, gen, tag == "Dynamic"), {}
    if tag in ("Official_genie", "Tuned_genie"):
        return s1.genie(x, m, c, gen), {}
    if tag == "ZC_Bussgang":
        return known_pa(m, x, c, gen), {}
    if tag in AGC:
        return agc(m, x, c, gen, tag)
    if tag == "WLDA" and (k, r) == (32, 4) and c in CORE:
        return s1.run_model("V3_WLDA", {v.FAST: m}, x, c, gen)
    def link(tx):
        return ch.channel(tx, c, gen)
    if tag in ("LMMSE", "Official_LMMSE"):
        return m.forward_codec(x, link, tx_nominal_snr_db=ch.nominal(c), rate_k=k, n_probes_per_sb=r,
                               flow_steps=0, alpha=0., return_audit=True)
    if tag == "WLDA":
        nom = x.new_full((len(x),), ch.nominal(c))
        z = fc.swin_encode_320(m.encoder, m.decoder, x, nom, k)
        ids = torch.tensor(fc.SWIN_NESTED_96[:k], device=D)
        s, amp, grid = v.pack(z.index_select(1, ids), k, r)
        p = v.pilots(False, r, D).expand(len(s), -1, -1)
        y = link(torch.cat([p, s], -1))
        a = v.wl_anchor(p, y[..., :r], y[..., r:], *m.oma.tau)
        sel, _ = v.unpack(a["s_anchor"], torch.zeros_like(s.real), amp, grid)
        snr = a["snr"].reshape(len(x), -1).mean(1)
        rec = fc.swin_decode_320(m.encoder, m.decoder, torch.zeros_like(z).index_copy(1, ids, sel), snr)
        return rec, dict(g_wl=a["gate"], smoothing=a["blend"])
    m.ramp = tag == "Ramp"
    return v.forward(m, x, link, ch.nominal(c), k, r, alpha)


def score_digital(cell, ds):
    with np.load(nr.path(cell.ds, cell.cond, cell.k, cell.r)) as data:
        assert str(data["source"]) == str(nr.identity())
        a = data["data"][:, :, s1.DIGITAL.index(cell.tag)]
    if not cell.full:
        return save(cell, scores=a[..., 2:3], outage=a[..., 1])
    if not hasattr(ds, "packets"):
        eng = fc.Authentic5GNRLDPCEngine()
        ds.packets = s1.prepare_digital(ds, eng, ladder_tag=nr.TAGS[cell.ds])[0]
    scores = torch.empty((*a.shape[:2], 6), device=D)
    for j, draw in enumerate(a):
        for ix, x in ds.batches:
            y = torch.full_like(x, .5)
            for b, idx in enumerate(ix):
                mcs, outage = draw[idx, :2]
                if not outage:
                    rgb = ds.packets[idx][int(mcs)][1]["rec_u8"]
                    y[b] = torch.from_numpy(rgb).to(D).float()/255
            scores[j, ix] = ds.score(ix, y, x, True)
    scores = scores.cpu().numpy()
    np.testing.assert_allclose(scores[..., 0], a[..., 2], atol=2e-5, rtol=0)
    return save(cell, scores=scores, outage=a[..., 1], mcs=a[..., 0], bler=a[..., 3])


def evaluate(cell, ds):
    if cell.tag in s1.DIGITAL:
        return score_digital(cell, ds)
    m = model(cell.model, cell.i)
    draws = ch.DRAWS[cell.ds]
    shape = (len(draws), len(ds.raw))
    arrays = {"scores": torch.empty((*shape, 6 if cell.full else 1), device=D)}
    for j, draw in enumerate(draws):
        gen = torch.Generator(device=D).manual_seed(draw)
        for ix, x in ds.batches:
            y, a = forward(cell, m, x, gen)
            arrays["scores"][j, ix] = ds.score(ix, y, x, cell.full)
            for key in ("g_wl", "smoothing", "c_global", "header_errors"):
                if key not in a or (key == "c_global" and not (cell.tag == W and cell.full)):
                    continue
                values = a[key].reshape(len(ix), -1)
                if key not in arrays:
                    arrays[key] = values.new_empty((*shape, values.shape[1]))
                arrays[key][j, ix] = values
    return save(cell, **{k: a.cpu().numpy() for k, a in arrays.items()})


def calibration_features(i):
    """Fit diagnostic on validation frames only. A separate draw stream per channel."""
    m = model(W, i)
    m.ramp = False
    val = fc.load_imagenet_train_val()[1]
    features = []
    for j, c in enumerate(CORE):
        gen = torch.Generator(device=D).manual_seed(9201+j)
        batch = []
        for data in np.array_split(val, 20):
            x = torch.from_numpy(data).to(D).float()/255
            _, audit = forward(Cell(KODAK, c, W, i), m, x, gen)
            batch.append(audit["c_global"])
        features.append(torch.cat(batch))
    dst = CACHE/f"lda_{i}.npz"
    with dst.with_suffix(".tmp").open("wb") as f:
        np.savez(f, features=torch.stack(features).cpu().numpy(), fingerprint=fingerprint(Cell(KODAK, "C1", W, i)))
    dst.with_suffix(".tmp").replace(dst)


def latency(record):
    import run_step1_cuda_graphs as graphs
    # TorchScript compiles the complete wl_anchor function. Fusion is backend dependent.
    result = dict(device=record, precision="FP32", repeats=40, warmup=10, lengths={})
    stream = torch.cuda.Stream()
    models = {"LMMSE": model("LMMSE", 0), v.HUA: model(H, 0), v.FAST: model(W, 0)}
    labels = {"LMMSE": "LMMSE", v.HUA: H, v.FAST: W}
    stream.wait_stream(torch.cuda.current_stream())
    eager = v.wl_anchor
    scripted = torch.jit.script(eager)
    with torch.cuda.stream(stream):
        for nd in (252, 508, 1020):
            torch.cuda.manual_seed(1021+nd)
            src = torch.randn(1, 16, nd, device=D, dtype=torch.complex64)
            methods = {}
            for tag, m in models.items():
                torch.cuda.manual_seed(20261234+nd)
                methods[labels[tag]] = s1.latency_functions(tag, m, src)
            table = {tag: {} for tag in methods}
            for j, key in enumerate(("equalizer", "full_rx")):
                fns = {tag: fn[j] for tag, fn in methods.items()}
                def via_script():
                    try:
                        v.wl_anchor = scripted
                        return fns[W]()
                    finally:
                        v.wl_anchor = eager
                eager_y = fns[W]()
                script_y = via_script()
                torch.testing.assert_close(script_y, eager_y, rtol=1e-5, atol=2e-6)
                script_tag = W+"_script"
                fns[script_tag] = via_script
                table.setdefault(script_tag, {})
                samples = {t: [] for t in fns}
                tags_here = list(fns)
                for rep in range(-10, 40):
                    for index in range(len(fns)):
                        t = tags_here[(rep+index) % len(fns)]
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        fns[t]()
                        torch.cuda.synchronize()
                        if rep >= 0:
                            samples[t].append((time.perf_counter_ns()-start)*1e-6)
                for t, values in samples.items():
                    table[t][key+"_eager_ms"] = float(np.median(values))
                    table[t][key+"_eager_p90"] = float(np.percentile(values, 90))
                graphs.measure(fns, key+"_graph", table)
            result["lengths"][nd] = table
            print(nd, table, flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    result["sources"] = sources()
    result["graphs_sha"] = v.sha(graphs.__file__)
    result["models"] = {tag: digest(suite.checkpoint(tag, 0)) for tag in (H, W)}
    path = CACHE/"latency.json"
    path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    path.with_suffix(".tmp").replace(path)


@torch.no_grad()
def main(stage, shard, record):
    if stage == "latency":
        return latency(record)
    work = [c for j, c in enumerate(cells()) if j % 2 == shard and
            (stage != "digital" or c.tag in s1.DIGITAL)]
    print("cells", len(work), flush=True)
    metric = make_metrics()
    if stage == "eval":
        for i in range(shard, 3, 2):
            if not (CACHE/f"lda_{i}.npz").exists():
                calibration_features(i)
    # Check the three metric paths first, then finish one dataset at a time.
    datasets = {}
    for ds_name in ch.DRAWS:
        ds = Dataset(ds_name, metric)
        datasets[ds_name] = ds
        for cell in work:
            if cell.ds == ds_name and not cell.path.exists():
                evaluate(cell, ds)
                print("first", cell, flush=True)
                break
    for j, cell in enumerate(work):
        if cell.path.exists():
            read(cell)
            continue
        start = time.monotonic()
        data = evaluate(cell, datasets[cell.ds])
        print(j+1, cell.path.name, float(data["scores"][..., 0].mean()),
              round(time.monotonic()-start, 2), flush=True)
    print("Verified", len(work), flush=True)
