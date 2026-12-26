"""Paired Rayleigh comparisons and COCO caption alignment."""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..baselines import R1, SDEigen, condition, encode_bpg, select_links, swin_reconstruct
from ..basis import RECT as CONFIG
from ..bridge import sample_anisotropic_posterior_bridge
from ..data import (
    atomic_json_dump, load_coco100_512_with_captions, load_ext400_with_labels,
    load_kodak24_256, rgb,
)
from ..env import CONFIGS, RESULTS
from ..lmmse import Slot, make_meta_5d, zero_decode_machine_metrics
from ..metrics import paired_bootstrap_ci
from ..models import rae_decode_batches, rae_encode_batches
from .common import SEED as HEAD_SEED, restore

R2 = [(b, snr) for b in (1024, 4096) for snr in (0., 4., 8.)]
VIS_IDS = {"ext200": [3, 14, 27, 45], "kodak24": [0, 4, 14, 22]}
DET, STOCH, AUTO = "AnisoBridge_Det", "AnisoBridge_Stoch", "AnisoBridge_Auto"


def empirical_power(kron, y):
    coeff = kron.to_kronecker(y).flatten(1)

    def measured(a):
        unit = coeff[:, a.idx] / a.std
        return round((a.p * unit.square()).mean().item(), 4)

    return {
        f"B_{b}": dict(
            Kronecker_RAE_Utility_mean_complex_sym_power=measured(kron.allocate(g, r)),
            RAE_16x16_PCA_mean_complex_sym_power=measured(
                kron.allocate(16, 2*b//256, pca=True, uniform=True)
            ),
            Official_SwinJSCC_per_image_norm_power=1.,
            SD_VAE_EigenJSCC_per_image_norm_power=1.,
        )
        for b, (g, r) in CONFIG.items()
    }


def sensitivity(scores, mask):
    """Repeat the Swin summary on images disjoint from the nested template."""
    output = {}
    for key, name, digits in (("lpips", "lpips", 4), ("psnr", "psnr", 3),
                              ("pix_cls1000_top1", "pix_top1", 2)):
        scale = 100 if name == "pix_top1" else 1
        output["ext200_" + name] = round(float(scores[key].mean()) * scale, digits)
        output["ext193_disjoint_" + name] = round(float(scores[key][mask].mean()) * scale, digits)
    return output


def summarize(metrics, selected):
    for name, arm in metrics.items():
        for key, values in arm.items():
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f"Invalid per-image values for {name}/{key}")
    arms = {name: {k: paired_bootstrap_ci(v) for k, v in arm.items()}
            for name, arm in metrics.items()}
    arms[AUTO] = arms[selected]
    deltas = {
        name: {k: paired_bootstrap_ci(metrics[selected][k], v) for k, v in arm.items()
               if k in metrics[selected]}
        for name, arm in metrics.items() if name != selected
    }
    return dict(arms=arms, auto_mode=selected, paired_auto_minus_arm=deltas)


def visual(x, ids):
    return (x[ids].clamp(0, 1).permute(0, 2, 3, 1)*255).round().byte().cpu().numpy()


class DatasetRun:
    def __init__(self, models, name, images, seed, labels=None, captions=None):
        self.m, self.name, self.x, self.seed = models, name, images, seed
        self.labels = labels
        assert images.shape == ({"ext200": 200, "kodak24": 24, "coco100": 100}[name], 3, 256, 256)
        self.dino = models.ev.dino_tokens(images)
        self.clip = models.rich.encode_clip_img(images)
        self.text = models.rich.encode_text_refs(captions) if captions is not None else None
        self.z = rae_encode_batches(models.rae, images, bs=32)
        self.y = models.w(self.z)
        self.sd = SDEigen(models.vae, images) if name != "coco100" else None

    def machine(self, z):
        raw = zero_decode_machine_metrics(self.z, z)
        scores = dict(zd_ret_top1=raw["zd_top1_acc"], zd_seg_iou=raw["zd_seg_iou"])
        if self.labels is not None:
            pred = self.m.head(F.normalize(z.mean(1), dim=-1)).argmax(-1)
            scores["zd_cls1000_top1"] = (pred.cpu().numpy() == self.labels).astype(np.float32)
        return scores

    def score(self, rec, machine=None):
        assert rec.shape == self.x.shape
        scores = self.m.rich.evaluate(self.x, rec, self.dino, self.clip, self.text, self.labels)
        if machine is not None:
            scores.update(machine)
        assert all(v.shape == (len(self.x),) for v in scores.values())
        return scores

    def evaluate(self, b, snr, link, payloads, visuals, ceiling):
        m, x = self.m, self.x
        g, r = CONFIG[b]
        slot = Slot(x, b, snr, self.seed)
        selected = STOCH if g < 16 else DET
        metrics = {}
        ids = VIS_IDS.get(self.name) if snr == 4 and b in (1024, 4096) else None
        prefix = f"{self.name}_{condition(b, snr)}_"
        if ids:
            visuals[prefix+"reference"] = visual(x, ids)

        def record(name, rec, machine=None):
            metrics[name] = self.score(rec, machine)
            if ids:
                visuals[prefix+name] = visual(rec, ids)

        if ceiling is not None:
            metrics["Clean_RAE_Ceiling"] = ceiling
        bpg, stats = link.transmit(payloads, slot)
        record("BPG_5GNR_LinkAdapted", bpg)
        record("Official_SwinJSCC", swin_reconstruct(m.swin, x, slot))
        if self.name == "ext200" and snr == 4:
            self.audit[condition(b, snr)] = sensitivity(metrics["Official_SwinJSCC"], self.disjoint)
        if self.sd is not None:
            record("SD_VAE_EigenJSCC", self.sd.reconstruct(slot))

        pca = m.kron.transmit_lmmse(self.y, 16, 2*b//256, snr, mode_ordering="pca",
                                    power_alloc="uniform", seed=self.seed)[0]
        z_pca = m.w.inverse(pca)
        record("RAE_16x16_PCA_Wiener", rae_decode_batches(m.rae, z_pca, bs=24),
               self.machine(z_pca))
        del pca, z_pca
        ym, sm, gamma, rel = m.kron.transmit_lmmse(self.y, g, r, snr, seed=self.seed)
        meta = make_meta_5d(len(x), snr, g, r, gamma, x.device)
        z_nf = m.w.inverse(ym)
        # Both bridge modes share the same instantaneous pre-decoder tokens.
        machine = self.machine(z_nf)
        record("Kronecker_NoFlow", rae_decode_batches(m.rae, z_nf, bs=24), machine)
        for mode in (DET, STOCH):
            repaired = sample_anisotropic_posterior_bridge(
                m.bridge, m.kron, ym, sm, gamma, rel, meta, steps=6,
                stochastic=(mode == STOCH), tau_noise=0.85, seed=2026)
            record(mode, rae_decode_batches(m.rae, m.w.inverse(repaired), bs=24), machine)
        if ids:
            visuals[prefix+AUTO] = visuals[prefix+selected]
        return dict(B_sym=b, cbr=b/(3*256*256), snr_db=snr, g=g, r=r,
                    swin_k_ch=2*b//256, swin_native_rate=b >= 4096,
                    bpg=stats, **summarize(metrics, selected))

    def sweep(self, grid, links, visuals):
        payloads = encode_bpg(self.x, [links[key] for key in grid])
        ceiling = None
        if self.name == "coco100":
            ceiling = self.score(rae_decode_batches(self.m.rae, self.z, bs=24), self.machine(self.z))
        rows = {}
        for b, snr in grid:
            key = condition(b, snr)
            rows[key] = self.evaluate(b, snr, links[b, snr], payloads, visuals, ceiling)
            print(f"[{self.name}] {key} {rows[key]['auto_mode']} complete", flush=True)
        return dict(n=len(self.x), channel_seed=self.seed, conditions=rows)


@torch.no_grad()
def experiments(m, dev):
    links, validation = select_links(m.val16)
    visuals = {}
    ext, labels, names = load_ext400_with_labels()
    ext200 = DatasetRun(m, "ext200", rgb(ext[200:400], dev), 909, labels=labels[200:400])
    template = json.loads((CONFIGS / "swin_nested_template.json").read_text())
    ext200.disjoint = ~np.isin(names[200:400], template["calibration_ids"])
    ext200.audit = {}
    power = empirical_power(m.kron, ext200.y)
    audit = ext200.audit
    q01, q99 = torch.quantile(m.values, m.values.new_tensor([.01, .99])).tolist()
    ext_results = ext200.sweep(R1, links, visuals)
    ext_results["image_ids"] = names[200:400]
    del ext200, ext
    kodak = DatasetRun(m, "kodak24", load_kodak24_256(dev), 606)
    kodak_results = kodak.sweep(R1, links, visuals)
    del kodak
    visual_path = RESULTS / "cross_paradigm_visuals.npz"
    tmp = visual_path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **visuals)
    tmp.replace(visual_path)

    hr, captions, files = load_coco100_512_with_captions(dev)
    images = F.interpolate(hr, (256, 256), mode="bicubic", align_corners=False,
                           antialias=True).clamp(0, 1)
    coco = DatasetRun(m, "coco100", images, 707, captions=captions)
    coco_results = coco.sweep(R2, links, visuals)
    coco_results.update(image_ids=files, captions=captions)
    return dict(
        spectrum_stats=dict(q99=q99, q01=q01, aniso_ratio_q99_q01=q99/q01,
                            lambda_min_raw=m.values.min().item(), lambda_max_raw=m.values.max().item()),
        empirical_tx_power_ext200=power,
        swin_ext193_disjoint_sensitivity_4dB=audit,
        protocol=dict(resolution=[256, 256], complex_symbols_per_fade=16,
                      head_seed=HEAD_SEED, bridge_seed=2026, bridge_steps=6,
                      noise_temp=0.85, val16_seed=555, rate_selection="max mean Val16 PSNR",
                      bpg_fallback="per-image RGB mean",
                      seg_reference="clean RAE 16x16 token foreground mask",
                      swin_nested_calibration="PyTorch-1.12 nested rate table",
                      visual_indices=VIS_IDS, visual_layout="NHWC uint8"),
        val16=validation, R1=dict(ext200=ext_results, kodak24=kodak_results),
        R2=dict(coco100=coco_results))


def main():
    start = time.monotonic()
    RESULTS.mkdir(exist_ok=True)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    models = restore(dev, with_baselines=True)
    results = experiments(models, dev)
    results["elapsed_sec"] = time.monotonic() - start
    atomic_json_dump(RESULTS / "cross_paradigm_and_coco100.json", results)
    print(f"R1 and R2 complete in {results['elapsed_sec']:.1f}s", flush=True)
