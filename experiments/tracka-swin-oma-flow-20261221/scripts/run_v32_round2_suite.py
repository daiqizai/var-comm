"""V3.2 Round-2 TCCN multi-seed training, evaluation, and statistical report suite.

Usage (3 parallel idle GPUs 0, 1, 3):
  CUDA_VISIBLE_DEVICES=0 python -u scripts/run_v32_round2_suite.py --gpu-worker 0 --shard 0 --stage train
  CUDA_VISIBLE_DEVICES=1 python -u scripts/run_v32_round2_suite.py --gpu-worker 1 --shard 1 --stage train
  CUDA_VISIBLE_DEVICES=3 python -u scripts/run_v32_round2_suite.py --gpu-worker 3 --shard 2 --stage train
  (then repeat with --stage eval, and finally CUDA_VISIBLE_DEVICES="" python scripts/run_v32_round2_suite.py --stage report)
"""
from __future__ import annotations

import argparse
import fcntl
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CACHE = ROOT / "cache" / "v32"
JSON_OUT = ROOT / "results" / "results_v32_round2_complete.json"
MD_OUT = ROOT / "results" / "v32_round2_tables.md"


def admission(gpu: int) -> dict:
    if gpu not in (0, 1, 2, 3):
        raise ValueError(gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    uuid, util, mem = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    record = dict(gpu=gpu, uuid=uuid, util=int(util), memory_MiB=int(mem))
    print("GPU ADMISSION:", record, flush=True)
    if int(util) > 5 or int(mem) >= 26000:
        raise RuntimeError(f"GPU {gpu} is NOT idle: {record}")
    import torch
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != uuid[4:]:
        raise RuntimeError("Unexpected physical GPU mapping")
    return record


def ckpt_path(arm: str, i: int) -> Path:
    import wlda_v32_ext as v32
    return ROOT / "checkpoints" / f"{arm}_s{v32.SEEDS_TRAIN[i]}.pt"


def train_jobs(shard: int, num_shards: int = 3):
    import wlda_v32_ext as v32
    all_jobs = [(arm, i) for arm in v32.NEW_ARMS for i in range(3)]
    return [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard]


def run_train(shard: int, num_shards: int = 3):
    import torch
    import wlda_bussgang_v3 as v
    import wlda_v32_ext as v32

    train_data, val = v.fc.load_imagenet_train_val()
    assert (len(train_data), len(val)) == (15500, 500)
    cal = v.calibrate(val, device=v.DEVICE)
    print("Calibration:", cal, flush=True)
    prov = {p.name: v.sha(p) for p in map(Path, [__file__, v32.__file__, v.__file__, v.fc.__file__, v.om.__file__])}
    for arm, i in train_jobs(shard, num_shards):
        path = ckpt_path(arm, i)
        m = v32.build_v32(arm, i, cal, v.DEVICE)
        if not path.exists():
            v32.fit_v32(m, arm, path, v32.SEEDS_TRAIN[i], 2200, train_data, cal, v.DEVICE,
                        extra=dict(sources=prov))
        meta = v.om.load_verified_ckpt(m, path, v.DEVICE, expected_head_only=False)
        assert meta["name"] == arm and meta["seed"] == v32.SEEDS_TRAIN[i] and meta["steps"] == 2200
        print("VERIFIED V3.2 CKPT:", path.name, v.sha(path)[:16], flush=True)
        del m
        torch.cuda.empty_cache()


# --- V3.2 Evaluation Grid ---

class V32Cell(NamedTuple):
    ds: str
    cond: str
    tag: str
    i: int

    @property
    def full(self) -> bool:
        return self.cond in ("C1", "C2", "C3", "C4", "C5")

    @property
    def path(self) -> Path:
        return CACHE / f"cell_{self.ds}_{self.cond}_{self.tag}_{self.i}.npz"


PA_SWEEP_FAMILIES = ("Saleh", "Rapp_p1", "Rapp", "Rapp_p4", "SoftLimiter", "HardClipAM")
PA_SWEEP_IBOS = (0, 1, 3, 6)


def eval_channel(tx, cond: str, gen):
    import torch
    import step2_channels as ch
    import wlda_v32_ext as v32

    if cond in ("C1", "C2", "C3", "C4", "C5") or cond in ("OFDM_Rapp", "OFDM_IQ") or cond.startswith("IRR"):
        if cond == "IRR36":
            state = ch.om.sample_literature_channel_state(len(tx), "iq_phasenoise", tx.device, gen)
            mu, nu = ch.s1.iq_coefficients(36)
            z = torch.exp(1j * state["theta"]) * (mu * tx + nu * tx.conj())
            noise = torch.complex(torch.randn(tx.shape, generator=gen, device=tx.device),
                                  torch.randn(tx.shape, generator=gen, device=tx.device))
            return z + noise * math.sqrt(0.5 * 10.0 ** (-10.0 / 10.0))
        return ch.channel(tx, cond, gen)

    if cond == "OFDM_Rapp0":
        t = torch.fft.ifft(tx, dim=1, norm="ortho")
        z = torch.fft.fft(t * v32.pa_gain_v32(t.abs().square(), "Rapp", 0.0), dim=1, norm="ortho")
        snr = 12.0
    elif cond == "OFDM_SoftLimiter":
        t = torch.fft.ifft(tx, dim=1, norm="ortho")
        z = torch.fft.fft(t * v32.pa_gain_v32(t.abs().square(), "SoftLimiter", 1.0), dim=1, norm="ortho")
        snr = 12.0
    elif cond.startswith("PA18_"):
        # High-SNR 18 dB PA test at IBO=1 dB: PA18_<family>
        fam = cond[len("PA18_"):]
        z = tx * v32.pa_gain_v32(tx.abs().square(), fam, 1.0)
        snr = 18.0
    elif cond.startswith("PA_"):
        # PA_<family>_ibo<x> at 12 dB SNR
        rest = cond[len("PA_"):]
        fam, ibo_str = rest.rsplit("_ibo", 1)
        z = tx * v32.pa_gain_v32(tx.abs().square(), fam, float(ibo_str))
        snr = 12.0
    else:
        raise ValueError(f"Unknown V3.2 condition: {cond}")

    noise = torch.complex(torch.randn(tx.shape, generator=gen, device=tx.device),
                          torch.randn(tx.shape, generator=gen, device=tx.device))
    return z + noise * math.sqrt(0.5 * 10.0 ** (-snr / 10.0))


def nominal_snr(cond: str) -> float:
    import step2_channels as ch
    if cond in ("C1", "C2", "C3", "C4", "C5") or cond in ("OFDM_Rapp", "OFDM_IQ"):
        return float(ch.nominal(cond))
    if cond.startswith("IRR"):
        return 10.0
    if cond.startswith("PA18_"):
        return 18.0
    return 12.0


def build_eval_cells():
    import wlda_v32_ext as v32
    import step2_channels as ch

    # 1) Core C1-C5 across all 3 datasets for all 12 new 3-seed arms, plus WholeImg_Ours_Det on C1
    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        for c in ("C1", "C2", "C3", "C4", "C5"):
            for arm in v32.NEW_ARMS:
                for i in range(3):
                    yield V32Cell(ds, c, arm, i)
        for i in range(3):
            yield V32Cell(ds, "C1", "WholeImg_Ours_Det", i)
        # N5: Exact 5-step C1 framing decomposition on Official SwinJSCC across all 3 datasets
        for step_tag in v32.C1_DECOMP_STEPS:
            yield V32Cell(ds, "C1", step_tag, 0)

    # 2) N4: OFDM waveform suite on Kodak24 (all 5 trained general-prior arms + 3 OFDM-trained arms + Ramp_InfSub)
    ofdm_arms = (
        v32.V31_CHU_SCRAM_WLDA,
        v32.V31_ZC_SCRAM_WLDA,
        v32.N4_RAMP4_WLDA,
        v32.N4_RAND4_WLDA,
        v32.N4_CHU1_WLDA,
        v32.N4_OFDM_CHU4_WLDA,
        v32.N4_OFDM_RAMP4_WLDA,
        v32.N4_OFDM_CHU1_WLDA,
        "Ramp_InfSub",
    )
    for c in ("OFDM_Rapp", "OFDM_Rapp0", "OFDM_SoftLimiter", "OFDM_IQ"):
        for arm in ofdm_arms:
            for i in range(3):
                yield V32Cell(ch.KODAK, c, arm, i)
    for i in range(3):
        yield V32Cell(ch.KODAK, "C2", "Ramp_InfSub", i)

    # 3) N2 & N7: 6 PA families x 4 IBOs (at 12 dB) + 6 PA families at 18 dB (IBO=1 dB) on Kodak24
    pa_trained_arms = (
        v32.V31_CHU_SCRAM_WLDA,
        v32.V31_ZC_SCRAM_WLDA,
        v32.N4_CHU1_WLDA,
        v32.V31_CHU_SCRAM_ICL,
        v32.V31_ZC_RAW_ICL,
        v32.V31_GAUSS_RAW_ICL,
        v32.N1_ZC_SCRAM_ICL,
        v32.N1_CHU_RAW_ICL,
        v32.N7_ANCHOR_ONLY,
    )
    pa_static_arms = ("KnownPA_Bussgang_ZC", "Nonlinear_Genie_Official", "Nonlinear_Genie_Tuned")
    pa_conds = [f"PA_{fam}_ibo{ibo}" for fam in PA_SWEEP_FAMILIES for ibo in PA_SWEEP_IBOS] + [
        f"PA18_{fam}" for fam in PA_SWEEP_FAMILIES
    ]
    for c in pa_conds:
        for arm in pa_trained_arms:
            for i in range(3):
                yield V32Cell(ch.KODAK, c, arm, i)
        for sarm in pa_static_arms:
            yield V32Cell(ch.KODAK, c, sarm, 0)

    # 4) N6: IRR 12..36 dB sweep on Kodak24
    irr_arms = (
        v32.V31_CHU_SCRAM_WLDA,
        v32.N6_CHU_JS_WLDA,
        v32.V31_CHU_SCRAM_ICL,
        v32.V31_ZC_RAW_ICL,
        v32.N7_ANCHOR_ONLY,
        "ZeroShot_JS_on_V31",
    )
    for irr in (12, 16, 20, 24, 28, 32, 36):
        c = f"IRR{irr}"
        for arm in irr_arms:
            for i in range(3):
                yield V32Cell(ch.KODAK, c, arm, i)
        yield V32Cell(ch.KODAK, c, "LMMSE", 0)


def run_eval(shard: int, num_shards: int = 3):
    import torch
    import step2_eval as ev
    import step2_channels as ch
    import run_step2_multiseed_suite as s2
    import wlda_bussgang_v3 as v
    import wlda_v32_ext as v32

    ev.D = v.DEVICE
    metric = ev.make_metrics()
    val = v.fc.load_imagenet_train_val()[1]
    cal = v.calibrate(val, device=v.DEVICE)

    @functools.lru_cache(None)
    def get_model(tag: str, i: int):
        if tag in ("Official", "LMMSE"):
            m = v.om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, device=v.DEVICE)
            if tag == "LMMSE":
                v.om.load_verified_ckpt(m, v.CKPT / "meta_lmmse_mcbr.pt", v.DEVICE, expected_head_only=False)
            return m.eval()
        if tag in s2.ARMS:
            m = s2.build(tag, i, cal)
            s2.restore(m, tag, i, cal)
            return m.eval()
        if tag in v32.NEW_ARMS:
            m = v32.build_v32(tag, i, cal, v.DEVICE)
            v.om.load_verified_ckpt(m, ckpt_path(tag, i), v.DEVICE, expected_head_only=False)
            return m.eval()
        raise ValueError(tag)

    def parse_pa(cond: str):
        if cond == "C2":
            return "Rapp", 12.0, 1.0
        if cond.startswith("PA18_"):
            return cond[len("PA18_"):], 18.0, 1.0
        rest = cond[len("PA_"):]
        fam, ibo_s = rest.rsplit("_ibo", 1)
        return fam, 12.0, float(ibo_s)

    def known_pa_zc(m, x, cond: str, gen):
        from scipy.special import roots_laguerre
        fam, snr, ibo = parse_pa(cond)
        u, w = roots_laguerre(256)
        fu = v32.pa_gain_v32(u, fam, ibo)
        h_star = complex(w @ (u * fu))
        dist = max(0.0, float(w @ (u * np.abs(fu) ** 2) - abs(h_star) ** 2))
        nom = x.new_full((len(x),), snr)
        z = v.fc.swin_encode_320(m.encoder, m.decoder, x, nom, 32)
        ids = torch.tensor(v.fc.SWIN_NESTED_96[:32], device=v.DEVICE)
        s, amp, grid = v.om.pack_kch_to_frames(z.index_select(1, ids))
        p = v.pilots(True, 4, v.DEVICE).expand(len(s), -1, -1)
        y = eval_channel(torch.cat([p, s], -1), cond, gen)
        _, ls, _, _ = v.om.subband_robust_lmmse_var(p, y[..., :4], y[..., 4:])
        a = ls[..., None] * h_star / complex(v32.pa_gain_v32(1.0, fam, ibo))
        sh = a.conj() * y[..., 4:] / (a.abs().square() + dist + 10.0 ** (-snr / 10.0))
        sel, _ = v.om.unpack_frames_to_kch(sh, torch.zeros_like(sh.real), amp, grid)
        return v.fc.swin_decode_320(m.encoder, m.decoder, torch.zeros_like(z).index_copy(1, ids, sel), nom)

    def run_cell(cell: V32Cell, ds_obj):
        draws = ch.DRAWS[cell.ds]
        shape = (len(draws), len(ds_obj.raw))
        scores = torch.empty((*shape, 6 if cell.full else 1), device=v.DEVICE)
        extras = {}
        tag = cell.tag

        for j, draw in enumerate(draws):
            gen = torch.Generator(device=v.DEVICE).manual_seed(draw)
            for ix, x in ds_obj.batches:
                def link(tx):
                    return eval_channel(tx, cell.cond, gen)

                if tag in v32.C1_DECOMP_STEPS:
                    y = v32.c1_framing_variant(get_model("Official", 0), x, gen, tag)
                    audit = {}
                elif tag == "WholeImg_Ours_Det":
                    assert cell.cond == "C1"
                    y = v32.forward_wholeimg_ours_c1(get_model(v32.V31_CHU_SCRAM_WLDA, cell.i), x, gen)
                    audit = {}
                elif tag == "KnownPA_Bussgang_ZC":
                    y = known_pa_zc(get_model("LMMSE", 0), x, cell.cond, gen)
                    audit = {}
                elif tag in ("Nonlinear_Genie_Official", "Nonlinear_Genie_Tuned"):
                    fam, snr, ibo = parse_pa(cell.cond)
                    base_m = get_model("Official" if "Official" in tag else "LMMSE", 0)
                    y = v32.nonlinear_pa_genie(base_m, x, fam, ibo, snr, gen)
                    audit = {}
                elif tag == "LMMSE":
                    y, audit = get_model("LMMSE", 0).forward_codec(
                        x, link, tx_nominal_snr_db=nominal_snr(cell.cond), rate_k=32,
                        n_probes_per_sb=4, flow_steps=0, alpha=0.0, return_audit=True)
                elif tag == "Ramp_InfSub":
                    m = get_model(v32.V31_CHU_SCRAM_WLDA, cell.i)
                    m.ramp = True
                    try:
                        y, audit = v.forward(m, x, link, nominal_snr(cell.cond), 32, 4, 1.0)
                    finally:
                        m.ramp = False
                elif tag == "ZeroShot_JS_on_V31":
                    m = get_model(v32.V31_CHU_SCRAM_WLDA, cell.i)
                    orig_anchor = v.wl_anchor
                    try:
                        v.wl_anchor = lambda p, yp, yd, lo, hi, legacy=False: v32.wl_anchor_js(p, yp, yd, lo, hi)
                        m.ramp = False
                        y, audit = v.forward(m, x, link, nominal_snr(cell.cond), 32, 4, 1.0)
                    finally:
                        v.wl_anchor = orig_anchor
                elif tag in s2.ARMS:
                    m = get_model(tag, cell.i)
                    m.ramp = False
                    y, audit = v.forward(m, x, link, nominal_snr(cell.cond), 32, 4, 1.0)
                else:
                    m = get_model(tag, cell.i)
                    y, audit = v32.forward_v32(m, x, link, nominal_snr(cell.cond), 32, 4)

                scores[j, ix] = ds_obj.score(ix, y, x, cell.full)
                for k_ex in ("g_wl", "smoothing"):
                    if k_ex in audit:
                        vals = audit[k_ex].reshape(len(ix), -1)
                        if k_ex not in extras:
                            extras[k_ex] = vals.new_empty((*shape, vals.shape[1]))
                        extras[k_ex][j, ix] = vals

        out_np = dict(scores=scores.cpu().numpy(), **{k: arr.cpu().numpy() for k, arr in extras.items()})
        assert all(np.isfinite(a).all() for a in out_np.values())
        tmp = cell.path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **out_np)
        tmp.replace(cell.path)
        return out_np

    all_cells = list(build_eval_cells())
    work = [c for idx, c in enumerate(all_cells) if idx % num_shards == shard]
    print(f"V3.2 Eval shard {shard}/{num_shards}: {len(work)} cells", flush=True)
    datasets = {ds_name: ev.Dataset(ds_name, metric) for ds_name in (ch.KODAK, ch.EXT, ch.COCO)}
    with torch.no_grad():
        for idx, cell in enumerate(work, 1):
            if cell.path.exists():
                with np.load(cell.path) as zf:
                    sc = zf["scores"]
                    if sc.shape[-1] == (6 if cell.full else 1) and np.isfinite(sc).all():
                        continue
            t0 = time.monotonic()
            res = run_cell(cell, datasets[cell.ds])
            print(f"[{idx}/{len(work)}] {cell.path.name} PSNR={res['scores'][..., 0].mean():.4f} ({time.monotonic()-t0:.2f}s)", flush=True)
    print(f"Shard {shard} COMPLETE ({len(work)} cells)", flush=True)


# --- CPU Aggregation & Statistical Inference Report ---

def run_report():
    import torch
    import step2_report as rep
    import step2_eval as ev
    import step2_channels as ch
    import wlda_v32_ext as v32

    v31 = json.loads((ROOT / "results" / "results_v3_multiseed_complete.json").read_text())
    expected = list(build_eval_cells())
    missing = [c.path.name for c in expected if not c.path.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} V3.2 cells missing; first: {missing[0]}")

    # Verify all 36 V3.2 checkpoints
    ckpt_hashes = {}
    train_times_s = []
    for arm in v32.NEW_ARMS:
        ckpt_hashes[arm] = []
        for i in range(3):
            p = ckpt_path(arm, i)
            blob = torch.load(p, map_location="cpu", weights_only=True)
            meta = blob["manifest"]
            assert meta["name"] == arm and meta["seed"] == v32.SEEDS_TRAIN[i] and meta["steps"] == 2200
            train_times_s.append(float(meta["history"][-1]["elapsed_s"]))
            ckpt_hashes[arm].append(hashlib.sha256(p.read_bytes()).hexdigest())
    assert len({h for hs in ckpt_hashes.values() for h in hs}) == 36

    # Helper to load per-seed per-image draw-averaged arrays [n_seeds, n_images, n_metrics]
    v31_cache = ROOT / "cache" / "v31"

    def load_matrix(ds: str, cond: str, tag: str, n_seeds: int = 3):
        mats = []
        for i in range(n_seeds):
            p32 = CACHE / f"cell_{ds}_{cond}_{tag}_{i}.npz"
            if p32.exists():
                with np.load(p32) as zf:
                    mats.append(zf["scores"].astype(float).mean(0))
            else:
                p31 = v31_cache / f"cell_{ds}_{cond}_{tag}_{i}_32_4_1.0.npz"
                with np.load(p31) as zf:
                    mats.append(zf["scores"].astype(float).mean(0))
        return np.stack(mats)  # [S, N, M]

    def load_gate(ds: str, cond: str, tag: str):
        gates, blends = [], []
        for i in range(3):
            p32 = CACHE / f"cell_{ds}_{cond}_{tag}_{i}.npz"
            p31 = v31_cache / f"cell_{ds}_{cond}_{tag}_{i}_32_4_1.0.npz"
            with np.load(p32 if p32.exists() else p31) as zf:
                gates.append(zf["g_wl"].astype(float))
                blends.append(zf["smoothing"].astype(float))
        g_arr, b_arr = np.stack(gates), np.stack(blends)
        return dict(
            gate_mean=rep.descriptive(g_arr)[0],
            active_frac=rep.descriptive(g_arr > 0)[0],
            sat_frac=rep.descriptive(g_arr >= 0.999)[0],
            smoothing_mean=rep.descriptive(b_arr)[0],
        )

    def summarize_mat(mat):
        # mat: [S, N, M] -> list of summary vectors per metric
        return [rep.summary(mat[:, :, m]) for m in range(mat.shape[-1])]

    def paired_diff(mat_a, mat_b, metric_idx: int = 0):
        # Average seeds within image first -> [N]
        d = mat_a[:, :, metric_idx].mean(0) - mat_b[:, :, metric_idx].mean(0)
        cis, p = rep.inference(d)
        return [float(d.mean()), *[float(x) for x in cis], float(p)]

    # 1) N1: Complete 2x2x2 Factorial Cube across Kodak24, ImageNet_Ext200, COCO2017_Val200
    n1_cube_arms = {
        "ICL_ZC_Raw": v32.V31_ZC_RAW_ICL,
        "ICL_ZC_Scram": v32.N1_ZC_SCRAM_ICL,
        "ICL_Chu4_Raw": v32.N1_CHU_RAW_ICL,
        "ICL_Chu4_Scram": v32.V31_CHU_SCRAM_ICL,
        "WLDA_ZC_Raw": v32.N1_ZC_RAW_WLDA,
        "WLDA_ZC_Scram": v32.V31_ZC_SCRAM_WLDA,
        "WLDA_Chu4_Raw": v32.N1_CHU_RAW_WLDA,
        "WLDA_Chu4_Scram": v32.V31_CHU_SCRAM_WLDA,
    }
    extra_core_arms = {
        "R4_Ramp4_WLDA": v32.N4_RAMP4_WLDA,
        "R4_Rand4_WLDA": v32.N4_RAND4_WLDA,
        "R4_Chu1_WLDA": v32.N4_CHU1_WLDA,
        "R4_OFDM_Chu4_WLDA": v32.N4_OFDM_CHU4_WLDA,
        "R4_OFDM_Ramp4_WLDA": v32.N4_OFDM_RAMP4_WLDA,
        "R4_OFDM_Chu1_WLDA": v32.N4_OFDM_CHU1_WLDA,
        "N6_Chu4_JS_WLDA": v32.N6_CHU_JS_WLDA,
        "N7_Anchor_Only_Trained": v32.N7_ANCHOR_ONLY,
    }

    core_summary = {}
    n1_effects = {}
    holm_pool = []

    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        core_summary[ds] = {}
        n1_effects[ds] = {}
        for c in ("C1", "C2", "C3", "C4", "C5"):
            core_summary[ds][c] = {}
            mats = {}
            for label, arm in {**n1_cube_arms, **extra_core_arms}.items():
                mats[label] = load_matrix(ds, c, arm, 3)
                core_summary[ds][c][label] = summarize_mat(mats[label])

            # Compute exact 2x2 factorial effects within ICL and within WLDA, plus marginal 2x2x2 main effects
            eff = {}
            for rx in ("ICL", "WLDA"):
                m00 = mats[f"{rx}_ZC_Raw"][:, :, 0].mean(0)
                m01 = mats[f"{rx}_ZC_Scram"][:, :, 0].mean(0)
                m10 = mats[f"{rx}_Chu4_Raw"][:, :, 0].mean(0)
                m11 = mats[f"{rx}_Chu4_Scram"][:, :, 0].mean(0)
                for ename, vec in [
                    (f"{rx}_pilot_given_raw", m10 - m00),
                    (f"{rx}_pilot_given_scram", m11 - m01),
                    (f"{rx}_scram_given_zc", m01 - m00),
                    (f"{rx}_scram_given_chu4", m11 - m10),
                    (f"{rx}_pilot_main", 0.5 * ((m11 - m01) + (m10 - m00))),
                    (f"{rx}_scram_main", 0.5 * ((m11 - m10) + (m01 - m00))),
                    (f"{rx}_interaction", (m11 - m10) - (m01 - m00)),
                ]:
                    cis, p = rep.inference(vec)
                    row = [float(vec.mean()), *[float(x) for x in cis], float(p)]
                    eff[ename] = row
                    holm_pool.append(row)
            # Overall 2x2x2 main effects (Pilot, Scrambling, Receiver)
            p_main = 0.25 * sum(
                mats[f"{rx}_Chu4_{sc}"][:, :, 0].mean(0) - mats[f"{rx}_ZC_{sc}"][:, :, 0].mean(0)
                for rx in ("ICL", "WLDA") for sc in ("Raw", "Scram")
            )
            s_main = 0.25 * sum(
                mats[f"{rx}_{pl}_Scram"][:, :, 0].mean(0) - mats[f"{rx}_{pl}_Raw"][:, :, 0].mean(0)
                for rx in ("ICL", "WLDA") for pl in ("ZC", "Chu4")
            )
            r_main = 0.25 * sum(
                mats[f"WLDA_{pl}_{sc}"][:, :, 0].mean(0) - mats[f"ICL_{pl}_{sc}"][:, :, 0].mean(0)
                for pl in ("ZC", "Chu4") for sc in ("Raw", "Scram")
            )
            r_matched = mats["WLDA_Chu4_Scram"][:, :, 0].mean(0) - mats["ICL_Chu4_Scram"][:, :, 0].mean(0)
            js_vs_icl = mats["N6_Chu4_JS_WLDA"][:, :, 0].mean(0) - mats["ICL_Chu4_Scram"][:, :, 0].mean(0)
            for ename, vec in [
                ("Global_Pilot_Main", p_main),
                ("Global_Scram_Main", s_main),
                ("Global_Receiver_Main", r_main),
                ("Matched_WLDA_minus_ChuICL", r_matched),
                ("JSSmooth_minus_ChuICL", js_vs_icl),
            ]:
                cis, p = rep.inference(vec)
                row = [float(vec.mean()), *[float(x) for x in cis], float(p)]
                eff[ename] = row
                holm_pool.append(row)
            n1_effects[ds][c] = eff

    # Apply Holm-Bonferroni across the N1 factorial contrast family
    q_vals = rep.holm([r[-1] for r in holm_pool])
    for r_item, q in zip(holm_pool, q_vals):
        r_item.append(float(q))

    # 2) N4: Confounder-free OFDM table + paired contrasts on Kodak24
    ofdm_labels = {
        "Chu4_WLDA": v32.V31_CHU_SCRAM_WLDA,
        "Chu1_WLDA": v32.N4_CHU1_WLDA,
        "Rand4_WLDA": v32.N4_RAND4_WLDA,
        "Ramp4_WLDA": v32.N4_RAMP4_WLDA,
        "ZC1_WLDA": v32.V31_ZC_SCRAM_WLDA,
        "OFDMTrain_Chu4": v32.N4_OFDM_CHU4_WLDA,
        "OFDMTrain_Chu1": v32.N4_OFDM_CHU1_WLDA,
        "OFDMTrain_Ramp4": v32.N4_OFDM_RAMP4_WLDA,
        "Ramp_InfSub": "Ramp_InfSub",
    }
    ofdm_table = {}
    ofdm_contrasts = {}
    for c in ("C2", "OFDM_Rapp", "OFDM_Rapp0", "OFDM_SoftLimiter", "OFDM_IQ"):
        ofdm_table[c] = {}
        cmats = {}
        for lbl, arm in ofdm_labels.items():
            cmats[lbl] = load_matrix(ch.KODAK, c, arm, 3)
            ofdm_table[c][lbl] = rep.summary(cmats[lbl][:, :, 0])
        ofdm_contrasts[c] = {
            "Trained_Chu4_minus_Trained_Ramp4": paired_diff(cmats["Chu4_WLDA"], cmats["Ramp4_WLDA"]),
            "Trained_Chu4_minus_Trained_Rand4": paired_diff(cmats["Chu4_WLDA"], cmats["Rand4_WLDA"]),
            "Trained_Chu4_minus_Trained_Chu1": paired_diff(cmats["Chu4_WLDA"], cmats["Chu1_WLDA"]),
            "Trained_Chu4_minus_Trained_ZC1": paired_diff(cmats["Chu4_WLDA"], cmats["ZC1_WLDA"]),
            "OFDMTrain_Chu4_minus_OFDMTrain_Ramp4": paired_diff(cmats["OFDMTrain_Chu4"], cmats["OFDMTrain_Ramp4"]),
            "OFDMTrain_Chu4_minus_OFDMTrain_Chu1": paired_diff(cmats["OFDMTrain_Chu4"], cmats["OFDMTrain_Chu1"]),
        }

    # 3) N2 & N7: 6 PA families x 4 IBOs + 18 dB high-SNR PA sweep + Prop. 1 theory
    pa_theory = v32.pa_theory_v32(PA_SWEEP_IBOS)
    pa_arms_all = [
        ("Chu4_WLDA", v32.V31_CHU_SCRAM_WLDA, 3),
        ("ZC1_WLDA", v32.V31_ZC_SCRAM_WLDA, 3),
        ("Chu1_WLDA", v32.N4_CHU1_WLDA, 3),
        ("Chu4_ICL", v32.V31_CHU_SCRAM_ICL, 3),
        ("ZC1_Scram_ICL", v32.N1_ZC_SCRAM_ICL, 3),
        ("Chu4_Raw_ICL", v32.N1_CHU_RAW_ICL, 3),
        ("ZC1_Raw_ICL", v32.V31_ZC_RAW_ICL, 3),
        ("Gauss_Raw_ICL", v32.V31_GAUSS_RAW_ICL, 3),
        ("Anchor_Only_Trained", v32.N7_ANCHOR_ONLY, 3),
        ("KnownPA_Bussgang_ZC", "KnownPA_Bussgang_ZC", 1),
        ("Nonlinear_Genie_Official", "Nonlinear_Genie_Official", 1),
        ("Nonlinear_Genie_Tuned", "Nonlinear_Genie_Tuned", 1),
    ]
    pa_empirical = {}
    for fam in PA_SWEEP_FAMILIES:
        pa_empirical[fam] = {}
        for cond_key, cond_name in [*( (f"ibo{ibo}", f"PA_{fam}_ibo{ibo}") for ibo in PA_SWEEP_IBOS ),
                                    ("snr18_ibo1", f"PA18_{fam}")]:
            pa_empirical[fam][cond_key] = {}
            m_here = {}
            for lbl, arm, ns in pa_arms_all:
                m_here[lbl] = load_matrix(ch.KODAK, cond_name, arm, ns)
                pa_empirical[fam][cond_key][lbl] = rep.summary(m_here[lbl][:, :, 0])
            pa_empirical[fam][cond_key]["diff_Chu4_minus_ZC1_WLDA"] = paired_diff(m_here["Chu4_WLDA"], m_here["ZC1_WLDA"])
            pa_empirical[fam][cond_key]["diff_Chu4_minus_Chu1_WLDA"] = paired_diff(m_here["Chu4_WLDA"], m_here["Chu1_WLDA"])
            pa_empirical[fam][cond_key]["diff_Chu4_minus_ZC1_ScramICL"] = paired_diff(m_here["Chu4_ICL"], m_here["ZC1_Scram_ICL"])

    # 4) N5: C1 AWGN 5-step telescoping decomposition across all 3 datasets
    c1_decomp = {}
    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        c1_decomp[ds] = {}
        prev_mean = None
        for step_tag in v32.C1_DECOMP_STEPS:
            mat = load_matrix(ds, "C1", step_tag, 1)
            summ = summarize_mat(mat)[0]
            delta_prev = 0.0 if prev_mean is None else float(summ[0] - prev_mean)
            if step_tag.startswith(("0_", "1_", "2_", "3_", "4_", "5_")):
                prev_mean = float(summ[0])
            c1_decomp[ds][step_tag] = dict(psnr=summ, delta_from_prev_dB=delta_prev)
        w_whole = summarize_mat(load_matrix(ds, "C1", "WholeImg_Ours_Det", 3))[0]
        w_tile = core_summary[ds]["C1"]["WLDA_Chu4_Scram"][0]
        c1_decomp[ds]["WholeImg_Ours_Det"] = dict(
            psnr=w_whole, tile_psnr=w_tile, gain_over_tile_dB=float(w_whole[0] - w_tile[0])
        )

    # 5) N6: IRR 12..36 dB monotonicity & Chu-ICL comparison
    irr_sweep = {}
    irr_gates = {}
    for irr in (12, 16, 20, 24, 28, 32, 36):
        c = f"IRR{irr}"
        irr_sweep[c] = {}
        m_irr = {}
        for lbl, arm, ns in [
            ("V31_Ours_Det", v32.V31_CHU_SCRAM_WLDA, 3),
            ("N6_JS_Smooth_Ours", v32.N6_CHU_JS_WLDA, 3),
            ("ZeroShot_JS_on_V31", "ZeroShot_JS_on_V31", 3),
            ("Chu_ICL", v32.V31_CHU_SCRAM_ICL, 3),
            ("ZC_Raw_ICL", v32.V31_ZC_RAW_ICL, 3),
            ("Anchor_Only_Trained", v32.N7_ANCHOR_ONLY, 3),
            ("LMMSE", "LMMSE", 1),
        ]:
            m_irr[lbl] = load_matrix(ch.KODAK, c, arm, ns)
            irr_sweep[c][lbl] = rep.summary(m_irr[lbl][:, :, 0])
        irr_sweep[c]["diff_JSSmooth_minus_ChuICL"] = paired_diff(m_irr["N6_JS_Smooth_Ours"], m_irr["Chu_ICL"])
        irr_sweep[c]["diff_V31_minus_ChuICL"] = paired_diff(m_irr["V31_Ours_Det"], m_irr["Chu_ICL"])
        irr_gates[c] = {
            "V31_Ours_Det": load_gate(ch.KODAK, c, v32.V31_CHU_SCRAM_WLDA),
            "N6_JS_Smooth_Ours": load_gate(ch.KODAK, c, v32.N6_CHU_JS_WLDA),
        }

    # Gate false-activation diagnostic on Unscrambled vs Scrambled WLDA across C1..C5
    scram_gate_diag = {}
    for c in ("C1", "C2", "C3", "C4", "C5"):
        scram_gate_diag[c] = {
            "Chu4_Raw_WLDA": load_gate(ch.KODAK, c, v32.N1_CHU_RAW_WLDA),
            "Chu4_Scram_WLDA": load_gate(ch.KODAK, c, v32.V31_CHU_SCRAM_WLDA),
            "Chu4_JS_Scram_WLDA": load_gate(ch.KODAK, c, v32.N6_CHU_JS_WLDA),
        }

    payload = rep.compact(dict(
        status="COMPLETE",
        v31_release_sha256=hashlib.sha256((ROOT / "results" / "results_v3_multiseed_complete.json").read_bytes()).hexdigest(),
        new_checkpoints=36,
        mean_train_wall_s=float(np.mean(train_times_s)),
        checkpoint_hashes=ckpt_hashes,
        pilot_waveforms=v32.pilot_waveform_diagnostics(),
        core_v32=core_summary,
        n1_factorial_effects=n1_effects,
        n1_gate_scrambling_diagnostic=scram_gate_diag,
        n2_pa_theory=pa_theory,
        n2_pa_empirical=pa_empirical,
        n4_ofdm_table=ofdm_table,
        n4_ofdm_contrasts=ofdm_contrasts,
        n5_c1_decomposition=c1_decomp,
        n6_irr_sweep=irr_sweep,
        n6_irr_gates=irr_gates,
    ))
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # Build human-readable Markdown summary tables directly from compacted `payload` so all rounded digits match JSON
    p_core = payload["core_v32"]
    p_eff = payload["n1_factorial_effects"]
    p_gate = payload["n1_gate_scrambling_diagnostic"]
    p_th = payload["n2_pa_theory"]
    p_emp = payload["n2_pa_empirical"]
    p_ofdm = payload["n4_ofdm_table"]
    p_c1 = payload["n5_c1_decomposition"]
    p_irr = payload["n6_irr_sweep"]
    p_irrg = payload["n6_irr_gates"]

    md = ["# V3.2 Round-2 TCCN Complete Factorial & Diagnostic Benchmark", ""]
    md.append(f"- **36 new checkpoints verified** (`mean train time = {payload['mean_train_wall_s']:.1f} s` per 2,200-step run on A800).")
    md.append("")
    md.append("## 1. N1 — Full 2×2×2 Factorial (`{ZC, Chu-4Ring} × {Raw, QPSK-Scrambled} × {ICL, WL-DA}`, PSNR dB)")
    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        md.append(f"### {ds}")
        rows = []
        for lbl in n1_cube_arms:
            rows.append([lbl, *[f"{p_core[ds][c][lbl][0][0]:.3f} ± {p_core[ds][c][lbl][0][1]:.3f}" for c in ("C1", "C2", "C3", "C4", "C5")]])
        for lbl in ("N6_Chu4_JS_WLDA", "N7_Anchor_Only_Trained"):
            rows.append([lbl, *[f"{p_core[ds][c][lbl][0][0]:.3f} ± {p_core[ds][c][lbl][0][1]:.3f}" for c in ("C1", "C2", "C3", "C4", "C5")]])
        rep.table(md, ["Arm", "C1", "C2", "C3", "C4", "C5"], rows)

        md.append(f"#### {ds} Factorial Main & Conditional Effects (dB, 95% BCa, Holm p)")
        erows = []
        for c in ("C1", "C2", "C3", "C4", "C5"):
            for k_eff in ("ICL_pilot_given_raw", "ICL_pilot_given_scram", "ICL_scram_given_zc", "ICL_scram_given_chu4",
                          "WLDA_pilot_given_raw", "WLDA_pilot_given_scram", "WLDA_scram_given_zc", "WLDA_scram_given_chu4",
                          "Global_Pilot_Main", "Global_Scram_Main", "Global_Receiver_Main",
                          "Matched_WLDA_minus_ChuICL", "JSSmooth_minus_ChuICL"):
                d, lo, hi, _, _, p, q = p_eff[ds][c][k_eff]
                erows.append([c, k_eff, f"{d:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]", f"{p:.3g}", f"{q:.3g}"])
        rep.table(md, ["Link", "Effect", "Δ (dB)", "95% BCa", "raw p", "Holm p"], erows)

    md.append("#### Kodak24 WL Gate & Subband-Smoothing Activation Under Unscrambled vs. Scrambled Payloads")
    grows = []
    for c in ("C1", "C2", "C3", "C4", "C5"):
        for garm in ("Chu4_Raw_WLDA", "Chu4_Scram_WLDA", "Chu4_JS_Scram_WLDA"):
            gd = p_gate[c][garm]
            grows.append([c, garm, f"{gd['gate_mean']:.4f}", f"{100.0 * gd['active_frac']:.2f}%",
                          f"{100.0 * gd['sat_frac']:.2f}%", f"{gd['smoothing_mean']:.4f}"])
    rep.table(md, ["Link", "Arm", "Mean g_WL", "Active (g>0)", "Saturated (g=1)", "Mean Smooth λ"], grows)

    md.append("## 2. N4 — Independently Trained Pilot-Matched OFDM Benchmark (Kodak24 PSNR dB)")
    orows = []
    for lbl in ofdm_labels:
        pw = payload["pilot_waveforms"].get(
            {"Chu4_WLDA": "chu4", "Chu1_WLDA": "chu1", "Rand4_WLDA": "rand4",
             "Ramp4_WLDA": "ramp4", "ZC1_WLDA": "zc1"}.get(lbl, "ramp4"), {}
        )
        papr_s = f"{pw.get('max_column_papr_db', 0.0):.2f}" if lbl not in ("OFDMTrain_Chu4", "OFDMTrain_Chu1", "OFDMTrain_Ramp4") else "same"
        orows.append([lbl, papr_s, *[
            f"{p_ofdm[c][lbl][0]:.3f} ± {p_ofdm[c][lbl][1]:.3f}"
            for c in ("C2", "OFDM_Rapp", "OFDM_Rapp0", "OFDM_SoftLimiter", "OFDM_IQ")
        ]])
    rep.table(md, ["Trained Arm", "Col PAPR (dB)", "C2 (SC)", "OFDM Rapp (1 dB)", "OFDM Rapp (0 dB)", "OFDM SoftLimiter", "OFDM I/Q"], orows)

    md.append("## 3. N2 — Prop. 1 Gain MSE vs. Empirical PA Laws (Kodak24)")
    prows = []
    for fam in PA_SWEEP_FAMILIES:
        th = p_th[f"{fam}_1"]["pilots"]
        emp12 = p_emp[fam]["ibo1"]
        emp18 = p_emp[fam]["snr18_ibo1"]
        prows.append([
            fam,
            f"{th['ZC_1Ring']['bias_sq']:.5f}",
            f"{th['Chu_CO_4Ring']['bias_sq']:.5f}",
            f"{th['ZC_1Ring']['mse_12dB']:.5f}",
            f"{th['Chu_CO_4Ring']['mse_12dB']:.5f}",
            f"{emp12['Chu4_WLDA'][0]:.3f} ± {emp12['Chu4_WLDA'][1]:.3f}",
            f"{emp12['ZC1_WLDA'][0]:.3f} ± {emp12['ZC1_WLDA'][1]:.3f}",
            f"{emp12['diff_Chu4_minus_ZC1_WLDA'][0]:+.4f}",
            f"{emp12['diff_Chu4_minus_ZC1_ScramICL'][0]:+.4f}",
            f"{emp18['diff_Chu4_minus_ZC1_WLDA'][0]:+.4f}",
            f"{emp12['Nonlinear_Genie_Tuned'][0]:.3f}",
        ])
    rep.table(md, ["PA (IBO=1)", "ZC Bias²", "4Ring Bias²", "ZC MSE@12", "4Ring MSE@12",
                   "Chu4@12", "ZC1@12", "Δ_WLDA(4R−ZC)@12", "Δ_ICL(4R−ZC)@12", "Δ_WLDA(4R−ZC)@18", "NL-Genie"], prows)

    md.append("## 4. N5 — Exact 5-Step Telescoping C1 AWGN Framing Cost Decomposition")
    c1rows = []
    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        for k_step, v_step in p_c1[ds].items():
            if "delta_from_prev_dB" in v_step:
                c1rows.append([ds, k_step, f"{v_step['psnr'][0]:.4f}", f"{v_step['delta_from_prev_dB']:+.4f}"])
            else:
                c1rows.append([ds, k_step, f"{v_step['psnr'][0]:.4f}", f"{v_step['gain_over_tile_dB']:+.4f} vs tile"])
    rep.table(md, ["Dataset", "Framing Stage", "PSNR (dB)", "Step Δ (dB)"], c1rows)

    md.append("## 5. N6 — IRR 12..36 dB Sweep & High-IRR Recovery Verification (Kodak24)")
    irows = []
    for irr in (12, 16, 20, 24, 28, 32, 36):
        c = f"IRR{irr}"
        s = p_irr[c]
        g_old = p_irrg[c]["V31_Ours_Det"]
        g_new = p_irrg[c]["N6_JS_Smooth_Ours"]
        irows.append([
            c,
            f"{s['V31_Ours_Det'][0]:.3f}",
            f"{s['N6_JS_Smooth_Ours'][0]:.3f}",
            f"{s['Chu_ICL'][0]:.3f}",
            f"{s['diff_JSSmooth_minus_ChuICL'][0]:+.4f}",
            f"{g_old['smoothing_mean']:.3f} -> {g_new['smoothing_mean']:.3f}",
        ])
    rep.table(md, ["IRR", "V3.1 Ours-Det", "V3.2 JS-Smooth Ours", "Chu-ICL", "JS − Chu-ICL", "Smooth blend (old->new)"], irows)

    MD_OUT.write_text("\n".join(md) + "\n")
    print("WROTE:", JSON_OUT, MD_OUT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-worker", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--stage", choices=("train", "eval", "report"), required=True)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return run_report()
    if args.gpu_worker is None:
        parser.error("--gpu-worker required for train/eval")
    with (CACHE / f"gpu{args.gpu_worker}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission(args.gpu_worker)
        if args.stage == "train":
            run_train(args.shard, args.num_shards)
        elif args.stage == "eval":
            run_eval(args.shard, args.num_shards)


if __name__ == "__main__":
    main()
