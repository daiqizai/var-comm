"""V3.3 IEEE TCCN revision multi-seed training, causal gate intervention, and report suite.

Workflow (2 parallel idle A800 GPUs 1 & 3):
  1) Train 6 new unscrambled ICL 1-ring & 2-ring 2D Chu checkpoints:
     CUDA_VISIBLE_DEVICES=1 python -u scripts/run_tccn_v33_suite.py --gpu-worker 1 --shard 0 --num-shards 2 --stage train
     CUDA_VISIBLE_DEVICES=3 python -u scripts/run_tccn_v33_suite.py --gpu-worker 3 --shard 1 --num-shards 2 --stage train
  2) Select single global validation constant g* on validation images (disjoint from all test sets):
     CUDA_VISIBLE_DEVICES=1 python -u scripts/run_tccn_v33_suite.py --gpu-worker 1 --stage calibrate-g
  3) Evaluate Experiment A, Experiment B, and ICL OFDM checks across GPUs 1 & 3:
     CUDA_VISIBLE_DEVICES=1 python -u scripts/run_tccn_v33_suite.py --gpu-worker 1 --shard 0 --num-shards 2 --stage eval
     CUDA_VISIBLE_DEVICES=3 python -u scripts/run_tccn_v33_suite.py --gpu-worker 3 --shard 1 --num-shards 2 --stage eval
  4) Aggregate statistical report on CPU:
     CUDA_VISIBLE_DEVICES="" python -u scripts/run_tccn_v33_suite.py --stage report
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

CACHE = ROOT / "cache" / "v33"
VAL_G_JSON = CACHE / "val_g_calibration.json"
JSON_OUT = ROOT / "results" / "results_v33_tccn_complete.json"
MD_OUT = ROOT / "results" / "v33_tccn_tables.md"


def admission(gpu: int) -> dict:
    if gpu not in (0, 1, 2, 3):
        raise ValueError(gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    uuid, util, mem = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=uuid,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().split(", ")
    record = dict(gpu=gpu, uuid=uuid, util=int(util), memory_MiB=int(mem))
    print("GPU ADMISSION:", record, flush=True)
    if int(util) > 5 or int(mem) >= 26000:
        raise RuntimeError(f"GPU {gpu} is NOT idle: {record}")
    import torch

    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != uuid[4:]:
        raise RuntimeError("Unexpected physical GPU mapping")
    return record


def ckpt_path(arm: str, i: int) -> Path:
    import tccn_v33_ext as v33

    return ROOT / "checkpoints" / f"{arm}_s{v33.SEEDS_TRAIN[i]}.pt"


@functools.lru_cache(None)
def sha_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def resolve_ckpt_for_tag(tag: str, i: int) -> Path:
    import run_step2_multiseed_suite as s2
    import run_v32_round2_suite as r32
    import wlda_bussgang_v3 as v
    import wlda_v32_ext as v32
    import tccn_v33_ext as v33

    if tag in WLDA_POLICY_TAGS:
        return resolve_ckpt_for_tag(v32.V31_CHU_SCRAM_WLDA, i)
    if tag in s2.ARMS:
        return Path(s2.checkpoint(tag, i))
    if tag in v32.NEW_ARMS:
        return Path(r32.ckpt_path(tag, i))
    if tag in v33.NEW_ARMS_V33:
        return ckpt_path(tag, i)
    raise ValueError(f"Unknown model tag for checkpoint resolution: {tag}")


EXPECTED_DATASET_SHAPES = {
    "Kodak24": (5, 24),
    "ImageNet_Ext200": (3, 200),
    "COCO2017_Val200": (3, 200),
}


@functools.lru_cache(None)
def eval_sources_digest() -> str:
    src_files = [
        ROOT / "src" / "tccn_v33_ext.py",
        ROOT / "src" / "wlda_bussgang_v3.py",
        ROOT / "src" / "wlda_v32_ext.py",
        ROOT / "src" / "oma_v2_models.py",
        ROOT / "scripts" / "step2_channels.py",
        ROOT / "scripts" / "step2_eval.py",
        ROOT / "scripts" / "run_v32_round2_suite.py",
        Path(__file__).resolve(),
    ]
    joined = "|".join(f"{p.name}:{sha_path(p)}" for p in src_files)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def cell_fingerprint(cell: "V33Cell", g_star: float) -> str:
    ckpt_sha = sha_path(resolve_ckpt_for_tag(cell.tag, cell.i))[:16]
    src_sha = eval_sources_digest()[:16]
    g_tok = f"{g_star:.6f}" if cell.tag == "WLDA_gval" else WLDA_POLICY_TAGS.get(cell.tag, "model")
    return f"v33fp1|src={src_sha}|ckpt={ckpt_sha}|{cell.ds}|{cell.cond}|{cell.tag}|s={cell.i}|g={g_tok}"


def is_verified_cache(zf, cell: "V33Cell", expected_fp: str) -> bool:
    if "meta_fingerprint" not in zf or cell.ds not in EXPECTED_DATASET_SHAPES:
        return False
    fp_arr = zf["meta_fingerprint"]
    stored_fp = str(fp_arr.item()) if getattr(fp_arr, "ndim", 0) == 0 else str(fp_arr)
    exp_base = EXPECTED_DATASET_SHAPES[cell.ds]
    exp_scores = (*exp_base, 6 if cell.full else 1)
    if (
        stored_fp != expected_fp
        or "scores" not in zf
        or "sym_mse" not in zf
        or tuple(zf["scores"].shape) != exp_scores
        or tuple(zf["sym_mse"].shape) != exp_base
        or not bool(np.isfinite(zf["scores"]).all())
        or not bool(np.isfinite(zf["sym_mse"]).all())
    ):
        return False
    if cell.tag in WLDA_POLICY_TAGS and ("g_wl" not in zf or "smoothing" not in zf):
        return False
    for opt_k in ("pilot_ls_phase_rad", "pilot_ls_amp"):
        if opt_k in zf and (tuple(zf[opt_k].shape) != exp_base or not bool(np.isfinite(zf[opt_k]).all())):
            return False
    for ex_k in ("g_wl", "g_wl_raw", "smoothing"):
        if ex_k in zf and (
            zf[ex_k].ndim != 3
            or tuple(zf[ex_k].shape[:2]) != exp_base
            or zf[ex_k].shape[2] < 1
            or not bool(np.isfinite(zf[ex_k]).all())
        ):
            return False
    return True


def train_jobs(shard: int, num_shards: int = 2):
    import tccn_v33_ext as v33

    all_jobs = [(arm, i) for arm in v33.NEW_ARMS_V33 for i in range(3)]
    return [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard]


def run_train(shard: int, num_shards: int = 2):
    import torch
    import wlda_bussgang_v3 as v
    import wlda_v32_ext as v32
    import tccn_v33_ext as v33

    train_data, val = v.fc.load_imagenet_train_val()
    assert (len(train_data), len(val)) == (15500, 500)
    cal = v.calibrate(val, device=v.DEVICE)
    print("Calibration:", cal, flush=True)
    prov = {
        p.name: v.sha(p)
        for p in map(Path, [__file__, v33.__file__, v32.__file__, v.__file__, v.fc.__file__, v.om.__file__])
    }
    for arm, i in train_jobs(shard, num_shards):
        path = ckpt_path(arm, i)
        m = v33.build_v33(arm, i, cal, v.DEVICE)
        if not path.exists():
            v33.fit_v33(
                m,
                arm,
                path,
                v33.SEEDS_TRAIN[i],
                2200,
                train_data,
                cal,
                v.DEVICE,
                extra=dict(sources=prov),
            )
        meta = v.om.load_verified_ckpt(m, path, v.DEVICE, expected_head_only=False)
        assert meta["name"] == arm and meta["seed"] == v33.SEEDS_TRAIN[i] and meta["steps"] == 2200
        print("VERIFIED V3.3 CKPT:", path.name, v.sha(path)[:16], flush=True)
        del m
        torch.cuda.empty_cache()


# --- Stage 2: Validation Selection of Single Fixed Gate Constant g* ---


def run_calibrate_g():
    """Select single scalar g* in [0, 1] on validation images (val[100:220], 120 images) over C1..C5."""
    import torch
    import run_step2_multiseed_suite as s2
    import step2_channels as ch
    import wlda_bussgang_v3 as v
    import wlda_v32_ext as v32
    import tccn_v33_ext as v33

    val = v.fc.load_imagenet_train_val()[1]
    cal = v.calibrate(val, device=v.DEVICE)
    val_sub = val[100:220]  # 120 validation images, strictly disjoint from all test sets
    batches = [
        torch.from_numpy(np.array(arr)).to(v.DEVICE, dtype=torch.float32).div_(255.0)
        for arr in np.array_split(val_sub, 6)
    ]

    models = []
    for i in range(3):
        m = s2.build(v32.V31_CHU_SCRAM_WLDA, i, cal)
        s2.restore(m, v32.V31_CHU_SCRAM_WLDA, i, cal)
        models.append(m.eval())

    # Precompute encoded frames and noisy channel observations once per (seed, channel, batch)
    cached_obs = []
    ids = torch.tensor(v.fc.SWIN_NESTED_96[:32], device=v.DEVICE)
    p_proto = v.pilots(False, 4, v.DEVICE, False)
    with torch.no_grad():
        for i, m in enumerate(models):
            for c_idx, cond in enumerate(("C1", "C2", "C3", "C4", "C5")):
                gen = torch.Generator(device=v.DEVICE).manual_seed(6101 + 17 * c_idx)
                nom_val = float(ch.nominal(cond))
                for x in batches:
                    b = len(x)
                    nom = x.new_full((b,), nom_val)
                    z = v.fc.swin_encode_320(m.encoder, m.decoder, x, nom, 32)
                    s, amp, grid = v.pack(z.index_select(1, ids), 32, 4, False)
                    p = p_proto.expand(len(s), -1, -1)
                    y = ch.channel(torch.cat([p, s], -1), cond, gen)
                    cached_obs.append((i, cond, x, z, amp, grid, p, y[..., :4], y[..., 4:]))

        def eval_policy_on_val(policy: str, g_const: float = 0.0) -> dict[str, float]:
            per_cond = {c: [] for c in ("C1", "C2", "C3", "C4", "C5")}
            for i, cond, x, z, amp, grid, p, yp, yd in cached_obs:
                m = models[i]
                out = v33.forward_oma_intervene(m.oma, p, yp, yd, gate_policy=policy, const_g=g_const)
                zk, _ = v.unpack(out["s_hat"], out["sigma_sym"], amp, grid)
                snr = out["est_snr_db"].reshape(len(x), -1).mean(1)
                z0 = torch.zeros_like(z).index_copy(1, ids, zk.to(z.dtype))
                rec = v.fc.swin_decode_320(m.encoder, m.decoder, z0, snr).clamp(0.0, 1.0)
                per_cond[cond].append(v.fc.batch_psnr(rec, x).cpu().numpy())
            means = {c: float(np.concatenate(per_cond[c]).mean()) for c in ("C1", "C2", "C3", "C4", "C5")}
            means["equal_weight_mean"] = float(np.mean(list(means.values())))
            return means

        adaptive_ref = eval_policy_on_val("adaptive")
        coarse_grid = [round(0.05 * k, 4) for k in range(21)]
        curve = {}
        for g_val in coarse_grid:
            res = eval_policy_on_val("gval", g_val)
            curve[f"{g_val:.4f}"] = res
            print(f"VAL coarse g={g_val:.2f}: mean={res['equal_weight_mean']:.5f} dB {res}", flush=True)

        best_coarse = max(coarse_grid, key=lambda g: curve[f"{g:.4f}"]["equal_weight_mean"])
        fine_candidates = sorted(
            {
                round(min(1.0, max(0.0, best_coarse + 0.01 * d)), 4)
                for d in range(-4, 5)
            }
        )
        for g_val in fine_candidates:
            key = f"{g_val:.4f}"
            if key not in curve:
                res = eval_policy_on_val("gval", g_val)
                curve[key] = res
                print(f"VAL fine   g={g_val:.2f}: mean={res['equal_weight_mean']:.5f} dB {res}", flush=True)

        all_g = sorted(float(k) for k in curve)
        g_star = max(all_g, key=lambda g: curve[f"{g:.4f}"]["equal_weight_mean"])
        out_json = dict(
            validation_slice="val[100:220] (120 images, 0 overlap with test sets)",
            draws_base=6101,
            criterion="Equal-weight mean PSNR across (C1, C2, C3, C4, C5) over 3 frozen v31_chuco4ring_wlda seeds",
            g_star=float(g_star),
            g_star_val_scores=curve[f"{g_star:.4f}"],
            adaptive_val_scores=adaptive_ref,
            g0_val_scores=curve["0.0000"],
            g1_val_scores=curve["1.0000"],
            grid_curve={f"{g:.4f}": curve[f"{g:.4f}"] for g in all_g},
        )
        tmp = VAL_G_JSON.with_suffix(".tmp")
        tmp.write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(VAL_G_JSON)
        print(f"SELECTED VALIDATION g* = {g_star:.4f} (saved to {VAL_G_JSON})", flush=True)


# --- Stage 3: V3.3 Evaluation Grid ---


class V33Cell(NamedTuple):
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


WLDA_POLICY_TAGS = {
    "WLDA_adaptive": "adaptive",
    "WLDA_g0": "g0",
    "WLDA_g1": "g1",
    "WLDA_gval": "gval",
    "WLDA_adaptive_nosmooth": "adaptive_nosmooth",
    "WLDA_g0_nosmooth": "g0_nosmooth",
}

EXPA_PA_CONDS_KODAK = (
    "PA_Saleh_ibo1",
    "PA_Rapp_p1_ibo1",
    "PA_Rapp_ibo0",
    "PA_Rapp_ibo1",
    "PA_Rapp_p4_ibo1",
    "PA_SoftLimiter_ibo1",
    "PA_HardClipAM_ibo1",
    "PA18_Saleh",
    "PA18_Rapp",
    "PA18_SoftLimiter",
    "PA18_HardClipAM",
)

EXPA_PA_CONDS_EXT = (
    "PA_Saleh_ibo1",
    "PA_SoftLimiter_ibo1",
    "PA_HardClipAM_ibo1",
)

ICL_OFDM_CONDS = (
    "OFDM_Rapp",
    "OFDM_Rapp0",
    "OFDM_SoftLimiter",
    "OFDM_IQ",
)


def eval_channel_v33(tx, cond: str, gen):
    import run_v32_round2_suite as r32
    import tccn_v33_ext as v33

    if cond in v33.COMPOUND_10DB_CONDS:
        return v33.compound_10db_channel(tx, cond, gen)
    return r32.eval_channel(tx, cond, gen)


def nominal_snr_v33(cond: str) -> float:
    import run_v32_round2_suite as r32
    import tccn_v33_ext as v33

    if cond in v33.COMPOUND_10DB_CONDS:
        return 10.0
    return r32.nominal_snr(cond)


def build_eval_cells():
    import step2_channels as ch
    import wlda_v32_ext as v32
    import tccn_v33_ext as v33

    unscram_icl_arms = (
        v33.V33_CHU1_RAW_ICL,
        v33.V33_CHU2_RAW_ICL,
        v32.N1_CHU_RAW_ICL,
        v32.V31_ZC_RAW_ICL,
        v32.V31_GAUSS_RAW_ICL,
    )
    all_icl_arms = (
        *unscram_icl_arms,
        v32.V31_CHU_SCRAM_ICL,
        v32.N1_ZC_SCRAM_ICL,
    )

    # 1) Experiment A: Unscrambled 1/2/4-ring Chu + ZC + Gauss ICL across C1..C5 on all 3 datasets
    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        for c in ("C1", "C2", "C3", "C4", "C5"):
            for arm in unscram_icl_arms:
                for i in range(3):
                    yield V33Cell(ds, c, arm, i)

    # 2) Experiment A: PA knee sharpness continuum & pure AM/AM control on Kodak24 + ImageNet_Ext200
    for c in EXPA_PA_CONDS_KODAK:
        for arm in all_icl_arms:
            for i in range(3):
                yield V33Cell(ch.KODAK, c, arm, i)
    for c in EXPA_PA_CONDS_EXT:
        for arm in unscram_icl_arms:
            for i in range(3):
                yield V33Cell(ch.EXT, c, arm, i)

    # 3) Section V-C: Zero-shot multicarrier 16-pt OFDM on independently trained ICL checkpoints (Kodak24)
    ofdm_icl_arms = (
        v33.V33_CHU1_RAW_ICL,
        v33.V33_CHU2_RAW_ICL,
        v32.N1_CHU_RAW_ICL,
        v32.V31_ZC_RAW_ICL,
        v32.V31_CHU_SCRAM_ICL,
        v32.N1_ZC_SCRAM_ICL,
    )
    for c in ICL_OFDM_CONDS:
        for arm in ofdm_icl_arms:
            for i in range(3):
                yield V33Cell(ch.KODAK, c, arm, i)

    # 4) Experiment B: Frozen WL-DA causal gate intervention on Kodak24 (C1..C5, IRR 12..36, Compound 10 dB)
    kodak_expb_conds = (
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        *(f"IRR{irr}" for irr in (12, 16, 20, 24, 28, 32, 36)),
        *v33.COMPOUND_10DB_CONDS,
    )
    for c in kodak_expb_conds:
        for ptag in WLDA_POLICY_TAGS:
            for i in range(3):
                yield V33Cell(ch.KODAK, c, ptag, i)
    # Compound 10 dB comparators on Kodak24 (Chu4+QPSK ICL & Unscrambled Chu4 WL-DA)
    for c in v33.COMPOUND_10DB_CONDS:
        for ref_arm in (v32.V31_CHU_SCRAM_ICL, v32.N1_CHU_RAW_WLDA):
            for i in range(3):
                yield V33Cell(ch.KODAK, c, ref_arm, i)

    # 5) Experiment B external replication on ImageNet_Ext200 (C1..C5 + flat-channel 10 dB 2x2 Compound)
    main_policies = ("WLDA_adaptive", "WLDA_g0", "WLDA_g1", "WLDA_gval")
    for c in ("C1", "C2", "C3", "C4", "C5", "Comp10_Clean", "Comp10_PA", "Comp10_IQ", "Comp10_PA_IQ"):
        for ptag in main_policies:
            for i in range(3):
                yield V33Cell(ch.EXT, c, ptag, i)
    for c in ("Comp10_Clean", "Comp10_PA", "Comp10_IQ", "Comp10_PA_IQ"):
        for i in range(3):
            yield V33Cell(ch.EXT, c, v32.V31_CHU_SCRAM_ICL, i)


def run_eval(shard: int, num_shards: int = 2):
    import torch
    import run_step2_multiseed_suite as s2
    import run_v32_round2_suite as r32
    import step2_channels as ch
    import step2_eval as ev
    import wlda_bussgang_v3 as v
    import wlda_v32_ext as v32
    import tccn_v33_ext as v33

    if not VAL_G_JSON.exists():
        raise RuntimeError(f"Run --stage calibrate-g before --stage eval ({VAL_G_JSON} missing)")
    val_g_info = json.loads(VAL_G_JSON.read_text())
    g_star = float(val_g_info["g_star"])
    print(f"Loaded validation-selected g* = {g_star:.4f}", flush=True)

    ev.D = v.DEVICE
    metric = ev.make_metrics()
    val = v.fc.load_imagenet_train_val()[1]
    cal = v.calibrate(val, device=v.DEVICE)

    @functools.lru_cache(None)
    def get_model(tag: str, i: int):
        if tag in WLDA_POLICY_TAGS:
            return get_model(v32.V31_CHU_SCRAM_WLDA, i)
        if tag in s2.ARMS:
            m = s2.build(tag, i, cal)
            s2.restore(m, tag, i, cal)
            m.ramp = False
            return m.eval()
        if tag in v32.NEW_ARMS:
            m = v32.build_v32(tag, i, cal, v.DEVICE)
            v.om.load_verified_ckpt(m, r32.ckpt_path(tag, i), v.DEVICE, expected_head_only=False)
            return m.eval()
        if tag in v33.NEW_ARMS_V33:
            m = v33.build_v33(tag, i, cal, v.DEVICE)
            v.om.load_verified_ckpt(m, ckpt_path(tag, i), v.DEVICE, expected_head_only=False)
            return m.eval()
        raise ValueError(f"Unknown model tag: {tag}")

    def run_cell(cell: V33Cell, ds_obj):
        draws = ch.DRAWS[cell.ds]
        shape = (len(draws), len(ds_obj.raw))
        scores = torch.empty((*shape, 6 if cell.full else 1), device=v.DEVICE)
        sym_mse = torch.empty(shape, device=v.DEVICE)
        ls_phase = torch.empty(shape, device=v.DEVICE)
        ls_amp = torch.empty(shape, device=v.DEVICE)
        extras = {}

        policy = WLDA_POLICY_TAGS.get(cell.tag, None)
        m = get_model(cell.tag, cell.i)
        nom_snr = nominal_snr_v33(cell.cond)

        for j, draw in enumerate(draws):
            gen = torch.Generator(device=v.DEVICE).manual_seed(draw)
            for ix, x in ds_obj.batches:
                def link(tx):
                    return eval_channel_v33(tx, cell.cond, gen)

                y, audit = v33.forward_v33(
                    m,
                    x,
                    link,
                    nom_snr,
                    32,
                    4,
                    gate_policy=policy,
                    const_g=g_star,
                )
                scores[j, ix] = ds_obj.score(ix, y, x, cell.full)
                sym_mse[j, ix] = audit["sym_mse_img"]
                ls_phase[j, ix] = audit["pilot_ls_phase_rad"]
                ls_amp[j, ix] = audit["pilot_ls_amp"]
                for k_ex in ("g_wl", "g_wl_raw", "smoothing"):
                    if k_ex in audit:
                        vals = audit[k_ex].reshape(len(ix), -1)
                        if k_ex not in extras:
                            extras[k_ex] = vals.new_empty((*shape, vals.shape[1]))
                        extras[k_ex][j, ix] = vals

        cell_fp = cell_fingerprint(cell, g_star)
        out_np = dict(
            scores=scores.cpu().numpy(),
            sym_mse=sym_mse.cpu().numpy(),
            pilot_ls_phase_rad=ls_phase.cpu().numpy(),
            pilot_ls_amp=ls_amp.cpu().numpy(),
            **{k: arr.cpu().numpy() for k, arr in extras.items()},
        )
        assert all(np.isfinite(a).all() for a in out_np.values())
        out_np["meta_fingerprint"] = np.array(cell_fp)
        tmp = cell.path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **out_np)
        tmp.replace(cell.path)
        return out_np

    all_cells = list(build_eval_cells())
    assert len(set(all_cells)) == len(all_cells), "Duplicate V33Cell entries detected"
    work = [c for idx, c in enumerate(all_cells) if idx % num_shards == shard]
    print(f"V3.3 Eval shard {shard}/{num_shards}: {len(work)} cells", flush=True)
    needed_ds = sorted({c.ds for c in work})
    datasets = {ds_name: ev.Dataset(ds_name, metric) for ds_name in needed_ds}
    with torch.no_grad():
        for idx, cell in enumerate(work, 1):
            expected_fp = cell_fingerprint(cell, g_star)
            if cell.path.exists():
                with np.load(cell.path) as zf:
                    if is_verified_cache(zf, cell, expected_fp):
                        continue
            t0 = time.monotonic()
            res = run_cell(cell, datasets[cell.ds])
            print(
                f"[{idx}/{len(work)}] {cell.path.name} PSNR={res['scores'][..., 0].mean():.4f} "
                f"symMSE={res['sym_mse'].mean():.5f} ({time.monotonic()-t0:.2f}s)",
                flush=True,
            )
    print(f"V3.3 Eval Shard {shard} COMPLETE ({len(work)} cells)", flush=True)


# --- Stage 4: CPU Statistical Inference & Markdown/JSON Report ---


def run_report():
    import torch
    import step2_channels as ch
    import step2_report as rep
    import wlda_v32_ext as v32
    import tccn_v33_ext as v33

    v31_json = json.loads((ROOT / "results" / "results_v3_multiseed_complete.json").read_text())
    v32_json = json.loads((ROOT / "results" / "results_v32_round2_complete.json").read_text())
    val_g_info = json.loads(VAL_G_JSON.read_text())
    g_star = float(val_g_info["g_star"])

    expected = list(build_eval_cells())
    missing = [c.path.name for c in expected if not c.path.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} V3.3 cells missing; first: {missing[0]}")

    # Verify all 6 new V3.3 checkpoints
    ckpt_hashes = {}
    train_times_s = []
    for arm in v33.NEW_ARMS_V33:
        ckpt_hashes[arm] = []
        for i in range(3):
            p = ckpt_path(arm, i)
            blob = torch.load(p, map_location="cpu", weights_only=True)
            meta = blob["manifest"]
            assert meta["name"] == arm and meta["seed"] == v33.SEEDS_TRAIN[i] and meta["steps"] == 2200
            assert meta["unscrambled"] is True and meta["pilot_mode"] == v33.PILOT_MODE_V33[arm]
            train_times_s.append(float(meta["history"][-1]["elapsed_s"]))
            ckpt_hashes[arm].append(hashlib.sha256(p.read_bytes()).hexdigest())
    assert len({h for hs in ckpt_hashes.values() for h in hs}) == 6

    def load_cell_arrays(ds: str, cond: str, tag: str, n_seeds: int = 3):
        scores_l, sym_l, ph_l = [], [], []
        for i in range(n_seeds):
            cell_obj = V33Cell(ds, cond, tag, i)
            exp_fp = cell_fingerprint(cell_obj, g_star)
            with np.load(cell_obj.path) as zf:
                if not is_verified_cache(zf, cell_obj, exp_fp):
                    raise RuntimeError(f"Unverified or stale V3.3 cache rejected during report: {cell_obj.path.name}")
                scores_l.append(zf["scores"].astype(float).mean(0))  # [N, M]
                sym_l.append(zf["sym_mse"].astype(float).mean(0))  # [N]
                ph_l.append(zf["pilot_ls_phase_rad"].astype(float).mean(0))  # [N]
        return np.stack(scores_l), np.stack(sym_l), np.stack(ph_l)

    def load_gate_v33(ds: str, cond: str, tag: str):
        gates, blends = [], []
        for i in range(3):
            cell_obj = V33Cell(ds, cond, tag, i)
            exp_fp = cell_fingerprint(cell_obj, g_star)
            with np.load(cell_obj.path) as zf:
                if not is_verified_cache(zf, cell_obj, exp_fp):
                    raise RuntimeError(f"Unverified or stale V3.3 gate cache rejected: {cell_obj.path.name}")
                gates.append(zf["g_wl"].astype(float))
                blends.append(zf["smoothing"].astype(float))
        g_arr, b_arr = np.stack(gates), np.stack(blends)
        return dict(
            gate_mean=rep.descriptive(g_arr)[0],
            active_frac=rep.descriptive(g_arr > 0)[0],
            sat_frac=rep.descriptive(g_arr >= 0.999)[0],
            smoothing_mean=rep.descriptive(b_arr)[0],
        )

    def paired_contrast(arr_a: np.ndarray, arr_b: np.ndarray):
        """Image-unit paired contrast for [S, N] arrays, returning BCa CI, t-CI, raw p, and per-seed deltas."""
        per_seed = (arr_a - arr_b).mean(axis=1)  # [S]
        d_img = arr_a.mean(axis=0) - arr_b.mean(axis=0)  # [N]
        cis, p_raw = rep.inference(d_img)
        return dict(
            delta=float(d_img.mean()),
            bca_lo=float(cis[0]),
            bca_hi=float(cis[1]),
            t_lo=float(cis[2]),
            t_hi=float(cis[3]),
            p_raw=float(p_raw),
            seed_deltas=[float(x) for x in per_seed],
            pos_seeds=int(np.sum(per_seed > 0.0)),
        )

    # Parity check: WLDA_adaptive and N1_CHU_RAW_ICL must match V3.1/V3.2 cached PSNR to < 1e-4 dB
    for c in ("C1", "C2", "C3", "C4", "C5"):
        sc_w, _, _ = load_cell_arrays(ch.KODAK, c, "WLDA_adaptive")
        ref_w = v31_json["core"][ch.KODAK][c]["Chu-WLDA"][0][0]
        assert abs(float(sc_w[:, :, 0].mean()) - ref_w) < 1e-4, (c, sc_w[:, :, 0].mean(), ref_w)
        sc_c4, _, _ = load_cell_arrays(ch.KODAK, c, v32.N1_CHU_RAW_ICL)
        ref_c4 = v32_json["core_v32"][ch.KODAK][c]["ICL_Chu4_Raw"][0][0]
        assert abs(float(sc_c4[:, :, 0].mean()) - ref_c4) < 1e-4, (c, sc_c4[:, :, 0].mean(), ref_c4)

    # --- 1) Experiment A: Unscrambled Subband ICL 1 / 2 / 4-Ring 2D Chu + ZC + Gauss ---
    expa_unscram_map = {
        "Chu1_Raw_ICL": v33.V33_CHU1_RAW_ICL,
        "Chu2_Raw_ICL": v33.V33_CHU2_RAW_ICL,
        "Chu4_Raw_ICL": v32.N1_CHU_RAW_ICL,
        "ZC1_Raw_ICL": v32.V31_ZC_RAW_ICL,
        "Gauss_Raw_ICL": v32.V31_GAUSS_RAW_ICL,
    }
    expa_core = {}
    expa_holm_pool = []

    def register_expa_primary(entry: dict):
        expa_holm_pool.append(entry)
        return entry

    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        expa_core[ds] = {}
        for c in ("C1", "C2", "C3", "C4", "C5"):
            cell_out = {"arms": {}, "primary_contrasts": {}, "secondary_contrasts": {}, "sym_mse_contrasts": {}}
            psnr_m, sym_m = {}, {}
            for lbl, arm in expa_unscram_map.items():
                sc, sm, ph = load_cell_arrays(ds, c, arm)
                psnr_m[lbl] = sc[:, :, 0]
                sym_m[lbl] = sm
                cell_out["arms"][lbl] = dict(
                    metrics=[rep.summary(sc[:, :, m_idx]) for m_idx in range(sc.shape[-1])],
                    psnr=rep.summary(sc[:, :, 0]),
                    sym_mse=rep.summary(sm),
                    pilot_ls_phase_deg_mean=float(np.degrees(ph).mean()),
                )
            for cname, a_lbl, b_lbl in [
                ("Chu4_minus_Chu1", "Chu4_Raw_ICL", "Chu1_Raw_ICL"),
                ("Chu2_minus_Chu1", "Chu2_Raw_ICL", "Chu1_Raw_ICL"),
                ("Chu4_minus_Chu2", "Chu4_Raw_ICL", "Chu2_Raw_ICL"),
            ]:
                cell_out["primary_contrasts"][cname] = register_expa_primary(
                    paired_contrast(psnr_m[a_lbl], psnr_m[b_lbl])
                )
                cell_out["sym_mse_contrasts"][cname] = paired_contrast(sym_m[a_lbl], sym_m[b_lbl])
            for cname, a_lbl, b_lbl in [
                ("Chu1_minus_ZC1", "Chu1_Raw_ICL", "ZC1_Raw_ICL"),
                ("Chu2_minus_ZC1", "Chu2_Raw_ICL", "ZC1_Raw_ICL"),
                ("Chu4_minus_ZC1", "Chu4_Raw_ICL", "ZC1_Raw_ICL"),
                ("Chu4_minus_Gauss", "Chu4_Raw_ICL", "Gauss_Raw_ICL"),
            ]:
                cell_out["secondary_contrasts"][cname] = paired_contrast(psnr_m[a_lbl], psnr_m[b_lbl])
                cell_out["sym_mse_contrasts"][cname] = paired_contrast(sym_m[a_lbl], sym_m[b_lbl])
            expa_core[ds][c] = cell_out

    # Exp A: PA knee sharpness continuum on Kodak24 & external PA checks on ImageNet_Ext200
    expa_pa_map_kodak = {
        **expa_unscram_map,
        "Chu4_Scram_ICL": v32.V31_CHU_SCRAM_ICL,
        "ZC1_Scram_ICL": v32.N1_ZC_SCRAM_ICL,
    }
    expa_pa = {ch.KODAK: {}, ch.EXT: {}}
    prespec_pa_holm_kodak = {
        "PA_Saleh_ibo1",
        "PA_Rapp_p1_ibo1",
        "PA_Rapp_p4_ibo1",
        "PA_SoftLimiter_ibo1",
        "PA_HardClipAM_ibo1",
    }
    for ds, cond_list, arm_map in [
        (ch.KODAK, EXPA_PA_CONDS_KODAK, expa_pa_map_kodak),
        (ch.EXT, EXPA_PA_CONDS_EXT, expa_unscram_map),
    ]:
        for c in cond_list:
            cell_out = {"arms": {}, "primary_contrasts": {}, "secondary_contrasts": {}, "sym_mse_contrasts": {}}
            psnr_m, sym_m = {}, {}
            for lbl, arm in arm_map.items():
                sc, sm, ph = load_cell_arrays(ds, c, arm)
                psnr_m[lbl] = sc[:, :, 0]
                sym_m[lbl] = sm
                cell_out["arms"][lbl] = dict(
                    psnr=rep.summary(sc[:, :, 0]),
                    sym_mse=rep.summary(sm),
                    pilot_ls_phase_deg_mean=float(np.degrees(ph).mean()),
                )
            in_primary = (ds == ch.EXT) or (c in prespec_pa_holm_kodak)
            for cname, a_lbl, b_lbl in [
                ("Chu4_minus_Chu1", "Chu4_Raw_ICL", "Chu1_Raw_ICL"),
                ("Chu2_minus_Chu1", "Chu2_Raw_ICL", "Chu1_Raw_ICL"),
                ("Chu4_minus_Chu2", "Chu4_Raw_ICL", "Chu2_Raw_ICL"),
            ]:
                entry = paired_contrast(psnr_m[a_lbl], psnr_m[b_lbl])
                if in_primary:
                    register_expa_primary(entry)
                cell_out["primary_contrasts"][cname] = entry
                cell_out["sym_mse_contrasts"][cname] = paired_contrast(sym_m[a_lbl], sym_m[b_lbl])
            for cname, a_lbl, b_lbl in [
                ("Chu1_minus_ZC1", "Chu1_Raw_ICL", "ZC1_Raw_ICL"),
                ("Chu4_minus_ZC1", "Chu4_Raw_ICL", "ZC1_Raw_ICL"),
                ("Chu4_minus_Gauss", "Chu4_Raw_ICL", "Gauss_Raw_ICL"),
            ]:
                cell_out["secondary_contrasts"][cname] = paired_contrast(psnr_m[a_lbl], psnr_m[b_lbl])
            expa_pa[ds][c] = cell_out

    for item, q_val in zip(expa_holm_pool, rep.holm([e["p_raw"] for e in expa_holm_pool])):
        item["p_holm"] = float(q_val)

    # --- 2) Section V-C: Zero-Shot Multicarrier 16-pt OFDM on ICL Checkpoints ---
    icl_ofdm_map = {
        "Chu1_Raw_ICL": v33.V33_CHU1_RAW_ICL,
        "Chu2_Raw_ICL": v33.V33_CHU2_RAW_ICL,
        "Chu4_Raw_ICL": v32.N1_CHU_RAW_ICL,
        "ZC1_Raw_ICL": v32.V31_ZC_RAW_ICL,
        "Chu4_Scram_ICL": v32.V31_CHU_SCRAM_ICL,
        "ZC1_Scram_ICL": v32.N1_ZC_SCRAM_ICL,
    }
    icl_ofdm = {}
    for c in ICL_OFDM_CONDS:
        psnr_m, sym_m = {}, {}
        arms_d = {}
        for lbl, arm in icl_ofdm_map.items():
            sc, sm, _ = load_cell_arrays(ch.KODAK, c, arm)
            psnr_m[lbl] = sc[:, :, 0]
            sym_m[lbl] = sm
            arms_d[lbl] = dict(psnr=rep.summary(sc[:, :, 0]), sym_mse=rep.summary(sm))
        icl_ofdm[c] = dict(
            arms=arms_d,
            contrasts=dict(
                Raw_Chu4_minus_Chu1=paired_contrast(psnr_m["Chu4_Raw_ICL"], psnr_m["Chu1_Raw_ICL"]),
                Raw_Chu2_minus_Chu1=paired_contrast(psnr_m["Chu2_Raw_ICL"], psnr_m["Chu1_Raw_ICL"]),
                Raw_Chu4_minus_Chu2=paired_contrast(psnr_m["Chu4_Raw_ICL"], psnr_m["Chu2_Raw_ICL"]),
                Raw_Chu4_minus_ZC1=paired_contrast(psnr_m["Chu4_Raw_ICL"], psnr_m["ZC1_Raw_ICL"]),
                Scram_Chu4_minus_ZC1=paired_contrast(psnr_m["Chu4_Scram_ICL"], psnr_m["ZC1_Scram_ICL"]),
                Chu4_Scram_minus_Raw=paired_contrast(psnr_m["Chu4_Scram_ICL"], psnr_m["Chu4_Raw_ICL"]),
            ),
        )

    # --- 3) Experiment B: Frozen WL-DA Causal Gate Intervention & 10 dB Compound Test ---
    expb_holm_pool = []

    def register_expb_primary(entry: dict):
        expb_holm_pool.append(entry)
        return entry

    kodak_expb_all = (
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        *(f"IRR{irr}" for irr in (12, 16, 20, 24, 28, 32, 36)),
        *v33.COMPOUND_10DB_CONDS,
    )
    prespec_expb_holm_kodak = {
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "IRR20",
        "IRR24",
        "IRR28",
        "IRR32",
        "Comp10_Clean",
        "Comp10_PA",
        "Comp10_IQ",
        "Comp10_PA_IQ",
    }
    ext_expb_all = (
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "Comp10_Clean",
        "Comp10_PA",
        "Comp10_IQ",
        "Comp10_PA_IQ",
    )

    expb = {ch.KODAK: {}, ch.EXT: {}}
    for ds, conds, policies_here in [
        (ch.KODAK, kodak_expb_all, tuple(WLDA_POLICY_TAGS)),
        (ch.EXT, ext_expb_all, ("WLDA_adaptive", "WLDA_g0", "WLDA_g1", "WLDA_gval")),
    ]:
        for c in conds:
            pol_d = {}
            psnr_m, sym_m = {}, {}
            for ptag in policies_here:
                sc, sm, _ = load_cell_arrays(ds, c, ptag)
                psnr_m[ptag] = sc[:, :, 0]
                sym_m[ptag] = sm
                pol_d[ptag] = dict(
                    psnr=rep.summary(sc[:, :, 0]),
                    sym_mse=rep.summary(sm),
                    gate=load_gate_v33(ds, c, ptag),
                )
            if c in v33.COMPOUND_10DB_CONDS:
                sc_icl, sm_icl, _ = load_cell_arrays(ds, c, v32.V31_CHU_SCRAM_ICL)
                pol_d["Chu4_Scram_ICL"] = dict(psnr=rep.summary(sc_icl[:, :, 0]), sym_mse=rep.summary(sm_icl))
                psnr_m["Chu4_Scram_ICL"] = sc_icl[:, :, 0]
                if ds == ch.KODAK:
                    sc_rw, sm_rw, _ = load_cell_arrays(ds, c, v32.N1_CHU_RAW_WLDA)
                    pol_d["Chu4_Raw_WLDA"] = dict(
                        psnr=rep.summary(sc_rw[:, :, 0]),
                        sym_mse=rep.summary(sm_rw),
                        gate=load_gate_v33(ds, c, v32.N1_CHU_RAW_WLDA),
                    )

            prim = paired_contrast(psnr_m["WLDA_adaptive"], psnr_m["WLDA_gval"])
            if (ds == ch.EXT) or (c in prespec_expb_holm_kodak):
                register_expb_primary(prim)
            contr = dict(
                adaptive_minus_gval=prim,
                adaptive_minus_g0=paired_contrast(psnr_m["WLDA_adaptive"], psnr_m["WLDA_g0"]),
                adaptive_minus_g1=paired_contrast(psnr_m["WLDA_adaptive"], psnr_m["WLDA_g1"]),
                sym_adaptive_minus_gval=paired_contrast(sym_m["WLDA_adaptive"], sym_m["WLDA_gval"]),
                sym_adaptive_minus_g0=paired_contrast(sym_m["WLDA_adaptive"], sym_m["WLDA_g0"]),
                sym_adaptive_minus_g1=paired_contrast(sym_m["WLDA_adaptive"], sym_m["WLDA_g1"]),
            )
            if "WLDA_adaptive_nosmooth" in psnr_m:
                contr["smoothing_effect_given_adaptive"] = paired_contrast(
                    psnr_m["WLDA_adaptive"], psnr_m["WLDA_adaptive_nosmooth"]
                )
                contr["conjugate_effect_without_smoothing"] = paired_contrast(
                    psnr_m["WLDA_adaptive_nosmooth"], psnr_m["WLDA_g0_nosmooth"]
                )
                contr["smoothing_effect_given_g0"] = paired_contrast(
                    psnr_m["WLDA_g0"], psnr_m["WLDA_g0_nosmooth"]
                )
            if "Chu4_Scram_ICL" in psnr_m:
                contr["adaptive_minus_Chu4_Scram_ICL"] = paired_contrast(
                    psnr_m["WLDA_adaptive"], psnr_m["Chu4_Scram_ICL"]
                )
            expb[ds][c] = dict(policies=pol_d, contrasts=contr)

    for item, q_val in zip(expb_holm_pool, rep.holm([e["p_raw"] for e in expb_holm_pool])):
        item["p_holm"] = float(q_val)

    # Compute prespecified test-mixture summaries and worst-condition degradation for Exp B
    expb_mixtures = {}
    for ds, mix_name, mix_conds in [
        (ch.KODAK, "Core5_C1_to_C5", ("C1", "C2", "C3", "C4", "C5")),
        (ch.KODAK, "Compound10dB_2x2", ("Comp10_Clean", "Comp10_PA", "Comp10_IQ", "Comp10_PA_IQ")),
        (ch.KODAK, "Compound10dBJit_2x2", ("Comp10Jit_Clean", "Comp10Jit_PA", "Comp10Jit_IQ", "Comp10Jit_PA_IQ")),
        (ch.KODAK, "Prespecified13_Core_IRR_Comp", tuple(sorted(prespec_expb_holm_kodak))),
        (ch.EXT, "Core5_C1_to_C5", ("C1", "C2", "C3", "C4", "C5")),
        (ch.EXT, "Compound10dB_2x2", ("Comp10_Clean", "Comp10_PA", "Comp10_IQ", "Comp10_PA_IQ")),
    ]:
        # Image-level equal-weight mixture across the conditions in `mix_conds`
        mix_mats = {}
        for ptag in ("WLDA_adaptive", "WLDA_g0", "WLDA_g1", "WLDA_gval"):
            cond_mats = [load_cell_arrays(ds, c, ptag)[0][:, :, 0] for c in mix_conds]  # list of [S, N]
            mix_mats[ptag] = np.mean(np.stack(cond_mats, axis=0), axis=0)  # [S, N]
        worst_loss = {}
        for ptag in ("WLDA_g0", "WLDA_g1", "WLDA_gval"):
            # Negative values indicate how much worse fixed policy is than adaptive on its worst condition
            diffs_by_c = {
                c: float(
                    expb[ds][c]["policies"][ptag]["psnr"][0]
                    - expb[ds][c]["policies"]["WLDA_adaptive"]["psnr"][0]
                )
                for c in mix_conds
            }
            worst_c = min(diffs_by_c, key=diffs_by_c.get)
            worst_loss[ptag] = dict(
                worst_cond=worst_c,
                policy_minus_adaptive_dB=diffs_by_c[worst_c],
                adaptive_gain_at_worst_dB=-diffs_by_c[worst_c],
                all_cond_policy_minus_adaptive_dB=diffs_by_c,
            )
        expb_mixtures[f"{ds}__{mix_name}"] = dict(
            conditions=list(mix_conds),
            equal_weight_psnr={ptag: rep.summary(mix_mats[ptag]) for ptag in mix_mats},
            adaptive_minus_gval_mixture=paired_contrast(mix_mats["WLDA_adaptive"], mix_mats["WLDA_gval"]),
            adaptive_minus_g0_mixture=paired_contrast(mix_mats["WLDA_adaptive"], mix_mats["WLDA_g0"]),
            adaptive_minus_g1_mixture=paired_contrast(mix_mats["WLDA_adaptive"], mix_mats["WLDA_g1"]),
            worst_condition_degradation=worst_loss,
        )

    payload = rep.compact(
        dict(
            status="COMPLETE",
            v31_release_sha256=hashlib.sha256(
                (ROOT / "results" / "results_v3_multiseed_complete.json").read_bytes()
            ).hexdigest(),
            v32_release_sha256=hashlib.sha256(
                (ROOT / "results" / "results_v32_round2_complete.json").read_bytes()
            ).hexdigest(),
            new_checkpoints=6,
            mean_train_wall_s=float(np.mean(train_times_s)),
            checkpoint_hashes=ckpt_hashes,
            pilot_v33_waveforms=v33.pilot_v33_diagnostics(),
            validation_g_star=val_g_info,
            expA_holm_family_size=len(expa_holm_pool),
            expA_core_unscrambled_icl=expa_core,
            expA_pa_continuum=expa_pa,
            sec5c_icl_ofdm=icl_ofdm,
            expB_holm_family_size=len(expb_holm_pool),
            expB_gate_intervention=expb,
            expB_mixture_and_worst_case=expb_mixtures,
        )
    )
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # Render Markdown digest directly from compacted JSON payload
    md = ["# V3.3 IEEE TCCN Revision — Experiment A, Experiment B & ICL OFDM Benchmark", ""]
    md.append(
        f"- **6 new provenance-matched unscrambled ICL checkpoints verified** "
        f"(`mean train time = {payload['mean_train_wall_s']:.1f} s` per 2,200-step run on A800)."
    )
    md.append(
        f"- **Validation-selected global fixed gate constant**: `g* = {g_star:.4f}` "
        f"(selected on `{val_g_info['validation_slice']}` maximizing equal-weight C1..C5 PSNR)."
    )
    md.append("")

    md.append("## 1. Pilot Bank Waveform & Nonlinear Pseudo-Conjugate Leakage Diagnostics (`R = 4`, `IBO = 1 dB`)")
    pw = payload["pilot_v33_waveforms"]
    pw_rows = []
    for mode in ("chu1", "chu2", "chu4", "zc1", "rand4", "ramp4"):
        d = pw[mode]
        pw_rows.append(
            [
                mode,
                f"{d['peak_symbol_power']:.4f}",
                f"{d['max_column_papr_db']:.2f}",
                f"{d['gram_condition_kappa']:.4f}",
                f"{d['pa_ibo1_bias_sq']['Rapp']:.5f}",
                f"{d['pa_ibo1_bias_sq']['SoftLimiter']:.5f}",
                f"{d['pa_ibo1_pseudo_conj_abs']['Rapp']:.5f}",
                f"{d['pa_ibo1_pseudo_conj_abs']['SoftLimiter']:.5f}",
            ]
        )
    rep.table(
        md,
        [
            "Pilot",
            r"Peak \|p\|²",
            "Col PAPR (dB)",
            "κ(G)",
            "Rapp Bias²",
            "SEL Bias²",
            r"Rapp \|ĥ_conj\|",
            r"SEL \|ĥ_conj\|",
        ],
        pw_rows,
    )

    md.append("## 2. Experiment A — Unscrambled Subband ICL (`1-Ring vs. 2-Ring vs. 4-Ring 2D Chu` + `ZC` + `Gauss`)")
    p_ea_core = payload["expA_core_unscrambled_icl"]
    for ds in (ch.KODAK, ch.EXT, ch.COCO):
        md.append(f"### {ds} Core C1–C5 (PSNR dB & Pre-Decoder Symbol MSE)")
        rows = []
        for lbl in expa_unscram_map:
            rows.append(
                [
                    lbl,
                    *[
                        f"{p_ea_core[ds][c]['arms'][lbl]['psnr'][0]:.3f} "
                        f"({p_ea_core[ds][c]['arms'][lbl]['sym_mse'][0]:.4f})"
                        for c in ("C1", "C2", "C3", "C4", "C5")
                    ],
                ]
            )
        rep.table(md, ["Unscrambled ICL Arm", "C1", "C2 (Rapp)", "C3", "C4 (I/Q)", "C5"], rows)

        crows = []
        for c in ("C1", "C2", "C3", "C4", "C5"):
            for cname in ("Chu4_minus_Chu1", "Chu2_minus_Chu1", "Chu4_minus_Chu2"):
                e = p_ea_core[ds][c]["primary_contrasts"][cname]
                sm_e = p_ea_core[ds][c]["sym_mse_contrasts"][cname]
                crows.append(
                    [
                        c,
                        cname,
                        f"{e['delta']:+.4f}",
                        f"[{e['bca_lo']:+.4f}, {e['bca_hi']:+.4f}]",
                        f"{e['p_holm']:.3g}",
                        f"{e['pos_seeds']}/3",
                        f"{sm_e['delta']:+.5f}",
                    ]
                )
        rep.table(md, ["Link", "Contrast", "ΔPSNR (dB)", "95% BCa", "Holm p", "Seeds > 0", "ΔSymMSE"], crows)

    md.append("### PA Knee Sharpness Continuum & Pure AM/AM Control (Unscrambled Subband ICL)")
    p_ea_pa = payload["expA_pa_continuum"]
    for ds, clist in [(ch.KODAK, EXPA_PA_CONDS_KODAK), (ch.EXT, EXPA_PA_CONDS_EXT)]:
        md.append(f"#### {ds}")
        prows = []
        for c in clist:
            cell = p_ea_pa[ds][c]
            e41 = cell["primary_contrasts"]["Chu4_minus_Chu1"]
            e21 = cell["primary_contrasts"]["Chu2_minus_Chu1"]
            e42 = cell["primary_contrasts"]["Chu4_minus_Chu2"]
            p_h = f"{e41['p_holm']:.3g}" if "p_holm" in e41 else f"raw {e41['p_raw']:.3g}"
            prows.append(
                [
                    c,
                    f"{cell['arms']['Chu1_Raw_ICL']['psnr'][0]:.3f}",
                    f"{cell['arms']['Chu2_Raw_ICL']['psnr'][0]:.3f}",
                    f"{cell['arms']['Chu4_Raw_ICL']['psnr'][0]:.3f}",
                    f"{cell['arms']['ZC1_Raw_ICL']['psnr'][0]:.3f}",
                    f"{e41['delta']:+.4f} [{e41['bca_lo']:+.4f}, {e41['bca_hi']:+.4f}]",
                    f"{e21['delta']:+.4f}",
                    f"{e42['delta']:+.4f}",
                    p_h,
                ]
            )
        rep.table(
            md,
            ["PA Condition", "1-Ring Chu", "2-Ring Chu", "4-Ring Chu", "1-Ring ZC", "4R − 1R (95% BCa)", "2R − 1R", "4R − 2R", "Holm / raw p (4R−1R)"],
            prows,
        )

    md.append("## 3. Section V-C — Zero-Shot Multicarrier 16-pt OFDM on Independently Trained ICL Checkpoints (Kodak24)")
    p_ofdm = payload["sec5c_icl_ofdm"]
    orows = []
    for c in ICL_OFDM_CONDS:
        arms = p_ofdm[c]["arms"]
        ct = p_ofdm[c]["contrasts"]
        orows.append(
            [
                c,
                f"{arms['Chu1_Raw_ICL']['psnr'][0]:.3f}",
                f"{arms['Chu2_Raw_ICL']['psnr'][0]:.3f}",
                f"{arms['Chu4_Raw_ICL']['psnr'][0]:.3f}",
                f"{arms['ZC1_Raw_ICL']['psnr'][0]:.3f}",
                f"{arms['Chu4_Scram_ICL']['psnr'][0]:.3f}",
                f"{arms['ZC1_Scram_ICL']['psnr'][0]:.3f}",
                f"{ct['Raw_Chu4_minus_Chu1']['delta']:+.4f}",
                f"{ct['Scram_Chu4_minus_ZC1']['delta']:+.4f}",
            ]
        )
    rep.table(
        md,
        ["OFDM Link", "Chu1-Raw", "Chu2-Raw", "Chu4-Raw", "ZC1-Raw", "Chu4-Scram", "ZC1-Scram", "Raw(4R−1R)", "Scram(4R−ZC)"],
        orows,
    )

    md.append(f"## 4. Experiment B — Frozen WL-DA Causal Gate Intervention (`g* = {g_star:.4f}`) & 10 dB Compound `PA × RX-I/Q`")
    p_eb = payload["expB_gate_intervention"]
    for ds, clist in [(ch.KODAK, kodak_expb_all), (ch.EXT, ext_expb_all)]:
        md.append(f"### {ds}")
        brows = []
        for c in clist:
            pol = p_eb[c] if False else p_eb[ds][c]["policies"]
            ct = p_eb[ds][c]["contrasts"]
            eb_v = ct["adaptive_minus_gval"]
            ph_str = f"{eb_v['p_holm']:.3g}" if "p_holm" in eb_v else f"raw {eb_v['p_raw']:.3g}"
            gd = pol["WLDA_adaptive"]["gate"]
            brows.append(
                [
                    c,
                    f"{gd['gate_mean']:.3f} ({100.0*gd['active_frac']:.1f}%)",
                    f"{gd['smoothing_mean']:.3f}",
                    f"{pol['WLDA_adaptive']['psnr'][0]:.3f}",
                    f"{pol['WLDA_g0']['psnr'][0]:.3f}",
                    f"{pol['WLDA_g1']['psnr'][0]:.3f}",
                    f"{pol['WLDA_gval']['psnr'][0]:.3f}",
                    f"{eb_v['delta']:+.4f} [{eb_v['bca_lo']:+.4f}, {eb_v['bca_hi']:+.4f}]",
                    ph_str,
                    f"{pol['WLDA_adaptive']['sym_mse'][0]:.4f} vs {pol['WLDA_gval']['sym_mse'][0]:.4f}",
                ]
            )
        rep.table(
            md,
            [
                "Condition",
                "g_WL (g>0)",
                "Smooth λ",
                "Adaptive",
                "g = 0",
                "g = 1",
                f"g* = {g_star:.2f}",
                "Adaptive − g* (95% BCa)",
                "Holm / raw p",
                "SymMSE (Adap vs g*)",
            ],
            brows,
        )

    md.append("### Equal-Weight Mixture & Worst-Condition Degradation Summary")
    mrows = []
    for mkey, mval in payload["expB_mixture_and_worst_case"].items():
        eq = mval["equal_weight_psnr"]
        agv = mval["adaptive_minus_gval_mixture"]
        wc = mval["worst_condition_degradation"]
        mrows.append(
            [
                mkey,
                f"{eq['WLDA_adaptive'][0]:.3f}",
                f"{eq['WLDA_g0'][0]:.3f} (worst {wc['WLDA_g0']['worst_cond']}: {wc['WLDA_g0']['policy_minus_adaptive_dB']:+.3f})",
                f"{eq['WLDA_g1'][0]:.3f} (worst {wc['WLDA_g1']['worst_cond']}: {wc['WLDA_g1']['policy_minus_adaptive_dB']:+.3f})",
                f"{eq['WLDA_gval'][0]:.3f} (worst {wc['WLDA_gval']['worst_cond']}: {wc['WLDA_gval']['policy_minus_adaptive_dB']:+.3f})",
                f"{agv['delta']:+.4f} [{agv['bca_lo']:+.4f}, {agv['bca_hi']:+.4f}]",
            ]
        )
    rep.table(
        md,
        ["Dataset / Mixture", "Adaptive Mean", "Fixed g=0 (Worst Loss)", "Fixed g=1 (Worst Loss)", f"Fixed g*={g_star:.2f} (Worst Loss)", "Mixture Δ(Adap − g*)"],
        mrows,
    )

    MD_OUT.write_text("\n".join(md) + "\n")
    print("WROTE V3.3 REPORT:", JSON_OUT, MD_OUT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-worker", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--stage", choices=("train", "calibrate-g", "eval", "report"), required=True)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    if args.stage == "report":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return run_report()
    if args.gpu_worker is None:
        parser.error("--gpu-worker required for train/calibrate-g/eval")
    with (CACHE / f"gpu{args.gpu_worker}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission(args.gpu_worker)
        if args.stage == "train":
            run_train(args.shard, args.num_shards)
        elif args.stage == "calibrate-g":
            run_calibrate_g()
        elif args.stage == "eval":
            run_eval(args.shard, args.num_shards)


if __name__ == "__main__":
    main()
