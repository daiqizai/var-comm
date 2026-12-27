"""Independent audit of Track C artifacts using direct paired resampling and sorting."""
import argparse
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results"
CACHE = ROOT / "cache"
SIZES = dict(coco_fit240=240, coco120=120, test150=150, kodak512=24, openimages512=60)
DOMAINS = ["Pixel-Blend", "Latent-Blend"]
METHODS = ["Endpoint-Fidelity", "Endpoint-Generative", "Global-Scalar", "ImageOnly-UNet",
           "ChannelOnly-UNet", "EffSINR-Fusion-UNet", "Full-DecoupledCSI-UNet",
           "Wave2-PatchMLP-Nearest", "Oracle-SmoothPatch"]
METRICS = ["psnr", "grad_rmse", "lpips_alex", "dinov2_cos", "mse", "alpha"]
DIAG = ["iq_rotation_mse", "radial_mse", "phase_rms_deg", "amplitude_ratio_rmse",
        "h_power", "thermal_noise", "csi_nmse"]
worst = 0.


def check(actual, expected):
    global worst
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    delta = np.abs(a.astype(float)-b.astype(float)).max()
    if delta > 1e-11:
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)
    worst = max(float(delta), worst)


def bootstrap(x):
    ids = np.random.default_rng(42).integers(len(x), size=(2000, len(x)))
    return np.concatenate([x[i].mean(1) for i in np.array_split(ids, 40)])


def front(x, y, groups=1):
    """Sort strongest constraint first, retaining strict objective improvements."""
    order = np.lexsort((-y, -x), axis=-1)
    xx, yy = [np.take_along_axis(a, order, -1) for a in (x,y)]
    best = np.maximum.accumulate(yy, -1)
    keep = np.concatenate((np.ones_like(best[..., :1], bool), np.diff(best, axis=-1)>0), -1)
    selected = np.arange(xx.shape[1]) % (xx.shape[1]//groups) < 5
    high = xx[:, selected, 0].min(1)
    low = np.where(keep, xx, np.inf).min(-1)[:, selected].max(1)
    target = np.minimum(high, (low+high)*0.5)
    t = target[:, None, None]
    idx = np.arange(xx.shape[2])
    right = np.where(keep & (xx >= t), idx, -1).max(-1)
    left = np.where(keep & (xx <= t), idx, len(idx)).min(-1)
    active = (left < len(idx)) & (right >= 0)
    right = np.maximum(right, 0)
    left = np.where(left < len(idx), left, right)
    rows, cols = np.indices(left.shape)
    x0, y0 = xx[rows, cols, left], yy[rows, cols, left]
    x1, y1 = xx[rows, cols, right], yy[rows, cols, right]
    w = (target[:, None]-x0)/np.maximum(x1-x0, 1e-14)
    value = y0+np.clip(w, 0, 1)*(y1-y0)
    return value, target, active


def verify_stat(report, values, s):
    assert set(report) == {"per_seed","mean","seed_std","estimate","ci95"}
    check(report["per_seed"], values[:s])
    check(report["mean"], np.mean(values[:s], axis=0))
    check(report["seed_std"], np.std(values[:s], axis=0, ddof=1))
    check(report["estimate"], values[s])
    check(report["ci95"], np.percentile(values[s+1:], [2.5,97.5], axis=0))


def verify_front(report, arrays, s):
    sets = []
    for avg in arrays:
        ends = np.repeat(avg[:, None, :2, 0], 7, axis=1)
        sets.append(np.concatenate((avg[:, 2:], ends), axis=2))
    points = np.concatenate(sets, axis=1)
    p, l = points[..., 0], points[..., 2]
    a, t, b = front(p, -l, len(sets))
    d, u, e = front(-l, p, len(sets))
    verify_stat(report["psnr_target"], t, s)
    verify_stat(report["lpips_target"], -u, s)
    check(report["psnr_binding"], b[:s+1])
    check(report["lpips_binding"], e[:s+1])
    check(report["psnr_feasible"], (p >= t[:, None, None]).any(-1)[:s+1])
    check(report["lpips_feasible"], (l <= -u[:, None, None]).any(-1)[:s+1])
    return -a, d


def verify_contrast(report, a, b, s):
    lp, ps = verify_front(report, (a,b), s)
    verify_stat(report["alpha_delta"], b[...,5]-a[...,5], s)
    verify_stat(report["lpips_first"], lp[:,:7], s)
    verify_stat(report["lpips_second"], lp[:,7:], s)
    verify_stat(report["lpips_delta"], lp[:,7:]-lp[:,:7], s)
    verify_stat(report["psnr_delta"], ps[:,7:]-ps[:,:7], s)


def verify_endpoints(values):
    """Saturated policies must reuse the complete endpoint vector bit for bit."""
    for endpoint in (0, 1):
        images, methods = np.where(values[..., 5] == endpoint)
        assert np.array_equal(values[images, methods], values[images, endpoint])


def verify_table(report, n, seeds, lams):
    all_scores = []
    s = len(seeds)
    with np.load(CACHE/report["average"]) as raw:
        fingerprint = raw["fingerprint"].item()
        assert len(fingerprint) == 64
        assert raw["seeds"].tolist() == seeds and raw["lams"].tolist() == lams
        average = raw["values"]
    assert len(report["files"]) == s
    for i, row in enumerate(report["files"]):
        scores = []
        assert len(row) == len(lams)
        for j, path in enumerate(row):
            with np.load(CACHE/path) as raw:
                assert raw["methods"].tolist() == METHODS and raw["metrics"].tolist() == METRICS
                assert raw["seed"] == seeds[i] and raw["lam"] == lams[j]
                assert raw["fingerprint"].item() == fingerprint
                v = raw["values"]
                assert v.shape == (n,9,6) and np.isfinite(v).all()
                assert (v[:,0,5] == 0).all() and (v[:,1,5] == 1).all()
                assert (v[...,5] >= 0).all() and (v[...,5] <= 1).all()
                verify_endpoints(v)
                scores.append(v)
        all_scores.append(np.stack(scores, 2))
    x = np.stack(all_scores)
    check(average, x.mean(0))
    for j in range(len(lams)):
        verify_endpoints(average[:, :, j])
    check(x[:, :, :2], np.broadcast_to(x[:1,:,:2,:1], x[:,:,:2].shape))
    totals = x.sum(0)
    avg = np.concatenate([x.mean(1), totals.mean(0, keepdims=True)/s, bootstrap(totals)/s])
    verify_stat(report["rows"], avg, s)
    verify_stat(report["paired_full_minus_method"], avg[:,6:7]-avg, s)
    lp, ps = verify_front(report, [avg], s)
    assert list(report["matched"]) == METHODS[2:]
    for j, method in enumerate(METHODS[2:]):
        diff = lp[:,0]-lp[:,j]
        vals = dict(lpips_at_psnr=lp[:,j], psnr_at_lpips=ps[:,j],
                    lpips_reduction_vs_global=diff,
                    rel_lpips_reduction_pct_vs_global=diff/np.maximum(lp[:,0],1e-12)*100,
                    psnr_gain_vs_global=ps[:,j]-ps[:,0],
                    full_lpips_reduction=lp[:,j]-lp[:,4], full_psnr_gain=ps[:,4]-ps[:,j],
                    oracle_gap_closed_pct=diff/np.maximum(1e-12,lp[:,0]-lp[:,-1])*100)
        assert set(vals) == set(report["matched"][method])
        for k, v in vals.items():
            verify_stat(report["matched"][method][k], v, s)
    return avg


def verify_cell(cell, n, seeds, lams):
    assert cell["n"] == n
    with np.load(CACHE/cell["link"]) as raw:
        assert raw["diag"].shape == (n,len(DIAG))
        check([cell["diagnostics"][k] for k in DIAG], raw["diag"].astype(float).mean(0))
        assert (raw["n0"] > 0).all() and (raw["err"] > 0).all()
        assert (raw["t0"] >= 80).all() and (raw["t0"] <= 680).all()
        # Physical gains are float32. Check rounding in units of machine
        # precision separately from the float64 statistical audit.
        physical = raw["gain"]/(raw["n0"]+raw["err"])
        assert np.allclose(physical, raw["sinr"], rtol=1e-6, atol=0)
    a, b = [verify_table(cell[d], n, seeds, lams) for d in DOMAINS]
    check(a[:, :2], b[:, :2])
    verify_contrast(cell["latent_minus_pixel"], a, b, len(seeds))
    return a,b


def verify_probe(report, n, grid):
    with np.load(CACHE/report["file"]) as raw:
        assert raw["curves"].shape == (n, 2, grid+1, 2)
        sizes = raw["counts"].sum(0)
        check(report["blocks"], sizes)
        patch = raw["regions"].sum(0)/sizes[None,:,None]
        check(report["regions"], patch)
        check(report["patch_psnr"], -10*np.log10(patch[...,0]))
        gain = patch[0,0,1]-patch[2,0,1]
        check(report["weak_lpips_reduction"], gain)
        assert report["weak_target_met"] == (gain >= .07 and patch[2,0,1] < patch[1,0,1])
        assert report["clean_target_met"] == (patch[2,1] < patch[1,1]).all()
        check(report["mean_t0"], raw["t0"].mean())
        p = (-10*np.log10(raw["curves"][...,0])).mean(0)
        l = raw["curves"][...,1].mean(0)
    check(report["psnr_range"], np.column_stack([p.min(1), p.max(1)]))
    check(report["lpips_range"], np.column_stack([l.min(1), l.max(1)]))
    a, pt, _ = front(p[None], -l[None])
    b, lt, _ = front(-l[None], p[None])
    check([report["psnr_target"], report["lpips_target"]], [pt[0], -lt[0]])
    check(report["lpips_at_psnr"], -a[0])
    check(report["psnr_at_lpips"], b[0])


def verify_seed_ranges(ranges, smoke):
    """Check the design independently of the runner's channel constants."""
    for (role, a), (other, b) in combinations(ranges.items(), 2):
        assert a["last"] < b["first"] or b["last"] < a["first"], (role, other)
    # The shorter smoke splits use a single evaluation batch.
    expected = dict(calibration=(450, 454 if smoke else 686),
                    fidelity=(1032, 1041 if smoke else 1531),
                    train0=(3000, 3000 if smoke else 3796),
                    train1=(5000, 5000 if smoke else 5796),
                    ofdm_inhomog=(8000, 8000 if smoke else 8148),
                    mixed_iid=(8500, 8500 if smoke else 8648),
                    c2=(10000, 10000 if smoke else 10148))
    assert set(ranges) == set(expected)
    for key, (first, last) in expected.items():
        assert ranges[key] == dict(first=first, last=last, stride=1 if key=="fidelity" else 4)


def verify_draw(raw, mode, seed, device, *, deg=None, phase=None, source=None):
    """Replay the production batch shapes and RNG device, including the last partial batch."""
    import torch
    from trackC_adardp.channels import draw

    saved = {k: raw[k] for k in ("sinr", "gain", "n0", "err", "diag")}
    n, side, width, one = saved["sinr"].shape
    assert side == width and one == 1
    if mode == "phase_sweep":
        assert deg is not None and phase.shape == (n,side,side,1) and len(source) == n
    for start in range(0, n, 4):
        b = min(4, n-start)
        sl = slice(start, start+b)
        link = draw(mode, b, side, seed+start, device=device, deg=deg)
        for key, value in (("gain", link.a.abs().square()), ("sinr", link.sinr),
                           ("n0", link.n0), ("err", link.err)):
            check(saved[key][sl], value.cpu().numpy())
        if mode == "phase_sweep":
            angle = (link.h * link.a.conj()).angle()
            check(phase[sl], angle.cpu().numpy())
            rms = angle.square().flatten(1).mean(1).sqrt().rad2deg()
            check(saved["diag"][sl,2], rms.cpu().numpy())
            # The I/Q diagnostic weights blocks by their actual transmitted symbol power.
            z = source[sl].to(device)
            u = z / z.abs().square().mean(1).sqrt()[:,None]
            power = u.view(b,side,4,side,4,2).transpose(2,3).reshape(b,side,side,32).abs().square()
            mixing = (link.h.abs()/link.a.abs() * angle.sin()).square()
            iq = (power * mixing).flatten(1).mean(1)
            check(saved["diag"][sl,0], iq.cpu().numpy())


def verify_interventions(cells, mapping):
    """Audit the actual float32 interventions independently of their mean scores."""
    import torch

    def read_maps(key):
        path = CACHE / cells[key]["link"].replace("_link.npz", "_endpoints.pt")
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        fields = ("sinr", "gain", "err", "n0", "amplitude", "phase")
        return {k: data[k].double().numpy() for k in fields}

    full = read_maps(mapping["Regime-C-Full"])
    source_path = CACHE / cells[mapping["phase0"]]["link"].replace("_phase0_link.npz", "_source.pt")
    _, source, _ = torch.load(source_path, map_location="cpu", weights_only=True, mmap=True)
    for variant, key in mapping.items():
        if variant in ("Regime-C-Full", "Regime-T"):
            continue
        maps = read_maps(key)
        for field in ("sinr", "gain", "err", "n0"):
            check(maps[field], full[field])
        # Compare circular distances to account for wrapping at +/- pi.
        if variant == "Regime-C-AmpOnly":
            assert np.max(np.abs(maps["phase"])) < 1e-6
            assert np.max(np.abs(maps["amplitude"]/full["amplitude"] - 1)) < 1e-6
        else:
            assert np.max(np.abs(maps["amplitude"] - 1)) < 1e-6
            if variant == "Regime-C-PhaseOnly":
                diff = maps["phase"] - full["phase"]
                assert np.max(np.abs(np.angle(np.exp(1j*diff)))) < 1e-6
            elif variant.startswith("phase"):
                deg = int(variant[len("phase"):])
                with np.load(CACHE/cells[key]["link"]) as raw:
                    verify_draw(raw, "phase_sweep", 10000, "cuda", deg=deg,
                                phase=maps["phase"], source=source)


def verify_c2(data, smoke, seeds, lams, transfer):
    cells = data["cells"]
    splits = ["coco120"] if smoke else ["coco120","test150","kodak512"]
    assert set(data["surgical"]) == set(splits)
    expected, pairs = set(), set()
    for name in splits:
        n = 2 if smoke else SIZES[name]
        for db in ([3.] if smoke else [0.,1.5,3.,5.]):
            key = f"{name}_iso{db}"
            pair = data["natural"][key]
            pairs.add(key)
            ids = [key+"_T", key+"_C"]
            assert [pair["thermal"],pair["csi"]] == ids
            expected.update(ids)
            arrays, sinrs = [], []
            for id_, error in zip(ids, [-28., -7. if db == 5. else -5.]):
                cell = cells[id_]
                assert cell["mode"] == "natural_isosinr"
                assert cell["settings"] == dict(mean_sinr_db=db, err_db=error)
                arrays.append(verify_cell(cell, n, seeds, lams))
                with np.load(CACHE/cell["link"]) as raw:
                    e = 10**(error/10)
                    assert (raw["err"] == np.float32(e)).all()
                    assert (raw["n0"] == np.float32((1-e)/10**(db/10)-e)).all()
                    sinrs.append(raw["sinr"].ravel())
            t, c = sinrs
            assert np.array_equal(t,c)
            support = np.union1d(t,c)
            ks = abs(np.searchsorted(np.sort(t),support,"right") -
                     np.searchsorted(np.sort(c),support,"right")).max()/len(t)
            check([pair["ks"],pair["max_abs"]], [ks, abs(t-c).max()])
            for d, a, b in zip(DOMAINS,*arrays):
                verify_contrast(pair["c_minus_t"][d], a, b, len(seeds))
            del arrays
        variants = data["surgical"][name]
        mapping = {"Regime-T":name+"_iso3.0_T", "Regime-C-Full":name+"_iso3.0_C"}
        for v in ("Regime-C-AmpOnly", "Regime-C-PhaseOnly"):
            mapping[v] = name+"_"+v
            assert cells[mapping[v]]["settings"] == {"variant":v}
            assert cells[mapping[v]]["mode"] == "surgical_Mechanism"
        for deg in ([0,35] if smoke else [0,10,20,35,50]):
            mapping[f"phase{deg}"] = f"{name}_phase{deg}"
            cell = cells[f"{name}_phase{deg}"]
            assert cell["mode"] == "phase_sweep" and cell["settings"] == dict(deg=deg)
        assert variants == mapping
        verify_interventions(cells, mapping)
        with np.load(CACHE/cells[mapping["Regime-C-Full"]]["link"]) as raw:
            common = raw["sinr"]
        for variant, key in mapping.items():
            if key not in expected:
                verify_cell(cells[key], n, seeds, lams)
                expected.add(key)
            with np.load(CACHE/cells[key]["link"]) as raw:
                check(raw["sinr"], common)
                if variant == "Regime-C-AmpOnly":
                    assert raw["diag"][:,0].max() < 1e-9
                if variant == "Regime-C-PhaseOnly" or variant.startswith("phase"):
                    assert raw["diag"][:,1].max() < 1e-10
    assert set(cells) == expected and pairs == set(data["natural"])
    with np.load(CACHE/data["visual_plates"]) as raw:
        check(raw["lambdas"], lams)
        for name in ("kodak512","openimages512"):
            for scene in ("ofdm_inhomog","phase_hallucination"):
                prefix = name+"_"+scene+"_"
                shape = (1 if smoke else 4, 3, 512, 512)
                assert raw[prefix+"x"].shape == shape
                if scene == "ofdm_inhomog" and not smoke:
                    with np.load(CACHE/transfer[name+"_"+scene]["link"]) as link:
                        for field in ("sinr", "diag"):
                            check(raw[prefix+field], link[field][:shape[0]])
                for d in DOMAINS:
                    for policy in ("global", "img", "chan", "eff", "full", "wave2", "oracle"):
                        label = prefix+d+"_"+policy
                        assert raw[label+"_rgb"].shape == shape
                        a = raw[label+"_alpha"]
                        side = 512 if d == DOMAINS[0] else 64
                        assert a.shape == (shape[0], len(lams), side, side)
                        assert a.min() >= 0 and a.max() <= 1
                        assert raw[label+"_abs_error"].shape == (shape[0], 512, 512)


def verify(smoke):
    seeds = [101,202] if smoke else [101,202,303]
    lams = [0.05,0.75] if smoke else [0.02,0.05,0.15,0.35,0.75,1.5,3.]
    paths = ([CACHE/f"trackC_smoke_c{i}.json" for i in (1,2)] if smoke else
             [ROOT/"trackC_c1_context_gates_pareto.json",
              ROOT/"trackC_c2_natural_isosinr_and_hallucination.json"])
    c1, c2 = [json.loads(p.read_text()) for p in paths]
    for data in (c1,c2):
        assert data["smoke"] == smoke and data["seeds"] == seeds and data["lambdas"] == lams
        assert data["methods"] == METHODS and data["metrics"] == METRICS
        assert data["grid"] == (2 if smoke else 20)
        assert 0 < data["peak_reserved_bytes"] <= 14_000_000_000
    assert c1["calibration"] == c2["calibration"]
    verify_seed_ranges(c1["channel_seed_ranges"], smoke)
    cal = c1["calibration"]
    assert cal["steps"] == (10 if smoke else 500) and cal["n"] == (8 if smoke else 240)
    check(cal["prior_variance"], cal["scale"]**2/2)
    with np.load(CACHE/cal["strength_file"]) as raw:
        vals = raw["sums"].sum(0)/raw["counts"].sum(0)[None,:,None]
        ok = np.where(vals[:,2,0] <= vals[0,2,0])[0]
        idx = [vals[:,0,1].argmin(), vals[:,1,1].argmin(), ok[vals[ok,2,1].argmin()]]
        check(raw["selected"], raw["grid"][idx])
        check([cal["deep"],cal["weak"],cal["clean"]], raw["selected"])
    for domain, steps in zip(DOMAINS, [900,450]):
        train = c1["training"][domain]
        assert train["micro_batch"] * train["grad_accum"] == 8
        assert train["grad_accum"] == (1 if domain == DOMAINS[0] else 2)
        assert train["params"] == [61091]*4 and train["control_params"] == 3506
        assert train["steps"] == (4 if smoke else steps) and train["pairs"] == (8 if smoke else 1600)
        assert len(train["scalar"]) == len(lams)
    probes = {"coco_fit240", "coco120"} if smoke else {"coco_fit240","coco120","test150"}
    assert set(c1["probes"]) == probes
    for name in probes:
        verify_probe(c1["probes"][name], (8 if name=="coco_fit240" else 2) if smoke else SIZES[name],
                     c1["grid"])
    expected = {n+"_"+m for n in (["coco120"] if smoke else ["coco120","test150"])
                for m in ("ofdm_inhomog","mixed_iid")}
    if not smoke:
        expected.update({"kodak512_ofdm_inhomog","openimages512_ofdm_inhomog"})
        assert len(set(c1["openimages"])) == 60
    assert set(c1["cells"]) == expected
    for key, cell in c1["cells"].items():
        name, mode = key.split("_", 1)
        n = 2 if smoke else SIZES[name]
        seed = c1["channel_seed_ranges"][mode]["first"]
        assert cell["channel_seeds"] == dict(first=seed, last=seed+4*((n-1)//4), stride=4)
        with np.load(CACHE/cell["link"]) as raw:
            verify_draw(raw, mode, seed, "cuda")
            if mode == "ofdm_inhomog" and name in probes:
                with np.load(CACHE/c1["probes"][name]["file"]) as probe:
                    check(probe["t0"], raw["t0"])
                    sinr = raw["sinr"].reshape(n,-1)
                    check(probe["counts"], np.stack([(sinr <= 10**0.3).sum(1),
                                                     (sinr >= 10**1.2).sum(1)], 1))
        verify_cell(cell, n, seeds, lams)
        for domain in DOMAINS:
            actual = np.asarray(cell[domain]["rows"]["estimate"])[2,:,5]
            # Constant maps are reduced in float32 when scoring.
            assert np.allclose(actual, c1["training"][domain]["scalar"], atol=1e-6, rtol=0)
    verify_c2(c2, smoke, seeds, lams, c1["cells"])
    print("Verified C1 and C2", len(c1["cells"]), len(c2["cells"]), "cells, max discrepancy", worst,
          "peak reserved", [d["peak_reserved_bytes"] for d in (c1,c2)])


if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "2" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        13_000_000_000 / torch.cuda.get_device_properties(0).total_memory)
    verify(args.smoke)
