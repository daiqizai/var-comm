"""Complete-case verification, image-cluster inference and compact tables for V3.1."""
import functools
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import linalg, special, stats
import torch

import step2_eval as ev
import run_step2_multiseed_suite as suite
from step2_eval import ch, s1, v, om, fc, W, Z, H, R, G, CTX, BLIND, GH, HH, CORE, KODAK, EXT, COCO

ROOT, CACHE = suite.ROOT, suite.CACHE
JSON = ROOT/"results/results_v3_multiseed_complete.json"
MD = ROOT/"results/v3_multiseed_tables.md"
B = 9999
NAMES = {W: "Chu-WLDA", Z: "ZC-WLDA", H: "Chu-ICL", R: "RawZC-ICL", G: "RawGauss-ICL",
         CTX: "Context", BLIND: "NoContext", GH: "Gauss-DR", HH: "ChuICL-DR"}
PAIRS = [(W, x) for x in (Z, H, R, G, "LMMSE", "WLDA", "BPG_EVM_clip12")] + [
    (CTX, x) for x in (BLIND, GH, HH, W)]


def name(tag):
    return NAMES.get(tag, tag)


@functools.lru_cache(None)
def weights(n):
    return np.random.default_rng(20261223).multinomial(n, np.full(n, 1/n), size=B).astype(float)/n


def inference(x):
    """BCa for a sample mean. The leave-one-out influence is proportional to x - mean."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mu = x.mean()
    if np.ptp(x) == 0:
        return [mu]*4, float(mu == 0)
    d = x-mu
    acceleration = (d**3).sum()/(6*(d@d)**1.5)
    centered = weights(n)@d
    tol = 32*np.finfo(float).eps*max(1., np.abs(x).max())
    rank = ((centered < -tol).sum()+.5*(np.abs(centered) <= tol).sum())/B
    z0 = special.ndtri(np.clip(rank, .5/B, 1-.5/B))
    z = z0 + special.ndtri([.025, .975])
    lo, hi = np.quantile(centered, special.ndtr(z0+z/(1-acceleration*z)))+mu
    se = x.std(ddof=1)/math.sqrt(n)
    half = stats.t.ppf(.975, n-1)*se
    return [lo, hi, mu-half, mu+half], 2*special.stdtr(n-1, -abs(mu/se))


def holm(p):
    p = np.asarray(p, float)
    order = p.argsort()
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return out


def descriptive(x):
    # axis 0 = training seeds, after averaging channel draws and images
    values = np.asarray(x, float).reshape(len(x), -1).mean(1)
    return [values.mean(), values.std(ddof=1), *values] if len(x) > 1 else [values[0]]


def summary(x):
    # Shape [training seed, image]. Fixed references have one row.
    return descriptive(x)+inference(x.mean(0))[0]


def compact(obj):
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(obj):
            raise ValueError(obj)
        return float(f"{obj:.7g}")
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): compact(x) for k, x in obj.items()}
    if isinstance(obj, (tuple, list, np.ndarray)):
        return [compact(x) for x in obj]
    return obj


def verify_training():
    hashes = {}
    cal = None
    for tag in suite.ARMS:
        hashes[name(tag)] = []
        for i in range(3):
            path = suite.checkpoint(tag, i)
            blob = torch.load(path, map_location="cpu", weights_only=True)
            meta = blob["manifest"]
            head = tag in suite.BASE
            assert meta["steps"] == (1600 if head else 2200) == meta["history"][-1]["step"]
            assert meta["seed"] == suite.seed(tag, i) and meta["name"] == tag
            assert meta["train_size"] == 15500 and meta["batch_size"] == 16
            assert meta["sources"] == suite.provenance()
            assert all(np.isfinite(row["loss"]) for row in meta["history"])
            assert all(t.isfinite().all() for t in blob["tensors"].values())
            cal = cal or meta["calibration"]
            assert cal == meta["calibration"] and cal["n"] == 500
            if head:
                assert meta["base_sha256"] == ev.digest(suite.checkpoint(suite.BASE[tag], i))
                assert meta["fm_loss"] == 0 and meta["flow_steps"] == 1 and meta["lora_rank"] == 24
                assert meta["context"] == (tag == CTX)
            hashes[name(tag)].append(ev.digest(path))
    assert len({x for a in hashes.values() for x in a}) == 27
    return dict(seeds=suite.SEEDS_TRAIN, head_seeds=suite.SEEDS_HEAD, base_steps=2200, head_steps=1600,
                calibration=cal, hashes=hashes, paired_bases={name(t): name(b) for t, b in suite.BASE.items()})


def data_audit():
    train, val = fc.load_imagenet_train_val()
    ext = fc.load_imagenet_ext200()[0]
    coco = fc.load_coco256_val200()[0]
    kodak = fc.load_kodak24_fullres()[1]
    sets, result = [], {}
    for label, data in zip(("train", "validation", KODAK, EXT, COCO), (train, val, kodak, ext, coco)):
        digests = [hashlib.sha256(np.ascontiguousarray(x)).digest() for x in data]
        overlap = sum(len(set(digests) & prior) for prior in sets)
        if overlap:
            raise ValueError((label, "pixel overlap", overlap))
        sets.append(set(digests))
        result[label] = dict(n=len(data), overlap=overlap, ordered_pixel_digest=hashlib.sha256(b"".join(digests)).hexdigest())
    return result


def fisher(records, i):
    with np.load(CACHE/f"lda_{i}.npz") as f:
        assert str(f["fingerprint"]) == ev.fingerprint(ev.Cell(KODAK, "C1", W, i))
        train = f["features"].astype(float)
    assert train.shape == (5, 500, 128)
    means = train.mean(1)
    center = means.mean(0)
    within = np.cov((train-means[:, None]).reshape(-1, 128).T)
    between = np.cov(means.T)
    # Regularized Fisher axes, descending eigenvalue order and deterministic signs.
    lam, axes = linalg.eigh(between, within+1e-5*within.trace()/128*np.eye(128))
    axes = axes[:, -1:-4:-1]
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(3)])
    centroids = (means-center)@axes
    test = np.stack([records[ev.Cell(KODAK, c, W, i)]["c_global"].reshape(-1, 128) for c in CORE])
    xyz = (test-center)@axes
    pred = ((xyz[:, :, None]-centroids)**2).sum(-1).argmin(-1)
    confusion = np.stack([np.bincount(row, minlength=5) for row in pred])
    np.savez(CACHE/f"projection_{i}.npz", axes=axes, center=center, xyz=xyz)
    return dict(eigenvalues=lam[:-4:-1], val_centroids=centroids, kodak_centroids=xyz.mean(1),
                frame_accuracy=confusion.trace()/confusion.sum(), confusion=confusion)


def pilots():
    rows = {}
    for tag, zc, ramp in [(W, False, False), ("Ramp", False, True), (Z, True, False)]:
        p = v.pilots(zc, 4, torch.device("cpu"), ramp)
        t = torch.fft.ifft(p, dim=0, norm="ortho")
        pwr = t.abs().square()
        resid = torch.fft.fft(s1.nonlinear(t, "Rapp", 1), dim=0, norm="ortho")-s1.nonlinear(p, "Rapp", 1)
        rows[name(tag)] = dict(max_column_papr_db=float(10*torch.log10((pwr/pwr.mean(0)).max())),
                               modulus_error=float((t.abs()-p.abs()).abs().max()), rapp_error=float(resid.abs().max()))
    assert rows[name(W)]["modulus_error"] < 1e-6 and rows[name(W)]["rapp_error"] < 1e-6
    return rows


def reference_results():
    import step2_reference as ref
    folder = ref.OUT
    inputs = json.loads((folder/"inputs.json").read_text())
    assert inputs["draws"] == ch.DRAWS and inputs["checkpoint"] == ev.sources()["official"]
    version = (folder/"torch_version").read_text()
    assert version.startswith("1.12.1")
    result = dict(reference=version, current=str(torch.__version__), source=v.sha(ref.__file__))
    for ds in ch.DRAWS:
        with np.load(folder/f"metrics_{ds}.npz") as f, np.load(folder/f"masks_{ds}.npz") as m:
            assert str(f["source"]) == result["source"]
            scores = f["scores"]
            n = 24 if ds == KODAK else 200
            assert scores.shape == (len(ch.DRAWS[ds]), n, 6) and m["masks"].shape == (n, 32)
            assert np.isfinite(scores).all()
            identical = (m["masks"] == fc.SWIN_NESTED_96[:32]).all(-1)
            result[ds] = dict(mean_cutoff_ties=m["ties"].mean(), identical_to_nested=int(identical.sum()), n=n,
                              scores=[summary(x[None]) for x in scores.mean(0).T])
    return result


def aggregate(records):
    groups = {}
    for cell, data in records.items():
        groups.setdefault(cell._replace(i=0), []).append(data)
    core, sweeps, alpha, headers, gates, digital = {}, {}, {}, {}, {}, {}
    samples = {}
    for key, group in groups.items():
        ds, c, tag, _, k, r, a = key
        t = name(tag)
        mat = np.stack([d["scores"] for d in group]).astype(float).mean(1)
        assert len(mat) == (1 if tag in ev.STATIC or tag in s1.DIGITAL else 3)
        rows = [summary(x) for x in mat.transpose(2, 0, 1)]
        label = c if (k, r) == (32, 4) else f"{c}_k{k}_R{r}"
        if tag in ev.AGC:
            counts = np.stack([d["header_errors"] for d in group]).reshape(3, -1)
            n = counts.shape[1]
            entries = [dict(errors=int(row.sum()), trials=n, her=row.mean(),
                            rule3_95=3/n if not row.any() else None) for row in counts]
            headers.setdefault(ds, {}).setdefault(c, {})[tag] = dict(psnr=rows[0], frames=entries)
        elif a != 1.:
            alpha.setdefault(c, {})[str(a)] = rows
        elif key.full:
            core.setdefault(ds, {}).setdefault(c, {})[t] = rows
            samples[ds, c, tag] = mat
        else:
            sweeps.setdefault(label, {})[t] = rows[0]
        if tag == W:
            gate = np.stack([d["g_wl"] for d in group])
            blend = np.stack([d["smoothing"] for d in group])
            gates.setdefault(ds, {})[label] = [descriptive(x) for x in (gate, gate > 0, gate >= 1, blend)]
        if tag in s1.DIGITAL:
            digital.setdefault(ds, {}).setdefault(label, {})[t] = float(np.mean(group[0]["outage"]))
    reference = reference_results()
    for ds in ch.DRAWS:
        core[ds]["C1"]["Dynamic112"] = reference[ds]["scores"]
    for c in CORE:
        alpha[c]["0"] = core[KODAK][c][name(W)]
        alpha[c]["1"] = core[KODAK][c][name(CTX)]
    deltas, families = {}, {}
    for ds in ch.DRAWS:
        for c in CORE:
            for t1, t2 in PAIRS:
                d = samples[ds, c, t1]-samples[ds, c, t2]
                series = []
                for j, x in enumerate(d.transpose(2, 0, 1)):
                    cis, p = inference(x.mean(0))
                    row = [x.mean(), *cis, p]
                    series.append(row)
                    family = ("distortion" if t1 == W else "perception", j)
                    families.setdefault(family, []).append(row)
                deltas.setdefault(ds, {}).setdefault(c, {})[name(t1)+" − "+name(t2)] = series
    for family in families.values():
        for item, q in zip(family, holm([row[-1] for row in family])):
            item.append(q)
    def curve(tag, prefix):
        return np.array([sweeps[prefix+str(x)][name(tag)][0] for x in ch.SWEEPS[prefix]])
    compare = {}
    for tag in (W, "WLDA", CTX):
        for prefix in ("IRR", "Saleh"):
            values = curve(tag, prefix)
            compare[name(tag)+"_"+prefix] = dict(strictly_increasing=bool((np.diff(values)>0).all()),
                                                  minimum_increment=np.diff(values).min())
    def paired_sweep(first, second):
        images = np.stack([(records[ev.Cell(KODAK, *first, i)]["scores"][..., 0].astype(float)
                            - records[ev.Cell(KODAK, *second, i)]["scores"][..., 0]).mean(0)
                           for i in range(3)])
        return summary(images)
    compare["WLDA_IRR24_minus_IRR20"] = paired_sweep(("IRR24", "WLDA"), ("IRR20", "WLDA"))
    compare["OFDM_Chu_minus_Ramp"] = paired_sweep(("OFDM_Rapp", W), ("OFDM_Rapp", "Ramp"))
    compare["OFDM_Chu_minus_Ramp_dB"] = sweeps["OFDM_Rapp"][name(W)][0]-sweeps["OFDM_Rapp"]["Ramp"][0]
    for ds in ch.DRAWS:
        compare[ds] = dict(C5_smoothing_above_090=gates[ds]["C5"][3][0] > .9,
                           C4_smoothing_below_002=gates[ds]["C4"][3][0] < .02)
    c1 = {}
    for ds in ch.DRAWS:
        stages = ["Dynamic112", "Nested", "Official_genie", "Official_LMMSE", "LMMSE", name(W)]
        means = [core[ds]["C1"][t][0][0] for t in stages]
        c1[ds] = dict(stages=stages, adjacent_dB=np.diff(means), reference_minus_proposed_dB=means[0]-means[-1],
                      tuned_genie_minus_LMMSE_dB=core[ds]["C1"]["Tuned_genie"][0][0]-means[-2])
    return dict(reference=reference, C1_gap=c1, core=core, paired=deltas, sweeps=sweeps, alpha=alpha, agc=headers, gates=gates,
                digital_outage_pct=digital, empirical_checks=compare)


def table(lines, columns, rows):
    lines.extend(["", "| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)])
    for row in rows:
        assert len(columns) == len(row)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def fmt(row):
    return f"{row[0]:.5f} ± {row[1]:.5f}" if len(row) == 9 else f"{row[0]:.5f}"


def markdown(result):
    core = result["core"]
    checks = result["empirical_checks"]
    sweep = result["sweeps"]
    primary = name(W)
    ctx = name(CTX)
    lines = ["# Step 2 · V3.1 multiseed benchmark", "",
             "## Findings", ""]
    for c in CORE:
        a = result["paired"][KODAK][c]["Chu-WLDA − Chu-ICL"][0]
        lines.append(f"- Kodak {c} PSNR was {fmt(core[KODAK][c][primary][0])} dB. "
                     f"Chu-WLDA minus Chu-ICL was {a[0]:+.4f} dB "
                     f"(95% BCa [{a[1]:.4f}, {a[2]:.4f}], Holm p = {a[6]:.4g}).")
    lines += ["", f"With OFDM Rapp, replacing the coherent ramp by Chu at inference changed "
              f"PSNR by {checks['OFDM_Chu_minus_Ramp_dB']:+.4f} dB. "
              "The pilot identity is exact for a memoryless radial PA. The image gain depends on the receiver, "
              "the payload and the channel. The ramp uses the Chu-trained network without retraining.", ""]
    for prefix, tag in [("IRR", "WLDA"), ("Saleh", primary)]:
        diff = checks[tag+"_"+prefix]["minimum_increment"]
        lines += [f"{tag} {prefix} {'increased at every point' if diff > 0 else 'was not strictly increasing'}. "
                  f"The smallest adjacent PSNR change was {diff:+.5f} dB.", ""]
    dip = checks["WLDA_IRR24_minus_IRR20"]
    wave_delta = checks["OFDM_Chu_minus_Ramp"]
    lines += [f"The standalone WLDA change from IRR20 to IRR24 was {fmt(dip)} dB. "
              f"The paired 95% BCa interval was [{dip[5]:.5f}, {dip[6]:.5f}] dB "
              f"and the paired t interval was [{dip[7]:.5f}, {dip[8]:.5f}] dB. "
              f"The OFDM Chu-minus-ramp paired 95% BCa interval was "
              f"[{wave_delta[5]:.5f}, {wave_delta[6]:.5f}] dB. "
              "These two sweep contrasts are descriptive and outside the primary Holm families.", ""]
    lines += ["## Protocol", "",
              "C1 is AWGN at 10 dB. C2 is Rapp at 12 dB and 1 dB IBO. C3 is Middleton-A at 8 dB. "
              "C4 is I/Q imbalance with subband phase jitter at 10 dB. C5 is multipath at 4 dB with 13 dB nominal CQI.",
              "", "The five distortion arms ran for 2,200 updates each at training seeds 20261234–20261236. "
              "All four perceptual heads ran for 1,600 updates each at paired seeds 20261241–20261243 "
              "with a frozen base, rank-24 decoder LoRA, one refinement pass, zero flow matching loss and AlexNet LPIPS. "
              "Only Context receives operator tokens and learned uncertainty. All thresholds use the 500 validation images.",
              "", "Each trained row shows the mean ± sample SD across three training seeds. Fixed references have a single estimate. "
              "WLDA uses the learned Chu-WLDA backbone with its analytical anchor alone. "
              "LMMSE and Tuned_genie use the historical domain-randomized meta-LMMSE backbone. "
              "Official_LMMSE uses pretrained weights without fine-tuning. The primary budget is k = 32, CBR = 1/48, R = 4.",
              "", "The primary protocol assumes protected 10-bit frame AGC. The appendix charges one extra symbol per subband. "
              "Dynamic and Nested are idealized unsignaled-mask/gain AWGN references. Genies know the physical state and noise law. "
              "ZC_Bussgang corrects the ZC estimate using known PA gain and Gaussian distortion power.",
              "", "Digital results use cached BPG ladders, four NR blocks per frame, all 27 MCSs and a 1.15 dB margin. "
              "Pilot and EVM use a separate public sounding frame, with detector limits ±50 and ±12. Both use stale CQI in C5. "
              "The oracle maximizes PSNR among successful MCSs with the clipped detector. Outages reconstruct gray 0.5. "
              "CPU digital simulations share a draw within each MCS comparison. Their RNG differs from the CUDA analog RNG.",
              "", "## Primary results"]
    for ds, draws in ch.DRAWS.items():
        lines += ["", f"### {ds}", "", f"Draws {', '.join(map(str, draws))}. "
                  + ("Full resolution." if ds == KODAK else "256 × 256 pixels.")]
        table(lines, ["Channel", "Receiver", *ev.METRICS, ev.TASK[ds]],
              ([c, t, *map(fmt, rows)] for c, methods in core[ds].items() for t, rows in methods.items()))
    lines += ["## C1 gap decomposition", "",
              "Successive differences are descriptive. Puncturing also changes normalization, AGC and equalization. "
              "Training changes the backbone. The two genie branches show the sensitivity to CSI separately."]
    lines += ["Dynamic112 runs the original dynamic selection in PyTorch 1.12.1. Dynamic runs it in the "
              "current PyTorch version. The cutoff is heavily tied, so sort order can change the actual transmitted "
              "support. The gap below uses Dynamic112 as the reference. The same draw IDs do not guarantee identical "
              "CUDA noise across versions.", ""]
    table(lines, ["Dataset", "Mean cutoff ties (1.12)", "Same support as nested", "Dynamic112", "Dynamic", "Nested"],
          ([ds, result["reference"][ds]["mean_cutoff_ties"],
            f"{result['reference'][ds]['identical_to_nested']} / {result['reference'][ds]['n']}",
            *[fmt(core[ds]["C1"][t][0]) for t in ("Dynamic112", "Dynamic", "Nested")]] for ds in ch.DRAWS))
    chain = ["Dynamic112", "Nested", "Official_genie", "Official_LMMSE", "LMMSE", primary]
    for ds in ch.DRAWS:
        lines.append(f"### {ds}")
        c1 = core[ds]["C1"]
        table(lines, ["Reference", "PSNR", "Change from previous (dB)"],
              ([t, fmt(c1[t][0]), f"{c1[t][0][0]-c1[chain[j-1]][0][0]:+.5f}" if j else "reference"]
               for j, t in enumerate(chain)))
        lines += [f"Tuned_genie reached {fmt(c1['Tuned_genie'][0])} dB. "
                  f"The dynamic-to-Chu gap was {c1['Dynamic112'][0][0]-c1[primary][0][0]:+.5f} dB.", ""]
    lines += ["## Matched inference", "",
              "For each image we average draws and seeds before differencing. The unit is an image, with n = 24 or 200. "
              "BCa uses 9,999 image resamples and delete-one acceleration. Student intervals and two-sided p-values "
              "use n − 1 degrees of freedom. Holm adjustment covers all channels, datasets and contrasts per metric slot "
              "within distortion (105 tests) or perception (60 tests). The sixth slot pools dataset-specific task metrics. "
              "Intervals condition on these trained seeds. Lower LPIPS and DISTS are better. "
              "The JSON provides every contrast on all six metrics and every per-seed estimate."]
    rows = []
    for ds in ch.DRAWS:
        for c, entries in result["paired"][ds].items():
            for pair, values in entries.items():
                for j in ([0] if pair.startswith(primary) else [2, 3, 4]):
                    d, lo, hi, l, u, p, q = values[j]
                    rows.append([ds, c, pair, ev.METRICS[j], f"{d:+.6f}", f"[{lo:.6f}, {hi:.6f}]",
                                 f"[{l:.6f}, {u:.6f}]", f"{p:.4g}", f"{q:.4g}"])
    table(lines, ["Dataset", "Channel", "First − second", "Metric", "Δ", "BCa 95%", "t 95%", "p", "Holm p"], rows)
    lines += ["## Kodak sweeps", "", "Values are PSNR in dB across the same five draws. "
              "Every trained method uses three seeds. The scalar sweeps change one parameter at a time."]
    main_tags = [primary, "WLDA", name(Z), name(H), name(R), name(G), ctx, "LMMSE", *s1.DIGITAL]
    for family, values in ch.SWEEPS.items():
        names = main_tags+(["ZC_Bussgang"] if family in ("Rapp", "Saleh") else [])
        lines.append(f"### {family}")
        rows = []
        for x in values:
            label = family+str(x)
            if label in ch.ALIAS:
                cells = {t: row[0] for t, row in core[KODAK][ch.ALIAS[label]].items()}
            else:
                cells = sweep[label]
            rows.append([x, *[fmt(cells[t]) for t in names]])
        table(lines, [family, *names], rows)
    lines += ["Stale CQI changes the nominal SNR only, keeping the multipath link at 4 dB. "
              "Saleh has unit small-signal gain and is evaluated at 12 dB. "
              "Drift applies a linear phase ramp over the 256 symbols at 10 dB.", ""]
    for t in [primary, "WLDA", name(H), name(R), "LMMSE"]:
        loss = core[KODAK]["C1"][t][0][0]-sweep["drift45"][t][0]
        lines.append(f"- {t} lost {loss:.4f} dB at 45° relative to zero drift.")
    lines += ["", "A pilot prefix samples only the start of this drift. These experiments do not establish "
              "intra-block tracking or robustness to general oscillator dynamics.", "", "### Waveform comparison"]
    wave = [primary, "Ramp", name(Z)]
    table(lines, ["Waveform", *wave], ([c, *[fmt(core[KODAK][c][t][0] if c in CORE and t != "Ramp"
                      else sweep[c][t]) for t in wave]] for c in ("C2", "OFDM_Rapp", "OFDM_IQ")))
    lines += ["OFDM uses the unitary 16-point IFFT, memoryless Rapp and FFT. OFDM I/Q couples k to −k modulo 16. "
              "C2 is the single-carrier sub-block reference. No CP, synchronization or channel coding overhead is implied."]
    table(lines, ["Pilot", "Worst column PAPR (dB)", "Modulus error", "PA commutation error"],
          ([t, *[f"{x:.6g}" for x in a.values()]] for t, a in result["pilots"].items()))
    lines += ["### Gate and smoothing"]
    table(lines, ["Dataset", "Channel", "Gate mean", "Active fraction", "Saturated fraction", "Smoothing"],
          ([ds, c, *[f"{row[0]:.6f}" for row in data]] for ds, grid in result["gates"].items()
           for c, data in grid.items() if c in CORE or c.startswith("IRR")))
    lines += ["### Rate and pilot budget", "", "k = 32, 64 and 96 correspond to 1/48, 1/24 and 1/16."]
    table(lines, ["Channel", "k", "R", *main_tags],
          ([c, k, r, *[fmt(core[KODAK][c][t][0] if (k, r)==(32, 4) else sweep[f"{c}_k{k}_R{r}"][t])
                        for t in main_tags]] for c in CORE for k, r in ((32, 4), *ch.RATES)))
    lines += ["### Distortion–perception trajectory", "", "α = 0 uses the frozen distortion base. α = 1 is Context."]
    table(lines, ["Channel", "α", *ev.METRICS, "DINOv2"],
          ([c, a, *map(fmt, result["alpha"][c][a])] for c in CORE for a in ("0", "0.25", "0.5", "0.75", "1")))
    lines += ["## Digital outage (%)"]
    table(lines, ["Dataset", "Condition", *s1.DIGITAL],
          ([ds, c, *[f"{m[t]:.3f}" for t in s1.DIGITAL]]
           for ds, entries in result["digital_outage_pct"].items() for c, m in entries.items()))
    lines += ["## Analytical PA calibration", "",
              "For exponential unit-mean payload power, the Bussgang coefficient is E[U g(U)]. "
              "The normalized Saleh gain uses t = U / 10^(IBO/10) and "
              "g = exp(j (4.0033/1.1517) t / (1 + (9.1040/1.1517) t)) / (1 + t). "
              "Frame AGC absorbs the static gain. LS MSE sums squared bias, sampling variance and the pilot noise term."]
    table(lines, ["PA_IBO", "Pilot", "Absolute bias", "Variance", "MSE noiseless", "MSE at 12 dB"],
          ([law, t, *[f"{row[k]:.7g}" for k in ("abs_bias", "sampling_variance", "mse_noiseless", "mse_12dB")]]
           for law, part in result["theory"]["PA"].items() for t, row in part["pilots"].items()))
    lines += ["## Latency", "", "Synchronized FP32 wall time in ms, median over 40 repetitions after 10 warmups. "
              "One fixed frame, 4 pilots per subband, with inverse scrambling and all payload tiles decoded. "
              "The scripted path compiles wl_anchor as a TorchScript function. Kernel fusion depends on the backend. "
              "Graph timings exclude construction and transfers. The JSON also records p90 and graph parity errors."]
    keys = ("equalizer_eager_ms", "equalizer_graph_ms", "full_rx_eager_ms", "full_rx_graph_ms")
    table(lines, ["Payload", "Method", *keys], ([n, name(t), *[f"{a[k]:.4f}" for k in keys]]
          for n, methods in result["latency"]["lengths"].items() for t, a in methods.items()))
    lines += ["## Three-dimensional Fisher diagnostic", "",
              "The regularized within-class covariance and five channel centroids are fitted on validation frames. "
              "The three leading discriminants project the 128-dimensional c_global. Nearest-centroid accuracy is "
              "descriptive on Kodak frames. It is not an additional receiver input. Signs and axes are seed specific."]
    table(lines, ["Seed", "Channel", "Kodak LD1", "LD2", "LD3", "Correct / frames"],
          ([suite.SEEDS_TRAIN[i], c, *[f"{x:.4f}" for x in row["kodak_centroids"][j]],
            f"{row['confusion'][j][j]} / {sum(row['confusion'][j])}"]
           for i, row in enumerate(result["fisher"]) for j, c in enumerate(CORE)))
    lines += ["## Appendix · In-band 10-bit AGC", "",
              "Sixteen QPSK symbols replace one payload column, leaving 251 data symbols per subband. "
              "Soft BCH uses uncertainty-weighted correlation and hard BCH uses nearest Hamming distance. "
              "Rep3 repeats five symbols three times with one padding symbol and soft combining. "
              "Each entry shows failed headers over frames for seeds 1, 2 and 3. The nominal 95% rule of three "
              "upper bound 3/n applies only to zero failures, separately per seed. It assumes independent trials. "
              "Shared images and draws can induce dependence, so the three seeds are never pooled for this bound."]
    table(lines, ["Dataset", "Channel", "Decoder", "PSNR", "Seed 1", "Seed 2", "Seed 3", "3/n if zero"],
          ([ds, c, t, fmt(d["psnr"]), *[f"{a['errors']}/{a['trials']}" for a in d["frames"]],
            f"{3/d['frames'][0]['trials']:.6f}" if any(a["errors"]==0 for a in d["frames"]) else "inapplicable"]
           for ds, grid in result["agc"].items() for c, modes in grid.items() for t, d in modes.items()))
    return "\n".join(lines)+"\n"


def main():
    expected = list(ev.cells())
    missing = [c.path.name for c in expected if not c.path.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} missing cells, first {missing[0]}")
    assert len(set(expected)) == len(expected)
    records = {cell: ev.read(cell) for cell in expected}
    timing = json.loads((CACHE/"latency.json").read_text())
    assert timing["sources"] == ev.sources()
    assert timing["graphs_sha"] == v.sha(Path(ev.__file__).with_name("run_step1_cuda_graphs.py"))
    assert all(timing["models"][t] == ev.digest(suite.checkpoint(t, 0)) for t in (H, W))
    assert set(timing["lengths"]) == {"252", "508", "1020"}
    result = dict(status="COMPLETE", cells=len(records), sources=ev.sources(),
                  report_sha=v.sha(__file__), data=data_audit(), training=verify_training(),
                  methods={name(t): t for t in suite.ARMS}, channel_draws=ch.DRAWS,
                  conditions=s1.SUITE, sweep_axes=ch.SWEEPS, reuse=ch.ALIAS, rates=ch.RATES,
                  metrics=[*ev.METRICS, ev.TASK],
                  schema=dict(core="dataset/channel/arm/metric; alpha = Kodak Context, sweeps = Kodak PSNR",
                              summary="mean, sample SD, seed1, seed2, seed3, BCa lo/hi, t lo/hi; fixed rows omit SD and seeds",
                              paired="first minus second, BCa lo/hi, paired t lo/hi, two-sided p, Holm p",
                              inference="95%, average draws and seeds within image, BCa 9999 replicates RNG 20261223. "
                              "Holm per metric slot and lead arm across comparators, channels and sets.",
                              gates="gate, fraction positive, fraction saturated, smoothing; summary without intervals"),
                  theory=ch.theory(), pilots=pilots(), fisher=[fisher(records, i) for i in range(3)],
                  latency=timing, **aggregate(records))
    result = compact(result)
    blob = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n"
    if len(blob.encode()) >= 400000:
        raise ValueError(f"Summary too large ({len(blob.encode())} bytes)")
    text = markdown(json.loads(blob))
    for dst, content in ((JSON, blob), (MD, text)):
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(content)
        assert tmp.read_text() == content
        tmp.replace(dst)
    print("Verified", len(records), "cells,", len(blob.encode()), "bytes", result["empirical_checks"])


if __name__ == "__main__":
    main()
