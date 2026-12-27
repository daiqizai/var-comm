"""Calibration, receiver-only interventions, and center-crop scoring."""
import json
from time import monotonic

import cv2
import numpy as np

SIGMAS = ("0.10", "0.20", "0.30", "0.00", "0.00_t10")
THRESHOLDS = (-100, -40, -10, -3, 0, 3, 10, 40, 100)
BETAS = (0., .15, .30, .50, .75, 1.)


def receiver(op, y, prior, bil, sigma, image_id):
    """Return a receiver function of the cutoff and score ordering only."""
    rp, rb = op.response(prior), op.response(bil)
    candidates = (rp > op.threshold(rp)) & (rb <= op.threshold(rb))
    n, cc, boxes, _ = cv2.connectedComponentsWithStats(candidates.astype("uint8"), connectivity=8)
    # In the noiseless limit the sign of the energy difference determines the decision.
    delta = (((y.astype(float)-bil)**2-(y.astype(float)-prior)**2).sum(2))
    scores = np.full(n, np.inf)
    shape = np.ones((5, 5), np.uint8)
    for label, (x, z, w, h, area) in enumerate(boxes[1:].tolist(), 1):
        region = np.s_[max(0, z-2):z+h+2, max(0, x-2):x+w+2]
        patch = cv2.dilate((cc[region] == label).astype("uint8"), shape).astype(bool)
        energy = delta[region][patch].sum()
        scores[label] = energy/(2*sigma*sigma) if sigma else np.sign(energy)*1e10
    shuffled = scores.copy()
    np.random.default_rng([4004, int(image_id), 2]).shuffle(shuffled[1:])

    def apply(cut, perm=False):
        bad = (shuffled if perm else scores) < cut
        fallback = cv2.dilate(bad[cc].astype("uint8"), shape).astype(bool)
        return np.where(fallback[..., None], bil, prior)
    return apply, n-1


def close(img, k, direction):
    kernel = {"disk": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
              "horizontal": np.ones((1, k), np.uint8),
              "vertical": np.ones((k, 1), np.uint8)}[direction]
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)


def errors(op, img, a):
    p = np.asarray(op.connectivity(op.response(img), a["pairs"]), bool)
    t = np.asarray(a["truth"]["1.0"], bool)
    return [int((~p & t).sum()), int((p & ~t).sum())]


def tune(h, y, out, rows, cfg, gates):
    filters = [cfg["bilateral"], dict(spatial=1.2, color=.6, alpha=1.),
               dict(spatial=2.5, color=1., alpha=1.)]
    grid = [dict(bilateral=f, k=k, direction=d, beta=b)
            for f in filters for k in (3, 5) for d in ("disk", "horizontal", "vertical")
            for b in BETAS if b or (k == 3 and d == "disk")]

    def one(i):
        a = rows[i]["anchors"]
        target = errors(h.op, out["gamma1"][i], a)
        scores = [errors(h.op, gates[i](t), a) for t in THRESHOLDS]
        bases = [h.bilateral(y[i:i+1], f)[0] for f in filters]
        morph = []
        for p in grid:
            v = bases[filters.index(p["bilateral"])]
            if p["beta"] == .15:
                closed = close(v, p["k"], p["direction"])
            pred = h.old.blend(v, closed, p["beta"]) if p["beta"] else v
            morph.append(errors(h.op, pred, a))
        return [target]+scores+morph
    counts = np.sum(list(h.POOL.map(one, range(len(rows)))), axis=0)
    denom = sum(len(r["anchors"]["pairs"])//2 for r in rows)
    target, scores, morph = counts[0], counts[1:1+len(THRESHOLDS)], counts[1+len(THRESHOLDS):]
    def rates(v):
        return dict(FNR=float(v[0]/denom), FPR=float(v[1]/denom))
    cut = min(range(len(scores)), key=lambda j: (sum(scores[j]), scores[j, 1], j))
    best = min(range(len(grid)), key=lambda j: (abs(morph[j, 0]-target[0]), morph[j, 1], j))
    frontier = [dict(**p, **rates(v)) for p, v in zip(grid, morph)
                if not ((morph <= v).all(1) & (morph < v).any(1)).any()]
    cfg.update(tau_llr=THRESHOLDS[cut], morphology=grid[best], cal_target=rates(target),
               cal_match=rates(morph[best]), cal_frontier=frontier, n_morph=len(grid),
               cal_llr=[dict(tau=t, **rates(v)) for t, v in zip(THRESHOLDS, scores)])


def calibrate_missing(h, model, x, y, masks, rows):
    # Reuse the selected predictions and latents from the R003 search.
    cached = []
    class Search:
        distance = model.distance

        def predict(self, yb, size, steps):
            z = model.encode(yb)
            latents = {}
            cached.append((z, latents))
            for t in steps:
                latent = model.step(z, t)
                latents[t] = latent
                yield t, model.decode(latent)
    grid, prior, choice = h.old.search(Search(), x, y, h.SIZE, (10, 25)+h.old.STEPS)
    learned = h.old.blend(y, prior, h.ETA)
    target = h.old.background_mean((x.astype(float)-y)**2-(x.astype(float)-learned)**2, masks).mean()
    params = h.old.tune(x, y, masks, rows, target, h.BIL)
    return dict(t=choice["t"], bilateral=params, grid=grid, source="R003 search on dev_cal"), cached


def measure(h, model, x, masks, rows, key, outputs, norms, components):
    for i, r in enumerate(rows):
        r["conditions"][key] = dict(residual_norm=norms[i], perm_norm=norms[i],
                                    candidates=components[i], arms={})
    for arm, v in outputs.items():
        d = h.old.mse(x, v)
        bg = h.old.background_mean((x.astype(float)-v)**2, masks)
        lp = np.concatenate([model.distance(x[b], v[b]) for b in h.old.batches(len(x))])
        def score(i):
            a = rows[i]["anchors"]
            bits = h.op.connectivity(h.op.response(v[i]), a["pairs"])
            return dict(conn=bits, mse=float(d[i]), bg_mse=float(bg[i]), lpips=float(lp[i]))
        for r, s in zip(rows, h.POOL.map(score, range(len(rows)))):
            r["conditions"][key]["arms"][arm] = s


def core(h, model, bundle, settings, fit):
    full, noise, rows, masks = bundle
    x = full[:, :256, :256].copy()
    ids = [r["image_id"] for r in rows]
    clean = []
    for key in SIGMAS:
        sigma = key[:4]
        y = h.old.observe(x, ids, sigma)
        if not np.array_equal(y, np.clip(x+float(sigma)*noise[:, :256, :256], 0, 1)):
            raise ValueError("unaligned phase field")
        cached = None
        if fit:
            if sigma in h.LOCK["settings"]:
                prev = h.LOCK["settings"][sigma]
                cfg = dict(t=prev["t"], bilateral=prev["filters"][h.BIL], source="R003 lock")
            elif sigma == "0.00":
                cfg = dict(t=10 if key.endswith("t10") else settings["0.10"]["t"],
                           bilateral=settings["0.10"]["bilateral"], source="clean uses 0.10 filter")
            else:
                cfg, cached = calibrate_missing(h, model, x, y, masks, rows)
            settings[key] = cfg
        cfg = settings[key]
        outputs = []
        norms = []
        before = model.nfe
        for j, b in enumerate(h.old.batches(len(x))):
            if key.endswith("t10"):
                z, raw = clean[j]
            else:
                z = cached[j][0] if cached else model.encode(y[b])
                raw = model.decode(z)
                if sigma == "0.00":
                    clean.append((z, raw))
            latent = cached[j][1][cfg["t"]] if cached else model.step(z, cfg["t"])
            out, norm = model.family(y[b], ids[b], z, latent, raw)
            outputs.append(out)
            norms.extend(norm)
        if model.nfe-before != (0 if cached else len(x)):
            raise ValueError("unexpected NFEs")
        out = {k: np.concatenate([v[k] for v in outputs]) for k in outputs[0]}
        out["bilateral"] = bil = h.bilateral(y, cfg["bilateral"])
        gates, components = zip(*(receiver(h.op, y[i], out["gamma1"][i], bil[i], float(sigma), ids[i])
                                  for i in range(len(x))))
        if fit:
            tune(h, y, out, rows, cfg, gates)
        p = cfg["morphology"]
        base = h.bilateral(y, p["bilateral"])
        closed = np.stack([close(v, p["k"], p["direction"]) for v in base])
        out["bilat_morph_frontier"] = h.old.blend(base, closed, p["beta"])
        for name, perm in [("local_likelihood_gate", False), ("shuffled_likelihood_gate", True)]:
            out[name] = np.stack([gate(cfg["tau_llr"], perm) for gate in gates])
        measure(h, model, x, masks, rows, key, out, norms, components)
        print("cal" if fit else "eval", key, cfg["t"], cfg["tau_llr"], cfg["cal_match"],
              "sample NFE", model.nfe, flush=True)
    return rows


def experiment(h, a, model, data):
    root = h.RAW
    old = h.old
    check = json.loads((root/"preflight.json").read_text())
    if not (check["n_cal"] == 4 and check["exact_R003"] and check["manifest"] == old.MANIFEST):
        raise ValueError("preflight required")
    sources = {k: h.digest(h.HERE/k) for k in ("run_exp3.py", "protocol.py", "phases.py")}
    if a.eval_holdout:
        frozen = a.frozen_lock
        if h.digest(frozen) != json.loads((root/"dev_receipt.json").read_text())["lock_sha256"]:
            raise ValueError("use the frozen development lock")
        split = "holdout"
    else:
        split = "dev_eval"
        cal = h.prepare(data["dev_cal"])
        settings = {}
        rows = core(h, model, cal, settings, True)
        old.write_rows(root/"cal_per_image.jsonl", rows)
        lock = dict(n_cal=len(rows), manifest_sha256=old.MANIFEST, reference_sha256=h.CERT,
                    source_sha256=sources, size=h.SIZE, eta=h.ETA, settings=settings,
                    rule=h.op.RULE, alexnet_sha256=old.ALEX, seed=3004, draws=10000,
                    gate_status="exploratory proxies only, Section 4.4 thresholds unavailable",
                    proxy_rules=dict(VAE_dominant="lower95(VAE-UNet)>0 and lower95(VAE)>0",
                                     UNet_dominant="lower95(UNet-VAE)>0 and lower95(UNet)>0",
                                     Dual_pathway="lower95(VAE)>0 and lower95(UNet)>0",
                                     Phase_sensitive="lower95(gamma0 range minus bilateral range)>0 at 0.20",
                                     Gate_rescued="lower95(FPR reduction vs gamma1)>0 and lower95(L_top improvement vs shuffled)>0 and mean FNR <= gamma1"),
                    phase_support="both endpoint disks visible at all 64 shifts",
                    morph_objective="minimum absolute FNR difference then minimum FPR",
                    gate_objective="minimum L_top then minimum FPR then lower cutoff")
        frozen = root/"calibration_lock.json"
        old.save(frozen, lock)
        old.save(h.HERE/"calibration_lock.json", lock)
    sha = h.digest(frozen)
    lock = json.loads(frozen.read_text())
    if lock["source_sha256"] != sources or lock["reference_sha256"] != h.CERT:
        raise ValueError("source differs from frozen lock")
    print("Frozen", sha, flush=True)
    bundle = h.prepare(data[split], a.eval_holdout)
    before = model.nfe
    rows = core(h, model, bundle, lock["settings"], False)
    rows[0]["lock"] = lock
    prefix = "holdout" if a.eval_holdout else "dev"
    old.write_rows(root/(prefix+"_center.jsonl"), rows)
    from phases import run
    run(h, model, bundle, lock, prefix)
    if h.digest(frozen) != sha or model.nfe-before != len(rows)*len(SIGMAS):
        raise ValueError("lock or NFE mismatch")
    log = root/(prefix+"_per_image.jsonl")
    old.write_rows(log, rows)
    receipt = dict(lock_sha256=sha, log_sha256=h.digest(log), eval_nfe=model.nfe-before,
                   total_nfe=model.nfe, phase_nfe=0, gpu=3, numpy=np.__version__,
                   torch=str(h.torch.__version__), opencv=cv2.__version__)
    old.save(root/(prefix+"_receipt.json"), receipt)
    from summarize import summarize
    old.save(a.summary_out, summarize(rows, prefix))
