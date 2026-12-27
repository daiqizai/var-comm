"""Full-image shifted windows with common noise, paired support and no UNet."""
from time import monotonic
import numpy as np


def run(h, model, bundle, lock, prefix):
    full, noise, rows, _ = bundle
    n = len(rows)
    for row in rows:
        p = np.asarray(row["anchors"]["pairs"])
        row["phase_indices"] = np.flatnonzero((p >= 9).all((1, 2))).tolist()
    start = monotonic()
    for sigma in ("0.00", "0.20"):
        observed = np.clip(full+float(sigma)*noise, 0, 1)
        for r in rows:
            r["phases"][sigma] = []
        for index in range(64):
            dy, dx = divmod(index, 8)
            y = observed[:, dy:dy+256, dx:dx+256].copy()
            x = full[:, dy:dy+256, dx:dx+256].copy()
            def geometry(r):
                pts = np.asarray(r["anchors"]["pairs"])[r["phase_indices"]]-[dy, dx]
                return pts, h.op.background((256, 256), pts)
            geos = list(h.POOL.map(geometry, rows))
            masks = np.stack([g[1] for g in geos])
            f = h.POOL.submit(h.bilateral, y, lock["settings"][sigma]["bilateral"])
            chunks = [slice(i, min(i+8, n)) for i in range(0, n, 8)]
            raw = np.concatenate([model.decode(model.encode(y[b])) for b in chunks])
            outs = {"bilateral": f.result(), "vae_raw": raw, "gamma0": h.old.blend(y, raw, h.ETA)}
            results = [{} for r in rows]
            for arm, v in outs.items():
                def score(i, images=v):
                    return h.op.connectivity(h.op.response(images[i]), geos[i][0])
                tasks = list(h.POOL.submit(score, i) for i in range(n))
                lp = np.concatenate([model.distance(x[b], v[b]) for b in chunks])
                squared = (x.astype(float)-v)**2
                d = squared.mean((1, 2, 3))
                bg = h.old.background_mean(squared, masks)
                for i, task in enumerate(tasks):
                    results[i][arm] = dict(conn=task.result(), mse=float(d[i]),
                                           lpips=float(lp[i]), bg_mse=float(bg[i]))
            for r, result in zip(rows, results):
                r["phases"][sigma].append(result)
            if index % 8 == 0 or index == 63:
                print("Phase", sigma, index+1, "seconds", round(monotonic()-start, 2), flush=True)
            if index % 8 == 7:
                h.old.write_rows(h.RAW/(prefix+"_partial.jsonl"), rows)
