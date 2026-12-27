"""R003-EXP2. Fit on training/calibration images, then score frozen policies."""
import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np
from PIL import Image
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from bsds_seg import annotation, blocks, checked_bytes
from verify_exp2 import (ARMS, FEES, GRID, N, PAIR, SEED, summarize)

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def manifest(path):
    if "holdout_locked" in path.parts or "holdout_locked" in path.resolve().parts:
        raise ValueError("locked manifest")
    data = json.loads(path.read_bytes())
    if data["dataset"] != "BSDS300" or data["round"] != "R003":
        raise ValueError("wrong dataset")
    ids, hashes = set(), set()
    for split, count in zip(("dev_train", "dev_cal", "dev_eval"), (50, 50, 100)):
        if len(data[split]) != count:
            raise ValueError("wrong split size")
        for r in data[split]:
            paths = r["human_seg_paths"]
            image = Path(r["image_path"])
            if (r["image_id"] in ids or r["image_sha256"] in hashes
                    or image.stem != r["image_id"] or image.parent.name != "train"
                    or len(paths) < 4 or len(paths) != len(r["human_seg_sha256s"])
                    or paths != sorted(paths) or len({Path(p).parent for p in paths}) != len(paths)
                    or any(Path(p).stem != image.stem for p in paths)):
                raise ValueError("invalid development split or annotator order")
            ids.add(r["image_id"])
            hashes.add(r["image_sha256"])
    return data


def pixels(r):
    data = checked_bytes(r["image_path"], r["image_sha256"])
    rgb = np.asarray(Image.open(BytesIO(data)).convert("RGB"))
    if rgb.shape[:2] not in ((321, 481), (481, 321)):
        raise ValueError("unexpected RGB geometry")
    return rgb


def features(rgb):
    """Eight real symbols. Pool the two coarse-scale maxima into one feature."""
    rgb = rgb.astype(np.float32) / 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    means, peaks = [], []
    for sigma in (1, 2, 4):
        g = cv2.GaussianBlur(gray, (0, 0), sigma)
        mag = blocks(np.hypot(cv2.Sobel(g, -1, 1, 0), cv2.Sobel(g, -1, 0, 1)))
        means.append(mag.mean((2, 3)))
        peaks.append(mag.max((2, 3)))
    lab = blocks(cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)).astype(float)
    contrasts = []
    for axis in (2, 3):
        a, b = np.split(lab, 2, axis=axis)
        contrasts.append(np.linalg.norm((a-b).mean((2, 3)), axis=-1))
    lap = blocks(cv2.Laplacian(gray, -1)**2).mean((2, 3))
    return np.stack([*means, peaks[0], (peaks[1]+peaks[2])/2,
                     blocks(gray).std((2, 3)), np.maximum(*contrasts), lap], -1).reshape(N, 8)


def normalize(x, mean, std):
    u = (x-mean)/std
    return u / np.sqrt(np.mean(u*u))


def noise(image_id):
    return np.random.default_rng([SEED, int(image_id)]).standard_normal((N, 8))


def channel(x, z, db):
    return 10**(db/20) * x + z


def capacity(db):
    return math.floor(N*8 * .5 * math.log2(1+10**(db/10)))


def decode(packet):
    rows, cols, scale, bits = struct.unpack("4B", packet[:4])
    buf = np.frombuffer(zlib.decompress(packet[4:]), dtype=np.uint8)
    length = (rows//scale)*(cols//scale)*bits
    digits = np.unpackbits(buf, count=length).reshape(-1, bits)
    code = digits @ (1 << np.arange(bits-1, -1, -1))
    p = expit(-7 + 11*code/(2**bits-1)).reshape(rows//scale, cols//scale)
    return p.repeat(scale, 0).repeat(scale, 1).ravel()


def encode(p, shape, db):
    """Choose minimum probability MSE among packets fitting the bit ceiling."""
    rows, cols = shape
    limit = capacity(db)//8
    best, loss = None, np.inf
    for k in (1, 2, 4, 5, 10, 20):
        small = p.reshape(rows//k, k, cols//k, k).mean((1, 3))
        u = (logit(np.clip(small, 1e-10, 1-1e-10)).clip(-7, 4)+7)/11
        for bits in range(8, 0, -1):
            code = np.rint(u*(2**bits-1)).astype(np.uint8)
            raw = np.packbits(np.unpackbits(code[..., None], axis=-1)[..., -bits:])
            packet = struct.pack("4B", rows, cols, k, bits) + zlib.compress(raw.tobytes(), 9)
            if len(packet) <= limit:
                mse = np.mean((p-decode(packet))**2)
                if mse < loss:
                    best, loss = packet, mse
    if best is None:
        raise ValueError("no probability map fits")
    return best


@dataclass(frozen=True)
class Linear:
    weights: tuple
    intercept: float

    def __call__(self, x):
        return x @ self.weights + self.intercept


def fit(x, t):
    model = LogisticRegression(max_iter=500, tol=1e-9).fit(x, t)
    if model.n_iter_[0] >= 500:
        raise ValueError("logistic fit failed to converge")
    return Linear(tuple(model.coef_[0]), float(model.intercept_[0]))


@dataclass(frozen=True)
class Posterior:
    p: np.ndarray
    q0: np.ndarray
    q1: np.ndarray
    pa: np.ndarray

    def value(self, ideal, fee):
        gain = np.minimum(self.p, 1-self.p)
        if not ideal:
            gain -= ((1-self.pa)*np.minimum(self.q0, 1-self.q0)
                     + self.pa*np.minimum(self.q1, 1-self.q1))
        return gain-fee


@dataclass(frozen=True)
class Calibration:
    platt: Linear
    reviewer: Linear
    conditional: Linear

    def __call__(self, score):
        h = self.platt(score[:, None])
        q0 = self.conditional(np.column_stack((h, np.zeros_like(h))))
        return Posterior(expit(h), expit(q0), expit(q0+self.conditional.weights[1]),
                         expit(self.reviewer(h[:, None])))


def calibrate(score, t, a):
    platt = fit(score[:, None], t)
    h = platt(score[:, None])
    return Calibration(platt, fit(h[:, None], a), fit(np.column_stack((h, a)), t))


def development(records):
    xs, targets, reviewers, variances, meta = [], [], [], [], []
    for r in records:
        rgb = pixels(r)
        xs.append(features(rgb))
        labels = [annotation(r, i, rgb.shape[:2]) for i in range(len(r["human_seg_paths"]))]
        t, a, *extra = labels
        targets.append(t)
        reviewers.append(a)
        variances.append(np.var(extra, axis=0))
        meta.append(dict(image_id=r["image_id"], shape=[s//8 for s in rgb.shape[:2]],
                         humans=len(labels), positives=int(t.sum()), disagreements=int((t != a).sum()),
                         extra_variance_sum=float(variances[-1].sum())))
    return np.stack(xs), np.concatenate(targets), np.concatenate(reviewers), np.concatenate(variances), meta


def measure_power(meta, x):
    for row, u in zip(meta, x):
        row["power"] = float(np.mean(u*u))
        if abs(row["power"]-1) >= 1e-12:
            raise ValueError("power mismatch")


def chow_mask(p):
    return (p > .2) & (p < .8)


def train(data):
    x, t, _, _, train_info = development(data["dev_train"])
    prior = float(t.mean())
    print("Training prior", prior, flush=True)
    if not .06 <= prior <= .16:
        raise ValueError("training prior outside preflight interval")
    mean, std = x.mean((0, 1)), x.std((0, 1))
    x = np.stack([normalize(u, mean, std) for u in x])
    measure_power(train_info, x)
    z = np.vstack([noise(r["image_id"]) for r in train_info])
    x = x.reshape(-1, 8)
    clean = fit(x, t)
    bases = {s: fit(channel(x, z, s), t) for s in GRID}
    bases["mix"] = fit(np.vstack([channel(x, z, s) for s in PAIR]), np.tile(t, 2))

    xc, tc, ac, var, cal_info = development(data["dev_cal"])
    xc = np.stack([normalize(u, mean, std) for u in xc])
    measure_power(cal_info, xc)
    zc = np.vstack([noise(r["image_id"]) for r in cal_info])
    xc = xc.reshape(-1, 8)
    cals, digital, diagnostics = {}, {}, {}
    for s in GRID:
        score = bases[s](channel(xc, zc, s))
        cals[s] = calibrate(score, tc, ac)
        mask = chow_mask(cals[s](score).p)
        diagnostics[str(s)] = dict(inside=int(mask.sum()), variance_inside=float(var[mask].sum()))
    scores = np.concatenate([bases["mix"](channel(xc, zc, s)) for s in PAIR])
    cals["mix"] = calibrate(scores, np.tile(tc, 2), np.tile(ac, 2))
    pc = expit(clean(xc)).reshape(-1, N)
    for s in PAIR:
        decoded = [decode(encode(p, r["shape"], s)) for p, r in zip(pc, cal_info)]
        digital[s] = calibrate(logit(np.concatenate(decoded)), tc, ac)

    info = dict(dev_train=train_info, dev_cal=cal_info, disagreement=diagnostics)
    return (mean, std, clean, bases, cals, digital), info


def select(values, policy, limit=240):
    """Return L/H indices. Enumerate every feasible low count for the constrained arm."""
    low, high = values
    n = len(low)
    if policy == ARMS[1]:
        il, ih = [np.argsort(-v, kind="stable")[:limit] for v in values]
        low_sum, high_sum = [np.r_[0., np.cumsum(v[i])] for v, i in zip(values, (il, ih))]
        l = np.arange(len(il)+1)
        h = np.minimum(np.minimum(l, limit-l), np.sum(high[ih] > 0))
        # Negative low items can unlock sufficiently valuable high items.
        best = np.argmax(low_sum + high_sum[h])
        return il[:best], ih[:h[best]]
    if policy == ARMS[2]:
        return tuple(np.argsort(-v, kind="stable")[:min(limit//2, np.sum(v > 0))]
                     for v in values)
    both = np.concatenate(values)
    i = np.argsort(-both, kind="stable")[:min(limit, np.sum(both > 0))]
    return i[i < n], i[i >= n]-n


def decide(posts, arm, ideal, fee, query):
    selected = select([p.value(ideal, fee) for p in posts], arm)
    result = []
    for post, indices in zip(posts, selected):
        pred = post.p >= .5
        if not ideal and len(indices):
            a = query(indices)
            pred[indices] = np.where(a, post.q1[indices], post.q0[indices]) >= .5
        result.append((pred, indices))
    return result


def score(decisions, t, ideal):
    counts = []
    for pred, indices in decisions:
        errors = pred != t
        if ideal:
            errors[indices] = False
        counts.append([len(indices), int(errors.sum())])
    return counts


def evaluate(r, models):
    mean, std, clean, bases, cals, digital = models
    rgb = pixels(r)
    shape = [s//8 for s in rgb.shape[:2]]
    x = normalize(features(rgb), mean, std)
    pc = expit(clean(x))
    packets = {s: encode(pc, shape, s) for s in PAIR}
    z = noise(r["image_id"])
    y = {s: channel(x, z, s) for s in GRID}
    true = {s: cals[s](bases[s](y[s])) for s in GRID}
    common = tuple(true[s] for s in PAIR)
    arms = dict.fromkeys(ARMS[:3], common)
    arms[ARMS[3]] = tuple(cals["mix"](bases["mix"](y[s])) for s in PAIR)
    arms[ARMS[4]] = tuple(cals[-s](bases[-s](y[s])) for s in PAIR)
    arms[ARMS[5]] = tuple(digital[s](logit(decode(packets[s]))) for s in PAIR)

    # The simulated reviewer returns only requested answers. The receiver has no T.
    answers = None

    def query(indices):
        nonlocal answers
        if answers is None:
            answers = annotation(r, 1, rgb.shape[:2])
        return answers[indices]

    decisions = {}
    for scenario, fee in FEES.items():
        ideal = scenario.startswith("ideal")
        decisions[scenario] = {arm: decide(posts, arm, ideal, fee, query)
                               for arm, posts in arms.items()}
    chow = {str(s): (chow_mask(post.p), post.p >= .5,
                     float(np.minimum(.2, np.minimum(post.p, 1-post.p)).sum()))
            for s, post in true.items()}

    # Only the scorer opens T, after every action and prediction is fixed.
    t = annotation(r, 0, rgb.shape[:2])
    counts = {key: {arm: score(d, t, key.startswith("ideal")) for arm, d in policies.items()}
              for key, policies in decisions.items()}
    return dict(image_id=r["image_id"], shape=shape, humans=len(r["human_seg_paths"]),
                positives=int(t.sum()), power=float(np.mean(x*x)),
                packet_bytes={str(s): len(b) for s, b in packets.items()},
                review=counts, chow={s: [int(mask.sum()), int(((pred != t) & ~mask).sum()), risk]
                                    for s, (mask, pred, risk) in chow.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--summary_out", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    data = manifest(args.manifest)
    models, info = train(data)
    if args.preflight:
        print("Training and calibration preflight passed")
        return
    print("Models frozen. Starting dev_eval.", flush=True)
    rows = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for r in data["dev_eval"]:
        rows.append(evaluate(r, models))
        if len(rows) % 20 == 0:
            print("Scored", len(rows), flush=True)
    rows[0]["development"] = info
    ledger = args.out_dir / "dev_per_image.jsonl"
    payload = "".join(json.dumps(row, allow_nan=False, sort_keys=True)+"\n" for row in rows)
    ledger.write_bytes(payload.encode())
    summary = summarize(rows)
    summary["ledger_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    args.summary_out.write_text(json.dumps(summary, allow_nan=False, indent=2, sort_keys=True)+"\n")
    print("mmi_passed", summary["mmi_passed"])


if __name__ == "__main__":
    main()
