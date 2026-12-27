"""Preview geometry, wire format, stereo reconstruction and isolated scoring."""
import hashlib
import struct

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

N, W, PAD = 96, 112, 12
BUDGET = 8192
ACTIONS = {
    "P_A": ("AL", "AR"), "P_B": ("BL", "BR"),
    "D_LL": ("AL", "BL"), "D_RR": ("AR", "BR"),
    "D_LR": ("AL", "BR"), "D_RL": ("AR", "BL"),
    "MD": ("M0", "M1"),
}
STATES = ("00", "10", "01", "11")
PREFIX = struct.Struct(">4sBBH")
ENTRY = struct.Struct(">cc4HI")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def match(left, right):
    engine = cv.StereoSGBM_create(
        minDisparity=0, numDisparities=N, blockSize=5, P1=200, P2=800,
        uniquenessRatio=5, disp12MaxDiff=1, preFilterCap=31,
        mode=cv.STEREO_SGBM_MODE_HH)
    return engine.compute(left, right).astype(np.float64) / 16


def read_image(folder, scene, key):
    data = (folder / (key + ".png")).read_bytes()
    if digest(data) != scene[key + "_sha256"]:
        raise ValueError("image checksum mismatch: " + key)
    image = cv.imdecode(np.frombuffer(data, np.uint8),
                        cv.IMREAD_UNCHANGED if key == "disp1" else cv.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("expected ThirdSize 8-bit image")
    return image


def truth(folder, scene):
    raw = read_image(folder, scene, "disp1")
    valid = (raw != 0) & (np.arange(raw.shape[1]) >= N)
    if not valid.any():
        raise ValueError("empty scoring mask")
    return raw.astype(float) / 3, valid


def preflight(folder, scene):
    left, right = (read_image(folder, scene, key) for key in ("view1", "view5"))
    gt, valid = truth(folder, scene)
    pred = match(left, right)
    err = np.abs(gt[valid] - pred[valid])
    result = dict(scene_id=scene["scene_id"], scale=3., offset=0, n_valid=int(valid.sum()),
                  median_abs_px=float(np.median(err)), clean_Bad2=100 * float((err > 2).mean()),
                  clean_MAE=float(err.mean()), passed=bool(np.median(err) < 2))
    dmin = folder / "dmin.txt"
    if dmin.is_file():
        offset = int(dmin.read_text().strip())
        if offset != scene.get("dmin", offset):
            raise ValueError("dmin metadata mismatch")
        result.update(dmin=offset, median_with_dmin_px=float(
            np.median(np.abs(gt[valid] + offset / 3 - pred[valid]))))
    return result


def jpeg(img, q):
    ok, data = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def decode(data, w, h):
    small = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
    if small is None:
        raise ValueError("JPEG decode failed")
    return cv.resize(small, (w, h), interpolation=cv.INTER_CUBIC)


def preview(images):
    h, w = images[0].shape
    if images[1].shape != (h, w):
        raise ValueError("view shape mismatch")
    streams = [jpeg(cv.resize(v, (w // 4, h // 4), interpolation=cv.INTER_AREA), 40)
               for v in images]
    return [decode(s, w, h) for s in streams], [len(s) for s in streams]


def plan(low):
    """Only decoded previews enter this function."""
    left, right = low
    h, w = left.shape
    d = match(left, right)
    rev = match(cv.flip(right, 1), cv.flip(left, 1))[:, ::-1]
    yy, xx = np.indices(d.shape)
    xr = np.clip(np.rint(xx - d).astype(int), 0, w - 1)
    back = rev[yy, xr]
    invalid = (d < 0) | (back < 0)
    lr = np.where(invalid, 1., np.minimum(1., abs(d - back) / 4))
    grad = np.minimum(1., np.hypot(cv.Sobel(left, cv.CV_64F, 1, 0),
                                   cv.Sobel(left, cv.CV_64F, 0, 1)) / 100)
    residual = np.minimum(1., abs(left.astype(float) - right[yy, xr]) / 32)
    risk = .65 * lr + .2 * residual + .15 * grad
    ranked = []
    # Exclude the reverse matcher's unsearchable band from risk ranking.
    for y in range(PAD, h - W - PAD + 1, 16):
        for x in range(N + PAD, w - W - PAD + 1, 16):
            sl = np.s_[y:y + W, x:x + W]
            score = np.where(xr[sl] < w - N, risk[sl], .15 * grad[sl]).mean()
            ranked.append((-float(score), y, x))
    targets, features, boxes = {}, [], {}
    for neg, y, x in sorted(ranked):
        if any(abs(x - b["x"]) < W and abs(y - b["y"]) < W for b in targets.values()):
            continue
        name = "AB"[len(targets)]
        sl = np.s_[y:y + W, x:x + W]
        values = d[sl][d[sl] >= 0]
        shift = int(round(np.median(values))) if values.size else N // 2
        targets[name] = dict(x=x, y=y, size=W, shift=shift, risk=-neg)
        features.extend([-neg, float((d[sl] < 0).mean()), float(grad[sl].mean()),
                         float(residual[sl].mean()), shift / N])
        boxes[name + "L"] = (x - PAD, y - PAD, W + 2 * PAD, W + 2 * PAD)
        # Center at x - shift, extend through disparities 0..95 and clip to canvas.
        margin = max(shift, N - shift)
        start = max(0, x - shift - margin - PAD)
        end = min(w, x - shift + W + margin + PAD)
        boxes[name + "R"] = (start, y - PAD, end - start, W + 2 * PAD)
        if len(targets) == 2:
            return d, targets, features, boxes
    raise ValueError("cannot place two disjoint windows")


def packet(key, boxes, images):
    md = key.startswith("M")
    scale = {"M0": .60, "M1": .67}.get(key, 1.)
    parts = {}
    for label in (boxes if md else [key]):
        x, y, w, h = boxes[label]
        src = images[int(label[1] == "R")][y:y+h, x:x+w]
        parts[label] = cv.resize(src, (round(w*scale), round(h*scale)),
                                 interpolation=cv.INTER_AREA) if md else src
    header = PREFIX.size + ENTRY.size * len(parts)
    lo, hi, best = 1, 98, None
    while lo <= hi:
        q = (lo + hi) // 2
        chunks = {k: jpeg(v, q) for k, v in parts.items()}
        size = sum(map(len, chunks.values()))
        if header + size <= BUDGET:
            best = q, chunks, size
            lo = q + 1
        else:
            hi = q - 1
    if best is None:
        raise ValueError("packet budget exceeded")
    q, chunks, size = best
    wire = PREFIX.pack(b"ST01", len(chunks), q, size)
    for label, chunk in chunks.items():
        wire += ENTRY.pack(label[0].encode(), label[1].encode(), *boxes[label], len(chunk))
    wire += b"".join(chunks.values())
    wire = wire.ljust(BUDGET, b"\0")
    return wire, dict(header=header, payload=size, padding=BUDGET-header-size,
                      bytes=len(wire), quality=q, scale=scale, sha256=digest(wire))


def unpack(wire):
    magic, count, _, size = PREFIX.unpack_from(wire)
    pos = PREFIX.size + count * ENTRY.size
    end = pos + size
    if (len(wire) != BUDGET or magic != b"ST01" or count not in (1, 4)
            or end > BUDGET or any(wire[end:])):
        raise ValueError("invalid envelope")
    result = {}
    for i in range(count):
        a, v, x, y, w, h, length = ENTRY.unpack_from(wire, PREFIX.size + ENTRY.size * i)
        label = (a + v).decode()
        result[label] = (x, y, decode(wire[pos:pos+length], w, h))
        pos += length
    if pos != end or len(result) != count:
        raise ValueError("invalid descriptors")
    return result


def tile(low, target, name, received):
    x, y = target["x"], target["y"]
    x0, y0 = x - N - PAD, y - PAD
    pair = []
    for idx, view in enumerate("LR"):
        canvas = low[idx].copy()
        parts = [p[name + view] for p in received if name + view in p]
        if parts:
            u, v, part = parts[0]
            if len(parts) == 2:
                part = cv.addWeighted(part, .5, parts[1][2], .5, 0)
            h, w = part.shape
            canvas[v:v+h, u:u+w] = part
        pair.append(canvas[y0:y+W+PAD, x0:x+W+PAD])
    disp = match(*pair)[PAD:PAD+W, N+PAD:N+PAD+W]
    yy, xx = np.indices(disp.shape)
    rx = np.clip(N+PAD+xx-np.rint(disp).astype(int), 0, pair[1].shape[1]-1)
    diff = abs(pair[0][yy+PAD, xx+N+PAD].astype(float) - pair[1][yy+PAD, rx])
    return disp, (disp >= 0) / (1 + diff / 12)


def reconstruct(low, base, targets, packets):
    """Cache identical received descriptions. No access to source images or labels."""
    decoded = {k: unpack(wire) for k, wire in packets.items()}
    cache = {}

    def local(name, keys):
        token = (name, keys)
        if token not in cache:
            cache[token] = tile(low, targets[name], name, [decoded[k] for k in keys])
        return cache[token]

    for action, keys in {**ACTIONS, "NP_A": ACTIONS["P_A"], "NP_B": ACTIONS["P_B"]}.items():
        for state in STATES:
            pred = base.copy()
            for name, t in targets.items():
                arrived = tuple(k for k, bit in zip(keys, state)
                                if bit == "1" and k[0] in (name, "M"))
                if not arrived:
                    continue
                x, y = t["x"], t["y"]
                sl = np.s_[y:y+W, x:x+W]
                if action.startswith("NP") and state == "11":
                    (a, ca), (b, cb) = (local(name, (k,)) for k in arrived)
                    np.divide(a*ca + b*cb, ca+cb, out=pred[sl], where=ca+cb > 0)
                else:
                    value, conf = local(name, arrived)
                    np.copyto(pred[sl], value, where=conf > 0)
            yield action, state, pred


def measure(scene, folder, wire_dir):
    images = [read_image(folder, scene, key) for key in ("view1", "view5")]
    low, sizes = preview(images)
    base, targets, features, boxes = plan(low)
    packets, ledger = {}, {}
    for key in [*boxes, "M0", "M1"]:
        packets[key], ledger[key] = packet(key, boxes, images)
        (wire_dir / (key + ".bin")).write_bytes(packets[key])
    gt, valid = truth(folder, scene)
    roi = np.zeros_like(valid)
    for t in targets.values():
        x, y = t["x"], t["y"]
        roi[y:y+W, x:x+W] = True
    masks = {"roi": roi & valid, "full": valid}
    counts = {k: int(v.sum()) for k, v in masks.items()}
    if not all(counts.values()):
        raise ValueError("empty scoring region")
    scores = {}
    for action, state, pred in reconstruct(low, base, targets, packets):
        err = abs(pred - gt)
        metrics = {}
        for region, mask in masks.items():
            e = err[mask]
            metrics[region+"_Bad2"] = 100 * float((e > 2.).mean())
            metrics[region+"_MAE"] = float(e.mean())
        scores.setdefault(action, {})[state] = metrics
    return dict(scene_id=scene["scene_id"], scene_family=scene["scene_family"],
                role=scene.get("role", "eval"), shape=list(gt.shape), counts=counts,
                targets=targets, boxes=boxes, features=features, preview_bytes=sizes,
                total_bytes=sum(sizes)+2*BUDGET, packets=ledger, states=scores)
