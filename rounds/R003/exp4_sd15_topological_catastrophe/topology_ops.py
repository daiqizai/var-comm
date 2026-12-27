"""Shared edge response, offline disk connectivity and a receiver-only step map."""
import cv2
import numpy as np

FACTORS = ("0.9", "1.0", "1.1")
RULE = dict(percentile=75, radius=2, connectivity=8, margin_fraction=0.5,
            connected_distance=[12, 32], disconnected_distance=[6, 24],
            cap=6, rho=0.8, scales=[0.65, 1.3], exclusion=4)
DISK = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3) if i*i+j*j <= 4])


def response(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    span = max(float(np.ptp(np.percentile(gray, [5, 95]))), 0.05)
    parts = []
    for s in RULE["scales"]:
        v = cv2.GaussianBlur(gray, (0, 0), s)
        dx = cv2.Scharr(v, cv2.CV_32F, 1, 0, scale=1/32)
        dy = cv2.Scharr(v, cv2.CV_32F, 0, 1, scale=1/32)
        parts.append(s*cv2.magnitude(dx, dy))
    mean = cv2.GaussianBlur(gray, (0, 0), 8)
    variance = cv2.GaussianBlur(gray**2, (0, 0), 8)-mean**2
    contrast = 4*np.sqrt(np.maximum(0, variance))+0.08*span
    return np.clip(cv2.GaussianBlur((parts[0]+parts[1])/2, (0, 0), 1)/contrast, 0, 1)


def threshold(r):
    return float(np.percentile(r.astype(float), RULE["percentile"]))


def safe_step(y, prior, eta):
    """No endpoints, reference image, noise realization or evaluation thresholds."""
    r = response(y)
    candidate = np.clip(y+eta*(prior-y), 0, 1)
    new = response(candidate)
    tau = threshold(r)
    ridge = np.zeros_like(r, bool)
    padded = np.pad(r, 1, mode="reflect")
    h, w = r.shape
    for i, j in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        a = padded[1+i:1+i+h, 1+j:1+j+w]
        b = padded[1-i:1-i+h, 1-j:1-j+w]
        ridge |= (r >= a) & (r >= b) & ((r > a) | (r > b))
    risk = ridge & (r > tau) & (new <= tau)
    steps = np.full_like(r, eta)
    steps[risk] = np.minimum(eta, RULE["rho"]*(r[risk]-tau)/(r[risk]-new[risk]+1e-6))
    # Smooth within the threatened set only. Never exceed the local bound.
    avg = cv2.blur(steps*risk, (3, 3))/np.maximum(cv2.blur(risk.astype("f"), (3, 3)), 1e-6)
    steps[risk] = np.minimum(steps[risk], avg[risk])
    return np.clip(y+steps[..., None]*(prior-y), 0, 1), steps


def labels(r, tau):
    return cv2.connectedComponents((r > tau).astype("uint8"), connectivity=8)[1]


def shared_component(cc, pair):
    coords = np.asarray(pair)[:, None, :] + DISK
    a, b = cc[coords[..., 0], coords[..., 1]]
    return bool(((a[:, None] == b) & (b != 0)).any())


def connectivity(r, pairs, factor=1.0):
    cc = labels(r, threshold(r)*factor)
    return [int(shared_component(cc, p)) for p in pairs]


def bottleneck(r, levels, pair):
    """Exact max-min path value by binary search on distinct vertex levels."""
    lo, hi = 0, len(levels)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if shared_component(labels(r, levels[mid-1]), pair):
            lo = mid
        else:
            hi = mid
    return float(levels[lo])


def anchors(x, image_id):
    r = response(x).astype(float)
    tau = threshold(r)
    bound = RULE["margin_fraction"]*tau
    levels = np.unique(r)
    high = r > 1.1*tau
    high[:2] = high[-2:] = high[:, :2] = high[:, -2:] = False
    coords = np.argwhere(high)
    rng = np.random.default_rng([4003, int(image_id)])
    rng.shuffle(coords)
    cc, lower, upper = (labels(r, t) for t in (tau, tau-bound, tau+bound))
    selected = {True: [], False: []}
    used = set()
    for a in coords:
        if min(map(len, selected.values())) == RULE["cap"]:
            break
        if tuple(a) in used:
            continue
        i, j = a
        i0, j0 = max(i-32, 0), max(j-32, 0)
        nearby = np.argwhere(high[i0:i+33, j0:j+33])+[i0, j0]
        d2 = ((nearby-a)**2).sum(1)
        same = cc[i, j] == cc[nearby[:, 0], nearby[:, 1]]
        keep = np.where(same, (144 <= d2) & (d2 <= 1024), (36 <= d2) & (d2 <= 576))
        for k in rng.permutation(np.flatnonzero(keep))[:64]:
            b = nearby[k]
            positive = bool(same[k])
            if len(selected[positive]) >= RULE["cap"] or tuple(b) in used:
                continue
            pair = [a.tolist(), b.tolist()]
            if positive:
                if shared_component(upper, pair):
                    continue
            elif shared_component(cc, pair) or not shared_component(lower, pair):
                continue
            margin = bottleneck(r, levels, pair)-tau
            if 0 < abs(margin) <= bound and (margin > 0) == positive:
                selected[positive].append((pair, margin))
                used.update([tuple(a), tuple(b)])
                break
    n = min(map(len, selected.values()))
    if not n:
        raise ValueError(f"No balanced anchors for {image_id}")
    pairs, margins = zip(*(selected[True][:n]+selected[False][:n]))
    truth = {f: connectivity(r, pairs, float(f)) for f in FACTORS}
    return dict(tau=tau, pairs=list(pairs), margins=list(margins), truth=truth)


def background(shape, pairs):
    mask = np.ones(shape, np.uint8)
    for pair in pairs:
        lo = np.min(pair, 0)-2
        hi = np.max(pair, 0)+2
        mask[lo[0]:hi[0]+1, lo[1]:hi[1]+1] = 0
    return cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > RULE["exclusion"]
