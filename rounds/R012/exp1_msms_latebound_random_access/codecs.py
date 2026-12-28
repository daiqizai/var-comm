"""All on-wire integers use little-endian bytes, with bin zero at bit zero."""
from functools import lru_cache
from math import comb
from bisect import bisect_right
import numpy as np

from spectra import SEED, panels
from wire import receive, send

PRIOR = "OW_PriorOnly_0B"
COMB = "OW_Combinadic13_ExactTrunc_19B"
SUPPORT = "OW_PrecursorFeasible_Combinadic_19B"
GAP = "OW_DiffGolombRice_OverflowSafe_19B"
VQ = "OW_Learned_CondVQ_Residual_19B"
SPLIT = "OW_Split2Pkt_9B_10B"
OW = (PRIOR, COMB, SUPPORT, GAP, VQ, SPLIT)
EXPLICIT = "INT_Explicit1bFlag_15bFallback_19B"
LATENT = "INT_Unmarked16b_LatentMAP_19B"
DIAG = "Diag_Interactive_FreeACK_UpperBound"
KNOWN = "OW_KnownJ_19B"
BESTOW = "OW_BestCal_19B"
BESTINT = "INT_BestCal_19B"
HALF = (1 << 256) - 1
BITS = np.unpackbits(np.arange(65536, dtype="<u2").view("u1").reshape(-1, 2),
                     axis=1, bitorder="little")
BITS.flags.writeable = False


def panel(x, j):
    return (x >> (16 * j)) & 65535


def positions(x):
    while x:
        bit = x & -x
        yield bit.bit_length() - 1
        x ^= bit


@lru_cache(None)
def offsets(n, bits):
    starts = [0]
    for k in range(n + 1):
        end = starts[-1] + comb(n, k)
        if end > 1 << bits:
            break
        starts.append(end)
    return starts


def capacity(n, bits):
    return len(offsets(n, bits)) - 2


def rank(indices, n, bits):
    indices = sorted(indices)
    assert len(indices) <= capacity(n, bits)
    return offsets(n, bits)[len(indices)] + sum(comb(b, i) for i, b in enumerate(indices, 1))


def unrank(code, n, bits):
    starts = offsets(n, bits)
    if not 0 <= code < starts[-1]:
        raise ValueError("unused combinadic index")
    k = bisect_right(starts, code) - 1
    code -= starts[k]
    word = 0
    for i in range(k, 0, -1):
        lo, hi = i - 1, n
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if comb(mid, i) <= code:
                lo = mid
            else:
                hi = mid
        code -= comb(lo, i)
        word |= 1 << lo
        n = lo
    return word


def gap_stream(x, m):
    # Golomb truncated binary remainder, including non-power-of-two m=12.
    width = (m - 1).bit_length()
    cut = (1 << width) - m
    stream, prev = "", -1
    for b in positions(x):
        q, r = divmod(b - prev - 1, m)
        suffix = format(r if r < cut else r + cut, f"0{width - (r < cut)}b")
        token = "1" * q + "0" + suffix
        if len(stream) + len(token) > 86:
            break
        stream += token
        prev = b
    return int(stream.ljust(86, "1"), 2)


def gap_decode(stream, m):
    s = format(stream, "086b")
    width = (m - 1).bit_length()
    cut = (1 << width) - m
    i, prev, x = 0, -1, 0
    while (z := s.find("0", i)) >= 0 and z + width <= 86:
        q = z - i
        r = int(s[z + 1:z + width], 2)
        i = z + width
        if r >= cut:
            if i == 86:
                break
            r = 2 * r + int(s[i]) - cut
            i += 1
        prev += 1 + q * m + r
        if prev >= 512:
            break
        x |= 1 << prev
    return x


def bitmap_domain(flags):
    return [16 * j + b for j in positions(flags) for b in range(16)]


def hybrid_decode(word):
    mode, stream = word >> 86, word & ((1 << 86) - 1)
    if mode < 3:
        return gap_decode(stream, (4, 12, 32)[mode])
    domain = bitmap_domain(stream >> 54)
    local = unrank(stream & ((1 << 54) - 1), len(domain), 54)
    return sum(1 << domain[b] for b in positions(local))


def hybrid(s):
    candidates = [(mode << 86) | gap_stream(s.x, m) for mode, m in enumerate((4, 12, 32))]
    flags = sum(1 << j for j in range(32) if panel(s.x, j))
    domain = bitmap_domain(flags)
    index = {b: i for i, b in enumerate(domain)}
    local = rank([index[b] for b, _ in s.ranked[:capacity(len(domain), 54)]], len(domain), 54)
    candidates.append((3 << 86) | (flags << 54) | local)
    return min(candidates, key=lambda w: (s.x ^ hybrid_decode(w)).bit_count())


def pack_bits(row):
    return int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")


def words(array):
    return tuple(int.from_bytes(row.tobytes(), "little") for row in array)


def nearest(x, book):
    return min(range(len(book)), key=lambda i: (x ^ book[i]).bit_count())


def fit_vq(x, size):
    """Binary Lloyd updates with seeded farthest-error refills for empty cells."""
    rng = np.random.default_rng(SEED)
    unique = np.unique(x, axis=0)
    centers = unique[rng.choice(len(unique), size, replace=len(unique) < size)]
    xf = x.astype(np.float32)
    for _ in range(12):
        c = centers.astype(np.float32)
        # The omitted weight of x is constant across candidate centers.
        labels = (c.sum(1) - 2 * (xf @ c.T)).argmin(1)
        counts = np.bincount(labels, minlength=size)
        sums = np.zeros(c.shape, dtype=np.int32)
        np.add.at(sums, labels, x)
        update = (2 * sums > counts[:, None]).astype("u1")
        empty = np.flatnonzero(counts == 0)
        error = (x != update[labels]).sum(1)
        update[empty] = x[np.argsort(-error, kind="stable")[:len(empty)]]
        if np.array_equal(update, centers):
            break
        centers = update
    return centers


def fit(data, public):
    """Fit only on training spectra. Serializable arrays contain no sample handles."""
    a = {}
    raw = panels(s.x for s in data)
    x = BITS[raw].reshape(-1, 512)
    ctx = np.array([s.ctx if public else 0 for s in data])
    nc = 64 if public else 1
    n = len(data)
    a["counts"] = np.bincount(ctx, minlength=nc)
    a["prior"] = np.empty((nc, 512))
    a["excess"] = np.empty((nc, 8, 512))
    eb = np.clip(1 + (x.sum(1, dtype=int) - 14) // 4, 0, 7)
    for c in range(nc):
        mask = ctx == c
        a["prior"][c] = x[mask].mean(0) if mask.any() else x.mean(0)
        for e in range(8):
            sel = mask & (eb == e)
            a["excess"][c, e] = x[sel].mean(0) if sel.any() else a["prior"][c]
    prob = a["prior"].reshape(nc, 32, 16)
    a["order"] = np.argsort(-prob * (1 - prob), axis=2, kind="stable")
    a["nominal"] = np.minimum(512, 16 * (np.arange(32) + 2))
    a["domain"] = a["nominal"].copy()
    a["max_offset"] = np.full(32, -512)
    if public:
        for group in range(32):
            hi = [s.x.bit_length() for s in data if s.ctx // 2 == group and s.x]
            if hi:
                a["domain"][group] = np.clip(np.quantile(hi, .995, method="higher"), 32, 512)
                a["max_offset"][group] = max(hi) - 16 * (group + 1)
    keys = ((ctx[:, None] * 32 + np.arange(32)) << 16) + raw
    a["panel_key"], a["panel_count"] = np.unique(keys, return_counts=True)
    mass = np.bincount(raw.ravel(), minlength=65536)
    a["escape"] = np.lexsort((np.arange(65536), -BITS.sum(1, dtype=int), mass))[:256]
    for size in (16, 64, 256):
        centers = fit_vq(x, size)
        a[f"vq{size}"] = np.packbits(centers, axis=1, bitorder="little")
        scores = centers.sum(1, dtype=int) - 2 * (x.astype("f") @ centers.astype("f").T)
        labels = scores.argmin(1)
        counts = np.zeros((nc, size), dtype=np.int32)
        sums = np.zeros((nc, size, 512), dtype=np.uint16)
        np.add.at(counts, (ctx, labels), 1)
        np.add.at(sums, (ctx, labels), x)
        a[f"fb_count{size}"], a[f"fb_sum{size}"] = counts, sums
    # Product VQ for 15 bits. A second 8-bit book extends it for the diagnostic.
    for key, block, size in (("left", x[:, :256], 256), ("right", x[:, 256:], 128),
                             ("extra", x[:, 256:], 128)):
        if key == "extra":
            # Additional training exemplars most distant from the 7-bit book.
            errors = (block != right[nearest_right]).sum(1)
            centers = block[np.argsort(-errors, kind="stable")[:size]]
        else:
            centers = fit_vq(block, size)
        if key == "right":
            right = centers
            nearest_right = (right.sum(1, dtype=int) - 2 * (block.astype("f") @ right.astype("f").T)).argmin(1)
        a[key] = np.packbits(centers, axis=1, bitorder="little")
    # Packet 1 describes two halves of the XOR residual. Train marginal
    # reconstructions for the state where packet 0 was lost.
    residual = x ^ np.unpackbits(a["vq256"][labels], axis=1, bitorder="little")
    for h in range(2):
        sl = slice(h * 256, (h + 1) * 256)
        centers = fit_vq(residual[:, sl], 256)
        idx = (centers.sum(1, dtype=int) - 2 * (residual[:, sl].astype("f") @ centers.astype("f").T)).argmin(1)
        sums = np.zeros((256, 256), dtype=np.int32)
        np.add.at(sums, idx, x[:, sl])
        marginal = 2 * sums > np.bincount(idx, minlength=256)[:, None]
        a[f"res{h}"] = np.packbits(centers, axis=1, bitorder="little")
        a[f"marg{h}"] = np.packbits(marginal, axis=1, bitorder="little")
    return a


class Model:
    """Read-only receiver tables plus fixed calibration settings."""
    def __init__(self, arrays, method, *, ranking="intensity", domain="domain",
                 size=256, placement="rare", alpha=1):
        self.a, self.method = arrays, method
        self.ranking, self.domain = ranking, domain
        self.size, self.placement, self.alpha = size, placement, alpha
        self.public = len(arrays["counts"]) > 1
        self.prior = [pack_bits(row > .5) for row in arrays["prior"]]
        self.excess = [[pack_bits(row > .5) for row in table] for table in arrays["excess"]]
        self.book = words(arrays[f"vq{size}"])
        if method == SPLIT:
            self.res = [words(arrays[f"res{h}"]) for h in range(2)]
            self.marg = [words(arrays[f"marg{h}"]) for h in range(2)]
        if method in (EXPLICIT, DIAG):
            self.left = words(arrays["left"])
            self.right = words(arrays["right"])
            if method == DIAG:
                self.right += words(arrays["extra"])
        if method == LATENT:
            self.codes = tuple(range(size)) if placement == "collide" else tuple(map(int, arrays["escape"][:size]))
            self.mapping = {w: i for i, w in enumerate(self.codes)}
            self.total = int(arrays["counts"].sum())
            self.fc = arrays[f"fb_count{size}"]
            self.fs = arrays[f"fb_sum{size}"]
            self.global_c = self.fc.sum(0)
            self.global_s = self.fs.sum(0, dtype=np.int64)
            self.frequencies = dict(zip(arrays["panel_key"].tolist(), arrays["panel_count"].tolist()))

    def context(self, public_ctx):
        if self.public:
            if public_ctx is None or not 0 <= public_ctx < 64:
                raise ValueError("missing public context")
            return public_ctx
        if public_ctx is not None:
            raise ValueError("unexpected context")
        return 0


def product_index(x, left, right):
    return nearest(x & HALF, left) | (nearest(x >> 256, right) << 8)


def product_word(index, left, right):
    return left[index & 255] | (right[index >> 8] << 256)


def encode_oneway(s, public_ctx, model):
    c, method = model.context(public_ctx), model.method
    top = [b for b, _ in s.ranked]
    if method == PRIOR:
        return [], False
    if method == COMB:
        if model.ranking == "surprise":
            top.sort(key=model.a["prior"][c].__getitem__)
        eb = min(7, 1 + (s.k - 14) // 4) if s.k > 13 else 0
        word = (eb << 85) | rank(top[:13], 512, 85)
        truncated = s.k > 13
    elif method == SUPPORT:
        if model.public:
            n, bits, prefix = int(model.a[model.domain][c // 2]), 88, 0
        else:
            group = max(0, (s.x.bit_length() - 1) // 16)
            n, bits, prefix = 16 * (group + 1), 83, group << 83
        kept = [b for b in top if b < n][:capacity(n, bits)]
        word = prefix | rank(kept, n, bits)
        truncated = len(kept) < s.k
    elif method == GAP:
        word = hybrid(s)
        truncated = hybrid_decode(word) != s.x
    elif method in (VQ, SPLIT):
        idx = nearest(s.x, model.book)
        residual = s.x ^ model.book[idx]
        if method == SPLIT:
            second = product_index(residual, *model.res)
            return [send(2, idx), send(2, second, 1)], residual != product_word(second, *model.res)
        word = (idx << 80) | rank(list(positions(residual))[:12], 512, 80)
        truncated = residual.bit_count() > 12
    else:
        raise ValueError(method)
    return [send(1, word)], truncated


def decode_full(raw_pkts, public_ctx, frozen_model):
    """Materialize all 32 panels together. No dependence on the sender's query."""
    m = frozen_model
    c = m.context(public_ctx)
    if m.method == PRIOR:
        return m.prior[c]
    if m.method == SPLIT:
        idx, code = receive(raw_pkts[0], 2), receive(raw_pkts[1], 2, 1)
        if idx is None:
            return m.prior[c] if code is None else product_word(code, *m.marg)
        return m.book[idx] ^ (0 if code is None else product_word(code, *m.res))
    word = receive(raw_pkts[0], 1)
    if word is None:
        return m.prior[c]
    if m.method == COMB:
        eb = word >> 85
        return unrank(word & ((1 << 85) - 1), 512, 85) | (m.excess[c][eb] if eb else 0)
    if m.method == SUPPORT:
        if m.public:
            return unrank(word, int(m.a[m.domain][c // 2]), 88)
        return unrank(word & ((1 << 83) - 1), 16 * (1 + (word >> 83)), 83)
    if m.method == GAP:
        return hybrid_decode(word)
    if m.method == VQ:
        return m.book[word >> 80] ^ unrank(word & ((1 << 80) - 1), 512, 80)
    raise ValueError(m.method)


def decode_oneway(raw_pkts, panel_j, public_ctx, frozen_model) -> np.ndarray:
    if frozen_model.method == KNOWN:
        value = receive(raw_pkts[0], 1)
        c = frozen_model.context(public_ctx)
        return BITS[panel(frozen_model.prior[c], panel_j) if value is None else value]
    return BITS[panel(decode_full(raw_pkts, public_ctx, frozen_model), panel_j)]


def respond(x, raw_query, public_ctx, model):
    c = model.context(public_ctx)
    j = receive(raw_query, 3)
    if j is None:
        if model.method == LATENT:
            word = model.codes[nearest(x, model.book)]
        else:
            word = product_index(x, model.left, model.right)
    else:
        word = panel(x, j)
        if model.method == EXPLICIT:
            order = model.a["order"][c, j, :15]
            word = 32768 | sum(((word >> int(b)) & 1) << i for i, b in enumerate(order))
    return send(4, word)


@lru_cache(120000)
def latent(m, c, j, word, q):
    """Cross-multiply the two posterior masses. q is on the hundredth grid."""
    if q == 0 or word not in m.mapping:
        return word
    idx = m.mapping[word]
    n = int(m.a["counts"][c])
    count = m.frequencies.get(((c * 32 + j) << 16) + word, 0)
    # Add one global empirical observation to the local fallback distribution.
    # Multiplication by total clears the denominator of that observation.
    sl = slice(16 * j, 16 * j + 16)
    fc = int(m.fc[c, idx]) * m.total + int(m.global_c[idx])
    fs = m.fs[c, idx, sl].astype(np.int64) * m.total + m.global_s[idx, sl]
    if not fc:
        return word if q < 1 else panel(m.prior[c], j)
    # P_panel=(count+alpha/65536)/(n+alpha), P_fb=fc/(total*(n+1)).
    # Python integers avoid overflow and retain strict ties at one half.
    num, den = q.as_integer_ratio() if not float(q * 100).is_integer() else (round(q * 100), 100)
    w = (den - num) * (65536 * count + m.alpha) * m.total * (n + 1)
    v = num * 65536 * (n + m.alpha)
    return sum(1 << b for b, ones in enumerate(fs)
               if (w if word & (1 << b) else -w) + v * (2 * int(ones) - fc) > 0)


def decode_interactive(raw_resp_pkt: bytes | None, panel_j: int, public_ctx: int | None,
                       q1_erasure: float, frozen_model) -> np.ndarray:
    m, j = frozen_model, panel_j
    c = m.context(public_ctx)
    word = receive(raw_resp_pkt, 4)
    prior = panel(m.prior[c], j)
    if word is None:
        return BITS[prior]
    if m.method == LATENT:
        return BITS[latent(m, c, j, word, q1_erasure)]
    if m.method != EXPLICIT:
        raise ValueError("diagnostic requires a separate decoder")
    if word < 32768:
        return BITS[panel(product_word(word, m.left, m.right), j)]
    order = m.a["order"][c, j]
    value = prior & (1 << int(order[-1]))
    for i, b in enumerate(order[:15]):
        value |= ((word >> i) & 1) << int(b)
    return BITS[value]


def diagnostic(raw, j, public_ctx, model, arrived):
    c = model.context(public_ctx)
    word = receive(raw, 4)
    if word is None:
        return BITS[panel(model.prior[c], j)]
    return BITS[word if arrived else panel(product_word(word, model.left, model.right), j)]
