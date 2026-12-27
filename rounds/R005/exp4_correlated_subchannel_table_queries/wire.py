"""Stateless two-description protocol. Mask order is 00,10,01,11."""
from functools import lru_cache
import zlib
from records import arithmetic

SHORT, JOINT, HALF, BRIDGE, DIRECT, EVIDENCE = range(6)
UEP = 16
NAMES = ("Fixed_Repeat_ShortFacts", "Fixed_Split_JointTables",
         "Fixed_Complementary_Disjoint", "Fixed_Progressive_CorePlusBridge",
         "Fixed_DirectAnswerVector_Packed", "Fixed_Split_LinkedEvidence")


def name(m):
    return NAMES[m] if m < UEP else f"UEP_b{m-UEP:02}"


def actions(h):
    return (*range(len(NAMES)), *range(UEP, UEP+65-h))


def zig(v):
    return 2*v if v >= 0 else -2*v-1


def signed(x):
    return -(x//2)-1 if x & 1 else x//2


def var(x):
    assert x >= 0
    data = bytearray()
    while x >= 128:
        data.append(128 | (x & 127))
        x >>= 7
    return bytes(data) + bytes([x])


def nullable(v):
    return 0 if v is None else 1+zig(v)


def unnull(x):
    return signed(x-1) if x else None


class Writer:
    def __init__(self):
        self.x = self.n = 0

    def put(self, value, width):
        assert 0 <= value < 1 << width
        self.x = (self.x << width) | value
        self.n += width

    def number(self, value, small, large):
        extended = value >= 1 << small
        self.put(extended, 1)
        self.put(value, large if extended else small)

    def finish(self):
        return (self.x << (-self.n % 8)).to_bytes((self.n+7)//8, "big")


class Reader:
    def __init__(self, data):
        self.x = int.from_bytes(data, "big")
        self.n = len(data)*8

    def get(self, width):
        self.n -= width
        if self.n < 0:
            raise EOFError
        return (self.x >> self.n) & ((1 << width)-1)

    def number(self, small, large):
        return self.get(large if self.get(1) else small)

    def var(self):
        x = shift = 0
        while True:
            b = self.get(8)
            x |= (b & 127) << shift
            if b < 128:
                return x
            shift += 7


@lru_cache(maxsize=16)
def index(vocab):
    return {v: i for i, v in enumerate(vocab)}


def table(rows, total, book, start=0):
    """Lossless for the two flights, including identity, times and both delays."""
    w = Writer()
    w.put(start, 4)
    w.put(len(rows), 4)
    if book.airports:
        shared = rows[0][0] if rows and len({r[0] for r in rows}) == 1 else 0
        w.put(shared, 8)
        for date, tail, a, b in rows:
            if not shared:
                w.put(date, 8)
            w.put(index(book.tails)[tail], 10)
            for j, (time, dep, arr, flight, route) in enumerate((a, b)):
                w.put(time if j == 0 else time-a[0], 11)
                w.number(zig(dep), 5, 10)
                w.number(zig(arr), 6, 10)
                w.put(index(book.flights)[flight], 11)
                w.put(index(book.routes)[route], 8)
    else:
        w.put(nullable(total), 24)
        for row in rows:
            for v in row:
                w.number(nullable(v), 8, 24)
    return w.finish()


def read_table(data, book):
    r = Reader(data)
    start, n = r.get(4), r.get(4)
    rows = []
    total = None
    if book.airports:
        shared = r.get(8)
        for _ in range(n):
            date, tail = shared or r.get(8), book.tails[r.get(10)]
            legs = []
            for j in range(2):
                time = r.get(11) + (legs[0][0] if j else 0)
                legs.append((time, signed(r.number(5, 10)), signed(r.number(6, 10)),
                             book.flights[r.get(11)], book.routes[r.get(8)]))
            rows.append((date, tail, *legs))
    else:
        total = unnull(r.get(24))
        for _ in range(n):
            rows.append(tuple(unnull(r.number(8, 24)) for _ in range(3)))
    return start, tuple(rows), total


def facts(doc, book):
    core = bytearray([len(doc.rows)])
    delta = bytearray()
    if book.airports:
        for _, _, a, b in doc.rows:
            core.extend(var(zig(a[1])) + bytes([index(book.airports)[a[4][1]]]))
            delta.extend(bytes([index(book.airports)[b[4][1]]]) +
                         var(zig(b[1]-a[1])) + var(zig(a[2]-a[1])))
    else:
        for unit, price, _ in doc.rows:
            core.extend(var(nullable(unit)) + var(nullable(price)))
        amounts = [row[1] for row in doc.rows]
        delta.extend(var(nullable(None if doc.total is None else doc.total-sum(x or 0 for x in amounts))))
    return bytes(core), bytes(delta)


def packed(doc, book, reverse=False):
    w = Writer()
    w.put(len(doc.rows), 4)
    if not book.airports:
        (total, check), gap = arithmetic([x[1] for x in doc.rows], doc.total)
        w.put(nullable(total), 24)
        w.put(nullable(check), 2)
        w.put(nullable(gap), 24)
    for row in (reversed(doc.rows) if reverse else doc.rows):
        if book.airports:
            _, _, a, b = row
            w.put(index(book.airports)[a[4][1]], 7)
            w.number(zig(a[1]), 5, 11)
            w.put(index(book.airports)[b[4][1]], 7)
            w.number(zig(b[1]), 5, 11)
            w.number(zig(b[1]-a[2]), 5, 11)
        else:
            w.number(nullable(row[0]), 16, 24)
            w.put(row[0] == row[1], 1)
            if row[0] != row[1]:
                w.number(nullable(row[1]), 16, 24)
    return w.finish()


def layers(raw, b, cap):
    # Byte-interleaved (2,2) layer. Both descriptions have the same (2,1) prefix.
    return tuple(raw[:b] + raw[b+i:b+2*(cap-b):2] for i in (0, 1))


def split(raw, cap):
    assert len(raw) <= 2*cap
    mid = (len(raw)+1)//2
    # Packet boundaries are physical. No padding or in-band split length needed.
    return raw[:mid], raw[mid:]


def deflate(data):
    compressor = zlib.compressobj(9, wbits=-15)
    return compressor.compress(data) + compressor.flush()


def payloads(doc, book, cap):
    core, delta = facts(doc, book)
    assert len(core) <= cap and len(delta) <= cap
    yield SHORT, (core, core)
    n = len(doc.rows)
    data = deflate(table(doc.rows, doc.total, book))
    yield JOINT, split(data, cap)
    mid = (n+1)//2
    halves = tuple(table(doc.rows[i:j], doc.total, book, i) for i, j in ((0, mid), (mid, n)))
    yield HALF, halves
    yield BRIDGE, (core, delta)
    raw = packed(doc, book)
    yield DIRECT, (raw[:cap], packed(doc, book, True)[:cap])
    yield EVIDENCE, split(core+delta, cap)
    for b in range(cap+1):
        yield UEP+b, layers(raw, b, cap)


def crc_byte(x):
    for _ in range(8):
        x = ((x << 1) ^ (7 if x & 128 else 0)) & 255
    return x


CRC = tuple(map(crc_byte, range(256)))


def crc8(data):
    state = 0
    for b in data:
        state = CRC[state ^ b]
    return state


def frame(body, mode, side, h):
    assert h in (0, 2, 4) and len(body) <= 64-h
    if not h:
        return body
    prefix = bytes([mode | side << 7])
    if h == 4:
        prefix += bytes([1, len(body)])
    return prefix + bytes([crc8(prefix+body)]) + body


def unframe(packet, side, h):
    if type(packet) is not bytes or not h <= len(packet) <= 64:
        raise ValueError("wire type/length")
    if not h:
        return None, packet
    body = packet[h:]
    mode = packet[0] & 127
    if (packet[0] >> 7 != side or mode not in actions(h) or
            (h == 4 and packet[1:3] != bytes([1, len(body)])) or
            crc8(packet[:h-1]+body) != packet[h-1]):
        raise ValueError("frame failed validation")
    return mode, body


def unpack_answers(out, data, book, reverse=False):
    r = Reader(data)
    try:
        n = r.get(4)
        if not book.airports:
            out[-1, 0] = (unnull(r.get(24)), unnull(r.get(2)))
            out[-1, 1] = unnull(r.get(24))
        for i in (reversed(range(n)) if reverse else range(n)):
            if book.airports:
                out[i, 1] = book.airports[r.get(7)]
                out[i, 0] = signed(r.number(5, 11))
                out[i, 2] = (book.airports[r.get(7)], signed(r.number(5, 11)),
                             signed(r.number(5, 11)))
            else:
                out[i, 0] = unnull(r.number(16, 24))
                out[i, 1] = out[i, 0] if r.get(1) else unnull(r.number(16, 24))
    except EOFError:
        pass  # only complete answers in a partial bitstream count


def read_core(out, r, book, delta=None):
    n = r.get(8)
    for i in range(n):
        if book.airports:
            out[i, 0] = signed(r.var())
            out[i, 1] = book.airports[r.get(8)]
        else:
            out[i, 0], out[i, 1] = unnull(r.var()), unnull(r.var())
    if delta is None:
        return
    if book.airports:
        for i in range(n):
            dest = book.airports[delta.get(8)]
            dep = out[i, 0] + signed(delta.var())
            arr = out[i, 0] + signed(delta.var())
            out[i, 2] = (dest, dep, dep-arr)
    else:
        prices = [out[i, 1] for i in range(n)]
        diff = unnull(delta.var())
        total = None if diff is None else diff+sum(x or 0 for x in prices)
        out[-1, 0], out[-1, 1] = arithmetic(prices, total)


def decode(packets, book, h, fixed=None):
    """Returns sparse answers keyed by ordinal and question. Missing -> prior."""
    if h not in (0, 2, 4) or (fixed is None) != bool(h):
        raise ValueError("adaptive mode must be conveyed on wire")
    out = {}
    parts = [None, None]
    mode = fixed
    for i, p in enumerate(packets):
        if p is not None:
            m, parts[i] = unframe(p, i, h)
            if h:
                if mode is not None and m != mode:
                    raise ValueError("mode mismatch")
                mode = m
    a, b = parts
    if a is None and b is None:
        return out
    both = a is not None and b is not None
    first = a if a is not None else b
    if mode >= UEP:
        size = mode-UEP
        data = first[:size]
        if both:
            data += bytes(x for pair in zip(a[size:], b[size:]) for x in pair)
            if len(a) > len(b):
                data += a[-1:]
        unpack_answers(out, data, book)
    elif mode == DIRECT:
        for side, data in enumerate(parts):
            if data is not None:
                unpack_answers(out, data, book, side)
    elif mode == SHORT:
        read_core(out, Reader(first), book)
    elif mode == BRIDGE and a is not None:
        read_core(out, Reader(a), book, Reader(b) if both else None)
    elif mode == EVIDENCE and both:
        stream = Reader(a+b)
        read_core(out, stream, book, stream)
    elif mode == HALF or (mode == JOINT and both):
        tables = [zlib.decompress(a+b, -15)] if mode == JOINT else parts
        prices = []
        for data in tables:
            if data is None:
                continue
            offset, rows, total = read_table(data, book)
            for i, row in enumerate(rows, offset):
                if book.airports:
                    _, _, x, y = row
                    out[i, 0], out[i, 1] = x[1], x[4][1]
                    out[i, 2] = (y[4][1], y[1], y[1]-x[2])
                else:
                    out[i, 0], out[i, 1] = row[:2]
                    prices.append(row[1])
        if both and not book.airports:
            out[-1, 0], out[-1, 1] = arithmetic(prices, total)
    return out
