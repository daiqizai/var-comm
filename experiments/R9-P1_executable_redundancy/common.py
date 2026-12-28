import guard
import csv
import hashlib
import json
from pathlib import Path

OUT = Path('results')
BITS = (2, 4, 8, 12)
REGIMES = ('Sparse', 'Dense', 'Trace')
ARMS = ('E', 'S', 'P', 'C', 'S_raw')
# Deterministic, public, independent PRF keys. All widths use low bits of one table.
KEYS = [hashlib.sha256(f'R9-P1/public-table/{i}'.encode()).digest() for i in range(16)]


def dump(name, value):
    (OUT / (name + '.json')).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def save(name, rows):
    with (OUT / (name + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def gf(a, b):
    """GF(16), polynomial basis mod x^4 + x + 1."""
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a <<= 1
        if a & 16:
            a ^= 19
    return v


def parity(p):
    s = 0
    for i, x in enumerate(p, 1):
        s ^= x | gf(i, x) << 4 | gf(gf(i, i), x) << 8
    return s
