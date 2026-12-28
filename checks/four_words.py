"""Reproduce the full-support four-word example, separately from the supremum.

Masses have denominator 2q within a row and 4q jointly. A nonempty
declaration of a record needs its own word. With two payloads and four
words, a row can have at most two declarations, even when q is very large.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import csv
import sys

if __package__:
    from .oracle import combine, envelope
    from .exact import calc
else:
    from oracle import combine, envelope
    from exact import calc


def source(q):
    """Return (mass, action) multiplicities. A can declare a mass-2 letter of action 1."""
    if q < 6:
        raise ValueError("Use q >= 6")
    a = Counter({(4, 0): 1})
    for action in (1, 2):
        ones = 1 if q % 2 else 2*(action-1)
        a[(2, action)] = (q-2-ones)//2
        if ones:
            a[(1, action)] = ones
    return a, Counter({(2, 0): q})


def row_points(types, cap):
    """Enumerate declaration counts by identical type and all fallback action subsets."""
    limits = [range(min(2, count)+1) for count in types.values()]
    for declared in product(*limits):
        count = sum(declared)
        if count > 2:
            continue
        delivery = 0
        residual = Counter()
        for ((weight, action), total), used in zip(types.items(), declared):
            delivery += used*weight
            if used < total:
                residual[action] += (total-used)*weight
        # Unused actions can only be worse than a represented residual action.
        last = min(3-count, len(residual), cap if count else 3)
        for r in range(1, last+1):
            for actions in combinations(residual, r):
                correct = delivery+sum(residual[action] for action in actions)
                yield count+r, delivery, correct


def frontier(rows, cap):
    a, b = [tuple(row_points(row, cap)) for row in rows]
    return envelope((x+y, u+v) for i, x, u in a for j, y, v in b if i+j <= 4)


def verify(q, exhaustive=True):
    rows = source(q)
    for row in rows:
        assert all(w>0 and n>0 for (w, _), n in row.items())
        assert row.total() == q and sum(w*n for (w, _), n in row.items()) == 2*q
    # Two different solvers: type counts above vs all letter masks in oracle.py.
    joint, switch, two = [frontier(rows, k) for k in (3, 1, 2)]
    if exhaustive:
        explicit = tuple(tuple(row.elements()) for row in rows)
        for k, expected in ((3, joint), (1, switch), (2, two)):
            assert combine(explicit, k, 2) == expected
    assert joint == two == ((4, 4*q), (6, 3*q+4))
    # Collinear points need not be retained at q=16.
    expected = ((0, 4*q), (6, 3*q+4))
    if q >= 17:
        expected = (expected[0], (2, 4*q-4), expected[-1])
    assert switch == expected, (q, switch)
    return joint, switch


def loss(front, q, r):
    # r = q times the minimum delivery. Interpolate the upper hull at mass 4r.
    target = 4*r
    if target <= front[0][0]:
        agree = front[0][1]
    else:
        for (a, x), (b, y) in zip(front, front[1:]):
            if a <= target <= b:
                agree = x+F(y-x, b-a)*(target-a)
                break
        else:
            raise ValueError("Infeasible quota")
    return 1-F(agree, 4*q)


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for q in (15, 16, 17, 18, 19, 20, 31, 32, 63, 64, 255, 256, 65535, 65536):
        joint, switch = verify(q, exhaustive=q<=20)
        worst = calc(2, q, F(1, q))
        for n in range(7):
            r = F(n, 4)
            lj, ls = [loss(h, q, r) for h in (joint, switch)]
            top = F(1, 4)-F(1, q)
            assert lj == max(0, 2*top*(r-1))
            if q >= 16:
                assert ls == max(2*r/q, F(1, q)+(r-F(1, 2))*(top-F(1, q)))
            if r==1:
                assert ls-lj == (F(1, 8) if q>=16 else F(11, 90))
                assert worst['lower'] >= ls-lj
            records.append(dict(q=q, qu=r, u=r/q, joint=lj, switch=ls, gap=ls-lj,
                                all_letter_masks=int(q<=20), two_equals_joint=1))
    with (dest/'four_words.csv').open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=records[0])
        out.writeheader()
        out.writerows(records)
    print('Four words on a common source:',len(records),'quota checks, six full letter enumerations.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep Python assertions enabled.')
    main(Path(sys.argv[1]))
