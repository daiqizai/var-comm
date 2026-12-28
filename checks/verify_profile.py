"""Independent checks of Theorem 23. No floating-point comparisons."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import lcm
from pathlib import Path
import csv
import sys

from oracle import best, combine, envelope
from quota_scale import band, profile


def source(m, q, t):
    """Solve the delivery equality directly for the common special masses.

    Each row is (special mass or None, tuple of equal-weight group sizes).
    The special shares group zero's action. All remaining letters have equal mass.
    """
    k, spare = divmod(m, 2)
    triple = int(spare and t > 3*k)
    pairs = k-triple
    # For a triple, q*p3 = (4/3)*q*p2 - 1.
    x = max(F(2), (t+triple)/(pairs+F(4*triple, 3)))
    active = [x]*pairs + [4*x/3-1]*triple
    rows = []
    for i, mass in enumerate(active):
        j = 2 + (i >= pairs)
        sizes = tuple((q-1+h)//j for h in range(j))
        rows.append((mass/q, sizes))
    if t < 2*k:
        n = (q+3)//4
        rows += [(None, (q-n, n))]*k
    if spare and not triple:
        rows.append((None, (q-q//2, q//2)))
    rows += [(None, (q,))]*(m-len(rows))
    assert len(rows) == m
    denominator = lcm(q, *((p.denominator*(q-1)) for p, _ in rows if p))
    return tuple((int(p*denominator) if p else 0, sizes) for p, sizes in rows), denominator


@lru_cache(maxsize=4096)
def row_options(row, total, cap, budget):
    """Fix the set of erasure actions and whether the special is declared.

    For each number of light declarations, declare uncovered lights first.
    All such declarations have the same delivery mass. Keep all word counts.
    """
    heavy, groups = row
    n = sum(groups)
    unit, rem = divmod(total-heavy, n)
    assert rem == 0 and unit > 0
    options = defaultdict(set)
    if n+bool(heavy)-1 <= budget:
        options[n+bool(heavy)-1].add((total, total))
    for declared in range(1+bool(heavy)):
        for num in range(min(n, budget-declared)+1):
            used = num+declared
            if used == n+bool(heavy):
                continue
            delivery = declared*heavy+num*unit
            largest = min(len(groups), cap if used else len(groups), budget-used+1)
            for r in range(1, largest+1):
                for subset in combinations(range(len(groups)), r):
                    count = sum(groups[i] for i in subset)
                    correct = unit*min(n, count+num)
                    if declared or 0 in subset:
                        correct += heavy
                    options[used+r-1].add((delivery, correct))
    return tuple((e, envelope(pts)) for e, pts in sorted(options.items()))


def hull(rows, total, cap):
    m = len(rows)
    table = {0: ((0, 0),)}
    for row in rows:
        updates = defaultdict(list)
        for e, pts in row_options(row, total, cap, m):
            for old, previous in table.items():
                if old+e <= m:
                    updates[old+e].extend((a+x, b+y) for a, b in pts for x, y in previous)
        table = {e: envelope(pts) for e, pts in updates.items()}
    return envelope(pt for line in table.values() for pt in line)


def verify_source(m, q, t, full):
    rows, total = source(m, q, t)
    assert all(sum(s)+bool(h) == q for h, s in rows)
    curves = [hull(rows, total, cap) for cap in (3, 1)]
    if full:
        def expand(h, sizes):
            unit = (total-h)//sum(sizes)
            return (((h, 0),) if h else ()) + tuple(
                (unit, j) for j, n in enumerate(sizes) for _ in range(n))
        expanded = tuple(expand(*row) for row in rows)
        for cap, curve in zip((3, 1), curves):
            assert combine(expanded, cap, m) == curve
    u = t/(m*q)
    lj, ls = (1-best(c, t*total/q)/(m*total) for c in curves)
    low, center, high = band(m, q, u)
    assert low <= ls-lj <= high, (m, q, t, low, ls-lj, high)
    if t >= 2*(m//2):
        assert lj == 0
    return dict(m=m, q=q, qu=t/m, lower=low, joint=lj, switch=ls, gap=ls-lj,
                upper=high, profile=center, all_letter_masks=int(full))


def price_hull(m, y):
    """Optimize the relaxed book inequality at one price by integer allocation.

    Each type j can attain the corner (1+c_j/y,c_j) or take zero. Their
    upper hull permits arbitrary mixtures of these full allocations.
    """
    def at_most(points):
        # Here X is a cost with an upper budget. oracle.envelope uses a
        # minimum delivery constraint, so reverse the resource coordinate.
        return tuple((-x, v) for x, v in reversed(envelope((-x, v) for x, v in points)))

    menu = {0: ((F(0), F(0)),)}
    for j in range(2, m+1):
        c = (j-1)*(F(1, j)-y)
        if c <= 0:
            break
        for cost in range(j, m+1):
            if cost-j in menu:
                pts = tuple((x+1+c/y, v+c) for x, v in menu[cost-j])
                menu[cost] = at_most(menu.get(cost, ())+pts)
    return at_most(pt for pts in menu.values() for pt in pts)


def verify_prices():
    tests = []
    for m in (*range(2, 15), 17, 20, 31):
        k, spare = divmod(m, 2)
        for n in range(1, 49):
            y = F(n, 96)
            front = price_hull(m, y)
            assert front[0] == (0, 0)
            probes = {F(2*k), F(m), F(3*k), F(m*3)}
            probes.update(x for x, _ in front)
            # On each smooth branch G is concave. Test all endpoints of
            # the affine hull segments, including the nonconcave join.
            for t in sorted(probes):
                actual = best(front, min(t, front[-1][0]))
                limit = m*profile(m, t/m)
                assert actual <= limit, (m, t, y, actual, limit)
                tests.append((m, y, t, actual, limit))
        if spare:
            # Mixing distinct prices across books would give a false upper proof.
            t = 3*k
            assert profile(m, F(10*t-1, 10*m))+profile(m, F(10*t+1, 10*m)) > 2*profile(m, F(t,m))
    return len(tests)


def main(dest):
    dest.mkdir(exist_ok=True, parents=True)
    results = []
    for m in range(2, 9):
        k = m//2
        for q in (16, 17, 32, 257, 65536):
            for t in sorted({F(0), F(k,2), F(k), F(2*k), F(m), F(5*k,2),
                             F(3*k), F(3*k)+F(1,4), F(2*m), F(m*q,4)}):
                full = q == 16 and m <= 5 and t in (k, m, 2*m)
                results.append(verify_source(m, q, t, full))
    with (dest/'quota_scale.csv').open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=results[0])
        out.writeheader()
        out.writerows(results)
    print(len(results), 'source/quota checks,', sum(r['all_letter_masks'] for r in results),
          'full letter enumerations,', verify_prices(), 'fixed-price envelope comparisons.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled.')
    main(Path(sys.argv[1]))
