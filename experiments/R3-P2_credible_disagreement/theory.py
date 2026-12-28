"""Independent exact integer-rational audit and floating-point receiver enumeration."""
from fractions import Fraction as F
from itertools import product
import numpy as np

STATES = (48, 38, 2)


def reference(n, d, states, e=0):
    # Exchangeable positions within each of the differing and shared bit sets.
    from math import comb
    out = [F(0)] * 3
    for i, j in product(range(d+1), range(n-d+1)):
        likelihood = []
        for h in (i+j, d-i+j):
            likelihood.append(sum(F(p**h * (100-p)**(n-h), 100**n) for p in states)
                              * comb(d, i)*comb(n-d, j)/len(states))
        # By complement symmetry fix L=0. Y=0 has posterior 4/5 before channel.
        a, b = likelihood
        u, v = 4*(24*a+b)/125, (a+24*b)/125
        loss, cost = min(u, v), (u+v)*F(25+e, 100)
        out[0] += loss
        out[1] += (u+v) if cost < loss else 0
        out[2] += min(loss, cost)
    return out


def enumerate_words(n, pair, states, e=0):
    mass = np.zeros((2, 2**n, 2))
    for y, l, x, r, state in product(range(2), range(2), range(2), range(2**n), states):
        h = (r ^ pair[x]).bit_count()
        p = state/100
        mass[l, r, y] += (0.5 * (.8 if y == l else .2) * (.96 if y == x else .04)
                          * p**h * (1-p)**(n-h) / len(states))
    total, wrong = mass.sum(2), mass.min(2)
    price = total * (.25+e/100)
    return np.array([wrong.sum(), total[price < wrong].sum(), np.minimum(wrong, price).sum()])


def audit():
    residuals = []
    def check(n, pair, states, e=0):
        d = (pair[0] ^ pair[1]).bit_count()
        ref = reference(n, d, states, e)
        got = enumerate_words(n, pair, states, e)
        residuals.extend(abs(got - np.array(ref, float)))
        return ref

    def record(n, state, e=0):
        ref = check(n, (0, 2**n-1), [state], e)
        row = dict(zip(('unverified', 'rate', 'risk'), map(float, ref)))
        if n == 3:
            for k in [3, 2]:
                a, b = (100-state)**k*state**(3-k), state**k*(100-state)**(3-k)
                s = F(24*a+b, 25*(a+b))
                p = state/100
                odds = ((1-p)/p)**(2*k-3)
                residuals.append(abs(float(s)-(.04+.92*odds/(1+odds))))
                row[f's{k}'] = float(s)
        return row

    reps = {str(n): [record(n, p) for p in STATES] for n in (3, 5)}
    sens = {str(e): record(3, 38, e) for e in [0, 2, 5, 10]}
    dist = {}
    for a, b in product(range(8), repeat=2):
        aware = sum(check(3, (a,b), [p])[2] for p in STATES)/3
        blind = check(3, (a,b), STATES)[2]
        dist[str((a^b).bit_count())] = list(map(float, (aware, blind, aware-blind)))
    rounded = (
        [[round(r['risk'], 6) for r in reps[n]] for n in ('3','5')]
        == [[.2,.168153,.041089],[.199569,.155284,.040071]]
        and [[round(r['unverified'],6) for r in reps[n]] for n in ('3','5')]
        == [[.2,.2,.041089],[.2,.191364,.040071]]
        and [round(r['rate'],6) for r in reps['3']] == [0,.402548,0]
        and [round(r['rate'],5) for r in reps['5']] == [.02829,.38049,0]
        and [round(r['risk'],6) for r in sens.values()] == [.168153,.176204,.182592,.187390]
        and [round(r['rate'],4) for r in sens.values()] == [.4025,.4025,.096,.096]
        and [[round(x,6) for x in r[:2]] for r in dist.values()]
        == [[.2,.2],[.148253,.157702],[.140407,.150040],[.136414,.149293]])
    return dict(repetition=reps, imperfect=sens, distance=dist, pairs=64,
                max_abs_error=float(max(residuals)), rounded_parity=rounded,
                passed=bool(max(residuals)<1e-12 and rounded))
