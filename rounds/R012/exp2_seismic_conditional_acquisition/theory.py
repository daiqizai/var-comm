"""Finite-state analytic certificate, independent of evaluation labels."""
from itertools import product
from math import fsum

import numpy as np

GRID = np.arange(11)/40


def certificate(w, p, cl):
    w, p, cl = map(np.asarray, (w, p, cl))
    cd = np.array([20*p, 1-p])
    ce = np.min(cd, axis=0)
    delta = ce-cl

    def mean(v):
        return fsum(w*v)

    re, rl = mean(ce), mean(cl)
    r0 = min(map(mean, cd))
    cross = .75*(re-rl)/(r0-re) if r0 > re else None
    bound = re-.375*(re-rl)
    rows = []
    for b in GRID:
        wait = (.5+b)*cl + (.25-b)*ce + (.25-b)*cl + b*cd
        gain = .75*delta - b*(cd-ce)
        improvements = [mean(np.maximum(g, 0)) for g in gain]
        d = int(np.argmax(improvements))
        formula = re-improvements[d]
        # Enumerate E and L in every state for each of the two global actions.
        enum = min(mean(np.minimum(ce, cost)) for cost in wait)
        if len(w) == 3:
            brute = min(mean(np.where(mask, cost, ce)) for cost in wait
                        for mask in product((False, True), repeat=3))
            assert abs(enum-brute) < 1e-15
        diff = min(map(mean, wait))-re
        line = -.75*(re-rl)+b*(r0-re)
        err = max(abs(formula-enum), abs(diff-line),
                  abs(formula-mean(np.where(gain[d] > 0, wait[d], ce))))
        assert err < 1e-15 and formula <= bound+1e-15
        if rl < re:
            assert formula < re
        rows.append(dict(b=b, R_star=formula, exhaustive=enum, d=d, wait_mass=mean(gain[d] > 0),
                         pure_difference=diff, line=line, error=err))
    return dict(states=len(p), r_e=re, r_l=rl, r_0=r0, b_star=cross,
                crossing_in_grid_range=cross is not None and 0 <= cross <= .25,
                bound=bound, strict_dominance=rl < re, sweep=rows,
                E_max=max(r["error"] for r in rows))


def verify(qe, ql):
    # The late posterior is a soft target. Conditioning this same target on
    # the early byte yields coherent nested risks by the tower property.
    keys, inverse, counts = np.unique(qe, return_inverse=True, return_counts=True)
    pl = ql/255
    p = np.bincount(inverse, weights=pl)/counts
    cl = np.bincount(inverse, weights=np.minimum(20*pl, 1-pl))/counts
    w = counts/len(qe)
    toy = certificate([.6, .2, .2], [.005, .05, .8], [.08, .66, .17])
    empirical = certificate(w, p, cl)
    direct = certificate(w, keys/255, cl)
    return dict(three_state=toy, three_state_inputs=dict(weights=[.6,.2,.2],
                early_p=[.005,.05,.8], late_cost=[.08,.66,.17]),
                dev_train=empirical, dev_train_direct_early_byte=direct,
                conditioning="dev_train groups by early byte, E[q_l/255 | q_e] for coherent nested risks. Direct byte variant uses q_e/255.",
                states=[dict(q_e=int(k), count=int(n), p=a, c_l=c)
                        for k,n,a,c in zip(keys,counts,p,cl)],
                E_max=max(case["E_max"] for case in (toy, empirical, direct)),
                continuum_proof="For each x at least one d has kappa=0. Summing both positive parts gives at least 0.75 Delta(x). The larger expectation is at least half the sum for every b.")
