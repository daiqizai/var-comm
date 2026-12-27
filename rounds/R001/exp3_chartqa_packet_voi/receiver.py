"""Visible receiver. All decision functions are independent of CSVs and labels."""
import hashlib
import numpy as np

from packets import decode, refine, receive
from questions import parse

M = 128
CR = .25
COSTS = (.02, .05, .08, .12, .16)
LINKS = {'Link_AB': (.9, .2), 'Link_BA': (.2, .9)}
STATES = ('Z', 'Z+A', 'Z+B', 'Z+A+B')
FIXED, CONF, SCALAR, KILLER, TRUE, SWAP, ORACLE = POLICIES = (
    'Best-Fixed', 'Confidence-Only', 'Scalar-p_e0', 'Killer-Interval-Dependency',
    'Adaptive-True-VoI', 'Adaptive-Shuffled-Link', 'Oracle-PostHoc')


def probs(a, b):
    return np.array([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b])


def certificate(p, l, h):
    """Tight box bounds. For arg-extrema report contender indices instead of values."""
    op = p.op
    active = h > l
    mid = p.predict((l+h)/2)
    if p.names:
        lower, upper = (l,h) if op == 'argmax' else (-h,-l)
        possible = upper >= lower.max()
        unique = lower[mid] > np.delete(upper, mid).max()
        return bool(unique), active & possible, dict(contenders=np.flatnonzero(possible).tolist())
    if op == 'compare':
        w = np.asarray(p.weights)
        a = np.minimum(w*l, w*h).sum() - p.threshold
        b = np.maximum(w*l, w*h).sum() - p.threshold
        return bool(a > 0 or b <= 0), active, dict(gap=[float(a),float(b)])
    if op == 'ratio':
        if l[1] <= 0 <= h[1]:
            return False, active, dict(bounds=[None,None])
        corners = np.outer([l[0],h[0]], 1/np.array([l[1],h[1]]))
        a, b = corners.min(), corners.max()
    elif op in ('diff', 'range'):
        a = max(0., l.max()-h.min())
        # Largest and smallest entries must be distinct cells.
        gaps = h[:,None] - l[None,:]
        np.fill_diagonal(gaps, -np.inf)
        b = gaps.max()
    elif op == 'count_lt':
        a, b = p.predict(h), p.predict(l)
        active &= (l < p.threshold) & (h >= p.threshold)
    else:
        a, b = p.predict(l), p.predict(h)
        if op == 'count_gt':
            active &= (l <= p.threshold) & (h > p.threshold)
    if op in ('min','max','range','extreme_sum'):
        can_min, can_max = l <= h.min(), h >= l.max()
        active &= can_min if op == 'min' else can_max if op == 'max' else can_min | can_max
    # Both endpoints must accept this midpoint-executor answer with reference-relative tolerance.
    ok = p.correct(mid,a) and p.correct(mid,b)
    return bool(ok), active, dict(bounds=[float(a),float(b)])


def generator(z, query, stream):
    # No QA ID, source digest, label or enhancement bytes in the seed.
    key = z + b'\0' + query.encode() + bytes([stream])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))


def errors(p, lo, hi, uniform):
    # Potential outer batch of synthetic receipts, inner axis conditional truths.
    mid = p.predict((lo+hi)/2)
    truth = p.predict(lo[...,None,:] + (hi-lo)[...,None,:]*uniform)
    return 1 - p.correct(mid[...,None], truth).mean(-1)


def forecast(z, query):
    s, l, h = decode(z)
    p = parse(s, query)
    ids = np.array(p.ids)
    lo, hi = l[ids], h[ids]
    cert, unresolved, bounds = certificate(p, lo, hi)
    counts = np.bincount(ids[unresolved] % 2, minlength=2)
    u = generator(z,query,0).random((M,len(ids)))
    e0 = float(errors(p,lo,hi,u))
    now = min(e0, CR)
    risks = [now]
    # A hypothetical fine observation is a bin, never a point truth. Draw
    # independent conditional truths within each resulting observation box.
    fine_l, fine_h = refine(lo,hi,np.floor(256*u))
    for state in (1,2,3):
        sent = (state & (1 << (ids % 2))) != 0
        if not np.any(sent & (hi > lo)):
            risks.append(now)
            continue
        a, b = np.where(sent, fine_l, lo), np.where(sent, fine_h, hi)
        inner = generator(z,query,state).random((M,M,len(ids)))
        risks.append(float(np.minimum(errors(p,a,b,inner),CR).mean()))
    return dict(e0=e0, risk_by_receipt=risks, certified=cert, unresolved=counts.tolist(),
                interval=bounds, op=p.op, dep_ids=ids.tolist())


def terminal(z, query, a=None, b=None):
    s,l,h = decode(z)
    p = parse(s,query)
    left,right = receive(l,h,a,b)
    ids = np.array(p.ids)
    lo,hi = left[ids],right[ids]
    cert,_,_ = certificate(p,lo,hi)
    u = generator(z,query,0).random((M,len(ids)))
    return dict(prediction=p.render(p.predict((lo+hi)/2)), certified=cert,
                e_hat=float(errors(p,lo,hi,u)))


def decisions(f, links):
    a,b = links
    bar = (a+b)/2
    na,nb = f['unresolved']
    dep = (a*na + b*nb)/(na+nb) if na+nb else 0.
    r = f['risk_by_receipt']
    gains = {TRUE: float(r[0]-probs(a,b)@r), SWAP: float(r[0]-probs(b,a)@r),
             KILLER: 0. if f['certified'] else dep*min(.5, CR),
             CONF: bar*CR if f['e0'] > CR else 0.,
             SCALAR: bar*f['e0']}
    return dep, gains
