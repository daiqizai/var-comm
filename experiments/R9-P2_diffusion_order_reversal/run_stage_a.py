"""Population contrasts via backward quantiles and independent forward shooting."""
import guard
import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

D = np.array([.25, .5, 1., 2., 3.])
THRESHOLD = np.log(9.) * .2**2 / 2
REF = {"raw": [.0445, .0665, -.0252, -.5676, -.9509],
       "calibrated": [.0293, .0590, .1213, .2654, .4367]}


def cdf(x, s):
    return .9 * ndtr((x+1)/s) + .1 * ndtr((x-1)/s)


def transport(x, a, b):
    u = cdf(x, a)
    assert 0 < u < 1
    return brentq(lambda y: cdf(y, b) - u, -16., 16., xtol=1e-14)


def positive_prob(a, b):
    # Probability flow preserves quantiles. Undo impulses after reversing each segment.
    late = transport(THRESHOLD, .2, .4) - b
    early = transport(late, .4, 1.) - a
    return 1 - cdf(transport(early, 1., 1.5), 1.5)


def midpoint(x, a, b, n):
    def drift(s, x):
        return (x - np.tanh(x / s**2 - np.log(9.)/2)) / s

    for start, end, steps, kick in ((1.5, 1., 24, a), (1., .4, 28, b), (.4, .2, 12, 0)):
        h = (end-start)/(steps*n)
        for i in range(steps*n):
            s = start+i*h
            x = x + h*drift(s+h/2, x + h/2*drift(s, x))
        x += kick
    return x


def shooting(a, b, n):
    lo, hi = np.full_like(a, -12.), np.full_like(a, 12.)
    assert np.all(midpoint(lo, a, b, n) < THRESHOLD)
    assert np.all(midpoint(hi, a, b, n) > THRESHOLD)
    for _ in range(48):
        mid = (lo+hi)/2
        pos = midpoint(mid, a, b, n) > THRESHOLD
        lo, hi = np.where(pos, lo, mid), np.where(pos, mid, hi)
    return 1-cdf((lo+hi)/2, 1.5)


def main():
    x = np.array([.5, 3.])
    toy = lambda d: 2*np.tanh(d)-d
    values = dict(bistable=toy(x), heterogeneous=.25*np.tanh(2*x)-.75*np.tanh(x/4),
                  contraction=.8*np.tanh(x)-.5*x)
    np.testing.assert_allclose(list(values.values()), [[.424234, -1.009890], [.097134, -.226365],
                                                      [.119694, -.703956]], rtol=0, atol=1e-6)
    root = brentq(toy, 1, 3)
    assert abs(root-1.915008048) < 1e-9
    out = dict(d=D.tolist(), toy_at_05_3={k: v.tolist() for k, v in values.items()}, root=root)
    for unit, (u, v) in dict(raw=(1, 1), calibrated=(.5, .08)).items():
        a, b = np.outer([1., -1.], D)*u, np.outer([-1., 1.], D)*v
        probs = np.vectorize(positive_prob)(a, b)
        contrast = probs[0] - probs[1]
        np.testing.assert_allclose(contrast, REF[unit], rtol=0, atol=5e-5)
        out[unit] = dict(exact=contrast.tolist(), positive=probs.tolist())
        for n in [1, 2, 16]:
            p = shooting(a, b, n)
            diff = p[0]-p[1]
            assert np.all(diff*contrast > 0)
            if n == 16:
                np.testing.assert_allclose(diff, contrast, rtol=0, atol=1e-5)
            out[unit][f"midpoint{64*n}"] = diff.tolist()
    out["B4.6"] = bool(np.all(np.array(out["calibrated"]["exact"]) > 0))
    (guard.ROOT / "results/stage_a_summary.json").write_text(json.dumps(out, indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    main()
