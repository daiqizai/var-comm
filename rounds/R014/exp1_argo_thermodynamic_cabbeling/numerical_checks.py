"""Independent numerical probes for physical derivatives and coding invariants."""
import numpy as np
from scipy.interpolate import PchipInterpolator
if __package__:
    from . import eos80 as e, codec as c
    from .profiles import SEED
else:
    import eos80 as e, codec as c
    from profiles import SEED


def derivatives():
    rng = np.random.default_rng(SEED)
    s = rng.uniform(20, 41, 100)
    t = rng.uniform(-2.2, 35, 100)
    eps = 1e-20j
    first = np.array([e.sigma(s + eps, t).imag, e.sigma(s, t + eps).imag]) / eps.imag
    second = np.stack([e.grad(s + eps, t), e.grad(s, t + eps)]).imag / eps.imag
    g_error = abs(first - e.grad(s, t)).max()
    h_error = abs(second - e.hessian(s, t)).max()
    assert max(g_error, h_error) < 1e-12
    # Nonuniform spacing, both end segments, extrema and smooth branches.
    p = np.r_[8., np.sort(rng.uniform(12, 997, 113)), 1001.]
    x = rng.normal(size=len(p))
    v = rng.normal(size=len(p))
    w = e.pchip_weights(p, x)
    h = 1e-6
    upper, lower = [PchipInterpolator(p, x + i*h*v)(e.GRID) for i in (1, -1)]
    pchip_error = abs((upper-lower)/(2*h) - w @ v).max()
    assert pchip_error < 1e-7
    assert np.max(abs(w.sum(1)-1)) < 1e-12
    return dict(grad_max_abs=g_error, hessian_max_abs=h_error,
                pchip_directional_max_abs=pchip_error)


def coding():
    for basis in (c.haar(), c.DCT):
        assert abs(basis @ basis.T - np.eye(100)).max() < 1e-12
    assert abs(c.DCT[1:].sum(1)).max() < 1e-12
    rng = np.random.default_rng(SEED)
    tested = 0
    for size in (18, 20, 50, 52):
        for bits in c.templates(size):
            half = 1 << (np.array(bits)-1)
            for q in (-half, half-1, rng.integers(-half, half)):
                body = c.pack(q, bits)
                scales = np.ones(2, dtype=">f2").tobytes()
                decoded = c.unpack(scales + body, bits, np.zeros(len(q), int))
                assert len(body) == size and np.array_equal(decoded, q)
                tested += 1
    return tested


if __name__ == "__main__":
    print(derivatives(), coding())
