import guard
import csv
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad_vec
from scipy.optimize import minimize
from guard import OUT, save

P = [.01, .1, .3, .5, .7, .9, .995]
h = np.pi / 8
a, b = .6, .6**5
g = np.array([a, b]) * 2 / np.pi
edges = np.linspace(-4, 4, 65)
edges[[0, -1]] = [-np.inf, np.inf]


def pdf(x):
    return np.exp(-x*x/2) / np.sqrt(2*np.pi)


mass = np.diff(ndtr(edges))
first = -np.diff(pdf(edges))
eps = 1 - np.sum(first**2 / mass)


def arrived(c, d):
    """Gain over local alone for sign of X with Cov(X, rotated Y)=(c,d)."""
    sd = np.sqrt(1-c*c)

    def moments(x):
        z = c*x/sd
        q = ndtr(z)
        return pdf(x) * np.array([q, x*q, d*pdf(z)/sd])

    # The negative sign's contribution is equal by central symmetry.
    prob, u, v = np.array([quad_vec(moments, l, r, epsabs=1e-17)[0]
                           for l, r in zip(edges, edges[1:])]).T
    return 2*np.sum((u*u+v*v)/prob) - (1-eps)


nodes, weights = np.polynomial.hermite.hermgauss(24)


def recoverable(var):
    """E of conditional explained fraction in a truncated unit normal."""
    mean = nodes[:,None]*np.sqrt(max(0.,2*(1-var)))
    grid = (edges-mean)/np.sqrt(var)
    prob = np.diff(ndtr(grid),axis=1)
    right = -np.diff(ndtr(-grid),axis=1)
    prob = np.where(grid[:,:-1]>0,right,prob)
    return weights @ np.sum(np.diff(pdf(grid),axis=1)**2/np.maximum(prob,1e-100),axis=1)/np.sqrt(np.pi)


def gaussian(p, axis):
    """Blind Gaussian test channel. Quantized local conditional mean, per 2D mode."""
    H = np.diag(np.sqrt([a, b]))

    def reduction(x):
        t, rate = x
        U = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        K = (U * (1-2.**(-2*np.array([rate, 1-rate])))) @ U.T
        err = np.eye(2) - H @ K @ H
        v = err @ axis
        return np.trace(H @ K @ H) + p*((v @ v)/(axis @ v)*recoverable(axis @ v)-(1-eps)), K[0, 0]

    best = min((minimize(lambda x: -reduction(x)[0], [angle, .9],
                         bounds=[(-np.pi, np.pi), (0., 1.)], tol=1e-12)
                for angle in [0., -np.pi/4, np.pi/2]), key=lambda r: r.fun)
    gain, fresh = reduction(best.x)
    return gain, 1+.5*np.log2(1-fresh)


def main():
    low = 1 + .5*np.log2(1-((g[0]-.02)/.99-.75*b)/a)
    high = -.5*np.log2(1-(g[1]-.005*a-.995*.0041)/b)
    literal = a*np.sin(h)**2/(1-a*np.cos(h)**2)
    assert low < .4823 and high > .5689 and eps < .0041
    assert abs(literal-.180106) < 1e-6 and abs(eps-.00130548) < 1e-8
    assert np.allclose(g, [.381972,.049504], atol=1e-6)
    rows = []
    for deg in range(0, 91, 5):
        t = np.deg2rad(deg)
        axis = np.array([np.cos(t), np.sin(t)])
        cross = np.diag(np.sqrt([a,b])) @ np.array([axis, [-axis[1],axis[0]]]).T
        gains = np.array([arrived(*pair) for pair in cross])
        if deg == 0:
            assert np.isclose(gains[1], g[1]) and gains[0] <= eps
        for p in P:
            f, o = (1-p)*g + p*gains
            mix = np.linspace(f, o, 33)
            rd, share = gaussian(p, axis)
            rows.append(dict(psi_degrees=deg, p=p, sign_F=f, sign_O=o,
                             half_mix=mix[16], best_mix=mix.max(),
                             old_bits=int(mix.argmax()), gaussian_extra=rd,
                             gaussian_old_conditional_rate=share,
                             local_gain=p*(1-eps), remote=32, local=192,
                             headers=32, total=256))
    with (OUT/'stage_a_sweep.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save('stage_a_summary.json', dict(modes=32, a=a, b=b, cov_FO=a**2*np.cos(4*h),
         epsilon=eps, sign_F=g[0], sign_O=g[1], low_upper=low, high_lower=high,
         low_half_bound=.99*(a/2+.75*b)+.02, high_half_bound=b/2+.005*a+.995*.0041,
         literal_exact_fresh_increment=literal, literal_ratio=literal/g[1],
         aligned_sign_F_arrived=(rows[0]['sign_F']-.99*g[0])/.01,
         gaussian='Blind Gaussian test channel, 64-bin local via Gauss-Hermite, ideal vector RD reference'))
    guard.done = True


if __name__ == '__main__':
    main()
