"""Six uniform (S,T,Y) states. All losses use a single binary probability."""
from fractions import Fraction as F
from math import log, log2, sqrt, atanh
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq, root
from scipy.special import xlogy


def entropy(x):
    return -(xlogy(x, x) + xlogy(1-x, 1-x)) / log(2)


def weak_log(p):
    return entropy(.5 + p/6)


def strong_log(p):
    return (entropy(2/3) + 2*entropy(.5 + (2*p-1)/6))/3


def gap(p):
    return strong_log(p) - weak_log(p)


def derivative(p):
    return (atanh(p/3)/3 - 4*atanh((2*p-1)/3)/9)/log(2)


def shared_log_support(p):
    # Tangencies of the dual upper bound h(q)-lambda*gap(q) <= c+m*q.
    def equations(x):
        a, b, lam = x
        slope = (entropy(b)-entropy(a)-lam*(gap(b)-gap(a)))/(b-a)
        return (log2((1-a)/a)-lam*derivative(a)-slope,
                log2((1-b)/b)-lam*derivative(b)-slope,
                100*((b-p)*gap(a)+(p-a)*gap(b))/(b-a))
    x = 2*p-1
    r = sqrt((6*x-1)/5)
    sol = root(equations, [(1-r)/2, (1+r)/2, 20.], tol=1e-12)
    a, b, lam = sol.x
    assert 0 < a < p < b < 1 and lam > 0 and max(abs(sol.fun)) < 1e-10
    # After clearing positive denominators, the second derivative has
    # precisely two roots between a and b, and none elsewhere in (0,1).
    q = Polynomial([0, 1])
    m, n = 9-q*q, 9-(2*q-1)**2
    poly = -m*n + lam*q*(1-q)*(8*m/3-n)
    roots = sorted(z.real for z in poly.roots() if abs(z.imag)<1e-9 and 0<z.real<1)
    assert len(roots)==2 and a < roots[0] < roots[1] < b
    return a, b, lam


def rate(p, metric, shared):
    """Report both support and channel to make the rate attainable."""
    x = 2*p-1
    if metric == 'log':
        inverted = p > LOG_START and p < 1
    elif metric == 'brier':
        inverted = .6 < p < 1
    else:
        inverted = 3/7 < p < 1  # 1+2|2p-1| < 3p
    lam = None
    if not inverted:
        a = b = p
    elif metric == 'log' and shared:
        a, b, lam = shared_log_support(p)
    else:
        if metric == 'log':
            r = brentq(lambda t: strong_log((1+t)/2)-weak_log(p), abs(x), 1, xtol=1e-15)
        elif metric == 'brier':
            r = sqrt((6*x-1)/5 if shared else (3*p*p-1)/2)
        else:
            r = (3*p-1)/2
        a, b = (1-r)/2, (1+r)/2
    weight = (p-a)/(b-a) if b>a else 0.
    info = entropy(p)-(1-weight)*entropy(a)-weight*entropy(b)
    def diff(q):
        w = q if shared else p
        if metric == 'log':
            return strong_log(q)-weak_log(w)
        if metric == 'brier':
            return (3*w*w-1-2*(2*q-1)**2)/108
        return (3*w-1-2*abs(2*q-1))/18
    residual = (1-weight)*diff(a)+weight*diff(b)
    assert residual <= 1e-12 and (not inverted or abs(residual)<1e-12)
    assert -1e-12 <= info <= entropy(p)+1e-12
    return dict(p=p, comparison='both_tagged' if shared else 'strong_only', metric=metric,
                rate_bits=float(info), q0=a, q1=b, prob_g1=weight,
                g1_given_s=weight*b/p if p else 0., g1_given_other=weight*(1-b)/(1-p) if p<1 else 0.,
                residual=float(residual), dual_lambda=lam)


LOG_START = brentq(gap, .6, .8, xtol=1e-15)


def witness():
    states = ['000','010','011','100','101','111']
    s,t,y = np.array([list(map(int,z)) for z in states]).T
    ps,pt = [(z[:,None]==z)/3 for z in (s,t)]
    pe = np.full((6,6),1/6)
    def scores(k):
        # A tagged output has 12 columns, its marginal need not be uniform.
        mass = k.mean(axis=0)
        post = (y@k)/(6*mass)
        return np.array([np.mean(y*(k@np.tile(y,k.shape[1]//6))+
                                 (1-y)*(k@np.tile(1-y,k.shape[1]//6))),
                         mass@entropy(post), mass@(post*(1-post)),
                         mass@np.minimum(post,1-post)])
    p = .75
    kernels = [p*ps+(1-p)*z for z in (pe,pt)]
    tagged = [np.hstack([p*ps,(1-p)*z]) for z in (pe,pt)]
    actual = np.array([scores(k) for k in kernels+tagged])
    expected = np.array([[13/24, weak_log(p), 15/64, 3/8],
                         [5/9, strong_log(p), 17/72, 7/18],
                         [13/24, .75*entropy(2/3)+.25, 11/48, 3/8],
                         [5/9, entropy(2/3), 2/9, 1/3]])
    errors = []
    for i in range(101):
        q = F(i,100)
        assert (3*q*q-1-2*(2*q-1)**2)/108 == (1-q)*(5*q-3)/108
        w,z = [scores(float(q)*ps+float(1-q)*m) for m in (pe,pt)]
        errors.append(abs(z[2]-w[2]-float((1-q)*(5*q-3)/108)))
    err = max(errors+[float(np.max(abs(actual-expected))),abs(gap(LOG_START))])
    assert err < 1e-12 and gap(.6)<0 and gap(.75)>0
    diff = kernels[1]@kernels[1]-kernels[0]@kernels[0]
    ops = dict(weak=kernels[0],strong=kernels[1],increment=kernels[1]-kernels[0],
               square_increment=diff)
    curves = [rate(i/100, metric, shared) for i in range(101)
              for shared in (False,True) for metric in ('brier','log','error')]
    return dict(states=states, columns=['agreement','log','brier','error'],
                scores=dict(zip(('weak','strong','weak_prov','strong_prov'),actual.tolist())),
                spectra={name:np.linalg.eigvalsh(k).tolist() for name,k in ops.items()},
                log_interval_open=[LOG_START,1], log_gap_at_point6=gap(.6),
                brier_grid_points=101, max_abs_error=err, grid_max_abs_error=max(errors),
                marginal_error=max(np.max(abs(k.mean(axis=0)-1/6)) for k in kernels),
                thresholds=[row for row in curves if row['p']==.75]), curves
