import numpy as np
from scipy.optimize import brentq, minimize_scalar
from math import log2

def theory():
    r = 448*8/1536
    d = .25/3+1.25*2/3
    k2 = np.arange(1,33,dtype=float)**2
    def gibbs(s):
        w = 2*np.exp2(-s*k2)
        z = 1+w.sum()
        v = (k2@w)/z
        return log2(z),v
    def bound(h):
        s = brentq(lambda s: sum(np.array(gibbs(s))*[1,s])+r/2-h,.1,30,xtol=1e-14)
        theta,v = gibbs(s)
        check = minimize_scalar(lambda u: -(h-r/2-gibbs(u)[0])/u,
                                bounds=(.1,30),method='bounded',options={'xatol':1e-13})
        assert abs(-check.fun-v)<1e-12 and abs((h-r/2-theta)/s-v)<1e-12
        return dict(s=s,log2_theta=theta,lower=v)
    full = bound(2)
    s = brentq(lambda u:gibbs(u)[1]-.1*d,.1,30)
    h = r/2+gibbs(s)[0]+s*.1*d
    assert h<1.7034 and bound(1.7034)['lower']>.1*d and full['lower']>.1*d
    bound_payload = bound(1.7034)
    # Also give the conservative bound when every bit of header is free to encode X.
    r += 128/1536
    conservative = bound(2)
    assert conservative['lower']>.1*d
    return dict(h2=full,h17034_at_payload=bound_payload,critical_h=h,
                conservative_all_header=conservative,hard_slope=d,hard_at_010=.1*d,
                crossing_e=full['lower']/d,strict_gap=full['lower']-.1*d)
