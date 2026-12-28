import sys
sys.addaudithook(__import__("guard").audit)
import csv
import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr
from guard import OUT, dump, log

W = .02
Q = [.001,.05,.15,.25,.35,.48]
pdf = lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)
f = lambda r: 1 - 4.**(-r)


def bins(bits, optimize):
    t = np.r_[-np.inf, np.arange(1-2**(bits-1), 2**(bits-1))*.5, np.inf]
    for _ in range(1000):
        p = np.diff(ndtr(t))
        m = -np.diff(pdf(t))/p
        new = (m[:-1]+m[1:])/2
        if not optimize or max(abs(new-t[1:-1])) < 1e-14:
            return t, p @ (m*m)
        t[1:-1] = new
    raise ArithmeticError


def envelope():
    knot = brentq(lambda y: np.exp(y)-1-2*y, .1, 2)/np.log(4)
    cav = lambda r: f(knot)**2*r/knot if r < knot else f(r)**2
    table = []
    for q in Q:
        result = minimize_scalar(lambda r: 1.04-W*f(3-r)-q*cav(r), bounds=(0,3),
                                 method="bounded", options={"xatol":1e-13})
        table.append(dict(q=q, r=result.x, D=result.fun))
    return dict(knot=knot, majority=W/(2*f(1.5)), sweep=table)


def explained(t, rho, other=None):
    """Raw explained variance of X*Y given one bin and given both bins."""
    sd = np.sqrt(1-rho**2)

    def row(x):
        z = ((t if other is None else other)-rho*x)/sd
        p = np.diff(ndtr(z))
        y = rho*x*p-sd*np.diff(pdf(z))
        return pdf(x)*np.array([p, x*y])

    cells = np.array([quad_vec(row, a, b, epsabs=1e-13, epsrel=1e-12)[0]
                      for a,b in zip(t,t[1:])])
    p, m = cells[:,0], cells[:,1]
    assert abs(p.sum()-1)<1e-11 and abs(m.sum()-rho)<1e-11
    def var(a,b):
        return np.sum(np.divide(b*b,a,out=np.zeros_like(a),where=a>0))-rho*rho
    return var(p.sum(1),m.sum(1)), var(p,m)


def mixed_phase(rho,lm):
    """Upper hull of raw gains, including unequal Lloyd splits at the two sites."""
    ts = [np.array([-np.inf,np.inf])]+[bins(i,True)[0] for i in (1,2,3)]
    single = [explained(t,rho)[0] for t in ts]
    lines = []
    for i in range(4):
        for j in range(i,4):
            b = explained(ts[i],rho,ts[j])[1]
            a = single[i]+single[j]
            lines.append((.5*(W*(lm[3-i]+lm[3-j])+a),b-a,i,j))
    hull = []
    for intercept,slope,i,j in lines:
        lo,hi = 0.,.5
        for offset,gradient,_,_ in lines:
            diff = slope-gradient
            if abs(diff)<1e-12:
                if offset>intercept+1e-12:
                    hi = -1
            elif diff>0:
                lo = max(lo,(offset-intercept)/diff)
            else:
                hi = min(hi,(offset-intercept)/diff)
        if hi-lo>1e-10:
            hull.append(dict(start=lo,end=hi,bits=[i,j],offset=intercept,slope=slope))
    assert abs(sum(x['end']-x['start'] for x in hull)-.5)<1.e-8
    return dict(rho=rho,intervals=sorted(hull,key=lambda x:x['start']))


def phase(t,g,rho):
    a,b = explained(t,rho)
    var = 1+rho**2
    exact = 2*rho**2/var
    numeric = quad(lambda x: (rho*(x*x-1))**2*pdf(x), -np.inf,np.inf)[0]/var
    assert abs(numeric-exact)<1e-10
    slope = b-2*a
    raw = (W*g-a)/slope
    unit = (W*g*var-a)/slope
    return dict(rho=rho,R2=exact,integrated=numeric,single_gain=a,joint_gain=b,
                slope=slope,q_star_raw=raw,q_star_unit=unit,
                gap_low=W*g-a-.001*slope,gap_high=W*g-a-.48*slope,
                raw_regime='U_to_X' if 0<=raw<=.5 and slope>0 else 'X_everywhere')


def main():
    t,g = bins(3,False)
    lm = [0]+[bins(i,True)[1] for i in range(1,4)]
    low = .01*f(1.5)-minimize_scalar(lambda r: -.01*f(3-r)-.001*f(r),
                                      bounds=(0,3),method='bounded').fun
    high = W+.48*f(1.5)
    assert low < W*g and high < .48*g*g
    scalar = [dict(q=q,D_by_X_bits=[1.04-W*lm[3-i]-q*lm[i]**2 for i in range(4)])
              for q in Q+[.020785]]
    def boundary(q,unit):
        def gap(r):
            a,b = explained(t,r)
            return W*g*(1+unit*r*r)-a-q*(b-2*a)
        return brentq(gap,0,.4)
    summary = dict(pairs=32,uniform_gain=g,lloyd_gains=lm,DU=1.04-W*g,DX=1.04-.48*g*g,
                   q_star=W/g,DiD=-.479*g*g,lloyd_DX=1.04-.48*lm[3]**2,
                   low_bound=low,high_bound=high,low_feasible=W*g,high_feasible=.48*g*g,
                   envelope=envelope(),scalar=scalar,leakage_boundary=1/3,
                   raw_zero=boundary(0,False),raw_low=boundary(.001,False),
                   unit_zero=boundary(0,True),unit_low=boundary(.001,True))
    summary['mixed_phase'] = [mixed_phase(r,lm) for r in (0.,.2,.4,.6,.75,.9)]
    summary['redundancy_boundary'] = brentq(lambda r:np.dot(explained(t,r),[-2,1]),.6,.75,xtol=1e-10)
    rows = [phase(t,g,r) for r in sorted(set([i/100 for i in range(91)]+
              [1/3,.333,summary['raw_low'],summary['unit_low']]))]
    with (OUT/'stage_a_rho_phase_diagram.csv').open('w') as stream:
        writer = csv.DictWriter(stream, rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    dump('stage_a_summary.json',summary)
    print(summary)
    log('stage_a')


if __name__ == '__main__':
    main()
