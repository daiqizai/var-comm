import guard
import numpy as np

def gaussian(r, w, reverse=False):
    # Per-block Gaussian D(R) for 128 iid unit-variance coordinates.
    # Equal weights across endpoints => clipped water filling at each rate.
    # With reversed priorities the long-only A optimum is below the short-only one,
    # so the nesting boundary binds. Minimize C*2^-u + D*2^u on [0,r/64].
    def solve(p):
        if reverse:
            c = w*p + (1-p)
            d = p*2**(-r/64) + w*(1-p)*2**(-2*r/64)
            x = y = float(np.clip(32*np.log2(c/d), 0, r))
            assert max(0,r-128) <= x <= min(r,r/2+128)
        else:
            x,y = [float(np.clip(t/2+32*np.log2(w),0,t)) for t in (r,2*r)]
        assert x <= y <= x+r
        a,b = (1,w) if reverse else (w,1)
        loss = p*(w*2**(-x/64)+2**((x-r)/64)) + (1-p)*(a*2**(-y/64)+b*2**((y-2*r)/64))
        return dict(A_short=x, A_total=y, loss=loss)
    return envelope(solve, (.94,.02,.25) if reverse else (.70,.20,.40))

def envelope(solve, probs):
    u,v,m = probs
    assert np.isclose(u*m+v*(1-m),m)
    s,l,f = map(solve, probs)
    switch = m*s['loss']+(1-m)*l['loss']
    return dict(probs=probs, S=s,L=l,fixed=f,switched=switch,
                gain_pct=0.0+round(100*(1-switch/f["loss"]),10))

def witness():
    x = np.array([(-1,1),(-3,0),(1,-2),(-3,3),(-2,0),(-1,2)])
    q = np.indices((4,)*6).reshape(6,-1).T
    def distortion(labels):
        same = labels[:,:,None] == labels[:,None,:]
        return ((x-(same@x)/same.sum(2)[:,:,None])**2).sum((1,2))/6
    a,b = distortion(q//2), distortion(q)
    def solve(p):
        loss = p*a+(1-p)*b
        i = loss.argmin()
        return dict(leaves=q[i].tolist(),short=a[i],long=b[i],loss=loss[i])
    return dict(trees=len(q), **envelope(solve,(.70,.20,.40)))

if __name__ == '__main__':
    results = {'witness': witness()}
    for r, old in [(128,25.2712),(256,16.1899)]:
        for w in [1,4,16]:
            g = gaussian(r,w,w==16)
            assert round(g['gain_pct'],4)==(old if w==16 else 0)
            results[f'{r}_{w}'] = g
    assert round(results['witness']['gain_pct'],4)==13.6571
    guard.save('stage_a_summary.json',results)
    guard.certify('A')
    print({k:v['gain_pct'] for k,v in results.items()})
