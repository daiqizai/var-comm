"""Exact finite-population posterior and independent cross-bank risks."""
import guard
import numpy as np

LOSSES = ('mse','axis','cnd','bayes','support','unsupported','effective','bias')
EDGES = np.linspace(0,np.pi,19)


def dot(a,b):
    return np.einsum('ij,ij->i',a,b)


def groups(c,r):
    i = np.argsort(c,kind='stable')
    return np.split(i,np.cumsum(np.bincount(c,minlength=2**r))[:-1])


def structural(src,i,bank,j,w):
    # j sorted on [0,pi). Negative dots lie outside the interval t +/- pi/2.
    t = src.t[i]
    p = np.vstack(([0.,0.],np.cumsum(bank.u[j]*w[:,None],axis=0)))
    a,b = np.searchsorted(bank.t[j],[t-np.pi/2,t+np.pi/2])
    axis = 2-2*dot(src.u[i],2*(p[b]-p[a])-p[-1])
    # max_h E|u.h| = max_signs ||sum w sign u||. On the half-circle
    # optimal signs change at most once, up to a global negation.
    vectors = p[-1]-2*p
    best = vectors[np.argmax(dot(vectors,vectors))]
    direction = best/np.linalg.norm(best)
    bayes = 2-2*np.abs(src.u[i]@direction)
    v = (bank.v[j]*w[:,None]).sum(axis=0)
    cnd = 1-src.v[i]@v
    return axis,cnd,bayes,1-v@v


def evaluate(src,code,bank,ref,r):
    c,d = code>>(8-r),ref>>(8-r)
    left,right = groups(c,r),groups(d,r)
    raw = np.array([len(k) for k in right])
    distinct = np.array([len(np.unique(bank.g[k])) for k in right])
    vals = np.empty((len(src.t),len(LOSSES)))
    pred = np.zeros(18)
    variance = cnd_check = 0.
    fallback = {}
    for cell,i in enumerate(left):
        if not len(i):
            continue
        mass = src.w[i].sum()
        j = right[cell]
        if not len(j):
            for depth in range(r-1,-1,-1):
                j = np.flatnonzero((d>>(r-depth))==(cell>>(r-depth)))
                if len(j):
                    fallback[cell] = dict(depth=depth,parent=cell>>(r-depth),
                                          patches=len(i),mass=mass)
                    break
        j = j[np.argsort(bank.t[j])]
        w = bank.w[j]/bank.w[j].sum()
        eff = 1/np.sum(np.bincount(bank.g[j],weights=w)**2)
        pred += mass*np.bincount(np.searchsorted(EDGES[1:-1],bank.t[j],side='right'),
                                weights=w,minlength=18)
        axis,cnd,bayes,cnd_cell = structural(src,i,bank,j,w)
        mean = np.einsum('i,ij->j',w,bank.x[j])
        v = w@bank.norm[j]-mean@mean/256
        xi = src.x[i]
        bias = np.einsum('i,ij->j',src.w[i]/mass,xi)-mean
        mse = src.norm[i]+w@bank.norm[j]-2*np.einsum('ij,j->i',xi,mean)/256
        vals[i,:4] = np.column_stack([mse,axis,cnd,bayes])
        vals[i,4:] = [distinct[cell]>=20,raw[cell]==0,eff,bias@bias/256]
        variance += mass*v
        cnd_check += mass*cnd_cell
    agg = np.array([np.bincount(src.g,weights=y)/src.count for y in vals.T]).T
    assert np.isfinite(agg).all() and vals.min()>-1e-11
    avg = dict(zip(LOSSES,agg.mean(axis=0)))
    if src is bank:
        assert abs(avg['mse']-2*variance)<1e-12
        assert abs(avg['cnd']-cnd_check)<1e-12
        assert avg['bayes']<=avg['axis']+1e-12
    obs = np.histogram(src.t,EDGES,weights=src.w)[0]
    avg.update(variance=variance,tv=.5*abs(pred-obs).sum())
    stats = dict(ref_count=raw.tolist(),distinct=distinct.tolist(),backoff=fallback,
                 source_mass=np.bincount(c,weights=src.w,minlength=2**r).tolist(),
                 predicted_orientation=pred.tolist(),source_orientation=obs.tolist())
    return avg,agg,stats


def check_direct():
    from corpus import Population
    rng = np.random.default_rng(882)
    x = rng.normal(size=(24,256))
    src = Population(x,rng.random(24)*np.pi,np.repeat([0,1,2],[4,9,11]),list('abc'),24)
    ref = src.half()
    c = np.arange(24,dtype=np.uint8)*8
    for b in (ref,src):
        for r in (2,4,6,8):
            avg,agg,stats = evaluate(src,c,b,c[:len(b.t)],r)
            exact = []
            for i,t in enumerate(src.t):
                for depth in range(r,-1,-1):
                    j = (c[:len(b.t)]>>(8-depth)) == (int(c[i])>>(8-depth))
                    if j.any():
                        break
                d = t-b.t[j]
                exact.append(np.average([np.mean((x[i]-b.x[j])**2,axis=1),
                                    2-2*abs(np.cos(d)),1-np.cos(2*d)],axis=1,weights=b.w[j]))
            np.testing.assert_allclose([avg[k] for k in LOSSES[:3]],src.w@np.array(exact),
                                       atol=1e-12,rtol=0)
