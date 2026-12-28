import sys
sys.addaudithook(__import__("guard").audit)
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor

QS = np.array([.001,.05,.15,.25,.35,.48])
P = np.column_stack((QS,.5-QS,.5-QS,QS))  # 11,10,01,00
WEIGHTS = [.01,.02,.05,.1,.5,1.]


def standard(x,n):
    mu = x[:n].mean(0)
    scale = x[:n].std(0).clip(min=1.e-7)
    return (x-mu)/scale,mu,scale


def ridge(x,y,n,penalty=.032):
    z,_,_ = standard(x,n)
    a = z[:n]
    mu = y[:n].mean(0)
    coef = np.linalg.solve(a.T@a + n*penalty*np.eye(a.shape[1]),a.T@(y[:n]-mu))
    return mu + z@coef


def pca(x,n,d):
    z = x - x[:n].mean(0)
    _,v = np.linalg.eigh(z[:n].T@z[:n])
    return z@v[:,::-1][:,:d]


def whiten(x,n):
    z = x-x[:n].mean(0)
    s,v = np.linalg.eigh(z[:n].T@z[:n]/n)
    return z@(v/s.clip(min=1e-8)**.5)@v.T


def controls(xs,extras,c,n,m):
    l,r = xs
    a,b = [whiten(pca(x,n,8),n) for x in xs]
    b = whiten(b-a@(a[:n].T@b[:n]/n),n)
    assert np.max(abs(a[:n].T@b[:n]/n))<1.e-6
    additive = (a+b)/np.sqrt(2)
    features = []
    residual = c.copy()
    for x,extra in zip(xs,extras):
        full = np.column_stack((x,extra))
        z = standard(pca(standard(full,n)[0],n,20),n)[0]
        i,j = np.triu_indices(20)
        # Local nonlinear statistics include energy at each candidate.
        poly = np.column_stack((full,z[:,i]*z[:,j],x.reshape(len(x),-1,32).var(2)))
        residual -= ridge(poly,c,n,.3)
        features.append((full,poly))
    residual = standard(residual,n)[0]
    targets = np.column_stack((c,residual))
    truth = targets[m:].reshape(-1,2,8)
    stats = []
    for side,(full,poly) in zip('LR',features):
        rf = RandomForestRegressor(n_estimators=72,min_samples_leaf=6,max_features="sqrt",
                                   random_state=771,n_jobs=1)
        trees = []
        for y in (c,residual):
            rf.fit(poly[:m],y[:m])
            trees.append(rf.predict(poly[m:]))
        preds = dict(ridge=ridge(full,targets,m,.2)[m:],poly=ridge(poly,targets,m,.35)[m:],
                     forest=np.column_stack(trees))
        for model,pred in preds.items():
            err = (truth-pred.reshape(truth.shape))**2
            for i,name in enumerate(('raw','res')):
                row = dict(target=name,side=side,model=model,sse=err[:,i].mean(),
                           second=(truth[:,i]**2).mean())
                row.update({f'mean{k}':v for k,v in enumerate(truth[:,i].mean(0))})
                stats.append(row)
    return residual,additive,stats


def book(z,n,bits):
    # Independent Lloyd updates for each scalar or two-dimensional subvector.
    k = 1<<bits
    if z.shape[1]==1:
        centroids = np.quantile(z[:n],(np.arange(k)+.5)/k,axis=0)
    else:
        centroids = z[np.random.default_rng(17).choice(n,k,replace=False)].copy()
    for _ in range(16):
        idx = cdist(z[:n],centroids,'sqeuclidean').argmin(1)
        counts = np.bincount(idx,minlength=k)
        sums = np.stack([np.bincount(idx,x,minlength=k) for x in z[:n].T],1)
        updated = np.divide(sums,counts[:,None],out=centroids.copy(),where=counts[:,None]>0)
        if np.array_equal(centroids,updated):
            break
        centroids = updated
    return cdist(z,centroids,'sqeuclidean').argmin(1),centroids,bits


class Terminal:
    """Fit offline with paired supervision. Online assignments use only local scores."""
    def __init__(self,u,x,other,c,n):
        self.n = n
        self.u = pca(u,n,32)
        self.x = pca(x,n,32)
        # Reduced-rank regression (regularized canonical directions) on polynomial features.
        z = standard(self.x,n)[0]
        aug = np.column_stack((z,z*z))
        cross = whiten(pca(other,n,24),n)
        target = np.column_stack((c,cross))
        t = whiten(aug,n)
        _,_,vt = np.linalg.svd(target[:n].T@t[:n],full_matrices=False)
        self.canonical = t@vt.T
        self.mu = x[:n].mean(0)
        self.back = {}
        for key,arr in [('p',self.x),('c',self.canonical)]:
            self.back[key] = np.linalg.lstsq(arr[:n],x[:n]-self.mu,rcond=None)[0]
        self.books = {}
        self.packets = {}

    def send(self,choice,regime=0):
        if (choice,regime) in self.packets:
            return self.packets[choice,regime]
        k,style = choice
        width = 2 if style in ('vq','tilt','cvq') else 1
        key = 'c' if style in ('cca','cvq') else 'p'
        assert k%width==0
        codes = []
        for branch,arr,count in [(key,self.x if key=='p' else self.canonical,k),
                                 ('u',self.u,32-k)]:
            for i in range(0,count,width):
                pos = len(codes)*width
                bits = 3*width
                if style=='tilt':
                    bits += 1 if pos<16 else -1
                if style=='meta' and pos>=29:
                    bits -= 1
                tag = (branch,i,width,bits)
                if tag not in self.books:
                    self.books[tag] = book(arr[:,i:i+width],self.n,bits)
                codes.append(self.books[tag])
        # Serialize, then recover all receiver inputs solely from the bitstream.
        meta = 3 if style=='meta' else 0
        bits = np.column_stack([((idx[:,None] >> np.arange(b)) & 1).astype('uint8')
                                for idx,_,b in codes])
        assert bits.shape[1]+meta == 96
        framed = np.pad(bits,((0,0),(16+meta,0)))
        framed[:,:16] = (np.arange(len(bits))[:,None] >> np.arange(16)) & 1
        if meta:
            framed[:,16:19] = (regime >> np.arange(3)) & 1
        payload = np.packbits(framed,axis=1)
        if meta:
            assert np.all(np.unpackbits(payload,axis=1)[:,16:19]@[1,2,4]==regime)
        assert payload.shape[1]==14
        stream = np.unpackbits(payload,axis=1)[:,16+meta:]
        decoded = []
        pos = 0
        for _,centroids,b in codes:
            decoded.append(centroids[stream[:,pos:pos+b]@(1<<np.arange(b))])
            pos += b
        z = np.column_stack(decoded)
        xhat = z[:,:k]@self.back[key][:k]+self.mu
        bx = sum(item[2] for item in codes[:k//width])
        result = np.column_stack((z,z*z)),xhat,bx,96-meta-bx,meta
        self.packets[choice,regime] = result
        return result


def decode(pair,target,n):
    left,right = pair
    x,y = left[1],right[1].reshape(len(target),8,32)
    prod = np.einsum('nd,nkd->nk',x,y)
    both = np.column_stack((left[0],right[0],prod))
    zero = np.broadcast_to(target[:n].mean(0),target.shape)
    return [ridge(both,target,n),ridge(left[0],target,n),ridge(right[0],target,n),zero]


def risks(preds,target,start,stop):
    err = (np.stack([p[start:stop] for p in preds])-target[start:stop])**2
    # Each target component is averaged over its coordinates, then over patches.
    return np.column_stack([err[:,:,:64].mean((1,2))*2]+
                           [err[:,:,i:i+8].mean((1,2)) for i in (64,72,80)])


def downstream(preds,m,mu,scale,grid,gt):
    logits = np.stack([p[m:,64:72] for p in preds])*scale+mu
    # Temperature fixed in raw inner-product units.
    probs = np.exp((logits-logits.max(2,keepdims=True))/.08)
    disparity = probs@grid/probs.sum(2)
    err = abs(disparity-gt[m:])
    return np.column_stack((err.mean(1),(err**2).mean(1)))


def fit_fold(data):
    grid,(u,v,l,r,left_extra,right_extra,gt,cost),n,m = data
    u,v = [standard(x,n)[0] for x in (u,v)]
    c,mu,scale = standard(cost,n)
    residual,additive,leaks = controls([l,r],[np.c_[u,left_extra],np.c_[v,right_extra]],c,n,m)
    target = np.column_stack((u,v,c,residual,additive))
    tx = [Terminal(u,l,r,c,n),Terminal(v,r,l,c,n)]

    def messages(pair):
        return [t.send(choice) for t,choice in zip(tx,pair)]

    @lru_cache(None)
    def validation(pair):
        return P@risks(decode(messages(pair),target,n),target,n,m)

    @lru_cache(None)
    def heldout(pair):
        msg = messages(pair)
        pred = decode(msg,target,m)
        result = np.column_stack((risks(pred,target,m,None), downstream(pred,m,mu,scale,grid,gt)))
        return result

    def score(pair,j,w=.02,col=1):
        val = validation(pair)
        return (val[:,col]+w*val[:,0])[j] if j is not None else (val[:,col]+w*val[:,0]).mean()

    explicit = [((k,'scalar'),)*2 for k in range(33)]
    charged = [((k,'meta'),)*2 for k in range(33)]

    def choose(pool,j=None,w=.02,col=1):
        return min(pool,key=lambda pair:score(pair,j,w,col))

    def classical(j,start):
        # Alternate terminal codebook banks, partition, and all four decoder fits.
        # Joint seeds avoid requiring two individually favorable switches.
        seeds = [start]+[((k,s),)*2 for s in ('vq','cca','cvq','tilt') for k in range(0,33,4)]
        pair = choose(seeds,j)
        for _ in range(3):
            before = pair
            for side in (0,1):
                center = pair[side][0]
                pool = [pair]
                for style in ('scalar','vq','cca','cvq','tilt'):
                    for k in sorted({0,8,16,24,32,center,center-2,center+2,2*(center//2)}):
                        if 0<=k<=32 and (k%2==0 or style in ('scalar','cca')):
                            option = list(pair)
                            option[side] = k,style
                            pool.append(tuple(option))
                pair = choose(pool,j)
            if before==pair:
                break
        return pair

    fixed = choose(explicit)
    cu,cx = choose(explicit[:15]),choose(explicit[18:])
    rows,alloc = [],[]
    for pool in (explicit,charged):
        for pair in pool:
            va = validation(pair)
            test = heldout(pair)
            row = dict(style=pair[0][1],k=pair[0][0],bx=messages(pair)[0][2])
            for i,key in enumerate(('u','c','res','add')):
                for j in (0,5):
                    row[f'val_{key}{j}'] = va[j,i]
                for state,val in zip(('11','10','01','00'),test[:,i]):
                    row[key+state] = val
            alloc.append(row)

    for j,q in enumerate(QS):
        adaptive = choose(explicit,j)
        dp = classical(j,adaptive)
        choices = dict(CU=cu,CX=cx,Fixed=fixed,Adaptive=adaptive,DPVQ=dp,
                       Receiver=fixed,Charged=choose(charged,j),
                       ResFixed=choose(explicit,None,.02,2),ResAdaptive=choose(explicit,j,.02,2),
                       ResCU=choose(explicit[:15],None,.02,2),ResCX=choose(explicit[18:],None,.02,2))
        for method,pair in choices.items():
            msg = messages(pair)
            if method=="Charged":
                for t,choice,ref in zip(tx,pair,msg):
                    assert np.array_equal(t.send(choice,j)[0],ref[0])
            risk = heldout(pair)
            if method=='Receiver':
                # Each state has a positive constant likelihood under the given q.
                # Normalizing its training weights leaves exactly the original fit.
                assert np.all(P[j]>0)
                repeated = decode(msg,target,m)
                assert np.allclose(risk[:,:4],risks(repeated,target,m,None))
            row = dict(q=q,method=method,header1=16,header2=16,total_bits=224)
            for i,(choice,packet) in enumerate(zip(pair,msg),1):
                row.update({f'k{i}':choice[0],f'code{i}':choice[1],f'bx{i}':packet[2],
                            f'bu{i}':packet[3],f'meta{i}':packet[4]})
            for i,key in enumerate(('u','c','res','add','epe','mse')):
                for state,value in zip(('11','10','01','00'),risk[:,i]):
                    row[key+state] = value
            rows.append(row)
    info = dict(n_fit=n,n_validation=m-n,n_test=len(gt)-m,step=int(grid[1]),
                beyond_grid=float(np.mean(gt[m:]>grid[-1])),pairs_searched=validation.cache_info().currsize)
    return rows,alloc,leaks,info
