import guard
from data import ledger,aggregate,errors,write_cache
from progressive import plans
import numpy as np
from sklearn.cluster import KMeans

DEPTH = 6
K = 4
DIM = 192

def basis(x):
    # Reserve private principal subspaces, then diagonalize the joint residual.
    # All rows are orthogonal in the utility-weighted feature space.
    private = np.zeros((24,816))
    for block,dst in [(slice(0,768),slice(0,16)),(slice(768,None),slice(16,24))]:
        y = x[:,block]
        private[dst,block] = np.linalg.eigh(y.T@y)[1][:,-(dst.stop-dst.start):].T
    residual = x-(x@private.T)@private
    joint = np.linalg.eigh(residual.T@residual)[1][:,-(DIM-24):].T
    mat = np.vstack((private,joint))
    if not np.allclose(mat@mat.T,np.eye(DIM),atol=1e-6):
        mat = np.linalg.qr(mat.T)[0].T
    assert np.allclose(mat@mat.T,np.eye(DIM),atol=1e-6)
    return mat

class Tree:
    """Split each scalar at its current centroid and encode residual signs."""
    def __init__(self,z):
        n,d = z.shape
        self.rows = np.arange(d)
        self.book = np.zeros((DEPTH+1,d,2**DEPTH))
        self.rec = np.zeros((d,DEPTH+1,n),dtype='f')
        cost = np.empty((d,DEPTH+1))
        labels = np.zeros((n,d),int)
        node = np.zeros_like(z)
        for k in range(DEPTH+1):
            if k:
                labels = labels*2+(z>=node)
                ix = (labels+self.rows*2**k).ravel()
                size = d*2**k
                counts = np.bincount(ix,minlength=size)
                centers = np.bincount(ix,z.ravel(),minlength=size)/np.maximum(counts,1)
                self.book[k,:,:2**k] = centers.reshape(d,-1)
                node = centers[ix].reshape(n,d)
            cost[:,k] = ((z-node)**2).mean(0)
            self.rec[:,k] = node.T
        self.cost = cost

    def codes(self,z):
        labels = np.zeros(z.shape,int)
        for k in range(DEPTH):
            labels = 2*labels+(z>=self.book[k,self.rows,labels])
        return labels

    def values(self,bits):
        return self.rec[self.rows,bits].T

    def decode(self,labels,bits):
        return self.book[bits,self.rows,labels]

class Local:
    def __init__(self,y):
        self.mu = y.mean(0)
        y = y-self.mu
        self.mat = basis(y)
        self.tree = Tree(y@self.mat.T)
        self.y = y.astype('f')
        self.mat = self.mat.astype('f')

    def refit(self,bits):
        # Ridge on standardized scalar reconstructions, centered on PCA synthesis.
        q = self.tree.values(bits)
        active = np.flatnonzero(bits)
        base = self.mat.copy()
        v = q[:,active]
        scale = np.maximum(v.std(0),1e-8)
        v = v/scale
        residual = self.y-q@base
        gram = v.T@v
        gram.flat[::len(active)+1] += .12*len(v)
        base[active] += np.linalg.solve(gram,v.T@residual)/scale[:,None]
        return base

    def exchange(self,bits,lo,hi):
        # Exact post-ridge SSE changes for +/- one bit with decoder frozen.
        # Restrict to 16 most promising donors/recipients, then refit.
        bits = bits.copy()
        dec = self.refit(bits)
        q = self.tree.values(bits)
        err = q@dec-self.y
        grad = err@dec.T
        norm = (dec**2).sum(1)
        for _ in range(4):
            def candidates(sign,valid):
                delta = self.tree.values(np.clip(bits+sign,0,DEPTH))-q
                change = (delta*(2*grad+delta*norm)).sum(0)
                ok = np.flatnonzero(valid)
                pick = ok[change[ok].argsort()[:16]]
                return pick,delta[:,pick],change[pick]
            i,a,c = candidates(-1,bits>lo)
            j,b,d = candidates(1,bits<hi)
            if not len(i)*len(j):
                break
            change = c[:,None]+d+2*(a.T@b)*(dec[i]@dec[j].T)
            change[i[:,None]==j] = np.inf
            u,v = np.unravel_index(change.argmin(),change.shape)
            if change[u,v]>=-1e-9:
                break
            for k,delta,sign in ((i[u],a[:,u],-1),(j[v],b[:,v],1)):
                bits[k] += sign
                q[:,k] += delta
                grad += delta[:,None]*(dec@dec[k])
        return bits, dec

    def design(self,r):
        oracle,dp,tight = plans(self.tree.cost,r-2,2*r-2)
        cache = {}
        def improve(b,lo,hi):
            key = tuple(np.broadcast_to(x,b.shape).tobytes() for x in (b,lo,hi))
            if key not in cache:
                a,m = self.exchange(b,lo,hi)
                cache[key] = (a,self.refit(a) if np.any(b!=a) else m)
            return cache[key]
        designs = {}
        for p,(a,b) in dp.items():
            # Refine the more heavily weighted endpoint first.
            if p>=.5:
                short = improve(a,0,b)
                long = improve(b,short[0],DEPTH)
            else:
                long = improve(b,a,DEPTH)
                short = improve(a,0,long[0])
            assert np.all(short[0]<=long[0])
            designs[p] = (short,long)
        designs['O'] = tuple(improve(t,0,DEPTH) for t in oracle)
        for s,l in designs.values():
            assert (s[0].sum(),l[0].sum())==(r-2,2*r-2)
        return designs,tight

def indices(a,b):
    i,k = np.where((np.arange(DEPTH)>=np.asarray(a).reshape(-1,1)) &
                   (np.arange(DEPTH)<b[:,None]))
    return i,k

def encode(bank,x,labels,mode,r,endpoint):
    raw = np.empty((len(x),r*(endpoint+1)//8),np.uint8)
    for k,(model,design,_) in enumerate(bank):
        mask = labels==k
        paths = model.tree.codes((x[mask]-model.mu)@model.mat.T)
        short,long = design[mode]
        i,j = indices(0,short[0])
        if endpoint:
            if mode=='O':
                i,j = indices(0,long[0])
            else:
                u,v = indices(short[0],long[0])
                i,j = np.r_[i,u],np.r_[j,v]
        header = np.tile([k//2,k%2],(mask.sum(),1))
        payload = (paths[:,i]>>(DEPTH-1-j))&1
        raw[mask] = np.packbits(np.column_stack((header,payload)).astype('B'),axis=1)
    return raw

def decode(bank,raw,mode,r):
    bits = np.unpackbits(raw,axis=1)
    labels = bits[:,0]*2+bits[:,1]
    endpoint = int(bits.shape[1]==2*r)
    y = np.empty((len(raw),816))
    for k,(model,design,_) in enumerate(bank):
        mask = labels==k
        plan = design[mode]
        widths,matrix = plan[endpoint]
        paths = np.zeros((mask.sum(),DIM),int)
        offset = 2
        segments = [(0,widths)]
        if endpoint and mode!='O':
            segments = [(0,plan[0][0]),(plan[0][0],widths)]
        for start,end in segments:
            # Independent parser consumes each coordinate's MSB-first fragment.
            for i,width in enumerate(end-start):
                if width:
                    for j in range(width):
                        paths[:,i] = 2*paths[:,i]+bits[mask,offset+j]
                    offset += width
        assert offset==raw.shape[1]*8
        y[mask] = model.mu+model.tree.decode(paths,widths)@matrix
    return y

def features(train,test,w):
    scale = np.r_[np.full(768,np.sqrt(w/768)),np.full(48,np.sqrt(1/48))]
    return train*scale,test*scale,scale,{}

def run(ids,shared,test,r,seed,f,task):
    train,x,scale,store = shared
    if seed not in store:
        store.clear()
        km = KMeans(n_clusters=K,n_init=4,random_state=seed,algorithm='lloyd').fit(train)
        labels = km.predict(x)
        store[seed] = [Local(train[km.labels_==k]) for k in range(K)],labels
    local,labels = store[seed]
    bank = [(m,*m.design(r)) for m in local]
    counts = []
    def evaluate(mode):
        full = encode(bank,x,labels,mode,r,1)
        short = encode(bank,x,labels,mode,r,0)
        if mode!='O':
            assert np.array_equal(short,full[:,:r//8])
        losses = []
        for b,raw in ((r,short),(2*r,full)):
            counts.append(ledger(raw,b))
            y = decode(bank,raw,mode,r)
            for k,(model,design,_) in enumerate(bank):
                mask = labels==k
                paths = model.tree.codes((x[mask]-model.mu)@model.mat.T)
                widths,mat = design[mode][int(b==2*r)]
                z = model.tree.decode(paths>>(DEPTH-widths),widths)
                assert np.allclose(y[mask],model.mu+z@mat)
            losses.append(errors(test,y/scale))
        return np.stack(losses,1)
    fixed,ac,al,oracle = map(evaluate,(.4,.7,.2,'O'))
    alloc = np.array([[[b for b,m in designs[p]] for p in (.4,.7,.2,'O')]
                      for _,designs,_ in bank])
    write_cache(f'C_{f}_{seed}_{task}_{r}',ids=np.unique(ids),checks=counts,
                tight=[t for _,_,t in bank],alloc=alloc,
                CF=aggregate(ids,[fixed]*2),CA=aggregate(ids,[ac,al]),CO=aggregate(ids,[oracle]*2))
