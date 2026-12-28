import guard
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

NAMES = ['Indep-Unaligned-PVQ','Indep-PhaseAware-Deployable','Indep-PhaseAware-Shuffled',
         'Indep-PhaseAware-Oracle','Joint-Stereo-PVQ','DispComp-Pred-PVQ']
RATES = (256,512,1024)
SEED = 61


def nearest(x,centers):
    return torch.cat([(2*t@centers.T-centers.square().sum(1)).argmax(1) for t in x.split(8192)])


def codebook(x,n):
    c = x[:n].clone()
    for _ in range(15):
        index = nearest(x,c)
        count = index.bincount(minlength=n)
        update = torch.zeros_like(c).index_add_(0,index,x)/count.clamp_min(1)[:,None]
        c[count>0] = update[count>0]
    return c


def allocate(loss,budget):
    # Exact multiple-choice knapsack over all widths in [0,6] for each group.
    costs = np.full(budget+1,np.inf)
    costs[0] = 0
    choices = []
    for row in loss:
        candidates = np.full((len(row),budget+1),np.inf)
        for b,v in enumerate(row):
            if b<=budget:
                candidates[b,b:] = costs[:budget+1-b]+v
        choices.append(candidates.argmin(0))
        costs = candidates.min(0)
    assert np.isfinite(costs[-1])
    result = []
    for c in reversed(choices):
        b = int(c[budget])
        result.append(b)
        budget -= b
    assert budget==0
    return tuple(reversed(result))


class PVQ:
    """PCA in native units, 4D groups, shared FIT-only normalized Lloyd dictionaries."""
    def __init__(self,z):
        x = z.flatten(1)
        self.shape = z.shape[1:]
        self.mean = x.mean(0)
        x = x-self.mean
        _,u = torch.linalg.eigh(x.T@x)
        self.basis = u[:,-min(1536,x.size(1)):].flip(1).contiguous()
        raw = (x@self.basis).reshape(len(x),-1,4)
        self.scale = raw.square().mean((0,2)).sqrt().clamp_min(1e-5)[:,None]
        flat = (raw/self.scale).reshape(-1,4)
        sample = flat[torch.randperm(len(flat),generator=torch.Generator().manual_seed(SEED))[:16384]]
        self.books = [torch.zeros(1,4)]
        losses = [raw.square().mean((0,2))]
        for bits in range(1,7):
            book = codebook(sample,2**bits)
            self.books.append(book)
            recon = book[nearest(flat,book)].reshape_as(raw)*self.scale
            losses.append((raw-recon).square().mean((0,2)))
        self.loss = torch.stack(losses,1).numpy()
        self.allocations = {}

    def widths(self,b):
        if b not in self.allocations:
            self.allocations[b] = np.array(allocate(self.loss,b))
        return self.allocations[b]

    def tx(self,z,b):
        width = self.widths(b)
        x = ((z.flatten(1)-self.mean)@self.basis).reshape(len(z),-1,4)/self.scale
        symbols = []
        for i in range(1,7):
            vec = x[:,width==i]
            if vec.size(1):
                symbols.append((i,nearest(vec.reshape(-1,4),self.books[i]).reshape(len(z),-1)))
        return symbols

    def rx(self,read,b):
        w = self.widths(b)
        x = None
        for i in range(1,7):
            n = int((w==i).sum())
            if n:
                ids = read(i,n)
                if x is None:
                    x = torch.zeros(len(ids),len(w),4)
                x[:,w==i] = self.books[i][ids]
        return ((x*self.scale).flatten(1)@self.basis.T+self.mean).reshape(-1,*self.shape)

    def quantize(self,z,b):
        tx = iter(self.tx(z,b))
        return self.rx(lambda i,n:next(tx)[1],b)


def packet(fields,rate):
    bits = []
    for width,index in fields:
        assert index.min()>=0 and index.max()<2**width
        bits.append(((index.numpy()[:,:,None]>>np.arange(width-1,-1,-1))&1).reshape(len(index),-1))
    wire = np.packbits(np.concatenate(bits,1),axis=1)
    assert sum(a.shape[1] for a in bits)==rate==wire.shape[1]*8
    return wire


class Reader:
    def __init__(self,wire):
        self.bits = np.unpackbits(wire,axis=1)
        self.pos = 0

    def __call__(self,w,n=1):
        data = self.bits[:,self.pos:self.pos+w*n].reshape(len(self.bits),n,w)
        self.pos += w*n
        return torch.from_numpy(data@(1<<np.arange(w-1,-1,-1)))


def warp(z,d):
    # Positive d maps right-grid positions to left-grid positions.
    field = F.interpolate(d.float().reshape(len(z),1,*((2,2) if d.size(1)==4 else (1,1))),
                          size=(16,16),mode='bilinear',align_corners=False)[:,0]
    y,x = torch.meshgrid(torch.arange(16,device=z.device),torch.arange(16,device=z.device),indexing='ij')
    grid = torch.stack((x+field/8,y.expand_as(field)),3)
    return F.grid_sample(z,grid*2/15-1,padding_mode='border',align_corners=True)


def disparity(est,b):
    return (est[:,0:1] if b==6 else est[:,1:]).round().long().clamp(-16,47)


def tune(ind,left,right,est,bits,train):
    # Fixed input folds. Every proposal fits the residual to a decoded reference.
    candidates = []
    for share in (.375,.5,.625):
        bl = round(bits*share)
        ref = ind.quantize(left,bl)
        for bd in (6,24):
            br = bits-bd-bl
            pred = warp(ref,disparity(est,bd))
            res = right-pred
            model = PVQ(res[:train])
            val = slice(train,None)
            loss = (left[val]-ref[val]).square().mean()+(res[val]-model.quantize(res[val],br)).square().mean()
            candidates.append((float(loss),bl,bd,br,model))
    best = min(candidates,key=lambda t:t[0])
    return best[1:], [t[:4] for t in candidates]


def layout(codec,budget,hdr,pred):
    b = budget-hdr
    phase = 3 if codec in (1,2,3) else 0
    bl,bd,br = (b-phase)//2,0,(b-phase+1)//2
    if codec==4:
        bl,br = b,0
    if codec==5:
        bl,bd,br = pred[:3]
    assert hdr+bl+br+bd+phase==budget
    return dict(header=hdr,phase=phase,left_or_joint=bl,disparity=bd,right_or_residual=br)


def transmit(codec,layout,left,right,off,k,est,ind,joint,res):
    bl,bd,br = (layout[a] for a in ('left_or_joint','disparity','right_or_residual'))
    parts = [(4,off[:,None]//8)] if layout['header'] else []
    if layout['phase']:
        parts.append((3,k[:,None]))
    if codec==4:
        parts += joint.tx(torch.cat([left,right],1),bl)
    elif codec==5:
        d = disparity(est,bd)
        ref = ind.quantize(left,bl)
        parts += [(6,d+16)]+ind.tx(left,bl)+res.tx(right-warp(ref,d),br)
    else:
        parts += ind.tx(left,bl)+ind.tx(right,br)
    return packet(parts,sum(layout.values()))


def receive(wire,codec,layout,ind,joint,res):
    read = Reader(wire)
    bl,bd,br = (layout[a] for a in ('left_or_joint','disparity','right_or_residual'))
    zeros = torch.zeros(len(wire),dtype=torch.long)
    off = read(4)[:,0]*8 if layout['header'] else zeros
    k = read(3)[:,0] if layout['phase'] else zeros
    d = zeros[:,None]
    if codec==4:
        left,right = joint.rx(read,bl).chunk(2,1)
    elif codec==5:
        d = read(6,bd//6)-16
        left = ind.rx(read,bl)
        right = warp(left,d)+res.rx(read,br)
    else:
        left,right = ind.rx(read,bl),ind.rx(read,br)
    assert read.pos==wire.shape[1]*8
    return left,right,off,k,d


def load(task):
    with np.load(guard.CACHE/(task+'.npz')) as data:
        return {k:torch.from_numpy(v) for k,v in data.items()}


def main():
    fit = load('fit')
    l,r = fit['left'],fit['base']
    n = 96*16
    ind = PVQ(torch.cat([l[:n],r[:n]]))
    joint = PVQ(torch.cat([l[:n],r[:n]],1))
    stats = {}
    for task,hdr in [('B',0),('C',4)]:
        src = load(task)
        left = src['left']
        off = torch.tensor(np.load(guard.CACHE/'truth.npz')['off']) if hdr else torch.zeros(len(left),dtype=torch.long)
        for rate in RATES:
            pred,grid = tune(ind,l,r,fit['est'],rate-hdr,n)
            entry = stats[task+str(rate)] = dict(grid=grid,codecs={})
            print(task,rate,pred[:3],flush=True)
            for codec,name in enumerate(NAMES):
                key = ['base','phase','shuf','oracle','base','base'][codec]
                spec = layout(codec,rate,hdr,pred)
                wire = transmit(codec,spec,left,src[key],off,src['k_'+key],src['est'],ind,joint,pred[-1])
                a,b,o,k,d = receive(wire,codec,spec,ind,joint,pred[-1])
                assert torch.equal(off,o) and torch.equal(src['k_'+key],k)
                entry['codecs'][name] = dict(bits=spec,packet_sha256=hashlib.sha256(wire.tobytes()).hexdigest())
                np.savez(guard.CACHE/f'{task}{rate}_{codec}.npz',l=a.numpy(),r=b.numpy(),off=o.numpy(),k=k.numpy(),
                         field=d.numpy(),wire=wire,ref=src[key].numpy())
    guard.dump('allocation.json',stats)


if __name__=='__main__':
    main()
