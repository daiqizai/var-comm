import guard
from data import aggregate, ledger, errors, write_cache, RATES
import numpy as np
import torch
from torch import nn

EPOCHS = 12
BATCH = 256
WIDTH = 96
RANK = 144

def features(train,test,w):
    # Fixed linear front and back ends. Both encoders can compute all features
    # directly from the completed source. Carry the entire B target.
    cov = train[:,:768].T @ train[:,:768]
    u = np.linalg.eigh(cov)[1][:,-RANK:].copy()
    s,t = 10*np.sqrt(w/768),10/np.sqrt(48)
    def project(y):
        return torch.from_numpy(np.column_stack((s*(y[:,:768]@u),t*y[:,768:])).astype('f'))
    def restore(z):
        z = z.numpy()
        return np.column_stack(((z[:,:RANK]/s)@u.T,z[:,RANK:]/t))
    return project(train),project(test),restore

class Codec(nn.Module):
    def __init__(self,bits):
        super().__init__()
        dim = RANK+48
        self.enc = nn.Linear(dim,bits)
        self.nonlinear = nn.Sequential(nn.Linear(dim,WIDTH),nn.SiLU())
        self.gate = nn.Parameter(torch.full((WIDTH,),0.1))
        self.allocate = nn.Linear(WIDTH,bits,bias=False)
        self.offset = nn.Parameter(torch.zeros(bits))
        self.dec = nn.Linear(bits,dim)
        self.correct = nn.Sequential(nn.Linear(bits,WIDTH),nn.SiLU(),nn.Linear(WIDTH,dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        with torch.no_grad():
            self.dec.weight.copy_(self.enc.weight.T*.35)
    def encode(self,x,h):
        z = self.enc(x)+self.allocate(self.nonlinear(x)*(1+h*self.gate))+h*self.offset
        soft = torch.tanh(z)
        hard = (z>=0).float()*2-1
        return hard+(soft-soft.detach())
    def decode(self,z,h):
        full = nn.functional.pad(z,(0,self.dec.in_features-z.size(1)))
        return self.dec(full)+self.correct(full)+h*self.bias

def fit(x,r,seed,mode):
    torch.manual_seed(seed)
    bits = r if mode=='NS' else 2*r
    model = Codec(bits)
    opt = torch.optim.AdamW(model.parameters(),lr=.003,foreach=True)
    for epoch in range(EPOCHS):
        if epoch==EPOCHS-3:
            opt.param_groups[0]['lr'] = .0008
        for idx in torch.randperm(len(x)).split(BATCH):
            y = x[idx]
            u = (torch.rand(len(y),1)<.4).float()-.4
            h = u if mode in ('NA','NP') else torch.zeros_like(u)
            p = .4+.5*u if mode=='NA' else .4
            z = model.encode(y,h)
            def distortion(code):
                return (model.decode(code,h)-y).square().mean(1,keepdim=True)
            if mode in ('NS','NL'):
                loss = distortion(z)
            else:
                loss = p*distortion(z[:,:r])+(1-p)*distortion(z)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def transmit(model,x,restore,test,r,hist,short_only=False,long_only=False):
    h = torch.full((len(x),1),hist,dtype=torch.float32)
    z = model.encode(x,h)
    packet = np.packbits(z.numpy()>0,axis=1)
    def receive(raw,h):
        bits = torch.from_numpy(np.unpackbits(raw,axis=1)).float()*2-1
        return restore(model.decode(bits,h))
    losses = []
    checks = []
    for b in ([r] if short_only else [2*r] if long_only else [r,2*r]):
        raw = packet[:,:b//8]
        checks.append(ledger(raw,b))
        assert np.array_equal(np.unpackbits(raw,axis=1),z[:,:b].numpy()>0)
        losses.append(errors(test,receive(raw,h)))
    return losses,checks

def run(ids,features_,test,r,seed,f,task):
    x,xt,restore = features_
    results = {}
    checks = []
    for mode in ('NF','NA','NP','NS','NL'):
        model = fit(x,r,seed,mode)
        if mode in ('NF','NA','NP'):
            results['params_'+mode] = sum(p.numel() for p in model.parameters())
        def send(h):
            losses,count = transmit(model,xt,restore,test,r,h,mode=='NS',mode=='NL')
            checks.extend(count)
            return np.stack(losses,1)
        if mode=='NF':
            results[mode] = aggregate(ids,[send(0)]*2)
        elif mode in ('NA','NP'):
            a,b = send(.6),send(-.4)
            if mode=='NA':
                results[mode] = aggregate(ids,[a,b])
                results['swap'] = aggregate(ids,[b,a])
                # Five equal-mass replicas per window. Permute the assigned
                # labels only, retaining the true channel weights on each row.
                rng = np.random.default_rng(seed+1009*f+r)
                perm = rng.permutation(np.arange(len(ids)*5)%5<2).reshape(-1,5)
                def shuffled(mask):
                    frac = mask.mean(1)[:,None,None]
                    return a*frac+b*(1-frac)
                results['shuffle'] = aggregate(ids,[shuffled(perm[:,:2]),shuffled(perm[:,2:])])
            else:
                results[mode] = aggregate(ids,[a,b])
        elif mode=='NS':
            short = send(0)
        else:
            both = np.concatenate((short,send(0)),axis=1)
            results['NO'] = aggregate(ids,[both]*2)
    assert len(set(results['params_'+m] for m in ('NF','NA','NP')))==1
    assert checks==[len(ids)]*12
    write_cache(f'N_{f}_{seed}_{task}_{r}',ids=np.unique(ids),checks=checks,**results)
