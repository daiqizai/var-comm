"""Extra CPU phase-only replications. No changes to fitted parameters."""
import json
import time
import torch
import numpy as np
from tier12_common import atomic_json_dump
from config32 import CACHE,CKPT,TEST,DB
from packets32 import grid,pack,unit,rotate,shuffle,Q
from models32 import Marginal,Copula,Direct,features,LEFT,RIGHT,scores

@torch.no_grad()
def fast(m,c,r,db,lam,verify=False):
    # For these replications, reuse the C logits across the four global lifts.
    states=grid('cpu')
    q=torch.arange(4)
    rel=(states[:64,RIGHT]-states[:64,LEFT])%4
    y=rotate(r[:,None],-Q*q[None,:,None]).flatten(0,1)
    unary=m(y,db).view(len(r),4,4)
    sm=unary[:,states,q].sum(-1)
    f=features(r)[:,None]*unit(q*Q)[None,:,None,None]
    s=torch.full_like(f[...,:1].real,(db-7.)/6.)
    x=torch.cat([f.real,f.imag,s,c.direction.expand(len(r),4,4,2)],-1)
    h=c.net[0](x)[:,rel,q]
    z=c.net[1:](h.flatten(0,1)).sum((1,2)).view(len(r),64)
    coeff=torch.tensor([64,16,4,1])
    sc=z[:,(((states-states[:,:1])%4)*coeff).sum(1)]
    if verify:
        sm0,sc0=scores(m,c,r[:3],db)
        torch.testing.assert_close(sm[:3],sm0,atol=1e-4,rtol=.001)
        torch.testing.assert_close(sc[:3],sc0,atol=1e-4,rtol=.001)
    return states[sm.argmax(1)],states[sc.argmax(1)],states[(sc+lam*sm).argmax(1)]

def summary(pred,truth):
    a,b,c=pred
    e=(b-truth)%4
    return torch.stack([(a==truth).float().mean(1),(b==truth).float().mean(1),
                        (e==0).all(1).float(),(e==e[:,:1]).all(1).float(),
                        (c==truth).float().mean(1)],1)

@torch.no_grad()
def main():
    torch.set_num_threads(6)
    nets=torch.nn.ModuleList([Marginal(),Copula(),Direct()]).eval()
    nets.load_state_dict(torch.load(CKPT/'receivers.pt',map_location='cpu',weights_only=True))
    m,c,_=nets
    lam=json.loads((CKPT/'fit.json').read_text())['lambda']
    samples=[]
    for name in TEST:
        raw=torch.load(CACHE/f'{name}.pt',map_location='cpu',weights_only=True)
        for db in DB:
            samples.append((db,pack(raw[db][0])))
    runs=[]
    for trial in range(16):
        t=time.time()
        torch.manual_seed(44400+trial)
        metrics=[]
        for db,z in samples:
            n=len(z)
            k=torch.randint(4,(n,4))
            r=rotate(z,k*Q)+torch.randn_like(z)*10**(-db/20)
            idx=torch.randperm(n)
            p=torch.stack([idx.roll(int(offset)) for offset in torch.randperm(n)[:4]],1)
            a=fast(m,c,r,db,lam,trial==0)
            b=fast(m,c,shuffle(r,p),db,lam)
            assert torch.equal(shuffle(a[0],p),b[0])
            metrics.append(torch.stack([summary(a,k),summary(b,shuffle(k,p))],1))
        runs.append(torch.cat(metrics).double().mean(0).tolist())
        print(trial,round(time.time()-t,3),runs[-1])
    values=np.asarray(runs)
    atomic_json_dump({'seeds':[44400,44415],'layout':['A','C'],
                      'metrics':['marginal_block','dep_block','dep_tuple','dep_relative','full_block'],
                      'mean':values.mean(0).tolist(),'sd':values.std(0,ddof=1).tolist(),'runs':runs},
                     CACHE/'stress.json')
if __name__=='__main__':
    main()
