"""Run matched A/B/C phase inference without access to the codec or the true phases."""
import json
import time
import torch
from frozen32 import CACHE,CKPT,DB,TEST,get,peak
from packets32 import Q,channel,grid,permutation,shuffle,rotate
from models32 import networks,refine,scores,features

from config32 import U,O,M4,M,C,F,D,MC,FC

def err(a,phi):
    d=a-phi
    return torch.atan2(d.sin(),d.cos())

@torch.no_grad()
def infer(nets,r,db,mode,lam):
    m,c,d=nets
    sm,sc=scores(m,c,r,db)
    a=grid(r.device)*Q
    marginal=a[sm.argmax(1)]
    full=a[(sc+lam*sm).argmax(1)]
    dep=a[sc.argmax(1)]
    assert (dep[:,0]==0).all()
    if mode=='C':
        return {M:marginal,C:dep,F:full}
    direct=d(r,db).argmax(-1)*Q
    moment=r.pow(4).mean((-1,-2,-3)).angle()/4
    if mode=='A':
        return {M4:moment,M:marginal,C:dep,F:full,D:direct}
    return {M4:moment,D:direct,
            MC:refine(m,c,r,db,marginal,None),
            FC:refine(m,c,r,db,full,lam)}

@torch.no_grad()
def run():
    torch.cuda.set_per_process_memory_fraction(2.65*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    nets=networks().eval().requires_grad_(False)
    nets.load_state_dict(torch.load(CKPT/'receivers.pt',weights_only=True))
    lam=json.loads((CKPT/'fit.json').read_text())['lambda']
    for name in TEST:
        data=get(name)
        for db in DB:
            start=time.time()
            x=data[db][0].cuda()
            r,phi=channel(x,name,db)
            p=permutation(len(x),db,x.device)
            rows={}
            for mode in ('A','C','B'):
                if mode=='B':
                    if db not in (4,7,10):
                        continue
                    r,phi=channel(x,name,db,True)
                if mode=='C':
                    r,phi=shuffle(r,p),shuffle(phi,p)
                preds=infer(nets,r,db,mode,lam)
                if mode=='C':
                    assert torch.equal(preds[M],shuffle(rows['A'][M].cuda(),p))
                if mode=='A' and db==7:
                    # Check the factored evaluation against explicit derotation.
                    m,c,_=nets
                    angles=grid(r.device)*Q
                    explicit=rotate(r[:1],-angles)
                    sm,sc=scores(m,c,r[:1],db)
                    torch.testing.assert_close(sm[0],m(explicit,db).sum(-1),atol=.005,rtol=.002)
                    torch.testing.assert_close(sc[0],c(features(explicit),db),atol=.005,rtol=.002)
                print(name,db,mode,{k:round(float((err(v,phi).abs()<Q/2).float().mean()),4) for k,v in preds.items()},
                      round(time.time()-start,2),peak())
                rows[mode]={k:v.cpu() for k,v in {**preds,U:torch.zeros_like(phi),O:phi}.items()}
            path=CACHE/f'angles-{name}-{db}.pt'
            torch.save(rows,path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
    run()
