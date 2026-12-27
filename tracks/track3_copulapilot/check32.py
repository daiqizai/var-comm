"""Matched phase-only checks on the saved primary experiments."""
import json
import numpy as np
import torch
from config32 import DB,TEST,CKPT,CACHE,O,MC,FC
from frozen32 import get,atomic_json_dump,peak
from models32 import networks,features,scores
from packets32 import Q,grid,channel,rotate,permutation,shuffle
from summarize32 import phase,transform

@torch.no_grad()
def run():
    torch.cuda.set_per_process_memory_fraction(1.5*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    nets=networks().eval().requires_grad_(False)
    nets.load_state_dict(torch.load(CKPT/'receivers.pt',weights_only=True))
    m,c,_=nets
    lam=json.loads((CKPT/'fit.json').read_text())['lambda']
    values={MC:[],FC:[]}
    coh=[]
    for name in TEST:
        data=get(name)
        for db in DB:
            x=data[db][0].cuda()
            r,phi=channel(x,name,db)
            y=rotate(r,-phi)
            p=permutation(len(x),db,x.device)
            pos=c(features(y),db)
            neg=c(features(shuffle(y,p)),db)
            coh.append(torch.stack([pos,neg],1).cpu())
            if db not in (4,7,10):
                continue
            r,phi=channel(x,name,db,True)
            pred=torch.load(CACHE/f'angles-{name}-{db}.pt',weights_only=True)['B']
            assert torch.equal(phi.cpu(),pred[O])
            sm,sc=scores(m,c,r,db)
            for label,score in [(MC,sm),(FC,sc+lam*sm)]:
                a=grid('cuda')[score.argmax(1)]*Q
                b=pred[label].cuda()
                def objective(u):
                    me=m(rotate(r,-u),db).sum(1)
                    if label==MC:
                        return me
                    return lam*me+c.candidates(features(r),db,u)
                improvement=objective(b)-objective(a)
                assert improvement.min()>-.01
                values[label].append((phase(a.cpu(),phi.cpu()),phase(b.cpu(),phi.cpu()),improvement.cpu()))
    out={}
    for label,arr in values.items():
        def metrics(i):
            return {k:float(transform(k,np.concatenate([v[i][k] for v in arr]).mean())) for k in arr[0][i]}
        gain=torch.cat([v[2] for v in arr])
        out[label]=dict(coarse=metrics(0),refined=metrics(1),mean_score_gain=gain.mean().item(),
                        min_score_gain=gain.min().item())
    a,b=torch.cat(coh).unbind(1)
    out['coherence_check']=dict(positive_rate=(a>0).float().mean().item(),
                                false_positive_rate=(b>0).float().mean().item(),
                                auc=((a[:,None]>b).float()+.5*(a[:,None]==b)).mean().item())
    out['peak_GiB']=peak()
    atomic_json_dump(out,CACHE/'checks.json')
    print(out)

if __name__=='__main__':
    run()
