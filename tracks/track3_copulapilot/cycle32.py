"""One greedy sweep with exact, full-frame cycle residuals."""
from frozen32 import CACHE,DB,K,TEST,codec,get,size_of,peak,swinjscc_decode,swinjscc_encode
from packets32 import Q,unpack,rotate,channel
import torch
import time

@torch.no_grad()
def run():
    torch.cuda.set_per_process_memory_fraction(2.7 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    last=None
    for name in TEST:
        data=get(name)
        size=size_of(name)
        bs=8 if size==256 else 2
        if last!=size:
            m,ids=codec(size)
            last=size
        for db in DB:
            path=CACHE/f'cycle-{name}-{db}.pt'
            if path.exists():
                continue
            t=time.time()
            x,rms=[v.cuda() for v in data[db]]
            r,phi=channel(x,name,db)
            def residual(angles):
                y=unpack(rotate(r,-angles))
                vals=[]
                for yb,rb in zip(y.split(bs),rms.split(bs)):
                    rec=swinjscc_decode(m,ids,yb,rb,size,db,bs)
                    re,_=swinjscc_encode(m,ids,rec,K,db,bs)
                    vals.append((re-yb).square().mean((1,2,3)))
                return torch.cat(vals)
            a=torch.zeros_like(phi)
            history=[residual(a)]
            for g in range(4):
                vals=[history[-1]]
                for k in range(1,4):
                    a[:,g]=k*Q
                    vals.append(residual(a))
                best,i=torch.stack(vals).min(0)
                a[:,g]=i*Q
                history.append(best)
            assert (history[-1]<=history[0]).all()
            torch.save((a.cpu(),torch.stack(history).cpu(),phi.cpu()),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            print(name,db,round(time.time()-t,2),(a==phi).float().mean().item(),peak())
if __name__=='__main__':
    run()
