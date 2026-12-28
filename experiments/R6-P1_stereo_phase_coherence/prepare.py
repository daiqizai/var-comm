import guard
import numpy as np
import torch
from stereo import zncc
from data_bc import real, synthetic
from models import gpu, Models, check


def source(left,right):
    # Four local estimates and the scalar median use only original RGB.
    out = []
    for i in range(0,len(left),24):
        a,b = [torch.tensor(x[i:i+24]).permute(0,3,1,2).float()/255 for x in (left,right)]
        disp = zncc(a,b,-16,47,51,108,4,124,0)
        blocks = [t.flatten(1).median(1).values for row in disp.chunk(2,1) for t in row.chunk(2,2)]
        out.append(torch.stack([disp.flatten(1).median(1).values]+blocks,1).numpy())
    return np.concatenate(out)


def prepare():
    names,y,x,off,scale,lc,rc,gt,masks = real()
    oracle = np.array([int(np.rint(np.median(a[b[0]])))%8 for a,b in zip(gt,masks)])
    np.savez(guard.CACHE/'truth.npz',names=names,y=y,x=x,off=off,scale=scale,gt=gt,masks=masks)
    arrays = []
    for task in ('fit','B','C'):
        if task=='C':
            l,r = lc,rc
        else:
            idx,d,l,r = synthetic(task=='fit')
        clean = np.stack([l[:,32:160,32:160],r[:,32:160,42:170]],1)
        est = source(clean[:,0],clean[:,1])
        deploy = np.rint(est[:,0]).astype(int)%8
        ks = {'base':np.zeros(len(l),int)}
        if task!='fit':
            ks.update(phase=deploy,shuf=np.random.default_rng(61).permutation(deploy),
                      oracle=oracle if task=='C' else d%8)
            meta = dict(idx=idx,d=d) if task=='B' else {}
            np.savez(guard.CACHE/(task+'pixels.npz'),clean=clean,**meta)
        arrays.append((task,l,r,est,ks))
        print(task,len(l),flush=True)
    return arrays


def encode(m,x):
    out = []
    for i in range(0,len(x),12):
        check()
        t = torch.as_tensor(x[i:i+12],device='cuda').permute(0,3,1,2).float()/255
        out.append(m.encode(t)[:,:,4:20,4:20].float().cpu().numpy())
    return np.concatenate(out)


if __name__=='__main__':
    data = prepare()
    model = Models()
    outputs = {}
    with gpu('BC encode'):
        model.cuda()
        for task,l,r,est,ks in data:
            out = dict(left=encode(model,l),est=est)
            for key,k in ks.items():
                out[key] = encode(model,np.stack([a[:,10-v:202-v] for a,v in zip(r,k)]))
                out['k_'+key] = k
            outputs[task] = out
    for task,out in outputs.items():
        np.savez(guard.CACHE/(task+'.npz'),**out)
