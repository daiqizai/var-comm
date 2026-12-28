"""Conditional neural control on a fit-only matched-filter projection."""
import numpy as np
import torch
from torch import nn

def learned(raw):
    torch.manual_seed(403)
    torch.set_num_threads(2)
    seeds=raw['seeds']
    d=seeds%6
    z=raw['z'][:60].reshape(60,2,-1)
    y=raw['y'].reshape(len(d),7,-1)
    mean=np.stack([z[d[:60]==i].mean(0) for i in range(6)])
    w=mean[:,1]-mean[:,0]
    w/=np.linalg.norm(w,axis=1,keepdims=True)
    center=(mean.mean(1)*w).sum(1)
    proj=(z*w[d[:60],None]).sum(-1)
    g=np.c_[np.zeros(6),np.tile(raw['gamma'],(1,2))][d]
    signal=(np.einsum('ijk,ik->ij',y,w[d])-np.sqrt(g)*center[d,None])/np.sqrt(1-g)
    # 0 denotes pure noise. Repeated simulation uses only training templates.
    net=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    def features(x,dom,k,c):
        return torch.cat([x.float()[:,None],torch.eye(6)[dom],torch.eye(4)[k],torch.eye(5)[c]],1)
    prior=torch.tensor([.05,.15,.5,.85,.95])
    scale=torch.tensor(np.sqrt(g[:60,:4]/(1-g[:60,:4])))
    response=torch.tensor(proj-center[d[:60],None])
    for _ in range(1400):
        i,k,c=[torch.randint(limit,(512,)) for limit in (60,4,5)]
        truth=torch.bernoulli(prior[c])
        x=scale[i,k]*response[i,truth.long()]+torch.randn(512)
        loss=nn.functional.binary_cross_entropy_with_logits(net(features(x,d[i.numpy()],k,c)).flatten(),truth)
        opt.zero_grad()
        loss.backward()
        opt.step()
    i,j,c=np.indices((len(d),7,5)).reshape(3,-1)
    k=np.array([0,1,2,3,1,2,3])[j]
    with torch.no_grad():
        return net(features(torch.tensor(signal[i,j]),d[i],k,c)).numpy().astype(float).reshape(len(d),7,5)
