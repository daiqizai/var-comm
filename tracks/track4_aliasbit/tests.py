"""Check energy, inverse Gray mapping, bypass-free fusion and 4-subband CSI on CPU."""
import run_track4_aliasbit as run
import torch
from networks import splitpower,fuse
run.D='cpu'
torch.set_num_threads(2)
for B in [4,6]:
    k=torch.arange(4096).view(16,16,16)
    eps,s=run.channel(B,'rayleigh',-4,16)
    assert s.shape==(16,16,1,1) and s.unique().numel()==64
    kr,tx=run.pam(k,B,eps*0,s)
    assert torch.equal(k,kr)
    assert (tx.square().mean((1,2,3))-1).abs().max()<1e-6
    for n in [1,2]:
        pb=1.5
        assert (B-n)*splitpower(B,n,pb)+n*pb==B
        lab=torch.randint(2,(16,n))*2.-1
        logits=torch.randn(3,2,2,16)
        sigma=torch.rand(3,1,1,1)+.4
        truth=torch.randint(16,(3,2,2))
        noise=torch.randn(3,2,2,n)
        r=lab[truth]*pb**.5+noise*sigma
        direct=logits-((r[...,None,:]-pb**.5*lab)**2).sum(-1)/(2*sigma**2)
        test=fuse(logits,lab,noise,truth,sigma,pb)
        torch.testing.assert_close(test.softmax(-1),direct.softmax(-1),atol=1e-6,rtol=1e-5)
print('passed')
