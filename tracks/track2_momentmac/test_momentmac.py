"""CPU invariants for duplicate outputs, exact patch swaps, power and exchangeability."""
import torch
from collision4k import Collision,MODELS,edges,pit
from measure4k import binding,channel_draws


def check_metrics():
    x=torch.zeros(1,2,16,16,16)
    x[:,1]=1
    y=x.clone()
    y[:,:,:4]=y.flip(1)[:,:,:4]
    assert pit(x.flip(1),x)==0 and pit(y,x)==0.5
    for p in [False,True]:
        def convert(u):
            return u[...,0].unsqueeze(2).repeat_interleave(16,3).repeat_interleave(16,4) if p else u
        flip,t=binding(convert(x),convert(y.flip(1)),p)
        key='pixel_' if p else 'latent_'
        assert flip.item() and t[key+'patch_swap_rate']==.25
        assert abs(t[key+'psnr_global']-6.0206)<1e-4 and t[key+'psnr_patch_oracle']==120
        _,t=binding(convert(x),convert((x+x.flip(1))/2),p)
        assert t[key+'binding_gap_db']==0 and t[key+'patch_swap_rate']==0


def check_networks():
    torch.manual_seed(119)
    x=torch.randn(3,2,16,16,16)
    for kind in MODELS:
        model=Collision(kind).eval()
        assert 2500000<sum(p.numel() for p in model.parameters() if p.requires_grad)<3500000
        code=model.encode(x.flatten(0,1))
        assert code.size(-1)==(12 if model.oma else 24)
        torch.testing.assert_close(code.square().sum((1,2,3)),torch.full((6,),6144.))
        assert (code[0]-model.encode(x[:1,0])[0]).abs().max()<1e-4
        h,sd,noise=channel_draws(3,'Rayleigh_10dB')
        rec=model(x,h,sd,noise)
        if model.oma:
            swap_noise=noise.unflatten(-1,(2,12)).flip(-2).flatten(-2)
            other=model(x.flip(1),h.flip(1),sd,swap_noise).flip(1)
        else:
            other=model(x.flip(1),h.flip(1),sd,noise)
        torch.testing.assert_close(rec,other)
        if model.edge:
            w=torch.nn.functional.normalize(model.w,dim=1)
            if kind=='RandomMoment_MAC':
                assert not model.w.requires_grad
                torch.testing.assert_close(w[:10]@w[:10].T,torch.eye(10),atol=1e-6,rtol=1e-6)
            # Check the residual for exact unit scales, no noise and unequal known gains.
            u=x[...,:10]
            a,b=(u@w.T).unbind(1)
            A,B=h.unbind(1)
            q=A*(a[...,:10].square()-1)+B*(b[...,:10].square()-1)
            e=A*edges(a[...,10:])+B*edges(b[...,10:])
            y=torch.cat(((h*u).sum(1),q,e),-1)
            residual=model.residual(y,A+B,sd*0)[...,24:]
            expected=A*B*torch.cat(((a-b)[...,:10].square(),edges((a-b)[...,10:])), -1)
            torch.testing.assert_close(residual,expected,atol=3e-5,rtol=3e-5)
    assert (edges(torch.ones(1,16,16,4))==1).sum()==930


if __name__=='__main__':
    with torch.no_grad():
        check_metrics()
        check_networks()
    print('All moment, energy, exchange, PIT and binding checks passed.')
