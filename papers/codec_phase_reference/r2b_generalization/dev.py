"""Measure true-phase probes only. Test channels are inaccessible to this stage."""
from base import *
from design import *
import sys
Path('dev').mkdir(exist_ok=True)
def stats(t):
    x=t.double()
    mean=x.mean().item()
    std=x.std(correction=0).item()
    return dict(mean=mean,sd=std,ratio=mean/std if std else 0.,positive=(x>0).double().mean().item(),
                zeros=(x==0).double().mean().item(),values=t.tolist())

@torch.no_grad()
def measure(m,x,c):
    kind,k,db,g,layout,_=c
    m.configure(k,db)
    x,z,r,b,y,phi,audit=channel(m,x,'dev',g,layout)
    u=rotate(y,-phi,b)
    def proj(t): return torch.cat([m.project(q,w) for q,w in zip(t.split(m.bs),r.split(m.bs))])
    f=proj(u)
    j=mse(f,u)
    delta=math.radians(RULE['angle_deg'])
    gaps=[]; curv=[]; check=[]; asym=[]
    for i in range(g):
        mask=1.-2.*(b==i)
        v=proj(u*mask)*mask
        gap=mse(v,u)-j
        ident=-4*((.5*(f+v)-u)*(.5*(f-v))).mean((1,2,3))
        check.append((gap-ident).abs().max())
        asym.append((v-f).abs().max())
        gaps.append(gap)
        d=torch.zeros_like(phi)
        d[:,i]=delta
        left,right=rotate(u,d,b),rotate(u,-d,b)
        curv.append((mse(proj(left),left)+mse(proj(right),right)-2*j)/(delta**2))
    flip=stats(torch.stack(gaps,1))
    local=stats(torch.stack(curv,1))
    audit.update(max_flip_identity_residual=max(check).item(),max_block_commutator=max(asym).item(),
                 true_J_mean=j.mean().item(),network_snr=m.cond)
    assert audit['max_flip_identity_residual']<3e-6
    if kind=='odd':
        xc=x*2-1
        encneg=torch.cat([m.enc(-q)[0] for q in xc.split(m.bs)])
        def dec(t): return torch.cat([m.dec(q,w) for q,w in zip(t.split(m.bs),r.split(m.bs))])
        dec0=dec(u)
        def encraw(t): return torch.cat([m.net.encoder(q,q.new_full((len(q),),db)) for q in t.split(m.bs)])
        mask=1.-2.*(b==0)
        rgbmask=mask.repeat_interleave(16,0).repeat_interleave(16,1)
        audit.update(max_E_global=(encneg+z).abs().max().item(),
                     max_Eraw_global=(encraw(-xc)+encraw(xc)).abs().max().item(),
                     max_D_global=(dec(-u)+dec0).abs().max().item(),
                     max_Eraw_tile0=(encraw(xc*rgbmask)-encraw(xc)*mask).abs().max().item(),
                     max_D_tile0=(dec(u*mask)-dec0*rgbmask).abs().max().item(),
                     max_F_global=(proj(-u)+f).abs().max().item(),
                     max_centered_decode=dec0.abs().max().item())
    iq=z.permute(1,0,2,3).reshape(k,-1).double()
    iq=iq-iq.mean(1,keepdim=True)
    cov=iq@iq.T/iq.shape[1]
    pp=torch.complex(iq[::2],iq[1::2])
    pseudo=pp@pp.T/pp.shape[1]
    audit.update(pseudo_cov_frob_ratio=(pseudo.norm()/(pp@pp.H/pp.shape[1]).norm()).item(),
                 iq_cov_eigenvalues=torch.linalg.eigvalsh(cov).tolist())
    return dict(Pi_Flip_SNR=flip['ratio'],Local_Curvature_Kappa=local['ratio'],
                prediction=classify(flip['ratio'],local['ratio']),delta_J_pi=flip,curvature=local,audit=audit,
                checkpoint_sha256=sha(m.ckpt))
def main():
    dev=images('dev').cuda()
    for kind in sys.argv[1:]:
        todo=[c for c in cells() if c[0]==kind]
        m=Model(kind)
        for c in todo:
            path=Path('dev')/(dev_id(c)+'.json')
            if path.exists(): continue
            start=time.time()
            v=measure(m,dev,c)
            print(dev_id(c),v['Pi_Flip_SNR'],v['Local_Curvature_Kappa'],v['prediction']['policy'],v['audit']['max_block_commutator'],time.time()-start)
            dump(v,path)
        del m
        torch.cuda.empty_cache()
if __name__=='__main__': main()
