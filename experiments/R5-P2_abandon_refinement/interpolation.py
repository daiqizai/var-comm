from evaluate import *
from check import toy
def sweep():
    # B=(noisy A, independent 2-bit residual). Both marginals uniform at all overlaps.
    rows=[]; certs=[]
    A=np.eye(4); B=np.eye(16)
    for k in range(41):
        lam=k/40
        C=(1-lam)+4*lam*(np.arange(4)[:,None]==np.arange(16)[None,:]//4)
        def opt(P,t):
            V,g=solve(C,A,B,P,4,1,t)
            certs.append(dict(task='interpolation',fold=k,loss='exact',b1=int(np.log2(P)),b2=int(np.log2(P))+2,
                              extra=int(P>4),ratio=t,train_utility=(C*(V[0]+t*V[1])).sum()/64/(1+t),**g))
            return (C*(V[0]+t*V[1])).sum()/64/(1+t)
        blind=opt(4,1); plus=opt(8,1)
        adv=.5*(opt(4,1/19)+opt(4,19))
        rows.append(dict(mixture=lam,I_AB=info(C)['I_AB'],blind=blind,blind_plus1=plus,adaptive=adv,
                         G_refine=1-blind,G_switch=adv-plus))
    assert np.isclose(rows[-1]['G_refine'],0) and rows[0]['G_refine']>.2
    assert max(x['gap'] for x in certs)<=1e-4
    write_csv('interpolation.csv',rows)
    save('.cache/toy_certs.json',certs)
    save('toy.json',dict(**toy(),sweep=[dict(rho=r,q=max(r,1-r),lower=.5+.75*max(r,1-r)) for r in RHO]))
if __name__=='__main__':
    cli(); sweep()
