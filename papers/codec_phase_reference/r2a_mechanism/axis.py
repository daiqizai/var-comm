"""Single-coordinate blind searches, exact paired symmetry control, signed margins."""
from core import *

def sq(u):
    return u.square().mean((1,2,3))
def flip(b):
    sign=t.ones(1,1,16,16,device='cuda')
    i,j=8*(b//2),8*(b%2)
    sign[:,:,i:i+8,j:j+8]=-1
    return sign
def random_context(phi,name,db):
    seed=220000+100*list(SIZES).index(name)+db
    rng=t.Generator(device='cuda').manual_seed(seed)
    return t.rand((len(phi),4,4),device='cuda',generator=rng)*2*pi
def pair(project,r,s,db,b,angles):
    T=flip(b)
    n,k=angles.shape[:2]
    u=unpack(rotate(r[:,None].expand(-1,k,-1,-1,-1,-1).flatten(0,1),-angles.flatten(0,1)))
    f,g=project(t.cat((u,T*u)),s.repeat_interleave(k,0).repeat(2,1),db).chunk(2)
    plus=(f+T*g)*.5
    minus=(f-T*g)*.5
    j,jp=sq(f-u),sq(g-T*u)
    sym=sq(plus-u)
    delta=sq(.5*(g+T*f)-T*u)-sym
    check=jp-j+4*((plus-u)*minus).mean((1,2,3))
    return [x.reshape(n,k) for x in (j,jp,sym,delta,check)]

@t.no_grad()
def axis(project,r,s,db,phi,rand,b):
    mask=t.eye(4,device='cuda')[b]
    # Other phases stay at zero for the entire blind 64-way test.
    grid=t.arange(32,device='cuda')*(pi/32)
    def ang(v):
        return v[...,None]*mask
    rows=[pair(project,r,s,db,b,ang(a.expand(len(r),-1))) for a in grid.split(2)]
    j,jp,sym,delta,check=[t.cat(v,1) for v in zip(*rows)]
    scores=t.cat([j,jp],1)
    init=scores.argmin(1)*pi/32
    traj,val=adam(modelfun(project,r,s,db),ang(init),mask)
    # Evaluate 8-angle target decisions for all three prefixes, then true vs flipped.
    context=t.stack([phi,t.zeros_like(phi),rand[:,b]],1)*(1-mask)
    probes=context+ang(phi[:,b,None])
    jj,kk,ss,dd,cc=pair(project,r,s,db,b,probes)
    decisions=[]
    for k in [0,1,2]:
        if k==1:
            js=scores[:,::8]
        else:
            angles=context[:,k:k+1]+ang(grid[::8])
            first,opp,*_=pair(project,r,s,db,b,angles)
            js=t.cat([first,opp],1)
        decisions.append(js.argmin(1)*pi/4)
    return dict(axis_est=traj[:,-1,b],axis_path=traj[:,:,b],
                axis_scores=t.cat([scores,val[:,1:]],1),sym_est=sym.argmin(1)*pi/32,
                sym_scores=sym,margins=kk-jj,baseline=jj,context_choice=t.stack(decisions,1),
                sym_gap=t.cat([dd,delta],1).abs().amax(1),
                identity_error=t.cat([cc,check],1).abs().amax(1))

@t.no_grad()
def main():
    model=Projection()
    for name in SIZES:
        data=load(SWIN_DATA/f'{name}.pt')
        for db in DB:
            dst=file('axis',name,db)
            if dst.exists():continue
            r,s,phi,_=get(name,db,data)
            rand=random_context(phi,name,db)
            blocks=[]
            for b in range(4):
                checkpoint=file(f'b{b}',name,db)
                if not checkpoint.exists():
                    res=joinrows([axis(model,rb,sb,db,pb,rnd,b) for rb,sb,pb,rnd in
                                  zip(r.split(32),s.split(32),phi.split(32),rand.split(32))])
                    assert res['sym_gap'].max()==0 and res['identity_error'].max()<2e-6
                    save(checkpoint,**res)
                blocks.append(load(checkpoint))
                log(name,db,b)
            out={k:t.stack([x[k] for x in blocks],1) for k in blocks[0]}
            save(dst,**out,random=rand)
            log(name,db,'max identity error',out['identity_error'].max().item())
if __name__=='__main__': main()
