import guard
from common import *
import multiprocessing as mp
import pandas as pd
from scipy.spatial.transform import Rotation

N=10000
REG=['single','multiple','scale','coupling','correlation']

def sample(indices,s,training=False):
    rng=np.random.default_rng(9221+int(indices[0])+1000000*training)
    m=len(indices)
    r=indices%5
    scale=np.where(r==2,rng.uniform(.5,5,m),rng.uniform(1,3,m))
    rho=np.where(r==4,rng.uniform(0,.9,m),.45)
    basis=Rotation.random(m,random_state=rng).as_matrix()
    def geometry(k,src):
        # Small visible surface patches on camera rays, in a random Manhattan frame.
        ray=rng.uniform(-1,1,(m,k,3))*[.54,.42,0]+[0,0,1]
        ray[r==3,:,:2]=ray[r==3,:,:2]*.22+[.35,-.27]
        p=ray*scale[:,None,None]*rng.uniform(.85,1.15,(m,k,1))
        u=rng.random((m,k))
        axis=(u>.56).astype(int)+(u>.92)
        axis[r==0]=(u[r==0]>.5)
        axis[r==1]=0
        n=basis[np.arange(m)[:,None],axis]
        if src:
            shared=rng.random((m,k))<rho[:,None]
            n=np.where(shared[:,:,None],n,unit(rng.normal(size=n.shape)))
        n=unit(n+rng.normal(size=n.shape)*.008)
        return p*s,n
    p,n=geometry(48,False)
    j=rows(p,n,s,s*.04)
    h=np.round(I+T(j)@j,8)
    if training:
        return h
    p,n=geometry(200,True)
    noise=rng.uniform(.012,.035,(m,1,1))
    j=rows(p,n,s,noise*s)
    obs=rows(p+s*rng.normal(size=p.shape)*.006,unit(n+.07*rng.normal(size=n.shape)),s,noise*s)
    return h,np.round(j,8),np.round(obs,8),rho,scale,noise[:,0,0]

def batch(pair):
    start,s=pair
    ids=np.arange(start,start+100)
    h,j,x,rho,scale,sd=sample(ids,s)
    rng=np.random.default_rng(832+start)
    base={UNIFORM:rng.random(x.shape[:2]).argsort(1)[:,:31],
          SOURCE:greedy(x,np.broadcast_to(I,h.shape),31,'D')}
    data=[]
    def evaluate(name,b,choice,idx,budgets):
        for B in budgets:
            rev=b+2 if b else 0
            k=(B-6-rev)//32
            # 15 cell + 1 flag + 16 nominal depth. All residual bits refine depth.
            z=B-rev-6-16*k
            bits=z//k+(np.arange(k)<z%k).astype(int)
            quant_sd=5.2/(2.**bits-1)/np.sqrt(12)
            extra=(quant_sd/sd[:,None])**2
            if name==ORACLE:
                choice=greedy(j,inv(h),k,variance=extra)
            y=select(j,choice[:,:k])/np.sqrt(1+extra)[:,:,None]
            risk=np.trace(inv(h+T(y)@y)[:,3:,3:],axis1=1,axis2=2)*25
            data.append(pd.DataFrame(dict(instance=ids,unit='m' if s==1 else 'cm',
                regime=np.array(REG)[ids%5],rho=rho,scale_m=scale,sd_m=sd,
                budget=B,method=name,b=b,code=idx,fwd=B-rev,rev=rev,points=k,
                depth_bits=z,risk_cm2=risk)))
    evaluate(ORACLE,0,None,-1,BUDGETS)
    for name,choice in base.items():
        evaluate(name,0,choice,-1,BUDGETS)
    for b in RATES:
        for name,(index,c) in codes[b].items():
            evaluate(name,b,greedy(x,c[ids],31),index[ids],BUDGETS)
        for B,(index,c) in policies[b].items():
            evaluate(POL,b,greedy(x,c[ids],B),index[ids],[(B+1)*32])
    guard.record('A-worker-'+str(s)+'-'+str(start))
    return pd.concat(data)

def sweep():
    out=[]
    for s in (1,100):
        # Two strong orthogonal walls constrain all but z translation.
        p=np.array([[0,0,1],[0,1,2],[1,0,3],[0,0,2],[1,1,1],[0,1,3.]])*s
        n=np.eye(3)[[0,0,0,1,1,1]]
        j=rows(p,n,s,.02*s)
        h=I+10*(T(j)@j)
        np.testing.assert_allclose(np.linalg.eigvalsh(h)[0],1,atol=1e-10)
        w=np.linalg.eigh(h)[1][:,0]
        assert abs(w[5])>.999999
        rng=np.random.default_rng(719)
        errors=rng.normal(size=(10000,6))@np.linalg.cholesky(inv(h)).T
        noise=rng.normal(size=(10000,7))
        for deg in range(0,91,15):
            a=np.deg2rad(deg)
            norm=np.array([np.sin(a),0,np.cos(a)])
            y=rows(norm*s,norm,s,.02*s)
            d=7*np.outer(y,y)
            post=inv(h+d)
            residual=(errors@h-noise.sum(1)[:,None]*y)@post
            out.append(dict(unit='m' if s==1 else 'cm',theta=deg,cos2=np.cos(a)**2,
                budget=256,rev=8,fwd=248,points=7,projected=w@d@w,
                rmse_cm=5*np.sqrt(np.mean(np.sum(residual[:,3:]**2,1))),
                exact_cm=5*np.sqrt(np.trace(post[3:,3:]))))
    pd.DataFrame(out).to_csv('results/stage_a_theta_sweep.csv',index=False)

def fit_rate(b):
    pack=packets(train,test,b,108+b)
    perm=shuffled(axes(test)[2],np.random.default_rng(77+b),32)
    for name,ctrl in [(V,SV),(U,SH)]:
        pack[ctrl]=tuple(a[perm] for a in pack[name])
    pol=policy_vq(train,test,ref,b,[7,15,31],104+b)
    guard.record('A-fit-'+str(s)+'-'+str(b))
    return pack,pol

if __name__=='__main__':
    compile_search()
    sweep()
    frames=[]
    for s in (1,100):
        grid=[np.arange(i,i+100) for i in range(0,N,100)]
        train=np.concatenate([sample(g,s,True) for g in grid])
        test=np.concatenate([sample(g,s)[0] for g in grid])
        ref=sample(np.array([91020,91021]),s)[2]
        print('Fitting',s,flush=True)
        with mp.get_context('fork').Pool(3) as pool:
            pairs=pool.map(fit_rate,RATES)
        codes=dict(zip(RATES,[p[0] for p in pairs]))
        policies=dict(zip(RATES,[p[1] for p in pairs]))
        print('Evaluating',s,flush=True)
        with mp.get_context('fork').Pool(8) as pool:
            frames.extend(pool.map(batch,[(i,s) for i in range(0,N,100)]))
    df=pd.concat(frames,ignore_index=True)
    df.to_csv('results/stage_a_instances.csv',index=False)
    from analysis import stage_a
    stage_a()
    guard.record('stage_a')
