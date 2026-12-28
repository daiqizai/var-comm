import guard
from common import *
from tum import EPISODES, TRAJ, load, episode, icp, layouts, packet
import multiprocessing as mp
import pandas as pd

PRIMARY=np.array([key[-1]==0 for key in EPISODES])
FOLD=np.array([key[0] for key in EPISODES])
FWDS=[B-r for B in BUDGETS for r in (0,8,11,14)]
DOPT='D-opt'
TASK='Source-risk'
PREDICT='Expected-history'
def get_map(i):
    out=episode(EPISODES[i],s,True)
    return tuple(np.round(x,8) for x in out)

def choices(i):
    return {UNIFORM:np.arange(42),DOPT:stable[i],TASK:task[i],PREDICT:expected[i],HIST:replay[i]}

def tune(i):
    d=episode(EPISODES[i],s)
    keys=[]
    packets_tx=[]
    for name,ix in choices(i).items():
        for f in FWDS:
            for n in layouts(f):
                keys.append((i,FOLD[i],name,f,n))
                packets_tx.append(packet(d,ix[:n],f,s))
    scores=icp(d,packets_tx,s)
    return [(*k,*v) for k,v in zip(keys,scores)]

def optimize(fold,df):
    x=df[df.fold!=fold]
    assert x.episode.nunique()==240
    mean=x.assign(mse=x.cm**2).groupby(['fwd','design','n']).mse.mean().reset_index()
    lookup={}
    for f in FWDS:
        for name,allowed in [(UNIFORM,[UNIFORM]),(SOURCE,[DOPT,TASK,PREDICT]),(HIST,[HIST])]:
            options=mean[(mean.fwd==f)&mean.design.isin(allowed)]
            row=options.loc[options.mse.idxmin()]
            lookup[name,f]=(row.design,int(row.n))
    return lookup

def fit(job):
    fold,b=job
    seed=7581+fold*51+b
    rng=np.random.default_rng(seed)
    tr=np.where((FOLD!=fold)&PRIMARY)[0]
    te=np.where(FOLD==fold)[0]
    assert len(tr)==240 and len(te)==150
    aug=augment[tr].reshape(-1,6,6)
    msg=packets(aug,H[te],b,seed)
    # Separate permutation within each test trajectory and intervention arm.
    sc=axes(H[te])[2]
    perm=np.arange(len(te))
    for m in range(4):
        a=np.where([EPISODES[i][-1]==m for i in te])[0]
        perm[a]=a[shuffled(sc[a],rng,6)]
    for name,ctrl in [(V,SV),(U,SH)]:
        msg[ctrl]=tuple(a[perm] for a in msg[name])
    fwd=[B-b-2 for B in BUDGETS]
    counts=[opts[fold][SOURCE,f][1] for f in fwd]
    refs=J[rng.choice(tr,2,replace=False)]
    pol=policy_vq(aug,H[te],refs,b,counts,seed)
    result={}
    for name,(ids,cov) in msg.items():
        result[name]=(ids,greedy(J[te],cov,max(counts)))
    for B,n in zip(BUDGETS,counts):
        ids,cov=pol[n]
        result[POL,B]=(ids,greedy(J[te],cov,n))
    guard.record(f'B-fit-{s}-{fold}-{b}')
    return result

def evaluate(i):
    key=EPISODES[i]
    fold,burst,frame,p,m=key
    d=episode(key,s)
    # Recompute the shared-history policy from acknowledged tile packets.
    shared=greedy(J[i:i+1],inv(np.round(d['ack'],8))[None],42)[0]
    assert np.array_equal(shared,replay[i])
    loc=i-fold*150
    lookup=opts[fold]
    base=choices(i)
    keys=[]
    send=[]
    def add(method,rate,f,cost,n,ix,design,index=-1):
        z=f-6-16*n
        assert cost+f<=B and len(ix)>=n
        send.append(packet(d,ix[:n],f,s))
        keys.append((B,method,rate,index,f,cost,B-f-cost,n,z//n,z%n,design))
    for B in BUDGETS:
        for b in (0,*RATES):
            r=(b+2 if b else 0)
            f=B-r
            # Fixed duplex partition: identical forward payload, reverse slot idle.
            for name in (UNIFORM,SOURCE,HIST):
                design,n=lookup[name,f]
                ix=shared if name==HIST else base[design]
                add(name if not b else name+'-duplex',b,f,0,n,ix,design)
            if b==0:
                add(ORACLE,0,B,0,n,replay[i],'full covariance')
            else:
                n=lookup[SOURCE,f][1]
                for name in (V,U,SC,SH,SV,POL):
                    ids,ix=books[fold,b][(name,B) if name==POL else name]
                    add(name,b,f,r,n,ix[loc],name,ids[loc])
    errors=icp(d,send,s)
    weak,aligned,_=axes(H[i])
    similarity=np.linalg.norm(inv(prior_est[i])-inv(H[i]))/np.linalg.norm(inv(H[i]))
    common=(i,TRAJ[fold]['trajectory_id'],burst,frame,p,m,
            '-'.join(str(v) for v in d['prior']),d['loss'],np.linalg.norm(d['target'])*100/s,
            np.trace(inv(H[i])[3:,3:]),len(d['map']),similarity,*weak,*aligned)
    return [(*common,*k,*v) for k,v in zip(keys,errors)]

def checked(job):
    func,i=job
    x=func(i)
    if guard.violations:
        raise RuntimeError("Guard violation")
    return x

def parallel(func,jobs):
    with mp.get_context('fork').Pool(8) as workers:
        return workers.map(checked,[(func,i) for i in jobs],chunksize=1)

def blockgreedy(c,mode='risk'):
    return np.concatenate([greedy(J[q],c[q],42,mode) for q in np.array_split(np.arange(len(H)),10)])

if __name__=='__main__':
    compile_search()
    frames=[]
    trials=[]
    depths=[]
    quality=['cm','deg','failure','lost','inliers']
    for s in (1,100):
        print('Loading DEV5',s,flush=True)
        depths.extend(load(s))
        H,J,augment,prior_est=map(np.stack,zip(*parallel(get_map,range(len(EPISODES)))))
        eye=np.broadcast_to(I,H.shape)
        stable=blockgreedy(eye,'D')
        task=blockgreedy(eye)
        replay=blockgreedy(inv(H))
        expected=blockgreedy(inv(prior_est))
        for group in range(0,len(H),5):
            assert np.all(J[group:group+4]==J[group])
            assert np.all(prior_est[group:group+4]==prior_est[group])
        assert np.isfinite(H).all()
        print('Training allocation trials',s,flush=True)
        df=pd.DataFrame([row for z in parallel(tune,np.where(PRIMARY)[0]) for row in z],
                        columns=['episode','fold','design','fwd','n']+quality)
        opts=[optimize(t,df) for t in range(5)]
        df['unit']='m' if s==1 else 'cm'
        trials.append(df)
        print('Training five folds',s,flush=True)
        jobs=[(fold,b) for fold in range(5) for b in RATES]
        books=dict(zip(jobs,parallel(fit,jobs)))
        print('Running ICP',s,flush=True)
        columns=['episode','trajectory','burst','frame','perturb','variant','history','erasure','initial_cm','trace_t','map_size','expected_cov_rel_error',
                 *[f'v{k}' for k in range(6)],*[f'u{k}' for k in range(6)],
                 'budget','method','b','code','fwd','rev','idle','points','base_depth','refined','design']+quality
        df=pd.DataFrame([row for z in parallel(evaluate,range(len(EPISODES))) for row in z],columns=columns)
        df['unit']='m' if s==1 else 'cm'
        frames.append(df)
        guard.record(f'B-{s}')
    pd.DataFrame(depths,columns=['scale','trajectory','frame','bits','count','sse_mm2','max_mm']).to_csv(
        'results/stage_b_depth_precision.csv',index=False)
    pd.concat(trials).to_csv('results/stage_b_allocation_trials.csv',index=False)
    allrows=pd.concat(frames)
    allrows[allrows.variant==0].to_csv('results/stage_b_episodes.csv',index=False)
    allrows[allrows.perturb==0].to_csv('results/stage_b_fixed_source_intervention.csv',index=False)
    from analysis_b import stage_b
    stage_b()
    guard.record('stage_b')
