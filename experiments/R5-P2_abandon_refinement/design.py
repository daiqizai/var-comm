import seal
from data import *
from solve import solve
import hashlib, time, sys, math, argparse, traceback
RHO=[.05,.15,.30,.50,.70,.85,.95]
WEIGHTS=[1.,1.5]
NOISE=[0.,.03]
SEED=512052
def posterior(r,e):
    return round(e+(1-2*e)*r,8)
def odds(p,w):
    return round(w*p/(1-p),11)
def probabilities(extra):
    return sorted(set(odds(posterior(r,e),w) for w in WEIGHTS for e in ([0] if extra else NOISE) for r in RHO))
def save(name,j):
    with open(name,'w') as f: json.dump(j,f,indent=2,allow_nan=False)
def entropy(x):
    p=x[x>0]/x.sum()
    return float(-p@np.log2(p))
def info(C):
    ha,hb,h=entropy(C.sum(1)),entropy(C.sum(0)),entropy(C)
    return dict(H_A=ha,H_B=hb,I_AB=ha+hb-h,H_A_given_B=h-hb,observed=int((C>0).sum()),alphabet=C.size)
def prepare():
    meta={}; jobs=[]; stats={}
    for task,ids,fold,a,raw,m,n,d in itertools.chain(charts(meta),faces(meta),clinc(meta)):
        key=task.split('_')[0]
        losses=['exact']
        if task in ('chartqa','celeba'): losses+=['hamming']
        if task=='chartqa': losses+=['kendall']
        final=np.empty_like(raw); stats[task]=[]
        for f in range(5):
            train=fold!=f
            median=None if d is None else float(np.median(d[train]))
            b=raw if d is None else 2*raw+(d>median)
            final[~train]=b[~train]
            C=np.bincount((a*n+b)[train],minlength=m*n).reshape(m,n)
            stats[task].append(dict(fold=f,n_train=int(train.sum()),n_test=int((~train).sum()),median=median,**info(C)))
            for loss in losses:
                for s,l in RATES[key]:
                    for extra in (0,1):
                        jobs.append((task,f,loss,s,l,extra,C))
        stats[task].append(dict(pooled_oof=info(np.bincount(a*n+final,minlength=m*n).reshape(m,n))))
        np.savez('.cache/'+task+'.npz',ids=ids,fold=fold,a=a,b=final,m=m,n=n)
    save('source_stats.json',dict(meta=meta,statistics=stats))
    return jobs
def specialized(C,A,B,P,L):
    out=[]
    for d,U,k in [(C.sum(1),A,P),(C.sum(0),B,P*L)]:
        if np.array_equal(U,np.eye(len(U))) or k>=len(U):
            idx=np.argsort(-d,kind='stable')[:k]
            out.append(U[:,idx].max(1))
        else:
            # Exhaustive k-subsets, at most C(16,8) candidates.
            select=np.array(list(itertools.combinations(range(len(U)),k)))
            val=U[:,select].max(2)
            out.append(val[:,np.argmax(d@val)])
    return out
def orbit(C,P,L,t):
    # Balanced CLINC. Distinct domains first, then second groups for domains 0..5.
    assert np.all(C[C>0]==16) and L==8 and P in (4,8,16)
    m,n=C.shape
    x=np.zeros_like(C,bool)
    for i in range(min(10,P)): x[i,15*i:15*i+8]=1
    for i in range(P-10):
        x[i,15*i+8:15*i+15]=1
        x[i,15*(6+i//7)+8+i%7]=1
    from solve import choose
    return choose(x,np.eye(m),np.eye(n),1,t),x
def stem(job):
    return '.cache/'+'_'.join(str(x) for x in job[:6])
def calculate(job):
    task,f,loss,s,l,extra,C=job
    P,L=2**(s+extra),2**(l-s)
    A,B=scores(task,loss,*C.shape)
    sa,sb=specialized(C,A,B,P,L)
    ts=probabilities(extra)
    rec=[]; values={}; books={}
    def log(t,cert,sc):
        v=(C*(sc[0]+t*sc[1])).sum()/((1+t)*C.sum())
        rec.append(dict(task=task,fold=f,loss=loss,b1=s+extra,b2=l+extra,extra=extra,ratio=t,train_utility=v,**cert))
    for j,sa1 in enumerate((sa,sb)):
        prob=C.sum(1-j)
        rec.append(dict(task=task,fold=f,loss=loss,b1=s+extra,b2=l+extra,extra=extra,
                        ratio=['short','long'][j],method='subset/top-k',status='analytic',gap=0,
                        train_utility=prob@sa1/C.sum(),seconds=0))
    def interval(i,j):
        for h in (i,j):
            if h in values: continue
            t=ts[h]; book=np.zeros_like(C,bool)
            if task=='clinc':
                sc,book=orbit(C,P,L,t)
                cert=dict(method='balanced counting',status='analytic',gap=0,seconds=0)
            else:
                sc,cert=solve(C,A,B,P,L,1,t,loss=='exact',90,book)
            log(t,cert,sc)
            values[h]=sc; books[h]=book
        if j<=i+1: return
        if np.max(abs(((values[i]-values[j])*C).sum((1,2))))<1e-8:
            # A common maximizer of two linear objectives wins throughout their convex hull.
            for h in range(i+1,j):
                values[h]=values[i]; books[h]=books[i]
                log(ts[h],dict(method='affine hull',status='endpoints',gap=max(r['gap'] for r in rec),
                               message=f'{ts[i]} to {ts[j]}',seconds=0),values[h])
        else:
            k=(i+j)//2
            interval(i,k); interval(k,j)
    interval(0,len(ts)-1)
    np.savez_compressed(stem(job)+'.npz',C=C,ts=ts,sa=sa,sb=sb,
                        values=[values[i] for i in range(len(ts))],books=[books[i] for i in range(len(ts))])
    save(stem(job)+'.json',rec)
def parallel(jobs,func,workers):
    procs={}; failed=[]; done=0
    while jobs or procs:
        while jobs and len(procs)<workers:
            job=jobs.pop()
            pid=os.fork()
            if pid==0:
                seal.events.clear()
                err=0
                try: func(job)
                except BaseException:
                    traceback.print_exc(); err=1
                with open('.cache/audit'+str(os.getpid()),'w') as f: json.dump(seal.events,f)
                os._exit(err)
            procs[pid]=job
        pid,status=os.wait()
        job=procs.pop(pid)
        file='.cache/audit'+str(pid)
        if os.path.isfile(file): seal.events.extend(json.loads(read(file)))
        if status: failed.append(stem(job))
        done+=1
        if done%25==0: print(time.strftime('%T'),done,'done, remaining',len(jobs)+len(procs),'failed',failed,flush=True)
    if failed: raise RuntimeError(failed)
def cli():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('dev','confirm'),required=True)
    parser.add_argument('--authorization')
    args=parser.parse_args()
    if args.mode=='confirm':
        if not args.authorization: parser.error('external authorization required')
        parser.error('no external authorization verifier provisioned, seal stays closed')
    if args.authorization: parser.error('dev accepts no authorization')
    if json.loads(read('sanity_check.json'))['status']!='PASS': raise RuntimeError('sanity')
if __name__=='__main__':
    cli()
    files=['data.py','design.py','solve.py','check.py','seal.py']
    lock=dict(mode='dev',inputs=dict(zip(FILES,HASHES)),source={p:seal.digest(read(p)) for p in files},
              rho=RHO,weights=WEIGHTS,flip=NOISE,rates=RATES,seed=SEED,bootstrap=10000,
              gates=[.05,[.03,.015],.01,.01,.5,'survive free history'],primary=[2,4],extreme=.95,
              losses=['exact','hamming','kendall','posterior Brier and log'],attrs=ATTR)
    if os.path.exists('dev_lock.json'): assert json.loads(read('dev_lock.json'))==json.loads(json.dumps(lock))
    else: save('dev_lock.json',lock)
    jobs=prepare()
    save('.cache/jobs.json',[list(j[:6]) for j in jobs])
    print('jobs',len(jobs),flush=True)
    # Start slow graded jobs early. No worker reads any source files from datasets.
    jobs.sort(key=lambda j:(j[2]!='exact',j[0]=='celeba',-j[5]))
    parallel(jobs,calculate,14)
