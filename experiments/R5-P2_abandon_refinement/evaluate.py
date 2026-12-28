"""Evaluate fitted codebooks on the held-out fold only, then resample paired units."""
from design import *
import contextlib
def write_csv(name,rows):
    with open(name,'w',newline='') as f:
        cols=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader(); w.writerows(rows)

def transitions():
    # Each row type repeated count times. Half in each previous state, exact Markov
    # transition proportions, stratified flips. Shared by all arms on each unit.
    rows=[]
    for r,e,x,y,flip in itertools.product(RHO,NOISE,range(2),range(2),range(2)):
        n=2000*(r if x==y else 1-r)*(e if flip else 1-e)
        assert abs(n-round(n))<1e-8
        rows.append(dict(rho=r,noise=e,previous=x,current=y,observed=x^flip,count=round(n)))
    write_csv('paired_traces.csv',rows)
    return rows

def load_fold(task,f,loss,s,l,extra):
    stem1=stem((task,f,loss,s,l,extra))
    with np.load(stem1+'.npz') as d:
        return d['sa'],d['sb'],dict(zip(d['ts'],d['values']))

def evaluate(task,loss,s,l,trace):
    with np.load('.cache/'+task+'.npz') as d:
        ids,fold,a,b=[d[z] for z in ('ids','fold','a','b')]
    n=len(a)
    cols={}
    def put(k,v): cols.setdefault(k,np.zeros(n))[test]=v
    for f in range(5):
        test=fold==f
        i,j=a[test],b[test]
        sa,sb,base=load_fold(task,f,loss,s,l,0)
        plus=load_fold(task,f,loss,s,l,1)[2]
        put('special_short',sa[i]); put('special_long',sb[j])
        for w in WEIGHTS:
            def score(book,p,y):
                return book[odds(p,w)][y,i,j]*(w if y else 1)/(1+w)
            for name,book in [('blind',base),('blind1',plus)]:
                put((w,name),score(book,.5,0)+score(book,.5,1))
            for r in RHO:
                for name,e,book in [('adaptive',0.,base),('flip3',.03,base),('ack1',0.,plus)]:
                    val=np.zeros(len(i))
                    for t in trace:
                        if t['rho']!=r or t['noise']!=e or not t['count']: continue
                        p=posterior(r if t['observed'] else 1-r,e)
                        val+=t['count']/2000*score(book,p,t['current'])
                    put((w,name,r),val)
    out=[]
    for w in WEIGHTS:
        short,long=cols['special_short'],cols['special_long']
        blind,blind1=cols[w,'blind'],cols[w,'blind1']
        refine=(short+w*long)/(1+w)-blind
        for r in RHO:
            adv,noise,ack1=[cols[w,name,r] for name in ('adaptive','flip3','ack1')]
            values=dict(specialized_short=short,specialized_long=long,blind=blind,blind_plus1=blind1,
                        adaptive=adv,adaptive_3pct=noise,free_ack=adv,free_ack_plus1=ack1,
                        shuffled_blind=blind,shuffled_gain=blind-blind,purchased_given_ack=adv-adv,
                        G_refine=refine,G_switch=adv-blind1,G_same=adv-blind,G_switch_3pct=noise-blind1,
                        vs_free_ack_plus1=adv-ack1)
            assert np.allclose(adv,cols[w,'adaptive',round(1-r,2)])
            if r==.5: assert np.allclose(adv,blind) and np.allclose(noise,blind)
            out.append((dict(task=task,loss=loss,b1=s,b2=l,wB=w,rho=r,n=n),values))
    return (ids,fold,a,b),out

def bootstrap(n):
    rng=np.random.default_rng(SEED)
    weights=np.empty((10000,n))
    for k in range(0,10000,100):
        ix=rng.integers(0,n,(100,n))+n*np.arange(100)[:,None]
        weights[k:k+100]=np.bincount(ix.ravel(),minlength=100*n).reshape(100,n)/n
    return weights

def summarize(out,W):
    # Same bootstrap multiplicities for each outcome, trace, and encoder.
    vectors={}; rows=[]; ix=[]
    for key,vs in out:
        row=dict(key)
        for name,v in vs.items():
            row[name]=float(v.mean())
            if name in ['specialized_short','specialized_long','blind','blind_plus1','adaptive','adaptive_3pct','free_ack_plus1','G_refine','G_switch','G_same','G_switch_3pct','vs_free_ack_plus1']:
                k=v.round(13).tobytes()
                if k not in vectors: vectors[k]=(len(vectors),v)
                ix.append((row,name,vectors[k][0]))
        rows.append(row)
    M=np.stack([v for _,v in vectors.values()],axis=1)
    ci=np.quantile(W@M,[.025,.975],axis=0)
    for row,k,h in ix: row[k+'_lo'],row[k+'_hi']=map(float,ci[:,h])
    return rows

def raw(w,identity,out):
    ids,fold,a,b=identity
    for wi,weight in enumerate(WEIGHTS):
        part=out[wi*7:(wi+1)*7]
        key,v=part[-1]
        fields=['specialized_short','specialized_long','blind','blind_plus1','G_refine']
        arrays=[v[k] for k in fields]
        for k in ('adaptive','adaptive_3pct','free_ack_plus1'):
            for tag,x in part:
                fields.append(k+'_'+str(tag['rho']))
                arrays.append(x[k])
        if w[1] is None:
            w[1]=fields
            w[0].writerow(['task','loss','b1','b2','wB','unit','fold','A','B']+fields)
        assert fields==w[1]
        header=[key[k] for k in ('task','loss','b1','b2','wB')]
        for u,f,i,j,*values in zip(ids,fold,a,b,*np.round(arrays,12)):
            w[0].writerow(header+[u,f,i,j]+values)

def run(extra_jobs=()):
    trace=transitions()
    jobs=json.loads(read('.cache/jobs.json'))+list(extra_jobs)
    certs=[]
    for j in jobs: certs.extend(json.loads(read(stem(j)+'.json')))
    certs.extend(json.loads(read('.cache/toy_certs.json')))
    certs.extend(json.loads(read('.cache/soft_checks.json')))
    write_csv('solver_gaps.csv',certs)
    gaps={}
    for c in certs:
        if 'extra' not in c: continue
        gkey=(c['task'],c['loss'],c['b1']-c['extra'],c['b2']-c['extra'])
        gaps[gkey]=max(gaps.get(gkey,0),c['gap'])
    rows=[]
    with contextlib.ExitStack() as stack:
        writers={key:[csv.writer(stack.enter_context(open(key+'_per_unit.csv','w',newline=''))),None] for key in RATES}
        W=None
        for task in dict.fromkeys(j[0] for j in jobs):
            allout=[]
            for t,f,loss,s,l,e in jobs:
                if t!=task or f or e: continue
                identity,out=evaluate(task,loss,s,l,trace)
                raw(writers[t.split('_')[0]],identity,out)
                allout+=out
            n=len(identity[0])
            if W is None or W.shape[1]!=n: W=bootstrap(n)
            rows.extend(summarize(allout,W))
            print(task,len(allout),flush=True)
    for row in rows:
        gap=gaps[row['task'],row['loss'],row['b1'],row['b2']]
        row['grid_max_gap']=gap
        row['certificate']='restricted' if row['loss'].endswith('_shared') else ('certified' if gap<=1e-4 else 'uncertified')
    write_csv('rho_sweep.csv',rows)
    exact={(r['task'],r['b1'],r['b2'],r['wB'],r['rho']):r for r in rows if r['loss']=='exact'}
    comp=[]
    for r in rows:
        if r['loss']=='exact': continue
        ref=exact[r['task'],r['b1'],r['b2'],r['wB'],r['rho']]['G_switch']
        comp.append(dict(**r,hard_G_switch=ref,retained=r['G_switch']/ref if ref>1e-12 else None))
    write_csv('graded_loss_comparison.csv',comp)
    save('.cache/eval.json',rows)
if __name__=='__main__':
    cli()
    from posterior import jobs_soft
    run(json.loads(read('.cache/years.json'))+jobs_soft())
