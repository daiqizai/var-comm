"""Evaluate frozen policies. Post hoc time sharing is intentionally favorable to the control."""
from gate import LABEL,endpoint
from sources import TASKS,archive,root,weights,samples,write
from scipy.optimize import linprog
from scipy.sparse import kron,eye
import numpy as np,sys,csv
def frontier(z,c,t):
    # At fixed volume mix two policies. Refine the supporting chord until no point below it.
    n=len(z);a=np.arange(n)
    assert z.shape==c.shape and z.ndim==2 and (z[:,0]==0).all() and (c[:,0]==0).all()
    lo=np.zeros(n,'i8');hi=np.argmax(z,axis=1)
    assert np.all(z[a,hi]+1e-7>=t) and np.all(t>=0)
    t=np.minimum(t,z[a,hi])
    for _ in range(z.shape[1]+1):
        width=z[a,hi]-z[a,lo]
        slope=np.divide(c[a,hi]-c[a,lo],width,out=np.zeros(n),where=width>1e-15)
        delta=c-slope[:,None]*z
        j=delta.argmin(1);update=(delta[a,j]<delta[a,lo]-1e-11)&(width>1e-15)
        if not update.any():break
        left=update&(z[a,j]<t);right=update&~left
        lo[left]=j[left];hi[right]=j[right]
    else:raise ValueError('chord did not converge')
    w=np.divide(t-z[a,lo],width,out=np.zeros(n),where=width>1e-15)
    assert np.min(w)>-1e-7 and np.max(w)<1+1e-7
    return (1-w)*c[a,lo]+w*c[a,hi],lo,hi,w
def grouped(z,c,t):
    # Costs and record counts are already weighted to the common denominator.
    m,k=z.shape
    eq=kron(eye(m),np.ones((1,k)),format='csr')
    sol=linprog(c.ravel(),A_eq=__import__('scipy').sparse.vstack((eq,z.reshape(1,-1))),b_eq=np.r_[np.ones(m),t],bounds=(0,1),method='highs')
    assert sol.success,sol.message
    assert abs(z.ravel()@sol.x-t)<1e-6
    return sol.fun
def test():
    rng=np.random.default_rng(76031)
    out=[]
    for k in [7,77]:
        v=rng.integers(0,35,(100,k)).astype(float);l=rng.integers(0,22,(100,k)).astype(float)
        v[:,0]=l[:,0]=0.
        t=rng.uniform(size=100)*v.max(1);t[0]=0;t[1]=v[1].max()
        est=frontier(v,l,t)[0]
        for a,b,q,r in zip(v,l,t,est):
            check=grouped(a[None],b[None],q)
            assert abs(check-r)<1e-7
            out.append(dict(test=len(out),k=k,t=q,bound=r,LP=check,errors=0))
    return out
def alternatives(r):
    p=r['pure'];o=r['old'];d=r['D'];y=r['y'];n=len(y)
    fields=dict(z=np.c_[np.zeros(n,bool),p],
                wrong=np.c_[np.zeros(n,bool),(~p)&(o!=d)[:,None]],
                dec=np.c_[r['pair'],np.where(p,d[:,None],o[:,None])])
    fields['miss']=fields['dec']!=d[:,None];fields['true']=fields['dec']==y[:,None]
    return fields
def basevals(r,f):
    h=r['hit'];d=r['D'];y=r['y'];hy=r['hy']
    v=dict(opp=np.ones(len(y)),labels=y>=0,z=h,loss=hy!=d,correct=hy==y,old=r['old']==y,pair=r['pair']==y,
           pair_loss=r['pair']!=d,ideal_true=d==y)
    ix=np.arange(len(y));w=r['prob']
    for name in ['z','wrong','miss','true']:
        a=f[name];v['live_'+name]=(1-w)*a[ix,r['left']]+w*a[ix,r['right']]
    v['chose_record']=(1-w)*(r['left']!=0)+w*(r['right']!=0)
    return v
def matrix(r,f,mask):
    people=r['people'];ids,den=np.unique(people,return_counts=True);n=den.sum();seeds=np.unique(r['seed'])
    key=np.c_[r['p'],r['seed']]
    uq,ind=np.unique(key,axis=0,return_inverse=True)
    assert np.array_equal(np.unique(uq[:,0]),ids)
    modes=r['options'];ix=np.arange(len(modes))[:,None]
    v=basevals(r,f)
    cols=list(v)
    stats=np.column_stack(list(v.values()))
    outcomes=np.column_stack([f[k][ix,modes] for k in ('z','wrong','miss','true')])
    return ids,den,uq,ind,cols,stats,outcomes
def within(z,c,t):
    return frontier(z[None,:],c[None,:],np.array([t]))[0][0]
def stats(src,task=1,scope='all',bootstrap=True):
    r=dict(np.load(archive(src)))
    family=alternatives(r)
    mask=r['change'] if scope=='change' else r['y']>=0 if scope=='labeled' else np.ones(len(r['p']),bool)
    ids,den,uq,ind,cols,a,b=matrix(r,family,mask);tot=den.sum()
    h=weights(r['age'],task,4,'dynamic').mean(1)/len(np.unique(r['seed']))*mask
    sums=[];units=[];base=dict(source=src,task=task,scope=scope)
    for i,k in enumerate(uq):
        u=np.flatnonzero(ind==i)
        sums.append(np.r_[h[u]@a[u],h[u]@b[u]])
    sums=np.array(sums)
    by=np.stack([sums[uq[:,0]==j].sum(0) for j in ids])
    values=sums.sum(0)/tot
    m=len(cols);k=len(LABEL)
    result=dict(**base,n=tot,people=len(ids),**dict(zip(cols,values[:m])))
    z,c,real,truth=values[m:].reshape(4,k)
    t=result['z'];loss=result['loss']
    results=[]
    for i,name in enumerate(LABEL):
        results.append(dict(**base,id=i,name=name,z=z[i],ideal_loss=c[i],actual_loss=real[i],correct=truth[i]))
    parts=sums[:,m:].reshape(len(sums),4,k)/tot
    for mode,N in [('constant',7),('gate',k)]:
        miss,j,s,p=frontier(z[None,:N],c[None,:N],np.array([t]))
        assert abs(miss[0]-grouped(z[None,:N],c[None,:N],t))<1e-7
        py=by[:,m:].reshape(len(by),4,k)/tot
        result.update({mode+'_loss':miss[0],mode+'_margin':miss[0]-loss,mode+'_left':LABEL[j[0]],mode+'_right':LABEL[s[0]],mode+'_p':p[0],
                   mode+'_people':grouped(py[:,0,:N],py[:,1,:N],t)-loss,mode+'_groups':grouped(parts[:,0,:N],parts[:,1,:N],t)-loss})
    assert result['gate_margin']<=result['constant_margin']+1e-7
    assert result['gate_groups']<=result['gate_people']+1e-7 and result['gate_people']<=result['gate_margin']+1e-7
    actual=endpoint(z,real,t)
    result.update(real_margin=actual[0]-loss,first=LABEL[actual[1]],second=LABEL[actual[2]],share=actual[3],
                  true_minus_pair=result['correct']-result['pair'],true_minus_live=result['correct']-result['live_true'],
                  more_z=t-result['live_z'],fewer_miss=result['live_miss']-loss,retained_z=t/max(z[:7]),
                  match=1-loss/result['opp'],live_match=1-result['live_miss']/result['opp'])
    if bootstrap:
        S=samples(len(ids));scaled=(S@by)/(S@den)[:,None]
        def col(name):return scaled[:,cols.index(name)]
        z0,c0=scaled[:,m:m+k],scaled[:,m+k:m+2*k]
        vals={'gate':frontier(z0,c0,col('z'))[0]-col('loss'),'constant':frontier(z0[:,:7],c0[:,:7],col('z'))[0]-col('loss'),
              'more_z':col('z')-col('live_z'),'fewer_miss':col('live_miss')-col('loss'),
              'true_pair':col('correct')-col('pair'),'true_live':col('correct')-col('live_true')}
        for name,u in vals.items():
            result[name+'_lo'],result[name+'_hi']=np.quantile(u,[.025,.975])
    for j,id in enumerate(ids):
        row=by[j]/den[j]
        volume,miss=row[cols.index('z')],row[cols.index('loss')]
        z1,c1=row[m:m+k],row[m+k:m+2*k]
        alt=(values*tot-by[j])/(tot-den[j])
        omit=within(alt[m:m+k],alt[m+k:m+2*k],alt[cols.index('z')])-alt[cols.index('loss')]
        units.append(dict(**base,person=id,n=den[j],**dict(zip(cols,row[:m])),gate_margin=within(z1,c1,volume)-miss,without=omit))
    result.update(up=sum(x['gate_margin']>1e-8 for x in units),down=sum(x['gate_margin']<-1e-8 for x in units),min_without=min(x['without'] for x in units))
    if src in TASKS and scope=='all':
        ref=root(src).parent/('external73' if src=='MHEALTH' else 'strong72')/'tables/summary.csv'
        with ref.open() as f:
            u,=[x for x in csv.DictReader(f) if x['source']==src and (int(x['task']),int(x['cache']),x['policy'],int(x['parts']),int(x['two']))==(task,4,'dynamic',24,0)]
        for key,name in [('z','z'),('correct','correct'),('loss','unmatched'),('true_minus_pair','true_vs_pair')]:
            assert abs(result[key]-float(u[name]))<1e-7,(key,src,result[key],u[name])
    return result,results,units
def run(srcs):
    dest=root(srcs[0]);out=dest/'tables';out.mkdir(exist_ok=True)
    R=[];P=[];U=[]
    for tag in ['audit','calibration']:
        data=[]
        for src in srcs:
            with (dest/'cache'/f'{src}_{tag}.csv').open() as fp:data+=list(csv.DictReader(fp))
        write(out/(tag+'.csv'),data)
    for src in srcs:
        configs=[(1,'all'),(4,'all')]
        if src in ('EMG','HAPT','MHEALTH'):configs.append((1,'labeled'))
        if src=='HARTH':configs.append((1,'change'))
        for task,scope in configs:
            r,p,u=stats(src,task,scope)
            print(src,task,scope,*(round(r[k],4) for k in ('z','loss','live_z','live_miss','constant_margin','gate_margin','gate_lo','gate_hi','gate_groups','true_minus_pair')),flush=True)
            R.append(r);P+=p;U+=u
    for key,v in [('summary',R),('policies',P),('people',U)]:write(out/(key+'.csv'),v)
if __name__=='__main__':
    if 'lp' in sys.argv:write(root('EMG')/'tables/lp.csv',test())
    else:run(['HARTH'] if 'HARTH' in sys.argv else TASKS)
