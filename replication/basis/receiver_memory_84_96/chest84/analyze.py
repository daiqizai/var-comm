"""Paired trial replay. Full query denominators include all early, unlabelled and target-missing ticks."""
from trial import *
def load(name):
    bags=[];audit=[]
    s=source(name)
    for f in range(SOURCES[name][1]):
        g=design(name,f);te=g['te'];r=dict(np.load(folder(name)/'cache'/('pred%d.npz'%f)))
        assert np.array_equal(g['pos'][te],r['pos'])
        assert (r['p']%SOURCES[name][1]==f).all()
        c=~np.isnan(r['target']);obs=c&r['hit']
        for key in ('ridge_base','ridge_extra','trees_base','trees_extra'):
            assert np.array_equal(np.isfinite(r[key]),obs)
        assert np.array_equal(r['hit'],r['rz']<3*LIMIT//4)
        assert (r['D'][r['hit']]==r['act'][r['hit']]).all()
        audit.append(dict(name=name,fold=f,people=len(set(g['p'][te])),n=g['nt'],candidates=te.sum(),
                          archives=r['hit'].sum(),with_target=obs.sum(),targets=c.sum(),train=int(r.pop('train')),errors=0))
        bags.append(r)
    r={k:np.concatenate([b[k] for b in bags]) for k in bags[0]}
    assert np.array_equal(np.sort(r['pos']),np.flatnonzero(ages(s['seq'])>=30))
    return r,s['person'],audit
def values(r,method):
    t=r['target'];ok=np.isfinite(t)&r['hit'];a=r[method+'_base'];b=r[method+'_extra']
    yt=np.log1p(t);y=r['y'];valid=y>=0
    def take(v):return np.where(ok,v,0.)
    return dict(opportunity=np.ones(len(t)),label=valid,z=r['hit'],z_obs=ok,
                miss=r['act']!=r['D'],pair_miss=r['pair']!=r['D'],old_miss=r['old']!=r['D'],
                pair_true=(r['pair']==y)&valid,act_true=(r['act']==y)&valid,old_true=(r['old']==y)&valid,
                s0=take((a-yt)**2),s1=take((b-yt)**2),ae0=take(abs(np.expm1(a)-t)),ae1=take(abs(np.expm1(b)-t)),
                wins=take(abs(a-yt)<abs(b-yt)),targetable=np.isfinite(t))
def ratio(s):
    return (s[...,0]-s[...,1])/s[...,0]
def quantile(v):
    assert np.isfinite(v).all()
    return np.quantile(v,[.025,.975])
def itemize(r,persons,task,method):
    ids,idx=np.unique(r['p'],return_inverse=True);n=np.array([int(np.sum(persons==k)) for k in ids])
    assert n.sum()==len(persons)
    w=weights(r['age'],task=task)
    vals=values(r,method)
    features=np.stack(list(vals.values()),axis=1)
    b=np.column_stack([np.bincount(idx,weights=w.mean(1)*z) for z in features.T])
    l=w.T@features
    assert np.allclose(b.sum(0),l.mean(0),atol=1e-7)
    def out(x,n):
        a=dict(zip(vals,x/n))
        a.update(mse0=a['s0']/a['z_obs'],mse1=a['s1']/a['z_obs'],gain=a['s0']-a['s1'],rel=1-a['s1']/a['s0'],
                 mae0=a['ae0']/a['z_obs'],mae1=a['ae1']/a['z_obs'],mae_gain=(a['ae0']-a['ae1'])/a['z_obs'],
                 true_diff=a['act_true']-a['pair_true'],match_diff=a['pair_miss']-a['miss'])
        return a
    agg=out(b.sum(0),n.sum())
    people=[dict(person=p,n=N,**out(row,N)) for p,N,row in zip(ids,n,b)]
    links=[dict(link=i+1,n=n.sum(),**out(row,n.sum())) for i,row in enumerate(l)]
    agg.update(n=n.sum(),people=len(n),up=sum(a['gain']>0 for a in people),links_up=sum(a['gain']>0 for a in links))
    for key,t in [('person',b),('link',l)]:
        boot=samples(len(t))
        y=boot@t
        f=dict(zip(vals,y.T))
        denom=boot@(n if key=='person' else np.full(len(l),n.sum()))
        for label,metrics in [('ratio',1-f['s1']/f['s0']),('net',(f['s0']-f['s1'])/denom),
                             ('mae',(f['ae0']-f['ae1'])/f['z_obs']),('true',(f['act_true']-f['pair_true'])/denom),
                             ('match',(f['pair_miss']-f['miss'])/denom)]:
            agg[key+'_'+label+'_lo'],agg[key+'_'+label+'_hi']=quantile(metrics)
    agg['min_omit']=min(out(b.sum(0)-row,n.sum()-j)['rel'] for j,row in zip(n,b))
    return agg,people,links
def compute(name):
    r,p,audit=load(name);dest=folder(name)/'tables'
    summary=[];people=[];links=[]
    for task in [4,1]:
        for method in ['ridge','trees']:
            a,u,l=itemize(r,p,task,method)
            base=dict(source=name,task=task,reader=method)
            summary.append({**base,**a})
            people.extend([{**base,**x} for x in u]);links.extend([{**base,**x} for x in l])
            print(name,task,method,*(round(a[k],6) for k in ['opportunity','z','z_obs','miss','match_diff','true_diff','mse0','mse1','rel','person_ratio_lo','person_ratio_hi','gain','mae_gain','up']),flush=True)
    for file,t in [('summary',summary),('people',people),('links',links),('audit',audit)]:write(dest/(file+'.csv'),t)
    if name=='MHEALTH' and (BASE/'known81/tables/summary.csv').exists():
        with (BASE/'known81/tables/summary.csv').open() as f:ref=list(csv.DictReader(f))
        for row in summary:
            old,=[v for v in ref if v['source']==name and v['variant']=='both' and v['scope']=='all' and v['task']==str(row['task'])]
            for a,b in [('z','z'),('opportunity','opportunity'),('miss','miss'),('true_diff','true_pair'),('act_true','correct')]:
                assert abs(float(old[b])-row[a])<1e-8,(a,row[a],old[b])
if __name__=='__main__':
    for s in sys.argv[1:]:compute(s)
