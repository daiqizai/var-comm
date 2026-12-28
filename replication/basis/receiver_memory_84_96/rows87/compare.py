"""Same delivered records, same nominal action space. Separately relax the no-record rows."""
from shadow import *
def dataset(name):
    full=[];audit=[]
    for f in range(SOURCES[name][1]):
        g=design(name,f);te=g['te'];r=dict(np.load(cache(name,f)))
        with np.load(stem(name,f)) as u:
            mn=u['mn'];supp=mn<3*LIMIT//4
            h=r['hit'];e=supp&~h
            assert (supp[h]).all()
            test=dict(x=g['x'][:,:9],fold=np.full(len(te),f),supp=supp,missed=e,defaults=u['pred'])
            test.update({k:g[k] for k in ('p','age','y')})
            test.update({k:r[k] for k in ('act','D','old','hit','index')})
            full.append({k:v[te] for k,v in test.items()})
            audit.append(dict(source=name,fold=f,test=int(te.sum()),checked=len(te),min_checks=int(u['checks']),
                          dev_erasures=int(u['count']),supported=int(supp[te].sum()),actual=int(h[te].sum()),
                          supported_erased=int(e[te].sum()),alt=int(((r['index']>0)&e&te).sum()),errors=0))
    return {k:np.concatenate([d[k] for d in full]) for k in full[0]},audit
def main(name):
    s=source(name);r,audit=dataset(name)
    ids,index=np.unique(r['p'],return_inverse=True)
    n=np.array([np.sum(s['person']==i) for i in ids]);N=n.sum()
    assert N==len(s['person'])
    boot=samples(len(n));den=boot@n
    e=r['missed'];hit=r['hit'];supp=r['supp']
    D=r['D'];l=r['y'];act=r['act'];err=act!=D
    assert (act[hit]==D[hit]).all()
    rows=[];policy=[];people=[]
    key=np.c_[r['fold'],r['x']]
    _,inv,cnt=np.unique(key,axis=0,return_inverse=True,return_counts=True)
    anyhit=np.bincount(inv,weights=hit)>0
    for task in (1,4):
        w=weights(r['age'],task=task).mean(1)
        def total(z):return w@z/N
        def units(z):return np.bincount(index,weights=w*z)
        def unitarray(v):return np.stack([units(z) for z in v.T],axis=1)
        def floors(mask):
            # Empirical priors may be different in each fold. Allow test-frequency choices here.
            count=np.zeros((len(cnt),SOURCES[name][2]))
            np.add.at(count,(inv[mask],D[mask]),w[mask])
            conflict=(count>0).sum(1)>1
            return (count.sum(1)-count.max(1)).sum()/N,int(conflict.sum())
        floor,conf=floors(e);floor2,conf2=floors((~hit)&anyhit[inv])
        summary=dict(source=name,task=task,n=N,people=len(n),opp=total(np.ones(len(w))),records=total(hit),
                     support=total(supp),support_miss=total(e),not_supported=total(~supp),
                     joint_miss=total(err),joint_correct=total(act==l),cannot_reproduce=total(e&err),outside_miss=total((~supp)&err),
                     alt=total(e&(act!=r['old'])),exact_changes=total(e&(act!=r['old'])&(~err)),
                     true_fixes=total(e&(act==l)&(r['old']!=l)),true_breaks=total(e&(act!=l)&(r['old']==l)),
                     keys=len(cnt),repeated=int((cnt>1).sum()),rows_repeated=int(cnt[cnt>1].sum()),mixed=int(np.sum(anyhit&((np.bincount(inv,weights=~hit))>0))),
                     empirical_floor=floor,conflicts=conf,observed_floor=floor2,observed_conflicts=conf2)
        for mode in ('same','ideal'):
            baseline=np.where(supp,act,D) if mode=='ideal' else act
            dec=np.where(e[:,None],r['defaults'],baseline[:,None])
            assert (dec[hit]==D[hit,None]).all()
            costs=unitarray(dec!=D[:,None]);true=unitarray(dec==l[:,None])
            mismatch=units(err);tru=units(act==l)
            vals=(costs-mismatch[:,None]).sum(0)/N
            mat=boot@(costs-mismatch[:,None])/den[:,None]
            gain=(true-tru[:,None])*(-1);tb=boot@gain/den[:,None]
            best=int(vals.argmin())
            col=mat.argmin(1)
            for j,label in enumerate(BASES+('best',)):
                k=best if label=='best' else j;cols=col if label=='best' else np.full(len(mat),k)
                q=mat[np.arange(len(mat)),cols]
                lo,hi=np.quantile(q,[.025,.975])
                tl,th=np.quantile(tb[np.arange(len(mat)),cols],[.025,.975])
                one=dict(source=name,task=task,mode=mode,reader=label,picked=BASES[k],gap=vals[k],lo=lo,hi=hi,control_miss=costs[:,k].sum()/N,
                    true_diff=gain[:,k].sum()/N,true_lo=tl,true_hi=th,up=int(np.sum(costs[:,k]>mismatch+1e-8)))
                policy.append(one)
                if label=='best':
                    summary.update({mode+'_'+v:one[v] for v in ['picked','gap','lo','hi','true_diff','true_lo','true_hi','up']})
            for j,id in enumerate(ids):
                people.append(dict(source=name,task=task,mode=mode,person=id,n=n[j],score=mismatch[j]/n[j],correct=tru[j]/n[j],
                               **{nm:costs[j,i]/n[j] for i,nm in enumerate(BASES)},**{nm+'_true':true[j,i]/n[j] for i,nm in enumerate(BASES)}))
            assert floor<=costs.min(axis=1).sum()/N+1e-8
        rows.append(summary)
        print(name,task,*[k+'='+str(round(float(summary[k]),6)) for k in ['records','support_miss','alt','joint_miss','same_gap','same_lo','same_hi','ideal_gap','empirical_floor','observed_floor']])
    for k,items in [('audit',audit),('policy',policy),('summary',rows),('people',people)]:write(P/'tables'/(name+'_'+k+'.csv'),items)
if __name__=='__main__':main(sys.argv[1])
