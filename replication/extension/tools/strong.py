"""Select best switch retrospectively for each held-out person, and count the empirical lookup floor."""
import csv,sys
from pathlib import Path
import numpy as np
B=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(B/'cut90'))
from replay import read,coeffs,samples,write
from trial import SOURCES,source
pred=['switch','literal','logit','trees','rank_logit','rank_trees']
def compute():
    people=[];tally=[];checks=[]
    rates=read(B/'reports/weights.csv')
    for name in ('MHEALTH','PAMAP2','DSADS'):
        nfold=SOURCES[name][1];src=source(name)
        for target in ('local','original','no_veto'):
            data=[]
            for i in range(nfold):
                d=dict(np.load(B/'cache'/f'{name}_{i}_{target}.npz'))
                c=dict(np.load(B/'cache'/f'{name}_{i}_local.npz'))
                if target!='local':
                    a=dict(np.load(B/'cache'/f'{name}_{i}_original.npz'))
                    assert np.array_equal(d['D'],a['D'])
                    assert np.array_equal(a['hit'],c['hit']&(c['D']==d['D']))
                    if target=='no_veto':assert np.array_equal(c['hit'],d['hit'])
                d['fold']=np.full(len(d['D']),i)
                assert np.all(d['support']==c['support'])
                assert all(np.array_equal(d[k][~d['support']],d['switch'][~d['support']]) for k in pred)
                data.append(d)
            r={k:np.concatenate([z[k] for z in data]) for k in data[0]}
            ids,index=np.unique(r['person'],return_inverse=True)
            n=np.bincount(np.searchsorted(ids,src['person']));N=n.sum();bt=np.vstack([np.ones(len(ids)),samples(len(ids))])
            D=r['D'];j=r['joint'];y=r['y']
            mask=r['support']&~r['hit']
            assert np.array_equal(r['switch'][r['hit']],j[r['hit']])
            # A row includes the fold and all seven recovered data bytes. The echo is independent of the observation.
            keys=np.empty(mask.sum(),dtype=[('fold','i4'),('x','V7')]);keys['fold']=r['fold'][mask];keys['x']=r['mandatory'][mask]
            _,ix=np.unique(keys,return_inverse=True);ix=ix.reshape(-1)
            bins=np.zeros((ix.max()+1,SOURCES[name][2]),'i4')
            np.add.at(bins,(ix,D[mask]),1)
            empirical=int((bins.sum(1)-bins.max(1)).sum())
            checks.append(dict(source=name,target=target,supported_missing=int(mask.sum()),keys=len(bins),conflicting=int(((bins>0).sum(1)>1).sum()),lookup_errors=empirical))
            for k in (1,4):
                rate=np.mean([float(a['first_only']) for a in rates if int(a['deadline'])==k])
                def count(ev):return np.bincount(index,weights=ev)
                panel=np.column_stack([count(r[z]!=D) for z in pred])
                chosen=np.argmin(panel,axis=1)
                oracle=np.column_stack([r[z] for z in pred])[np.arange(len(j)),chosen[index]]
                assert np.array_equal(count(oracle!=D),panel.min(1))
                same=np.where(mask,oracle,j)
                diffs={s:panel[:,i]-count(j!=D) for i,s in enumerate(pred)}
                diffs.update(best=panel.min(1)-count(j!=D),same=count(same!=D)-count(j!=D),best_label=count(j==y)-count(oracle==y),
                             declared=count(r['hit']&(j!=D)),joint=count(j!=D),oracle=count(oracle!=D))
                meta=dict(source=name,target=target,deadline=k)
                for ix,pid in enumerate(ids):people.append(dict(**meta,person=pid,n=n[ix],choice=pred[chosen[ix]],**{a:int(b[ix]) for a,b in diffs.items()}))
                row=dict(**meta,rate=rate,lookup=rate*empirical/N)
                for label,cnt in diffs.items():
                    vals=rate*(bt@cnt)/(bt@n)
                    row[label]=vals[0]
                    row[label+'_lo'],row[label+'_hi']=np.quantile(vals[1:],[.025,.975]);row[label+'_wins']=(cnt>0).sum()
                tally.append(row)
                if k==1:print(name,target,*[str(z)+'='+str(round(row[z],4)) for z in ['best','best_lo','best_hi','same','joint','oracle','lookup','declared']])
    for key,rows in [('oracle',tally),('selector',people),('lookup',checks)]:write(B/'reports'/f'{key}.csv',rows)
if __name__=='__main__':compute()
