"""Compute per-1,000 rates with the original query denominator, paired by person."""
import sys
from pathlib import Path
import numpy as np
B=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(B/'cut90'))
from replay import read,coeffs,samples,write
from trial import SOURCES,source
link=read(B/'reports/weights.csv')
out=[];units=[];trials=[];aud=[];bounds=[]
for name in ('MHEALTH','PAMAP2','DSADS'):
    folds=range(SOURCES[name][1])
    for f in folds:
        aud.extend(read(B/'cache'/f'{name}_{f}_audit.csv'))
        bounds.extend(read(B/'cache'/f'{name}_{f}_budgets.csv'))
    src=source(name)
    for target in ('local','original','no_veto'):
        ds=[dict(np.load(B/'cache'/f'{name}_{f}_{target}.npz')) for f in folds]
        d={key:np.concatenate([r[key] for r in ds]) for key in ds[0]}
        assert len(set(d['pos']))==len(d['person']) and np.array_equal(d['person'],src['person'][d['pos']])
        people,idx=np.unique(d['person'],return_inverse=True)
        n=np.bincount(np.searchsorted(people,src['person']))
        assert len(n)==len(people) and n.sum()==len(src['person'])
        boot=np.vstack([np.ones((1,len(n))),samples(len(n))])
        wtot=boot@n
        h=d['hit'];D=d['D'];y=d['y'];j=d['joint'];s=d['switch'];b=d['pair']
        assert np.array_equal(j[h],s[h])
        if target!='no_veto':assert np.array_equal(j[h],D[h])
        assert np.all(h<=d['possible'])
        var=dict(failed_declaration=h&(j!=D),eligible=np.ones(len(D)),records=h,veto=d['possible']&~h,target_change=d['changed'],label=y>=0,
                 miss=j!=D,switch_miss=s!=D,pair_miss=b!=D,match=(s!=D)*1.-(j!=D),
                 correct=j==y,truth=(j==y)*1.-(s==y),vs_pair=(j==y)*1.-(b==y),
                 vs_pair_match=(b!=D)*1.-(j!=D),supported=(d['support']&~h)*((s!=D)*1.-(j!=D)),
                 joint_only=(j==D)&(s!=D),switch_only=(j!=D)&(s==D))
        mat=np.column_stack(list(var.values()))
        def scenarios():
            for k in range(1,5):
                for code,mode in [('first_only','fixed'),('second_only','swapped')]:
                    w=np.array([float(v[code]) for v in link if int(v['deadline'])==k])
                    yield k,mode,np.broadcast_to(w,(len(D),10))
            for key,w in coeffs(d['age']):
                if key in ['first','final']:yield (1 if key=='first' else 4),'common',w
        for k,mode,w in scenarios():
            meta=dict(source=name,target=target,mode=mode,deadline=k)
            table=np.column_stack([np.bincount(idx,weights=w.mean(1)*v) for v in mat.T])
            perlink=w.T@mat/n.sum()
            rates=(boot@table)/wtot[:,None]
            assert np.allclose(perlink.mean(0),rates[0])
            stats=dict(zip(var,rates.T))
            assert np.allclose(stats['match'],stats['joint_only']-stats['switch_only'])
            row=dict(**meta,ticks=n.sum(),candidates=len(D),people=len(n),**{key:z[0] for key,z in stats.items()})
            for key in ['records','match','truth','vs_pair','vs_pair_match','veto','miss']:
                row[key+'_lo'],row[key+'_hi']=np.quantile(stats[key][1:],[.025,.975])
                row[key+'_wins']=int((table[:,list(var).index(key)]>1e-9).sum())
            out.append(row)
            for p,i,x in zip(people,n,table):units.append(dict(**meta,person=p,n=i,**dict(zip(var,x))))
            for i,x in enumerate(perlink,1):trials.append(dict(**meta,trial=i,**dict(zip(var,x))))
            if mode=='fixed' and k==1:
                print(name,target,*[f'{z}={row[z]:.5f}' for z in ['records','veto','match','match_lo','match_hi','truth','vs_pair','vs_pair_lo','vs_pair_hi','miss','switch_miss','pair_miss']])
                print('wins',row['match_wins'])
assert sum(int(r['windows']) for r in aud)==485760*6
for key,rows in [('summary',out),('people',units),('trials',trials),('audits',aud),('budgets',bounds)]:write(B/'reports'/f'{key}.csv',rows)
