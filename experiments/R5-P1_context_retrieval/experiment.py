import json
import csv
import time
import itertools
from pathlib import Path
import numpy as np
import analytical
import data
import coding as c

SPEC=json.loads(Path('protocol.json').read_text())
R=SPEC['r']
SOURCES=["run.py","experiment.py","analytical.py","coding.py","data.py","extend.py"]
BLIND='Blind-Universal-Syndrome-Joint'


def sanity_check(load):
    info=dict(analytical=analytical.verify())
    for b in range(9):
        sy,dec=c.code(b,'par')
        assert np.array_equal(sy[dec],np.arange(2**b))
        assert np.all(sy[np.bitwise_xor.outer(c.BYTE,c.BYTE)]==np.bitwise_xor.outer(sy,sy))
        assert np.all(c.POP[dec[sy]]<=c.POP)
    for r in R:
        assert np.isclose(c.law(r).sum(),1)
    # Small packing check against full enumeration, with repeated atoms.
    src=c.BITS[[0,0,1,138]]
    prob=.8*(.3**c.POP)*(.7**(8-c.POP))
    np.add.at(prob,[0,0,1,138],.05)
    assert np.isclose(c.mixture_mass(src,.3,5,.2),np.sort(prob)[-32:].sum())
    for key in ('levir','oscd'):
        table,sha=load(key)
        rows,levels,meta=data.extract(table,key,SPEC,True)
        info[key]=dict(sha256=sha,rows=len(table),sample=meta)
        for n,units in levels.items():
            x,y,z=map(np.stack,zip(*units))
            d=x^y
            assert x.shape==(len(rows),4,n)
            assert np.allclose(z.sum((1,2))/meta['tile_side']**2,[row[-1] for row in rows])
            for state in (None,0,1):
                assert np.array_equal(c.with_metadata(x,y,state),d[:,c.PAIRS])
            for kind,idx in [('Row',[0,1]),('Col',[2,3])]:
                clean,noisy=c.adaptive(x,y,kind,2*n)
                assert c.exact(clean,d)[:,idx].all()
                assert np.array_equal(noisy[:,idx[0]]^y[:,c.PAIRS[idx[0]]],x[:,c.PAIRS[idx[1]]])
            for kind,b in [('Overlap',2*n),('Row',2*n-1),('Col',7*n//4)]:
                assert c.adaptive(x,y,kind,b)[0].shape==(len(x),4,2,n)
            pred,score,injective,_=c.blind(x,y,d,('cross',0))
            assert np.array_equal(score,c.exact(pred,d).mean(0))
            alt=c.blind(x,y,d,("cross",0),True)[0]
            assert np.array_equal(alt,pred)
            for r in R:
                assert np.all(c.bound(c.converse(d,y,y,.05)[0],r)<=1.)
    boot=Bootstrap(np.repeat(np.arange(4),4),'levir')
    flag=np.tile([0,1],8).astype(bool)
    assert boot.stratify(flag.astype(float),flag)['block_interaction_lo']==100.
    test=[{}]
    boot.compare(test,[np.ones(len(flag))])
    assert test[0]['crop_lo']==test[0]['block_hi']==100.
    info.update(status='PASS',mode='dev',checks=['GF(2) linearity and minimum weight cosets',
                'analytical enumeration','exact mixture packing','channel marginals',
                'real dev samples','mask area','flip semantics','blind training MAP'])
    return info


def run(sanity,load,save,digest):
    if sanity:
        save('sanity_check.json',dict(sanity_check(load),protocol=digest('protocol.json'),source={s:digest(s) for s in SOURCES}))
        print('sanity PASS')
        return
    receipt=json.loads(Path('sanity_check.json').read_text())
    assert receipt['status']=='PASS' and receipt['protocol']==digest('protocol.json')
    assert receipt["source"]=={s:digest(s) for s in SOURCES}
    full(receipt,load,save,digest)


def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Bootstrap:
    """Paired ratios of sums, including variable cluster sizes and strata."""
    def __init__(self,groups,key):
        self.draws={}
        self.groups=groups
        self.key=key
        rs=np.random.default_rng(SPEC['seed'])
        for name,idx in ([('crop',np.arange(len(groups))),('block',groups)]
                         if key=='levir' else [('city',groups)]):
            k=idx.max()+1
            w=rs.multinomial(k,np.ones(k)/k,size=SPEC['bootstraps']).astype(float)
            assert w.shape==(10000,k) and np.all(w.sum(1)==k)
            self.draws[name]=(w,idx)

    @staticmethod
    def aggregate(v,idx):
        out=np.zeros((idx.max()+1,v.shape[1]))
        np.add.at(out,idx,v)
        return out

    def compare(self,rows,delta):
        values=np.column_stack(delta)
        for name,(weights,idx) in self.draws.items():
            means=(weights@self.aggregate(values,idx))/(weights@np.bincount(idx))[:,None]
            ci=np.percentile(means,[2.5,97.5],axis=0)*100
            for row,(lo,hi) in zip(rows,ci.T):
                row[name+'_lo']=lo
                row[name+'_hi']=hi
        for row in rows:
            for unit in ('crop','block','city'):
                for suffix in ('lo','hi'):
                    row.setdefault(unit+'_'+suffix,'')

    def stratify(self,delta,high):
        low=~high
        def gap(a,b):
            return 100*(a-b)
        result=dict(interaction_pp=gap(delta[high].mean(),delta[low].mean()))
        for name,(weights,idx) in self.draws.items():
            sums=weights@self.aggregate(np.column_stack([delta*high,high,delta*low,low]),idx)
            keep=(sums[:,1]>0)&(sums[:,3]>0)
            a,b,c0,d=sums[keep].T
            for metric,v in [('high',100*a/b),('low',100*c0/d),('interaction',gap(a/b,c0/d))]:
                lo,hi=np.percentile(v,[2.5,97.5])
                result[name+'_'+metric+'_lo']=lo
                result[name+'_'+metric+'_hi']=hi
            result[name+'_valid']=keep.sum()
        for unit in ('crop','block','city'):
            for metric in ('high','low','interaction'):
                for side in ('lo','hi'):
                    result.setdefault('_'.join([unit,metric,side]),'')
            result.setdefault(unit+'_valid','')
        return result


def scores(pred,d,z,area):
    truth=z[:,c.PAIRS]
    tp=(truth*pred).sum((2,3))
    fp=area*pred.sum((2,3)).astype(np.int64)-tp
    fn=truth.sum((2,3))-tp
    return np.stack([c.exact(pred,d),tp,fp,fn],2).astype(float)


def metrics(a):
    success,tp,fp,fn=a.mean(0)
    return dict(success=success,tp=tp,fp=fp,fn=fn,F1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.,
                IoU=tp/(tp+fp+fn) if tp+fp+fn else 0.)


def write_scores(records,name,v):
    success=(v[:,:,0].astype(int)@(1<<np.arange(4)))
    for row,s,t in zip(records,success,v[:,:,1:3].astype(int)):
        row[name+'_exact']=int(s)
        row[name+'_tp_fp']=' '.join(map(str,t.ravel().tolist()))


def correlation(x,y):
    if min(x.std(),y.std())==0:
        return None
    return np.corrcoef(x,y)[0,1]


def evaluate(key,rows,units,n,meta,shuffled,boot,allout):
    groups=boot.groups
    folds=5 if key=='levir' else 7
    fold=groups%folds
    x,y,z=map(np.stack,zip(*units))
    spatial='shuffled' if shuffled else 'preserved'
    header=dict(dataset=key,n=n,spatial=spatial)
    perm=np.tile(np.arange(4),(len(rows),1))
    if shuffled:
        perm=np.random.default_rng(SPEC['seed']+13).permuted(perm,axis=1)
        x,y,z=[a[np.arange(len(rows))[:,None],perm] for a in (x,y,z)]
    d=x^y
    density=np.array([row[-1] for row in rows])
    area=meta['tile_side']**2//(4*n)
    assert np.allclose(density,z.sum((1,2))/(4*n*area))
    history=data.rough(x)
    lengths=np.empty((len(rows),4))
    high={k:np.empty(len(rows),bool) for k in ('historical','length','mask')}
    masses=np.empty((len(rows),7))
    params=np.empty((len(rows),3))
    blind={}
    for f in range(folds):
        test=fold==f
        tr=~test
        assert set(groups[tr]).isdisjoint(groups[test]) and test.any()
        lens=data.lengths(d,y,tr)
        lengths[test]=lens[test]
        cut={}
        for field,v in zip(high,[history,lens.mean(1),density]):
            cut[field]=np.median(v[tr])
            high[field][test]=v[test]>cut[field]
        allout['folds'].append(dict(**header,fold=f,train=tr.sum(),eval=test.sum(),
                                  eval_groups=' '.join(map(str,np.unique(groups[test]))),**cut))
        masses[test],params[test]=c.converse(d[tr],y[tr],y[test],SPEC['mixture_empirical_mass'])
        dec,logs=c.search(x,y,groups,tr,test,R)
        for record in logs:
            allout['codes'].append(dict(**header,fold=f,**record))
        for idx,pred in dec.items():
            if idx not in blind:
                blind[idx]=np.empty((len(rows),4,4))
            blind[idx][test]=scores(pred,d[test],z[test],area)
    adaptive={}
    for kind in ('Row','Col','Overlap'):
        budgets={'raw':2*n,'compressed':7*n//4,'reverse2':2*n-1} if kind!='Overlap' else {'3Region':2*n}
        for typ,b in budgets.items():
            clean,flipped=c.adaptive(x,y,kind,b)
            name='Adaptive-1bit-'+(kind+'-'+typ if kind!='Overlap' else '3Region-Overlap')
            adaptive[name]=(scores(clean,d,z,area),scores(flipped,d,z,area))
    shared=c.with_metadata(x,y)
    reference={"Missing":scores(np.zeros_like(shared),d,z,area),
               "Shared-ACK":scores(shared,d,z,area)}
    # The extra bit can be ignored. Exercise both actual crossover outcomes.
    ack_states=[c.with_metadata(x,y,bit) for bit in (0,1)]
    assert all(np.array_equal(v,shared) for v in ack_states)
    adaptive["Shared-ACK-plus-bit"]=tuple(scores(v,d,z,area) for v in ack_states)
    info=dict(**header,units=len(rows),groups=len(np.unique(groups)),difference=d.mean(),
              length=lengths.mean(),mask=density.mean(),corr_change_mask=correlation(d.mean((1,2)),density),
              corr_length_mask=correlation(lengths.mean(1),density),
              corr_historical_length=correlation(history,lengths.mean(1)),
              horizontal_D_agreement=1-(d[:,[0,2]]^d[:,[1,3]]).mean(),
              vertical_D_agreement=1-(d[:,[0,1]]^d[:,[2,3]]).mean())
    allout['descriptors'].append(info)
    raw=[]
    for i,(source,g,parent,top,left,density_i) in enumerate(rows):
        entry=dict(**header,unit=i,source=source,group=g,parent=parent,top=top,left=left,fold=fold[i],
                   permutation=''.join(map(str,perm[i])),mask=density_i,history=history[i],
                   difference=d[i].mean(),length=lengths[i].mean(),
                   fitted_y_cut=params[i,0],fitted_p=params[i,1],fitted_count=params[i,2],
                   **{'high_'+k:int(v[i]) for k,v in high.items()})
        for name,v in [('X',x),('Y',y),('D',d)]:
            entry[name]=c.pack(v[i]).tobytes().hex()
        for j in range(4):
            entry['length_Q'+str(j+1)]=lengths[i,j]
            entry['pixels_Q'+str(j+1)]=z[i,j].sum()
        for label,p in zip(['01','02','03','12','13','23','all'],masses[i]):
            entry['packing_'+label]=p
        raw.append(entry)
    for (r,name),v in blind.items():
        write_scores(raw,name+'_'+str(r),v)
    for name,(ok,bad) in adaptive.items():
        write_scores(raw,name+'_clean',ok)
        write_scores(raw,name+'_flip',bad)
    for name,v in reference.items():
        write_scores(raw,name,v)
    allout[key].extend(raw)
    summary=[]
    deltas=[]
    for r in R:
        w=c.law(r)
        def avg(v):
            return np.einsum('ijk,j->ik',v,w)
        base=avg(blind[r,BLIND])[:,0]
        upper=c.bound(masses,r)
        def add(name,flip,a,comparison=BLIND,ref=base):
            delta=a[:,0]-ref
            summary.append(dict(**header,r=r,method=name,flip=flip,vs=comparison,**metrics(a),
                                gap_pp=100*delta.mean(),fitted_blind_upper=upper.mean(),
                                empirical_blind_upper=1.,city_balanced_gap_pp=(
                                    100*np.mean(np.bincount(groups,weights=delta)/np.bincount(groups))
                                    if key=='oscd' else '')))
            deltas.append(delta)
        for (rr,name),v in blind.items():
            if r==rr:
                add(name,0,avg(v))
        for name,v in reference.items():
            add(name,0,avg(v))
        for flip in (0.,.03):
            a={k:avg((1-flip)*ok+flip*bad) for k,(ok,bad) in adaptive.items()}
            for name,score in a.items():
                add(name,flip,score)
            winner,other=(('Row','Col') if r>=.5 else ('Col','Row'))
            primary='Adaptive-1bit-'+winner+'-raw'
            wrong='Adaptive-1bit-'+other+'-raw'
            preferred=a[primary]
            for opponent,reference_score in [(wrong,a[wrong][:,0]),('Fitted-converse',upper),
                                             ('Blind-Train-Opt',avg(blind[r,'Blind-Train-Opt'])[:,0])]:
                add(primary,flip,preferred,opponent,reference_score)
            if r in (.9,.1):
                for (rr,opponent),candidate in blind.items():
                    if rr==r and opponent not in (BLIND,'Blind-Train-Opt'):
                        add(primary,flip,preferred,opponent,avg(candidate)[:,0])
                delta=preferred[:,0]-base
                for label,flag in high.items():
                    row=dict(**header,r=r,method=primary,flip=flip,stratum=label)
                    for title,sel in [('low',~flag),('high',flag)]:
                        row.update({title+'_'+k:v for k,v in
                                   dict(count=sel.sum(),clusters=len(np.unique(groups[sel])),
                                        length=lengths[sel].mean(),difference=d[sel].mean(),
                                        adaptive=preferred[sel,0].mean(),blind=base[sel].mean(),
                                        gap_pp=delta[sel].mean()*100).items()})
                    row.update(boot.stratify(delta,flag))
                    allout['complexity_strat'].append(row)
    boot.compare(summary,deltas)
    allout['geometry_sweep'].extend(summary)
    print(key,n,spatial,'bpp',round(lengths.mean(),5),flush=True)


def full(receipt,load,save,digest):
    start=time.monotonic()
    curves=list(analytical.curves())
    write_csv('analytical_table.csv',[row for row in curves if row['n']==64])
    write_csv('finite_curves.csv',curves)
    allout={k:[] for k in ['levir','oscd','descriptors','folds','codes','geometry_sweep','complexity_strat']}
    metadata={}
    for key in ('levir','oscd'):
        table,sha=load(key)
        assert sha==receipt[key]['sha256']
        rows,levels,meta=data.extract(table,key,SPEC,False)
        metadata[key]=meta
        groups=np.array([row[1] for row in rows])
        assert len(np.unique(groups))==(64 if key=='levir' else 14)
        boot=Bootstrap(groups,key)
        for n in SPEC['n']:
            for shuffled in (False,True):
                evaluate(key,rows,levels[n],n,meta,shuffled,boot,allout)
        write_csv(key+'_per_unit.csv',allout.pop(key))
    for key,out in allout.items():
        write_csv(key+'.csv',out)
    save('run_metadata.json',dict(geometry=metadata,compute_seconds=time.monotonic()-start))
