import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import linprog
import scipy
import sklearn
import pandas
from threadpoolctl import threadpool_limits
from source import sources,books,N,C,SEED,ROOT,LEVEL
from methods import Block,HARD,MAX,DP,ORIG,AI,FIX,FREE,ADAPT
from theory import theory
from wire import COUNT,check_crc,pack,unpack,shortest,unzip

OUT = ROOT/'results'
POST = 'Fixed_Hull_Eval'
SHUFFLE = 'Shuffled_State_Prediction'
CASE = [(str(e),e) for e in C['e']]+[('energy_top10',.1),(SHUFFLE,.1)]
PRIMARY = '0.1'
METRICS = ['D_sum','favored_mse','kw_nmse','kw_nmse_given_past']


def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Physical:
    def __init__(self,info):
        a = np.zeros(673)
        a[0] = 1
        a[C['lags']] = -np.array(info['ols'])
        impulse = lfilter([1],a,np.eye(1,N).ravel())
        self.response = np.fft.rfft(impulse,2*N)
        self.reps = np.array(info['centroids'])
        self.scales = np.array(info['scale_book'])

    def header(self,block):
        stats = np.stack([block[4],block[3]],axis=1)
        d = ((np.log(stats[:,None,:])-np.log(self.scales))**2).sum(2)
        a,b = d.argmin(1)
        return int(256*a+b)

    def measure(self,block,meta,result):
        d,f,rec = result
        if block is None:
            return np.column_stack([d,f,d*0,d*0])
        _,y,err,sd,_,_ = block
        # Decoder with only the 16 scale bits and a zero normalized initial state.
        loc,scale = self.scales[[meta>>8,meta&255]].T
        pred = np.interp(rec,LEVEL,self.reps)
        z = np.fft.irfft(np.fft.rfft(pred,2*N)*self.response)[...,:N]
        yy = z*scale[:,None]+loc[:,None]
        power = np.sum(y*y)
        assert power>0
        nmse = np.sum((yy-y)**2,(1,2))/power
        conditional = np.sum(((pred-err)*sd[:,None])**2,(1,2))/power
        return np.column_stack([d,f,nmse,conditional])


def hull(names,state):
    # Exact LP over the convex hull of (D|A,D|B). All points cost 800 B.
    v = state.mean(0)
    def solve(w):
        res = linprog(v@np.array([w,1-w]),A_eq=np.ones((1,len(v))),b_eq=[1.],
                      bounds=(0,None),method='highs')
        assert res.success and abs(res.fun-(v@[w,1-w]).min())<1e-7
        return res.x
    weights = solve(.5)
    # Full lower envelope via supporting lines between the two extremizers.
    pts = {}
    def point(w):
        i = solve(w).argmax()
        pts[names[i]] = v[i].tolist()
        return i
    def explore(i,j):
        delta = v[i]-v[j]
        if i==j or np.prod(delta)>=0:
            return
        w = delta[1]/(delta[1]-delta[0])
        k = point(w)
        if (v[i]-v[k])@[w,1-w]>1e-8:
            explore(i,k)
            explore(k,j)
    explore(point(1),point(0))
    return weights,dict(weights={k:t for k,t in zip(names,weights) if t>1e-10},
                        envelope=pts,objective=weights@v.mean(1),
                        conditional=dict(zip(names,v.tolist())))


def calibrate(cal,bk,phy):
    scores,risks = [],[]
    mult = C['cal_risk_multipliers']
    for b in cal:
        block = Block(b[0],bk,phy.header(b))
        methods = dict(block.fixed())
        scores.append([r[0] for r in methods.values()])
        risks.append([sum(block.adaptive(AI,h,.1,m)[0]@([.9,.1] if h==0 else [.1,.9])
                          for h in (0,1))/2 for m in mult])
    names = list(methods)
    w,report = hull(names,np.array(scores))
    risk = np.mean(risks,axis=0)
    report.update(calibration_grid=dict(zip(map(str,mult),risk)),mult=mult[risk.argmin()])
    return names,w,report


def weights(n,energy):
    # Exactly integrate the two true states and BSC forecasts for each source.
    eye = np.eye(2)
    order = np.argsort(-energy,kind='stable')
    hot = np.zeros(n)
    hot[order[:n//10]]=1
    assert n%10==0
    out = {}
    for label,e in CASE:
        if label==SHUFFLE:
            # Original 10 copies per true state, randomly permute all 20 forecasts.
            rng = np.random.default_rng(SEED+17)
            v = np.array([rng.permutation([0]*9+[1]+[1]*9+[0]) for _ in range(n)])
            assert (v.sum(1)==10).all()
            p = v[:,:10].mean(1)
        elif label=='energy_top10':
            p = hot
        else:
            p = np.full(n,e)
        out[label] = ((1-p[:,None,None])*eye+p[:,None,None]*(1-eye))/2
    return out


def mutual(x):
    ab = np.bincount((x[:,0]*4+x[:,1]).ravel(),minlength=16).reshape(4,4)
    p = ab/ab.sum()
    q = np.outer(p.sum(1),p.sum(0))
    return (p[p>0]*np.log2(p[p>0]/q[p>0])).sum()


def compression(audits):
    def table(x,n):
        best = x.min(1)+1
        return dict(bytes=dict(zip(['bitpack','rle','zlib','zstd'],x.mean(0))),
                    flagged_mean=best.mean(),flagged_bits_per_symbol=best.mean()*8/n,
                    flagged_ratio=best.mean()/(n/4))
    joint = np.array([a['sizes'] for a in audits])
    single = np.array([a['single'] for a in audits]).reshape(-1,4)
    return dict(joint=table(joint,2*N),single=table(single,N),
                fits_common=int((joint.min(1)+1<=448).sum()),
                flags=np.bincount([a['flag'] for a in audits],minlength=4).tolist())


def summarize(data,names,wcal,mult,bk,phy,track,ids,sweep,pairs,scales):
    synth = track=='iid'
    x = np.array(data) if synth else np.stack([b[0] for b in data])
    n = len(x)
    energy = LEVEL[x].var(2).sum(1)
    probs = weights(n,energy)
    frows,shared,audits = [],[],[]
    curves = {label:{m:[] for m in ADAPT} for label,e in CASE}
    for i,src in enumerate(x):
        b = None if synth else data[i]
        scale = 0 if synth else phy.header(b)
        block = Block(src,bk,scale)
        if not synth:
            scales.append(dict(track=track,pair=ids[i//8],window=i%8,idx_a=b[5][0],idx_b=b[5][1],
                               mean_a=b[4][0],mean_b=b[4][1],sd_a=b[3][0],sd_b=b[3][1],
                               code_a=scale>>8,code_b=scale&255,energy=energy[i],
                               hot=int(probs['energy_top10'][i,0,1]*2),
                               shuffle_error=probs[SHUFFLE][i,0,1]*2))
        memo = {}
        def measure(res):
            key = id(res[2])
            if key not in memo:
                memo[key] = (res,phy.measure(b,scale,res))
            return memo[key][1]
        fixed = dict(block.fixed())
        assert names==list(fixed)
        frows.append([measure(v) for v in fixed.values()])
        shared.append(measure(block.shared()).mean(0))
        audits.append(block.audit)
        for label,e in CASE:
            for m in ADAPT:
                z = np.array([measure(block.adaptive(m,h,e,mult)) for h in (0,1)])
                curves[label][m].append(np.einsum('hs,hsk->k',probs[label][i],z))
        if (i+1)%100==0:
            print(track,i+1,flush=True)
    frows = np.array(frows)
    wpost,hreport = hull(names,frows[:,:,:,0])
    fixed = frows.mean(2)
    rows = {}
    metrics = METRICS[:2] if synth else METRICS
    for label,e in CASE:
        arrays = {m:np.array(v) for m,v in curves[label].items()}
        arrays.update({FIX:np.einsum('ijk,j->ik',fixed,wcal),
                       POST:np.einsum('ijk,j->ik',fixed,wpost),FREE:np.array(shared)})
        assert not arrays[FREE][:,:2].any()
        for m,v in arrays.items():
            avg = v.mean(0)
            sweep.append(dict(track=track,condition=label,e=e,actual_e=2*probs[label][:,0,1].mean(),
                              method=m,**{k:(avg[j] if k in metrics else '') for j,k in enumerate(METRICS)},
                              gain_vs_cal=arrays[FIX][:,0].mean()-avg[0],
                              gain_vs_post=arrays[POST][:,0].mean()-avg[0]))
            if not synth:
                for pid,group in zip(ids,v.reshape(-1,8,4)):
                    pairs.append(dict(track=track,pair=pid,condition=label,method=m,
                                      **dict(zip(metrics,group.mean(0)))))
        rows[label] = arrays
    primary = rows[PRIMARY]
    summary = dict(blocks=n,pooled_MI_bits=mutual(x),compression=compression(audits),
                   eval_lp=hreport,shuffle_e=2*probs[SHUFFLE][:,0,1].mean(),
                   primary={m:dict(zip(metrics,v.mean(0))) for m,v in primary.items()},
                   shuffled={m:v[:,0].mean() for m,v in rows[SHUFFLE].items()},
                   fixed_means={m:dict(zip(metrics,v.mean(0))) for m,v in zip(names,fixed.transpose(1,0,2))})
    if synth:
        slope = rows['0.5'][HARD][:,0].mean()*2
        for label,e in CASE[:-2]:
            assert abs(rows[label][HARD][:,0].mean()-e*slope)<1e-12
        summary.update(empirical_slope=slope)
    else:
        summary.update(statistics=inference(fixed[:,:,0],primary,rows[SHUFFLE]))
    return summary


def inference(fixed,primary,shuffled):
    G = len(fixed)//8
    assert G==50
    rng = np.random.default_rng(SEED)
    idx = rng.integers(G,size=(C['bootstrap'],G))
    keys = [AI,FIX,HARD,MAX,DP,ORIG,POST]
    arr = np.column_stack([primary[k][:,0] for k in keys]+[fixed]).reshape(G,8,-1).mean(1)
    boot = np.array([np.bincount(row,minlength=G) for row in idx])@arr/G
    samples = np.vstack([arr.mean(0),boot,(arr.sum(0)-arr)/(G-1)])
    ai,cal,hard,mx,dp,orig,post = samples[:,:7].T
    oracle = samples[:,7:].min(1)
    assert abs(oracle[0]-post[0])<1e-8
    def stats(d):
        vals = np.sort(d[1:20001])
        return dict(delta=d[0],LCB_99375=vals[124],LCB_95=vals[999],LOO_min=d[20001:].min())
    best = np.minimum.reduce([hard,mx,dp])
    both = np.minimum(best,orig)
    reports = {k:stats(v-ai) for k,v in zip(keys[1:],samples[:,1:7].T)}
    reports.update(refit_hull=stats(oracle-ai),classical_min=stats(best-ai),
                   including_original=stats(both-ai),original_min=stats(np.minimum.reduce([hard,mx,orig])-ai),
                   state_classical=stats(oracle-best))
    t1,t2,fraction = C['thresholds']
    def passed(test,t):
        return bool(reports[test]['delta']>=t and reports[test]['LCB_99375']>0)
    shuf = shuffled[AI][:,0].mean()
    lost = {k:1-(primary[k][:,0].mean()-shuf)/reports[k]['delta']
            if reports[k]['delta']>0 else 0 for k in [FIX,POST]}
    shared_zero = bool(np.all(primary[FREE][:,0]==0))
    g1 = shared_zero and passed(FIX,t1) and passed('refit_hull',t1) and min(lost.values())>=fraction
    g2 = passed('classical_min',t2)
    return dict(comparisons=reports,shuffle_gain_lost=lost,free_zero=shared_zero,
                gate1=bool(g1),gate2=g2,gate2_original=passed('original_min',t2),
                gate2_all=passed('including_original',t2))


def clean(o):
    if isinstance(o,np.generic):
        return o.item()
    raise TypeError(str(type(o)))


def run(local):
    assert sys.flags.dont_write_bytecode and os.environ.get('PYTHONDONTWRITEBYTECODE')=='1'
    assert __debug__
    check_crc()
    for raw in (bytes(768),bytes(range(256))*3):
        data,_ = shortest(raw)
        assert unzip(data[0],data[1:],len(raw))==raw
    th = theory()
    t,info,cal,tracks,ids = sources(local)
    assert info['symbol_mean']==0
    print('train',t.shape,flush=True)
    bk = books(t)
    phy = Physical(info)
    names,w,report = calibrate(cal,bk,phy)
    print('cal',report['weights'],report['mult'],flush=True)
    res = dict(experiment='R009-EXP2',split='dev_only',source=info,theory=th,cal=report,
               design=C,versions=dict(python=sys.version.split()[0],numpy=np.__version__,
                                      sklearn=sklearn.__version__,scipy=scipy.__version__,pandas=pandas.__version__))
    sweep,pairs,scales = [],[],[]
    iid = np.random.default_rng(SEED).integers(0,4,(C['synthetic_blocks'],2,N),dtype='u1')
    for label,data in zip(['iid','offset','sync'],[iid]+tracks):
        res[label] = summarize(data,names,w,report['mult'],bk,phy,label,ids,sweep,pairs,scales)
    assert res['iid']['primary'][HARD]['D_sum']<th['h2']['lower']
    stat = res['offset']['statistics']
    res['verdict'] = ('both_pass' if stat['gate2'] else 'classical_state_only') if stat['gate1'] else 'gate1_failed'
    res['holdout_accessed'] = False
    res['wire'] = dict(COUNT)
    assert COUNT['private']==2*COUNT['common']
    assert COUNT['crc_checked']==2*COUNT['common']+COUNT['private']+2*(len(iid)+800)
    res['sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                     sorted((ROOT/'scripts').glob('*.py'))+[ROOT/'configs/design.json']}
    write_csv('per_pair_metrics.csv',pairs)
    write_csv('misprediction_sweep.csv',sweep)
    write_csv('block_scales.csv',scales)
    (OUT/'dev_summary.json').write_text(json.dumps(res,indent=2,default=clean,allow_nan=False)+'\n')
    print(res['verdict'],stat,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir',required=True,type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().local_dir)
