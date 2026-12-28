"""All gate inputs read back from machine-precision CSVs. Positive contrast favors CSI."""
from seal import *
from records import read
from codec import P,SEED,NAMES,METHODS
from scipy.stats import norm
from collections import defaultdict
import numpy as np
import csv,pickle
EPS=1e-12
B=10000
def boot(x,seed=SEED):
    x=np.asarray(x,float)
    rng=np.random.default_rng(seed)
    n=len(x)
    out=[]
    for i in range(0,B,200):
        ids=rng.integers(n,size=(200,n))+np.arange(200)[:,None]*n
        counts=np.bincount(ids.ravel(),minlength=n*200).reshape(200,n)
        out.append(counts@x/n)
    return np.concatenate(out)
def csvfile(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def ratio(a,b):return 1-a/b if b>0 else None
def power(rows,name,sd,N,alt,cut=0,alpha=.05,equiv=False,design='unit',lower=True):
    if rows is None:return
    se=sd/np.sqrt(N)
    if equiv:
        prob=max(0,2*norm.cdf(.005/max(se,1e-20)-norm.isf(alpha))-1)
    else:
        bound=max(cut,norm.isf(alpha)*se if lower else 0)
        prob=norm.cdf((alt-bound)/max(se,1e-20))
    rows.append(dict(estimand=name,design=design,dev_sd=sd,N=N,alternative=alt,alpha=alpha,
                     required_point=cut,projected_power=prob,meets_80=bool(prob>=.8)))
def core(data,policy,powers):
    rows=[];states=[];capacity=[]
    vectors=[]
    for k in [128,512,2048,'full']:
        y,l,x,v=data[f'scores/{k}'].T
        for n in [3,5]:
            for code in NAMES if k==128 else ['rep']:
                a=data[f'exact/{k}/{code}/{n}']
                stats=a.mean(0)
                for i,method in enumerate(METHODS):
                    for p,(call,err,risk,immediate,miss) in zip(P,stats[i]):
                        states.append(dict(local=k,code=code,n=n,method=method,p=p,call=call,error=err,
                                           risk=risk,immediate=immediate,conditional_accuracy=ratio(miss,call)))
                if code=='rep':
                    capacity.append(dict(local=k,n=n,local_acc=np.mean((l>=0)==y),remote_acc=np.mean((x>=0)==y),
                          verifier_acc=np.mean(v==y),asymmetry=np.mean((x>=0)==y)-np.mean((l>=0)==y),
                          local_risk=stats[1,:,2].mean(),aware_risk=stats[2,:,2].mean(),
                          gain=(stats[1,:,2]-stats[2,:,2]).mean()))
                if k!=128:continue
                m=policy[k,code,n];peak=m['peak'];star=m['star']
                r=dict(code=code,n=n,c=m['c'],peak=P[peak],star=P[star] if star>=0 else None,
                       cal_immediate=m['cal'][1,star,3]-m['cal'][2,star,3] if star>=0 else None,
                       call_peak=stats[2,peak,0],left=stats[2,0,0],right=stats[2,-1,0])
                rows.append(r)
                cols=[a[:,2,peak,0]-a[:,2,end,0] for end in (0,-1)]
                for j in [0,1]:
                    cols.extend([a[:,j,star,u]-a[:,2,star,u] for u in [3,2]] if star>=0 else [np.zeros(len(a))]*2)
                vectors.extend(cols)
    X=np.stack(vectors,1); D=boot(X); alpha=.05/(2*len(rows))
    for i,r in enumerate(rows):
        id=f"{r['code']}/{r['n']}"
        g2=True; g3=r['star'] is not None
        for j,key in enumerate(['vs48','vs02','imm_binary','gain_binary','imm_cont','gain_cont']):
            col=6*i+j; x=X[:,col]; v=x.mean(); sd=x.std(ddof=1); d=D[:,col]
            if j>=2 and r['star'] is None:
                r[key]=r[key+'_lower']=r[key+'_upper']=None
                r[key+'_adjusted']=None
                continue
            r[key]=v
            if key.startswith('imm'):
                lo,hi=np.quantile(d,[.05,.95])
                # TOST via paired percentile interval and conservative multiplicity diagnostic.
                adj=np.quantile(d,[alpha,1-alpha])
                r[key+'_adjusted']=bool(adj[0]>-.005 and adj[1]<.005)
                g3 &= lo>-.005 and hi<.005
                power(powers,id+'/'+key,sd,5493,0,alpha=.05,equiv=True)
            else:
                lo=np.quantile(d,alpha);hi=None
                r[key+'_adjusted']=None
                if j<2:g2 &= v+EPS>=.1 and lo>0
                else:g3 &= v+EPS>=.01 and lo>0
                power(powers,id+'/'+key,sd,5493,.15 if j<2 else .015,.1 if j<2 else .01,alpha)
            r[key+'_lower']=lo;r[key+'_upper']=hi
        r['G2']=bool(g2);r['G3']=bool(g3)
    csvfile('core',rows);csvfile('capacity',capacity);csvfile('by_state',states)
    return rows,capacity

def blocks(data,powers):
    cells=[];direct=[];grid=[];primary=[];vectors=[]
    for key,z in data.items():
        if not key.startswith('block/'):continue
        _,traffic,n,L,reg,M,q,code,kind=key.split('/')
        call,err,risk,miss,mse,bias,nll=z.mean(0)
        cells.append(dict(traffic=traffic,n=n,L=L,regime=reg,pilots_saved_or_sent=M,matched=q,code=code,
                          kind=kind,call=call,err=err,risk=risk,verifier_cond=ratio(miss,call),
                          p_mse=mse,p_bias=bias,state_logloss=nll))
    for traffic in ['random','cluster']:
        for n in [3,5]:
            for L in [1,10,50,200]:
                for q in ([0,1] if traffic=='random' else [0]):
                    def get(code,kind='full',r='base',M=0):
                        return data[f'block/{traffic}/{n}/{L}/{r}/{M}/{q}/{code}/{kind}']
                    choices={(b,k):get(b,k) for b in NAMES for k in ['full','word','memory']+(['unanimous'] if b=='rep' else [])}
                    for code in NAMES+([] if q else ['bpsk','analog']):
                        aware=get(code,'aware');full=get(code)
                        comps=choices if code in NAMES else {(b,'full'):get(b) for b in ['bpsk','analog']}
                        best=min(comps,key=lambda k:comps[k][:,2].mean())
                        direct.append(dict(traffic=traffic,n=n,L=L,matched=q,code=code,aware=aware[:,2].mean(),
                            full=full[:,2].mean(),gain=(full[:,2]-aware[:,2]).mean(),mse=full[:,4].mean(),
                            best='/'.join(best),vs_best=(comps[best][:,2]-aware[:,2]).mean()))
                        if traffic=='random' and L==50 and code in NAMES:
                            for (b,k),z in choices.items():
                                if q:assert abs(aware[:,0]-z[:,0]).max()<EPS
                                primary.append(dict(gate='G4',n=n,matched=q,code=code,blind=b+'/'+k))
                                vectors.append(z[:,2]-aware[:,2])
                    for M in [8,16,32]:
                        saved={b+'/reallocated':get(b,'full','realloc',M) for b in NAMES}
                        allblind={**saved,**{'/'.join(k):x for k,x in choices.items()}}
                        for code in NAMES:
                            pilot=get(code,'full','pilot',M)
                            same=saved[code+'/reallocated']
                            best=min(allblind,key=lambda k:allblind[k][:,2].mean())
                            deduct=data.get(f'block/{traffic}/{n}/{L}/deduct/{M}/0/{code}/full')
                            grid.append(dict(traffic=traffic,n=n,L=L,M=M,matched=q,code=code,uses=n*L+M,
                                 pilot=pilot[:,2].mean(),realloc=same[:,2].mean(),
                                 benefit=(same[:,2]-pilot[:,2]).mean(),best=best,
                                 vs_best=(allblind[best][:,2]-pilot[:,2]).mean(),
                                 fixed_nL_gain=None if q or deduct is None else (get(code)[:,2]-deduct[:,2]).mean()))
                            if traffic=='random' and L==50 and M==16:
                                for k,z in allblind.items():
                                    if q:assert abs(pilot[:,0]-z[:,0]).max()<EPS
                                    primary.append(dict(gate='G5',n=n,matched=q,code=code,blind=k))
                                    vectors.append(z[:,2]-pilot[:,2])
    X=np.stack(vectors,1);D=boot(X)
    for j,r in enumerate(primary):
        alpha=.05/sum(s['gate']==r['gate'] for s in primary)
        r['gain']=X[:,j].mean();r['lower']=np.quantile(D[:,j],alpha)
        r['pass']=bool(r['gain']+EPS>=.005 and r['lower']>0)
        label='/'.join(map(str,list(r.values())[:5]))
        power(powers,label,X[:,j].std(ddof=1),5493//50,.01,.005,alpha,design='50-packet block')
    csvfile('blocks',cells);csvfile('boundary',direct);csvfile('pilot_grid',grid);csvfile('paired_csi',primary)
    return direct,grid,primary

def speech(data,speech_policy,powers):
    rows=[];gates=[]
    for n in [3,5]:
        part=[]
        for sp in speech_policy:
            a=data[f'exact/{sp}/rep/{n}'].mean(0)
            m=speech_policy[sp][n]; peak=m['peak']
            blind=data[f'speech/{sp}/{n}/full'].mean(0)
            paired=data[f'speech/{sp}/{n}/aware'].mean(0)
            y,_,_,v=data[f'speechscores/{sp}'].T
            r=dict(n=n,speaker=sp,c=m['c'],peak_p=P[peak],peak=a[2,peak,0],vs48=a[2,peak,0]-a[2,0,0],
                vs02=a[2,peak,0]-a[2,-1,0],local_binary=(a[0,:,2]-a[2,:,2]).mean(),
                local_cont=(a[1,:,2]-a[2,:,2]).mean(),aware=a[2,:,2].mean(),blind=blind[2],
                blind_gain=blind[2]-paired[2],aware_paired=paired[2],call=a[2,:,0].mean(),
                miss=a[2,:,4].mean(),verifier=np.mean(v==y),blind_call=blind[0],blind_miss=blind[3])
            part.append(r)
        avg={k:np.mean([r[k] for r in part]) for k in part[0] if k!='speaker'}
        avg.update(speaker='overall',peak_p=None)
        for row in part+[avg]:
            row['hump']=min(row['vs48'],row['vs02'])
            row['conditional_acc']=ratio(row['miss'],row['call'])
            row['conditional_blind']=ratio(row['blind_miss'],row['blind_call'])
            rows.append(row)
        gains=np.array([r['blind_gain'] for r in part])
        gates.append(bool(avg['hump']+EPS>=.1 and min(avg['local_binary'],avg['local_cont'],avg['blind_gain'])>0
                     and (gains>0).sum()>=np.ceil(.75*len(part)) and gains.min()>=-.005-EPS))
        for k in ['vs48','vs02','local_binary','local_cont','blind_gain','call','conditional_acc']:
            x=np.array([r[k] for r in part if r[k] is not None])
            if len(x)<2:continue
            hump=k in ('vs48','vs02')
            avg[k+'_lower']=np.quantile(boot(x),.05/14)
            if k not in ('call','conditional_acc'):
                power(powers,f'speech/{n}/{k}',x.std(ddof=1),2,.15 if hump else .01,.1 if hump else 0,.05/14,design='speaker (1000 utterances)')
            for r in part:r[k+'_lower']=None
        if powers is None:continue
        sd=gains.std(ddof=1)
        # Two out of two favorable is necessary to reach >=75% at confirmation.
        for key,th in [('favorable_fraction',0.),('none_loses',-.005)]:
            prob=norm.cdf((.01-th)/max(sd,1e-20))**2
            powers.append(dict(estimand=f'speech/{n}/{key}',design='two independent speakers (1000 utterances)',
                               dev_sd=sd,N=2,alternative=.01,alpha=0,required_point=th,projected_power=prob,meets_80=bool(prob>=.8)))
    csvfile('speech',rows)
    return rows,all(gates)
def oos_table(data,powers):
    rows=[]
    for n in [3,5]:
        for i,pi,tag in [(0,100/3100,'natural'),(1,.15,'operational'),(0,.15,'mismatch')]:
            a=data[f'oos/{n}/{i}'];y=a[:,0].astype(bool)
            def stat(z):return (1-pi)*z[~y].mean(0)+pi*z[y].mean(0)
            base=np.array([3,6,7,8]); names=['Bayes','always_ID','always_OOS','local']
            j=np.argmin(stat(a[:,base]))
            far=np.stack([a[:,5],np.ones(len(y)),np.zeros(len(y)),a[:,9]],1)
            cols=np.column_stack([a[:,1],a[:,base]-a[:,2,None],far-a[:,4,None]])
            d0=boot(cols[~y]);d1=boot(cols[y],SEED+1)
            mix=(1-pi)*d0+pi*d1
            gain=stat(cols[:,1:5])[j];call=stat(cols[:,0]);delta=cols[y,5+j].mean()
            alpha=.05/40
            # Simultaneous bands for all comparators protect post-evaluation minimum.
            low=np.quantile(mix[:,1+j],alpha)
            f_low=np.quantile(d1[:,5+j],alpha)
            rows.append(dict(n=n,scenario=tag,prior=pi,best=names[j],verify=call,
                call_lower=np.quantile(mix[:,0],alpha),call_upper=np.quantile(mix[:,0],1-alpha),
                risk=stat(a[:,2]),noverify=stat(a[:,base[j]]),gain=gain,gain_lower=low,
                far=a[y,4].mean(),far_base=far[y,j].mean(),far_reduction=delta,far_lower=f_low,
                passed=bool(0<call<1 and gain>0 and delta>=-EPS)))
            if tag=='mismatch':continue
            for k,x,alt in [('volume_lower',a[:,1],.1),('volume_upper',1-a[:,1],.1),
                            ('gain',cols[:,1+j],.005),('far',cols[:,5+j],.02)]:
                # Operational reweighting does not create extra OOS samples.
                prev=100/3100
                sd=np.sqrt((1-pi)**2*x[~y].var(ddof=1)/(1-prev)+pi**2*x[y].var(ddof=1)/prev)
                if k=='far':sd=x[y].std(ddof=1)/np.sqrt(prev)
                power(powers,f'oos/{tag}/{n}/{k}',sd,5493,alt,alpha=alpha,design='stratified (3.23% sampled OOS)')
    csvfile('oos',rows)
    return rows,all(r['passed'] for r in rows if r['scenario']!='mismatch')
def analyze(data,policy,speech_policy,integrity,theory,frozen_power=None):
    pw=[] if frozen_power is None else None
    rows,cap=core(data,policy,pw)
    boundary,grid,primary=blocks(data,pw)
    sp,g7=speech(data,speech_policy,pw)
    oo,g8=oos_table(data,pw)
    if frozen_power is not None:
        pw=list(csv.DictReader(open(frozen_power)))
        for r in pw:
            r['projected_power']=float(r['projected_power'])
            r['meets_80']=r['meets_80']=='True'
    csvfile('power',pw)
    def passed(k,names):
        if k in ('G2','G3'):return all(r[k] for r in rows if r['code'] in names)
        return all(r['pass'] for r in primary if r['code'] in names and r['gate']==k)
    gates=[integrity,theory,*(passed(k,['rep']) for k in ['G2','G3','G4','G5']),
           all(passed(k,NAMES[1:]) for k in ['G2','G3','G4']),g7,g8]
    A=all(gates[i] for i in [0,1,2,3,7,8]) and all(passed(k,NAMES[1:]) for k in ['G2','G3'])
    Bclaim=all(gates[i] for i in [0,1,4,5]) and passed('G4',NAMES[1:])
    return dict(gates={f'C1-G{i}':bool(x) for i,x in enumerate(gates)},hypotheses={'C1-A':A,'C1-B':Bclaim},
                power_min=min(r['projected_power'] for r in pw),below80=sum(not r['meets_80'] for r in pw),
                power_count=len(pw),core=rows,capacity=cap,speech=sp,oos=oo,
                boundary=boundary,pilots=grid,primary=primary,eligible=bool(all(gates) and all(r['meets_80'] for r in pw)))
if __name__=='__main__':
    install('analysis_access.json')
    data,err=read()
    print('record validation',len(data),err)
    policy=pickle.load(open('calibration.pkl','rb'))[0]
    speech_policy=pickle.load(open('speech_policy.pkl','rb'))
    from checks import check
    g0,g1=check(data,policy)
    result=analyze(data,policy,speech_policy,g0,g1)
    result.update(mode='dev',raw_mean_residual=err)
    write('summary.json',result)
    print(result['gates'])
