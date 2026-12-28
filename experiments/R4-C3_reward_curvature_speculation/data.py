from guard import *
import csv,random,math,ctypes as C,subprocess,hashlib
import numpy as np
cfg=json.loads(Path('protocol.json').read_text())
dl=json.loads(Path('deadlines.json').read_text())
priors=cfg['priors']
tasks=['sd','shuffle','arith']
policies=['Forecast-Blind-Stochastic','Forecast-Aware-Stochastic','Rolling-Horizon-Stochastic','Mixed-Tree-Plus-Repair','Early-Stop-Best-Preview','Clairvoyant-Oracle']
primary=['sla','exact','full','root']
def rows(f):
    with open(f) as s: return list(csv.DictReader(s))
def write(f,records):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
def save(f,d):
    Path(f+'.json').write_text(json.dumps(d,indent=2,default=lambda v:v.tolist(),allow_nan=False))
def read(f):
    return json.loads(Path(f+'.json').read_text())
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def timing(task):
    data=[r for r in rows('live_timing_episodes.csv') if r['task']==task]
    assert len(data)==1000
    for n,row in enumerate(data):
        assert (int(row['session']),int(row['episode']))==divmod(n,200)
        row['ops']=json.loads(row['steps'])
        row['b']=np.array([len(o[0]) for o in row['ops']])
        assert all(1<=k<=4 for k in row['b'])
        costs=np.array([sum(o[1:4]) for o in row['ops']],float)
        if int(row['repair_ns']):
            j=next(j for j,o in enumerate(row['ops']) if o[5]!=None)
            costs[j]-=int(row['repair_ns'])
        assert costs.min()>0
        row['c']=costs
    return data
def qtile(x):
    return np.percentile(x,[50,90,95,99])
def describe(data):
    dur=np.array([int(r['duration_ns']) for r in data])/1e6
    costs=np.concatenate([r['c'] for r in data])
    b=np.concatenate([r['b'] for r in data])
    med=np.array([np.median(costs[b==k]) for k in range(1,5)])
    x,y=np.array([(x,y) for r in data for x,y in zip(r['c'][:-1],r['c'][1:])]).T
    xn,yn=np.array([(x,y) for r in data for c in [r['c']/med[r['b']-1]] for x,y in zip(c[:-1],c[1:])]).T
    miss=np.array([int(r['miss']) for r in data])
    transitions={str(k):sum(any(a==k and b==1 for a,b in zip(r['b'],r['b'][1:])) for r in data) for k in (2,3,4)}
    return dict(n=len(data),duration_ms=qtile(dur),miss=miss.mean(),session_miss=miss.reshape(5,-1).mean(1),
        session_ms=np.percentile(dur.reshape(5,-1),[50,90,95,99],axis=1).T,
        med_ms=med/1e6,ratios=med/med[0],lag1=np.corrcoef(x,y)[0,1],lag1_norm=np.corrcoef(xn,yn)[0,1],
        transitions=transitions,repairs=sum(int(r['repair_ns'])>0 for r in data),
        components_ns={k:qtile([int(r[k]) for r in data if int(r[k])]) for k in ('forecast_ns','setup_ns','decode_ns','repair_ns')},
        dispatch_ns=qtile([o[1] for r in data for o in r['ops']]),steps=len(costs),
        no_packet=sum(r['selected']=='' for r in data))
def load_sd():
    assert json.loads((R2/'gpu_latency_profile.json').read_text())['seeds']==list(range(48))
    table={}
    for r in rows(R2/'fidelity_cache.csv'):
        i=int(r['episode'])
        assert i in range(48)
        cell=table.setdefault(r['endpoint'],np.full((48,4),np.nan))
        a=int(r['action'])
        assert math.isnan(cell[i,a])
        cell[i,a]=float(r['F_dino'])
    labels=['empty']+['true_'+str(k) for k in range(1,9)]+[k for k in table if k.startswith(('switch','edit'))]
    assert len(labels)<80
    info=[]
    for k in labels:
        if k.startswith('true') or k=='empty':info.append((0,0,0))
        else:
            typ,d,*rest=k.split('_')
            info.append((int(d),int(rest[-1]),int(typ=='edit')))
    x=np.stack([np.zeros((48,4))]+[table[k] for k in labels[1:]],axis=-1)
    assert np.isfinite(x[:,:,:9]).all() and np.isfinite(x[:,1:,9:]).all()
    # Source-zero archive has no repair-to-zero observations. Use the
    # same per-seed exchangeable wrong-prompt response for all destinations.
    x[:,:,9:]=x[:,1:,9:].mean(1,keepdims=True)
    return x,labels,info
def utility(task):
    if task=='sd':
        x,labels,info=load_sd()
        metrics=['sla','exact']+['g'+str(g) for g in cfg['powers']]
    else:
        N=7 if task=='shuffle' else 8
        labels=list(range(N+1))
        info=[(0,0,0)]*(N+1)
        metrics=['full','query'] if N==7 else ['root']
        raw=[r for r in rows('verified_prefixes.csv') if r['id'].startswith('bbh_'+('shuff' if N==7 else 'arith'))]
        assert len(raw)==150*(N+1)
    n=48 if task=='sd' else 150
    for metric in metrics:
        for fold in range(4):
            train=np.arange(n)%4!=fold
            tau=None
            if task=='sd':
                if metric=='sla':
                    tau=np.quantile(x[train,:,7],.9)
                    y=1/(1+np.exp(-40*(x-tau)))
                    y[:,:,0]=0
                elif metric=='exact':
                    y=np.zeros_like(x)
                    y[:,:,8]=1
                else: y=x**float(metric[1:])
                means=y[train].mean(0)
                truth=y
            else:
                y=np.array([int(r['query' if metric=='query' else 'full']) for r in raw]).reshape(n,N+1)
                means=np.tile(y[train].mean(0),(4,1))
                truth=np.stack([np.roll(y,-37*a,axis=0) for a in range(4)],1)
            yield metric,fold,labels,info,means,truth,tau
