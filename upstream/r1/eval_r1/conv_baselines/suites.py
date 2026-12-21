"""Canonical trial IDs. Overlapping suite points use the same job."""
from std_arms_r1 import ARMS, ds, phy, CODEC
import os, json, hashlib
from pathlib import Path
from collections import defaultdict
BASE=Path(os.environ['CONV'])
JOBS=BASE/'jobs'
STAGE=BASE/'stage'
VVC=ARMS[-1]
FADE='TDLA_30kmh_8dB'
BLOCK='StochBlockage_10dB'
def key(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:24]
def matrix():
    jobs={}
    groups=defaultdict(list)
    def add(suite,a,regime,seeds,n_re=1024,split='xiph120',**changes):
        point=dict(arm=a,regime=regime,split=split,n_re=n_re,nr_rx=4,rx_csi='pilot_lmmse',
                   K1_delay=1,eps_n2a=0.,eps_a2n=0.)
        point.update(changes)
        for name in ds.names(split):
            for seed_idx in range(seeds):
                job=dict(point,name=name,seed_idx=seed_idx)
                k=key(job)
                jobs[k]=job
                groups[(suite,tuple(point.items()))].append(k)
    for a in ARMS:
        for r in phy.AWGN: add('C1',a,r,1 if a==VVC else 3)
        for r in phy.REGIMES[6:]: add('C1',a,r,3 if a==VVC else 5)
    for a in ARMS[1:]:
        for b in phy.BUDGETS[:-1]:
            add('C2',a,FADE,3,b)
            add('C2',a,'AWGN_9dB',1,b)
        for split,b in [('davis_test',1024),('hd720',8192)]:
            for r in ('AWGN_6dB',FADE,BLOCK):
                add('C4',a,r,1 if a==VVC else 3,b,split)
    for a in ARMS[2:]:
        for r in (FADE,BLOCK):
            for opts in ({},{'nr_rx':2},{'rx_csi':'ideal'},{'K1_delay':2},{'K1_delay':3},
                         *[dict(eps_n2a=p,eps_a2n=.01) for p in (.001,.005,.01)]):
                add('C3',a,r,3,**opts)
    return jobs,groups
def figure(j):
    if j['split']=='hd720' and j['seed_idx']==0 and j['arm'] in (ARMS[1],ARMS[2],VVC):
        if j['name'] in ds.HD[2:4] and j['regime']==FADE: return 18
        if j['name']==ds.HD[0] and j['regime']==BLOCK: return 6
def dump(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)
if __name__=='__main__':
    jobs,groups=matrix()
    print(len(groups),len(jobs),sum(ds.SPECS[j['split']][0] for j in jobs.values()))
