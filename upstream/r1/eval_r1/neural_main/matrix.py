"""Each unique 120-frame job is evaluated once across all sweeps."""
import json,os
from pathlib import Path
from arena_r1 import phy_r1 as p, dataset_r1 as ds
A1,A2,A3,AM,S2,OR = ARMS = ('A1_Naive_DCVC_OLLA','A2_Neural_RPS','A3_Neural_IR_HARQ',
                            'A3_MatchedRE','S2_PLH','Oracle_CurrentCSI')
R = Path(os.environ['R'])
D,C,F,B = 'TDLA_30kmh_8dB','TDLC_60kmh_8dB','TDLC_120kmh_8dB','StochBlockage_10dB'
FIELDS = ['arm','clip','regime','n_re','seed_idx','speed_kmh','K1_delay','lambda_re']


def match_key(reg,speed,k):
    return f'{reg}_{speed}_{k}'


def groups(matched=None):
    def add(label,reg,arms,seeds,n=1024,speed=None,k=1,price=0.):
        members = []
        for clip in ds.XIPH:
            for seed in range(seeds):
                for arm in arms:
                    if arm==AM:
                        if matched is None:
                            continue
                        grant = matched[match_key(reg,speed,k)]
                    else:
                        grant = n
                    members.append((arm,clip,reg,grant,seed,speed,k,price))
        return label,members
    for reg in [B,F,D,C,*[r for r in p.REGIMES if r not in (B,F,D,C)]]:
        static = reg in p.AWGN
        yield add('M1/'+reg,reg,[S2,A3,A2,A1,OR]+([] if static else [AM]),3 if static else 5)
    for reg,seeds in [(D,3),('AWGN_9dB',1)]:
        for n in (512,768,1024,1536,2048,4096):
            yield add(f'M2/grant/{reg}/{n}',reg,[A2,A3,S2],seeds,n)
    for reg in (D,F):
        for lam in (0.,.25,.60,1.20,2.50):
            yield add(f'M2/price/{reg}/{lam:.2f}',reg,[S2],3,price=lam)
    for v in (10,30,60,90,120):
        yield add(f'M3/speed/{v}',C,[A2,A3,AM,S2],3,speed=None if v==60 else v)
    for reg in (D,C):
        for k in (1,2,3):
            yield add(f'M3/K1/{reg}/{k}',reg,[A2,A3,AM,S2],3,k=k)


def file(job):
    return R/'jobs'/('__'.join(map(str,job))+'.json')


def jobs(matched=None):
    return list(dict.fromkeys(j for _,js in groups(matched) for j in js))


def read(job):
    d=json.loads(file(job).read_text())
    assert tuple(d['job'])==job and len(d['rows'])==120
    return d['rows']


if __name__=='__main__':
    from collections import defaultdict,Counter
    a=defaultdict(lambda:1344)
    print(len(jobs()),len(jobs(a)),Counter(j[0] for j in jobs(a)))
