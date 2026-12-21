from pathlib import Path
from typing import NamedTuple
import json
import dataset_r2 as ds
from arena_r1 import phy_r1 as phy
D=Path(__file__).resolve().parent/'runtime'
X,V,H=ds.TEST
A1,A2,G,A3,M,N,F,S,O=ARMS='A1_Unguarded A2_OLLA A2_FBL A3 A3_Matched PLH_NoRescue S2_PLH_Frozen S2_PLH Oracle'.split()
MF="A3_Matched_Frozen"
FADE=phy.REGIMES[6:]
T,C,U,B=FADE[1],FADE[3],FADE[4],FADE[-1]
grants=(512,768,1024,1536,2048,4096)
class Job(NamedTuple):
    suite:str
    name:str
    arm:str
    reg:str
    peak:int
    seed:int
    speed:int|None=None
    k:int=1
    rx:int=4
    price:float=0.
    bits:int=16
    n2a:float=0.
    a2n:float=0.
    def key(self):return '__'.join(map(str,self))
    def path(self):return D/'jobs'/(self.key()+'.json')
    def read(self):
        d=json.loads(self.path().read_bytes())
        assert tuple(d['job'])==self and len(d['rows'])==ds.SPECS[self.suite][0]
        return d

def groups(matches=None):
    def group(label,r,arms,s=X,seeds=1,peak=None,**kw):
        peak=peak or (8192 if s==H else 1024)
        p=matches.get(label,peak) if matches is not None else None
        return label,[Job(s,n,a,r,p if a==M else peak,i,**(kw if a!=A1 else dict(kw,bits=0)))
                      for n in ds.names(s) for i in range(seeds) for a in arms if a!=M or p]
    for s,regs,arms in [(V,[T,B],[S,A3,M,G,A2,A1,F,O]),(H,[B,T,'AWGN_6dB'],[S,A3,M,G,A2,A1,F,O]),
                       (X,FADE,[S,A3,M,G,A2,A1,F,N,O]),(X,phy.AWGN,[S,A3,M,G,A2,F])]:
        for r in regs:
            yield group(f'{s}/{r}',r,arms,s,1 if s==X and r in phy.AWGN else 3)
    for r in (T,'AWGN_9dB'):
        for n in grants:yield group(f'grant/{r}/{n}',r,[A2,A3,S],peak=n)
    for r in (T,U):
        for price in (0.,.25,.60,1.20,2.50):yield group(f'price/{r}/{price:.2f}',r,[S],price=price)
    for v in (10,30,60,90,120):
        yield group(f'speed/{v}',C,[S,A3,M,A2],speed=None if v==60 else v)
    for r in (T,C):
        for k in (1,2,3):yield group(f'K1/{r}/{k}',r,[S,A3,M,A2],k=k)
    for r in (T,B):
        yield group(f'MIMO/{r}',r,[S,A3,M,A2],rx=2)
        for bits in (0,4,8,16):
            for p in (0.,.001,.005,.01):
                yield group(f'feedback/{r}/{bits}/{p}',r,[S],bits=bits,n2a=p,a2n=.01 if p else 0.)
def jobs(m=None):
    return list(dict.fromkeys(j for _,js in groups(m) for j in js))
if __name__=='__main__':
    for m in [None,{}]:
        jj=jobs(m)
        print(len(jj),sum(ds.SPECS[j.suite][0] for j in jj))
