"""Compute rankings from complete pooled cells, also usable on a running sweep."""
from summarize import *
def run():
    for B,ch in GRID:
        data={}
        for name in plan(B):
            paths=[rawpath(B,ch,snr,name) for snr in SNRS]
            if not all(p.exists() for p in paths):continue
            data[name]=[]
            for p in paths:
                with np.load(p) as f:data[name].append(dict(f))
        print(B,ch)
        for name,obs in data.items():
            print(name,*[f'{np.stack([a[k] for a in obs]).mean():.5f}' for k in MAIN])
        if not {CONT,POST,JOINT,FROZEN}.issubset(data):continue
        for a,b in [(JOINT,CONT),(JOINT,POST),(FROZEN,'Hybrid_RandomHash'),(JOINT+'_MAP',POST+'_MAP')]:
            if a not in data:continue
            print(a,'minus',b)
            for m in MAIN:
                d=np.array([x[m]-y[m] for x,y in zip(data[a],data[b])])
                cells=np.array([[v[sl].mean() for ds,sl in slices()] for v in d])
                print(m,'wins',int(((cells<0) if m in LOW else (cells>0)).sum()),'delta',round(d.mean(),6),'ci',np.round(paired_bootstrap_ci(d.mean(0)),6))
if __name__=='__main__':run()
