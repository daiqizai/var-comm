"""Integrate the measured attempts under a fixed slot assignment without cache conditioning."""
from pathlib import Path
import sys,numpy as np
B=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(B/'late58'))
from engine import clock,write
from run import pairs,mask
_,ticks=np.unique(np.array([v[0] for v in clock().values()]),return_counts=True)
dates=np.zeros(129)
for (t,w,p) in clock().values():dates[t]+=float(w)/97
assert abs(dates.sum()-1)<1e-12
src=pairs()
rows=[]
assert sum(len(v[1]) for v in src.values())==2615
for (trial,link),(_,test,_) in src.items():
    for k in range(1,5):
        a=mask(test,k)
        values=[1000*float((a==j).mean(0)@dates) for j in range(4)]
        assert abs(sum(values)-1000)<1e-7
        assert abs(values[1]-1000*((test[:,:,0]<=k)&(test[:,:,1]>k)).mean(0)@dates)<1e-9
        rows.append(dict(trial=trial,link=link,starts=len(test),deadline=k,**dict(zip(['neither','first_only','second_only','both'],values))))
write(B/'reports/links.csv',rows)
allrows=[]
for k in range(1,5):
    per=[]
    for i in range(1,11):
        t=[r for r in rows if r['trial']==i and r['deadline']==k]
        per.append(np.average([[z[a] for a in ['neither','first_only','second_only','both']] for z in t],axis=0,weights=[z['starts'] for z in t]))
        allrows.append(dict(deadline=k,trial=i,**dict(zip(['neither','first_only','second_only','both'],per[-1]))))
    print(k,np.mean(per,axis=0))
write(B/'reports/weights.csv',allrows)
