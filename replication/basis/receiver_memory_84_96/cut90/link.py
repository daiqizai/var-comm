"""Replay early and late receipt under one frozen policy and isolate the intersection."""
from pathlib import Path
import ctypes,sys,numpy as np
R=Path(__file__).resolve().parent;B=R.parent
sys.path.insert(0,str(B/'late58'))
from engine import raw,plan,clock,write,F
from run import mask,pairs
sys.path.insert(0,str(B/'follow68'))
from core import coeff
modes=('passive','shadow','simple','dynamic')
def exposure(E,L,prior,other):
    lib=ctypes.CDLL(str(R/'cache/integral.so'))
    func=lib.exposure;func.restype=None;func.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*4
    flip,nodes=plan(tuple(prior),tuple(other))
    edges=[]
    c=clock()
    for (i,h),(t,m,p) in c.items():
        prod=F(1)
        for l in range(1,7):
            if (i-l,h+l) not in c:break
            _,w,q=c[i-l,h+l];prod*=q
            if not prod:break
            row=[t,l,1000*float(w*prod)/97]
            for j in range(l,-1,-1):row.extend(nodes[i-j,h+j])
            edges.append(row+[0.]*(24-len(row)))
    table=np.array(edges,'f8')
    out=np.zeros((6,len(modes),3))
    func(len(edges),len(E),int(flip),np.ascontiguousarray(E.T,'u1').ctypes.data_as(ctypes.c_void_p),
       np.ascontiguousarray(L.T,'u1').ctypes.data_as(ctypes.c_void_p),table.ctypes.data,out.ctypes.data)
    assert (out.cumsum(0)>-1.e-6).all()
    return out
def calc(k,train,test):
    early=mask(test,1);late=mask(test,4)
    E=mask(train,1);L=mask(train,4);current=mask(test,k)
    if k==0:
        current=early*((late==early)&(early!=3))
    return exposure(current,late,raw(E),raw(L))[:,3,1]
def main():
    src=pairs();rows=[];links=[];before=coeff(1,4);later=coeff(4,4)
    for i in range(1,11):
        terms=[];w=[]
        for (a,b),(train,test,cost) in src.items():
            if a!=i:continue
            s=[calc(t,train,test) for t in [1,2,3,4,0]]
            late=mask(test,4);prior=raw(mask(train,4))
            s.append(exposure(late,late,prior,prior)[:,3,1])
            terms.append(np.array(s));w.append(len(test))
            links.append(dict(trial=i,ln=b,eval_windows=len(test),calibration=len(train)))
        pooled=np.average(terms,axis=0,weights=w)
        assert np.max(np.abs(pooled[0]-before[i-1]))<1e-8
        assert np.max(np.abs(pooled[-1]-later[i-1]))<1e-8
        assert (pooled.cumsum(1)>=-1e-8).all()
        assert ((pooled[0]-pooled[4]).cumsum()>=-1e-8).all()
        assert ((pooled[3]-pooled[4]).cumsum()>=-1e-8).all()
        for j,v in enumerate(pooled.T):
            rows.append(dict(trial=i,depth=j+1,first=v[0],second=v[1],third=v[2],final=v[3],both=v[4],
                      early_only=v[0]-v[4],late_only=v[3]-v[4],refit4=v[5]))
        print(i,sum(w),np.round(pooled.sum(1),5),flush=True)
    assert sum(r['eval_windows'] for r in links)==2615
    write(R/'tables/weights.csv',rows);write(R/'tables/links.csv',links)
if __name__=='__main__':main()
