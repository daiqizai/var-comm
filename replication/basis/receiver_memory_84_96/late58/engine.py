"""Exact calendar weights, posterior control with two deadlines, native evaluation."""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import itertools,ctypes,csv,os
import numpy as np
BASE=Path(__file__).resolve().parent
def write(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader()
        for r in rows:wr.writerow({k:round(float(x),11) if isinstance(x,(float,np.floating,F)) else x for k,x in r.items()})
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
@lru_cache(None)
def count(i,h):
    if not 0<=h<=6:return 0
    if i==96:return int(h==0)
    return count(i+1,h-1)+count(i+1,h+2)
@lru_cache(None)
def clock():
    v={};cur={0:F(1)}
    for i in range(97):
        nxt={}
        for h,mass in sorted(cur.items()):
            p=F(count(i+1,h-1),count(i,h)) if i<96 else F(0)
            v[i,h]=(int((4*i+h)//3),mass,p)
            if i<96:
                for s,r in ((-1,p),(2,1-p)):
                    if r:nxt[h+s]=nxt.get(h+s,F(0))+mass*r
        cur=nxt
    assert len(v)==219 and v[96,0][1]==1
    return v
@lru_cache(None)
def terms(video):
    if video:
        with np.load(BASE/'evidence/signal_6.npz') as vv:v=vv['video']
        lens=np.diff(np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1,len(v)])
        assert len(lens)==433 and sum(lens)==59268
        g=[F(int(np.maximum(lens-6*k,0).sum()),len(v)) for k in range(7)]
    else:g=[F(1)]*7
    c=clock()
    out=[];ticks=np.zeros(129)
    for (i,h),(t,m,p) in c.items():
        pro=F(1);s=[m]
        for j in range(1,7):
            if (i-j,h+j) not in c:break
            _,f,q=c[i-j,h+j];pro*=q
            s.append(f*pro*g[j])
        for l,(a,b) in enumerate(zip(s,s[1:]+[0])):
            assert a>=b
            if a>b:out.append((i,h,t,l,float(a-b)/97))
        ticks[t]+=float(m)/97
    assert abs(sum(x[4] for x in out)-1)<1e-10
    return out,ticks
def raw(a):
    return np.bincount(a.reshape(-1),minlength=4)/a.size
@lru_cache(None)
def shifted(early,late):
    flip=early[1]>early[2]
    r,s=(2,1) if flip else (1,2)
    u,v,z=late[r],late[s],late[3]
    eu,ev,ez=early[r],early[s],early[3]
    gap=ev-eu
    V={};nodes={}
    for (i,h),(t,m,fp) in reversed(list(clock().items())):
        p=float(fp)
        # Additive long-branch constants have no effect on actions.
        if p:
            k,w=V[i+1,h-1]
            a=np.unique(np.r_[0.,1.,p*k,1-p*k])
            future=p*(u*np.interp(a/p,k,w)+v*np.interp((1-a)/p,k,w))
        else:
            a=np.array([0.,1.]);future=a*0
        right=lambda f: a[np.flatnonzero(f>=max(f)-1.e-12)[-1]]
        lo=right(future);hi=right(future+gap*a)
        assert lo<=hi+1e-9
        q=np.clip(a,lo,hi)
        val=(ez+eu)*a+gap*np.minimum(a,q)+np.interp(q,a,future)
        V[i,h]=(a,val-val[0]);nodes[i,h]=(p,lo,hi)
    return flip,nodes
FIELDS='primary primary_late hot_base hot_extra fixed fixed_active matched old old_lost old_new tracked priority decided_early dynamic upper upper_any priority_full dynamic_full single_e single_l previous_first_useful matched_full eligible_bonus'.split()
lib=None
def score(E,L,prior_e,prior_l,video=False):
    global lib
    assert E.shape==L.shape and E.shape[1]==129 and ((E&L)==E).all()
    if lib is None:
        lib=ctypes.CDLL(str(BASE/'cache/engine.so'))
        lib.measure.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*4
        lib.measure.restype=ctypes.c_int
    flip,nodes=plan(tuple(prior_e),tuple(prior_l));records=[]
    for i,h,t,l,m in terms(video)[0]:
        row=[t,l,m]
        for j in range(l,-1,-1):row.extend(nodes[i-j,h+j])
        records.append(row+[0.]*(24-len(row)))
    w=np.ascontiguousarray(records,np.float64)
    E=np.ascontiguousarray(E.T,np.uint8);L=np.ascontiguousarray(L.T,np.uint8)
    a=np.zeros(len(FIELDS))
    ret=lib.measure(len(w),E.shape[1],int(flip),*[x.ctypes.data for x in (E,L,w,a)])
    assert ret==len(FIELDS)
    d=dict(zip(FIELDS,1000*a/E.shape[1]))
    for k in ('primary','primary_late'):d[k]/=1000
    tol=1e-6
    assert abs(d['matched']+d['old_new']-d['old_lost']-d['old'])<tol
    for k in ['tracked','priority','decided_early','dynamic','old','matched']:assert d[k]<=d['upper']+tol,(k,d)
    assert d['fixed']<=d['upper_any']+tol and d['upper']<=d['upper_any']+tol
    assert d['decided_early']+tol>=d['matched'] and d['priority']+tol>=d['decided_early']
    return d
def avg(a,weights=None):
    return {k:np.average([x[k] for x in a],weights=weights) for k in a[0]}
def dif(d):
    for k in ('tracked','priority','decided_early','old','dynamic'):d[k+'_gain']=d[k]-d['matched']
    for k in ('priority','dynamic','fixed_active','upper_any'):d[k+'_fixed']=d[k]-d['fixed']
    d['room']=d['upper']-d['dynamic']
    return d
def aggregate(vec,seed):
    n=len(vec);m=avg(vec)
    boot=np.random.default_rng(seed).multinomial(n,[1/n]*n,10000)/n
    for k in ('priority_gain','dynamic_gain','old_gain','priority_fixed','dynamic_fixed','fixed_active_fixed'):
        a=np.array([x[k] for x in vec]);m[k+'_wins']=int(sum(a>1e-7))
        m[k+'_lo'],m[k+'_hi']=np.quantile(boot@a,[.025,.975])
    return m
from bisect import bisect_right
class Curve:
    def __init__(self,pts):
        self.x=tuple(sorted(pts));self.y=tuple(pts[x] for x in self.x)
        assert self.x[0]==0 and self.x[-1]==1
    def __call__(self,x):
        if x>=1:return self.y[-1]
        if x<=0:return self.y[0]
        j=bisect_right(self.x,x)-1
        return self.y[j]+(x-self.x[j])*(self.y[j+1]-self.y[j])/(self.x[j+1]-self.x[j])
@lru_cache(None)
def plan(early,late):
    flip=early[1]>early[2]
    r,s=(2,1) if flip else (1,2)
    u,v,z=late[r],late[s],late[3]
    eu,ev,ez=early[r],early[s],early[3]
    V={};nodes={}
    zero=Curve({0.:0.,1.:0.})
    for (i,h),(t,m,fp) in reversed(list(clock().items())):
        p=float(fp)
        future=V[i+1,h-1] if p else zero
        base=(1-p)*V[i+1,h+2](0) if p<1 and i<96 else 0.
        def f(a):
            if not p:return base
            return base+p*((1-u-v-z)*future(0)+z*future(1)+u*future(a/p)+v*future((1-a)/p))
        knots=sorted({0.,1.}|{p*x for x in future.x}|{1-p*x for x in future.x})
        scores={a:f(a) for a in knots};delta=ev-eu
        lo=max(knots,key=lambda a:(scores[a],a))
        hi=max(knots,key=lambda a:(scores[a]+delta*a,a))
        assert lo<=hi
        V[i,h]=Curve({x:(ez+eu)*x+delta*min(x,max(lo,min(x,hi)))+scores[max(lo,min(x,hi))] for x in knots})
        nodes[i,h]=(p,lo,hi)
    return flip,nodes
