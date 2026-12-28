"""Fully enumerable four-bit communication task. All rows indexed by the transmitted current level."""
from pathlib import Path
import csv,itertools,sys,functools
import numpy as np
from fractions import Fraction as F
from collections import defaultdict
base=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(Path(sys.argv[2]).resolve()/'sharp97'),str(base/'chest84')]
from frontier import hull,combine,optimum,frontier
from trial import design,SOURCES,source,samples,write
dest=base/'discrete102/tables'
dest.mkdir(exist_ok=True,parents=True)
PRICES=[F(0),F(1,4),F(1,2),F(1),F(2),F(4)]
def qlevel(v,train):
    bins=np.sort(v[train])
    z=bins.searchsorted(v,'left')+bins.searchsorted(v,'right')
    return np.minimum(4*z//len(bins),7)
def gain_table(source_counts):
    return [[(int(v),int(np.sign(x-z))) for z,v in enumerate(row)] for x,row in enumerate(source_counts)]
@functools.lru_cache(None)
def enumerate_row(x):
    values=[]
    for raw in range(256):
        d=[int(raw>>z & 1) for z in range(8)]
        available=sorted(set(int(np.sign(x-z)) for z in range(8) if not d[z]))
        for count in range(int(bool(available)),len(available)+1):
            for actions in itertools.combinations(available,count):
                # Every listed action has at least one correct remaining input.
                c=[int(d[z] or int(np.sign(x-z)) in actions) for z in range(8)]
                cost=sum(d)+count
                values.append((cost,count if raw else 0,raw,actions,d,c))
    return values,np.array([r[4] for r in values],'i8'),np.array([r[5] for r in values],'i8')
def price(c,u,p):return (c*p.denominator+u*p.numerator,c,u)
def compiled(M,limit,p=None):
    row_tables=[];choices=[]
    for x,row in enumerate(M):
        values,dm,cm=enumerate_row(x)
        u=dm@row;c=cm@row
        cells=defaultdict(list);best={}
        for j,(cost,cap,raw,acts,d,y) in enumerate(values):
            if cap>limit:continue
            if p is None:cells[cost].append((int(u[j]),int(c[j])))
            else:
                key=price(int(c[j]),int(u[j]),p)
                if cost not in best or best[cost][0]<key:best[cost]=(key,j)
        if p is None:row_tables.append({k:hull(v) for k,v in cells.items()})
        else:choices.append(best)
    if p is None:return combine(row_tables)[16]
    prior={0:((0,0,0),[])}
    for row in choices:
        tab={}
        for b,(s,r) in prior.items():
            for k,(v,j) in row.items():
                total=b+k
                if total>16:continue
                key=tuple(i+t for i,t in zip(s,v))
                if total not in tab or key>tab[total][0]:tab[total]=(key,r+[j])
        prior=tab
    b=max(prior,key=lambda b:(prior[b][0],-b))
    value,assign=prior[b]
    choices=[enumerate_row(x)[0][j] for x,j in enumerate(assign)]
    D=np.array([v[4] for v in choices]);C=np.array([v[5] for v in choices])
    assert value==price(int((C*M).sum()),int((D*M).sum()),p)
    return value,D,C,choices
def packetize(src,fold,p,k,opts,book):
    emit=np.full((8,8),-1);decode=[]
    for x,(words,cap,mask,actions,d,c) in enumerate(opts):
        offset=len(decode);erases={}
        for a in actions:erases[a]=len(decode);decode.append((x,-1,a))
        for z in range(8):
            a=int(np.sign(x-z))
            if d[z]:
                emit[x,z]=len(decode);decode.append((x,z,a))
            else:emit[x,z]=erases.get(a,erases[actions[0]])
            xx,zz,act=decode[emit[x,z]]
            assert xx==x and zz in [-1,z] and (zz>=0)==bool(d[z]) and (act==a)==bool(c[z])
        assert len(decode)-offset==words and (not mask or len(actions)<=k)
    assert len(decode)<=16 and np.array_equal(np.unique(emit),np.arange(len(decode)))
    for w,(x,z,act) in enumerate(decode):
        keys=np.flatnonzero(emit[x]==w)
        book.append(dict(source=src,fold=fold,price=str(p),cap=k,word=w,x=x,record=z,action=act,
            encoder_z_mask=sum(1<<int(t) for t in keys)))
def run(src):
    s=source(src);feat=s['features'][:,6:].sum(1)
    pooled=np.zeros((8,8),'i8');book=[];people=[];law=[]
    for f in range(SOURCES[src][1]):
        g=design(src,f);ix=g['pos'];te=g['te'];tr=~te
        z=qlevel(feat,s['person']%SOURCES[src][1]!=f)
        X=z[ix];Z=z[ix-5]
        def tab(t):return np.bincount(8*X[t]+Z[t],minlength=64).reshape(8,8)
        A=tab(tr);B=tab(te);pooled+=B
        for x,j in np.ndindex(8,8):law.append(dict(source=src,fold=f,x=x,z=j,train=A[x,j],test=B[x,j]))
        for k in (1,2,3):
            alt=frontier(gain_table(A),k==1)[16] if k in (1,3) else compiled(A,k)
            for p in PRICES:
                value,D,C,choice=compiled(A,k,p)
                assert max(price(c,u,p) for u,c in alt)[0]==value[0]
                packetize(src,f,p,k,choice,book)
                for i in np.unique(g['p'][te]):
                    W=tab(te&(g['p']==i))
                    people.append(dict(source=src,fold=f,participant=i,price=str(p),cap=k,n=W.sum(),
                        declared=int((D*W).sum()),correct=int((C*W).sum())))
    emp={k:compiled(pooled,k) for k in [1,2,3]}
    for k in (1,3):assert emp[k]==frontier(gain_table(pooled),k==1)[16]
    n=int(pooled.sum());v=emp[1][-1][0];assert all(x[-1][0]==v for x in emp.values())
    quotas=sorted({0,F(v,2),*(s for c in emp.values() for s,u in c)})
    report=[];curves=[]
    for t in quotas:
        vals=[optimum(emp[k],t)/n for k in [1,2,3]]
        assert vals[0]<=vals[1]<=vals[2]
        curves.append(dict(source=src,quota_mass=str(t),quota=float(t/n),switch=float(vals[0]),two=float(vals[1]),
            joint=float(vals[2]),gap=float(vals[2]-vals[0]),exact=str(vals[2]-vals[0])))
    for case,point in [('half',next(x for x in curves if F(x['quota_mass'])==F(v,2))),('largest',max(curves,key=lambda x:F(x['exact'])))]:
        report.append(dict(**point,case=case,N=n,max_delivery=v/n,observed=int((pooled>0).sum()),min_count=pooled.min()))
    rows=[]
    for p in PRICES:
        def matrix(k):
            sel=sorted([v for v in people if v['price']==str(p) and v['cap']==k],key=lambda v:v['participant'])
            return np.array([[v[j] for j in ['n','declared','correct']] for v in sel])
        B=matrix(3);w=np.vstack([np.ones(len(B)),samples(len(B))])
        for k in [1,2,3]:
            M=matrix(k);assert np.array_equal(M[:,0],B[:,0]) and M[:,0].sum()==n
            gains=(B[:,2]-M[:,2])+float(p)*(B[:,1]-M[:,1])
            delta=(w@gains)/(w@M[:,0]);lo,hi=np.quantile(delta[1:],[.025,.975])
            rows.append(dict(source=src,price=str(p),cap=k,n=n,accuracy=M[:,2].sum()/n,records=M[:,1].sum()/n,
                   joint_benefit=delta[0],low=lo,high=hi,up=(gains>0).sum(),people=len(B)))
    for name,data in [('frontier',curves),('summary',report),('policies',rows),('codebook',book),('laws',law),('participants',people)]:
        write(dest/(src+'_'+name+'.csv'),data)
    print(src,[(k['case'],k['gap'],k['quota']) for k in report],rows[6],flush=True)
if __name__=='__main__':
    for src in SOURCES:run(src)
