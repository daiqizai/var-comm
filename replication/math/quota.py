"""Fixed-quota price bounds. Integer frontiers and rational arithmetic whenever possible."""
from extremes import save,math,random,F,full,optimum,itertools
def gamma(j,n,k):
    return ((j-k)*(1/j-1/n))/(math.sqrt(j)+math.sqrt((j-1)*(j-k)/n))**2
def pair(n):
    w=math.sqrt(2*n);p=w/(n+w);L=(n/2-1)/(w+1)
    assert L*(n+w)>=1+L-1e-10
    assert abs(gamma(2,n,1)-L*p/(2-p))<1e-12
    return w,p,L
def numeric():
    out=[]
    for q in (5,6,8,9,16,32,64,256,1024,65536):
        n=q-1;nn=n//2*2;w,p,L=pair(nn)
        for m in (16,256,2**48):
            for u in (.005,.01,.1,.25,.5,.75,.9):
                if 2*u<p:continue
                # Exact floor by squaring an inequality, verified with decimal using 60 digits.
                from decimal import Decimal,localcontext
                with localcontext() as c:
                    c.prec=60
                    z=Decimal(str(u));W=Decimal(2*nn).sqrt();P=W/(nn+W)
                    h=int(m*(1-z)/(2-P));fixed=m-2*h
                    assert (fixed+h*P)/m>=z and fixed>=0
                    lb=float((Decimal(nn//2-1)/(W+1))*(z-Decimal(fixed)/m))
                ub=gamma(2,n,1)*(1-u)
                assert lb<=ub+1.e-12 and lb>gamma(2,nn,1)*(1-u)-2*L/m-1.e-12
                out.append(dict(q=q,m=m,quota=u,h=h,fixed=fixed,lower=max(0,lb),upper=ub,remaining=ub-max(0,lb)))
    save('fixed_quota',out)
def witness():
    out=[]
    for d in [2,3,4,5,6,9,12,16]:
        n=2*d;w,p,L=pair(n)
        for h,s in [(1,0),(1,1),(1,3),(2,0),(2,1),(3,2)]:
            if d>9 and h+s>=4:continue
            for split in [0,1]:
                m=2*h+s
                k=10**7;W=round(w*k);T=W+n*k
                special=[(W,0)]+[(k,1)]*d+[(k,2)]*d
                if split:special[-1:]=[(k//2,2)]*2
                factor=n+1+split
                rows=[[(factor*z,a) for z,a in special]]*h+[[(T*factor,0)]+[(0,0)]*(n+split)]*s+[[(T,0)]*factor]*h
                N=2*m;total=factor*T*m
                u=factor*(s*T+h*W)
                x=full(rows,999,N);y=full(rows,1,N)
                assert optimum(x,u)==total
                gap=1-optimum(y,u)/total
                expected=F(h*(d-1)*W*k,m*T*(W+k))
                assert gap==expected,(d,h,s,split,gap,expected)
                assert abs(float(gap)-(1-u/total)*gamma(2,n,1))<1e-8
                out.append(dict(q=n+1+split,m=m,h=h,fixed=s,quota=u/total,loss=float(gap),exact_fraction=str(gap),approx_weight=W/k,errors=0))
    save('quota_witness',out)
def random_tables():
    out=[];rng=random.Random(105)
    for k in (1,2,3):
        for n in range(2*k+2,2*k+10):
            count=0;pos=0
            for _ in range(24):
                m=rng.randint(1,3);N=m+rng.randint(k+1,k+3)
                law=[]
                for i in range(m):
                    row=[(0,rng.randrange(k+3)) for j in range(n+1)]
                    for j in range(18):
                        z=rng.randrange(n+1);row[z]=(row[z][0]+1,row[z][1])
                    law.append(row)
                x=full(law,999,N);y=full(law,k,N);T=m*18
                for z in {0,*(u for u,_ in x+y)}:
                    gap=optimum(x,z)-optimum(y,z)
                    maxg=max(gamma(j,n,k) for j in range(k+1,min(k+3,n//2)+1))
                    assert gap<=maxg*((N-m)*18-z)+1.e-9
                    count+=1;pos+=gap>0
            out.append(dict(K=k,q=n+1,tables=24,vertices=count,positive=pos,errors=0))
    save('quota_random',out)
if __name__=='__main__':
    for f in [numeric,witness,random_tables]:
        print(f.__name__,flush=True);f()
