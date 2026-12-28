"""All indexes here are source letters. Uses integer masses and exact frontier interpolation for tests.
Only comparison to closed-form real bounds and the one-dimensional root uses floating point."""
from pathlib import Path
import csv,math,sys,random,itertools
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'sharp97'))
from cap import full
from frontier import optimum
def save(name,rows):
    t=ROOT/'tables';t.mkdir(exist_ok=True)
    with (t/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def C(n,r,k):
    return (r-k)*(1/r-1/n)/(1+math.sqrt((r-k)/n))**2
def single(n):
    a=n//2;b=n-a
    lo=0;hi=a-1
    for j in range(64):
        v=(lo+hi)/2
        if sum(d*(v/(d-1-v))**2 for d in [a,b])<1:lo=v
        else:hi=v
    z=(lo+hi)/2
    levels=[1/z,1/(a-1-z),1/(b-1-z)]
    T=levels[0]+a*levels[1]+b*levels[2]
    return 1/T,z,levels
def knap(prices,B,n,D,k,refine=True,limit=False):
    scores={0:0}
    for p in prices:
        nt=dict(scores)
        for d,t in scores.items():
            for r in range(k+1,min(B-d,D,n//2)+1):
                gain=(1-k/r) if limit else (single(n)[0] if k==1 and r==2 and refine else C(n,r,k))
                nt[d+r]=max(nt.get(d+r,0),t+p*gain)
        scores=nt
    return max(scores.values())
def gap(rows,k,B):
    N=B+len(rows);j=full(rows,10000,N);c=full(rows,k,N)
    assert j[-1][0]==c[-1][0]
    u={0}|{i[0] for i in j+c}
    diffs=[(optimum(j,p)-optimum(c,p),p) for p in u]
    assert min(diffs)[0]>=0
    g,v=max(diffs);return g,v,len(u)
def grid():
    tbl=[]
    for k in (1,2,3,4,8,16):
        for q in sorted(set([2*k+3,2*k+4,*range(5,65),128,256,512,1024,4096,65535,65536,65537,1048576])):
            n=q-1
            if n<2*k+2:continue
            rlist=range(k+1,min(2*k,n//2)+1)
            opts=[((single(n)[0] if k==1 else C(n,r,k))/r,r) for r in rlist]
            cap,r=max(opts);quo=single(n)[2] if k==1 else None
            if k==1:
                assert cap<=C(n,2,1)/2+1.e-12
                if n%2==0:assert abs(cap-C(n,2,1)/2)<1.e-12
                assert cap>=(C(n,3,k)/3 if n>=6 else 0)
            p=cap*quo[0] if k==1 else math.sqrt((r-k)/n)/(1+math.sqrt((r-k)/n))/r
            tbl.append(dict(q=q,K=k,r=r,upper_per_word=cap,limiting_rate=1/(4*k),quota_for_construction=p,
               attained_sufficient=int((k==1 and n%2==0) or n%r==0),required_actions=r+1))
    save('efficiency',tbl)
def randomcheck():
    rng=random.Random(10092026);out=[]
    for k in [1,2,3]:
        for n in range(2*k+1,2*k+10):
            count=0;worst=0;positive=0;closest=0
            for i in range(50):
                m=rng.randint(1,3);B=rng.randint(0,min(n,7));D=rng.randint(k+1,k+4)
                rows=[]
                for j in range(m):
                    row=[(rng.randrange(9),rng.randrange(D)) for _ in range(n+1)]
                    if i%2==0:
                        r=rng.randint(k+1,min(n//2+1,D))
                        row=[(rng.randrange(2,25),r if D>r else 0)]+[(rng.randrange(0,4),i%r) for i in range(n)]
                    rows.append(row)
                w=[sum(v for v,c in y) for y in rows];T=sum(w)
                g,u,N=gap(rows,k,B)
                bound=knap(w,B,n,D,k)
                assert 0<=g<=bound+1.e-8,(k,n,B,w,D,g,bound)
                if g:positive+=1
                count+=N;worst=max(worst,float(g)/T)
                if bound:closest=max(closest,float(g)/bound)
            out.append(dict(K=k,q=n+1,laws=50,quota_vertices=count,positive=positive,largest_gap=worst,max_ratio=closest,errors=0))
    save('random',out)
def construct():
    report=[]
    for k in range(1,5):
        for r in range(k+1,2*k+1):
            for d in range(2,7):
                t=r-k;n=d*r;w=round(math.sqrt(t*n)*100000)
                for h in [1,2]:
                    if h==2 and n>16:continue
                    special=[(w,r)]+[(100000,i//d) for i in range(n)]
                    rows=[special]*h
                    v,quota,pts=gap(rows,k,r*h)
                    y=float(v)/(h*(n*100000+w));cx=C(n,r,k)
                    assert abs(y-cx)<1.e-8,(n,k,d,h,y,cx)
                    report.append(dict(K=k,q=n+1,r=r,rows=h,maxgap=y,formula=cx,abs_error=abs(y-cx),vertices=pts))
    save('balanced',report)
    report=[]
    for n in range(4,41):
        a=n//2;b=n-a
        c,l,p=single(n);w,x,y=[round(t*10**12) for t in p]
        row=[(w,0)]+[(x,1)]*a+[(y,2)]*b
        for h in [1,2,3]:
            g,u,N=gap([row]*h,1,2*h)
            z=float(g)/(h*(w+x*a+y*b))
            yes=n%2==0 or h==1
            if yes:assert abs(z-c)<1.e-8,(n,h,c,z)
            else:assert z<c-1.e-6
            report.append(dict(q=n+1,rows=h,computed=z,upper=c,slack=c-z,attainment_predicted=int(yes),lambda_star=l,vertices=N))
    save('single',report)
def shadow():
    report=[]
    for n in list(range(4,1000))+[65534,65535,65536,10**6]:
        c,L,p=single(n);w,x,y=p
        a=n//2;b=n-a;v=1+L;mu=v*x
        checks=[w-mu,a*x-mu,mu*(n-2)-L/c]
        if n%2==0:checks.append(b*y-mu)
        assert min(checks)>-1e-9,(n,checks)
        # Enumerate all merged action subsets and declaration counts at small alphabets.
        viol=0;tested=0;best=-100
        if n<=70:
            for heavy in (0,1):
                for i,j in itertools.product(range(a+1),range(b+1)):
                    declared=heavy+i+j;score=L*(heavy*w+i*x+j*y)
                    rem=[int(not heavy),a-i,b-j];masses=[w,x,y]
                    if declared==n+1:states=[()]
                    elif declared:states=[(r,) for r in range(3) if rem[r]]
                    else:states=[s for t in (1,2,3) for s in itertools.combinations(range(3),t)]
                    for st in states:
                        e=sum(v1*v2 for t,(v1,v2) in enumerate(zip(rem,masses)) if t not in st)
                        diff=score-e-mu*(declared+len(st)-3)
                        tested+=1;best=max(best,diff);viol+=diff>1.e-8
            if n%2==0:assert viol==0,(n,best,w,x,y,mu,L)
        report.append(dict(q=n+1,coefficient_checks=len(checks),tested=tested,exceptions=viol,residual=best if tested else ''))
    save('price',report)
if __name__=='__main__':
    for f in (grid,shadow,construct,randomcheck):
        print(f.__name__,flush=True);f()
