"""Fixed minimum delivery. No external packages. Optional exact frontier checks use the archived DP."""
import csv,math,sys,random,itertools
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
def cuts(d):
    t=math.sqrt(d)
    b=1/(2+4*t)
    a=1/(2+2*d) if d>4 else b
    return a,b,1/(2+2*t)
def pieces(d,u):
    a,b,c=cuts(d)
    if u<=a:return (d/4 if d>=4 else math.sqrt(d)-1)*u
    if u<=b:return (1-2*u)/4*(1-(1-2*u)/(4*d*u))
    if u<=c:return (d-1)*u*(1-2*u)/(1+(4*d-2)*u)
    return (1-u)*(d-1)/(1+2*math.sqrt(d))**2
def save(name,data):
    with (DEST/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def endpoints():
    table=[]
    for q in [5,6,7,8,9,10,11,12,13,16,25,32,128,256,1024,4096,65536,2**32]:
        d=(q-1)//2
        a,b,c=cuts(d);peak=1/(2+2*math.sqrt(2*d))
        points=[('zero',0),('first',a),('second',b),('peak',peak),('third',c),('one',1)]
        points.extend(('quota',u) for u in [1/q,2/q,5/q,.001,.01,.05,.1,.25,.5,.75,.9,.99] if u<=1)
        for tag,u in points:
            v=pieces(d,u)
            table.append(dict(q=q,d=d,tag=tag,u=u,loss=v,pp=100*v))
        assert abs(pieces(d,peak)-(d-1)/(2*(1+math.sqrt(2*d))**2))<1.e-12
        assert a<=b<=peak<=c
    save('knots',table)
    numeric=[]
    with localcontext() as ctx:
        ctx.prec=70
        for q,m in [(8,8),(65536,2**48)]:
            d=Decimal((q-1)//2);t=d.sqrt()
            for u in map(Decimal,['0.1','0.25','0.5','0.75']):
                if u<1/(2+2*t):continue
                effect=(1-u)*(d-1)/(1+2*t)**2
                lower=effect-Decimal(1)/m;upper=effect+(1+(d-1)/q)/m
                numeric.append(dict(q=q,m=m,u=u,lower=max(0,lower),limit=effect,upper=upper,width=upper-max(0,lower)))
    save('precision',numeric)
def rare_limit():
    grid=[]
    for c in (0,.1,.25,.5,1,2,4,10,100):
        y=c/8 if c<=1 else .25-1/(8*c)
        for q in (256,4096,65536,2**24,2**40,2**60):
            z=pieces((q-1)//2,c/q)
            grid.append(dict(c=c,q=q,quota=c/q,loss=z,limit=y,error=z-y))
        assert abs(z-y)<1.e-12
    save('rare',grid)
def stress():
    rng=random.Random(1071);checks=[]
    for d in [*range(2,65),128,2047,32767,2**24]:
        a,b,c=cuts(d)
        xs=sorted(set([0,1,a,b,c]+[rng.random() for _ in range(60)]+[rng.random()*c for _ in range(60)]))
        secants=[(pieces(d,z)-pieces(d,x))/(z-x) for x,z in zip(xs,xs[1:])]
        assert all(v>=w-1.e-6*max(1,d) for v,w in zip(secants,secants[1:]))
        tested=0
        # Maximal mean of r-1 smallest cell sizes, including rows with singleton erasures.
        for r in sorted(set(range(2,min(2*d+2,28)))|{2*d,2*d+1}):
            t=r-1;n=2*d+1
            l=(n-math.ceil(n/r))/t
            for v in [1,math.sqrt(d),d/2,l/2,min(l,math.sqrt(t)*l/(1+math.sqrt(t))),*[1+(l-1)*k/30 for k in range(31)]]:
                if v<1 or v>=l:continue
                S=v*(1-v/(t*l-(t-1)*v));T=(t/r)*(1-v/l)
                for p in [1/(1+2*v),*[(2*z if z<.5 else 1) for z in (a,b,c)],*[rng.random() for _ in range(8)]]:
                    best=min((v-1)*p,S*p,T*(1-p))
                    bound=r*pieces(d,p/r)
                    assert best<=bound+1.e-10,(d,r,v,p,best,bound)
                    tested+=1
        checks.append(dict(d=d,row_checks=tested,secants=len(secants),violations=0))
    save('row_tests',checks)
def finite():
    rnd=random.Random(1072);rows=[]
    for q in range(5,14):
        for m in (2,3,4,5):
            v=0;pos=0;ex=-1;high=0
            for _ in range(8):
                law=[]
                for x in range(m):
                    row=[[0,rnd.randrange(rnd.randint(3,5))] for z in range(q)]
                    for _ in range(30):row[rnd.randrange(q)][0]+=1
                    law.append(row)
                X=full(law,99,2*m);Y=full(law,1,2*m)
                for z in {0,*(s for s,h in X+Y)}:
                    gap=(optimum(X,z)-optimum(Y,z))/(30*m)
                    d=(q-1)//2;u=z/(30*m)
                    delta=float(gap)-pieces(d,u)
                    assert 0<=gap and delta<=(1+(d-1)/q)/m+1.e-12
                    v+=1;pos+=gap>0;ex=max(ex,delta);high=max(high,float(gap))
            rows.append(dict(m=m,q=q,tables=8,vertices=v,positive=pos,largest=high,excess=ex))
    save('frontier_tests',rows)
def construction():
    report=[]
    for d in [2,3,4,5,6,7,8,9,11,16,20,25,36,64]:
        for w in sorted(set([min(2,math.sqrt(d)),(2+math.sqrt(d))/2 if d>4 else math.sqrt(d),math.sqrt(d),
                            math.sqrt(2*d),2*math.sqrt(d)])):
            for extra in (0,1):
                q=2*d+1+extra
                # Use rational weights to form equal-mass rows.
                k=10**7;W=round(w*k);T=2*d*k+W
                special=[((2*d+1)*W,0)]+[((2*d+1)*k,1)]*d+[((2*d+1)*k,2)]*d
                ordinary=[(T,0)]*(2*d+1)
                neutral=[(T,0)]*d+[(T,1)]*(d+1)
                fixed=[(T*(2*d+1),0)]+[(0,0)]*(2*d)
                if extra:
                    for z in (special,ordinary,neutral,fixed):
                        last,cl=z.pop();z.extend([(last//2,cl),(last-last//2,cl)])
                for h,g,f in [(2,0,0),(1,0,0),(1,2,0),(2,1,0),(1,0,1),(2,0,1)]:
                    if g>0 and abs(w-2*math.sqrt(d))>1e-8:continue
                    if f>0 and abs(w-min(2,math.sqrt(d)))>1e-8:continue
                    law=[special,ordinary]*h+[fixed]*g+[neutral]*f
                    m=len(law);total=m*(2*d+1)*T
                    need=(h*W+g*T)*(2*d+1)
                    X=full(law,999,2*m);Y=full(law,1,2*m)
                    assert optimum(X,need)==total
                    gap=1-optimum(Y,need)/total
                    want=pieces(d,need/total)
                    assert float(gap)>=want-2.e-8,(d,w,m,extra,g,f,float(gap),want)
                    assert float(gap)<=want+(1+(d-1)/q)/m+1.e-8
                    report.append(dict(m=m,q=q,d=d,h=h,fixed=g,neutral=f,w=W/k,u=need/total,loss=float(gap),exact=str(gap),limit=want,excess=float(gap)-want))
    save('attainment',report)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O')
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'basis/sharp97'))
    from cap import full,optimum
    DEST=Path(sys.argv[2]);DEST.mkdir(exist_ok=True,parents=True)
    for fun in (endpoints,rare_limit,stress,finite,construction):
        print(fun.__name__,flush=True);fun()
