"""Check pooling, integer rounding and the exact K=1 theorem. Run with path to archived revision."""
from extremes import F,save,random,itertools,math,gap,C,single
from collections import defaultdict
def check_clip():
    rows=[]
    for d in list(range(2,21))+[33,100,32767]:
        count=0;tight=0
        for h in [*range(2,45),101,1025,2**47]:
            for j in range(17):
                v=1+F(j*(d-1),16);b=(1+v/d)/2
                x=h*b;L=x.numerator//x.denominator
                for k in sorted({2,min(3,d),d}):
                    E=F(0)
                    for l,prob in [(L,1-x+L),(L+1,x-L)]:
                        if not prob:continue
                        assert h>=l>0 and 3*l>=h and (d!=2 or 2*l>=h)
                        # Conditional on l smaller groups, the chosen rows share at most h promotions.
                        E+=prob*F(l,h)*min(F(h,l),F(k))
                    assert E>=F(k,d)
                    assert b-v*E/k<=(1-v/d)/2
                    tight+=b-v*E/k==(1-v/d)/2;count+=1
        rows.append(dict(d=d,expectations=count,tight=tight,errors=0))
    save('clipping',rows)
def verify_price():
    rows=[]
    for n in range(4,101):
        c,l,(w,x,y)=single(n)
        a=n//2;b=n-a
        mu=l/(n*c)
        assert mu<=(1+l)*y+1.e-10
        best=-1e6;cases=0
        for g in (0,1):
            for i,j in itertools.product(range(3),repeat=2):
                s=g+i+j
                if s>2:continue
                mass=[(1-g)*w,(a-i)*x,(b-j)*y]
                # Erase to the best 1, 2 or 3 labels. Never more than three words.
                for f in range(1,min(1 if s else 3,3-s)+1):
                    e=sum(sorted(mass)[:3-f]);u=g*w+i*x+j*y
                    val=l*u-e+(3-f-s)*mu
                    best=max(best,val);cases+=1
        assert best<1.e-9
        rows.append(dict(q=n+1,patterns=cases,lambda_star=l,mu=mu,largest_residual=best,errors=0))
    save('lending',rows)
def check_balanced():
    rows=[]
    for n in range(4,31):
        a=n//2;w=round(math.sqrt(2*a)*10**7);c=10**7;reg=w+2*a*c
        # Split one light input into two positive pieces without changing its action.
        active=[(w,0)]+[(c,1)]*a+[(c,2)]*a
        if n%2:active[-1:]=[(c//2,2)]*2
        active=[(w1*(n+1),k) for w1,k in active]
        const=[(reg,0)]*(n+1)
        for h in [2,3,4]:
            if h==4 and n>12:continue
            m=h+1
            law=[active]*h+[const]
            g,u,count=gap(law,1,h*2)
            A=float(g)/(m*(n+1)*reg);pred=C(2*a,2,1)*h/m
            assert abs(A-pred)<1.e-10,(n,h,A,pred)
            rows.append(dict(q=n+1,h=h,m=m,vertices=count,observed=A,exact=pred,difference=A-pred))
    save('split',rows)
def random_equal():
    rng=random.Random(101203)
    rows=[]
    for n in range(4,14):
        for h in (1,2,3):
            t=0;positive=0;mx=0
            for j in range(25):
                m=rng.randint(h,h+1);law=[]
                for i in range(m):
                    count=[0]*(n+1)
                    for _ in range(12):count[rng.randrange(n+1)]+=1
                    if j%2:
                        y=[(4,0)]+[(0,1+t%2) for t in range(n)]
                        for _ in range(8):
                            k=rng.randrange(1,n+1);y[k]=(y[k][0]+1,y[k][1])
                    else:y=[(v,rng.randrange(4)) for v in count]
                    law.append(y)
                g,u,N=gap(law,1,2*h)
                bound=(single(n)[0] if h==1 else C(n//2*2,2,1))*12*h
                assert -1.e-7<=g<=bound+1.e-7
                t+=N;positive+=g>0;mx=max(mx,float(g)/bound)
            rows.append(dict(q=n+1,h=h,laws=25,vertices=t,positive=positive,max_ratio=mx,errors=0))
    save('equal',rows)
def illustration():
    rows=[]
    for n in list(range(4,76))+[127,255,511,1023,2047,4095,8191,16383,32767,65533,65534,65535,65536,65537]:
        m1,l,_=single(n)
        d=2*(n//2);b=C(d,2,1)
        if n>=6:
            assert C(n,3,1)/3<=8/9*b/2+1e-14
            assert C(n,2,1)<=7/6*b+1e-14
        rows.append(dict(q=n+1,d=d//2,one_active_normalized=m1,pool_normalized=b,uniform_N2m=b/2,
             quota_N2m=.5/(1+math.sqrt(d)),unpaired_upper=C(n,2,1)/2))
    save('envelope',rows)
if __name__=='__main__':
    for f in (illustration,check_clip,verify_price,check_balanced,random_equal):
        print(f.__name__,flush=True);f()
