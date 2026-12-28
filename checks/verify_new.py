"""Exact symbolic and finite arithmetic stress tests for the new proofs."""
import sys,csv,itertools,random
import sympy as sp
from fractions import Fraction as F
from pathlib import Path
from oracle import canon,choices
def save(name,data):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def algebra():
    rows=[]
    def eq(label,expr):
        residual=sp.factor(sp.together(expr))
        assert residual==0,(label,residual)
        rows.append(dict(check=label,residual=residual))
    l,d,a,z,v,p,t,b,k=sp.symbols('l d a z v p t b k',positive=True)
    c=(d-1-l)/(2*d);P=c/(l+c);G=l*c/(2*l+c)
    f=(d-1)*p*(1-p)/(1+(2*d-1)*p)
    h=(d-1)*(1-p)/(1+(2*d-1)*p)
    eq('price inversion',P.subs(l,h)-p)
    eq('normalized cost',G.subs(l,h)-f/(2-p))
    eq('cost plus declared mass',l*a*c/(l+a*c)/G+a*c/(l+a*c)-2*a*(l+c)/(l+a*c))
    eq('peak price',h.subs({d:b**2,p:1/(1+sp.sqrt(2)*b)})-(b*b-1)/(1+sp.sqrt(2)*b))
    eq('tangent price',h.subs({d:b**2,p:1/(1+b)})-(b*b-1)/(1+2*b))
    expr=1-f/(2-p)*(1+2*b)**2/(b**2-1)
    eq('tangent remainder',expr.subs({d:b**2,p:t/(1+b)})-2*(t-1)**2/((1+(2*b-2+1/(b+1))*t)*(2-t/(1+b))))
    alpha=2*k-4+1/k
    eq('linear coefficient',(2*(k-1)**2-1)/k-alpha)
    eq('ratio', (h.subs({d:(k-1)**2,p:t/k})/h.subs({d:(k-1)**2,p:1/k}))-(k-t)/(k-1)*(1+alpha)/(1+alpha*t))
    hplus=1/(d/(d-1-l)+(d+1)/(d-l))
    A=hplus/c
    eq('harmonic factor',A-1-(1+l)/((2*d+1)*(d-1-l)+d))
    eq('lone intercept',A-2*d*(d-l)/(2*d**2-1-(2*d+1)*l))
    B=2*d**2-1;Z=2*d+1
    eq('convex fraction',2*A*(1+1/l)-4*d/Z-4*d*d/(B*l)-4*d*(d+1)*(B+Z)/(B*Z*(B-Z*l)))
    X=l*hplus/(l+hplus)
    eq('eight high',(8*G*(l+G)/X-(1+l+G)).subs(d,2)-(1-l)*(150*l**3+37*l**2-l-2)/((2-l)*(7*l+1)**2))
    g=sp.Rational(17,250)
    eq('eight low',((8*g*(l+g)/X-(1+l+g))*31250*l*(2-l)*(1-l)).subs(d,2)-
       ((101001-7625*l-31250*l*l)*l*l-28126*l+2312))
    eq('m=2 root',(P-l/(2*d+1))*(2*d+1)*(d-1+(2*d-1)*l)+(2*d-1)*l*l+3*d*l-(2*d+1)*(d-1))
    for r in (3,4,5):
        M=sp.symbols('M0:'+str(r));N=sp.symbols('N0:'+str(r))
        C0=2*c*sum(M);tot=(1-r*c)*C0
        for i,j in itertools.permutations(range(r),2):
            tot+=c/(r-1)*(C0+N[i]-2*c*M[i]-(1-2*c)*M[j])
        eq('block mean '+str(r),tot-c*sum(M+N))
    save('finite_algebra',rows)
    print('symbolic',len(rows),flush=True)
def prices():
    rows=[]
    for d in [*range(2,48),64,100,127,255,256,32767,32768,2**30]:
        Q=0;J=0
        for l in [F((d-1)*j,121) for j in range(1,121)]+[F(1,10**10),d-1-F(1,10**10)]:
            v=l+1;c=(1-v/d)/2;G=l*c/(2*l+c)
            a=1+v/((2*d+1)*(d-v)+d);D=l*a*c/(l+a*c)
            from exact import upperline,vs_p
            # If lambda < lambda*, G0 is the tangent rate. Use its rational lower bound.
            g=upperline(d,F(0))[0] if vs_p(c/(l+c),d)>0 else G
            assert D*(1+1/(l+g))<8*g
            Q+=1
            for j in range(3,min(70,d+1)):
                a2=max(1,F(2*(j-1),j)*(1-j*v/(2*d+1))/(1-v/d))
                assert j-2*a2>=F(j,9)
                if v<d-1:assert j-2*a2>2*(a-1)
                J+=1
        rows.append(dict(d=d,exceptions=Q,larger=J,violations=0))
    save('finite_prices',rows);print('price cases',sum(r['exceptions']+r['larger'] for r in rows),flush=True)
def blocks():
    # Direct enumeration on carefully perturbed d=2 rows. Prices and all weights are rational.
    rnd=random.Random(14760);rows=[]
    for q,r in itertools.product((5,6),(3,4,5)):
        best_margin=None;all_marked=0;close=0
        for n in range(360):
            z=F(rnd.randrange(4090,4201),10000)
            l=(1-z)/(1+3*z);c=(1-l)/4;G=l*c/(2*l+c)
            T=4*10**8
            assert F(1,4)<=l<=F(271,1000)
            gains=[F(0)]+[None]*(2*r)
            V=E=poor=0
            for j in range(r):
                h=int(z*T); M=(T-h)//4
                counts=[h,M,M,M,T-h-3*M];act=[0,1,1,2,2]
                if q==6:counts[-1]//=2;counts.append(T-sum(counts));act.append(2)
                for _ in range(5):
                    a,b=rnd.sample(range(q),2)
                    t=rnd.randrange(1+[0,1000,10**7,10**8][n%4])
                    t=min(t,counts[a]);counts[a]-=t;counts[b]+=t
                if n%11==6:act[rnd.randrange(1,q)]=rnd.randrange(3)
                V+=counts[0];E+=sum(counts[i] for i in range(1,q) if act[i]!=(1 if i<3 else 2))
                poor+=sum(sum(w for w,k in zip(counts,act) if k==a)*100>=28*T for a in range(3))<2
                row=canon(zip(counts,act))
                u=[None]*(2*r+1)
                for e,x,b in choices(row,1,2*r):
                    a=l*x+b-T
                    for i,y in enumerate(gains[:2*r+1-e]):
                        if y is not None and (u[e+i] is None or u[e+i]<y+a):u[e+i]=y+a
                gains=u
            delta=(l*V-E-max(a for a in gains if a is not None))/T
            A=2*r-F(V,T)-delta/G
            assert A>=abs(F(V,T)-r*z)
            assert poor<=20000*A
            close+=int(A<=F(1,4000));all_marked+=not poor
            best_margin=A if best_margin is None else min(A,best_margin)
        rows.append(dict(q=q,rows=r,blocks=n+1,marked=all_marked,small_deficit=close,min_deficit=str(best_margin)))
    save('blocks',rows);print('block tests',sum(x['blocks'] for x in rows),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    algebra();prices();blocks()
