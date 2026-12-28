"""Rational checks for v2 Theorem 8. All data generated here independently."""
import csv,sys,random
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from oracle import price,combine,canon,choices,compare_phi,best
def rows(q,m,T,g,i):
    for j in range(m):
        k=1+g.randrange(min(6,q));mass=[0]*q
        if i%4==0:
            mass=[T//q]*q;mass[0]+=T-sum(mass)
        elif i%4==1 and j==0:
            mass=[T//(q+2)]*q;mass[0]+=T-sum(mass)
        else:
            for _ in range(T):mass[g.randrange(q if i%3 else max(1,q-2))]+=1
        action=[0,1]+[1]*(q//2-1)+[2]*(q-1-q//2) if i%4==1 and j==0 else [g.randrange(k) for _ in mass]
        if i%4==1 and j>0:action=[0]*q
        yield canon(zip(mass,action))
def run(q,m):
    g=random.Random(270000+100*q+m);d=(q-1)//2; T=30
    N=R=J=A=D=G=U=0;rd=F(0)
    for i in range(14):
        law=tuple(rows(q,m,T,g,i));N+=1
        j=combine(law,q,m);s=combine(law,1,m)
        assert j[-1][0]==s[-1][0]
        for k in {0,*(x for x,y in j+s)}:
            y=(best(j,k)-best(s,k))/(T*m);assert y>=0
            J+=1;G+=int(y>0)
            assert compare_phi(d,F(k,T*m),y-(1+F(d-1,q))/m)
        prices={F(0),F(1,3),F(1,2),F(1),F(5,4),F(d-1),F(d-2,2),F(2*d-3,3)}
        # Add active slopes of the exact switch frontier to challenge rounding.
        prices.update(F(b-c,z-x) for (x,b),(z,c) in zip(s,s[1:]))
        for L in sorted(prices):
            E,H=price(law,L,m)
            assert E==max(L*x+b-m*T for x,b in s)
            assert 0<=H-E<=(1+L/q)*T,(H,E,T)
            R+=1;U+=int(H>E);rd=max(rd,(H-E)/T)
        for r in law:
            X=choices(r,q,q-1,True);Y=choices(r,1,q-1,True)
            # Equal slopes and intersections are rounded only by exact integer arithmetic.
            for L,M in [(F(1,4),F(1,6)),(F(1,2),F(2,9)),(F(d-2,2),F(d,4*(d+1))),
                        (F(d-1),F(1,d)),(F(4,3),F(1,4)),(F(g.randrange(5*d),5),F(g.randrange(20),40))]:
                H=max(L*x+c-M*T*e for e,x,c in Y)
                for e,x,c in X:
                    delta=L*x+c-M*T*e-H
                    A+=1;D+=int(delta>0)
                    if e==0:assert delta<=0
                    else:assert compare_phi(d,F(x,e*T),delta/(e*T)),(r,e,x,c,L,M,H)
    print('audit',q,m,N,R,J,A,flush=True)
    return dict(q=q,m=m,tables=N,price_comparisons=R,strict_relaxations=U,max_conditional_rounding=str(rd),frontier_knots=J,positive_gaps=G,row_checks=A,positive_rows=D)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    data=[run(q,m) for q,m in product(range(5,12),[2,3,4,5])]
    with (out/'audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
