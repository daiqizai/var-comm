"""Exact identities for the v2 proof. Run with Python 3 and SymPy, no manuscript imports."""
import sympy as s
from pathlib import Path
import sys
from csv import writer
Q=s.Rational
b,x,w,v,t,z,h,y,l=s.symbols('b x w v t z h y l',positive=True)
d=b*b
a=1/(2+2*d);c=1/(2+4*b);g=1/(2+2*b)
L=(1-2*x)/4*(1-(1-2*x)/(4*d*x))
M=(d-1)*x*(1-2*x)/(1+(4*d-2)*x)
R=(1-x)*(d-1)/(1+2*b)**2
records=[]
def ident(name,e):
    r=s.factor(s.together(e))
    assert r==0,(name,r)
    records.append((name,str(r)))
def at(expr,x0,order=0):
    return s.diff(expr,x,order).subs(x,x0)
for i in [0,1]:
    ident('linear join '+str(i),at(L-d*x/4,a,i))
    ident('tail join '+str(i),at(M-R,g,i))
ident('left curvature',s.diff(L,x,2)+1/(8*d*x**3))
ident('central curvature',s.diff(M,x,2)+8*d*(d-1)/(1+(4*d-2)*x)**3)
ident('left seam',at(L-M,c))
ident('linear seam',at(M-(b-1)*x,c))
ident('left slope',at(L,c,1)-Q(1,2)-1/b)
ident('central slope',at(M,c,1)-(b-1)/(2*(b+1)))
y0=1/(2+2*s.sqrt(2)*b)
ident('peak',at(M,y0)-(d-1)/(2*(1+s.sqrt(2)*b)**2))
ident('stationary',at(M,y0,1))
V=(1-2*x)/(4*x)
ident('first optimizing price',V*(1-V/d)*x-L)
ident('first binding constraint',(1-V/d)*(1-2*x)/4-L)
V=1+(d-1)*(1-2*x)/(1+(4*d-2)*x)
ident('second binding constraint',(1-V/d)*(1-2*x)/4-M)
S=t*(l/v-1)
A=v*(1-v/(t*l-(t-1)*v))
ident('intersection one',A-S*v/(1+S))
ident('intersection two',t/(t+1)*(1-v/l)-S*t/(t+1)/(S+t))
ident('price average',(v-1)/v*(z-y)+((l-1)*y-(v-1)*z)/v-y*(l/v-1))
ident('factor R',A-v*(1-v/l)*t*l/(t*l-(t-1)*v))
ident("row maximum square",
      (t*l/(1+h)**2-A- t*((h+1)*v-h*l)**2/((1+h)**2*(t*l-(t-1)*v))).subs(t,h*h))
ident('monotonicity for sqrt t>=1',s.diff(h*h/((h*h+1)*(h+1)**2),h)-2*h*(1-h**3)/((h*h+1)**2*(h+1)**3))
ident('exception d=4',1-v*(1-v/(6-v))-(v-2)*(2*v-3)/(6-v))
T=2*d+w;p=w/T
for i,(V,eta,B) in enumerate([(d/w,(d/w-w)/T,L),((d+w)/(1+w),0,M)]):
    ident('active row score '+str(i),(V-1)*w-(d-V)-T*eta)
    ident('pair quota '+str(i),((V-1)*p-eta)/2-B.subs(x,p/2))
ident('high ratio',(((d+w)/(1+w)-1)*p/(2-p)).subs(w,2*b)-(d-1)/(1+2*b)**2)
ident('high correction',(((d+w)/(1+w)-1)*p+2*((d+w)/(1+w))/T-(d+(d+w)/(1+w))/T).subs(w,2*b))
for W,V,name in [(b,b,'small'),(s.Integer(2),d/2,'large')]:
    mu=V/(2*d+W)
    for j,ineq in enumerate([d/(2*d+1)-mu,mu*(d-1)-(V-1)*d/(2*d+1),mu*(2*d-1)-(V-1),mu-(V-1)/(2*d+1)]):
        num,den=s.fraction(s.factor(ineq))
        # For b >= sqrt(2) when d<=4 or b>=2 otherwise, all coefficients after translation are nonnegative.
        for f in (num,den):
            pol=s.Poly(s.expand(f.subs(b,h+(s.sqrt(2) if name=='small' else 2))),h)
            assert all(s.simplify(k)>=0 for k in pol.all_coeffs()),(f,pol)
        records.append(('neutral '+name+' '+str(j),'nonnegative'))
V=(d+2*b)/(1+2*b)
for f in s.fraction(s.factor(V-1-V/(2*d+2*b))):
    pol=s.Poly(s.expand(f.subs(b,h+s.sqrt(2))),h)
    assert all(k>=0 for k in pol.all_coeffs()),pol
records.append(('high point mass price','nonnegative'))
dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
with (dest/'identities.csv').open('w',newline='') as out:
    w=writer(out);w.writerow(['check','residual_or_sign']);w.writerows(records)
print(len(records),'symbolic checks')
