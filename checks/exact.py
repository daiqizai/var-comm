"""Certified rational interface for uniform X, N=2m, one fallback, a>=3.
Usage: python exact.py 281474976710656 65536 1/4
Fraction inputs only. No floats are used to decide branches, compare neighbors, or report a rational result.
"""
from fractions import Fraction as F
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING
from math import isqrt
import json,sys

if __package__:
    from .quota_scale import band
    from .even import even_pair
    from .low import low_pair
    from .slope import larger_pair
    from .finite import terminal, initial, two_payloads
else:
    from quota_scale import band
    from even import even_pair
    from low import low_pair
    from slope import larger_pair
    from finite import terminal, initial, two_payloads

def sign(x):
    return (x>0)-(x<0)
def quadratic(x,y,d):
    """Sign of x+y sqrt(d)."""
    if x*y>=0:return sign(x or y)
    return sign(x)*sign(x*x-y*y*d)
def vs_p(y,d,L=1):
    return quadratic(y-1,L*y,d)
def neighbors(S,d,m):
    """Two closest bracketing integers of S(1+sqrt d)/(1+2 sqrt d)."""
    def cmp(h):return quadratic(S-h,S-2*h,d)
    l,r=0,m+1
    while r-l>1:
        j=(r+l)//2
        if cmp(j)>=0:l=j
        else:r=j
    return sorted(h for h in ({l} if cmp(l)==0 else {l,r}) if 1<=h<=m//2)
def f(d,p):
    return (d-1)*p*(1-p)/(1+(2*d-1)*p)
def upperline(d,u):
    # At most one unit of error in the bracket for sqrt(d), in the 95th decimal place.
    c=10**95; a=isqrt(d*c*c)
    b=F(a,c);B=F(a+(a*a!=d*c*c),c)
    return ((d-1)*(1-u)/(1+2*B)**2,(d-1)*(1-u)/(1+2*b)**2)
def phi(d,u):
    if vs_p(2*u,d,2)<=0:
        if d<=4:
            c=10**95;a=isqrt(d*c*c)
            return ((F(a,c)-1)*u,(F(a+(a*a!=d*c*c),c)-1)*u)
        if u*(2+2*d)<=1:z=d*u/4
        else:z=(1-2*u)/4*(1-(1-2*u)/(4*d*u))
    elif vs_p(2*u,d)<=0:z=f(d,2*u)/2
    else:return upperline(d,u)
    return z,z


def integer_certificate(d, S, p):
    """Theorem 19. Test a candidate using only rational operations.

    S is the total erasure allowance. p=2-S/h is a feasible candidate.
    The caller checks the high-delivery regime and the range of h.
    A failed sufficient test does not exclude exactness.
    """
    if d<7 or S<6 or vs_p(p,d,2)<0 or p>=1:
        return None
    b=f(d,p)/(2-p)
    if b<F(3,20) or b*S<8:
        return None
    # The other endpoint of gamma(x)>=b follows from the product of its roots.
    left,right=sorted((p, 2*b/((d-1-(2*d-1)*b)*p)))
    def price(x):
        return (d-1)*(1-x)/(1+(2*d-1)*x)
    if right>F(3,10) or price(right)<F(87,100):
        return None
    v=1+price(left)
    excess=v/((2*d+1)*(d-v)+d)*(2-right)/(1-right)
    if excess>F(1,15):
        return None
    # A rounded-up bound on 1-b/gamma_star. Increase precision with S.
    unit=10**15*(1+int(S))
    sqrt_lower=F(isqrt(d*unit*unit),unit)
    a=1-b*(1+4*d+4*sqrt_lower)/(d-1)
    C=F(5,2)
    if a*S>F(1,5):
        return None
    scale=(2-left)/(1-C*a)
    margin=C*a*scale
    low,high=left-margin,right+margin
    if vs_p(low,d,2)<0 or high>=1:
        return None
    def derivative(x):
        return 2*(d-1)*(1-2*x-(d-1)*x*x)/((1+(2*d-1)*x)*(2-x))**2
    cost=C*scale*max(abs(derivative(low)),abs(derivative(high)))
    if cost>b:
        return None
    return dict(rate=b,price_parameter=[left,right],deficit_bound=S*a,
                derivative_charge=cost,marked_atom=F(7,10))


def calc(m,q,u):
    if type(m)!=int or type(q)!=int or m<1 or q<1 or isinstance(u,float):
        raise ValueError('Require positive integers m,q and exact quota (fraction or decimal string).')
    u=F(u)
    if not 0<=u<=1:raise ValueError('u must lie in [0,1].')
    ans=dict(m=m,q=q,u=u)
    candidates=[]
    def exact(val,why):
        return dict(ans,status='exact',lower=val,upper=val,reason=why,candidate_sources=candidates)
    if m==1 or q<5 or not u or u==1:return exact(F(0),'threshold or endpoint')
    d=(q-1)//2;S=m*(1-u);z=2*u
    pm=vs_p(z,d,2); ph=vs_p(z,d); pp=vs_p(z,2*d)
    if S<=1:
        return {**ans,**terminal(m,S)}
    if m==2 and not q%2:
        pair_value=even_pair(d,z)
        if pair_value is not None:
            return {**ans,**pair_value}
    if m==2 and q%2:
        if z>F(1,2):
            return {**ans,**two_payloads(d,z)}
        if (z>=F(1,5) if d==2 else (2*d-1)*(q*z)**2+3*d*q*z-q*(d-1)>=0):
            label='Proposition 10, central formula' if ph<=0 else 'Theorem 15, central formula'
            return exact(f(d,z)/2,label)
        if d in (2,3):
            return exact(u*(d-1)/2,'Proposition 10, initial line')
        if d in (4,5):
            return {**ans,**initial(d,u)}
    if m==2 and q in (12,13,14):
        return {**ans,**low_pair(q,z)}
    if m==2 and q>=15:
        return {**ans,**larger_pair(q,z)}
    if m%2 and (q%2 or m>=5):
        h=m//2
        y=m*u/h
        v=1+(d-1)*(1-y)/(1+(2*d-1)*y)
        ok=(3*v>=d if q%2 else (d==2 or 6*(2*d-3)*v>=4*d*d-1))
        if ok and vs_p(y,d,2)>=0 and vs_p(y,2*d)<=0:
            ans['h']=h
            return exact(F(h,m)*f(d,y),'Proposition 16, odd payload count')
    a,b=phi(d,u)
    lo=max(F(0),a-F(1,m));hi=min(F(1,4),b+(1+F(d-1,q))/m,(d-1)*u)
    # Thm 2 for all m. Appendix E after eq:loose sharpens the odd number of light letters for m>=4.
    n=2*d if q%2 or m>=4 else q-1
    scale=10**95
    hi=min(hi,F(n-2,4)/(1+F(isqrt(n*scale*scale),scale))**2)
    regime=(q%2==1 or S>=8)
    if m%2==0 and ph<=0 and (d<=4 or (d+1)*z>=1):
        lo=max(lo,a)
    if ph<=0 and (regime or (m>=4 and pp<=0)):
        value=f(d,z)/2
        if pm>=0 and m%2==0:
            return exact(value,'Theorem 9, central interval')
        hi=min(hi,value)
    if ph>=0:
        if regime:hi=min(hi,b)
        for h in neighbors(S,d,m):
            p=2-S/h
            if vs_p(p,d,2)<0 or p>=1:continue
            val=F(h,m)*f(d,p)
            candidates.append(dict(h=h,p=p,value=val))
            lo=max(lo,val)
            if regime and quadratic(S-h,S-2*h,d)==0:
                return exact(val,'Theorem 9, contact')
        threshold=2**(28 if d==2 else 16)
        if quadratic(S-threshold,-threshold,d)>=0:
            val=max(x['value'] for x in candidates)
            ans['h']=next(x['h'] for x in candidates if x['value']==val)
            return exact(val,'Theorem 11, integer optimum')
        if d>=7 and candidates:
            best=max(candidates,key=lambda x:x['value'])
            if quadratic(S-64,-64,d)>=0:
                ans['h']=best['h']
                return exact(best['value'],'Theorem 19, uniform size threshold')
            cert=integer_certificate(d,S,best['p'])
            if cert is not None:
                ans.update(h=best['h'],certificate=cert)
                return exact(best['value'],'Theorem 19, local integer certificate')
    if q>=16 and u<=F(1,4):
        left,center,right=band(m,q,u)
        if left>lo or right<hi:
            ans['quota_scale']=dict(theorem=23,lower=left,profile=center,upper=right)
            lo,hi=max(lo,left),min(hi,right)
    assert lo<=hi,(ans,lo,hi)
    if lo==hi:return exact(lo,'matching bounds')
    return dict(ans,status='bounds',lower=lo,upper=hi,reason='unresolved by these sufficient conditions',
                strict_below_final_line=bool(ph>=0 and regime),candidate_sources=candidates)
def show(z,n=50,rounding=None):
    with localcontext() as ctx:
        ctx.prec=n
        if rounding:ctx.rounding=rounding
        return str(Decimal(z.numerator)/Decimal(z.denominator))
def describe(data):
    a={**data,'lower_decimal':show(data['lower'],rounding=ROUND_FLOOR),'upper_decimal':show(data['upper'],rounding=ROUND_CEILING)}
    if data['q']>=5 and vs_p(2*data['u'],(data['q']-1)//2)>=0:
        L,U=upperline((data['q']-1)//2,data['u'])
        gap=L-data['upper']
        if data.get('strict_below_final_line'):gap=max(F(0),gap)
        a['line_minus_value_decimal_interval']=[show(gap,rounding=ROUND_FLOOR),show(U-data['lower'],rounding=ROUND_CEILING)]
    return json.dumps(a,indent=2,default=str)
if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit('python exact.py M Q U  (exact rational U, e.g. 1/4)')
    print(describe(calc(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])))
