"""Two payloads and an even record alphabet. All signs are rational or algebraic."""
from fractions import Fraction as F

if __package__:
    from .finite import (_product, _subtract, _divide, _primitive, _value, _stationary,
                         _result, _derivative, isolate, two_payloads)
else:
    from finite import (_product, _subtract, _divide, _primitive, _value, _stationary,
                        _result, _derivative, isolate, two_payloads)


class Poly(tuple):
    """Small rational polynomials, constant coefficient first."""
    def __new__(cls, p):
        if isinstance(p, (int, F)):
            p = (p,)
        return tuple.__new__(cls, p)

    def __add__(self, other):
        return self - (-Poly(other))

    __radd__ = __add__

    def __neg__(self):
        return Poly(-a for a in self)

    def __sub__(self, other):
        return Poly(_subtract(self, Poly(other)))

    def __rsub__(self, other):
        return Poly(other) - self

    def __mul__(self, other):
        return Poly(_product(self, Poly(other)))

    __rmul__ = __mul__

    def derivative(self):
        return Poly(_derivative(self))


X = Poly([0, 1])


def even_pair(d, T):
    """Return None at low quotas for d>=5. Theorem 20 handles d=5,6 separately."""
    if T > F(1, 2):
        return _high(d, T)
    q = 2*d+2
    L, M = d-1-X, d-X
    H = d*M+(d+1)*L
    p = _primitive((1-T)*L*M-T*X*H)
    cap = min(F(d-1,2), q*T)
    if _value(p, cap) <= 0:
        (lo, hi), = isolate(p, F(0), cap)
        return _result('Theorem 18, harmonic interval', [
            dict(variable='lambda', polynomial=p, root=[lo,hi], T=T,
                 expression='lambda*T/2', lower=lo*T/2, upper=hi*T/2)])
    if d>=5:
        return None
    if d in (2,3):
        p = [1-d,2]
        lo = hi = F(d-1,2)
    else:
        p = _primitive((q-X)*L*M-X*X*H)
        (lo, hi), = isolate(p, F(139,100), F(7,5))
    return _result('Theorem 18, initial line', [
        dict(variable='chi', polynomial=p, root=[lo,hi], T=T,
             expression='chi*T/2', lower=lo*T/2, upper=hi*T/2)])


def _range(p, a, b):
    """Interval Horner evaluation for 0 <= a <= b."""
    lo = hi = F(0)
    for c in reversed(p):
        lo, hi = c + lo*(a if lo>=0 else b), c + hi*(b if hi>=0 else a)
    return lo, hi


def _at_root(p, a, b, tests, fractions):
    """All tests require nonnegative sign. All returned fractions need positive denominators."""
    active = [_primitive(t) for t in tests if _primitive(t)]
    while True:
        if a==b:
            if any(_value(t,a)<0 for t in active):
                return None
            vals = []
            for num,den in fractions:
                y = _range(den,a,b)[0]
                if y<=0:
                    return None
                val = _range(num,a,b)[0]/y
                vals.append([val,val])
            return a,b,vals
        rest = []
        for t in active:
            lo,hi = _range(t,a,b)
            if hi<0:
                return None
            if lo<0:
                # A shared root is a valid equality. Avoid a tolerance test.
                f,g = p,t
                while g:
                    _,rem = _divide(f,g)
                    f,g = g,rem
                if len(f)<2 or not isolate(f,a,b):
                    rest.append(t)
        active = rest
        if not active:
            vals = []
            for num,den in fractions:
                ll,lu = _range(num,a,b)
                dl,du = _range(den,a,b)
                if dl<=0:
                    break
                vals.append([ll/(du if ll>=0 else dl), lu/(dl if lu>=0 else du)])
            if len(vals)==len(fractions) and max((hi-lo for lo,hi in vals),default=0)<F(1,10**57):
                return a,b,vals
        # One distinct root, possibly multiple, remains in the isolator.
        (a,b), = isolate(p,a,b,bits=(b-a).denominator.bit_length()+32)


def _high(d, T):
    # Both residual masses limited by V: the odd-alphabet problem applies.
    options = two_payloads(d,T)['candidate_sources']
    L,M = d-1-X,d-X
    A = (d-1)*(1+X)
    C = A+X*L
    # In the intermediate strip take z = num / den, V=(1-a*z)/lambda.
    z_hi_n = L*M
    z_hi_d = L*M + X*(d*M+(d+1)*L)
    z_lo_d = L+2*d*X
    # At an interior critical point, eliminate z^2 between the partial derivatives.
    Ad = A.derivative()*L - A*L.derivative()
    Cd = C.derivative()*L - C*L.derivative()
    P = ((2*C*L-X*Cd)*(1-X*T)-C*L)*L
    Q = (A-X*L)*(A*L-X*Ad)
    crit = (1-X*T)*L*L*Q*Q - 2*A*L*P*Q + A*C*P*P
    cap = F(1,3) if d==2 else F(1,2)

    for name,num,den in [('harmonic',z_hi_n,z_hi_d),
                         ('half',Poly(1),Poly(2)),('mixed',P,Q)]:
        vn,vd = L*den-A*num, X*L*den
        fn,fd = X*num*(vn-T*vd), 2*den*(L*den-C*num)
        tests = [2*num-den,T*den-num, num*z_lo_d-den*L,
                 den*z_hi_n-num*z_hi_d,vn-T*vd]
        if name=='mixed':
            equations = [crit]
        else:
            equations = [Poly(_stationary(fn, fd))]
            if name=='harmonic':
                equations += tests[:2]
        for eq in equations:
            poly = _primitive(eq)
            for a,b in isolate(poly,F(0),cap):
                if not b:
                    continue
                hit = _at_root(poly,a,b,tests,[(num,den),(vn,vd),(fn,fd)])
                if hit is None:
                    continue
                a,b,(z,V,(lo,hi)) = hit
                options.append(dict(variable='lambda', polynomial=poly, root=[a,b],
                    branch=name, z=z, V=V, T=T, z_numerator=list(num),z_denominator=list(den),
                    expression='lambda*z*(V-T)/(2*(V-z))', lower=lo,upper=hi))
    return _result('Theorem 18, even two-payload maximum',options)
