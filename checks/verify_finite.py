"""Independent checks of the terminal band, two-payload choices and odd row bound.

Use actual integer-weight codebooks for lower witnesses, including rational
approximations from inside isolating intervals. No generated grid proves a
universal upper bound. Run via checks/reproduce.py to compare the CSVs.
"""
from pathlib import Path
from fractions import Fraction as F
import csv
import itertools
import math
import random
import sys

import sympy as sp

from exact import calc
from finite import isolate
from oracle import best, canon, combine


def save(name, data):
    with (out / (name + '.csv')).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def identities():
    r, s, z, d, t, v, x, k = sp.symbols('r s z d t v x k', positive=True)
    records = []

    def test(label, expr):
        delta = sp.factor(sp.cancel(expr))
        assert delta == 0, (label, delta)
        records.append(dict(check=label, residual=delta))

    g = (s-r)*r*(1-r)/(2*(2-r))
    test('terminal stationary polynomial', 2*(2-r)**2*sp.diff(g, r)
         - (2*s-4*(s+1)*r+(s+7)*r**2-2*r**3))
    test('unit deficit', g.subs({s: 1, r: (3-sp.sqrt(5))/2}) - (5*sp.sqrt(5)-11)/4)
    test('switch witness', (2-s)*r/(4-2*r) - (1-s+r)*r/2 - g)
    test('universal lower comparison', g.subs(r, s/3) - s**2*(3-s)/(9*(6-s)))
    test('two donor blocks', (r+t)*(2-r-t) - r**2 - 2*t*(1-t) - 2*r*(1-r-t) - t**2)
    test('fixed high deficit', sp.diff(r*(1-r)/(1+r-t), r)*(1+r-t)**2
         - (1-t)*(1-2*r) + r**2)
    test('endpoint envelope derivative', sp.diff(x**2*(1-x)/(1+x), x)
         - 2*x*(1-x-x*x)/(1+x)**2)
    B = z*(1-z)*(v-t)/(2*v*(v-z))
    test('two payload partial z', sp.diff(B,z)*(2*v*(v-z)**2)
         - (v-t)*(v*(1-2*z)+z*z))
    test('two payload partial V', sp.diff(B,v)*(2*v**2*(v-z)**2)
         - z*(1-z)*(-v**2 + 2*v*t-t*z))
    test('two payload interior', B.subs({v:z*z/(2*z-1),t:z**3/(2*z-1)})
         - (1-z)*(2*z-1)/2)
    z0 = (1+(2*d-1)*z)/(2*d-2)
    psi = lambda a: (d-1)*a*(1-a)/(1+(2*d-1)*a)
    test('two payload threshold', B.subs(v,z0) - psi(z)*(z0-t)/(z0-z))
    test('d=2 comparison', (psi(t)-B.subs(v,z0)).subs({d:2,t:sp.Rational(1,2)})
         - (2*z-1)*(15*z*z-6*z-1)/(10*(1+z)*(1+3*z)))
    q = 2*d+1
    P = ((2*d-1)*k+d)*x**2 + (-2*d*d-2*d+k+1)*x + 2*d*d-d-1
    test('initial line residual', P - q*q*((k-1)*z*((2*d)*(z-1/q)+1-z)
         - ((d-1)*(1-z)-2*d*z)*(z-1/q)).subs(z,x/q))
    test('initial endpoint', P.subs(x,k) - (k-1)*((2*d-1)*k*k+3*d*k-q*(d-1)))
    for i in (4,5):
        chi = max(sp.solve(((2*d-1)*k*k+3*d*k-q*(d-1)).subs(d,i),k))
        slope = sp.diff(P,x).subs({d:i,k:chi,x:chi})
        assert sp.simplify(slope).is_negative
        test('d=%d initial contact' % i, P.subs({d:i,k:chi,x:chi}))
    test('odd row third action', (sp.Rational(1,2)-v/(2*d-1)
         - (sp.Rational(2,3)-2*v/(2*d+1)))*6*(4*d**2-1) - 6*(2*d-3)*v + 4*d*d-1)
    l = sp.Symbol('l', positive=True)
    a = 1+d*l/(d-1-l)
    c = a+l
    n = 1-l*t
    obj = l*z*(n-a*z)/(1-c*z)
    dz = n-2*a*z+a*c*z**2
    dl = -1+(3*a-l*a.diff(l))*z+a*(l*c.diff(l)-2*c)*z**2
    test('even partial z', obj.diff(z)*(1-c*z)**2/l - dz)
    # Use dz=0 to replace n-a*z by a*z*(1-c*z) and lt by 1-2az+aCz^2.
    test('even partial price', (obj.diff(l)*(1-c*z)**2/z -
         ((1-c*z)*dl+(2*(1-c*z)+l*z*c.diff(l))*dz)))
    test('even elimination', c*dl-(l*c.diff(l)-2*c)*dz -
         ((2*c-l*c.diff(l))*n-c-(a-l)*(a-l*a.diff(l))*z))
    test('even leading term', sp.diff(dz,l).subs({l:0,z:1}) - (1-t))
    test('even price denominator', a-l*a.diff(l)-(1-d*l*l/(d-1-l)**2))
    test('six records', sp.factor(2*(1-l)*(2-l)-l*(2*(2-l)+3*(1-l))) -
         (7*l*l-13*l+4))
    test('harmonic cap at half price', (1+l*(d/(d-1-l)+(d+1)/(d-l))).subs(l,(d-1)/2)-2*d)
    test('donor price margin', (2*d+2)*(1+l)-(d-l)*(1+l*(d/(d-1-l)+(d+1)/(d-l)))
         - (d+2+2*l-d*l/(d-1-l)))
    save('terminal_algebra', records)
    print('Symbolic and contact identities', len(records), flush=True)


def point(q):
    return [(F(1), 0)] + [(F(0), 0)]*(q-1)


def pair(z, d):
    return [(z, 0)] + [((1-z)/(2*d), a) for a in (1,2) for _ in range(d)]


def extend(row, q):
    return row + [(F(0), 1)]*(q-len(row))


def source_checks():
    records = []
    def check(tag, rows, u):
        m, q = len(rows), len(rows[0])
        assert all(len(row) == q and sum(p for p,_ in row) == 1 for row in rows)
        assert all(p >= 0 for row in rows for p,_ in row)
        unit = math.lcm(*(p.denominator for row in rows for p,_ in row))
        law = tuple(canon((int(p*unit), a) for p,a in row) for row in rows)
        joint, switch = [combine(law,c,m) for c in (q,1)]
        J, R = (best(b,u*m*unit) for b in (joint,switch))
        loss = (J-R)/(m*unit)
        result = calc(m,q,u)
        lo, hi = result['lower'], result['upper']
        assert result['status'] in ('exact','exact_algebraic'), (tag,m,q,u,result)
        assert loss <= hi and hi-lo < F(1,10**53) and hi-loss < F(1,10**53), (tag,m,q,u,loss,result)
        if lo == hi:
            assert loss == hi
        records.append(dict(test=tag, m=m, q=q, u=u, status=result['status'],
                            joint_vertices=len(joint), switch_vertices=len(switch),
                            above_upper=int(loss>hi), within_1e_53=int(hi-loss < F(1,10**53)),
                            joint_loss_positive=int(J<m*unit), exact_rational_gap=loss if lo==hi else ''))

    for m,q,s in itertools.product((2,3,5,8),(5,6,7,8),(F(1,12),F(19,34),F(4,5),F(1))):
        u = 1-s/m
        a,b = calc(m,q,u)['candidate_sources'][0]['root']
        r = (a+b)/2
        check('terminal', [extend(pair(1-r,2),q)]+[point(q)]*(m-1),u)
    for d in range(2,7):
        q = 2*d+1
        for T in (F(1,2),F(51,100),F(3,5),F(2,3),F(3,4),F(4,5),F(27,32),
                  F(17,20),F(9,10),F(23,25),F(19,20),F(99,100)):
            if T == F(1,2):
                z,t = T,F(1,q)
                tag = 'half'
            else:
                winner = calc(2,q,T/2)['candidate_sources'][0]
                a,b = winner['root']
                z = (a+b)/2
                t = max((1+z)/(2*d-2),min(F(1),T/z-z))
                tag = winner['branch']
                if tag=='floor':
                    t = (1+z)/(2*d-2)
                elif tag=='ceiling':
                    t = F(1)
            check('two_'+tag, [pair(z,d), [(t,0)]+[((1-t)/(2*d),0)]*(2*d)],T/2)
    for d,q in [(4,9),(5,11)]:
        for den in (16,20,25,50,250,1000):
            u = F(1,den)
            a,b = calc(2,q,u)['candidate_sources'][0]['root']
            check('initial', [pair((a+b)/(2*q),d),[(F(1,q),0)]*q],u)
    for m,q in itertools.product((3,5,7),(5,6,7,9,11)):
        h,d = m//2,(q-1)//2
        for z in (F(1,5),F(2,9),F(1,4),F(3,10),F(1,3)):
            u = h*z/m
            if 'Proposition 16' not in calc(m,q,u)['reason']:
                continue
            a = extend(pair(z,d),q)
            neutral = extend([(F(1,2*d+1),int(j>=d)) for j in range(2*d+1)],q)
            ordinary = extend([(F(1,2*d+1),0)]*(2*d+1),q)
            check('odd', [a]*h+[ordinary]*h+[neutral],u)
    for d in (2,3,4,5):
        q=2*d+2
        for T in (F(1,20),F(1,10),F(1,8),F(7,50),F(1,6),F(1,4),F(1,3),F(1,2),F(51,100),
                  F(3,5),F(7,10),F(3,4),F(4,5),F(83,100),F(9,10),F(99,100)):
            sol=calc(2,q,T/2)
            if sol['status']=='bounds':
                assert d==5 and T<F(1,6)
                continue
            part=sol['candidate_sources'][0]
            if part['variable']=='z':
                # A balanced odd witness is valid on adding an unused record.
                z=sum(part['root'])/2
                t=max((1+z)/(2*d-2), min(F(1), T/z-z))
                if part['branch']=='floor':
                    t=(1+z)/(2*d-2)
                if part['branch']=='ceiling':
                    t=F(1)
                active=extend(pair(z,d),q)
            else:
                L=sum(part['root'])/2
                if T<=F(1,2):
                    z=T
                    if part['variable']=='chi':
                        z=F(1,2*d) if d<=3 else L/q
                    t=F(1,q)
                else:
                    z=sum(part['z'])/2
                    t=min(F(1),sum(part['V'])/2-z)
                A=max(L*(z+t), z*L*d/(d-1-L))
                B=1-z-A
                active=[(z,0)]+[(A/d,1)]*d+[(B/(d+1),2)]*(d+1)
            ordinary=[(t,0)]+[((1-t)/(q-1),0)]*(q-1)
            check('even_'+part.get('branch',part['variable']),[active,ordinary],T/2)
    save('finite_sources', records)
    print('Independent source oracles', len(records), flush=True)


def root_checks():
    records = []
    x = sp.Symbol('x')
    for d in (2,3,4,5,6,10,15,100,1000):
        for T in [F(i,80) for i in range(41,80)] + [F(27,32), F(999999,1000000)]:
            ans = calc(2,2*d+1,T/2)
            assert ans['status'] != 'bounds'
            for win in ans['candidate_sources']:
                p = sp.Poly.from_list(list(reversed(win['polynomial'])), x)
                a,b = win['root']
                assert p.count_roots(a,b) == 1, win
                assert p.degree()<=4
            # Every feasible point of this grid gives an analytic lower bound.
            for j in range(17):
                z = F(1,2)+(T-F(1,2))*j/16
                L, U = max(T, z+(1+z)/(2*d-2)),1+z
                for k in range(17):
                    V = L+(U-L)*k/16
                    assert z*(1-z)*(V-T)/(4*V*(V-z))<=ans['upper']
            records.append(dict(d=d, T=T, branch=ans['candidate_sources'][0]['branch'],
                              isolators=len(ans['candidate_sources']), grid=17*17, errors=0))
    for d in (2,3,4,5,12,101):
        for T in (F(i,40) for i in range(21,40)):
            ans=calc(2,2*d+2,T/2)
            assert ans['status']!='bounds'
            for win in ans['candidate_sources']:
                p=sp.Poly.from_list(list(reversed(win['polynomial'])),x)
                assert p.count_roots(*win['root'])==1
            # Check the implicit even-alphabet optimization without using its stationary equations.
            # Probe the exact upper value D = 2W/theta. The required cell mass
            # at D must be >= 1-z, or D could still be increased.
            for j in range(17):
                z=F(1,2)+(T-F(1,2))*j/16
                for k in range(1,18):
                    V=T+(1+z-T)*k/17
                    L=2*ans['upper']*(V-z)/(z*(V-T))
                    if L>=d-1:
                        continue
                    assert L*sum(max(V,z*n/(n-1-L)) for n in (d,d+1))>=1-z
            records.append(dict(d=d,T=T,branch='even_'+ans['candidate_sources'][0]['branch'],
                                isolators=len(ans['candidate_sources']),grid=17*17,errors=0))
    # A double critical point and two endpoints must each be counted once.
    assert isolate([0,-1,5,-8,4], F(0), F(1)) == [(F(0),F(0)),(F(1,2),F(1,2)),(F(1),F(1))]
    save('finite_roots', records)
    print('Compared with independent root counts and grids',len(records),flush=True)


def tail_stress():
    """Compare exact LP frontiers on spiky laws, including interior quota points."""
    rng = random.Random(180725)
    records=[]
    base=120
    for q,m in itertools.product((5,6,7,8),(2,3,5)):
        total=positive=0
        quotas=(F(1,4),F(1,2),F(3,4),F(1))
        ceilings={s:calc(m,q,1-s/m)['upper'] for s in quotas}
        for _ in range(32):
            remaining=rng.randrange(6,base)
            used=remaining
            law=[]
            for j in range(m):
                r=rng.randrange(remaining+1) if j<m-1 else remaining
                remaining-=r
                # Ordered random spacings can give null atoms. Reuse one
                # common denominator. Never randomize the law across books.
                cuts=sorted([0,r]+[rng.randrange(r+1) for _ in range(q-2)])
                weights=[base-r]+[b-a for a,b in zip(cuts,cuts[1:])]
                labels=([0,1,1,2,2]+[1]*(q-5) if rng.randrange(2) else
                        [rng.randrange(4) for _ in range(q)])
                law.append(canon(zip(weights,labels)))
            joint,switch=[combine(law,c,m) for c in (q,1)]
            for s in quotas:
                if s*base<used:
                    continue
                v=(m-s)*base
                loss=(best(joint,v)-best(switch,v))/(m*base)
                assert 0<=loss<=ceilings[s],(m,q,s,law,loss)
                total+=1
                positive+=int(loss>0)
        records.append(dict(m=m,q=q,laws=32,feasible_quotas=total,positive=positive,violations=0))
    save('terminal_stress',records)
    print('Spiky laws, supported quotas and positive gaps',
          *(sum(r[k] for r in records) for k in ('laws','feasible_quotas','positive')),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    identities()
    source_checks()
    root_checks()
    tail_stress()
