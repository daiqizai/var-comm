"""Exact mask laws, linear rank and coordinate Bayes-risk certificate."""
import ctypes as ct
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import subprocess
import numpy as np

MASKS = [''.join(m) for m in product('01', repeat=3)]
EPS = [F(i,100) for i in (0, 5, 10, 20, 30, 50)]
SEED = 20261228


def mixture(atoms):
    return [sum(w*p**k*(1-p)**(3-k) for p,w in atoms)
            for k in [m.count('1') for m in MASKS]]


PLUS = mixture([(F(0), F(1,3)), (F(3,4), F(2,3))])
MINUS = PLUS[::-1]
EVEN = [F(int(m.count('1')%2==0),4) for m in MASKS]
ODD = EVEN[::-1]


def sweep():
    # Convex interpolation of the two latent laws, preserving m1 and m2.
    for i in range(9):
        q = F(i,16)
        p = [(1-q)*a+q*b for a,b in zip(PLUS,MINUS)]
        yield q, p, p[::-1]


def moments(p):
    counts = [sum(v for m,v in zip(MASKS,p) if m.count('1')==k) for k in range(4)]
    mean = sum(i*v for i,v in enumerate(counts))
    var = sum((i-mean)**2*v for i,v in enumerate(counts))
    def joint(indices):
        return sum(v for m,v in zip(MASKS,p) if all(m[i]=='1' for i in indices))
    m1,m2,m3 = joint([0]), joint([0,1]), joint([0,1,2])
    assert sum(p)==1 and all(joint([i])==m1 for i in range(3))
    assert all(joint([i,j])==m2 for i in range(3) for j in range(i))
    assert p[3]-p[1] == -m1+3*m2-2*m3
    return dict(prob=dict(zip(MASKS,p)),counts=counts,m1=m1,m2=m2,m3=m3,
                correlation=(m2-m1*m1)/(m1*(1-m1)),count_mean=mean,count_variance=var,
                alpha=p[1],beta=p[3],gap=p[3]-p[1])


def reducer(cache):
    lib = cache/'rank.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',
                    str(Path(__file__).with_name('binary_rank.cpp')), '-o',str(lib)], check=True)
    reduce = ct.CDLL(str(lib)).reduce_rows
    reduce.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_int)]
    def stats(g,c):
        ranks,units=[0],[0]
        for m in MASKS[1:]:
            data=np.concatenate([rows for rows,d in zip(g,m) if d=='1'])
            assert data.flags.c_contiguous and data.shape[1] == 8*((2*c+63)//64)
            n=ct.c_int()
            ranks.append(reduce(data.ctypes.data,len(data),2*c,ct.byref(n)))
            units.append(n.value)
        return ranks,units
    return stats


def designs(c):
    eye = np.packbits(np.eye(2*c,dtype=np.uint8),axis=1,bitorder='little')
    eye = np.pad(eye, ((0,0),(0,(-eye.shape[1])%8)))
    a,b = np.split(eye,2)
    yield 'M', [a,b,a^b]
    yield 'P', [a,a,b]
    yield 'Core3', [a,a,a]
    for rho in (F(1,3),F(1,2),F(2,3)):
        k=int(c*rho)
        x,y=a[k:],b[k:]
        yield 'PET_'+str(rho), [np.vstack([a[:k],z]) for z in (x,y,x^y)]
    for k in sorted({8*(c//16), c//2}):
        yield 'time_sharing_M_bits_'+str(k), [a,np.vstack([b[:k],a[k:]]),
                                               np.vstack([a[:k]^b[:k],b[k:]])]


def utility(u,c,p):
    return sum(v*i for v,i in zip(p,u))/c


def check(stats,g,c):
    ranks,u=stats(g,c)
    s1,s2=F(u[1]+u[2]+u[4],c),F(u[3]+u[5]+u[6],c)
    assert all(0<=v<=r<=min(2*c,m.count('1')*c) for m,v,r in zip(MASKS,u,ranks))
    assert s2<=6-max(0,s1-2) and s1<=3
    for p in [PLUS,MINUS,EVEN,ODD]:
        assert utility(u,c,p)<=max(2*p[1]+6*p[3],3*p[1]+5*p[3])+2*p[7]
    return dict(rank=ranks,recovered=u,s1=s1,s2=s2,
                mmse_per_bit=[F(2*c-i,8*c) for i in u])


def certificate(cache):
    assert MINUS == mixture([(F(1),F(1,3)),(F(1,4),F(2,3))])
    channels={}
    for name,p in zip(['Z+','Z-','E','O'], [PLUS,MINUS,EVEN,ODD]):
        channels[name]=moments(p)
    assert PLUS[1:4]==[F(1,32),F(1,32),F(3,32)] and PLUS[-1]==F(9,32) and MINUS[-1]==F(11,32)
    family=[]
    for q,p,n in sweep():
        a,b=moments(p),moments(n)
        for x in (a,b):
            assert (x['m1'],x['m2'],x['correlation'],x['count_mean'],x['count_variance']) == (
                F(1,2), F(3,8), F(1,2), F(3,2), F(3,2))
            assert min(x['counts'])>0
        assert a['gap']==-b['gap']==(1-2*q)/16
        # A continuously moving two-atom law with the same exact mask vector.
        # Setting u*v=1/8, u-v=(1-2q)/4 fixes variance and third central moment.
        d=float((1-2*q)/4)
        u=(d+(d*d+.5)**.5)/2
        v=u-d
        atoms=[(.5-u,v/(u+v)),(.5+v,u/(u+v))]
        assert np.allclose(mixture(atoms),np.array(p,float),rtol=0,atol=1e-15)
        family.append(dict(mirror_weight=q,plus=a,minus=b,plus_atoms=atoms,
                           minus_atoms=[(1-x,w) for x,w in atoms]))
    assert a==b and a['m3']==F(5,16)
    stats=reducer(cache)
    results={}
    for c in (24,768):
        named={name:check(stats,g,c) for name,g in designs(c)}
        for name,pair in zip(['M','P','Core3'],[(2,6),(3,5),(3,3)]):
            assert (named[name]['s1'],named[name]['s2'])==pair
        m,p=named['M']['recovered'],named['P']['recovered']
        for code in named.values():
            code['utility']={k:utility(code['recovered'],c,list(v['prob'].values()))
                             for k,v in channels.items()}
        noisy=[]
        for row in family:
            pos,neg=[list(row[key]['prob'].values()) for key in ('plus','minus')]
            gap=utility(m,c,pos)-utility(p,c,pos)
            assert gap==row['plus']['gap']==utility(p,c,neg)-utility(m,c,neg)
            for e in EPS:
                correct=(utility(m,c,pos)+utility(p,c,neg))/2
                wrong=(utility(p,c,pos)+utility(m,c,neg))/2
                fixed=max((utility(code,c,pos)+utility(code,c,neg))/2 for code in (m,p))
                gain=(1-e)*correct+e*wrong-fixed
                assert gain==(1-2*e)*gap/2
                noisy.append([row['mirror_weight'],e,gain])
        rank_m=named['M']['rank']
        assert rank_m==[min(2,s.count('1'))*c for s in MASKS]
        rng=np.random.default_rng(SEED)
        draws=[]
        for _ in range(500):
            g=rng.integers(0,256,(3,c,8*((2*c+63)//64)),dtype=np.uint8)
            g[:,:,c//4:]=0
            run=check(stats,g,c)
            draws.append([run['rank'],run['recovered']])
        results[c]=dict(named=named,random_rank_and_recovered=draws,random_n=len(draws),
                        violations=0,noise_mirror_weight_epsilon_gain=noisy,
                        total_rank_M_optimal_per_mask=True)
        print('Verified GF(2) C =',c,flush=True)
    return dict(mask_order=MASKS,channels=channels,mirror_sweep=family,seed=SEED,linear=results,
                proof=[
                    'For a uniform bit vector, conditioning on linear observations leaves a uniform affine coset. A bit is known iff its unit vector belongs to the row span, equivalently a unit RREF row. Each other bit has variance 1/4.',
                    'Let S_i be the known coordinates from packet i. Pair rank is at most 2C minus the size of the intersection of S_i and S_j. Summed pair intersections cover at least sum_i |S_i| minus 2C by inclusion-exclusion.',
                    'Thus s2 <= 6 - max(0,s1-2), s1 <= 3. Triple recovery is at most 2C. For nonnegative alpha,beta, maximizing alpha*s1+beta*s2+2*Pr(111) gives M or P. Both have full triple recovery. Utility counts recovered coordinates divided by C.',
                    'For rank alone M achieves the per-mask upper bound min(k,2)*C in both states.'])
