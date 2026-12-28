"""Stress the price inequalities with directly enumerated decoder choices, including zero masses."""
from pathlib import Path
import sys,math,random,itertools
import curve as c
from fractions import Fraction as F
def all_switches(row):
    # Enumerate every declaration set. A fallback may serve any one action when there is a declaration.
    # Store the attainable score inputs maximizing the correct mass for each fixed delivery and cost.
    q=len(row);weight=sum(x for x,y in row)
    A=sorted(set(y for x,y in row))
    cand={}
    for bits in range(1,1<<q):
        e=bits.bit_count()
        fetched=sum(x for i,(x,y) in enumerate(row) if bits>>i&1)
        best=max(sum(x for i,(x,y) in enumerate(row) if not bits>>i&1 and y==k) for k in A)
        key=(min(e,q-1),fetched)
        cand[key]=max(cand.get(key,0),fetched+best)
    # Undeclared rows allow an arbitrary subset of actions.
    for k in range(1,len(A)+1):
        cand[k-1,0]=max(cand.get((k-1,0),0),max(sum(x for x,y in row if y in G) for G in itertools.combinations(A,k)))
    return [(e,s,weight-v) for (e,s),v in cand.items()]
def direct():
    gen=random.Random(1109);report=[]
    for q in range(5,12):
        d=(q-1)//2
        for r in range(2,min(6,q)):
            tested=pos=0
            for j in range(24):
                s=1+gen.randrange(q-r)
                counts=[gen.randint(0,20) for k in range(q)]
                classes=[gen.randrange(r+2) for k in range(s)]+list(range(r))+[gen.randrange(r) for _ in range(q-r-s)]
                # The joint row matches the sender exactly on every input.
                W=sum(counts);P=sum(counts[:s]);e=s+r-1
                ops=all_switches(list(zip(counts,classes)))
                for L,M in [(0,0),(d-1,1),(2,1),(d/2-1,1/5),(math.sqrt(d)-1,1/6)]+[(d*gen.random(),gen.random()/2) for _ in range(12)]:
                    best=max(L*u-l-M*k*W for k,u,l in ops)
                    excess=(L*P-M*e*W-best)/W
                    bound=e*c.pieces(d,P/(W*e))
                    assert excess<=bound+1e-10,(q,r,j,L,M,excess,bound)
                    tested+=1;pos+=excess>1e-10
            report.append(dict(q=q,r=r,rows=24,prices=tested,positive=pos,errors=0))
    c.save('direct',report)
def neutral():
    table=[]
    for d in [*range(2,20),25,50,124,655,1024,32767,2**23]:
        b=math.sqrt(d)
        for w in [min(2,b),b,2*b,(2*b+b)/2,(min(2,b)+b)/2]:
            T=2*d+w
            v=d/w if w<=b else (d+w)/(w+1)
            L=v-1;mu=v/T;eta=max(0,v-w)/T
            assert L*w-(d-v)<=eta*T+1e-9 and L*w<=d+1e-7
            assert L<=mu*2*d+1e-10
            if w==2*b:assert L>=mu-1e-12
            if w==min(2,b):
                assert mu<=d/(2*d+1)
                assert L*d/(2*d+1)<=mu*(d-1)+1.e-10
                assert L<=mu*(2*d-1)+1.e-10
            if d<=19:
                # Enumerate how many of each action are declared, then all erasure-action choices.
                for groups,extra0,surcharge in [([(1,w),(d,1),(d,1)],2,eta), ([(2*d+1,1)],0,0)]+([([(d,1),(d+1,1)],1,0)] if w==min(2,b) else []):
                    total=sum(n*t for n,t in groups)
                    for declare in itertools.product(*(range(n+1) for n,t in groups)):
                        remaining=[(n-s)*t for (n,t),s in zip(groups,declare) if n>s]
                        C=sum(declare);delivered=total-sum(remaining)
                        for k in range(1 if remaining else 0,(1 if C and remaining else len(remaining))+1):
                            lost=sum(sorted(remaining,reverse=True)[k:])
                            assert (L*delivered-lost)/total<=mu*(C+k-1-extra0)+surcharge+1.e-11
            table.append(dict(d=d,w=w,v=v,word_price=mu,adjustment=eta,errors=0))
    c.save('prices',table)
def example():
    T=12
    options=all_switches([(2,0)]+[(1,1)]*5+[(1,2)]*5)
    scores=[max(F(4*s-3*l,3*T) for k,s,l in options if k==e) for e in range(3)]
    assert scores==[F(-7,12),F(-2,12),F(0)]
    assert max(v+F(4*(2-e),33) for e,v in enumerate(scores))==0
    c.save('exception',[dict(q=11,m=2,quota='1/12',limit='5/48',instance='1/9',e0=str(scores[0]),e1=str(scores[1]),e2=str(scores[2]))])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions.')
    c.DEST=Path(sys.argv[1]);c.DEST.mkdir(exist_ok=True,parents=True)
    for f in (example,neutral,direct):print(f.__name__,flush=True);f()
