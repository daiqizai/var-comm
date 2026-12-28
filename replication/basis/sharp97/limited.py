"""Minimal number of actions for strict separation. Verify the sharper cap and the binary case."""
from sharp import save,le0,F,math,itertools,full,gap_all,optimum
def price(k):
    n=2*k+2;N=n+2;checks=0;ties=0
    # In light units p=a+2, a^2=n+2. One special row can have
    # c=K+2-s-r unused words, ordinary uniform rows use at most c.
    L=k+1
    for heavy in [0,1]:
        for s in range(heavy,n+1+heavy):
            for r in range(L+1):
                if (s and r>k) or (s<n+1 and not r) or (s==n+1 and r):continue
                t=L-r;c=t+1-s
                if c<0:continue
                # V=s+(a+1)*heavy. Test V-(a+1)E <= 2-(a+2)c if t>=1.
                if t==0:
                    assert c==1 and s==0 and le0(-n,1,N)
                    continue
                low=max(0,2*t-s+heavy)
                x=s+heavy-low-2+2*c;y=heavy-low+c
                assert le0(x,y,N),(k,s,r,heavy,c,x,y)
                ties+=int(le0(-x,-y,N));checks+=1
    assert le0(N-2*n,1-n,N)
    return dict(K=k,n=n,patterns=checks,tight_relaxed=ties,errors=0)
def binary():
    rows=[]
    for h in range(8):
        tight=0;positive=0;count=0
        for a,b,c,d in itertools.product(range(8),repeat=4):
            # a,b share the heavy action. c,d share the other decision.
            total=h+a+b+c+d
            if not total:continue
            lo=c+d;v=(a,b,c,d);j=v.index(min(v))
            if h<=lo:val=F(0)
            else:
                positive+=1;val=F((h-lo)*v[j],(h+v[j^1]-lo)*total)
            # (1+sqrt(6))^2 = 7+2*sqrt(6).
            assert le0(7*val.numerator-val.denominator,2*val.numerator,6)
            if h==4 and a==b==c==d==1:
                assert val==F(1,12);tight+=1
            count+=1
        rows.append(dict(h=h,checked=count,positive=positive,old_example=tight,errors=0))
    return rows
def test(k,m,a,weight):
    # Rational a close to the maximum, exact at k=6,16.
    n=2*k+2;q=n+1;M=a.denominator;L=a.numerator
    assert a<=n and n>=4
    active=[(q*weight*(L+2*M),0)]+[(q*weight*M,i//2) for i in range(n)]
    ordinary=[((n+2)*M+L,0)]*q
    rows=[active]+[ordinary]*(m-1)
    total=sum(w for r in rows for w,d in r)
    u=F(weight,m+weight-1)*(2+a)/(n+2+a)
    x=full(rows,q,m+k+1);y=full(rows,k,m+k+1)
    assert optimum(x,u*total)==total
    delta=F(weight,m+weight-1)*a/((n+2+a)*(1+a))
    assert 1-optimum(y,u*total)/total==delta
    assert gap_all(x,y)[0]/total==delta
    return dict(K=k,m=m,q=q,active_weight=weight,ratio=str(a),quota=str(u),gap=str(delta),decimal=float(delta),
                exact_sqrt=int(a*a==n+2),errors=0)
def main():
    c=[price(k) for k in range(1,41)]
    b=binary();r=[]
    for k in [1,2,3,4,5,6,14,16]:
        a=F(math.isqrt((2*k+4)*10**16),10**8)
        for m,w in [(1,1),(2,1),(2,3),(4,1)]:
            r.append(test(k,m,a,w))
    r.append(test(1,2,F(2),1))
    assert F(r[-1]['gap'])==F(1,24)
    save('limited_price',c);save('binary_weights',b);save('limited_witness',r)
    print('price patterns, binary tuples, witnesses, exact square witnesses')
    print(sum(z['patterns'] for z in c),sum(z['checked'] for z in b),len(r),sum(z['exact_sqrt'] for z in r))
    print(r[1],r[-1])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions on')
    main()
