"""Independent small-alphabet check with explicit declaration sets and decoder action subsets.
No group prefix reduction, hull pruning, or envelope routines from the tested solver are used."""
from extremes import F,save,random,itertools,full,optimum
def row_ops(row,K):
    total=sum(w for w,d in row)
    out={};tested=0
    for mask in range(1<<len(row)):
        l=mask.bit_count()
        left=[v for i,v in enumerate(row) if not mask&(1<<i)]
        mass=total-sum(w for w,d in left)
        acts=sorted(set(d for w,d in left))
        for k in range(int(bool(left)),1+(min(K,len(acts)) if l else len(acts))):
            for subset in itertools.combinations(acts,k):
                tested+=1
                score=mass+sum(w for w,d in left if d in subset)
                out[l+k,mass]=max(out.get((l+k,mass),0),score)
    return out,tested
def merge(rows,K):
    prior={(0,0):0};tested=0
    for row in rows:
        table,count=row_ops(row,K);tested+=count;cur={}
        for (b,u),a in prior.items():
            for (e,v),x in table.items():
                key=(b+e,u+v)
                cur[key]=max(cur.get(key,0),x+a)
        prior=cur
    return prior,tested
def check():
    rng=random.Random(101505);res=[]
    for K in (1,2,3):
        for q in range(3,10):
            prob=0;vertices=0;ops=0;budgets=0
            for j in range(12):
                m=1+j%3
                law=[[(rng.randrange(4),rng.randrange(K+2)) for z in range(q)] for x in range(m)]
                tab,count=merge(law,K);ops+=count;prob+=1
                for N in range(m,min(m*q,m+q+2)+1):
                    U={}
                    for (b,u),a in tab.items():
                        if b<=N:U[u]=max(U.get(u,0),a)
                    # Independent monotone chain via the increasing-delivery upper hull, retaining flat ends.
                    chain=[]
                    for z in sorted(U):
                        while len(chain)>1:
                            x,y=chain[-2:];left=F(U[y]-U[x],y-x);right=F(U[z]-U[y],z-y)
                            if left>right:break
                            chain.pop()
                        chain.append(z)
                    c=full(law,K,N)
                    assert c[-1][0]==max(U)
                    def interpolate(w):
                        vals=[U[z] for z in chain if z>=w]
                        for x,y in zip(chain,chain[1:]):
                            if x<w<y:vals.append(F((y-w)*U[x]+(w-x)*U[y],y-x))
                        return max(vals)
                    budgets+=1
                    for z in {0,*chain,*(u for u,a in c)}:
                        vertices+=1
                        assert interpolate(z)==optimum(c,z),(law,z,c,U)
            res.append(dict(K=K,q=q,tables=prob,choices=ops,budgets=budgets,vertices=vertices,errors=0))
    save('independent',res)
if __name__=='__main__':check()
