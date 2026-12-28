import seal
from data import *
from solve import solve
from fractions import Fraction
def toy():
    n=12
    for a,b,c in itertools.product(range(2),repeat=3):
        assert 4*(a+b)+6*c<=8+3*(a+b)*c
    bs=Fraction(2**(n+1),2**(2*n))
    joint=Fraction(2**(2*n+1),2**(3*n))
    upper=1+Fraction(3,4)*(bs+joint)
    threshold=(upper-Fraction(1,2))*Fraction(4,3)
    assert upper==Fraction('1.000732421875') and threshold==Fraction(2051,3072)
    return dict(n=n,upper=float(upper),threshold=float(threshold),rational=str(threshold),
                lower_extremes=.5+.75*.95)
def sanity():
    result={'toy':toy(),'checks':[]}
    for loss in ['exact','hamming']:
        C=np.array([[8,3,1],[2,5,7],[4,6,2]])
        A,B=scores('celeba',loss,3,3)
        for a,b in [(1,1.5),(3,1)]:
            s,cert=solve(C,A,B,2,2,a,b,loss=='exact')
            def val(x,y):
                return np.sum(C*np.max([a*A[:,i,None]+b*B[None,:,j] for i,g in (x,y) for j in g],axis=0))
            groups=list(itertools.product(range(3),itertools.combinations(range(3),2)))
            opt=max(val(x,y) for x,y in itertools.product(groups,repeat=2))
            assert abs((C*(a*s[0]+b*s[1])).sum()-opt)<1e-7 and cert['gap']<=1e-4
            result['checks'].append([loss,opt,cert])
    meta={}
    for task,ids,f,a,b,m,n,spread in itertools.chain(charts(meta),faces(meta),clinc(meta)):
        assert len(set(ids))==len(a)==len(f)
        assert len(set(f))==5 and a.min()>=0 and b.min()>=0 and a.max()<m and b.max()<n
    result.update(inputs=meta,status='PASS',cuda=os.environ['CUDA_VISIBLE_DEVICES'])
    with open('sanity_check.json','w') as out: json.dump(result,out,indent=2)
    print(result['toy'],meta['chartqa'],meta['celeba']['celeb_id'])
if __name__=='__main__': sanity()
