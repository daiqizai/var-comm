"""Price kink sensitivity and deployment with frozen, quota-specific mixtures."""
from discrete import *
def knots(c):
    a=[F(v-w,y-x) for (x,v),(y,w) in zip(c,c[1:])]
    assert 0<min(a) and all(q<r for q,r in zip(a,a[1:]))
    return a
def evaluate(src):
    s=source(src);measure=s['features'][:,6:].sum(1)
    individual=[];codebook=[];port=[]
    for f in range(SOURCES[src][1]):
        g=design(src,f);ix=g['pos'];te=g['te'];pids=np.unique(g['p'][te])
        levels=qlevel(measure,s['person']%SOURCES[src][1]!=f)
        def tab(mask):return np.bincount((levels[ix]*8+levels[ix-5])[mask],minlength=64).reshape(8,8)
        A=tab(~te);emp={k:frontier(gain_table(A),k==1)[16] for k in [1,3]}
        curve={k:knots(emp[k]) for k in [1,3]}
        cuts=sorted({F(0),F(1),*curve[1],*curve[3]})
        gap=lambda v:max(c+v*d for d,c in emp[3])-max(c+v*d for d,c in emp[1])
        peak=max((v for v in cuts if v<=1),key=gap);assert 0<peak<1
        policies={}
        for k in [1,3]:
            z=[F(0),*curve[k],max(curve[k])+1]
            for i,(l,r) in enumerate(zip(z,z[1:])):
                u=(l+r)/2
                val,D,C,opts=compiled(A,k,u)
                assert (val[2],val[1])==emp[k][i]
                policies[k,i]=(D,C)
                packetize(src,f,u,k,opts,codebook)
        assert emp[1][-1][0]==emp[3][-1][0]
        for mode in ['left','right',*range(21)]:
            policy={}
            for k in [1,3]:
                points=emp[k]
                if mode in ('left','right'):
                    i=sum(v<peak or (mode=='right' and v==peak) for v in curve[k])
                    j=i;pr=F(1)
                else:
                    threshold=F(mode*points[-1][0],20)
                    j=next(i for i,pair in enumerate(points) if pair[0]>=threshold)
                    i=max(0,j-1)
                    pr=F(points[j][0]-threshold,points[j][0]-points[i][0]) if j!=i else F(1)
                u=points[i][0]*pr+points[j][0]*(1-pr)
                c=points[i][1]*pr+points[j][1]*(1-pr)
                if mode not in ('left','right'):
                    assert u>=threshold and c==optimum(points,threshold)
                policy[k]=(i,j,pr)
                port.append(dict(source=src,fold=f,scenario=mode,cap=k,first_vertex=i,second_vertex=j,first_weight=str(pr),delivery=float(u/A.sum()),accuracy=float(c/A.sum()),peak=str(peak)))
            for pid in pids:
                B=tab(te&(g['p']==pid));row=dict(source=src,fold=f,participant=pid,scenario=mode,n=B.sum())
                for k,(i,j,pr) in policy.items():
                    d,a=[sum(w*int((policies[k,t][idx]*B).sum()) for t,w in [(i,pr),(j,1-pr)]) for idx in (0,1)]
                    row.update({'delivered'+str(k):float(d),'correct'+str(k):float(a),'score'+str(k):float(a+peak*d) if mode in ('left','right') else ''})
                individual.append(row)
    result=[]
    for mode in ['left','right',*range(21)]:
        v=[u for u in individual if u['scenario']==mode]
        R=np.vstack([np.ones(len(v)),samples(len(v))])
        w=R@np.array([r['n'] for r in v])
        a=dict(source=src,scenario=mode,quota_fraction='' if mode in ('left','right') else mode/20)
        for key in ['delivered','correct','score']:
            if key=='score' and mode not in ('left','right'):
                for x in ['1','3','_gap','_lo','_hi']:a[key+x]=''
                continue
            x,y=[(R@np.array([r[key+str(k)] for r in v]))/w for k in [1,3]]
            a[key+'1']=x[0];a[key+'3']=y[0];a[key+'_gap']=y[0]-x[0]
            a[key+'_lo'],a[key+'_hi']=np.quantile((y-x)[1:],[.025,.975])
        result.append(a)
    for name,values in [('summary',result),('participants',individual),('mix',port),('codebook',codebook)]:
        write(dest/(src+'_deploy_'+name+'.csv'),values)
    print(src,[(x['scenario'],x['score_gap'],x['delivered_gap'],x['correct_gap']) for x in [*result[:2],result[12],result[18]]],flush=True)
if __name__=='__main__':
    for src in SOURCES:evaluate(src)
