"""Post hoc price sensitivity, with exact integration across training knots."""
from discrete import *
def run_price(src):
    s=source(src);feat=s['features'][:,6:].sum(1)
    rows=[];bands=[];book=[]
    for f in range(SOURCES[src][1]):
        g=design(src,f);ix=g['pos'];te=g['te'];tr=~te
        z=qlevel(feat,s['person']%SOURCES[src][1]!=f)
        X=z[ix];Z=z[ix-5]
        def tab(t):return np.bincount(8*X[t]+Z[t],minlength=64).reshape(8,8)
        A=tab(tr);ids=np.unique(g['p'][te]);B=[tab(te&(g['p']==i)) for i in ids]
        emp={k:frontier(gain_table(A),k==1)[16] for k in (1,3)}
        cuts={F(0),F(1)}
        for pts in emp.values():
            for (u,a),(w,b) in zip(pts,pts[1:]):
                val=F(a-b,w-u)
                if val<1:cuts.add(val)
        knots=sorted(cuts)
        def support(k,v):return max(a+v*d for d,a in emp[k])
        gap=lambda p:support(3,p)-support(1,p)
        peak=max(knots,key=gap)
        store={}
        def fit(p):
            if p not in store:
                pts={}
                for k in (1,3):
                    val,D,C,choice=compiled(A,k,p)
                    assert F(val[0],p.denominator)==support(k,p)
                    packetize(src,f,p,k,choice,book);pts[k]=(D,C)
                store[p]=pts
            return store[p]
        for target,pairs in [('integral',list(zip(knots,knots[1:]))),('peak',[(peak,peak)])]:
            agg=[defaultdict(F) for _ in ids]
            for left,right in pairs:
                p=(left+right)/2;code=fit(p);width=right-left if target=='integral' else F(1)
                delta=gap(p)/int(A.sum())
                if target=='integral':assert gap(p)==(gap(left)+gap(right))/2
                bands.append(dict(source=src,fold=f,aim=target,left=str(left),right=str(right),price=str(p),training_gap=float(delta)))
                for j,b in enumerate(B):
                    d=agg[j]
                    for k,(D,C) in code.items():
                        v=int((D*b).sum());a=int((C*b).sum())
                        d['records'+str(k)]+=width*v;d['correct'+str(k)]+=width*a
                        d['score'+str(k)]+=width*(a+p*v)
                    d['training']+=width*delta*int(b.sum())
            for d,i,b in zip(agg,ids,B):
                rows.append(dict(source=src,fold=f,aim=target,participant=i,n=b.sum(),price_star=float(peak),**{k:float(v) for k,v in d.items()}))
    results=[]
    for aim in ['integral','peak']:
        sub=[r for r in rows if r['aim']==aim]
        W=np.vstack([np.ones(len(sub)),samples(len(sub))])
        agg=lambda k:np.array([v[k] for v in sub])
        vals=lambda k:W@agg(k)/(W@agg('n'))
        row=dict(source=src,aim=aim,people=len(sub),n=agg('n').sum(),development=vals('training')[0],better=(agg('score3')>agg('score1')).sum())
        for item in ['correct','records','score']:
            x=vals(item+'1');y=vals(item+'3');diff=y-x
            lo,hi=np.quantile(diff[1:],[.025,.975])
            row.update({item+'_K1':x[0],item+'_joint':y[0],item+'_gap':diff[0],item+'_lo':lo,item+'_hi':hi})
        results.append(row)
        print(aim,src,row['score_gap'],row['score_lo'],row['score_hi'],row['better'],flush=True)
    for name,data in [('summary',results),('intervals',bands),('codebook',book),('participants',rows)]:
        write(dest/(src+'_price_'+name+'.csv'),data)
if __name__=='__main__':
    for src in SOURCES:run_price(src)
