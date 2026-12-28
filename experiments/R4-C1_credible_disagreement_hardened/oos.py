"""Cost-sensitive OOS decisions with prior standardisation and shrinkage."""
from codec import *
PRIORS=[100/3100,.15]
def fit(scores,y):
    y=(y<0).astype(int); keys=['o128','oremote','ov']
    thresholds=[]
    for k in keys:
        z=scores[k]
        # Maximize Youden's J over a small grid to avoid fitting sparse confidence cells.
        pool=np.quantile(z,[.5,.65,.75,.8,.85,.9,.95,.97,.99])
        thresholds.append(max(pool,key=lambda t:(z[y==1]>=t).mean()-(z[y==0]>=t).mean()))
    d=bits(scores,y,thresholds)
    models={};active=[]
    for pi in PRIORS:
        # Independent Bernoulli prior predictive fitted within each class, ESS 20
        # plus Laplace-corrected marginal probabilities.
        j=np.zeros((2,2,2,2))
        for label,prior in enumerate([1-pi,pi]):
            cells=d[y==label,1:].astype(int)
            q=(cells.sum(0)+1)/(len(cells)+2)
            base=np.array([np.prod(np.where(index,q,1-q)) for index in np.ndindex(2,2,2)]).reshape(2,2,2)
            counts=np.zeros_like(base);np.add.at(counts,tuple(cells.T),1)
            j[label]=prior*(counts+20*base)/(len(cells)+20)
        points=np.indices(j.shape).reshape(4,-1).T
        a=joint(points,[.5],[.5],loss=(.1,1.),weight=j.flatten())
        for n in [3,5]:
            model=dict(n=n,a=a,f=np.array([0,2**n-1]))
            m=kernel(model)
            _,u=action(m)
            active.extend(u[(u>0)&(u<1/11)].tolist())
            models[pi,n]=model
    c=min(.5*max(active),.5/11) if active else .5/11
    assert 0<c<1/11
    return dict(thresholds=thresholds,c=c,active_cells=len(active),models=models,positive=int(y.sum()))
def bits(scores,y,t):
    return np.stack([y,*[scores[k]>=v for k,v in zip(['o128','oremote','ov'],t)]],1).astype(int)
def evaluate(scores,y,model,n,prior):
    d=bits(scores,(y<0).astype(int),model['thresholds'])
    y,l,x,v=d.T; c=model['c']
    m=kernel(model['models'][prior,n]);pred,g=action(m)
    w=channel(n)[:,0][:,[0,2**n-1]]
    def integrate(z):return (z@w.transpose(0,2,1))[:,l,x].mean(0)
    q=g>c
    call=integrate(q)
    out=integrate(pred*(~q))+v*call
    base=integrate(pred)
    loss=lambda a:np.where(y==1,1-a,.1*a)
    return np.stack([y,call,loss(out)+c*call,loss(base),1-out,1-base,loss(np.zeros(len(y))),
                     loss(np.ones(len(y))),loss(l),1-l],1)
