"""Posterior model check, full empirical Bayes confusion graphs, and binary cuts."""
from networks import *

def signs(x):
    return torch.where(x>=0,1.,-1.)

def balanced(x):
    b=-torch.ones_like(x)
    b[x.topk(x.numel()//2).indices]=1
    return b

def controls(E):
    # Equal-size Lloyd assignment is determined by the rank of the distance difference.
    x=E-E.mean(0)
    b=balanced(x@torch.linalg.eigh(x.T@x)[1][:,-1])
    for _ in range(100):
        c=balanced(x@(b@x))
        if torch.equal(b,c):break
        b=c
    return dict(IndexMSB=signs(torch.arange(len(E),device=D)-2047.5),
                SemanticKMeans=b,RandomHash=balanced(torch.randn(len(E),device=D)))

@torch.no_grad()
def graph(net,z,E,seed):
    torch.manual_seed(seed)
    W=E.new_zeros(len(E),len(E))
    for x in z.split(24):
        s=10**(-(torch.rand(len(x),1,1,1,device=D)*16-4)/20)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=net(x,s,torch.randn(len(x),16,16,net.d,device=D))
        p=y.float().flatten(0,2).softmax(1)
        W.addmm_(p.T,p)
    W/=len(z)*256
    dist=E.square().sum(1)
    W*= (dist[:,None]+dist-2*E@E.T).clamp_min(0)
    W.fill_diagonal_(0)
    return (W+W.T)*.5

def maxcut(W,first=None):
    # Normalized Laplacian power iteration, then exact best single flips.
    # With a previous bit, work on residual within-bin edges, flipping pairs
    # whose signed contributions to the orthogonality constraint cancel.
    if first is not None:
        W=W*(first[:,None]==first)
    scale=W.sum(1).clamp_min(1e-30).rsqrt()
    v=torch.randn_like(scale)
    for _ in range(240):
        v=F.normalize(v-scale*(W@(v*scale)),dim=0)
    b=signs(v) if first is None else first*balanced(v*first)
    def score():
        return float(.5-.5*(b@(W@b))/W.sum())
    initial=score()
    h=W@b
    for i in range(20000):
        if i%100==0:h=W@b
        g=h*b
        if first is None:
            idx=g.argmax().view(1)
            gain=g[idx]
        else:
            side=b*first>0
            a=g.masked_fill(side,-torch.inf).topk(32).indices
            c=g.masked_fill(~side,-torch.inf).topk(32).indices
            mat=g[a,None]+g[c]-2*W[a[:,None],c]*b[a,None]*b[c]
            j=mat.argmax()
            idx=torch.stack([a[j//32],c[j%32]])
            gain=mat.flatten()[j]
        if gain.item()<=1e-12:break
        b[idx]*=-1
        h+=2*(W.index_select(0,idx).T@b[idx])
    if first is not None:assert (b@first).item()==0
    return b,dict(initial=initial,final=score(),updates=i)

def summarize(W,bits):
    a,c=torch.triu_indices(len(W),len(W),1,device=D)
    top=W[a,c].topk(round(len(a)*.01)).indices
    u,v=a[top],c[top]
    out={}
    for name,b in bits.items():
        cross=b[u]!=b[v]
        out[name]=dict(CutRatio_Top1pct=cross.float().mean().item(),
                       weighted_cut=float(.5-.5*(b@(W@b))/W.sum()),positive=int((b>0).sum()))
    if 'Second' in bits:
        b,h=bits['AliasBit_MaxCut'],bits['Second']
        either=(b[u]!=b[v])|(h[u]!=h[v])
        out['Either']=dict(CutRatio_Top1pct=either.float().mean().item(),dot=float(b@h))
    return out

@torch.no_grad()
def check_identity(net,z,E,bits):
    # Condition on BPSK magnitude, so the sign is a binary symmetric observation.
    torch.manual_seed(883)
    x=z[:8]
    s=torch.ones(8,1,1,1,device=D)
    p=net(x,s,torch.randn(8,16,16,net.d,device=D)).flatten(0,2).double().softmax(1)
    E=E.double()
    mu=p@E
    m2=E.square().sum(1)
    risk=p@m2-mu.square().sum(1)
    k=torch.multinomial(p,128,replacement=True)
    mag=(1+torch.randn_like(risk)).abs()
    kap=mag.tanh()
    out={}
    for name,b in bits.items():
        b=b.double()
        cov=p@(E*b[:,None])-(p@b)[:,None]*mu
        delta=kap.square()*cov.square().sum(1)/(1-(kap*(p@b)).square())
        after=0
        means=[]
        for sign in (-1,1):
            joint=p*(1+sign*kap[:,None]*b)/2
            mass=joint.sum(1)
            q=joint/mass[:,None]
            means.append(q@E)
            after=after+mass*(q@m2-means[-1].square().sum(1))
        exact=risk-after
        positive=torch.rand_like(k,dtype=torch.float64)<(1+kap[:,None]*b[k])/2
        hat=torch.where(positive[...,None],means[1][:,None],means[0][:,None])
        dif=(E[k]-mu[:,None]).square().sum(2)-(E[k]-hat).square().sum(2)
        out[name]=dict(theory=delta.mean().item(),enumerated=exact.mean().item(),
            max_abs_error=(delta-exact).abs().max().item(),mc=dif.mean().item(),
            mc_se=float((dif.var(1).mean()/dif.numel()).sqrt()))
        assert out[name]['max_abs_error']<1e-10
    return out

if __name__=='__main__':
    setup()
    z,k=training_data()
    E=load('E.pt').cuda()
    base=controls(E)
    cuts={}; report={}
    for name in ['p3','p5','p4','r3','r5']:
        net=getnet(name)
        t=time.time()
        W=graph(net,z,E,916)
        b,hist=maxcut(W)
        labels=dict(base,AliasBit_MaxCut=b)
        if name=='p4':
            labels['Second'],hist['second']=maxcut(W,b)
        if name.startswith('r'):
            labels['Mismatched']=cuts['p'+name[1]]['AliasBit_MaxCut'].cuda()
        report[name]=dict(optim=hist,total_weight=float(W.sum()),cuts=summarize(W,labels))
        if name=='p3':report['identity']=check_identity(net,z,E,labels)
        cuts[name]={key:t.cpu() for key,t in labels.items()}
        torch.save(W.cpu(),'W_'+name+'.pt')
        print(name,report[name],mb(),time.time()-t)
        del W
    torch.save(cuts,'cuts.pt')
    atomic_json_dump(report,'graphs.json')
