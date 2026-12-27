"""No image or phase labels in the blind receiver. One score per candidate per frame."""
from base import *

class Cycle:
    def __init__(self,m,size):
        # Fixed-size CUDA graphs. Use a synthetic warmup for this exact codec and condition.
        self.m=m
        self.t=torch.ones((size,m.k,m.side,m.side),device='cuda')*.5
        self.r=torch.ones((size,1,1,1),device='cuda')
        self.graphs={}
    def build(self,grad):
        self.t.normal_(generator=torch.Generator(device="cuda").manual_seed(2927))
        self.r.fill_(1.)
        x=self.t.detach().requires_grad_(grad)
        def operation():
            with torch.set_grad_enabled(grad):
                j=mse(self.m.project(x,self.r),x)
                if not grad: return j
                return torch.autograd.grad(128*j.sum(),x)[0]/128
        warm=operation()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()): result=operation()
        graph.replay()
        torch.testing.assert_close(result,warm,rtol=.001,atol=1e-5)
        self.graphs[grad]=(graph,result)
    def __call__(self,x,r,grad=False):
        if grad not in self.graphs: self.build(grad)
        graph,out=self.graphs[grad]
        assert len(x)%len(self.t)==0
        result=[]
        for u,s in zip(x.split(len(self.t)),r.split(len(self.t))):
            self.t.copy_(u)
            self.r.copy_(s)
            graph.replay()
            result.append(out.clone())
        return torch.cat(result)

@torch.no_grad()
def blind(cycle,y,r,b,g,mode):
    # Use exactly antipodal entries. Re-use the incumbent at every update.
    n=len(y)
    q=torch.zeros(n,g,device='cuda',dtype=torch.long)
    ids=torch.arange(n,device='cuda')
    h=math.sqrt(.5)
    lut=y.new_tensor([1,h,0,-h,-1,-h,0,h])
    def evaluate(idx):
        a=idx[:,b][:,None]
        cos,sin=lut[a],lut[(2-a)%8]
        re,im=y[:,::2],y[:,1::2]
        t=torch.stack([re*cos+im*sin,im*cos-re*sin],2).flatten(1,2)
        return cycle(t,r)
    best=evaluate(q)
    past=[best]
    cost=1
    def scan(trials):
        nonlocal q,best,cost
        losses=[best]+[evaluate(v) for v in trials]
        cost+=len(trials)
        best,choice=torch.stack(losses).min(0)
        q=torch.stack([q]+trials)[choice,ids]
        past.append(best)
    def coordinate(i):
        trials=[]
        for j in range(1,8):
            v=q.clone()
            # Enumerate remaining grid points in ascending order, skipping incumbent.
            v[:,i]=(j-1)+(q[:,i]<(j)).long()
            trials.append(v)
        scan(trials)
    for i in range(g): coordinate(i)
    first=q.clone()
    if mode=='flip2':
        assert g==4
        flips=q.new_tensor([[4,0,0,0],[0,4,0,0],[4,4,0,0]])
        scan([(q+v)%8 for v in flips])
    for i in reversed(range(g-1)): coordinate(i)
    assert cost==(53 if mode=='flip2' else 1+7*(2*g-1))
    a=q.float()*(math.pi/4)
    coarse=a.clone()
    m,v=torch.zeros_like(a),torch.zeros_like(a)
    hist=[]
    for step in range(12):
        u=rotate(y,-a,b)
        gu=cycle(u,r,grad=True)
        # Pull back dJ/du via d R_{-a} y / da = (u_Q, -u_I).
        inner=(gu[:,::2]*u[:,1::2]-gu[:,1::2]*u[:,::2]).sum(1)
        grad=torch.stack([(inner*(b==i)).sum((1,2)) for i in range(g)],1)
        hist.append(grad)
        m.lerp_(grad,.1)
        v.lerp_(grad.square(),.001)
        lr=.135*(.15+.85*.5*(1+math.cos(math.pi*step/11)))
        a.addcdiv_(m/(1-.9**(step+1)),(v/(1-.999**(step+1))).sqrt()+1e-8,value=-lr)
    assert torch.isfinite(a).all() and torch.isfinite(torch.stack(past)).all()
    assert (torch.diff(torch.stack(past),dim=0)<=0).all()
    return a,dict(coarse_scores=cost,adam_steps=12,forward_grid=first.tolist(),coarse_rad=coarse.tolist(),
                  coarse_path_J=torch.stack(past,1).tolist(),max_abs_grad=torch.stack(hist).abs().max().item())

def pilot_variants(a,observed):
    # Last axis contains the independent received pilot symbols.
    mean2=observed[:,:,:2].mean(2)
    flip=(mean2*torch.polar(torch.ones_like(a),-a)).real<0
    return dict(sign2=a+math.pi*flip.float(),pilot2=mean2.angle(),pilot8=observed.mean(2).angle())

class Nearest2x(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        return torch.nn.functional.interpolate(x,scale_factor=2.,mode='nearest')
    @staticmethod
    def backward(ctx,grad):
        # Fixed sum over 2x2 children avoids FP16 atomic accumulation.
        return (grad[:,:,::2,::2].float()+grad[:,:,::2,1::2]+grad[:,:,1::2,::2]+grad[:,:,1::2,1::2]).to(grad.dtype)

def stable_vae(m):
    import types
    torch.use_deterministic_algorithms(True)
    def upsample(self,x,*args,**kwargs):
        assert not args and not kwargs
        return self.conv(Nearest2x.apply(x))
    count=0
    for layer in m.net.decoder.modules():
        if type(layer).__name__=='Upsample2D':
            assert layer.use_conv and layer.interpolate and layer.norm is None and layer.name=='conv'
            layer.forward=types.MethodType(upsample,layer)
            count+=1
    assert count==3
