from core import *
def mixture():
    v,tau=.3,.4
    def d(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
    mu=d([[1.4,.2],[-1.,.9],[-.6,-1.2]])
    w=d([.57,.28,.15])
    # Gauss-Hermite quadrature integrates the noisy mixture over R^2.
    g,h=np.polynomial.hermite.hermgauss(100)
    x=(mu[:,None]+math.sqrt(2*(tau+v))*t.cartesian_prod(d(g),d(g))).flatten(0,1)
    weights=(w[:,None]*d(np.outer(h,h).flatten())/pi).flatten()
    def fields(u):
        logq=w.log()-(u[:,None]-mu).square().sum(2)/(2*(tau+v))
        p=logq.softmax(1)
        m=p@mu
        f=(tau*u+v*m)/(tau+v)
        tr=2*tau/(tau+v)+v/(tau+v)**2*(p@mu.square().sum(1)-m.square().sum(1))
        score=(m-u)/(tau+v)
        J=(f-u).square().mean(1)
        return f,tr,score,J,J+v*tr,logq.logsumexp(1)
    u=x[::47].requires_grad_(True)
    f,tr,score,_,corr,logp=fields(u)
    grad=t.autograd.grad(logp.sum(),u,create_graph=True,retain_graph=True)[0]
    def div(q):
        return sum(t.autograd.grad(q[:,i].sum(),u,retain_graph=True)[0][:,i] for i in range(2))
    err=dict(Tweedie=float((grad-(f-u)/v).detach().abs().max()),
             divF=float((div(f)-tr).detach().abs().max()),
             Hyvarinen=float((corr-2*v-v*v/2*(grad.square().sum(1)+2*div(grad))).detach().abs().max()))
    assert max(err.values())<1e-10
    rows=[]
    _,_,s0,j0,c0,_=fields(x)
    for deg in (0,15,45,90,135,180):
        a=math.radians(deg)
        R=d([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
        _,_,s,j,c,_=fields(x@R)
        diff=(s@R.T-s0).square().sum(1)
        gap=float(weights@(c-c0))
        expect=float(v*v/2*(weights@diff))
        rows.append(dict(deg=deg,J_gap=float(weights@(j-j0)),Jcorr_gap=gap,scaled_fisher=expect,error=abs(gap-expect)))
    assert max(r['error'] for r in rows)<1e-7
    return dict(n=2,noise_variance=v,component_variance=tau,means=mu.tolist(),weights=w.tolist(),
                quadrature_nodes_per_axis=len(g),errors=err,angles=rows)
if __name__=='__main__':
    z=mixture()
    print(z)
    dumps(LOCAL/'mixture.json',z)
