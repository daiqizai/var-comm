from receiver import *
def check(kind,size):
    m=Model(kind)
    m.configure(4 if kind=='vae' else 32,4)
    f=Cycle(m,size)
    y=torch.randn_like(f.t)
    r=torch.full_like(f.r,.8)
    b=grid(m.side,4,'tile')
    a=torch.rand(size,4,device='cuda',requires_grad=True)
    u=rotate(y,-a,b)
    if kind=="vae":
        with torch.no_grad():
            expected=m.project(u,r)
            stable_vae(m)
            assert torch.equal(m.project(u,r),expected)
    j=mse(m.project(u,r),u)
    ref,du=torch.autograd.grad(j.sum()*128,(a,u))
    ref,du=ref/128,du/128
    torch.testing.assert_close(f(u.detach(),r),j.detach(),rtol=.0001,atol=1e-6)
    gu=f(u.detach(),r,True)
    inner=(gu[:,::2]*u[:,1::2]-gu[:,1::2]*u[:,::2]).sum(1)
    grad=torch.stack([(inner*(b==i)).sum((1,2)) for i in range(4)],1)
    print(kind,'grad max abs error',float((grad-ref).detach().abs().max()),'reserved GB',torch.cuda.max_memory_reserved()/1e9)
    if kind=="vae":
        other=f(u.detach(),r,True)
        print("repeats",float((gu-other).norm()/gu.norm()),"vs eager",float((gu-du).norm()/du.norm()))
        torch.testing.assert_close(gu,du,rtol=.001,atol=1e-6)
        inner=(du[:,::2]*u[:,1::2]-du[:,1::2]*u[:,::2]).sum(1)
        grad=torch.stack([(inner*(b==i)).sum((1,2)) for i in range(4)],1)
        print("same pass",float((grad-ref).detach().abs().max()))
    torch.testing.assert_close(grad,ref,rtol=.001,atol=2e-6)
    torch.cuda.synchronize()
    t=time.time()
    for _ in range(3): f(y,r)
    torch.cuda.synchronize()
    print('ms/sample',1000*(time.time()-t)/(3*size))
with torch.cuda.stream(torch.cuda.Stream()):
    torch.manual_seed(7241)
    for kind,size in [('standard',87),('odd',87),('swin',29),('vae',6)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        check(kind,size)
