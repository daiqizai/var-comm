"""EOS-80. Last dimension is always block ordered [S, theta] or [r, pi]."""
import numpy as np
from scipy.interpolate import PchipInterpolator

I,J=np.triu_indices(100,1)
GRID=np.arange(10.,1001.,10.)
TR,TC=.020,.002
RW=(-.157406,.06793952,-.009095290,.0001001685,-1.120083e-6,6.536332e-9)
A=(.824493,-.0040899,7.6438e-5,-8.2467e-7,5.3875e-9)
B=(-.00572466,.00010227,-1.6546e-6)
D=.00048314

def eos80_adiabatic_lapse_rate(s: np.ndarray, t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Bryden (1973) / UNESCO (1983) adiabatic lapse rate ATG(S, T, P) in degC/dbar."""
    ds = s - 35.0
    a0 = 3.5803e-5 + 8.5258e-6 * t - 6.8360e-8 * (t ** 2) + 6.6228e-10 * (t ** 3)
    b0 = ds * (1.8932e-6 - 4.2393e-8 * t)
    c0 = p * (
        1.8741e-8
        - 6.7795e-10 * t
        + 8.7330e-12 * (t ** 2)
        - 5.4481e-14 * (t ** 3)
        + ds * (-1.1351e-10 + 2.7759e-12 * t)
    )
    d0 = (p ** 2) * (-4.6206e-13 + 1.8676e-14 * t - 2.1687e-16 * (t ** 2))
    return a0 + b0 + c0 + d0


def eos80_potential_temp(s: np.ndarray | float, t: np.ndarray | float, p: np.ndarray | float, pr: float = 0.0) -> np.ndarray:
    """Fofonoff (1977) / UNESCO (1983) 4th-order Runge-Kutta potential temperature theta(S, T, P, Pr)."""
    s_arr = np.asarray(s)*1.
    t_arr = np.asarray(t)*1.
    p_arr = np.asarray(p, dtype=np.float64)
    h = pr - p_arr
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t_arr, p_arr)
    t1 = t_arr + 0.5 * xk
    q1 = xk
    p_mid = p_arr + 0.5 * h
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t1, p_mid)
    t2 = t1 + 0.29289322 * (xk - q1)
    q2 = 0.58578644 * xk + 0.121320344 * q1
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t2, p_mid)
    t3 = t2 + 1.707106781 * (xk - q2)
    q3 = 3.414213562 * xk - 4.121320344 * q2
    p_end = p_arr + h
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t3, p_end)
    return t3 + (xk - 2.0 * q3) / 6.0

theta=eos80_potential_temp

def diff(c):
    return tuple(i*x for i,x in enumerate(c) if i)

R1,A1,B1=map(diff,(RW,A,B))
R2,A2,B2=map(diff,(R1,A1,B1))

def poly(t,c):
    v=c[-1]
    for k in reversed(c[:-1]):
        v=v*t+k
    return v

def sigma(s,t):
    # Subtract 1000 from the constant before evaluation to avoid cancellation.
    return poly(t,RW)+s*(poly(t,A)+np.sqrt(s)*poly(t,B)+D*s)

def rho(s,t,p=0):
    assert p==0
    return 1000+sigma(s,t)

def grad(s,t):
    z=np.sqrt(s)
    return (poly(t,A)+1.5*z*poly(t,B)+2*D*s,
            poly(t,R1)+s*(poly(t,A1)+z*poly(t,B1)))

def hessian(s,t):
    z=np.sqrt(s)
    st=poly(t,A1)+1.5*z*poly(t,B1)
    return np.array([[.75*poly(t,B)/z+2*D,st],
                     [st,poly(t,R2)+s*(poly(t,A2)+z*poly(t,B2))]])

def split(x):
    return x[...,:100],x[...,100:]

def join(s,t):
    return np.concatenate((s,t),axis=-1)

def reference(y):
    s,t=[a.mean() for a in split(y)]
    b,dt=grad(s,t)
    assert b>0 and dt<0
    return s,t,-dt,b

def coordinates(y,ref):
    s0,t0,a,b=ref
    s,t=split(y)
    return join(sigma(s,t),b*(s-s0)+a*(t-t0))

def inverse(x,ref):
    s0,t0,a,b=ref
    r,pi=split(x)
    pi=np.clip(pi,b*(2-s0)+a*(-2.5-t0),b*(42-s0)+a*(38-t0))
    base=s0+pi/b
    lo=np.maximum(-2.5,t0+(base-42)*b/a)
    hi=np.minimum(38.,t0+(base-2)*b/a)
    t=np.clip(t0+(pi+sigma(s0,t0)-r)/(2*a),lo,hi)
    for _ in range(12):
        s=base-(a/b)*(t-t0)
        e=sigma(s,t)-r
        ds,dt=grad(s,t)
        # Bound the Newton step by both the bracket and a trust radius.
        new=np.clip(t+np.clip(e/(ds*a/b-dt),-12,12),lo,hi)
        lo=np.where(e>0,t,lo)
        hi=np.where(e<0,t,hi)
        t=new
    bad=np.abs(sigma(base-a/b*(t-t0),t)-r)>2e-13
    if bad.any():
        l,h=lo[bad],hi[bad]
        z,target=base[bad],r[bad]
        for _ in range(50):
            u=(l+h)/2
            up=sigma(z-a/b*(u-t0),u)>target
            l,h=np.where(up,u,l),np.where(up,h,u)
        t[bad]=(l+h)/2
    return join(np.clip(base-a/b*(t-t0),2,42),t)

def midpoint(v):
    return (v[...,I]+v[...,J])/2

def tasks(y):
    s,t=split(y)
    r=sigma(s,t)
    return r,sigma(midpoint(s),midpoint(t))-midpoint(r)

def loss(y,hat):
    return sum(.5*np.mean(((v-u)/tau)**2,axis=-1)
               for u,v,tau in zip(tasks(y),tasks(hat),(TR,TC)))

def quadratic_error(y):
    s,t=split(y)
    h=hessian(midpoint(s),midpoint(t))
    ds,dt=s[I]-s[J],t[I]-t[J]
    return np.linalg.norm(tasks(y)[1]+(h[0,0]*ds**2+2*h[0,1]*ds*dt+h[1,1]*dt**2)/8)

def jacobian(y,ref=None):
    """Four nonzeros per row. Without ref return physical derivatives."""
    s,t=split(y)
    gs,gt=grad(s,t)
    ms,mt=grad(midpoint(s),midpoint(t))
    k=np.stack((I,J))
    u,v=(ms-gs[k])/2,(mt-gt[k])/2
    if ref is not None:
        a,b=ref[2:]
        det=gs[k]*a-gt[k]*b
        u,v=(u*a-v*b)/det,(v*gs[k]-u*gt[k])/det
    return np.vstack((u,v)).T

IDX=np.stack((I,J,I+100,J+100),axis=1)
PAIRS=(IDX[:,:,None]*200+IDX[:,None,:]).ravel()

def information(y,ref):
    w=jacobian(y,ref)
    g=np.bincount(PAIRS,(w[:,:,None]*w[:,None,:]).ravel(),minlength=40000)
    g=g.reshape(200,200)/(9900*TC**2)
    g[np.arange(100),np.arange(100)]+=1/(200*TR**2)
    return g

def check_information(y,ref):
    x=coordinates(y,ref)
    h=1e-4
    def f(sign):
        r,c=tasks(inverse(x+sign*h*np.eye(200),ref))
        return join(r/(np.sqrt(200)*TR),c/(np.sqrt(9900)*TC))
    j=(f(-2)-8*f(-1)+8*f(1)-f(2))/(12*h)
    w=information(y,ref)
    return np.linalg.norm(w-j@j.T)/np.linalg.norm(w)

def pchip_weights(p,y):
    """Derivative of the active PCHIP branch, including slope limiters."""
    h=np.diff(p)
    slopes=np.diff(y)/h
    n=len(y)
    jac=np.zeros((n,n))
    rows=np.arange(n-1)
    def add(i,j,f):
        jac[i,j]-=f/h[j]
        jac[i,j+1]+=f/h[j]
    i=1+np.flatnonzero(slopes[1:]*slopes[:-1]>0)
    u,v=2*h[i]+h[i-1],h[i]+2*h[i-1]
    d=u*slopes[i]+v*slopes[i-1]
    add(i,i-1,(u+v)*u*(slopes[i]/d)**2)
    add(i,i,(u+v)*v*(slopes[i-1]/d)**2)
    for i,j,k in [(0,0,1),(n-1,n-2,n-3)]:
        b=-h[j]/(h[j]+h[k])
        a=1-b
        m=a*slopes[j]+b*slopes[k]
        if np.sign(m)!=np.sign(slopes[j]):
            continue
        if np.sign(slopes[j])!=np.sign(slopes[k]) and abs(m)>3*abs(slopes[j]):
            a,b=3,0
        add(i,j,a)
        add(i,k,b)
    k=np.clip(np.searchsorted(p,GRID)-1,0,len(rows)-1)
    z=((GRID-p[k])/h[k])[:,None]
    w=h[k,None]*(z*(1-z)**2*jac[k]+z**2*(z-1)*jac[k+1])
    w[np.arange(100),k]+=(1-3*z*z+2*z**3).ravel()
    w[np.arange(100),k+1]+=(3*z*z-2*z**3).ravel()
    return w

def interpolate(raw,noise=False):
    p,s,t,se,te=raw
    th=theta(s,t,p)
    y=join(*(PchipInterpolator(p,v,extrapolate=False)(GRID) for v in (s,th)))
    assert np.isfinite(y).all()
    if not noise:
        return y
    # Complex-step derivatives of the full adiabatic integrator.
    ds=theta(s+1e-20j,t,p).imag*1e20
    dt=theta(s,t+1e-20j,p).imag*1e20
    ws,wt=pchip_weights(p,s),pchip_weights(p,th)
    factor=np.block([[ws*se,np.zeros_like(ws)],[wt*(ds*se),wt*(dt*te)]])
    return y,factor@factor.T

def noise_floors(y,cov):
    g=np.array(grad(*split(y))).T
    k=np.stack((np.arange(100),100+np.arange(100)),axis=1)
    def propagate(j,idx):
        sub=cov[idx[:,:,None],idx[:,None,:]]
        return np.sqrt(np.maximum(0,np.einsum('ni,nij,nj->n',j,sub,j)))
    return propagate(g,k),propagate(jacobian(y),IDX)
