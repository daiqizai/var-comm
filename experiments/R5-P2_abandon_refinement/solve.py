"""Integer formulation using unordered decoder pairs and prefix multiplicities."""
import seal
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
import time, warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')

class Model:
    def __init__(self):
        self.ub=[]; self.integrality=[]; self.rows=[]; self.cols=[]; self.values=[]; self.rhs=[]
    def var(self,shape,integer=True,limit=1):
        n=int(np.prod(shape))
        ix=np.arange(len(self.ub),len(self.ub)+n)
        self.ub.extend([limit]*n); self.integrality.extend([int(integer)]*n)
        return ix.reshape(shape)
    def le(self,rhs,*terms):
        for coef,ix in terms:
            ix=np.atleast_1d(ix).ravel()
            self.rows.extend([len(self.rhs)]*len(ix))
            self.cols.extend(ix)
            self.values.extend([coef]*len(ix))
        self.rhs.append(rhs)
    def run(self,obj,limit=20):
        A=coo_matrix((self.values,(self.rows,self.cols)),shape=(len(self.rhs),len(self.ub))).tocsc()
        res=milp(-obj,integrality=self.integrality,bounds=Bounds(0,self.ub),
                 constraints=LinearConstraint(A,-np.inf,self.rhs),
                 options=dict(mip_rel_gap=1e-8,threads=1,time_limit=limit,random_seed=31))
        if res.x is None: raise RuntimeError(res.message)
        return res

def choose(x,A,B,alpha,beta):
    a,b=np.nonzero(x)
    val=alpha*A[:,None,a]+beta*B[None,:,b]
    k=val.round(11).argmax(2)
    return np.stack([A[np.arange(len(A))[:,None],a[k]],B[np.arange(len(B))[None,:],b[k]]])

def solve(C,A,B,P,L,alpha,beta,exact=True,limit=20,book=None):
    start=time.monotonic()
    m,n=C.shape
    if m*n<=P*L and m*((n+L-1)//L)<=P:
        if book is not None: book[:]=True
        return np.ones((2,m,n)),dict(method='full',status='analytic',gap=0,seconds=0)
    model=Model()
    x=model.var((m,n))
    k=model.var(m,limit=min(P,(n+L-1)//L))
    model.le(P,(1,k)); model.le(P*L,(1,x))
    for i in range(m):
        model.le(0,(1,x[i]),(-L,k[i]))
        model.le(0,(1,k[i]),(-1,x[i]))
    if exact:
        # Utility = min(w)*both + max(wA*prefix_present, wB*leaf_present).
        y=model.var(m); z=model.var(n)
        model.le(P,(1,y)); model.le(P*L,(1,z))
        for i in range(m):
            model.le(0,(1,y[i]),(-1,k[i]))
            model.le(0,(1,k[i]),(-model.ub[k[i]],y[i]))
            for j in range(n):
                model.le(0,(1,x[i,j]),(-1,y[i]))
                model.le(0,(1,x[i,j]),(-1,z[j]))
        for j in range(n):
            model.le(0,(1,z[j]),(-1,x[:,j]))
        either=model.var((m,n),False)
        for i,j in zip(*np.nonzero(C)):
            model.le(0,(1,either[i,j]),(-1,y[i]),(-1,z[j]))
        obj=np.zeros(len(model.ub))
        obj[x]=obj[either]=min(alpha,beta)*C
        obj[y]=max(0,alpha-beta)*C.sum(1)
        obj[z]=max(0,beta-alpha)*C.sum(0)
    else:
        # Layer cake of the best score covered by any active pair.
        terms=[]
        for i,j in zip(*np.nonzero(C)):
            s=(alpha*A[i,:,None]+beta*B[j,None,:]).round(11)
            prev=0
            for h in np.unique(s):
                if h>0:
                    v=model.var(1,False)[0]
                    model.le(0,(1,v),(-1,x[s>=h]))
                    terms.append((v,(h-prev)*C[i,j]))
                prev=h
        obj=np.zeros(len(model.ub))
        for v,c in terms: obj[v]=c
    res=model.run(obj,limit)
    active=res.x[x]>.5
    if book is not None: book[:]=active
    assert ((active.sum(1)+L-1)//L).sum()<=P
    scores=choose(active,A,B,alpha,beta)
    achieved=np.sum(C*(alpha*scores[0]+beta*scores[1]))
    assert abs(achieved+res.fun)<1e-5
    return scores,dict(method='HiGHS',status=res.status,message=res.message,gap=res.mip_gap,
                       seconds=time.monotonic()-start,primal=-res.fun,dual=-res.mip_dual_bound,
                       nodes=res.mip_node_count)
