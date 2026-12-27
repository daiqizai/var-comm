"""Synthetic identifiability test. Run via ./run.sh part2a_algebraic_check.py.

For d>1 an invertible square W alone is insufficient. We measure all
coordinate and signed-pair squares so the rank-one Gram matrix is observable.
All inference uses received moments only. Truth is used solely for scoring.
"""
import json
from pathlib import Path
import numpy as np


def grid():
    v=np.arange(256).reshape(16,16)
    src=np.r_[v[:,:-1].ravel(),v[:-1].ravel(),v[:-1,:-1].ravel(),v[:-1,1:].ravel()]
    dst=np.r_[v[:,1:].ravel(),v[1:].ravel(),v[1:,1:].ravel(),v[1:,:-1].ravel()]
    return src,dst


def components(i,j,mask):
    parent=np.arange(256)
    def root(k):
        while parent[k]!=k:
            k=parent[k]
        return k
    for u,v in zip(i[mask],j[mask]):
        parent[root(u)]=root(v)
    return len(set(root(k) for k in range(256)))


def sign(x):
    return np.where(x<0,-1.,1.)


def trial(seed,d=4):
    rng=np.random.default_rng(seed)
    a,b=rng.standard_normal((2,256,d))
    D=a-b
    i,j=grid()
    eye=np.eye(d)
    r,c=np.triu_indices(d,1)
    W=np.vstack([eye,(eye[r]+eye[c])/np.sqrt(2),(eye[r]-eye[c])/np.sqrt(2)])
    w=eye[0]
    S=a+b
    Q=(a@W.T)**2+(b@W.T)**2
    C=(a[i]@w)*(a[j]@w)+(b[i]@w)*(b[j]@w)
    target_q=(D@W.T)**2
    target_e=(D[i]@w)*(D[j]@w)
    mask=abs(target_e)>1e-12
    connected=components(i,j,mask)
    cut=components(i,j,mask & ((i%16<8)==(j%16<8)))
    assert connected==1 and cut==2
    # Two different local deltas with identical coordinate squares.
    alternative=D.copy()
    alternative[:,0]*=-1
    assert np.array_equal(alternative**2,D**2) and np.all(np.any(alternative!= -D,axis=1))
    assert not np.allclose(alternative,D) and not np.allclose(alternative,-D)
    noise=[rng.standard_normal(x.shape) for x in (S,Q,C)]
    rows={}
    for snr in [None,0,5,10,15,20,40]:
        sigma=0. if snr is None else 10**(-snr/20)
        s,q,e=[x+sigma*z for x,z in zip((S,Q,C),noise)]
        # Unit W rows imply variance sigma^2 in each projected sum.
        t=2*q-(s@W.T)**2+sigma**2
        p=2*e-(s[i]@w)*(s[j]@w)
        gram=np.zeros((256,d,d))
        gram[:,np.arange(d),np.arange(d)]=t[:,:d]
        gram[:,r,c]=gram[:,c,r]=(t[:,d:d+len(r)]-t[:,d+len(r):])/2
        eig,V=np.linalg.eigh(gram)
        local=V[:,:,-1]*np.sqrt(np.maximum(0,eig[:,-1:]))
        # Signed normalized adjacency. No true sign or anchor is used.
        proj=local@w
        weights=p*proj[i]*proj[j]
        A=np.zeros((256,256))
        A[i,j]=A[j,i]=weights
        scale=np.maximum(abs(A).sum(1),1e-16)**(-0.5)
        signs=sign(np.linalg.eigh(scale[:,None]*A*scale[None,:])[1][:,-1])
        est=local*signs[:,None]
        est*=sign((est*D).sum())
        same=sign((local*D).sum(1))
        mismatches=(est*D).sum(1)<0
        mse=((s-S)**2+(est-D)**2).mean()/4
        if snr is None:
            assert abs(est-D).max()<1e-9 and abs(p-target_e).max()<1e-10
            assert abs(t-target_q).max()<1e-10 and not mismatches.any()
        rows['noiseless' if snr is None else str(snr)]=dict(
            max_quad_abs_error=float(abs(t-target_q).max()),
            max_edge_abs_error=float(abs(p-target_e).max()),
            local_delta_rmse=float(np.sqrt(((local*same[:,None]-D)**2).mean())),
            edge_sign_error=float((sign(weights)!=same[i]*same[j]).mean()),
            site_swap_rate=float(mismatches.mean()),
            global_delta_rmse=float(np.sqrt(((est-D)**2).mean())),
            pair_rmse=float(np.sqrt(mse)),all_sites_aligned=float(not mismatches.any()))
    return rows


def check(n=32):
    trials=[trial(1031+k) for k in range(n)]
    summary={key:{metric:float((np.max if metric.startswith('max_') else np.mean)
                               ([row[key][metric] for row in trials]))
                  for metric in trials[0][key]} for key in trials[0]}
    return dict(grid=[16,16],trials=n,seeds=[1031,1030+n],dimension=4,quadratic_rows=16,
                edges=len(grid()[0]),log2_assignments=dict(local=256,connected=1,vertical_cut=2),
                square_W_counterexample=True,
                noise='independent raw scalar Gaussian SD 10^(-dB/20); no codeword normalization',
                summary=summary)



def learned_frame_check(weights,seed=1709):
    """Exact arithmetic idea for a square W. Use all edges to check for consistency.

    Fix the first projected sign positive, leaving 512 candidates per site.
    An edge magnitude constrains both endpoint candidate indices. A sorted
    search over the second endpoint avoids constructing 512x512 products.
    """
    rng=np.random.default_rng(seed)
    a,b=rng.standard_normal((2,256,10))
    S,D=a+b,a-b
    W,V=np.split(weights/np.linalg.norm(weights,axis=1,keepdims=True),[10])
    inv=np.linalg.inv(W)
    projected=D@W.T
    indices=(1<<np.arange(9))
    true_idx=((projected[:,1:]*projected[:,:1]<0)*indices).sum(1)
    patterns=np.ones((512,10))
    patterns[:,1:]=1-2*((np.arange(512)[:,None]&indices)>0).astype(float)
    i,j=grid()
    kinds=np.repeat(np.arange(4),[240,240,225,225])
    Q=(a@W.T)**2+(b@W.T)**2
    def product(x):
        f=x@V.T
        return f[i,kinds]*f[j,kinds]
    C=product(a)+product(b)
    z1,z2,z3=[rng.normal(size=v.shape) for v in (S,Q,C)]
    result=dict(seed=seed,condition_number=float(np.linalg.cond(W)),
                min_abs_mixing_coefficient=float(abs(V@inv).min()),cases={})
    for snr in [None,20]:
        sigma=0. if snr is None else .1
        s=S+sigma*z1
        amp=np.sqrt(np.maximum(2*(Q+sigma*z2)-(s@W.T)**2+sigma**2,0))
        cand=(amp[:,None,:]*patterns)@inv.T
        anchors=cand@V.T
        p=2*(C+sigma*z3)-product(s)
        recovered=[]
        second=[]
        for u,v,k,t in zip(i,j,kinds,abs(p)):
            left=abs(anchors[u,:,k])
            right=abs(anchors[v,:,k])
            order=right.argsort()
            pos=np.searchsorted(right[order],t/np.maximum(left,1e-30))
            # For each left endpoint retain its two nearest distinct products.
            neighbors=pos[:,None]+np.arange(-2,2)
            valid=(neighbors>=0)&(neighbors<512)
            right_ids=order[neighbors.clip(0,511)]
            err=abs(left[:,None]*right[right_ids]-t)
            err[~valid]=np.inf
            l,r=np.unravel_index(err.argmin(),err.shape)
            recovered.append([l,right_ids[l,r]])
            second.append(np.partition(err.ravel(),1)[1])
        uidx,vidx=np.array(recovered).T
        rate=((uidx==true_idx[i])&(vidx==true_idx[j])).mean()
        entry=dict(edge_exact_both_candidates=float(rate),min_runner_up_abs_residual=float(min(second)))
        if snr is None:
            # Check that all edges agree on a single representative per vertex.
            idx=np.empty(256,dtype=int)
            idx[i],idx[j]=uidx,vidx
            assert np.array_equal(idx[i],uidx) and np.array_equal(idx[j],vidx)
            local=cand[np.arange(256),idx]
            relation=sign(p*product(local))
            adj=[[] for _ in range(256)]
            for u,v,t in zip(i,j,relation):
                adj[u].append((v,t))
                adj[v].append((u,t))
            orient=np.zeros(256)
            orient[0]=1
            todo=[0]
            while todo:
                u=todo.pop()
                for v,t in adj[u]:
                    if orient[v]==0:
                        orient[v]=orient[u]*t
                        todo.append(v)
                    assert orient[v]==orient[u]*t
            est=local*orient[:,None]
            entry['max_global_delta_error']=float(abs(est*sign((est*D).sum())-D).max())
            assert entry['max_global_delta_error']<1e-8 and rate==1
        result['cases']['noiseless' if snr is None else '20']=entry
    return result


def all_checks():
    result=check()
    checkpoint=Path(__file__).resolve().parent/'checkpoints'/'MomentMAC_Full.pt'
    if checkpoint.exists():
        import torch
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True)['net']['w']
        result['learned_10_10_4_ideal']=learned_frame_check(weights.double().numpy())
    return result


if __name__=='__main__':
    result=all_checks()
    out=Path(__file__).resolve().parent/'cache'
    out.mkdir(exist_ok=True)
    data=json.dumps(result,indent=2,allow_nan=False)
    (out/'algebraic.json').write_text(data+'\n')
    print(data)
