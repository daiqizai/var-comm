"""All-mask evaluation and calibration-only policy choices."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linprog

from geometry import canonical, phi, predict
from theory import MASKS, PLUS, MINUS
from wire import (M, P, PB, CYCLIC, BASIC, KLT, encode, decode, arrival)

METRICS = ['cls_err','cls_brier','cls_nll','chamfer_sq']
WEIGHTS = np.array([PLUS,MINUS],float)
KSET = [k for k in KLT if 'PET' in k]
FIXED = BASIC+[PB]+KSET
FAMILIES = {'Spatial_Dual32':(M,P), 'Spatial_Cyclic':(M,CYCLIC),
            'Progressive_MSB_LSB':('Progressive_M','Progressive_P'),
            'Compressed_KLT':('KLT_M','KLT_P')}


def transmissions(name,q,f,wide,billed):
    if name==CYCLIC:
        return [encode(q,k,f,wide,billed,i) for k in (P,PB) for i in range(3)]
    return [encode(q,name,f,wide,billed)]


def init_worker(f):
    global model
    model=f


def evaluate_one(job):
    ref,q,y,policies=job
    tree=cKDTree(ref)
    clouds={}
    indices={}
    feats=[]
    cds=[]
    for key,(name,wide,billed) in policies.items():
        order=[]
        for packets in transmissions(name,q,model,wide,billed):
            ids=[]
            for mask in MASKS:
                pts,empty=decode(arrival(packets,mask),model)
                pts=canonical(pts)
                if not wide and name=='LowLoad_PET':
                    if mask.count('1')>=2:
                        assert np.array_equal(pts,canonical(q[:48])/127.5-1)
                    elif mask.count('1')==1:
                        assert set(map(tuple,q[:16]/127.5-1))<=set(map(tuple,pts))
                code=(empty,pts.tobytes())
                if code not in clouds:
                    clouds[code]=len(feats)
                    feats.append(phi(pts))
                    cds.append(np.mean(tree.query(pts)[0]**2)+np.mean(cKDTree(pts).query(ref)[0]**2))
                ids.append(clouds[code])
            order.append(ids)
        indices[key]=order
    probs=predict(np.stack(feats),model)
    for (empty,_),i in clouds.items():
        if empty:
            probs[i]=model['prior']
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
    loss=np.column_stack([probs.argmax(1)!=y, ((probs-np.eye(10)[y])**2).sum(1),
                          -np.log(probs[:,y].clip(1e-300)),cds])
    return {k:loss[v].mean(0) for k,v in indices.items()}


def evaluate(data,f,locked=None):
    policies={n+suffix:(n,wide,False) for suffix,wide in [('',False),('_320B',True)] for n in FIXED}
    for name in ('LowLoad_M','LowLoad_P','LowLoad_PET'):
        policies[name]=(name,False,False)
    if locked:
        for i,n in enumerate(locked['primary']):
            policies['Billed_'+str(i)]=(n,False,True)
    jobs=[(*row,policies) for row in zip(*data)]
    rows=[]
    with ProcessPoolExecutor(4,initializer=init_worker,initargs=(f,)) as pool:
        for row in pool.map(evaluate_one,jobs,chunksize=3):
            rows.append(row)
            if len(rows)%50==0:
                print('All masks:',len(rows),'/',len(jobs),flush=True)
    losses={k:np.stack([r[k] for r in rows]) for k in policies}
    if locked:
        for i,n in enumerate(locked['primary']):
            assert np.array_equal(losses['Billed_'+str(i)],losses[n])
    return losses


def expected(losses,weights=WEIGHTS):
    return {k:np.einsum('sm,gml->gsl',weights,v) for k,v in losses.items()}


def state_errors(risks,names):
    return np.stack([risks[n][:,:,0].mean(0) for n in names])


def hull(risks,names):
    """Trace the nondominated two-risk lower envelope, solve equal-prior LP."""
    costs=state_errors(risks,names)
    lp=linprog(costs.mean(1), A_eq=np.ones((1,len(names))),b_eq=[1],method='highs')
    assert lp.success and abs(lp.fun-costs.mean(1).min())<1e-10
    vertices=[]
    for i in sorted(range(len(names)),key=lambda i:tuple(costs[i])):
        x,y=costs[i]
        if vertices and y>=vertices[-1][1]:
            continue
        while len(vertices)>=2:
            a,b,_=vertices[-2]
            d,e,_=vertices[-1]
            if (d-a)*(y-b)-(e-b)*(x-a)>1e-15:
                break
            vertices.pop()
        vertices.append((float(x),float(y),names[i]))
    return dict(vertices_plus_minus_name=vertices,objective=float(lp.fun),
                masses={k:float(w) for k,w in zip(names,lp.x) if w>0})


def calibrate(losses):
    r=expected(losses)
    def score(pair):
        return float(np.mean([r[n][:,i,0].mean() for i,n in enumerate(pair)]))
    def best(names):
        return min(names,key=lambda n:score((n,n)))
    wide=[n+'_320B' for n in FIXED]
    chosen=min(FAMILIES,key=lambda k:score(FAMILIES[k]))
    klt_other=min(['KLT_P',*KSET],key=lambda n:r[n][:,1,0].mean())
    return dict(Best_Fixed_DevCal=best(FIXED),Best_Fixed_320B=best(wide),
                Fixed_CompressedKLT_PET=best(KSET),
                Fixed_CompressedKLT_PET_320B=best([n+'_320B' for n in KSET]),
                primary_family=chosen,primary=FAMILIES[chosen],
                Adaptive_KLT_3rdMoment=['KLT_M',klt_other],
                statewise=[min(FIXED,key=lambda n:r[n][:,i,0].mean()) for i in range(2)],
                paired_cal_errors={k:score(v) for k,v in FAMILIES.items()},
                Fixed_ConvexHull_LP=hull(r,FIXED),
                cal_errors={k:v[:,:,0].mean(0).tolist() for k,v in r.items()})
