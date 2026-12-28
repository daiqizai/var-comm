"""Exact finite channel expectation and document-level intervention."""
from itertools import permutations
import numpy as np
from coding import MASKS, EDGES, VISIBLE, cache_masks

CHANNELS = {'A':.9,'B':.1}
NAT, FIX, SHUF, MDS, DUP, ADAPT, ORACLE = METHODS = [
    'Fixed-Natural','Fixed-Best-Dev','Shuffled-Channel-q','MDS-(4,2)-HalfRate',
    'Diagonal-Duplication','CoSurvival-Adaptive','Oracle-Mask']
ORIENT = ['Horizontal','Vertical','Geometry-Matched-Random']
METRICS = ['recovery','expected_pairs','binding','visible_binding','hard_binding']
IDENTITY = (0,1,2,3)
TRANSPOSE = (0,2,1,3)


def channel(q):
    p = np.array([q/2,(1-q)/2,0.,0.,(1-q)/2,q/2])
    incidence = np.array([[i in m for i in range(4)] for m in MASKS])
    assert np.allclose(p @ incidence,.5) and p.sum() == 1
    return p


def adaptive(q):
    """Public statistic only. Output gives the entity at each packet slot."""
    return IDENTITY if q >= .5 else TRANSPOSE


def transport(perm):
    """Physical mask -> recovered source mask."""
    return [MASKS.index(tuple(sorted((perm[i],perm[j])))) for i,j in MASKS]


def fixed_on_fit(prob,weights):
    # Exhaust all placements under a balanced channel prior. Prefer H on ties.
    gain = (prob[:,:2]-.5).T @ weights / weights.sum()/2
    values = VISIBLE[:,:2] @ gain
    law = (channel(.9)+channel(.1))/2
    return max(permutations(range(4)), key=lambda p: round(law @ values[transport(p)],14))


def policies(q, fixed):
    # Each row is a physical survivor mask. Column 6 = all four at half rate.
    base = np.eye(7)[:6]
    h,v = base[transport(IDENTITY)],base[transport(TRANSPOSE)]
    mds = np.zeros_like(base)
    mds[:,6] = 1.
    # Pair 1 on diagonals (1,4) and (2,3), respectively Q and A.
    # Pair 2 with equal pre-shared probability. Diagonal masks see one entity.
    dup = np.zeros_like(base)
    for i,m in enumerate(MASKS):
        if m in [(0,3),(1,2)]:
            dup[i,2] = 1.  # one entity, hence no observable edge
        else:
            dup[i,[0,5]] = .5
    oracle = np.zeros_like(base)
    oracle[:,[0,5]] = .5  # route either intended pair into the known survivor slots
    maps = {NAT:h, FIX:base[transport(fixed)], SHUF:(h+v)/2, MDS:mds, DUP:dup,
            ADAPT:base[transport(adaptive(q))], ORACLE:oracle}
    assert all(np.allclose(a.sum(axis=1),1) for a in maps.values())
    return {name:channel(q) @ mat for name,mat in maps.items()}


def utility(scores, vertical):
    """Scores [episodes,7,4] are frozen before labels are assigned."""
    target = np.where(vertical[:,None], [0,0,1,1], [1,1,0,0])[:,None,:]
    expected = (target*scores).sum(2)
    correct = np.where(target,scores,1-scores)
    binding = correct.mean(2)
    hard = (.5+.5*np.sign(correct-.5)).mean(2)
    n = np.r_[VISIBLE.sum(1),4]
    visible = .5+(correct-.5).sum(2)/np.maximum(n,1)
    return np.stack((expected/2,expected,binding,visible,hard),axis=-1)


def evaluate(name, rate, fold, docs, sizes, random_v, full, half, fixed, archive):
    six = cache_masks(full)
    scores = np.concatenate((six,half[:,None,:]),axis=1)
    assert np.allclose(scores[:,[2,3]],.5)
    offsets = np.r_[0,np.cumsum(sizes)[:-1]]
    archive[f'{name}_{fold}_{rate}'] = scores
    outputs = []
    for orientation,vertical in zip(ORIENT, [np.zeros(len(full),bool),np.ones(len(full),bool),random_v]):
        u = utility(scores,vertical)
        means = np.add.reduceat(u,offsets,axis=0)/np.asarray(sizes)[:,None,None]
        d = means[:,0]+means[:,5]-means[:,1]-means[:,4]
        for ch,q in CHANNELS.items():
            for method,law in policies(q,fixed).items():
                val = np.einsum('m,dmk->dk',law,means)
                for i,doc in enumerate(docs):
                    outputs.append([name,doc,fold,sizes[i],rate,orientation,ch,method,
                                    *val[i],d[i,0],d[i,2],4*rate,2*rate])
    return outputs
