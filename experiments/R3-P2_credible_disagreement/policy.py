"""Bayes decision tables. All fitting consumes only held-out calibration bits."""
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar

P = [.48,.44,.38,.30,.20,.10,.02]
METHODS = ['Local-Only','Unverified-Bayes','State-Blind','Blind-Matched',
           'Hard-Majority-Naive','Temp-Calibrated-Confidence','Channel-Aware','Local-Unverified']
BITS = np.indices((2,)*4).reshape(4,-1)
Y,L,X,V = BITS


def encode(bits):
    return np.array([8,4,2,1]) @ bits


def joint(bits):
    return np.bincount(encode(bits),minlength=16)/bits.shape[1]


def channel(n):
    weight = np.array([i.bit_count() for i in range(2**n)])
    distance = np.stack([weight,n-weight])
    p = np.array(P)[:,None,None]
    w = p**distance*(1-p)**(n-distance)
    assert np.allclose(w.sum(-1),1,rtol=0,atol=1e-14)
    return w, (weight>n//2).astype(int)


def masses(j, w):
    # P(p rescaled to one, L, R, Y, V) in each state
    return np.einsum('ylxv,sxr->slryv', j.reshape((2,)*4), w)


def costs(task):
    # Y=1 is OOS. False acceptance costs 1, false rejection 1/10.
    return np.array([.1 if task=='oos' else 1., 1.])


def decisions(a, loss, oracle):
    mass = a.sum((-2,-1))
    denom = np.where(mass>0,mass,1)
    error = a.sum(-1)*loss
    pred = (error[...,1]>error[...,0]).astype(int)
    vloss = (a[...,0,1]*loss[0]+a[...,1,0]*loss[1])*(not oracle)
    advantage = (error.min(-1)-vloss)/denom
    return pred, advantage, mass


def match(gain, mass, budget):
    # Fractional knapsack, randomize uniformly across ties.
    q = np.zeros_like(gain)
    remaining = budget
    for u in np.unique(gain.round(13))[::-1]:
        at = gain.round(13)==u
        size = mass[at].sum()
        if size:
            q[at] = min(1,max(0,remaining/size))
            remaining -= size*q[at][0]
    assert abs((mass*q).sum()-budget)<1e-12
    return q


def temperature(bits, n):
    # Cross-fit blind posteriors, minimize expected log loss on held-out cells.
    w = channel(n)[0].mean(0,keepdims=True)
    perm = np.random.default_rng(42).permutation(bits.shape[1])
    logits, weights = [], []
    for part in np.array_split(perm,5):
        a = masses(joint(np.delete(bits,part,axis=1)),w).sum(-1)
        odds = np.log((a[...,1]+1e-10)/(a[...,0]+1e-10))
        logits.append(odds)
        weights.append(masses(joint(bits[:,part]),w).sum(-1)*len(part))
    def objective(t):
        z = np.array(logits)/t
        return (weights*np.stack([np.logaddexp(0,z),np.logaddexp(0,-z)],-1)).sum()
    return float(minimize_scalar(objective,bounds=(.1,10),method='bounded').x)


def make_policy(j, task, n, c, oracle, temp):
    w, majority = channel(n)
    loss = costs(task)
    a = masses(j,w)
    blind = a.mean(0,keepdims=True)
    local = blind.sum(2,keepdims=True)
    hard = np.stack([a[:,:,majority==h].sum(2) for h in range(2)],2)[:,:,majority]
    pred, u, mass = decisions(a,loss,oracle)
    blind_pred, gain, freq = decisions(blind,loss,oracle)
    local_pred, local_gain, _ = decisions(local,loss,oracle)
    hard_pred, hard_gain, _ = decisions(hard,loss,oracle)
    budget = float((mass*(u>c)).sum()/len(P))
    matched = match(gain, freq, budget)
    # Temperature baseline uses blind confidence with a single unconditional V cost.
    posterior = blind[...,1,:].sum(-1)/np.maximum(freq,1e-30)
    prob = expit(logit(posterior.clip(1e-10,1-1e-10))/temp)
    t0, t1 = prob*loss[1], (1-prob)*loss[0]
    avg_v = float(j @ ((Y!=V)*loss[Y]))*(not oracle)
    choices = [(local_pred,local_gain>c), (pred,0), (blind_pred,gain>c),
               (blind_pred,matched), (hard_pred,hard_gain>c),
               (t0>t1,np.minimum(t0,t1)>c+avg_v), (pred,u>c), (local_pred,0)]
    rules = np.array([[np.broadcast_to(z,u.shape) for z in pair] for pair in choices],float)
    return dict(rules=rules,temperature=temp,budget=budget,blind_value=gain,
                blind_mass=freq,aware_value=u)


def integrate(policy, task, n, c, oracle):
    """Per-method, state, YLXV cell, metric. No actual V in decision inputs."""
    w = channel(n)[0][:,X,:]
    pred, q = (
        policy['rules'][:,0][:,:,L,:],policy['rules'][:,1][:,:,L,:])
    verify = (q*w).sum(-1)
    err = ((pred!=Y[:,None])*(1-q)*w).sum(-1) + verify*(Y!=V)*(not oracle)
    risk = err*costs(task)[Y]+c*verify
    return np.stack([verify,err,risk],-1)


def select(bits):
    j = joint(bits)
    # Price just above the best local-only value of verification for either L.
    _, u, _ = decisions(masses(j,np.ones((1,2,1))),costs('balanced'),False)
    c = float(np.clip(round(float(u.max())+.025,2),.10,.35))
    metrics = []
    for n in (3,5):
        pol = make_policy(j,'balanced',n,c,False,1.)
        metrics.append(np.einsum('msbk,b->msk',integrate(pol,'balanced',n,c,False),j))
    t = np.array(metrics)
    delta = t[:,7,:,1]-t[:,1,:,1]
    gains = t[:,0,:,2]-t[:,6,:,2]
    ok = np.max(abs(delta),0)<.005
    candidates = list(range(1,len(P)-1))
    # Maximize worst-code local risk reduction among equivalent points.
    # If none qualify, minimize maximum departure from zero. Earlier p breaks ties.
    feasible = [s for s in candidates if ok[s]]
    star = (max(feasible,key=lambda s:gains[:,s].min()) if feasible else
            min(candidates,key=lambda s:abs(delta[:,s]).max()))
    peaks = [int(np.argmax(row[1:-1]))+1 for row in t[:,6,:,0]]
    return dict(c=c,star=star,p_star=P[star],peak_indices=peaks,
                peak_p=[P[s] for s in peaks],cal_accuracy_gain=delta,
                cal_risk_gain=gains,cal_rates=t[:,6,:,0])
