import guard
import numpy as np
from scipy.linalg import eigh, solve
from representation import normalized

P = np.array([.01,.1,.3,.5,.7,.9,.995])


def fit(X,Y,w,ridge=.001):
    """Participant-balanced Gaussian conditional mean with diagonal loading."""
    Xt = X.T*w
    return solve(Xt @ X + ridge*np.eye(X.shape[1]), Xt @ Y, assume_a='pos')


def losses(Y,w,A,miss,hit=None):
    out = []
    for code in [miss, np.c_[A,miss if hit is None else hit]]:
        Z = normalized(code,w)
        out.append(np.sum((Y-Z @ fit(Z,Y,w))**2,axis=1))
    return np.stack(out,axis=1)


def allocations(Y,X,ko,w,A):
    F,O = X[:,0],X[:,ko-1]
    f,o = (F>=0)*1.,(O>=0)*1.
    def relevance(code):
        return np.sum(((normalized(code,w).T*w) @ Y)**2,axis=1)
    order = np.argsort(relevance(o)-relevance(f))[::-1]
    code = f.copy()
    cases = [losses(Y,w,A,code)]
    for j in order:
        code[:,j] = o[:,j]
        cases.append(losses(Y,w,A,code))
    cases = np.stack(cases)
    train = np.einsum('bnk,n->bk',cases,w)
    risk = train @ np.stack([1-P,P])
    fixed = int(np.argmin(risk.mean(1)))
    return cases,losses(Y,w,A,F),fixed,risk.argmin(0),order


def bit_dp(values):
    """Exact maximizer of the separable training objective at 32 bits."""
    n,cols = values.shape
    dp = np.full((n+1,33),-np.inf)
    dp[0,0] = 0.
    for j in range(n):
        for b in range(cols):
            dp[j+1,b:] = np.maximum(dp[j+1,b:],dp[j,:33-b]+values[j,b])
    budget = 32
    bits = np.zeros(n,dtype=int)
    for j in reversed(range(n)):
        B = np.arange(min(cols,budget+1))
        bits[j] = np.argmax(dp[j,budget-B]+values[j,B])
        budget -= bits[j]
    assert budget == 0
    return bits


def product_code(Z,A,Y,w,p):
    # Ordinary uniform product quantization competes with modulo binning.
    # The same transmitted index is decoded under both availability states.
    pred = A @ fit(A,Z,w)
    residual = Y-A @ fit(A,Y,w)
    width = np.sqrt(w @ ((Z-pred)**2))
    def gains(code,arrived):
        z = code-w@code
        if arrived:
            z = z-A @ fit(A,z,w)
        return np.sum(((z.T*w) @ (residual if arrived else Y))**2,axis=1)/(w@(z*z)+1e-7)

    def candidate(b,modulo):
        levels = 2**b
        if modulo:
            step = 5*width/levels
            index = np.floor(Z/step) % levels
            center = index+.5
            def decode(prior):
                return (center+levels*np.rint((prior/step-center)/levels))*step
            return decode(0),decode(pred)
        step = (2 if b==1 else min(7.,2+b))/levels
        idx = np.clip(np.floor(Z/step)+levels/2,0,levels-1)
        return idx,idx

    values = np.zeros((Z.shape[1],7))
    use_bin = np.zeros_like(values,dtype=bool)
    for b in range(1,7):
        for modulo in [False,True]:
            c,d = candidate(b,modulo)
            gain = (1-p)*gains(c,False)+p*gains(d,True)
            take = gain>values[:,b]
            values[take,b] = gain[take]
            use_bin[take,b] = modulo
    bits = bit_dp(values)
    bins = use_bin[np.arange(len(bits)),bits]
    payload = []
    for b in range(1,7):
        for flag in [False,True]:
            mask = (bits==b)&(bins==flag)
            if mask.any():
                payload.append([code[:,mask] for code in candidate(b,flag)])
    miss,hit = [np.hstack(s) for s in zip(*payload)]
    return losses(Y,w,A,miss,hit),bits,bins


def classical(Y,X,A,w):
    """25-tap vector AR, then state-weighted conditional canonical coordinates."""
    H = X.reshape(len(X),-1)
    T = H.T*w
    S,B,C = T@H,T@Y,T@A
    V = A.T*w
    inv = solve(V@A+.001*np.eye(32),np.eye(32),assume_a='pos')
    Sc = S-C@inv@C.T
    Bc = B-C@inv@(V@Y)
    ridge = .015*np.eye(len(S))
    # Each column is a causal linear predictor filter. Compute the nonzero
    # generalized eigenvectors through the smaller dual Gram matrix.
    for p in P:
        M = (1-p)*S+p*Sc+ridge
        L = np.c_[np.sqrt(1-p)*B,np.sqrt(p)*Bc]
        ar = solve(M,L,assume_a='pos')
        vals,vec = eigh(L.T@ar)
        W = ar@vec[:,::-1]
        Z = normalized(H@W,w)
        loss,bits,bins = product_code(Z,A,Y,w,p)
        energy = (W.reshape(25,32,-1)**2).sum(axis=1)
        mass = (energy / energy.sum(axis=0)) @ bits / 32
        # Secondary attribution: fraction of each transmitted coordinate's
        # variance unexplained by all lag-one observations.
        unexplained = w @ ((Z-X[:,0]@fit(X[:,0],Z,w))**2)
        yield loss,mass,dict(bits=bits.tolist(), modulo_bits=int(bits@bins),
                             lag_mass=mass.tolist(),innovation=float(unexplained@bits/32))
