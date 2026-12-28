"""Fixed-width source codes, GF(4) erasure coding and receiver scoring."""
from itertools import combinations
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MASKS = list(combinations(range(4), 2))
# Candidate Q-to-A edges in H then V order, directed by the checkerboard roles.
EDGES = [(0,1),(3,2),(0,2),(3,1)]
VISIBLE = np.array([[set(m) == set(e) for e in EDGES] for m in MASKS])
GEN = [(1,0),(0,1),(1,1),(1,2)]
# Integers represent coefficients of 1 and x in GF(2)[x]/(x^2+x+1).
MUL = np.array([[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]],np.uint8)
INV = [None,1,3,2]


def erasure_roundtrip(bits, episodes, rate):
    """Encode the actual half-rate entity bits and check all six decodings."""
    source = bits[episodes].reshape(-1, 2, rate//2, 2)
    a,b = (2*source[...,0]+source[...,1]).transpose(1,0,2)
    blocks = [MUL[i,a] ^ MUL[j,b] for i,j in GEN]
    assert all(2*packet.shape[1] == rate for packet in blocks)
    for i,j in MASKS:
        x,y = GEN[i]
        u,v = GEN[j]
        inv = INV[int(MUL[x,v] ^ MUL[y,u])]
        r,s = blocks[i], blocks[j]
        aa = MUL[inv,MUL[v,r] ^ MUL[y,s]]
        bb = MUL[inv,MUL[u,r] ^ MUL[x,s]]
        assert np.array_equal(aa,a) and np.array_equal(bb,b)
    return len(episodes)*6


def project(raw, fit, roles, seed, text=False):
    """Fit only to training entities. Separate lexical spaces for names and prices."""
    if text:
        z = np.zeros((len(roles),16))
        for role in (2,3):
            rows = np.flatnonzero(roles == role)
            train = np.isin(rows,fit)
            v = TfidfVectorizer(analyzer='char', ngram_range=(1,4), sublinear_tf=True)
            mat = v.fit(raw[rows[train]]).transform(raw[rows])
            svd = TruncatedSVD(16, random_state=seed).fit(mat[train])
            vals = svd.transform(mat)
            z[rows] = StandardScaler().fit(vals[train]).transform(vals)
        return z
    pca = PCA(32, whiten=True, svd_solver='randomized', random_state=seed).fit(raw[fit])
    return pca.transform(raw).astype(float)


def encode(z, width, boxes=None):
    """Two bits per leading component and a final one-bit scalar if needed."""
    geom = 0 if boxes is None else width//2
    n = width-geom
    allocation = [2]*(n//2)+[1]*(n%2)
    x = (z[:,:len(allocation)]+2)/4
    if geom:
        # y1, x1, y2, x2 receive successive bit planes, starting with y1.
        layout = [(geom+3-i)//4 for i in range(4) if (geom+3-i)//4]
        allocation.extend(layout)
        x = np.c_[x, boxes[:,[1,0,3,2][:len(layout)]]]
    cols = []
    for col,b in zip(x.T,allocation,strict=True):
        code = np.clip(np.floor(col*(1<<b)),0,(1<<b)-1).astype(int)
        cols.append((code[:,None] >> np.arange(b-1,-1,-1)) & 1)
    bits = np.hstack(cols).astype(np.uint8)
    assert bits.shape == (len(z),width) and sum(allocation) == width
    return bits,allocation


def decode(bits, allocation):
    out = []
    i = 0
    for b in allocation:
        value = bits[:,i:i+b] @ (1 << np.arange(b-1,-1,-1))
        out.append((value+.5)/(1<<b))
        i += b
    assert i == bits.shape[1]
    return np.column_stack(out)


def edge_design(x, episodes):
    a = x[episodes[:,[q for q,_ in EDGES]]]
    b = x[episodes[:,[r for _,r in EDGES]]]
    # Centered bilinear interaction, plus absolute scalar differences.
    interaction = (a[..., :,None]*b[...,None,:]).reshape(len(a),4,-1)
    return np.concatenate((interaction,np.abs(a-b)),axis=2)


def match(bits, allocation, fit, train, valid, w):
    """Same endpoint-only decoder on every visible edge. No episode ID or slot inputs."""
    d = decode(bits,allocation)
    x = StandardScaler().fit(d[fit]).transform(d).astype(np.float32)
    # Optimize on a deterministic document-balanced subsample for large forms.
    features = edge_design(x,train)
    y = np.tile([1,1,0,0],len(train))
    clf = LogisticRegression(C=.025, max_iter=500, tol=1e-7)
    clf.fit(features.reshape(len(y),-1), y, sample_weight=np.repeat(w,4))
    assert clf.n_iter_[0] < clf.max_iter

    def predict(episodes):
        p = []
        for start in range(0,len(episodes),1024):
            f = edge_design(x,episodes[start:start+1024])
            p.append(clf.predict_proba(f.reshape(-1,f.shape[-1]))[:,1].reshape(-1,4))
        return np.vstack(p)
    return predict(train),predict(valid)


def cache_masks(prob):
    # Six masks by four candidate edges. Missing endpoint means a fair guess.
    return np.where(VISIBLE[None,:,:],prob[:,None,:],.5)
