"""Receiver-only candidate construction, fit-only calibration and fixed-length codecs."""
from collections import Counter
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

BUDGETS = [32,64,128,256]
SIZES = [1,4,16,64,256]
ORDERS = ['ranked','shuffled']
ORACLE, ZERO, NAIVE, MULT, SPLIT, VQ = METHODS = [
    'Oracle','Zero-Bit-RxConf','Sketch-Naive','Sketch-MultAware','Sketch-SplitVal','Direct-PCA-VQ']
METRICS = ['distortion','false_acceptance','oracle_regret','ner_match','ocr_bigram_sim','acceptance']
A = np.random.default_rng(4001).standard_normal((256,768))


def receiver_pool(coarse, context, shape, donor, bank, bank_ctx, bank_shapes):
    # No clean target embedding, text, tags, sketch, or target-dependent TX instructions.
    def score(vec, sizes):
        geom = cdist(np.log(shape[:,2:]), np.log(sizes[:,2:]), 'cityblock')
        return .85*(coarse @ vec.T)+.15*(context @ vec.T)-.045*geom

    confidence = score(bank,bank_shapes)
    retrieval = confidence + .20*(context @ bank_ctx.T)
    top = np.argsort(-retrieval,axis=1,kind='stable')[:,:256]
    sort = np.argsort(-np.take_along_axis(confidence,top,1),axis=1,kind='stable')
    ranked = np.take_along_axis(top,sort,1)
    base = np.diag(score(*donor))
    return ranked, np.take_along_axis(confidence,ranked,1)-base[:,None]


def dice(a,b):
    return 2*sum((a & b).values()) / (sum(a.values()) + sum(b.values()))


class Trial:
    def __init__(self, meta, unit, bank_docs, query_docs, seed, dev=False):
        doc = np.array([e['doc'] for e in meta])
        off = np.array([e['offset'] for e in meta])
        fallback = np.array([e['fallback'] for e in meta])
        sizes = np.array([e['xywh'] for e in meta])
        bank = np.flatnonzero(np.isin(doc,bank_docs))
        q = np.flatnonzero(np.isin(doc,query_docs) & (fallback >= 0))
        b = fallback[q]
        assert len(q)==4*len(query_docs) and np.all(doc[b]==doc[q]) and not set(doc[bank]) & set(doc[q])
        self.ids, self.idx = np.unique(doc[q],return_inverse=True)
        self.average = (np.arange(len(self.ids))[:,None] == self.idx)/4
        self.bank = unit[off[bank]]
        self.base = unit[off[b]]
        ranks, self.zero = receiver_pool(unit[off[q]+2], unit[off[q]+1], sizes[q],
                                        (self.base,sizes[b]), self.bank,unit[off[bank]+1],sizes[bank])
        self.row = np.arange(len(q))[:,None]
        self.perm = np.random.default_rng(seed).permuted(np.broadcast_to(np.arange(256),ranks.shape),axis=1)
        self.orders = [np.broadcast_to(np.arange(256),ranks.shape), self.perm]
        self.ranks = ranks
        self.all_ids = np.column_stack([b,bank[ranks]])
        self.q = q
        # Only after freezing both orderings, obtain clean target vectors and evaluation labels.
        self.x = unit[off[q]]
        self.d = np.column_stack([np.sum((self.x-self.base)**2,axis=1),
                                  cdist(self.x,self.bank,'sqeuclidean')[self.row,ranks]])
        self.truth = self.d[:,[0]]-self.d[:,1:]
        self.norm2 = cdist(self.base,self.bank,'sqeuclidean')[self.row,ranks]
        if dev:
            tags = np.array([e['tag'] for e in meta])
            self.ner = tags[q,None] == tags[self.all_ids]
            grams = [Counter(zip(e['text'], e['text'][1:])) for e in meta]
            self.ocr = np.array([[dice(grams[i],grams[j]) for j in js]
                                 for i,js in zip(q,self.all_ids)])

    def gain(self,residual):
        # 2 <estimate of x-b, e> - ||e||^2
        return 2*((residual@self.bank.T)[self.row,self.ranks] -
                  (residual*self.base).sum(1,keepdims=True)) - self.norm2

    def nominate(self, scores):
        # Return ranked candidate columns for each order, K and target. Index 0 here is a candidate.
        return np.stack([[order[self.row[:,0],scores[self.row,order[:,:k]].argmax(1)]
                          for k in SIZES] for order in self.orders])

    def choose(self, scores, threshold=0., validation=None):
        winner = self.nominate(scores)
        evidence = (scores if validation is None else validation)[np.arange(len(self.q)),winner]
        return np.where(evidence > np.asarray(threshold)[...,None],winner+1,0)

    def get(self, data, picks):
        return data[np.arange(len(self.q)),picks]

    def objective(self,picks):
        return float((self.get(self.d,picks) @ self.average.T).mean())

    def calibrate(self,scores,validation=None):
        winner = self.nominate(scores)
        evidence = self.get(scores if validation is None else validation,winner)
        delta = self.get(self.truth,winner)
        thresholds = []
        for j in range(len(SIZES)):
            values = evidence[:,j]
            grid = np.unique(np.maximum(0, values))
            gain = (values[None,:,:] > grid[:,None,None])*delta[:,j]
            thresholds.append(grid[(gain @ self.average.T).mean((1,2)).argmax()])
        return np.array(thresholds)

    def diversity(self):
        values = []
        for b, r in zip(self.base,self.ranks):
            edits = self.bank[r]-b
            v = edits/np.linalg.norm(edits,axis=1,keepdims=True)
            cosine = ((v.sum(0)**2).sum()-256)/(256*255)
            # Entropy effective rank of the uncentered edit matrix (singular value weights).
            s = np.sqrt(np.maximum(0,np.linalg.eigvalsh(edits@edits.T)))
            p = s[s>0]/s.sum()
            values.append([cosine,np.exp(-(p*np.log(p)).sum())])
        return np.array(values)


def pack(symbols, bits, budget):
    assert symbols.shape[1]*bits == budget and symbols.min() >= 0 and symbols.max() < (1<<bits)
    binary = np.unpackbits(symbols.astype('uint8')[:,:,None],axis=2)[:,:,-bits:]
    message = np.packbits(binary.reshape(len(symbols),budget),axis=1)
    assert message.nbytes*8 == len(message)*budget
    return message


def unpack(message,bits):
    binary = np.unpackbits(message,axis=1).reshape(len(message),-1,bits)
    return binary @ (1 << np.arange(bits-1,-1,-1))


def lloyd(values,bits):
    levels = 1<<bits
    centers = np.quantile(values,(np.arange(levels)+.5)/levels)
    for _ in range(40):
        ids = np.searchsorted((centers[:-1]+centers[1:])/2,values)
        new = np.bincount(ids,weights=values,minlength=levels)/np.maximum(1,np.bincount(ids,minlength=levels))
        if np.array_equal(new,centers):
            break
        centers = new
    assert np.all(np.diff(centers)>0)
    return centers


class Sketch:
    def __init__(self,bank):
        self.mu = bank.mean(0)
        self.z = (bank-self.mu)@A.T
        self.levels = {}

    def encode(self,x,B,bits):
        m = B//bits
        if bits not in self.levels:
            self.levels[bits] = np.stack([lloyd(col,bits) for col in self.z[:,:256//bits].T])
        c = self.levels[bits][:m]
        z = (x-self.mu)@A[:m].T
        idx = (z[:,:,None] > (c[:,None,:-1]+c[:,None,1:]).transpose(1,0,2)/2).sum(2)
        return pack(idx,bits,B)

    def decode(self,packet,bits,trial):
        ids = unpack(packet,bits)
        m = ids.shape[1]
        assert m%2==0
        y = self.levels[bits][np.arange(m),ids]
        residual = y-(trial.base-self.mu)@A[:m].T
        first, second = [trial.gain(residual[:,sl]@A[sl]/(m//2))
                         for sl in (slice(0,m//2),slice(m//2,m))]
        return (first+second)/2, first, second


class ProductVQ:
    def __init__(self,bank):
        self.pca = PCA(256,svd_solver='full').fit(bank)
        self.train = self.pca.transform(bank)

    def fit(self,B,bits,dim):
        n = B//bits
        self.books = []
        for j in range(n):
            km = KMeans(n_clusters=2**bits,n_init=2,max_iter=100,random_state=670+j)
            self.books.append(km.fit(self.train[:,j:dim:n]).cluster_centers_)
        return self

    def encode(self,x,B,bits,dim):
        z = self.pca.transform(x)
        idx = [cdist(z[:,j:dim:len(self.books)],book,'sqeuclidean').argmin(1)
               for j,book in enumerate(self.books)]
        return pack(np.stack(idx,axis=1),bits,B)

    def decode(self,packet,bits):
        ids = unpack(packet,bits)
        # Interleave principal components to distribute leading PCs among subspaces.
        z = np.stack([book[ids[:,j]] for j,book in enumerate(self.books)],axis=2).reshape(len(ids),-1)
        return z @ self.pca.components_[:z.shape[1]]+self.pca.mean_


def tune(trial):
    sketch, direct = Sketch(trial.bank),ProductVQ(trial.bank)
    settings = {}
    for B in BUDGETS:
        losses = {}
        for bits in (1,2,4):
            s,_,_ = sketch.decode(sketch.encode(trial.x,B,bits),bits,trial)
            losses[bits] = trial.objective(trial.choose(s))
        bits = min(losses,key=losses.get)
        s,a,b = sketch.decode(sketch.encode(trial.x,B,bits),bits,trial)
        tau = trial.calibrate(s)
        val = trial.calibrate(a,b)
        corrected = {MULT:trial.objective(trial.choose(s,tau)),
                     SPLIT:trial.objective(trial.choose(a,val,b))}
        pq_losses = []
        for width,dim in product([4,8],[64,128,256]):
            direct.fit(B,width,dim)
            packet = direct.encode(trial.x,B,width,dim)
            scores = trial.gain(direct.decode(packet,width)-trial.base)
            pq_losses.append(dict(bits=width,dim=dim,D=trial.objective(trial.choose(scores))))
        best = min(pq_losses,key=lambda p:p['D'])
        settings[B] = dict(bits=bits,tau=tau,tau_val=val,pq_bits=best['bits'],dim=best['dim'],
                           corrected=min(corrected,key=corrected.get), naive_fit_D=losses,
                           pq_fit=pq_losses,corrected_fit_D=corrected)
        print('Fit choices',B,bits,best,settings[B]['corrected'],flush=True)
    return settings


def evaluate(trial,settings):
    sketch, direct = Sketch(trial.bank),ProductVQ(trial.bank)
    output, audit, decisions = {}, {}, {}
    oracle = trial.choose(trial.truth)
    for B in BUDGETS:
        cfg = settings[B]
        bits,width,dim = cfg['bits'],cfg['pq_bits'],cfg['dim']
        msg = sketch.encode(trial.x,B,bits)
        s,a,b = sketch.decode(msg,bits,trial)
        direct.fit(B,width,dim)
        pq = direct.encode(trial.x,B,width,dim)
        decoded = direct.decode(pq,width)
        selected = {ORACLE:oracle, ZERO:trial.choose(trial.zero), NAIVE:trial.choose(s),
                    MULT:trial.choose(s,cfg['tau']), SPLIT:trial.choose(a,cfg['tau_val'],b),
                    VQ:trial.choose(trial.gain(decoded-trial.base))}
        assert msg.shape==pq.shape==(len(trial.q),B//8)
        audit[B] = dict(rows=B//bits,bits_per_row=bits,split_bits=[B//2,B//2],
                        pq_indices=B//width,pq_bits_per_index=width,retained_PCs=dim,
                        scale_bits=0,norm_bits=0,side_bits=0,
                        packed_bits_per_patch={m: (None if m==ORACLE else 0 if m==ZERO else
                            8*(pq if m==VQ else msg).shape[1]) for m in METHODS})
        for method,picks in selected.items():
            decisions[B,method] = picks
            d = trial.get(trial.d,picks)
            regret = d-trial.get(trial.d,oracle)
            assert regret.min() >= -1e-12
            results = np.stack([d,d>trial.d[:,0],regret,trial.get(trial.ner,picks),
                                trial.get(trial.ocr,picks),picks!=0],axis=-1)
            means = np.einsum('dn,oknf->okdf',trial.average,results)
            for o,order in enumerate(ORDERS):
                for j,K in enumerate(SIZES):
                    output[order,B,K,method] = means[o,j]
    return output, audit, decisions
