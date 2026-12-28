"""Receiver fitting and patient-level validation on packet-derived features."""
import hashlib

import numpy as np
from scipy.special import expit, logit

from wire import AUX, POS, contexts, decode, encode

RX = ['Rx_MidpointDiff','Rx_JointTable_EmpiricalBayes',
      'Rx_Smoothed_JointTable','Rx_TemporalContext_Markov3']
METRICS = ['node2_mse_mv2','diff_mse_mv2','microdiff_ber','small_diff_cond_mse_mv2',
           'ber_q25','small_mse_q25','ber_q75','small_mse_q75']
ALPHAS = np.array([.1,1,10,100,1000,10000],float)


def transmit(x,y,g):
    first = np.searchsorted(g['first'],x,'right').astype('u1')
    second = np.searchsorted(g['second'],y,'right').astype('u1')
    bits = None
    if g['mode'] == AUX:
        bits = y.reshape(-1,40)[:,POS] >= g['mid2'][second.reshape(-1,40)[:,POS]]
    return encode(first,3), encode(second,g['mode'],bits)


def stats(data,g,states):
    x,y,d,h = data
    result = np.empty((len(x),states,5))
    for i in range(len(x)):
        idx = contexts(*transmit(x[i],y[i],g),g['mode'])
        for j,w in enumerate([None,d[i],*h[i]]):
            result[i,:,j] = np.bincount(idx,w,minlength=states)
    return result


def reduce_cells(s, base):
    return s.reshape(len(s),base-1,base**2,5).sum(2)


def table(s, alpha=0):
    n = s[:,:1]
    prior = s[:,1:].sum(0)/n.sum()
    return np.divide(s[:,1:]+alpha*prior,n+alpha,
                     out=np.broadcast_to(prior,s[:,1:].shape).copy(),where=n+alpha>0)


def validmean(values):
    count = np.isfinite(values).sum(axis=0)
    return np.divide(np.nansum(values,axis=0),count,where=count>0,
                     out=np.full(np.shape(count),np.nan))


def balanced(pos,neg,tp,fp):
    valid = (pos>0)&(neg>0)
    return np.where(valid, .5*(1-tp/np.maximum(pos,1)+fp/np.maximum(neg,1)), np.nan)


def scores(s,pred):
    n, targets = s[:,:,0], s[:,:,2:]
    diff = (n@(pred[:,0]**2)-2*s[:,:,1]@pred[:,0])/n.sum(1)
    pos = targets.sum(1)
    tp = (targets*pred[None,:,1:]).sum(1)
    fp = n@pred[:,1:]-tp
    return np.column_stack((diff,balanced(pos,n.sum(1)[:,None]-pos,tp,fp)))


def classify(t):
    return np.column_stack((t[:,0],t[:,1:]>=.5))


def calibrate(cal, candidates, weights):
    losses = np.array([validmean(scores(cal,classify(t))) for t in candidates])
    best = losses.argmin(0)
    return np.column_stack([candidates[b][:,i] for i,b in enumerate(best)]),weights[best]


def temporal(s, prior, weight):
    # One indicator per triple, with offsets from the regularized current cell.
    # Penalize the real-valued residual and each log-odds residual separately.
    n = s[:,:1]
    diff = (s[:,1:2]+weight*prior[:,:1])/(n+weight)
    offset = logit(np.clip(prior[:,1:],1e-10,1-1e-10))
    logits = offset.copy()
    for _ in range(60):
        prob = expit(logits)
        step = (n*prob-s[:,2:]+weight*(logits-offset))/(n*prob*(1-prob)+weight)
        logits -= np.clip(step,-2,2)
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise ArithmeticError('logistic solver failed')
    return np.column_stack((diff,expit(logits)))


def fit(train,cal,g):
    k = 9 if g['mode']==AUX else g['mode']
    base = 3*k+1
    states = (base-1)*base**2
    cell = np.arange(states)//base**2
    i,j = np.divmod(np.arange(base-1),k)
    tr,va = stats(train,g,states),stats(cal,g,states)
    tc,vc = reduce_cells(tr,base),reduce_cells(va,base)
    pooled = tc.sum(0)
    empirical = classify(table(pooled))
    smooth,alpha = calibrate(vc,[table(pooled,a) for a in ALPHAS],ALPHAS)
    markov,penalty = calibrate(va,[temporal(tr.sum(0),smooth[cell],w) for w in ALPHAS],ALPHAS)
    midpoint = g['mid2'][j]-g['mid1'][i]
    taus = np.unique(np.r_[abs(midpoint),np.nextafter(abs(midpoint).max(),np.inf)])
    mids = [np.column_stack((midpoint,np.tile((abs(midpoint)>=t)[:,None],3))) for t in taus]
    midpred, tau = calibrate(vc,mids,taus)
    # Fixed quantizer, disjoint patient folds. Restore E[D^2] in validation loss.
    folds = np.arange(len(tc))%5
    cv = np.empty((len(tc),4))
    for f in range(5):
        mask = folds==f
        cv[mask] = scores(tc[mask],classify(table(tc[~mask].sum(0))))
    cv[:,0] += (train[2]**2).mean(1)
    pred = np.column_stack([g['voltage'][j[cell]],midpred[cell],empirical[cell],
                            classify(smooth)[cell], classify(markov)])
    frozen = dict(predictions=pred,mode=g['mode'])
    metadata = dict(grid=g, alpha=alpha, temporal_penalty=penalty, tau=tau[1:],
                    receiver_sha256=hashlib.sha256(pred.astype('<f8').tobytes()).hexdigest(),
                    cv5_mean=validmean(cv), cv5_folds=[validmean(cv[folds==f]) for f in range(5)])
    return frozen,metadata


def evaluate(data,g,model,shift=False):
    x,y,d,h = data
    metrics = np.empty((len(x),len(RX),len(METRICS)))
    for p in range(len(x)):
        b = np.roll(y[p],500) if shift else y[p]
        packets = transmit(x[p],b,g)
        out = decode(*packets,model)
        metrics[p,:,0] = np.mean((out[:,0]-b)**2)
        pred = out[:,1:].reshape(len(b),len(RX),4)
        err = (pred[:,:,0]-d[p,:,None])**2
        metrics[p,:,1] = err.mean(0)
        for t,label in enumerate(h[p]):
            high = pred[:,:,t+1]
            pos,neg = label.sum(),(~label).sum()
            tp = high[label].sum(0)
            metrics[p,:,2+2*t] = balanced(pos,neg,tp,high.sum(0)-tp)
            metrics[p,:,3+2*t] = err[~label].mean(0) if neg else np.nan
    return metrics
