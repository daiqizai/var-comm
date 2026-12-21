"""Delayed-CSI scheduling for the frozen DCVC and arena bit interfaces."""
import math
from functools import lru_cache
import numpy as np
from scipy.special import log_ndtr, logsumexp
from arena_r1 import phy_r1 as phy
from neural_r1.fbl_controller import Action, calibration, FBLProgressiveController
from fbl_phase_v2 import X, W, failure, offsets, ppv, LN2

Q = np.arange(64)


def pilot_variance(ch):
    err = float(np.mean(ch.err_var))
    return (10/math.log(10)*err/(ch.noise+err))**2


@lru_cache(None)
def dense(kind, area=1., header=4):
    rows = calibration()
    tables = []
    for idx in range(4):
        qs = sorted(q for i,t,q in rows if i == idx and t == kind)
        y = np.stack([rows[idx,kind,q] for q in qs])
        y[:, :3] = (y[:, :3]-4)*area+header
        tables.append(np.exp([np.interp(Q, qs, v) for v in np.log(y).T]).T)
    return np.array(tables)


@lru_cache(None)
def caps(n):
    return np.array([phy.cap(m, 2*n) for m in range(len(phy.M))], dtype=int)


def split(n, eta):
    assert n >= 16 and n%8 == 0
    return min(n-8, max(8, 8*round(n*eta/8)))


# A direct GH rule can miss a steep finite-block transition at high sigma.
# Tabulate conditional PPV once, then integrate on a uniform dB mesh in that case.
@lru_cache(None)
def curves(n, total):
    g = np.arange(-60, 60.001, .1)
    e, a = failure(g, 8*caps(n)[:,None], n, total, *offsets().T[:,:,None])
    return e, a


def nodes(mu, sigma):
    if sigma <= .25:
        return mu+sigma*X, W, None
    i = max(0, math.floor(10*(mu-7*sigma+60)))
    j = min(1201, math.ceil(10*(mu+7*sigma+60))+1)
    g = np.arange(i,j)*.1-60
    w = np.exp(-.5*((g-mu)/sigma)**2)
    return g, w/w.sum(), slice(i,j)


class FBLProgressiveControllerV2(FBLProgressiveController):
    def __init__(self, lambda_re=0., sigma_init=1.8, mono=False, **kwargs):
        super().__init__(lambda_re=lambda_re, **kwargs)
        self.mono = mono
        self.process = sigma_init**2
        self.bias = 0.

    def table(self, idx, kind):
        return Q, dense(kind,self.area,self.header)[idx]

    def observe(self, delayed_db, pilot_var_db2=0., k1=1):
        if not np.isfinite(delayed_db) or pilot_var_db2 < 0 or k1 < 1:
            raise ValueError('invalid CSI')
        if self.last is not None:
            innovation = (delayed_db-self.last)**2
            self.process = ((1-self.beta)*self.process +
                            self.beta*max(0.,innovation-pilot_var_db2-self.last_pilot))
        self.last, self.last_pilot = delayed_db, pilot_var_db2
        self.mu = delayed_db + self.bias
        self.var = self.floor**2 + pilot_var_db2 + k1*self.process
        return self.mu, self.sigma

    def feedback(self, action, ack):
        # Persistent first-CRC correction for the bias of a stale precoder.
        g,w,_ = nodes(self.mu,self.sigma)
        snr = 10**((g-offsets()[action.mcs,0])/10)
        c = 2*np.log1p(snr)/LN2
        v = 2*(1-(1+snr)**-2)/LN2**2
        z = (action.n1*c-action.caps[0]*8)/np.sqrt(action.n1*v)
        lw = np.log(w)+log_ndtr(z if ack else -z)
        weights = np.exp(lw-logsumexp(lw))
        post = float(weights@g)
        shift = post-self.mu
        self.bias = max(-18., min(6., self.bias+.5*shift))
        self.mu = post
        self.var = max(self.floor**2, float(weights@(g-post)**2))

    def select(self, hold_mse, remaining, n_data=952, idr=False, n_pilot=0):
        assert self.mu is not None and remaining>=0 and n_data%8==0
        g,w,sl = nodes(self.mu,self.sigma)
        phi = sum(self.gop_decay**i for i in range(remaining))
        dh = math.log(max(hold_mse,1e-12))
        candidates = [('G0', n_data), ('IR',split(n_data,.75))]
        if not self.mono:
            candidates.extend(('PLH',split(n_data,eta)) for eta in (.5,.57,.67,.75))
        best = None
        tables = {}
        def probs(n,total):
            if sl is None:
                return failure(g, 8*caps(n)[:,None], n, total, *offsets().T[:,:,None])
            e,a = curves(n,total)
            return e[:,sl],a[:,sl]

        for mode,n1 in candidates:
            n2 = n_data-n1
            pair = mode=='PLH'
            c = caps(n1)
            e,h = probs(n1,n_data)
            first = e@w
            hold = (h@w if n2 else first)[:,None]
            used = n1+n_pilot+first[:,None]*n2
            base = np.zeros_like(hold)
            if pair:
                cd = caps(n2)
                ed,_ = probs(n2,n2)
                base = ((1-e)*w)@ed.T + (first[:,None]-hold)
            for cut in ((1,2,3) if pair and idr else (1,)):
                if cut not in tables:
                    y = dense('I'+str(cut) if idr else 'P',self.area,self.header).reshape(-1,9)
                    df,db = np.log(np.maximum(1e-12,y[:,3:5]*self.alpha_D)).T
                    fb,fh = np.maximum(0., np.log(y[:,7:9]/y[:,6:7])).T
                    tables[cut] = 1.04*y[:,:3]*self.alpha_R, df, dh-df+phi*fh, db-df+phi*fb
                lengths, df, ah, ab = tables[cut]
                valid = c[:,None,None] >= lengths[:,int(pair)]
                if pair:
                    valid = valid & (cd[None,:,None]>=lengths[:,2])
                for eco in ([False,True] if pair and self.lambda_re>0 else [False]):
                    b = (1-hold) if eco else base
                    charge = used if eco or not pair else np.full_like(used,n_data+n_pilot)
                    cost = (df+hold[...,None]*ah+b[...,None]*ab+
                            (self.lambda_re/(n_data+n_pilot))*charge[...,None])
                    cost = np.where(valid,cost,np.inf)
                    i,j,k = map(int,np.unravel_index(cost.argmin(),cost.shape))
                    val = float(cost[i,j,k])
                    if not np.isfinite(val) or best and val>=best.cost:
                        continue
                    best = Action('PLH_Eco' if eco else mode,n1/n_data,n1,n2,i,
                                  j if pair else None,(int(c[i]),int(cd[j])) if pair else (int(c[i]),),
                                  k//64,k%64,cut if pair else 0,val,float(hold[i,0]),
                                  float(b[i,0 if eco else j]),float(charge[i,0]),float(first[i]))
        if best is None:
            raise ValueError('no calibrated source fits grant')
        return best
