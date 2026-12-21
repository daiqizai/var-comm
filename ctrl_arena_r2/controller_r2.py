"""Delayed CSI and first CRC feedback only. Use observe_channel for the arena PHY."""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.special import log_ndtr, logsumexp
from neural_r1.fbl_controller import FBLProgressiveController, Action as R1Action
from neural_r1.fbl_theory import offsets, LN2
from plh_policy_v2 import Q, caps, curves, dense, failure, nodes, pilot_variance, split
from olla_r2 import pilot_penalty

ETAS = (.50,.57,.67,.75)


@dataclass(frozen=True)
class Action(R1Action):
    # cut is the two-packet boundary (zero for one TB). k is codec.encode(k=...).
    k: int
    rescue: bool


@lru_cache(None)
def source_table(idr,cut,k,area,header):
    kind = 'I'+str(cut or (k if k<4 else 1)) if idr else 'P'
    y = dense(kind,area,header).reshape(-1,9).copy()
    if idr and k<4:
        # A truncated mono I uses exactly the corresponding Base stream and state.
        y[:,0],y[:,3],y[:,6] = y[:,1].copy(),y[:,4].copy(),y[:,7].copy()
    return y


class FBLControllerR2(FBLProgressiveController):
    def __init__(self,lambda_re=0.,mono=False,g0_only=False,split_no_rescue=False,
                 gamma_c=.82,sigma_init=.25,**kwargs):
        super().__init__(lambda_re=lambda_re,**kwargs)
        if not 0<=gamma_c<1 or sigma_init<0 or (split_no_rescue and (mono or g0_only)):
            raise ValueError('policy configuration')
        self.mono = mono or g0_only
        self.g0_only,self.split_no_rescue = g0_only,split_no_rescue
        self.gamma_c = gamma_c
        self.process = sigma_init**2
        self.bias = self.gain = 0.
        self.t = 0

    def table(self,idx,kind):
        return Q,dense(kind,self.area,self.header)[idx]

    def observe_channel(self,ch,k1=1):
        return self.observe(ch.predicted_db,pilot_variance(ch),k1,
                            rho=ch.rho,pilot_db=pilot_penalty(ch))

    def observe(self,delayed_db,pilot_var_db2=0.,k1=1,*,rho=1.,pilot_db=0.):
        if (not np.isfinite([delayed_db,pilot_var_db2,k1,rho,pilot_db]).all()
                or pilot_var_db2<0 or k1<1 or abs(rho)>1):
            raise ValueError('invalid CSI')
        self.t += 1
        if self.last is not None:
            innovation = max(0.,(delayed_db-self.last)**2-pilot_var_db2-self.last_pilot)
            beta = max(self.beta,1/(self.t-1)) if self.t<=6 else self.beta
            # Winsorize one-step process variance after updating. A shadow step
            # moves the observed level immediately, but need not repeat every slot.
            self.process = min(2.25,self.process+beta*(innovation-self.process))
        self.last,self.last_pilot = delayed_db,pilot_var_db2
        lag = k1*self.process + (self.bias**2 if self.process>0 else 0.)
        self.gain = lag/(self.floor**2+pilot_var_db2+lag)
        # Aging is a persistent conditional mean loss. Keep it outside the leaky residual.
        self.mu = delayed_db-pilot_db-5.1*(1-rho**2)+self.bias
        self.var = self.floor**2+pilot_var_db2+lag
        return self.mu,self.sigma

    def feedback(self,action,ack):
        g,w,_ = nodes(self.mu,self.sigma)
        snr = 10**((g-offsets()[action.mcs,0])/10)
        c = 2*np.log1p(snr)/LN2
        v = 2*(1-(1+snr)**-2)/LN2**2
        z = (action.n1*c-action.caps[0]*8)/np.sqrt(action.n1*v)
        lw = np.log(w)+log_ndtr(z if ack else -z)
        weights = np.exp(lw-logsumexp(lw))
        post = float(weights@g)
        self.bias = float(np.clip(self.gamma_c*self.bias+self.gain*np.clip(post-self.mu,-.75,.75),-18.,3.))
        self.mu = post
        self.var = max(self.floor**2,float(weights@(g-post)**2))

    def candidates(self,n_data):
        yield 'G0',n_data
        if not self.g0_only:
            for eta in ETAS:
                yield 'IR',split(n_data,eta)
        if not self.mono:
            for eta in ETAS:
                yield 'PLH_NoRescue' if self.split_no_rescue else 'PLH',split(n_data,eta)

    def select(self,hold_mse,remaining,n_data=952,idr=False,n_pilot=0):
        if self.mu is None or remaining<0 or n_data<16 or n_data%8 or n_pilot<0:
            raise ValueError('invalid planning input')
        g,w,sl = nodes(self.mu,self.sigma)
        phi = sum(self.gop_decay**i for i in range(remaining))
        dh = math.log(max(hold_mse,1e-12))
        tables = {}
        def probs(n,total):
            if sl is None:
                return failure(g,8*caps(n)[:,None],n,total,*offsets().T[:,:,None])
            e,h = curves(n,total)
            return e[:,sl],h[:,sl]

        best = single = None
        for mode,n1 in self.candidates(n_data):
            pair = mode.startswith('PLH')
            rescue = mode in ('IR','PLH')
            n2 = n_data-n1
            c = caps(n1)
            e,h = probs(n1,n_data)
            first = e@w
            hold = (h@w if rescue else first)[:,None]
            second = first if rescue else np.zeros_like(first)
            base = np.zeros_like(hold)
            if pair:
                cd = caps(n2)
                ed,_ = probs(n2,n2)
                base = ((1-e)*w)@ed.T + (first[:,None]-hold)
                second = second+1-first
            used = n1+n_pilot+second[:,None]*n2
            stages = ((1,2,3) if pair else (4,3,2,1)) if idr else (1,)
            for stage in stages:
                cut = stage if pair else 0
                k = (4 if pair else stage) if idr else 2
                if (cut,k) not in tables:
                    y = source_table(idr,cut,k,self.area,self.header)
                    df,db = np.log(np.maximum(1e-12,y[:,3:5]*self.alpha_D)).T
                    fb,fh = np.maximum(0.,np.log(y[:,7:9]/y[:,6:7])).T
                    tables[cut,k] = 1.04*y[:,:3]*self.alpha_R,df,dh-df+phi*fh,db-df+phi*fb
                lengths,df,ah,ab = tables[cut,k]
                valid = c[:,None,None]>=lengths[:,int(pair)]
                if pair:
                    valid = valid & (cd[None,:,None]>=lengths[:,2])
                cost = (df+hold[...,None]*ah+base[...,None]*ab+
                        self.lambda_re/(n_data+n_pilot)*used[...,None])
                cost = np.where(valid,cost,np.inf)
                i,j,l = map(int,np.unravel_index(cost.argmin(),cost.shape))
                val = float(cost[i,j,l])
                if not np.isfinite(val) or best and val>=best.cost:
                    continue
                best = Action(mode,n1/n_data,n1,n2,i,j if pair else None,
                              (int(c[i]),int(cd[j])) if pair else (int(c[i]),),
                              l//64,l%64,cut,val,float(hold[i,0]),float(base[i,j]),
                              float(used[i,0]),float(first[i]),k,rescue)
                if mode=='G0':
                    single = best
        if best is None:
            raise ValueError('no calibrated source fits grant')
        if single and self.sigma<=.5 and single.cost<=best.cost+.025:
            return single
        return best

    def update_source(self,idx,qp,packet_lengths,full_mse,base_map_mse,cut=1,idr=False,k=None):
        if idr and k is not None and k<4:
            y = source_table(True,0,k,self.area,self.header)[idx*64+qp]
            self.alpha_R[0] += self.beta*(packet_lengths[0]/y[0]-self.alpha_R[0])
            self.alpha_D[0] += self.beta*(full_mse/y[3]-self.alpha_D[0])
            return
        super().update_source(idx,qp,packet_lengths,full_mse,base_map_mse,cut,idr)


class A2_FBL(FBLControllerR2):
    def __init__(self,**kwargs):
        super().__init__(g0_only=True,**kwargs)
