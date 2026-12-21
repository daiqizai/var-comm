"""Bit-level two-round link and independent TX/RX state machines."""
import math
from functools import lru_cache
from unittest.mock import patch
import numpy as np
import torch
from arena_r1 import dataset_r1 as data, phy_r1 as phy
from neural_r1.frozen import tensor, rgb2ycbcr, ycbcr2rgb
from neural_r1.s2_plh_codec import S2PLHCodec, TransceiverSession, pad_tb, NoFit
from plh_policy_v2 import FBLProgressiveControllerV2, Action, pilot_variance, dense

from matrix import A1,A2,A3,AM,S2,OR,ARMS


class FlexBudget(phy.Budget):
    def __post_init__(self):
        if self.n_re%8 or not 1024<=self.n_re<=8192 or self.pilot_ratio!=1/14:
            raise ValueError(self.n_re)


@lru_cache(8)
def trace(name,regime,n_re,seed_idx,speed_kmh,K1_delay):
    # Temporary process-local binding only while constructing the nonstandard grant.
    with patch.object(phy,'Budget',phy.Budget if n_re in phy.BUDGETS else FlexBudget):
        return phy.generate_channel_trace(name,regime,T=120,n_re=n_re,nr_rx=4,rx_csi='pilot_lmmse',
            seed_idx=seed_idx,K1_delay=K1_delay,speed_kmh=speed_kmh)


class OLLAR1:
    def __init__(self,n):
        self.t = phy.thresholds(n_re=n,mode='full')
        self.bias = 0.

    def plan(self,ch):
        mu = ch.predicted_db+self.bias
        m = max(np.flatnonzero(self.t<=mu), default=0)
        n = ch.budget.n_data
        return Action('G0',1.,n,0,int(m),None,(int(phy.cap(m,2*n)),),0,0,0,0.,0.,0.,ch.n_re,0.), mu

    def update(self,ack):
        self.bias = min(12.,max(-12.,self.bias+(.5/19 if ack else -.5)))


def air(a,pk,ch,flips):
    n1,n2,m = a.n1,a.n2,a.mcs
    assert n1>=8 and n1%8==0 and n1+n2==ch.budget.n_data
    assert n2==0 if a.mode=='G0' else n2>=8 and n2%8==0
    assert len(pk)==len(a.caps)
    def padded(i,mcs,n):
        cap = phy.cap(mcs,2*n)
        assert cap==a.caps[i] and len(pk[i])<=cap
        tb = pad_tb(pk[i],cap)
        assert len(tb)==cap
        return tb

    tb = padded(0,m,n1)
    ll1 = phy.transmit(tb,m,2*n1,2,ch)
    got,first,_ = phy.decodebits(ll1,m,2*n1,2)
    tx_first = phy.observe(first,flips[0])
    ack,tx_ack = first,tx_first
    retry = bool(n2 and not tx_first)
    send_detail = tx_first and a.mode=='PLH'
    detail = None
    tx_detail = False
    wrong = int(first and got!=tb)
    if retry:
        ll2 = phy.transmit(tb,m,2*n1,2,ch,extra=n2)
        both,ok,_ = phy.decodebits(ll1,m,2*n1,2,extra=n2,ll2=ll2)
        if not first:
            got,ack = both,ok
            wrong += int(ok and both!=tb)
        tx_ack = phy.observe(ack,flips[1])
    elif send_detail:
        d = padded(1,a.mcs_detail,n2)
        ll2 = phy.transmit(d,a.mcs_detail,2*n2,2,ch,offset=n1)
        raw,ok,_ = phy.decodebits(ll2,a.mcs_detail,2*n2,2)
        wrong += int(ok and raw!=d)
        detail = raw if ok and first else None
        tx_detail = phy.observe(ok,flips[1])
    used = n1+ch.budget.n_pilot+n2*(retry or send_detail)
    assert used<=ch.n_re and (a.mode!='PLH' or used==ch.n_re)
    return got if ack else None,detail,dict(first=first,tx_first=tx_first,retry=retry,
        rescue=retry and not first and ack,detail_sent=send_detail,tx_ack=tx_ack,
        tx_detail=tx_detail,charged=used,undetected=wrong)


@lru_cache(3)
def images(name):
    src = tensor(data.frames('xiph120',name))
    return src,rgb2ycbcr(src),(src*255).round()


def mse(codec,state,gt):
    pic = (255*ycbcr2rgb(codec.display(state))).round() if state is not None else 128
    return float((gt-pic).square().double().mean())


def db(err):
    return 10*math.log10(65025/max(err,1e-12))


def fit(codec,x,ref,a,salt,ctrl):
    if ctrl is None:
        result = codec.fit(x,ref,a.caps,salt=salt)
        if result[3]['k'] != (4 if ref is None else 2):
            raise NoFit(a.caps)
        return result
    # Execute the chosen QP. Back off on measured overflow, reusing the P context.
    kind = 'P' if ref is not None else 'I'+str(a.cut or 1)
    trials = 0
    s = slice(1,3) if a.cut else slice(0,1)
    for idx in range(a.idx,4):
        q = a.qp if idx==a.idx else 0
        ctx = codec.context(ref,codec.shape(idx)) if ref is not None else None
        while True:
            pk,full = codec.encode(x,ref,q,a.cut,idx,salt=salt,context=ctx)
            trials += 1
            lens = np.array(list(map(len,pk)))
            if np.all(lens<=a.caps):
                base = codec.decode(pk[0],None,ref) if a.cut else full
                return pk,full,base,dict(qp=q,idx=idx,trials=trials)
            if not q:
                break
            y = dense(kind)[idx,:,s]
            valid = np.all(1.04*y[:q]*lens/y[q] <= a.caps,axis=1)
            q = max(np.flatnonzero(valid),default=0)
    raise NoFit(a.caps)


@torch.no_grad()
def run(job,nets,codec_class=S2PLHCodec,frames=120):
    arm,name,regime,n_re,seed_idx,speed_kmh,K1_delay,price = job
    codec = codec_class(nets=nets,tag_bits=0 if arm==A1 else 16,fixed=True)
    session = TransceiverSession(codec)
    ctrl = None if arm in (A1,A2) else FBLProgressiveControllerV2(price,mono=arm in (A3,AM))
    olla = OLLAR1(n_re) if ctrl is None else None
    src,x,gt = images(name)
    rows = []
    for t,ch in enumerate(trace(name,regime,n_re,seed_idx,speed_kmh,K1_delay)[:frames]):
        if t%30==0:
            session.tx = session.tx_prev = None
            session.exclusions = []
            session.nacks = 0
        ref = session.tx
        err = pilot_variance(ch)
        if ctrl is None:
            a,mu = olla.plan(ch)
            sigma = None
        else:
            if arm==OR:
                ctrl.mu,ctrl.var = ch.actual_db,.15**2
            else:
                ctrl.observe(ch.predicted_db,err,k1=K1_delay)
            mu,sigma = ctrl.mu,ctrl.sigma
            try:
                a = ctrl.select(mse(codec,ref,gt[t:t+1]),29-t%30,ch.budget.n_data,
                                ref is None,ch.budget.n_pilot)
            except ValueError as exc:
                if str(exc)!='no calibrated source fits grant':
                    raise
                a = None
        flips = phy.feedback(name,regime,t,seed_idx=seed_idx)
        try:
            if a is None: raise NoFit()
            pk,full,base,info = fit(codec,x[t:t+1],ref,a,session.salt(t),ctrl)
        except NoFit:
            # Emergency TX-local recode. Keep the full monolithic syntax even on IDR.
            pk,full = codec.encode(x[t:t+1],ref,0,idx=3,salt=session.salt(t))
            base = full
            n = ch.budget.n_data
            m = next(m for m in range(len(phy.M)) if phy.cap(m,2*n)>=len(pk[0]))
            a = Action('G0',1.,n,0,m,None,(int(phy.cap(m,2*n)),),3,0,0,0.,0.,0.,n_re,0.)
            info = dict(qp=0,idx=3,trials=1,fallback=True)
        df = mse(codec,full,gt[t:t+1])
        dbas = mse(codec,base,gt[t:t+1]) if a.cut else None
        lens = list(map(len,pk))
        if ctrl:
            ctrl.update_source(info['idx'],info['qp'],lens,df,dbas,a.cut,ref is None)
        raw,detail,r = air(a,pk,ch,flips)
        expected = full if detail is not None else base
        status = session.receive(raw,detail,expected,src[t:t+1])
        if ctrl is None:
            olla.update(r['tx_first'])
        elif arm!=OR:
            ctrl.feedback(a,r['tx_first'])
        if arm==A1:
            session.feedback(True,full)
        else:
            chosen,alt = (full,base) if r['tx_detail'] else (base,full)
            session.feedback(r['tx_ack'] and status in ('full','base'),chosen,alt)
        out = {'full':'F','base':'B'}.get(status,'H')
        if info.get('fallback'): r['fallback']=True
        rows.append(dict(t=t,actual=ch.actual_db,predicted=ch.predicted_db,mu=mu,sigma=sigma,
            pilot_var_db2=err,key=ch.key,outcome=out,mode=a.mode,n1=a.n1,n2=a.n2,cut=a.cut,
            qp=int(info['qp']),idx=info['idx'],mcs=a.mcs,md=a.mcs_detail,caps=a.caps,lens=lens,
            idr=ref is None,trials=info['trials'],status=status,drift=session.tracker.events[-1]['drift'],
            psnr=db(mse(codec,session.rx,gt[t:t+1])),full_db=db(df),base_db=db(dbas) if a.cut else None,
            **r))
    return rows
