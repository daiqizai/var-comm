"""Conventional wireless arms. The only decoder input is the recovered TB."""
import math
from collections import OrderedDict, Counter
from dataclasses import dataclass
import numpy as np
import cv2
from arena_r1 import codec_r1 as co, phy_r1 as phy, dataset_r1 as ds

ARMS = ('B1_H264_OLLA','B2_H264_OLLA_RPS','B3_H265_OLLA_RPS','B4_H265_IR_HARQ',
        'B5_H265_TwoStage','B6_VVC_OLLA_RPS')
LABELS = dict(zip(ARMS, ('H.264 OLLA','H.264 OLLA RPS','H.265 OLLA RPS',
                         'H.265 IR-HARQ','H.265 Two-Stage','H.266 / VVC OLLA RPS')))
CODEC = dict(zip(ARMS, ('x264','x264','x265','x265','x265','vvenc')))
SCALES = co.SCALES

@dataclass
class OLLAR1:
    offset: float = 0.
    target_bler: float = .05

    def select(self, ch, mode='full'):
        pilot = 10 * math.log10(1 + float(ch.err_var.mean()) / ch.noise)
        # Fixed headroom for an empirical threshold, plus CSI innovation variance.
        margin = 1.95 if ch.rho == 1. else 1.25 + 7.5*(1-ch.rho**2)
        db = ch.predicted_db - pilot - margin + self.offset
        thresholds = phy.thresholds(n_re=ch.n_re, mode=mode)
        return int(np.flatnonzero(thresholds <= db)[-1]) if db >= thresholds[0] else 0

    def update(self, ack):
        delta = .5*self.target_bler/(1-self.target_bler) if ack else -.5
        self.offset = min(1., max(-12., self.offset + delta))

def fast_fit(enc, image, capacity, prev_qp_hint, force_idr=False, scales=SCALES):
    """Bracket at the hint, then certify against the frozen bisection path.

    A packet length need not decrease with QP. The two local probes alone
    cannot certify the same answer as Encoder.fit. Memoized probes avoid
    extra replays, including repeats across capacities on a common prefix.
    """
    vvc = enc.codec == 'vvenc'
    for scale in scales:
        lo, hi = 0, 64 if vvc else 52
        cache = {}
        def trial(q):
            if q not in cache:
                cache[q] = enc.trial(image,q,scale,force_idr)
            return cache[q]
        if vvc and enc.history and enc.history[-1][0] == scale and not force_idr:
            lo = enc.history[-1][1]
            if len(trial(lo).packet) <= capacity:
                return enc.materialize(trial(lo)) if hasattr(enc,'materialize') else trial(lo)
        limit = hi

        def fits(q):
            return len(trial(q).packet) <= capacity

        def available(q):
            return not hasattr(enc, 'known') or enc.known(q, scale, force_idr)

        # On indexed replay skip speculation that would introduce extra
        # encodes outside the required search path.
        bracket = None
        if prev_qp_hint is not None and lo < prev_qp_hint < hi:
            q = int(prev_qp_hint)
            if available(q):
                if fits(q):
                    if q-1 == lo or (available(q-1) and not fits(q-1)):
                        bracket = q
                elif q+1 == hi or (available(q+1) and fits(q+1)):
                    bracket = q+1

        # A local result h is certified iff every ancestor in the frozen
        # search agrees with q >= h. Otherwise continue from that node.
        while hi-lo > 1:
            mid = (lo+hi)//2
            ok = fits(mid)
            if bracket is not None and ok != (mid >= bracket):
                bracket = None
            if ok:
                hi = mid
            else:
                lo = mid
            if bracket is not None and lo >= bracket-2 and hi <= bracket+1:
                # Only the two probes already made at h-1 and h remain.
                hi = bracket
                break
        if hi < limit:
            cand = trial(hi)
            return enc.materialize(cand) if hasattr(enc, 'materialize') else cand
    return None

class Replay(co.Encoder):
    """Index encoded AUs by complete source history, independent of link state.

    Each instance of the index belongs to just one immutable clip and codec.
    Only the winning AU needs reconstruction. VVC may batch a contiguous
    low-delay suffix at fixed QP. Only an exact matching prefix can use it.
    """
    def __init__(self, codec, frames, gop, index):
        super().__init__(codec,frames.shape[2],frames.shape[1],gop)
        self.index = index
        self.frames = frames
        self.prefix = ()
        self.stats = Counter()
        self.t = 0

    def key(self,q,s,force):
        idr = (force or not self.prefix or len(self.prefix)>=self.gop or
               s!=self.prefix[-1][1] or (self.codec=='vvenc' and q!=self.prefix[-1][2]))
        return (() if idr else self.prefix)+((self.t,s,q),)

    def known(self,q,s,force):
        return self.key(q,s,force) in self.index

    def source(self,t,s):
        size=co.dimensions(self.width,self.height,s)
        return co.yuv(cv2.resize(self.frames[t],size,interpolation=cv2.INTER_AREA))

    def put(self,key,pkt):
        self.index[key]=pkt
        if len(self.index)>65000:
            self.index.popitem(last=False)

    def trial(self,image,qp,scale=1.,force_idr=False):
        self.stats['probes']+=1
        key=self.key(qp,scale,force_idr)
        idr=len(key)==1
        pkt=self.index.get(key)
        if pkt is None:
            self.stats['encodes']+=1
            ys=[self.source(t,s) for t,s,q in key]
            vvc=self.codec=='vvenc'
            extra=0
            if vvc and not idr:
                # Pure speculative work. Neither future packet sizes nor
                # decoder results are used for any earlier adaptation.
                extra=min(len(self.frames)-self.t-1,self.gop-len(key),self.gop-1-self.t%self.gop,
                          4 if self.width>256 or qp>52 else 11)
                ys.extend(self.source(self.t+j,scale) for j in range(1,extra+1))
            zones=None if vvc else [k[2] for k in key]
            packets=co.encode(ys,self.codec,self.preset,self.gop,key[0][2],zones,verify_vvc=vvc)
            packets=tuple(co.payload(p,self.codec) for p in packets)
            if not idr and packets[:len(key)-1]!=self.packets:
                raise RuntimeError('replay changed prefix')
            pkt=packets[len(key)-1]
            self.put(key,pkt)
            extension=key
            for j in range(1,extra+1):
                extension+=((self.t+j,scale,qp),)
                self.put(extension,packets[len(key)-1+j])
        else:
            self.stats['hits']+=1
        head=SCALES.index(scale)<<6 | (32 if idr else co.tag(self.rec))
        return co.Candidate(bytes([head])+pkt,((scale,qp,None),),(),None,self.generation)

    def materialize(self,c):
        prev=() if c.idr else self.packets
        packets=prev+(c.packet[1:],)
        planes=co.decode(packets,self.codec)
        if prev and not np.array_equal(self.rec,planes[-2]):
            raise RuntimeError('reference changed')
        hist=(() if c.idr else self.history)+((c.scale,c.qp,self.source(self.t,c.scale)),)
        return co.Candidate(c.packet,hist,packets,planes[-1].copy(),self.generation)

    def feedback(self,c,ack):
        if ack:
            self.prefix=self.key(c.qp,c.scale,c.idr)
        super().feedback(c,ack)

def run_link(job,frames,trace,index):
    a=job['arm']
    b1,b4,b5=a==ARMS[0],a==ARMS[3],a==ARMS[4]
    gop=ds.SPECS[job['split']][1]
    tx=Replay(CODEC[a],frames,gop,index)
    rx=co.Decoder(tx.codec,tx.width,tx.height)
    ctrl=OLLAR1(offset=1. if trace[0].rho==1 else 0.)
    second=OLLAR1()
    force=True
    drift=False
    log=[]
    out=np.empty_like(frames)
    yuv=np.empty((len(frames),tx.height*3//2,tx.width),np.uint8)
    for t,(image,ch) in enumerate(zip(frames,trace,strict=True)):
        tx.t=t
        scheduled=t%gop==0
        force=force or scheduled
        if scheduled: drift=False
        two=b5 and ch.rho!=1.
        mode='ir' if b4 else 'first' if two else 'full'
        m=ctrl.select(ch,mode)
        cap=phy.cap(m,ch.budget.sizes(mode)[0])
        flags=phy.feedback(job['name'],job['regime'],t,job['eps_n2a'],job['eps_a2n'],job['seed_idx'])
        hint=tx.history[-1][1] if tx.history else None
        c=fast_fit(tx,image,cap,hint,force)
        row=dict(t=t,mcs=m,mode=mode,capacity=cap,scale=None,qp=None,idr=False,
                 bytes=0,data_re=0,retry=False,crc=None,enh_bytes=0,enh_crc=None,
                 undetected=False,shadow_db=float(ch.shadow_db.mean()))
        if c is None:
            outcome='hold_src_overflow'
            tx.feedback(None,False)
        else:
            r=phy.air(c.packet,m,ch,mode=mode,flips=flags)
            if two and not r['tx_first']:
                r=phy.air(c.packet,m,ch,mode='ir',flips=flags)
                assert r['retry']
            outcome=('hold_ref_reject' if drift and r['ack'] else rx.receive(r['got']))
            ack=outcome=='ok_full'
            obs=phy.observe(ack,flags[int(r['retry'])])
            ctrl.update(r['tx_first'] if two else r['tx_ack'])
            row.update(scale=c.scale,qp=c.qp,idr=c.idr,bytes=len(c.packet),data_re=r['data_re'],
                       retry=r['retry'],first=r['first'],crc=r['ack'],tx_ack=obs,
                       undetected=r['undetected'])
            drift=b1 and not ack
            tx.feedback(c,b1 or obs)
            if c.idr: force=not (b1 or obs)
            if two and r['tx_first'] and obs and len(tx.history)<gop and c.qp>1:
                m2=second.select(ch,'second')
                limit=phy.cap(m2,ch.budget.sizes('second')[0])
                # Require a refinement P, never a scale change or a new IDR.
                probe=tx.trial(image,c.qp-1,c.scale)
                if len(probe.packet)<=limit:
                    e=fast_fit(tx,image,limit,c.qp-1,scales=(c.scale,))
                    if e is not None and not e.idr and e.qp<c.qp:
                        s=phy.air(e.packet,m2,ch,mode='second',flips=flags[1:])
                        result=rx.receive(s['got'])
                        ok=result=='ok_full'
                        tx.feedback(e,phy.observe(ok,flags[1]))
                        second.update(s['tx_ack'])
                        if ok: outcome='ok_enh'
                        row.update(enh_bytes=len(e.packet),enh_qp=e.qp,enh_crc=s['ack'],
                                   enh_mcs=m2,enh_capacity=limit,data_re=row['data_re']+s['data_re'],
                                   undetected=row['undetected'] or s['undetected'])
        row.update(outcome=outcome,charged_re=row['data_re']+ch.budget.n_pilot)
        assert row['charged_re']<=ch.n_re
        log.append(row)
        out[t]=rx.display()
        yuv[t]=co.i420_8(rx.rec) if rx.scale==1. else co.yuv(out[t])
    return log,out,yuv,dict(tx.stats)
