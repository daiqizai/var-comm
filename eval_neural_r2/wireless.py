from common import *
from plan import *
import controller_r2 as ctrl
import plh_policy_v2 as policy
from neural_r1.fbl_controller import KEYS
from ppv_len_model_r2 import FBLControllerLenR2
from s2_plh_codec_r2 import NoFit,TransceiverSession,pad,resize,RefFrame,checkpoint
from olla_r2 import CalibratedOLLA
from unittest.mock import patch
from torch.nn import functional as fn
sys.modules['neural_r1.frozen']=frozen
import s2_plh_codec_r2
sys.modules['neural_r1.s2_plh_codec']=s2_plh_codec_r2
import link_r2 as link
from graphs import Graphs

class GraphCodec(S2PLHCodec):
    """Replay just deterministic tensor operations. All bitstreams and reference checks stay live."""
    banks={}
    @property
    def graphs(self):
        if self.p not in self.banks:self.banks[self.p]=Graphs()
        return self.banks[self.p]
    def context(self,ref,size):
        image=ref.feature is None or ref.frame.shape[-2:]!=size
        def run(x):
            f=self.p.feature_adaptor_i(fn.pixel_unshuffle(x,8)) if image else self.p.feature_adaptor_p(x)
            return self.p.feature_extractor(f,torch.ones_like(self.p.q_feature[:1]))
        return self.graphs.call(('ctx',image),run,pad(resize(ref.frame,size)) if image else ref.feature)
    def enc_p(self,*args):return self.graphs.call('P',super().enc_p,*args)
    def enc_i(self,*args):return self.graphs.call('I',super().enc_i,*args)
    def recon(self,h,y,ctx,missing=None,receiver=False):
        assert missing is None and not self.use_lca
        q=h.qp
        height,width=self.shape(h.scale_idx)
        if h.idr:
            def image(y,scale):return (checkpoint(self.i.dec(y,scale).clamp(0,1)),)
            x,=self.graphs.call('decI',image,y,self.i.q_scale_dec[q:q+1])
            f=None
        else:
            def video(*args):
                x,f=self.p.get_recon_and_feature(*args)
                return checkpoint(x),checkpoint(f)
            x,f=self.graphs.call('decP',video,y,ctx,self.p.q_decoder[q:q+1],self.p.q_recon[q:q+1])
        x=x[:,:,:height,:width].contiguous()
        self.last_display=x
        return RefFrame(f,x,0 if h.idr else 1-h.parent_seq)

@lru_cache(None)
def cal(prog):
    rows=json.loads((CROOT/('source_cal_prog_r2.json' if prog else 'source_cal_basemap_r2.json')).read_text())['rows']
    data={}
    for r in rows:data.setdefault((r['idx'],r['type'],r['qp']),[]).append([r[k] for k in KEYS])
    return {k:np.mean(v,0) for k,v in data.items()}
CROOT=HERE.parent/'codec_r2'
def activate(prog):
    if getattr(policy,'current',None)!=prog:
        policy.current=prog
        policy.calibration=lambda:cal(prog)
        policy.dense.cache_clear()
        ctrl.source_table.cache_clear()

class FlexBudget(link.FlexBudget):
    def __post_init__(self):
        if self.n_re%8 or self.n_re<512 or self.pilot_ratio!=1/14:raise ValueError(self.n_re)
# For HD matched peaks beyond the original nominal grid retain the same NR TBS algorithm.
@lru_cache(None)
def extended(m,s=phy.FULL):
    if s<=16384:return standard_cap(m,s)
    assert s%2==0 and 0<=m<len(phy.M)
    q,r=phy.M[m]
    return phy.nr.nrTBS({2:'QPSK',4:'16QAM',6:'64QAM'}[q],2,s//2,1,r/1024)//8
standard_cap=phy.cap
phy.cap=extended

@lru_cache(4)
def trace(s,n,r,p,i,v,k,rx):
    with patch.object(phy,'Budget',FlexBudget):
        return phy.generate_channel_trace(n,r,T=ds.SPECS[s][0],n_re=p,nr_rx=rx,rx_csi='pilot_lmmse',seed_idx=i,K1_delay=k,speed_kmh=v)

def emergency(c,x,ref,salt,ch):
    pk,full=c.encode(x,ref,0,idx=3,salt=salt)
    n=ch.budget.n_data
    m=next(m for m in range(len(phy.M)) if phy.cap(m,2*n)>=len(pk[0]))
    a=ctrl.Action('G0',1.,n,0,m,None,(int(phy.cap(m,2*n)),),3,0,0,0.,0.,0.,ch.n_re,0.,4 if ref is None else 2,False)
    return a,pk,full,full,dict(qp=0,idx=3,trials=1,fallback=True)
@torch.no_grad()
def run(job,canonical=False,graph=True,frames=False):
    s,n,arm,r,p,i,v,k,rx,price,bits,n2a,a2n=job
    prog=arm in (S,N,O)
    activate(prog)
    src,x,gt=images(s,n)
    size=tuple(x.shape[-2:])
    c=codec(size,prog,bits,canonical,GraphCodec if graph and not canonical and s!=H else S2PLHCodec)
    session=TransceiverSession(c)
    gop=ds.SPECS[s][1]
    olla=CalibratedOLLA(p) if arm in (A1,A2) else None
    ctl=None if olla else FBLControllerLenR2(price,use_width=True,mono=arm in (A3,M,MF),size=size,tag_bits=bits,
                   g0_only=arm==G,split_no_rescue=arm==N)
    rows,pics=[],[]
    for t,ch in enumerate(trace(s,n,r,p,i,v,k,rx)):
        if t%gop==0:
            session.tx=session.tx_prev=None
            session.nacks=0
        ref=session.tx
        u=x[t:t+1]
        mse=lambda ref:link.mse(c,ref,gt[t:t+1])
        hold=mse(ref)
        if olla:
            a,mu=olla.plan(ch)
            sigma=None
        else:
            if arm==O:ctl.mu,ctl.var=ch.actual_db,.15**2
            else:ctl.observe_channel(ch,k1=k)
            mu,sigma=ctl.mu,ctl.sigma
            try:a=ctl.select(hold,gop-1-t%gop,ch.budget.n_data,ref is None,ch.budget.n_pilot)
            except ValueError as ex:
                if str(ex)!='no calibrated source fits grant':raise
                a=None
        try:
            if a is None:raise NoFit()
            pk,full,base,info=link.fit(c,u,ref,a,session.salt(t),ctl)
        except NoFit:a,pk,full,base,info=emergency(c,u,ref,session.salt(t),ch)
        df=mse(full)
        db=mse(base) if a.cut else None
        lens=list(map(len,pk))
        if ctl:ctl.update_source(info['idx'],info['qp'],lens,df,db,a.cut,ref is None,k=info.get('k'))
        flips=phy.feedback(n,r,t,n2a,a2n,i)
        raw,detail,air=link.air(a,pk,ch,flips)
        status=session.receive(raw,detail,full if detail is not None else base,src[t:t+1])
        if olla:olla.update(air['tx_first'])
        else:ctl.feedback(a,air['tx_first'])
        if arm==A1:session.feedback(True,full)
        else:
            chosen,alt=(full,base) if air['tx_detail'] else (base,full)
            ack=phy.observe(status in ('full','base'),flips[int(air['retry'])])
            session.feedback(ack,chosen,alt)
        out='H' if status not in ('full','base') else ('B' if a.cut and detail is None else 'F')
        pics.append(pic(c,session.rx))
        rows.append(dict(t=t,mode=a.mode,cut=a.cut,k=info.get('k',4 if ref is None else 2),
             idr=ref is None,qp=int(info['qp']),idx=info['idx'],fallback=bool(info.get('fallback')),mcs=a.mcs,md=a.mcs_detail,
             n1=a.n1,n2=a.n2,caps=a.caps,lens=lens,actual=ch.actual_db,predicted=ch.predicted_db,mu=mu,sigma=sigma,
             shadow=ch.shadow_db.mean(),key=ch.key,hold_db=link.db(hold),full_db=link.db(df),base_db=link.db(db) if a.cut else None,
             status=status,outcome=out,drift=session.tracker.events[-1]['drift'],**air))
    rec=torch.cat(pics)
    for row,(ps,ss,l) in zip(rows,score(gt,rec)):row.update(psnr=ps,ms_ssim=ss,lpips=l)
    result=dict(job=job,rows=rows)
    return (result,rec.byte().permute(0,2,3,1).cpu().numpy()) if frames else result
if __name__=='__main__':
    j=Job(V,ds.names(V)[0],S,T,1024,0)
    vals=[]
    for canonical,graph in [(False,False),(False,True),(True,False)]:
        t=time.time()
        vals.append(run(j,canonical,graph))
        print(canonical,graph,time.time()-t,[a['outcome'] for a in vals[-1]['rows']],flush=True)
    assert vals[0]==vals[1]
    fields='first tx_first retry rescue detail_sent charged outcome mode status drift'.split()
    totals=lambda d:{k:[row[k] for row in d['rows']] for k in fields}
    dump('sanity_r2.json',dict(eager=vals[0],graph_equal=True,canonical=vals[2],wireless_equal=totals(vals[0])==totals(vals[2]),fields=fields))
    print('wireless_equal',totals(vals[0])==totals(vals[2]))
