from data import *

LOCK=json.loads((C/'lock.json').read_text())
U,S,B,F,R,RF,A,O=('Uncorrected','SingleSweep_0123','BottomFirst_2301','CodecPilot_Flip2',
    'CodecPilot_Revisit','CodecPilot_RevisitFlip2','CodecPilot_AdaptiveAlarm','Oracle_Phase_CSI')
PO,ML,J,H,ZA,ZR=('PunctureOnly_OraclePhase','PilotOnly_ML','PilotInit + CodecPilot_12Step',
    'Hybrid_BlindRevisit_Plus_PilotSign','ZeroPilot_AdaptiveAlarm','ZeroPilot_RevisitFlip2')
E,Q6,Q8,FIX,CAL=('Exact_Float32_RMS','Quantized_6Bit_LogRMS','Quantized_8Bit_LogRMS',
                 'ZeroBit_FixedTrainMean_RMS','ZeroBit_SelfCalibrated_RMS')
BITS={E:32,Q6:6,Q8:8,FIX:0,CAL:0}
C1=(U,S,B,F,R,RF,A,O)
STD=[0,1,2,3]
BOT=[2,3,0,1]

def scalar(r,db,mode):
    tr=LOCK[str(db)]
    if mode==E:
        return r
    if mode in (FIX,CAL):
        return torch.full_like(r,tr['train_mean'])
    lo,hi=math.log(tr['train_min']),math.log(tr['train_max'])
    steps=2**BITS[mode]-1
    v=((r.log()-lo)/(hi-lo)).clamp(0,1)
    return ((v*steps).round()*((hi-lo)/steps)+lo).exp()

def split_pilots(y,k):
    if not k:
        return y,None,None
    ids=pilot_ids(k)
    pilots=y.flatten(2)[:,:,ids]
    z=y.clone().contiguous()
    z.flatten(2)[:,:,ids]=0
    m=torch.full_like(z[:1],1+1j).contiguous()
    m.flatten(2)[:,:,ids]=0
    return z,pilots,unpack(m)

@torch.no_grad()
def refine(project,y,rms,db,a,mask=None,pilots=None):
    a=a.clone()
    v,m=torch.zeros_like(a),torch.zeros_like(a)
    for i in range(12):
        with torch.enable_grad():
            a.requires_grad_(True)
            loss=score(project,y,rms,db,a,mask)
            if pilots is not None:
                p=pilots*unit(-a).unsqueeze(-1)-1
                loss=loss+torch.view_as_real(p).square().sum((1,2,3))/8192
            g,=torch.autograd.grad(loss.sum()*128,a)
        g=g/128
        a.requires_grad_(False)
        m.lerp_(g,.1)
        v.lerp_(g.square(),.001)
        step=(m/(1-.9**(i+1)))/((v/(1-.999**(i+1))).sqrt()+1e-8)
        a.add_(step,alpha=-.135*(.15+.85*.5*(1+math.cos(math.pi*i/11))))
    return a

@torch.no_grad()
def calibrate_rms(project,y,rms,db,a,mask):
    tr=LOCK[str(db)]
    best=score(project,y,rms,db,a,mask)
    for v in np.geomspace(tr['train_min'],tr['train_max'],9):
        r=torch.full_like(rms,float(v))
        loss=score(project,y,r,db,a,mask)
        rms=torch.where((loss<best)[:,None],r,rms)
        best=torch.minimum(best,loss)
    return rms

def alarm(project,y,r,db,state):
    a,best=state
    idx=torch.where(best>LOCK[str(db)]['q95'])[0]
    out=a.clone()
    if len(idx):
        args=project,y[idx],r[idx],db
        fl=sweep(*args,BOT,state=(a[idx],best[idx]),flip=True)
        out[idx]=sweep(*args,BOT[:3][::-1],state=fl)[0]
    return out

def coarse(project,y,r,db,method,mask=None):
    args=project,y,r,db
    order=BOT if method in (B,A,ZA) else STD
    state=sweep(*args,order,mask)
    if method in (A,ZA):
        return alarm(*args,state)
    if method in (F,RF,ZR):
        state=sweep(*args,order,mask,state,True)
    if method in (R,RF,ZR,H):
        state=sweep(*args,[2,1,0],mask,state)
    return state[0]

def hybrid(q,pilots):
    reverse=(pilots.sum(-1)*unit(-q)).real<0
    return q+reverse.float()*math.pi

def once(project,y,r,db,k,method,truth=None):
    z,pilots,mask=split_pilots(y,k)
    if method in (PO,O):
        return truth
    if method==U:
        return y.real.new_zeros(len(y),4)
    if method in (ML,J):
        a=pilots.sum(-1).angle()
        if method==ML:
            return a
    else:
        a=coarse(project,z,r,db,method,mask)
        if method==H:
            a=hybrid(a,pilots)
    return refine(project,z,r,db,a,mask,pilots)

def batches(n,bs=16):
    for i in range(0,n,bs):
        yield slice(i,min(i+bs,n))

@torch.no_grad()
def blind(project,y,r,db,full):
    # Share identical prefixes, and refine identical (row, grid point) just once.
    starts={m:[] for m in ((S,B,F,R,RF,A) if full else (ZR,ZA))}
    losses=[]
    for sl in batches(len(y)):
        args=project,y[sl],r[sl],db
        bot=sweep(*args,BOT)
        losses.append(bot[1])
        starts[A if full else ZA].append(alarm(*args,bot))
        std=sweep(*args,STD)
        fl=sweep(*args,STD,state=std,flip=True)
        if full:
            starts[S].append(std[0])
            starts[B].append(bot[0])
            starts[F].append(fl[0])
            rev=sweep(*args,[2,1,0],state=std)[0]
            starts[R].append(rev)
            changed=torch.where((std[0]!=fl[0]).any(1))[0]
            fr=rev.clone()
            if len(changed):
                fr[changed]=sweep(project,y[sl][changed],r[sl][changed],db,[2,1,0],
                                  state=(fl[0][changed],fl[1][changed]))[0]
            starts[RF].append(fr)
        else:
            starts[ZR].append(sweep(*args,[2,1,0],state=fl)[0])
    aa=torch.stack([torch.cat(v) for v in starts.values()])
    ix=torch.arange(len(y),device=y.device).expand(*aa.shape[:2])
    ids,inv=torch.unique(torch.cat([ix[...,None],aa],2).flatten(0,1),dim=0,return_inverse=True)
    refined=[]
    for sl in batches(len(ids)):
        rows=ids[sl,0].long()
        refined.append(refine(project,y[rows],r[rows],db,ids[sl,1:]))
    res=torch.cat(refined)[inv].reshape_as(aa)
    return dict(zip(starts,res)),torch.cat(losses),dict(zip(starts,aa))
