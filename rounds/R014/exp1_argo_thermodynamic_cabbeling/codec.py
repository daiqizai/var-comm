"""Network byte order, CRC-16/CCITT-FALSE. No entity-dependent decoder state."""
import binascii
import struct
from functools import lru_cache
import numpy as np
from scipy.fft import dct
from scipy.interpolate import PchipInterpolator
from scipy.linalg import block_diag
from scipy.cluster.vq import kmeans2

if __package__:
    from . import eos80 as e
    from .profiles import SEED
else:
    import eos80 as e
    from profiles import SEED

NAMES="""B00_ZeroByte_Prior B01_DensityOnly_UniformPCHIP B02_DensityOnly_EOF_Int8
B03_DemeanedTemp_DCT_QuadAssassin B04_Bivar_UniformGrid_PCHIP B05_Bivar_DCT_FixedOrder
B06_Bivar_Haar_FixedOrder B07_Joint_TS_Unweighted_EOF B08_Joint_RhoSpice_Unweighted_EOF
B09_TaskJacobian_Weighted_KLT B10_AdaptiveBreakpoint_Spline_Indexed Proposed_ThermoRegime_CurvatureKLT""".split()
DCT=dct(np.eye(100),norm="ortho",axis=0)
Z=np.arange(100)
RATIOS=(0,.2,.25,.35,.5,.7,.75,1.)
POLICIES=("FullRep","OddEven_SymMDC")+tuple(f"PET_{r:.2f}" for r in RATIOS)
Q=(.05,.25,.45)

def frame(method,flag,slot,budget,payload):
    head=struct.pack(">BBBHB",164,method,flag,slot,budget)
    assert len(payload)==budget-8
    return head+struct.pack(">H",binascii.crc_hqx(head+payload,65535))+payload

def parse(pkt):
    if type(pkt)!=bytes or len(pkt)<8 or binascii.crc_hqx(pkt[:6]+pkt[8:],65535)!=int.from_bytes(pkt[6:8],"big"):
        raise ValueError("CRC")
    magic,m,f,i,b=struct.unpack(">BBBHB",pkt[:6])
    if magic!=164 or b!=len(pkt) or b not in (9,32,64,68,69):
        raise ValueError("frame")
    return m,f,i,b,pkt[8:]

def haar():
    basis=[np.ones(100)/10]
    def bisect(l,h):
        if h-l<2:
            return
        k=(l+h)//2
        v=np.zeros(100)
        v[l:k]=1/(k-l)
        v[k:h]=-1/(h-k)
        basis.append(v/np.linalg.norm(v))
        bisect(l,k)
        bisect(k,h)
    bisect(0,100)
    return np.stack(basis)

def eigen(c):
    return np.linalg.eigh(c)[1][:,::-1]

def transform(x,weight=None,global_cov=None):
    """Return analysis and synthesis matrices. Resolve local null-space ties
    by training variance projected onto the exact zero eigenspace."""
    mu=x.mean(0)
    d=x-mu
    if weight is None:
        a=np.diag(1/x.std(0))
    else:
        v,u=np.linalg.eigh(weight)
        assert v.min()>0
        a=(u*np.sqrt(v))@u.T
    z=d@a
    phi=eigen(z.T@z)
    if global_cov is not None and len(x)<=len(mu):
        null=phi[:,len(x)-1:]
        n=a@null
        phi[:,len(x)-1:]=null@eigen(n.T@global_cov@n)
    return mu,a@phi,np.linalg.solve(a,phi).T

def fit(y):
    ref=e.reference(y)
    x=e.coordinates(y,ref)
    r,pi=e.split(x)
    d=r-r.mean(0)
    reg=np.linalg.solve(d.T@d+.01*np.eye(100),d.T@(pi-pi.mean(0)))
    weights=np.stack([e.information(v,ref) for v in y])
    w=weights.mean(0)
    models={2:transform(r,np.eye(100)),7:transform(y),8:transform(x),9:transform(x,w)}
    for method,basis in [(5,DCT),(6,haar())]:
        u=block_diag(basis,basis)
        order=np.argsort(-(((x-x.mean(0))@u.T).var(0)*np.diag(u@w@u.T)))
        models[method]=(x.mean(0),u[order].T,u[order])
    s,t=e.split(y)
    features=np.column_stack((np.argmax(abs(np.diff(t)),1),t.mean(1),s.mean(1),
                              t[:,0]-t[:,-1],pi.std(1)))
    features=(features-features.mean(0))/features.std(0)
    local={}
    for count in (2,4,8):
        _,labels=kmeans2(features,count,iter=50,minit="++",seed=SEED)
        local[count]=[transform(x[labels==k],weights[labels==k].mean(0),np.cov(x.T))
                      for k in range(count)]
    return dict(ref=ref,prior=y.mean(0),mu=x.mean(0),reg=reg,models=models,
                local=local,iso_scale=((pi-pi.mean(0)-d@reg)@DCT[1:].T).std(0),
                settings={},channel={})

def condition(r,f):
    rm,pm=e.split(f["mu"])
    return e.join(r,pm+(r-rm)@f["reg"])

def salinity(t,r):
    s=np.full_like(t,35.)
    for _ in range(7):
        s=np.clip(s+(r-e.sigma(s,t))/e.grad(s,t)[0],2,42)
    return s

def affine(x):
    # One offset and one step per variable. Round offset downward.
    off=x.min(1).astype(">f2")
    off=np.where(off>x.min(1),np.nextafter(off,np.float16(-np.inf)),off).astype(float)
    step=np.maximum((x.max(1)-off)/255,2**-24).astype(">f2").astype(float)
    q=np.clip(np.rint((x-off[:,None])/step[:,None]),0,255).astype("u1")
    return np.column_stack((off,step)).astype(">f2").tobytes(),q

def breakpoints(x,n):
    p=[0,99]
    v=x.reshape(2,100)
    while len(p)<n:
        approx=PchipInterpolator(p,v[:,p],axis=1)(Z)
        err=(((v-approx)/np.array([[e.TR],[.01]]))**2).sum(0)
        err[p]=-1
        p.append(int(np.argmax(err)))
        p.sort()
    return np.array(p)

def grid_encode(x,m,b):
    if m==10:
        k=breakpoints(x,(b-16)//3)
        data=x.reshape(2,100)[:,k]
    else:
        n=b-12 if m==1 else (b-16)//2
        k=np.linspace(0,99,n)
        data=PchipInterpolator(Z,x.reshape(2,100)[:1 if m==1 else 2],axis=1)(k)
    head,q=affine(data)
    if m==10:
        q=np.vstack((k.astype("u1"),q))
    return (head+q.T.tobytes()).ljust(b-8,b'\0')

def grid_decode(p,m,f):
    d=1 if m==1 else 2
    a=np.frombuffer(p,">f2",2*d).astype(float).reshape(d,2)
    q=np.frombuffer(p,"u1",offset=4*d)
    if m==10:
        k,*q=q[:len(q)//3*3].reshape(-1,3).T
        q=np.array(q)
    else:
        q=q.reshape(-1,d).T
        k=np.linspace(0,99,q.shape[1])
    v=PchipInterpolator(k,a[:,:1]+a[:,1:]*q,axis=1)(Z).ravel()
    return condition(v,f) if m==1 else v

@lru_cache(None)
def templates(size):
    # Monotone 8/6/4 bit bands. Adjust the final run to exhaust the budget.
    choices=[]
    for first in (1,.75,.5,.25,.125,0):
        n8=round(size*first)
        for portion in (0,.5,1):
            n6=int((size-n8)*8*portion/6)//2*2
            n4=(size-n8)*2-n6*3//2
            bits=(8,)*n8+(6,)*n6+(4,)*n4
            if bits not in choices:
                choices.append(bits)
    return choices

def groups(m,k,ids,f):
    if m in (5,6):
        return (np.linalg.norm(f["models"][m][2][ids,:100],axis=1)<.5).astype(int)
    return (ids>=k).astype(int)

def quantize(z,bits,group):
    limit=(1<<(np.array(bits)-1))-1
    scale=np.array([np.max(abs(z[group==j])/limit[group==j],initial=2**-24)
                    for j in (0,1)],dtype=">f2")
    unit=scale.astype(float)[group]
    q=np.clip(np.rint(z/unit),-limit,limit).astype(int)
    return q*unit,scale.tobytes(),q

@lru_cache(None)
def bit_index(bits):
    idx=np.repeat(np.arange(len(bits)),bits)
    shift=np.cumsum(bits)[idx]-1-np.arange(sum(bits))
    return idx,shift

def pack(q,bits):
    idx,shift=bit_index(bits)
    return np.packbits((q[idx]>>shift)&1).tobytes()

def unpack(p,bits,group):
    scale=np.frombuffer(p,">f2",2).astype(float)
    idx,shift=bit_index(bits)
    v=np.unpackbits(np.frombuffer(p,"u1",offset=4)).astype(int)
    u=np.bincount(idx,v<<shift)
    half=1<<(np.array(bits)-1)
    return np.where(u>=half,u-2*half,u)*scale[group]

def tx_coeff(y,m,b,f,setting):
    x=e.coordinates(y,f["ref"])
    if m==3:
        mu,a,_=f["models"][2]
        t=y[100:]
        return np.r_[((x[:100]-mu)@a)[:setting],(t-t.mean())@DCT[1:b-11-setting].T]
    mu,a,_=f["models"][m]
    return ((y if m==7 else x[:len(mu)])-mu)@a

def reconstruct(q,m,f,setting):
    if m==3:
        mu,_,a=f["models"][2]
        r=mu+q[:setting]@a[:setting]
        mean=e.inverse(condition(r,f),f["ref"])[100:].mean()
        t=np.clip(mean+q[setting:]@DCT[1:1+len(q)-setting],-2.5,38)
        return e.join(salinity(t,r),t)
    mu,_,a=f["models"][m]
    out=mu+q@a[:len(q)]
    if m==2:
        out=condition(out,f)
    if m==7:
        s,t=e.split(out)
        return e.join(s.clip(2,42),t.clip(-2.5,38))
    return e.inverse(out,f["ref"])

def layout(m,b,setting,f):
    bits=templates(b-12)[setting[0]] if m==9 else (8,)*(b-12)
    k=setting[1] if m==9 else setting if m==3 else 4
    return bits,groups(m,k,np.arange(len(bits)),f)

def search_local(y,f,b,settings):
    x=e.coordinates(y,f["ref"])
    estimates=[]
    payloads=[]
    for g,(mu,a,syn) in enumerate(f["local"][settings["K"]]):
        z=(x-mu)@a
        for tid in settings["templates"]:
            bits=templates(b-14)[tid]
            group=(np.arange(len(bits))>=4).astype(int)
            qhat,h,q=quantize(z[:len(bits)],bits,group)
            estimates.append(mu+qhat@syn[:len(bits)])
            payloads.append((g,tid,h,q,bits))
    losses=e.loss(y,e.inverse(np.array(estimates),f["ref"]))
    return losses.reshape(settings["K"],-1),payloads

def encode(y,method,budget,slot,f):
    m,b=method,budget
    setting=f["settings"][b].get(m)
    if m==0:
        p=bytes(b-8)
    elif m in (1,4,10):
        p=grid_encode(e.coordinates(y,f["ref"]),m,b)
    elif m==11:
        losses,options=search_local(y,f,b,setting)
        g,tid,h,q,bits=options[losses.argmin()]
        p=bytes([g,tid])+h+pack(q,bits)
    else:
        bits,group=layout(m,b,setting,f)
        z=tx_coeff(y,m,b,f,setting)[:len(bits)]
        _,h,q=quantize(z,bits,group)
        p=h+pack(q,bits)
    return frame(m,0,slot,b,p)

def decode(pkt_bytes,frozen_model):
    m,flag,_,b,p=parse(pkt_bytes)
    f=frozen_model
    if flag:
        return decode_pair((pkt_bytes,),f)
    if m==254 and b==9:
        return Q[p[0]]
    setting=f["settings"][b].get(m)
    if m==0:
        return f["prior"].copy()
    if m in (1,4,10):
        return e.inverse(grid_decode(p,m,f),f["ref"])
    if m==11:
        g,tid=p[:2]
        mu,_,syn=f["local"][setting["K"]][g]
        bits=templates(b-14)[tid]
        z=unpack(p[2:],bits,(np.arange(len(bits))>=4).astype(int))
        return e.inverse(mu+z@syn[:len(z)],f["ref"])
    bits,group=layout(m,b,setting,f)
    return reconstruct(unpack(p,bits,group),m,f,setting)

def calibrate(y,f,b):
    settings=f["settings"][b]={}
    scores={}
    for m in (3,9):
        options=range(1,b-12) if m==3 else [(j,k) for j in range(len(templates(b-12))) for k in (1,2,4,8,12,16)]
        table={}
        for opt in options:
            bits,group=layout(m,b,opt,f)
            z=np.stack([tx_coeff(v,m,b,f,opt)[:len(bits)] for v in y])
            z=np.stack([quantize(v,bits,group)[0] for v in z])
            if m==9:
                mu,_,syn=f["models"][9]
                hat=e.inverse(mu+z@syn[:len(bits)],f["ref"])
            else:
                mu,_,syn=f["models"][2]
                r=mu+z[:,:opt]@syn[:opt]
                mean=e.inverse(condition(r,f),f["ref"])[:,100:].mean(1,keepdims=True)
                t=np.clip(mean+z[:,opt:]@DCT[1:1+len(bits)-opt],-2.5,38)
                hat=e.join(salinity(t,r),t)
            table[opt]=e.loss(y,hat).mean()
        settings[m]=min(table,key=table.get)
        scores[m]={str(k):v for k,v in table.items()}
    # Greedy calibration of a four-template menu. TX minimizes actual joint loss.
    best=np.inf
    scores[11]={}
    for K in f["local"]:
        menu=list(range(len(templates(b-14))))
        candidates=np.array([search_local(v,f,b,dict(K=K,templates=menu))[0].min(0) for v in y])
        selected=[]
        current=np.full(len(y),np.inf)
        for _ in range(4):
            risks=np.minimum(current[:,None],candidates).mean(0)
            risks[selected]=np.inf
            j=int(risks.argmin())
            selected.append(j)
            current=np.minimum(current,candidates[:,j])
        scores[11][K]=dict(loss=current.mean(),templates=selected,individual=candidates.mean(0))
        if current.mean()<best:
            best=current.mean()
            settings[11]=dict(K=K,templates=selected)
    return scores

@lru_cache(None)
def description(m,policy,side,b,tid):
    """Each description carries its own scales and all regime information.
    The 69th byte extends the 68-byte mode stream by one coefficient."""
    base=templates(64-(14 if m==11 else 12))[tid]
    n=len(base)
    if policy==0:
        rep=n
    elif policy==1:
        rep=0
    else:
        rep=round(RATIOS[policy-2]*n)
    tail=np.arange(n-rep)
    if policy==2: # progressive, contiguous enhancement
        tail=rep+side*(n-rep)+tail
    else:
        tail=rep+2*tail+side
    ids=np.r_[np.arange(rep),tail]
    extra=b-64
    if extra:
        start=2*n-rep
        if rep==n:
            more=np.arange(extra)
        else:
            more=2*np.arange(extra)+side
        ids=np.r_[ids,start+more]
    return base+(8,)*extra,ids

def encode_pair(y,m,policy,total,slot,f,local_header=None):
    x=e.coordinates(y,f["ref"])
    if m==11:
        prefix=local_header
        g,tid=prefix
        mu,a,_=f["local"][f["settings"][64][11]["K"]][g]
    else:
        prefix=b""
        tid=f["settings"][64][9][0]
        mu,a,_=f["models"][9]
    z=(x-mu)@a
    packets=[]
    for side,b in enumerate((64,64) if total==128 else (68,69)):
        bits,ids=description(m,policy,side,b,tid)
        cut=4 if m==11 else f["settings"][64][9][1]
        _,h,q=quantize(z[ids],bits,(ids>=cut).astype(int))
        packets.append(frame(m,2+2*policy+side,slot,b,prefix+h+pack(q,bits)))
    return tuple(packets)

def pair_coordinates(packets,f):
    rows=[parse(p) for p in packets]
    m,flag,slot,b,p=rows[0]
    policy=flag//2-1
    if m not in (9,11) or policy not in range(len(POLICIES)):
        raise ValueError("policy")
    if m==11:
        g,tid=p[:2]
        mu,_,syn=f["local"][f["settings"][64][11]["K"]][g]
        cut=4
    else:
        tid,cut=f["settings"][64][9]
        mu,_,syn=f["models"][9]
    if len(rows)==2 and (set(r[1]%2 for r in rows)!={0,1} or
            sorted(r[3] for r in rows) not in ([64,64],[68,69])):
        raise ValueError("descriptions")
    z=np.zeros(200)
    counts=np.zeros(200)
    for method,fl,i,budget,data in rows:
        if method!=m or i!=slot or fl//2!=flag//2 or (m==11 and data[:2]!=p[:2]):
            raise ValueError("assembly")
        bits,ids=description(m,policy,fl%2,budget,tid)
        z[ids]+=unpack(data[2:] if m==11 else data,bits,(ids>=cut).astype(int))
        counts[ids]+=1
    return mu+(z/np.maximum(counts,1))@syn

def decode_pair(packets,f):
    if not packets:
        return f["prior"].copy()
    return e.inverse(pair_coordinates(packets,f),f["ref"])

def channel_entity(y,slot,f,header):
    packets=[]
    coords=[]
    for total in (128,137):
        for m in (9,11):
            for policy in range(len(POLICIES)):
                pair=encode_pair(y,m,policy,total,slot,f,header)
                packets.extend(pair)
                coords.extend(pair_coordinates(ps,f) for ps in (pair[:1],pair[1:],pair))
    estimates=e.inverse(np.stack(coords),f["ref"])
    values=e.loss(y,estimates).reshape(2,-1,3)
    zero=np.full((*values.shape[:2],1),e.loss(y,decode_pair((),f)))
    return packets,np.concatenate((zero,values),axis=2)

def risk(states,q):
    return q*(states[...,0]+states[...,3])+(.5-q)*(states[...,1]+states[...,2])

def freeze_channel(cal,f):
    states=np.stack([channel_entity(v,i,f,encode(v,11,64,i,f)[8:10])[1] for i,v in enumerate(cal)])
    for j,total in enumerate((128,137)):
        f["channel"][total]=[int(risk(states[:,j],q).mean(0).argmin()) for q in Q]
    return states.mean(0)
