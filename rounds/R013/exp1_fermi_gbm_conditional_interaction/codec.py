"""R013 closed wire protocol. No file or dataset access in the receiver."""
import binascii
import struct

import numpy as np

NAMES = """B00_ZeroByte_Prior B01_Marginal_DirectBayes B02_Marginal_IndepProduct
B03_AdaptiveMarginal_Combinadic_Rice B04_GlobalTilt_Q8 B04_GlobalTilt_Q16
B04_GlobalTilt_Q32 B05_Exact_U_Integer B06_TwoSegment_ChangePoint_Hardness
B07_MultiBasis_Legendre_LogLinear B08_2D_Haar_RateDistortion B09_Direct_Quantized_Table
B10_SparseResidual_Combinadic_Rice B11_LowRank_IPF_LogLinear B12_KLT_PCA_TaskPredictor
Proposed_OrthoMultiscale_Interaction""".split()
DIAGS = "Marginals GlobalTilt MultiBasis 2D_Haar KLT Proposed_OrthoLocal".split()
BUDGETS = (48, 96, 192)
U, V = 2*np.arange(32)-31, 2*np.arange(8)-7
UV = np.outer(U, V)
Q = ([(i,i+4,j,j+2) for i in range(0,32,4) for j in range(0,8,2)]
     + [(i,i+8,a,b) for i in range(0,32,8) for a,b in [(0,2),(2,5),(4,8),(5,8)]]
     + [(i,i+2,a,b) for i in range(2,18,2) for a,b in [(0,3),(3,8)]])
L, R, A, B = np.array(Q).T


def queries(x):
    s = np.zeros((33,9), dtype=np.int64)
    s[1:,1:] = x.cumsum(0).cumsum(1)
    return (s[-1,-1], s[R,8]-s[L,8], s[32,B]-s[32,A],
            s[R,B]-s[L,B]-s[R,A]+s[L,A])


def hyper(n, r, c, t):
    if not 0 < r < n or not 0 < c < n:
        return 0., 1., False
    lo, hi = max(0,r+c-n), min(r,c)
    m = (r+1)*(c+1)//(n+2)
    assert lo <= t <= hi and lo <= m <= hi
    i = np.arange(lo,hi,dtype=float)
    a, b = (c-i)*(r-i), (i+1)*(n-c-r+i+1)
    j = m-lo
    p = np.ones(hi-lo+1)
    with np.errstate(under="ignore"):
        p[:j] = np.cumprod((b[:j]/a[:j])[::-1])[::-1]
        p[j+1:] = np.cumprod(a[j:]/b[j:])
    k = t-lo
    z = p.sum()
    return np.clip((2*p[:k].sum()+p[k])/z-1,-1,1), min(1., p[k:].sum()/z), True


def labels(x):
    n,r,c,t = queries(x)
    y,p,v = np.array([hyper(int(n),*map(int,z)) for z in zip(r,c,t)]).T
    return y, (p <= .05).astype(float), v.astype(bool)


def haar(n):
    h = [np.ones(n)/np.sqrt(n)]
    w = n
    while w >= 2:
        for i in range(0,n,w):
            a = np.zeros(n)
            a[i:i+w//2], a[i+w//2:i+w] = 1, -1
            h.append(a/np.sqrt(w))
        w //= 2
    return np.array(h)


HT, HE = haar(32), haar(8)


def local_basis():
    # Rotate the complete double-contrast basis so its first row is pure tilt.
    d = np.kron(HT[1:], HE[1:])
    h = d @ UV.ravel()/np.linalg.norm(UV)
    h[0] += np.copysign(1.,h[0])
    d = (d - 2*np.outer(h,h@d)/(h@h))[1:]
    assert np.max(abs(d@UV.ravel())) < 1e-11
    assert np.max(abs(d@d.T-np.eye(len(d)))) < 1e-12
    assert all(np.max(abs(d.reshape(-1,32,8).sum(i))) < 1e-12 for i in (1,2))
    return d


def legendre(t):
    return np.linalg.qr(np.vander(t.astype(float),4,increasing=True))[0].T


PT, PE = legendre(U), legendre(V)
POLY = np.array([np.outer(PT[i],PE[j]).ravel() for i,j in
                 [(1,1),(2,1),(1,2),(2,2),(3,1),(1,3)]])


def pack(values, widths):
    word = pos = 0
    for v,w in zip(values,widths,strict=True):
        assert 0 <= v < 1 << w
        word |= int(v) << pos
        pos += w
    return word.to_bytes((pos+7)//8,"little")


def unpack(raw,widths):
    word = int.from_bytes(raw,"little")
    out = []
    for w in widths:
        out.append(word & ((1<<w)-1))
        word >>= w
    assert not word
    return np.array(out)


def widths(size):
    bits = min(1280,8*(size-4))
    return [bits//40 + int(i < bits%40) for i in range(40)]


def marginal(x, size, adaptive=False):
    if not size:
        return b""
    n = int(x.sum())
    r,c = x.sum(1), x.sum(0)
    out = struct.pack("<I",n)
    if adaptive:
        dr = np.diff(r)
        zz = np.where(dr>=0,2*dr,-2*dr-1)
        w,k = int(max(zz)).bit_length(),int(max(c)).bit_length()
        if w<=31 and k<=31 and 32+31*w+8*k <= (size-6)*8:
            code = pack([r[0],*zz,*c],[32]+[w]*31+[k]*8)
            return (out+bytes([w+1,k])+code).ljust(size,b"\0")
        out += b"\0"
        size -= 1
    ws = widths(size)
    counts = np.r_[r,c]
    if min(ws)>=n.bit_length():
        v = counts
    else:
        v = np.rint(np.sqrt(counts/max(1,n))*(2.**np.array(ws)-1)).astype(int)
    return out+pack(v,ws).ljust(size-4,b"\0")


def read_marg(raw, adaptive=False):
    n, = struct.unpack("<I",raw[:4])
    if adaptive and raw[4]:
        w,k = raw[4]-1,raw[5]
        a = unpack(raw[6:],[32]+[w]*31+[k]*8)
        d = a[1:32]
        r = np.cumsum(np.r_[a[0],np.where(d%2,-(d+1)//2,d//2)])
        assert r.sum()==a[32:].sum()==n
        return r.astype(float),a[32:].astype(float)
    ws = widths(len(raw)-int(adaptive))
    a = unpack(raw[4+int(adaptive):],ws).astype(float)
    if min(ws)<n.bit_length():
        a = (a/(2.**np.array(ws)-1))**2
        for part in (a[:32],a[32:]):
            if part.sum()==0:
                part.fill(1)
            part *= n/part.sum()
    return a[:32],a[32:]


def rho(r,c,u):
    r,c = r.astype(float),c.astype(float)
    n = r.sum()
    a,b = r@U,c@V
    den = np.sqrt(max(0.,n*(r@(U*U))-a*a)*max(0.,n*(c@(V*V))-b*b))
    return np.clip((n*u-a*b)/max(1.,den),-1,1)


def tilt(x):
    return rho(x.sum(1),x.sum(0),int((x*UV).sum()))


def change(x):
    n = max(1,x.sum())
    r,h = x.sum(1),x@V
    at = np.arange(4,29)
    w = r.cumsum()[at-1]
    a = h.cumsum()[at-1]
    diff = a/np.maximum(w,1)-(h.sum()-a)/np.maximum(n-w,1)
    m = int(at[np.argmax(w*(n-w)*diff**2)])
    def segment(y):
        t = np.arange(len(y))
        mass = max(1,y.sum())
        mu = (y@V).sum()/mass
        slope = ((t-t@y.sum(1)/mass)@(y@V))/mass/len(y)
        return (mu-h.sum()/n)/14,slope/7
    return bytes([m])+pack(quant([*segment(x[:m]),*segment(x[m:])],10)+511,[10]*4)


def quant(a,bits=8):
    return np.rint(np.clip(a,-1,1)*((1<<(bits-1))-1)).astype(np.int64)


def simplex(x,n):
    a = np.maximum(x,0).astype(float)
    if not a.any():
        a.fill(1)
    a *= int(n)/a.sum()
    y = a.astype(np.int64)
    k = int(n)-y.sum()
    y.ravel()[np.argsort((y-a).ravel(),kind="stable")[:k]] += 1
    assert y.sum()==int(n)
    return y


def base(rc):
    r,c = rc
    return np.outer(r,c)/max(1,r.sum())


def residual(x,rc):
    e = base(rc)
    return (x-e)/np.sqrt(np.maximum(e,1.))


def scales(rc,d):
    # Exact fixed-margin conditional SD of each linear contrast.
    r,c = rc
    n = max(1,r.sum())
    p,q = r/n,c/n
    h = d.reshape(-1,32,8)
    m = h@q
    var = (h*h)@q@p - (m*m)@p - ((p@h)**2)@q + (m@p)**2
    return np.sqrt(np.maximum(1e-12,var*n*n/max(n-1,1)))


def local(x,d):
    rc = x.sum(1),x.sum(0)
    return (d@(x-base(rc)).ravel())/scales(rc,d)


def sparse(z,k,wt):
    ids = np.argsort(-abs(z)*wt,kind="stable")[:k]
    scale = np.float16(max(1e-6,min(65504.,max(abs(z[ids])))))
    return struct.pack("<e",scale)+np.stack((ids,quant(z[ids]/float(scale))),1).astype("u1").tobytes()


def unsparse(raw,size):
    s, = struct.unpack("<e",raw[:2])
    z = np.zeros(size)
    z[np.frombuffer(raw[2::2],"u1")] = np.frombuffer(raw[3::2],"i1").astype(float)*s/127
    return z


def lowrank(x,rc,budget):
    p,s,q = np.linalg.svd(residual(x,rc),full_matrices=False)
    out = b""
    for i in range(1+int(budget==192)):
        z = np.r_[p[:,i],q[i]]
        if budget==48:
            # 40 int8 coordinates cannot fit. Four-level companding in 10 B.
            code = pack(np.digitize(z,[-.21,0,.21]),[2]*40)
        else:
            code = quant(z).astype("i1").tobytes()
        out += code+bytes([int(quant(np.log1p(s[i])/8))])
    return out


def ipf(raw,rc,budget):
    e = base(rc)
    z = np.zeros_like(e)
    width = 11 if budget==48 else 41
    for j in range(0,len(raw),width):
        b = raw[j:j+width]
        if width==11:
            a = np.array([-.38,-.09,.09,.38])[unpack(b[:-1],[2]*40)]
        else:
            a = np.frombuffer(b[:-1],"i1").astype(float)/127
        p,q = a[:32],a[32:]
        z += np.expm1(b[-1]*8/127)*np.outer(p,q)/max(1e-9,np.linalg.norm(p)*np.linalg.norm(q))
    t = e*np.exp(np.clip(z/np.sqrt(np.maximum(e,1)),-4,4))
    for _ in range(15):
        t *= (rc[0]/np.maximum(1e-20,t.sum(1)))[:,None]
        t *= rc[1]/np.maximum(1e-20,t.sum(0))
    # Close any finite-iteration residual with a nonnegative transportation
    # correction. Remove only excess mass, then couple the deficits by product.
    r,c = rc
    if np.max(abs(t.sum(1)-r))>1e-9:
        t *= np.minimum(1,r/np.maximum(1e-20,t.sum(1)))[:,None]
        t *= np.minimum(1,c/np.maximum(1e-20,t.sum(0)))
        u,v = np.maximum(0,r-t.sum(1)),np.maximum(0,c-t.sum(0))
        if u.sum():
            t += np.outer(u,v)/u.sum()
    assert t.min()>=0 and max(abs(t.sum(1)-r).max(),abs(t.sum(0)-c).max())<1e-8
    return t


def haar_vector(x):
    return (HT@np.sqrt(x+3/8)@HE.T).ravel()


def project(x,f):
    return (labels(x)[0]-f["center"])@f["pca"].T


def interaction(x,cfg,f,rc):
    i,b,m,w = cfg
    if i<=3:
        return b""
    if i<=6:
        return int(quant(tilt(x),8*w)).to_bytes(w,"little",signed=True)
    if i==7:
        return struct.pack("<q",int((x*UV).sum()))
    if i==8:
        return change(x)
    if i==9:
        return quant(local(x,POLY)/64,16).astype("<i2").tobytes()
    if i==10:
        ids = f["order"][:w]
        return quant((haar_vector(x)[ids]-f["hm"][ids])/f["hs"][ids]).astype("i1").tobytes()
    if i==11:
        rows = {48:8,96:16,192:32}[b]
        bits = 3 if b==48 else 4
        n = x.sum()
        z = x.reshape(rows,-1,8).sum(1)
        q = np.rint((2**bits-1)*np.sqrt(z.ravel()/max(1,z.max()))).astype(int)
        return struct.pack("<I",n)+pack(q,[bits]*len(q))
    if i==12:
        return sparse(residual(x,rc).ravel(),(w-2)//2,1.)
    if i==13:
        return lowrank(x,rc,b)
    if i==14:
        bits = 16 if w>=128 else 8
        k = w*8//bits
        return quant(project(x,f)[:k]/f["ps"][:k],bits).astype("<i2" if bits==16 else "i1").tobytes()
    assert i==15
    z = local(x,f["dict"])
    return struct.pack("<h",int(quant(tilt(x),16)))+sparse(z,(w-4)//2,f["wt"])


def payload(x,cfg,f):
    i,b,m,w = cfg
    a = marginal(x,m,i==3)
    rc = read_marg(a) if i in (12,13) else None
    z = interaction(x,cfg,f,rc)
    assert len(a)==m and len(z)==w and 18+m+w<=b
    return (a+z).ljust(b-18,b"\0")


def encode_packet(X_tx, anchor_met, tx_det_idx, seq_id, method_cfg):
    mode, cfg, f = method_cfg
    i,b,m,w = cfg
    h = struct.pack("<HBBH",seq_id,i,0,b-8)
    data = struct.pack(">dBB",float(anchor_met),int(tx_det_idx)<<4,mode)+payload(X_tx,cfg,f)
    return h+struct.pack("<H",binascii.crc_hqx(h+data,65535))+data


class CRCError(ValueError):
    pass


def parse(pkt,f):
    if type(pkt) is not bytes or len(pkt)<18:
        raise ValueError("frame")
    seq,i,flags,n,crc = struct.unpack("<HBBHH",pkt[:8])
    if binascii.crc_hqx(pkt[:6]+pkt[8:],65535)!=crc:
        raise CRCError("CRC-16/CCITT-FALSE")
    mode = pkt[17]
    cfg = tuple(map(int,f["modes"][mode]))
    kind,b,m,w = cfg
    if (len(pkt)!=b or n!=b-8 or flags or kind!=i or pkt[16]%16 or pkt[16]>>4>=12
            or mode>=3*len(NAMES) or any(pkt[18+m+w:])):
        raise ValueError("invalid mode or padding")
    return mode,cfg,pkt[18:18+m],pkt[18+m:18+m+w]


def marg_features(rc):
    r,c = rc
    n = max(1,r.sum())
    p,q = r/n,c/n
    pr,pc = np.r_[0,p.cumsum()],np.r_[0,q.cumsum()]
    a,b = pr[R]-pr[L],pc[B]-pc[A]
    sd = n*np.sqrt(np.maximum(0,a*b*(1-a)*(1-b))/max(1,n-1))
    return np.concatenate((p,q,[np.log(n),p.argmax(),p@p,q@q,
                               -p@np.log(p+1e-15),-q@np.log(q+1e-15)],
                           a*b,sd,np.outer(p,q).ravel()))


def independent_rank(rc):
    r,c = rc
    n = max(1,round(r.sum()))
    sr,sc = np.r_[0,simplex(r,n).cumsum()],np.r_[0,simplex(c,n).cumsum()]
    return np.array([hyper(n,int(a),int(b),round(a*b/n))[0]
                     for a,b in zip(sr[R]-sr[L],sc[B]-sc[A])])


def features(cfg,raw,z,f,free=None):
    i,b,m,w = cfg
    rc = free if free is not None else read_marg(raw,i==3) if m else None
    vec = []
    if rc is not None:
        vec.append((marg_features(rc)-f["mm"])@f["mp"])
    direct = np.zeros(64)
    table = None
    if i==2:
        direct = independent_rank(rc)
    elif 4<=i<=7:
        t = int.from_bytes(z,"little",signed=True)
        a = t/((1<<(8*w-1))-1) if i!=7 else rho(*rc,t)
        vec.append([a,a*a,a*np.sqrt(sum(rc[0]))])
        if i==7:
            vec.append([t/sum(rc[0])])
    elif i==8:
        vec.append(np.r_[z[0],(unpack(z[1:],[10]*4)-511)/511])
    elif i==9:
        vec.append(np.frombuffer(z,"<i2").astype(float)/32767*64)
    elif i==10:
        ids = f["order"][:w]
        h = f["hm"].copy()
        h[ids] += np.frombuffer(z,"i1").astype(float)*f["hs"][ids]/127
        vec.append(h[ids])
        table = np.maximum(0,HT.T@h.reshape(32,8)@HE)**2-3/8
    elif i==11:
        bits = 3 if b==48 else 4
        n, = struct.unpack("<I",z[:4])
        q = unpack(z[4:],[bits]*((len(z)-4)*8//bits)).reshape(-1,8)
        table = simplex(np.repeat(q*q,32//len(q),axis=0),n)
        vec.append((marg_features((table.sum(1),table.sum(0)))-f["mm"])@f["mp"])
    elif i==12:
        e = base(rc)
        table = e+unsparse(z,256).reshape(32,8)*np.sqrt(np.maximum(1,e))
    elif i==13:
        table = ipf(z,rc,b)
    elif i==14:
        bits = 16 if w>=128 else 8
        a = np.frombuffer(z,"<i2" if bits==16 else "i1").astype(float)
        coords = a*f["ps"][:len(a)]/((1<<(bits-1))-1)
        vec.append(coords)
        direct = np.clip(f["center"]+coords@f["pca"][:len(a)],-1,1)
    elif i==15:
        t = struct.unpack("<h",z[:2])[0]/32767
        vec.append([t,t*t,t*np.sqrt(rc[0].sum())])
        d = f["dict"]
        a = unsparse(z[2:],len(d))*scales(rc,d)
        r,c = rc
        n = max(1.,r.sum())
        vu = r@(U-r@U/n)**2
        vv = c@(V-c@V/n)**2
        table = base(rc)+(a@d).reshape(32,8)+UV*t*np.sqrt(vu*vv)/np.sum(UV**2)
    if table is not None:
        n = round(rc[0].sum() if rc is not None else np.maximum(table,0).sum())
        direct = labels(simplex(table,n))[0]
        vec.append(direct)
    return np.concatenate(vec), direct


def predict(mode,x,direct,f):
    if mode<48 and mode%16==0:
        return f["prior"][0], f["prior"][1]
    key = str(mode)
    mu,sd = f["norm"+key]
    y,p = (np.r_[1,(x-mu)/sd]@f["head"+key]).reshape(2,64)
    if mode<48 and mode%16==2:
        y = direct
    else:
        y += f["blend"][mode]*direct
    return np.clip(y,-1,1),np.clip(p,0,1)


def decode_both(pkt,frozen_bundle):
    mode,cfg,a,z = parse(pkt,frozen_bundle)
    if cfg[0]==0:
        return tuple(frozen_bundle["prior"])
    return predict(mode,*features(cfg,a,z,frozen_bundle),frozen_bundle)


def decode_and_predict(pkt: bytes, frozen_bundle) -> np.ndarray:
    return decode_both(pkt,frozen_bundle)[0]


def decode_diag(mode,raw,f):
    cfg = tuple(map(int,f["modes"][mode]))
    a = np.frombuffer(raw[:160],"<u4").astype(float)
    assert mode>=48 and len(raw)==160+cfg[3] and a[:32].sum()==a[32:].sum()
    return predict(mode,*features(cfg,b"",raw[160:],f,(a[:32],a[32:])),f)
