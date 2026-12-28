"""All RX state is either a frozen training parameter or obtained from CRC-checked bytes."""
import struct
import zlib

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit

from data import N, CFG

HEADER = struct.Struct('<4sBBHII')
T = np.arange(228)
ANCHOR = T[np.arange(64)*228//64]
INDEX = np.arange(N).reshape(228, 16)
W = INDEX[ANCHOR, :2].ravel()
GAIN = np.flatnonzero(~np.isin(INDEX[:, :3], W))  # indices in flattened three planes
GAIN = INDEX[:, :3].ravel()[GAIN]
PULSES = INDEX[:, 4:].reshape(228, 4, 3)
# One rotating pulse in each frame and one extra every fourth frame.
PF = np.vstack([PULSES[T, T % 4], PULSES[T[:224:4], 1]])
PV = PULSES.reshape(-1, 3)[~np.isin(PULSES.reshape(-1, 3)[:, 0], PF[:, 0])]
F = np.r_[GAIN, PF.ravel()]
V = np.r_[PV.ravel(), INDEX[:, 3]]
ORDER = np.r_[W, F, V]
assert [len(i) for i in (W,F,V)] == [128,1408,2112]
assert np.array_equal(np.sort(ORDER), np.arange(N))
LEVEL = np.arange(16)*.5-5.5
GBITS = (np.arange(16)[:,None] >> np.arange(3,-1,-1)) & 1
R = CFG['fixed_r_bytes']
CAUSAL, BLOCK, MDCT, MDSQ = 10, 11, 12, 13
CL, CH, AL, AH = 20, 21, 22, 23
EL, EH = 24, 25
FIXED = {i:f'Fixed_CoreSweep_MDC_r{r}' for i,r in enumerate(R)}
FIXED.update({CAUSAL:'Fixed_OddEven_CausalAndBlockWiener_causal',
              BLOCK:'Fixed_OddEven_CausalAndBlockWiener_block',
              MDCT:'Fixed_MDCT_Subband_LBRR', MDSQ:'Fixed_MDSQ_Vaishampayan'})
MODES = [*FIXED, CL, CH, AL, AH, EL, EH]
LAGS = {CAUSAL:[1,3,5,7], BLOCK:[-3,-1,1,3]}
# Windows overlap by 64 samples. Both padded boundaries are coded.
n = np.arange(128) + .5
BASIS = ((2/64)**.5 * np.sin(np.pi*n/128)[:,None] *
         np.cos(np.pi/64*(n[:,None]+32)*(np.arange(64)+.5)))
BANDS = [np.arange(5), np.arange(5,64)]
ROWS = np.arange(58)
ENERGY = lambda a: np.sqrt(np.mean(a*a, axis=-1))


def u32(s):
    return struct.unpack('<I', struct.pack('<f', s))[0]


def metadata(v):
    s = v.std()
    # 24 high bits carry the positive float scale, 8 low bits the signed mean in s/128.
    m = round(128*v.mean()/s)
    assert -128 <= m <= 127
    return (u32(s) & ~255) | (m & 255)


def unpack_meta(meta):
    s = struct.unpack('<f', struct.pack('<I', meta & ~255))[0]
    if not np.isfinite(s) or s <= 0:
        raise ValueError('scale')
    return s * (((meta+128) % 256)-128) / 128, s


def normalized(v):
    m,s = unpack_meta(metadata(v))
    return (v-m)/s


def quant(x, levels=16):
    return np.clip(np.rint((np.log2(np.maximum(x,1e-10))+5.5)*2),0,levels-1).astype(int)


def target(z):
    frame = z.reshape(228,16)
    a = frame.reshape(228,4,4)
    idx = np.abs(a).argmax(-1)
    sign = np.take_along_axis(a,idx[...,None],axis=-1)[...,0] >= 0
    pulses = np.stack([sign,idx//2,idx%2],axis=-1)
    return np.column_stack([GBITS[quant(ENERGY(frame))],pulses.reshape(228,12)]).ravel().astype('u1')


def synth(q):
    # Conditional mean under the bit-product decoder.
    q = q.reshape(228,16)
    gain = 2**LEVEL[0]*np.prod(1 + q[:,:4]*(2.**np.array([4,2,1,.5])-1),axis=1)
    sign,hi,lo = q[:,4:].reshape(228,4,3).transpose(2,0,1)
    pos = np.stack([(1-hi)*(1-lo),(1-hi)*lo,hi*(1-lo),hi*lo],axis=-1)
    return (1.5*gain[:,None,None]*(2*sign-1)[:,:,None]*pos).ravel()


def context(w):
    bins = w.reshape(64,2) @ np.array([2,1])
    j = np.searchsorted(ANCHOR,T,side='right')-1
    a,b,c = [bins[np.maximum(0,j-k)]*2.-4.75 for k in range(3)]
    d = T-ANCHOR[j]
    return np.column_stack([np.ones(228),a,b,c,d,a*d,a*a,a*b,
                            np.abs(a-b),np.sin(np.pi*T/228)])


def layout(mode, path, w, beta):
    # path is zero based internally. A negative index denotes a parity slot.
    if mode in FIXED:
        r = R[mode]*8
        idx = ORDER[r+path::2][:1920-r]
        return np.r_[ORDER[:r],idx,np.full(1920-r-len(idx),-1,dtype=int)]
    if mode in (AL,AH):
        score = context(w) @ beta
    elif mode in (EL,EH):
        score = context(w)[:,1]
    else:
        score = -T.astype(float)
    def priority(a):
        return a[np.argsort(-score[a[:,0]//16],kind='stable')]
    gain = GAIN[np.argsort(-score[GAIN//16],kind='stable')]
    fp,vp = priority(PF),priority(PV)
    low = INDEX[np.argsort(-score,kind='stable'),3]
    if mode in (CL,AL,EL):
        return np.r_[W,gain,fp.ravel(),vp[path:256:2].ravel()]
    # Share 21 triples and one refinement bit, split everything else.
    return np.r_[W,gain[path::2],fp[path::2].ravel(),vp[:21].ravel(),low[0],
                 vp[21+path::2].ravel(),(low[1:113] if path==0 else low[113:])]


def classic_q(obs):
    b = obs.reshape(228,16)
    # Fixed causal prior using only the last received envelope anchor.
    a = b[ANCHOR,:2]
    j = np.searchsorted(ANCHOR,T,side='right')-1
    pred = np.where((a[j]>=0).all(1),a[j] @ [4.,2.] - 4.75,-.5)
    prior = np.exp(-.5*((LEVEL-pred[:,None])/1.5)**2)
    g = b[:,:4,None]
    prob = prior*np.all((g < 0) | (g == GBITS.T),axis=1)
    q = np.full(b.shape,.5)
    q[:,:4] = (prob @ GBITS)/prob.sum(1)[:,None]
    return np.where(obs>=0, obs, q.ravel())


def lag_matrix(z, mode):
    a = np.pad(z,7)
    return np.column_stack([a[7-k:7-k+N] for k in LAGS[mode]])


def analyze(z):
    return np.lib.stride_tricks.sliding_window_view(np.pad(z,64),128)[::64] @ BASIS


def imdct(c):
    y = np.zeros(N+128)
    x = c @ BASIS.T
    for i in ROWS:
        y[i*64:i*64+128] += x[i]
    return y[64:-64]


def transform_bits(z,path):
    c = analyze(z)
    gains = np.hstack([GBITS[quant(ENERGY(c[:,ix]))] for ix in BANDS])
    g = 2**LEVEL[gains[:,:4] @ [8,4,2,1]]
    low = c[:,:5]
    shared = np.stack([low>=0,np.abs(low)>g[:,None]],axis=-1).reshape(58,10)
    high = c[:,5+path:35:2]>=0
    return np.r_[np.hstack([gains,shared,high]).ravel(),c[:6,35+path]>=0]


def transform_rx(paths):
    c = np.zeros((58,64))
    for path,bits in paths.items():
        a = bits[:1914].reshape(58,33).astype(float)
        lo,hi = (2**LEVEL[a[:,i:i+4].astype(int) @ [8,4,2,1]] for i in (0,4))
        c[:,:5] = lo[:,None]*(2*a[:,8:18:2]-1)*(.5+a[:,9:18:2])
        c[:,5+path:35:2] = .8*hi[:,None]*(2*a[:,18:]-1)
        c[:6,35+path] = .8*hi[:6]*(2*bits[1914:].astype(float)-1)
    return imdct(c)


def scalar_bits(z,mode,path):
    a = z.reshape(24,152)
    k = quant(ENERGY(a))
    t = a/(2**LEVEL[k,None])
    if mode == MDSQ:
        # Three central indices 00, 10, 11. Exchange side labels on odd samples.
        t = t.reshape(24,76,2).sum(axis=-1)/np.sqrt(2.)
        side = (np.arange(76)+path)%2
        b = t > (.612*(2*side-1))
    else:
        b = t[:,path::2] >= 0
    return np.r_[GBITS[k].ravel(), b.ravel()]


def scalar_rx(paths, mode, wiener):
    z = np.zeros(N)
    for path,bits in paths.items():
        k = bits[:96].reshape(24,4) @ [8,4,2,1]
        g = np.repeat(2**LEVEL[k],152)
        b = bits[96:].astype(float)
        if mode == MDSQ:
            b = np.repeat(b,2)
            g = g/np.sqrt(2.)
            if len(paths)==2:
                z += (b-.5)*1.225*g
            else:
                side = (np.arange(N)//2+path)%2
                z = (2*b-1)*g*np.where(b==side,1.225,.453)
        else:
            z[path::2] = g[path::2]*.798*(2*b-1)
    if mode != MDSQ and len(paths)==1:
        missing = slice(1-next(iter(paths)),None,2)
        z[missing] = lag_matrix(z,mode)[missing] @ wiener[mode]
    return z


def packet(mode,path,meta,bits):
    assert bits.shape == (1920,) and np.isin(bits,[0,1]).all()
    pay = np.packbits(bits).tobytes()
    h = HEADER.pack(b'R09F',mode,path+1,0,meta,0)[:12]
    return h+struct.pack('<I',zlib.crc32(h+pay))+pay


def parse(p1,p2):
    paths = {}
    key = None
    for i,p in enumerate((p1,p2)):
        if p is None:
            continue
        if type(p) is not bytes or len(p)!=256:
            raise ValueError('packet length/type')
        magic,mode,path,idx,meta,crc = HEADER.unpack_from(p)
        if (magic!=b'R09F' or path!=i+1 or idx!=0 or mode not in MODES
                or zlib.crc32(p[:12]+p[16:])!=crc):
            raise ValueError('header/CRC')
        if key and key!=(mode,meta):
            raise ValueError('different descriptions')
        key = mode,meta
        paths[i] = np.unpackbits(np.frombuffer(p[16:],dtype='u1'))
    if not paths:
        raise ValueError('empty reception')
    return mode,meta,paths


def send(v, mode, beta):
    z = normalized(v)
    x = target(z)
    out = []
    for i in (0,1):
        if mode == MDCT:
            b = transform_bits(z,i)
        elif mode in (*LAGS,MDSQ):
            b = scalar_bits(z,mode,i)
        else:
            ix = layout(mode,i,x[W],beta)
            b = x[ix]
            # Use any surplus (r=0,16) for cross-description parity.
            n = (ix<0).sum()
            if n:
                j = R[mode]*8 + i*2*n
                b[-n:] = x[ORDER[j:j+2*n:2]] ^ x[ORDER[j+1:j+2*n:2]]
        out.append(packet(mode,i,metadata(v),b))
    return out


def receptions(pair):
    p,q = pair
    return [(p,None),(None,q),(p,q)]


def partial(paths,mode,beta):
    obs = np.full(N,-1,dtype=np.int8)
    for i,b in paths.items():
        ix = layout(mode,i,b[:128],beta)
        known = ix[ix>=0]
        if np.any((obs[known]>=0) & (obs[known]!=b[:len(known)])):
            raise ValueError('inconsistent overlap')
        obs[known] = b[:len(known)]
        n = len(ix)-len(known)
        if n:
            j = R[mode]*8 + i*2*n
            extra = ORDER[j+1-i:j+2*n:2]
            val = b[-n:] ^ obs[ORDER[j+i:j+2*n:2]]
            if np.any((obs[extra]>=0) & (obs[extra]!=val)):
                raise ValueError('parity')
            obs[extra] = val
    return obs


def learned_keys(obs):
    # Ternary local masks (-1,0,1), W history, previous frame's top two gain bits.
    a = obs.reshape(228,16).astype(int)+1
    prev = np.r_[0,a[:-1,:2] @ [3,1]]
    anchor = obs[W].reshape(-1,2) @ [2,1]
    coarse = anchor[np.searchsorted(ANCHOR,T,side='right')-1]
    gkey = ((a[:,:4] @ [27,9,3,1])*9 + prev)*4 + coarse
    pkey = (a[:,4:].reshape(228,4,3) @ [9,3,1])*4 + coarse[:,None]
    return np.column_stack([4*gkey[:,None]+np.arange(4),
                            (12000+3*pkey[:,:,None]+np.arange(3)).reshape(228,12)]).ravel()


def induced_keys(z):
    # Conditional bit probabilities induced by the side or central reconstruction.
    b = target(z).reshape(228,16).astype(int)
    gain = b[:,:4] @ [8,4,2,1]
    a = np.abs(z).reshape(228,4,4)
    peaks = np.sort(a,axis=-1)
    conf = np.clip((4*(peaks[:,:,3]-peaks[:,:,2]) /
                    (1e-9+peaks[:,:,3])).astype(int),0,3)
    p = (gain[:,None,None]*4 + conf[:,:,None])*6 + 2*np.arange(3)
    return np.column_stack([4*gain[:,None]+np.arange(4),
                            64+p.reshape(228,12)+b[:,4:]]).ravel()


class Receiver:
    def __init__(self,filt,train):
        self.filt = filt
        zz = [normalized(c.v) for c in train]
        # Regress log frame energy on lagged coarse envelopes and distance to W.
        design = np.vstack([context(target(z)[W]) for z in zz])
        y = np.log2(np.maximum(1/128,ENERGY(np.vstack(zz).reshape(-1,16))))
        self.beta = np.linalg.solve(design.T@design+np.eye(10),design.T@y)
        self.wiener = {}
        for mode in LAGS:
            design = np.vstack([lag_matrix(z,mode) for z in zz])
            self.wiener[mode] = np.linalg.lstsq(design,np.concatenate(zz),rcond=None)[0]
        self.tables = {}
        self.temperature = {}

    def features(self,p1,p2):
        mode,meta,paths = parse(p1,p2)
        if mode in (CAUSAL,BLOCK,MDCT,MDSQ):
            z = transform_rx(paths) if mode==MDCT else scalar_rx(paths,mode,self.wiener)
            return meta,z,None,(mode,len(paths)),induced_keys(z)
        obs = partial(paths,mode,self.beta)
        if mode in (AL,AH):
            return meta,None,obs,(mode,len(paths)),learned_keys(obs)
        return meta,None,obs,None,None

    def examples(self,clips):
        for c in clips:
            x = target(normalized(c.v))
            for mode in (CAUSAL,BLOCK,MDCT,MDSQ,AL,AH):
                for pair in receptions(send(c.v,mode,self.beta)):
                    _,_,obs,key,ix = self.features(*pair)
                    if obs is not None:
                        missing = obs<0
                        if not missing.any():
                            continue
                        yield key,ix[missing],x[missing]
                    else:
                        yield key,ix,x

    def fit_probabilities(self,train,cal):
        # Beta(2,2) smoothing and separate temperature per codec and arrival count.
        for key,ix,x in self.examples(train):
            if key not in self.tables:
                self.tables[key] = np.full((2,12500 if key[0] in (AL,AH) else 512),2.)
            np.add.at(self.tables[key],(x,ix),1)
        for key,c in self.tables.items():
            self.tables[key] = np.log(c[1]/c[0])
        grid = np.array([.75,.875,1.,1.125,1.25,1.5,2.,3.])
        costs = {key:np.zeros(len(grid)) for key in self.tables}
        for key,ix,x in self.examples(cal):
            logits = self.tables[key][ix]*(1.-2.*x)
            costs[key] += np.logaddexp(0,logits[:,None]/grid).sum(0)
        self.temperature = {key:float(grid[c.argmin()]) for key,c in costs.items()}

    def decode_from_packets(self,pkt1_bytes_or_None,pkt2_bytes_or_None):
        meta,z,obs,key,ix = self.features(pkt1_bytes_or_None,pkt2_bytes_or_None)
        if key is None:
            q = classic_q(obs)
        elif obs is not None and np.all(obs>=0):
            q = obs.astype(float)
        else:
            q = expit(self.tables[key][ix]/self.temperature[key])
            if obs is not None:
                q = np.where(obs<0,q,obs)
        if z is None:
            z = synth(q)
        m,s = unpack_meta(meta)
        return q,lfilter([1.],self.filt,z*s+m)


def check_packets(rx,clip):
    z = normalized(clip.v)
    assert np.max(np.abs(z-imdct(analyze(z))))<1e-9
    for mode in MODES:
        p,q = send(clip.v,mode,rx.beta)
        for pair in receptions((p,q)):
            prob,wave = rx.decode_from_packets(*pair)
            assert np.isfinite(wave).all() and np.all((prob>=0)&(prob<=1))
        bad = [bytearray(p) for _ in range(3)]
        for a,j in zip(bad,[8,12,255]):
            a[j] ^= 1
        for pair in [(p[:-1],None),(q,p),(None,None),*((bytes(a),None) for a in bad)]:
            try:
                rx.decode_from_packets(*pair)
            except ValueError:
                continue
            raise AssertionError('malformed packet accepted')
        if mode in (CL,CH,AL,AH,EL,EH):
            ix = [layout(mode,i,target(z)[W],rx.beta) for i in (0,1)]
            for a in ix:
                assert len(np.unique(a))==1920
                assert len(np.intersect1d(a,F)) == (1408 if mode in (CL,AL,EL) else 704)
                assert len(np.intersect1d(a,V)) == (384 if mode in (CL,AL,EL) else 1088)
            assert len(np.intersect1d(*ix)) == (1536 if mode in (CL,AL,EL) else 192)
