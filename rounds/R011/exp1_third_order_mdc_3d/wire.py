"""Wire protocol. Frozen model arrays are common to every received object."""
import inspect
import struct
from binascii import crc_hqx

import numpy as np
from geometry import canonical, surface, fps, phi
from theory import MASKS

HEADER = struct.Struct('<HBBHH')
PROBE = 255
# Kc, core precision, Ke (total), enhancement precision
KLT = {
    'KLT_M': (0, 8, 192, 8), 'KLT_P': (0, 8, 192, 8),
    'KLT_PET_48': (48, 8, 96, 8), 'KLT_PET_72': (72, 8, 64, 6),
    'KLT_PET_96': (96, 6, 64, 6), 'KLT_PET_108': (108, 6, 48, 5),
    'KLT_PET_128': (128, 5, 64, 4)
}
PET = {'Fixed_PET_Spatial_Rho33':16, 'Fixed_PET_Spatial_Rho50':24,
       'Fixed_PET_Spatial_Rho67':28, 'LowLoad_PET':16}
M = 'Fixed_M_Spatial'
P = 'Fixed_P_Spatial'
PB = 'Fixed_P_Spatial_BBA'
CYCLIC = 'Fixed_P_Spatial_Cyclic'
CORE = 'Fixed_Core3_Spatial'
SHARE = 'Fixed_ByteTimeSharing_Spatial'
MODES = [M,P,PB,CORE,SHARE,'Progressive_M','Progressive_P','LowLoad_M','LowLoad_P',*PET,*KLT]
BASIC = [M,P,CYCLIC,CORE,SHARE,'Progressive_M','Progressive_P',*list(PET)[:3],
         'KLT_M','KLT_P']
WIDTHS = (99,99,98)


def packet(mode, frag, payload, seq=0):
    head = HEADER.pack(seq,mode,frag,len(payload),0)[:6]
    return head+struct.pack('<H',crc_hqx(head+payload,0xffff))+payload


def parse(raw):
    if not isinstance(raw, bytes) or len(raw)<8:
        return None
    seq,mode,frag,n,crc=HEADER.unpack_from(raw)
    if n!=len(raw)-8 or crc_hqx(raw[:6]+raw[8:],0xffff)!=crc:
        return None
    if mode==PROBE and frag==3 and n==0:
        return seq,mode,frag,b''
    if frag>=3 or mode%64>=len(MODES) or mode>=128 or n!=(WIDTHS[frag] if mode>=64 else 96):
        return None
    return seq,mode,frag,raw[8:]


def xor(a,b):
    assert len(a)==len(b)
    return (int.from_bytes(a,'little')^int.from_bytes(b,'little')).to_bytes(len(a),'little')


def blocks(a,b,rep):
    return [a,a,b] if rep else [a,b,xor(a,b)]


def recover(p,rep):
    a,b,c=p
    if rep:
        return a if a is not None else b,c
    if c is not None:
        if a is None and b is not None:
            a=xor(b,c)
        if b is None and a is not None:
            b=xor(a,c)
    return a,b


def pack(q,bits):
    return np.packbits((q[:, None]>>np.arange(bits-1,-1,-1))&1).tobytes()


def unpack(raw,bits):
    v=np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(-1,bits)
    return v @ (1<<np.arange(bits-1,-1,-1))


def klt_payload(q,name,f):
    kc,bc,ke,be=KLT[name]
    assert kc*bc+ke*be//2==768 and kc+ke<=192 and kc*bc%8==0
    z=f['basis']@(canonical(q[:64]).ravel()/127.5-1-f['mean'])
    z=(z/f['scale']).clip(-1,1)
    def segment(start,n,bits):
        return pack(np.rint((z[start:start+n]+1)*((1<<bits)-1)/2).astype(int),bits)
    core=segment(0,kc,bc)
    a,b=(segment(kc+i*ke//2,ke//2,be) for i in range(2))
    return [core+t for t in blocks(a,b,name=='KLT_P')]


def payloads(q,name,f):
    if name in KLT:
        return klt_payload(q,name,f)
    if name in PET:
        k=PET[name]
        core=q[:k].tobytes()
        return [core+t for t in blocks(q[k:32].tobytes(),q[32:64-k].tobytes(),False)]
    if name.startswith('Progressive'):
        x=canonical(q[:64]).ravel().astype(int)
        return blocks(pack(x>>4,4),pack(x%16,4),name.endswith('_P'))
    if name.startswith('LowLoad'):
        a,b=q[:48:2].tobytes(),q[1:48:2].tobytes()
        rep=name.endswith('_P')
        extras=[b[:24],b[24:48] if rep else a[:24],a[:24]]
        return [t+e for t,e in zip(blocks(a,b,rep),extras)]
    a,b=canonical(q[:64:2]).tobytes(),canonical(q[1:64:2]).tobytes()
    if name==CORE:
        return [a]*3
    if name==SHARE:
        return [x+y for x,y in zip(blocks(a[:48],b[:48],False),blocks(a[48:],b[48:],True))]
    if name==PB:
        return blocks(b,a,True)
    assert name in (M,P)
    return blocks(a,b,name==P)


def encode(q,name,f,wide=False,billed=False,rotation=0):
    assert not (wide and billed)
    mode=MODES.index(name)+64*wide
    parts=payloads(q,name,f)
    if wide:
        # Three additional surface anchors. The third uses 5/5/6 bits.
        x,y,z=map(int,q[66])
        extra=[q[64].tobytes(),q[65].tobytes(),struct.pack('<H',(x>>3)<<11|(y>>3)<<6|(z>>2))]
        parts=[a+b for a,b in zip(parts,extra)]
    pkts=[packet(mode,i,p) for i,p in enumerate(parts)]
    pkts=pkts[rotation:]+pkts[:rotation]
    if billed:
        pkts.append(packet(PROBE,3,b''))
    assert sum(map(len,pkts))==(320 if wide or billed else 312)
    return pkts


def klt_decode(p,name,f):
    kc,bc,ke,be=KLT[name]
    n=kc*bc//8
    core=next(t[:n] for t in p if t is not None)
    a,b=recover([t[n:] if t is not None else None for t in p],name=='KLT_P')
    if not kc and a is None and b is None:
        return None
    # Centered decorrelated prior. Observed high-order coefficients contribute
    # directly even when all lower-order coefficients are absent.
    z=np.zeros(192)
    for start,t,bits in [(0,core,bc),(kc,a,be),(kc+ke//2,b,be)]:
        if t:
            vals=unpack(t,bits)
            z[start:start+len(vals)]=2*vals/((1<<bits)-1)-1
    return (f['mean']+(z*f['scale'])@f['basis']).reshape(-1,3).clip(-1,1)


def source_decode(p,name,f):
    first=next(t for t in p if t is not None)
    if name in KLT:
        return klt_decode(p,name,f)
    if name.startswith('Progressive'):
        a,b=recover(p,name.endswith('_P'))
        if a is None and b is None:
            return None
        if a is None:
            x=f['low'][unpack(b,4),np.arange(192)]
        elif b is None:
            x=f['high'][unpack(a,4),np.arange(192)]
        else:
            x=((unpack(a,4)<<4)+unpack(b,4))/127.5-1
        return x.reshape(-1,3)
    if name in PET:
        n=3*PET[name]
        pieces=[first[:n],*recover([t[n:] if t is not None else None for t in p],False)]
    elif name.startswith('LowLoad'):
        rep=name.endswith('_P')
        a,b=recover([t[:72] if t is not None else None for t in p],rep)
        pieces=[a,b]
        if a is None and b is None:  # parity plus eight systematic A points
            pieces=[first[72:],xor(first[72:],first[:24])]
        elif b is None:
            pieces += [t[72:] for t in p[:2] if t is not None]
        elif a is None:
            pieces.append(first[72:])
    elif name==SHARE:
        pieces=[*recover([t[:48] if t is not None else None for t in p],False),
                *recover([t[48:] if t is not None else None for t in p],True)]
    elif name==CORE:
        pieces=[first]
    else:
        pieces=recover(p,name in (P,PB))
    raw=b''.join(x for x in pieces if x is not None)
    return np.frombuffer(raw,np.uint8).reshape(-1,3)/127.5-1 if raw else None


def decode(raw_packets: list[bytes | None], frozen_model):
    valid=[r for t in raw_packets if (r:=parse(t)) is not None and r[1]!=PROBE]
    if not valid:
        return frozen_model['mean'].reshape(-1,3), True
    seq,mode=valid[0][:2]
    p=[None]*3
    extra=[]
    for s,m,i,t in valid:
        if (s,m)!=(seq,mode) or p[i] is not None:
            continue
        p[i]=t[:96]
        if mode>=64:
            if i<2:
                extra.append(np.frombuffer(t[96:],np.uint8)/127.5-1)
            else:
                v=struct.unpack('<H',t[96:])[0]
                extra.append((np.array([v>>11,(v>>6)&31,v&63])*[8,8,4]+[3.5,3.5,1.5])/127.5-1)
    pts=source_decode(p,MODES[mode%64],frozen_model)
    if pts is None:
        pts=frozen_model['mean'].reshape(-1,3)
    return (np.vstack([pts,*extra]) if extra else pts), False


def arrival(pkts,mask):
    return [p if bit=='1' else None for p,bit in zip(pkts,mask)]+pkts[3:]


def selftest(f=None):
    from hashlib import sha256
    assert list(inspect.signature(decode).parameters)==['raw_packets','frozen_model']
    assert HEADER.size==8 and crc_hqx(b'123456789',0xffff)==0x29b1
    raw=b'OFF\n4 1 0\n1 1 1\n5 1 1\n5 3 1\n1 3 1\n4 0 1 2 3\n'
    r=surface(raw,sha256(raw).hexdigest())
    assert np.max(np.abs(r),axis=0).tolist()[2]==0 and np.abs(r[:,1]).max()<=.5
    q=fps(r)
    if f is None:
        f=dict(mean=np.zeros(192),basis=np.eye(192),scale=np.ones(192),
               high=np.arange(16)[:,None]*np.ones((16,192))/16,
               low=np.arange(16)[:,None]*np.ones((16,192))/16)
    for name in MODES:
        for wide,billed in [(False,False),(True,False),(False,True)]:
            pkts=encode(q,name,f,wide,billed)
            assert [len(t) for t in pkts]==([107,107,106] if wide else [104]*3+[8]*billed)
            assert all(parse(t) is not None for t in pkts)
            for i,t in enumerate(pkts):
                broken=pkts.copy()
                broken[i]=t[:6]+bytes([t[6]^1])+t[7:]
                assert parse(broken[i]) is None
                clean=pkts.copy()
                clean[i]=None
                assert np.array_equal(decode(broken,f)[0],decode(clean,f)[0])
            for mask in MASKS:
                pts,empty=decode(arrival(pkts,mask),f)
                assert empty==(mask=='000') and np.max(np.abs(pts))<=1
                if wide:
                    continue
                if (name in [M,'Progressive_M','LowLoad_PET'] and mask.count('1')>=2):
                    size=48 if name=='LowLoad_PET' else 64
                    assert np.array_equal(canonical(pts),canonical(q[:size])/127.5-1)
                if name=='Progressive_M' and mask=='010':
                    assert np.array_equal(pts.ravel(),f['low'][canonical(q[:64]).ravel()%16,np.arange(192)])
    assert np.array_equal(phi(r[:64]),phi(r[:64][::-1]))
