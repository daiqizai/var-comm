"""R007 EXP4. CPU-only, deterministic, dev manifest pinned before any audio access."""
import argparse
from bisect import bisect_right
import csv
import ctypes as ct
from fractions import Fraction as F
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import struct
import sys
import zlib

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import scipy
from scipy.fft import dct, rfft
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

OUT = Path(__file__).resolve().parents[1] / "results"
DIGEST = "98eb9c3dcb2453119164ef5f65528fa198634721be0f022e261a9eb87e45109f"
RHOS = (0, .5, .90, .95, .98, .995)
CASES = ((4096,128), (512,16), (512,32), (512,64), (256,8), (768,24), (960,30))
ALPHAS = (1,2,3,4,6,8,10)
SEED, N, T, REPS = 20261228, 2048, 128, 16
PAIRS = [(a,b) for a in range(1,17) for b in range(1,17)]
PERIODS = (1,2,3,4,6,8)
HEAD = struct.Struct("<4sBBHII")
assert HEAD.size == 16 and sys.flags.optimize == 0


def write_table(name, rows):
    path = OUT / (name + ".csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    assert path.stat().st_size < 1_000_000


def reward(r,h,l,g):
    # Embedded chain at polls: L->G and G->L are a/2 and b/2.
    a,b = 1-r**l, 1-r**g
    return 2 + (a*(sum(r**i for i in range(g))-h)-b*2*h)/(b*l+a*g)


def theory():
    rows = []
    for h in (F(1,32), F(2,63)):
        for rho in sorted((*RHOS,.9516)):
            r = F(str(rho))
            grid = {p:reward(r,h,*p) for p in PAIRS}
            pair = max(grid,key=grid.get)
            fixed = max(range(1,17), key=lambda k:grid[k,k])
            one = F(5,2)-F(3,2)*h
            assert grid[1,1] == one
            if r == F(98,100) and h == F(1,32):
                assert fixed == 3 and pair == (4,3)
                assert [round(float(grid[p]),6) for p in ((4,3),(3,3),(4,4),(1,1))] == [
                    2.474587,2.474442,2.473480,2.453125]
            rows.append(dict(rho=rho,h=str(h),F0=2.0,
                **{f"A{k}":float(grid[k,k]) for k in (*PERIODS,5)},
                k_fixed=fixed,A_fixed=float(grid[fixed,fixed]),A43=float(grid[4,3]),
                kL=pair[0],kG=pair[1],A_opt=float(grid[pair]),
                event_reuse=float(F(5,2)-F(3,2)*h*(1-r)/2),event_reserved=float(one)))
    write_table("theory_polling_models",rows)


class Info(ct.Structure):
    _fields_ = [("frames",ct.c_int64)] + [(s,ct.c_int) for s in
                                         ("rate","channels","fmt","sections","seek")]


def read_flac(path, record):
    assert not path.is_symlink()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["audio_sha256"]
    sf = ct.CDLL("libsndfile.so.1")
    sf.sf_open.restype = ct.c_void_p
    sf.sf_readf_double.restype = ct.c_int64
    info = Info()
    f = ct.c_void_p(sf.sf_open(os.fsencode(path), 0x10, ct.byref(info)))
    assert f
    try:
        assert (info.rate,info.channels,info.fmt & 0xffff) == (16000,1,2)
        x = np.empty(info.frames)
        assert sf.sf_readf_double(f,ct.c_void_p(x.ctypes.data),ct.c_int64(len(x))) == len(x)
        return x
    finally:
        assert sf.sf_close(f) == 0


def manifest(local):
    body = (local/"splits/R007/dev_only/exp4_dev_manifest.json").read_bytes()
    assert hashlib.sha256(body).hexdigest() == DIGEST
    data = json.loads(body)
    assert data["split"] == "dev_only" and data["experiment"] == "R007-EXP4"
    groups = []
    for role,count in (("dev_train",6),("dev_eval",10)):
        ids = data[role+"_speakers"]
        assert len(set(ids)) == len(ids) == count
        group = []
        for sid in ids:
            records = sorted((a for a in data["utterances"] if a["speaker_id"]==sid),
                             key=lambda a:a["utterance_id"])
            assert all(a["role"]==role for a in records)
            group.append((local,sid,records))
        groups.append(group)
    assert len({s for g in groups for _,s,_ in g}) == 16
    return groups


def audio(local,sid,records):
    pieces = []
    for a in records:
        path = Path(a["rel_flac"])
        assert path.parts == ("datasets","librispeech_mini","LibriSpeech","dev-clean-2",
                              sid,a["chapter_id"],a["utterance_id"]+".flac")
        pieces.append(read_flac(local/path,a))
        if sum(map(len,pieces)) >= 2*T*N:
            break
    raw = np.concatenate(pieces)[:2*T*N].reshape(2*T,N)
    # A prefix peak, updated only when this block becomes available.
    peak = 0.
    for block in raw:
        peak = max(peak,abs(block).max(),1/32768)
        yield block/peak


if __name__ == "__main__" and sys.argv[1:] == ["--theory-only"]:
    OUT.mkdir(exist_ok=True)
    theory()
    sys.exit()

# A sine MDCT is a time-domain fold followed by an orthonormal DCT-IV.
W = np.sin((np.arange(512)+.5)*np.pi/512)
U,V = W[:128],W[128:256][::-1]
BANDS = np.floor(16*np.log1p(np.arange(256)/9)/np.log1p(256/9)).astype(int)
LABELS = np.r_[(16*np.arange(8)[:,None]+BANDS).ravel(),112+BANDS[::2]]
SIZE = len(LABELS)


def iv(x):
    return dct(x,type=4,norm="ortho")


def analyze(prev,x):
    h = np.r_[prev[-256:],x].reshape(9,256)
    a,b = h[:,:128],h[:,128:][:,::-1]
    p,q = U*a-V*b, -V*a-U*b
    return np.r_[iv(np.c_[q[1:,::-1],p[:-1]]).ravel(),iv(p[-1])]


def synth(c,history=None):
    z = iv(c[:N].reshape(8,256))
    # Close the right edge now. The left context is never replayed.
    p = np.vstack((z[1:,128:],iv(c[N:])))
    q = z[:,:128][:,::-1]
    if history is not None:  # explicit reference decoder with causal left overlap
        p = np.vstack((z[0,128:],p))
        q = np.vstack((-V*history[-256:-128]-U*history[:-129:-1],q))
    overlap = np.c_[U*p-V*q,(-V*p-U*q)[:,::-1]]
    return overlap[-8:].ravel()


def band_count(b):
    return next(n for n in (16,8,4,2,1) if 8*n+4<=b)


def layout(env,n):
    # Group adjacent log bands only when even the envelope would exhaust the packet.
    e = env[LABELS//(16//n)].astype(float)
    scale = np.exp2(e/4)
    lag = np.minimum(16,np.floor((e.max()-e)*.20)).astype(int)
    order = np.argsort(lag,kind="stable")
    active = np.searchsorted(lag[order],np.arange(40),side="right")
    return scale,lag,order,active


def pack_group(c,n,limits):
    label = LABELS//(16//n)
    full_power = np.bincount(LABELS,c*c,minlength=128)
    power = full_power.reshape(8*n,-1).sum(1)
    rms = np.sqrt(power/np.bincount(label))
    env = np.clip(np.rint(4*np.log2(np.maximum(rms,2.**-31))),-124,100).astype("i1")
    scale,lag,order,active = layout(env,n)
    # 32 RMS covers even the widest grouped band.
    mag = np.minimum(np.abs(c)/scale,32-2.**-24)
    integers = np.ldexp(mag,35-lag).astype(np.uint64)[order]
    # Descending significance, stable frequency order on ties. No permutation metadata.
    shifts = np.arange(39,-1,-1,dtype=np.uint64)
    planes = ((integers[None,:] >> shifts[:,None]) & 1).astype(np.uint8)
    ends = np.cumsum(active)
    skip = int(np.argmax(np.any(planes,axis=1)))
    bits = np.concatenate([a[:k] for a,k in zip(planes[skip:],active[skip:])])
    raw = np.packbits(bits).tobytes()
    first = np.argmax(planes,axis=0)
    first[integers==0] = 40
    rank = np.argsort(first,kind="stable")
    pos = np.r_[0,ends][first[rank]]+rank-np.r_[0,ends][skip]
    pos = pos[first[rank]<40]
    signs = np.packbits((c[order[rank]]<0)).tobytes()
    # Whole 256-byte pages use zlib or literal mode. Last partial page is literal.
    pages = [b""]
    for j in range(0,len(raw)-255,256):
        page = raw[j:j+256]
        comp = zlib.compress(page,1)
        pages.append(pages[-1]+(bytes([len(comp)])+comp if len(comp)<=255 else b'\0'+page))
    # Monotone page endpoints. Crossing to a compressed page can save bytes,
    # hence binary search endpoints first, then search within the next page.
    ns = np.searchsorted(pos,np.arange(len(pages))*2048)
    costs = [len(p)+int((s+7)//8) for p,s in zip(pages,ns)]
    for b in limits:
        room = b-len(env)-3
        j = bisect_right(costs,room)-1
        assert j>=0
        lo,hi = j*256,min(j*256+255,len(raw))
        while lo<hi:
            m = (lo+hi+1)//2
            cost = len(pages[j])+m-j*256+(pos.searchsorted(8*m)+7)//8
            if cost<=room:
                lo=m
            else:
                hi=m-1
        length = lo-256*j
        assert j<256
        payload = pages[j]+raw[j*256:lo]
        count = int(pos.searchsorted(lo*8))
        # Three bytes for page count, literal length and leading zero planes.
        desc = struct.pack("<BBB",j,length,skip)
        code = env.tobytes()+desc+payload+signs[:(count+7)//8]
        assert len(code)<=b
        yield b,code.ljust(b,b'\0')


def encode(prev,x,limits):
    c = analyze(prev,x)
    assert np.max(abs(synth(c,prev)-x))<1e-11
    # Extremely short descriptions (unused by this grid): signed 8-bit
    # low-frequency MDCT coefficients, with deterministic implicit positions.
    assert all(b>=0 for b in limits)
    tiny = {b:np.clip(np.rint(c[np.arange(b)%8*256+np.arange(b)//8]*8),
                       -128,127).astype("i1").tobytes() for b in limits if b<12}
    return tiny | {b:v for n in (1,2,4,8,16)
            if (group:=[b for b in sorted(limits) if b>=12 and band_count(b)==n])
            for b,v in pack_group(c,n,group)}


def decode(code,history=None):
    if len(code)<12:
        c = np.zeros(SIZE)
        idx = np.arange(len(code))
        c[idx%8*256+idx//8] = np.frombuffer(code,"i1")/8.
        return synth(c,history)
    n = band_count(len(code))
    env = np.frombuffer(code,"i1",8*n)
    scale,lag,order,active = layout(env,n)
    pages,tail,skip = struct.unpack_from("<BBB",code,len(env))
    offset = len(env)+3
    raw = bytearray()
    for _ in range(pages):
        size = code[offset]
        offset += 1
        chunk = code[offset:offset+(size or 256)]
        offset += len(chunk)
        page = zlib.decompress(chunk) if size else chunk
        assert len(page)==256
        raw.extend(page)
    raw.extend(code[offset:offset+tail])
    bits = np.unpackbits(np.frombuffer(raw,"u1"))
    signs = np.unpackbits(np.frombuffer(code,"u1",offset=offset+tail))
    value = np.zeros(SIZE)
    taken = np.zeros(SIZE)
    offset = si = 0
    for i,k in enumerate(active[skip:],skip):
        m = min(k,len(bits)-offset)
        if m<=0:
            break
        digit = bits[offset:offset+m]
        start = (value[:m]==0) & (digit!=0)
        s = np.count_nonzero(start)
        unit = 2.**(4-i)
        value[:m] += np.where(value[:m]<0,-unit,unit)*digit
        taken[:m] = unit
        if s:
            # Signs are in first-significance order, reconstructed from magnitude bits.
            value[:m][start] *= np.where(signs[si:si+s],-1.,1.)
            si += s
        offset += m
    # Midpoint reconstruction outside the dead zone.
    coef = np.empty(SIZE)
    coef[order] = np.where(value==0,0,value+np.sign(value)*taken*.5)
    return synth(coef*np.ldexp(scale,lag),history)

ZERO = np.zeros(N)
FADE = .92**(np.arange(N)/256)
WINDOW = np.hanning(256)


def conceal(history):
    """Damped pitch-synchronous LPC excitation, with a short overlap at the seam."""
    h = history[-512:]
    if not np.any(h):
        return ZERO
    h = h - h.mean()
    ac = np.correlate(h,h,"full")[511:]
    energy = np.r_[0,np.cumsum(h*h)]
    lag = np.arange(32,241)
    score = ac[lag]/np.sqrt(energy[512-lag]*(energy[-1]-energy[lag])+1e-20)
    pitch = int(lag[score.argmax()])
    ac[0] = ac[0]*1.001+1e-12
    coeff = solve_toeplitz(ac[:12],ac[1:13])
    coeff *= .995**np.arange(1,13)
    den = np.r_[1.,-coeff]
    residual = lfilter(den,[1.],h)
    idx = np.arange(N)%pitch-pitch
    # Initialize synthesis with exactly the last 12 observed samples.
    state = np.array([coeff[i:] @ h[-1:i-13:-1] for i in range(12)])
    pred = lfilter([1.],den,residual[idx],zi=state)[0]
    blend = np.sin(np.pi*(np.arange(32)+.5)/64)**2
    pred[:32] = (1-blend)*h[-1]+blend*pred[:32]
    return np.clip(pred*FADE,-1.,1.)


def features(x):
    f = x.reshape(8,256)
    return (np.sum(f*f,axis=1),20*np.log10(np.maximum(abs(rfft(f*WINDOW))/128,1e-5)))


def metric(x,ref,y):
    power,db = ref
    err = np.sum((x-y).reshape(8,256)**2,axis=1)
    snr = np.clip(10*np.log10((power+1e-12)/(err+1e-12)),-10,35)
    lsd = np.sqrt(np.mean((features(y)[1]-db)**2,axis=1))
    return np.array([err.sum(),lsd.mean(),snr.mean()])


def net(wire):
    return wire-16*(4 if wire==4096 else 1)


def transport(wire,fee,layer,mode,payload):
    """Independent packetization and CRC-checked demultiplexing from received bytes."""
    sizes = [1008]*4 if wire==4096 else [wire-16]
    sizes[-1] -= fee
    assert len(payload)==sum(sizes)
    offset = 0
    packets = []
    for i,size in enumerate(sizes):
        part = payload[offset:offset+size]
        prefix = struct.pack("<4sBBHI",b"R07F",mode,layer,i,size)
        head = struct.pack("<4sBBHII",b"R07F",mode,layer,i,size,zlib.crc32(prefix+part))
        packets.append(head+part)
        offset += size
    assert sum(map(len,packets))+fee==wire
    data = bytearray()
    for i,packet in enumerate(packets):
        magic,kind,role,j,size,crc = HEAD.unpack_from(packet)
        assert (magic,kind,role,j,size)==(b"R07F",mode,layer,i,len(packet)-16)
        assert zlib.crc32(packet[:12]+packet[16:])==crc
        data.extend(packet[16:])
    split = len(data)*kind//16
    return bytes(data[:split]),bytes(data[split:])


def responses(w,fee,x,y,first,xc,yc,prev):
    """Cache each distinct valid wire response once, independent of policy/seed.
    Action = 2 * charge class + repair flag. Previous Y is new or concealed.
    """
    b = net(w)
    fx,fy = features(x),features(y)
    xs,ys = [],[]
    for cost in (0,fee,32):
        size = b-cost
        old = transport(w,cost,2,16,xc[size])[0]
        assert cost or old==first
        xs.append(decode(old))
        new = transport(w,cost,2,0,yc[size])[1]
        ys.append(decode(new))
    xerr = [metric(x,fx,v) for v in xs]
    yerr = [metric(y,fy,v) for v in ys]
    hidden = [conceal(v) for v in xs]
    herr = [metric(y,fy,v) for v in hidden]
    gap = np.array([metric(x,fx,conceal(v)) for v in prev])
    table = np.empty((2,6,6,3))
    for good in range(2):
        for j in range(3):
            table[good,2*j] = (xerr[0] if good else gap)*[2,1,1]+yerr[j]
            use = 0 if good else j
            table[good,2*j+1] = xerr[use]*[2,1,1]+herr[use]
    split_scores = []
    for a in ALPHAS:
        cut = b*a//16
        px,py = transport(w,0,2,a,xc[cut]+yc[b-cut])
        rec = decode(px)
        reuse = metric(y,fy,decode(py))
        split_scores.append([metric(x,fx,rec)*[2,1,1]+reuse,xerr[0]*[2,1,1]+reuse])
    return table,split_scores,ys+hidden


def replay(received,repair,new,history):
    """One sequential deadline. No Y bytes enter old-block reconstruction."""
    old = received or repair
    xhat = decode(old,history) if old else conceal(history)
    yhat = decode(new,xhat) if new else conceal(xhat)
    return xhat,yhat


def check_path(t,w,f,x,y,first,xc,yc,prior,table):
    # Exercise both states, all fee classes, and adjacent PLC calls on real audio.
    history,index = prior
    a = t%6
    good = (t//6)%2
    cost = (0,f,32)[a//2]
    n = net(w)-cost
    packet = transport(w,cost,2,16*(a%2),xc[n] if a%2 else yc[n])
    rx,ry = replay(first if good else b"",*packet,history)
    score = metric(x,features(x),rx)*[2,1,1]+metric(y,features(y),ry)
    assert np.array_equal(score,table[good,a,index])
    return ry,(3+(0 if good else a//2)) if a%2 else a//2


def prepare(person):
    source = audio(*person)
    xlimits,ylimits = set(),set()
    for w,f in CASES:
        b = net(w)
        xlimits.update([b,b-f,b-32]+[b*a//16 for a in ALPHAS])
        ylimits.update([b,b-f,b-32]+[b-b*a//16 for a in ALPHAS])
    tables = np.empty((len(CASES),T,2,6,6,3))
    splits = np.empty((len(CASES),T,len(ALPHAS),2,3))
    histories = [[ZERO]*6 for _ in CASES]
    replay_state = [(ZERO,0) for _ in CASES]
    energy = 0.
    last = ZERO
    for t in range(T):
        x = next(source)
        xc = encode(last,x,xlimits)
        first = {w:transport(w,0,1,16,xc[net(w)])[0] for w,_ in CASES}
        y = next(source)  # Stage one is sealed for every wire budget.
        yc = encode(x,y,ylimits)
        for j,(w,f) in enumerate(CASES):
            tables[j,t],splits[j,t],histories[j] = responses(
                w,f,x,y,first[w],xc,yc,histories[j])
            replay_state[j] = check_path(t,w,f,x,y,first[w],xc,yc,replay_state[j],tables[j,t])
        energy += 2*(x@x)+y@y
        last = y
    for matrix in (tables,splits):
        matrix *= [1/energy,1/(2*T),1/(2*T)]
        assert np.isfinite(matrix).all()
    return tables,splits


def traces(sid):
    true = np.empty((len(RHOS),REPS,T),np.int8)
    shuffled = np.empty_like(true)
    for i,rho in enumerate(RHOS):
        for j in range(REPS):
            rng = np.random.default_rng([SEED,int(sid),i,j])
            flips = rng.random(T)<(1-rho)/2
            flips[0] = rng.integers(2)
            true[i,j] = np.cumsum(flips)%2
            shuffled[i,j] = rng.permutation(true[i,j])
    assert np.array_equal(true.sum(-1),shuffled.sum(-1))
    return true,shuffled


def poll(s,pairs):
    # (rho, policy, replica, round). At t=0 all polling policies ask.
    l,g = np.moveaxis(np.asarray(pairs),-1,0)
    l,g = l[...,None],g[...,None]
    due = np.zeros((len(RHOS),l.shape[-2],REPS),np.int16)
    last = np.zeros_like(due)
    actions = np.empty((*due.shape,T),np.int8)
    for t in range(T):
        ask = due==t
        last = np.where(ask,s[:,None,:,t],last)
        due += ask*np.where(last,g,l)
        actions[...,t] = 2*ask+(1-last)
    return actions


def run_actions(table,s,act):
    # The previous action and state completely determine the decoded Y history.
    # A missing X without repair always implies a new Y. A concealed Y always
    # has a coded X, hence even a two-block gap has a bounded exact lookup.
    state = s[:,None,:,:]
    hist = np.where(act%2,3+(1-state)*(act//2),act//2)
    prev = np.roll(hist,1,-1)
    prev[...,0] = 0
    values = table[np.arange(T),state,act,prev]
    return values.sum(axis=3).mean(axis=2)


def sweep(splits,s):
    prob = s.mean(1)
    return (np.einsum("rt,tam->ram",prob,splits[:,:,1])+
            np.einsum("rt,tam->ram",1-prob,splits[:,:,0]))


def train(person):
    tables,splits = prepare(person)
    s,_ = traces(person[1])
    acts = poll(s,PAIRS)
    result = []
    for table,split in zip(tables,splits):
        losses = run_actions(table[...,0],s,acts)
        result.append((losses,sweep(split,s)))
    print("train complete",person[1],flush=True)
    return result


NAMES = ["NF_AlwaysNew_PLC","NF_AlwaysRepair","NF_LBRR_BestAlpha_PLC",
         "ACK_Every1",*[f"ACK_Periodic_{p}" for p in PERIODS[1:]],
         "ACK_AsymState_4_3","ACK_AsymState_Optimal","ACK_ShuffledContent_k4",
         "Event_FlipReport_ReuseIdle","Event_FlipReport_ReservedSlot",
         "Event_FlipReport_Reserved32","Oracle_FreeACK",
         "ACK_ShuffledTime_Every1","ACK_ShuffledTime_k4"]
P1,P4,NF,SH1,SH4 = [NAMES.index(k) for k in ("ACK_Every1","ACK_Periodic_4",
                    "NF_LBRR_BestAlpha_PLC","ACK_ShuffledTime_Every1","ACK_ShuffledTime_k4")]


def evaluate(args):
    person,frozen = args
    tables,splits = prepare(person)
    s,sh = traces(person[1])
    unit = s[:,None]
    zero = np.zeros_like(unit)
    fixed = poll(s,[(k,k) for k in PERIODS]+[(4,3)])
    wrong = poll(np.roll(s,1,axis=1),[(4,4)])
    scrambled = poll(sh,[(1,1),(4,4)])
    assert np.array_equal(scrambled[:,1]//2,fixed[:,PERIODS.index(4)]//2)
    # Both endpoints start with the same deterministic success convention.
    flip = (unit!=np.roll(unit,1,axis=-1)).astype(np.int8)
    flip[...,0] = 1-unit[...,0]
    estimated = 1-(np.cumsum(flip,axis=-1)%2).astype(np.int8)
    assert np.array_equal(estimated,unit)
    result = []
    for (w,f),(ai,opt),table,split in zip(CASES,frozen,tables,splits):
        pair_actions = poll(s,np.array(opt)[:,None,:])
        exact = 1-estimated
        act = np.concatenate((zero,zero+1,zero,fixed,pair_actions,wrong,
                             exact+2*flip,exact+2,exact+4,1-unit),axis=1)
        per_method = np.concatenate((run_actions(table,s,act),
                                     run_actions(table,sh,scrambled)),axis=1)
        curve = sweep(split,s)
        per_method[:,NF] = curve[:,ai]
        assert np.array_equal(per_method[:,P1],per_method[:,13])
        assert per_method.shape==(len(RHOS),len(NAMES),3)
        charges = np.concatenate((act,scrambled),axis=1)//2
        cost = np.take([0,f,32],charges).mean(axis=(2,3))
        assert np.array_equal(cost[:,P4],cost[:,SH4])
        result.append((per_method,curve,cost))
    print("eval complete",person[1],flush=True)
    return result,s.mean((1,2)),flip.mean((1,2,3))


def freeze(training):
    choices = []
    details = []
    for j,(w,f) in enumerate(CASES):
        loss = np.mean([a[j][0] for a in training],axis=0)
        curve = np.mean([a[j][1] for a in training],axis=0)
        ai = int(np.argmin(curve[:,:,0].mean(0)))
        pairs = [PAIRS[i] for i in loss.argmin(1)]
        choices.append((ai,pairs))
        details.append(dict(wire=w,fee=f,alpha16=ALPHAS[ai],pairs=pairs,
                            training_D=loss.min(1).tolist(),curve=curve))
    return choices,details


def stats(d,weights):
    lower = np.quantile(weights@d,[.05,.00625],axis=0)
    return np.stack((d.mean(0),*lower,(d>0).sum(0)),axis=-1)


def summary_stats(d,weights):
    mean,q,r,sign = stats(d,weights)
    return dict(mean=float(mean),LCB95=float(q),LCB99_375=float(r),positive=int(sign))


def fmt(x):
    return f"{x:.10g}"


def report(dev,training,details,evals):
    speaker_rows,summary,curves,tests = [],[],[],[]
    # Multinomial counts are computed from the literal paired resample indices.
    draw = np.random.default_rng(SEED).integers(10,size=(20000,10))
    weights = np.stack([(draw==i).mean(1) for i in range(10)],axis=1)
    for j,(w,f) in enumerate(CASES):
        all_metrics = np.stack([a[0][j][0] for a in evals])
        means = all_metrics.mean(0)
        fees = np.mean([a[0][j][2] for a in evals],axis=0)
        train_curve = details[j].pop("curve")
        eval_curve = np.stack([a[0][j][1] for a in evals])
        for i,r in enumerate(RHOS):
            base = dict(wire_B=w,fee_B=f,rho=r)
            d = all_metrics[:,i,:,0]
            for p,(_,sid,_) in enumerate(dev):
                for m,name in enumerate(NAMES):
                    vals = all_metrics[p,i,m]
                    speaker_rows.append(dict(**base,speaker=sid,method=name,D_sp=fmt(vals[0]),
                                             LSD_dB=fmt(vals[1]),SegSNR_dB=fmt(vals[2]),
                                             billed_B=fmt(evals[p][0][j][2][i,m])))
            vs1 = stats(1-d/d[:,[P1]],weights)
            paired_shuffle = summary_stats(1-d[:,SH1]/d[:,SH4],weights)
            vsnf = stats(1-d/d[:,[NF]],weights)
            for m,name in enumerate(NAMES):
                vals = means[i,m]
                row = dict(**base,method=name,D_sp=fmt(vals[0]),LSD_dB=fmt(vals[1]),
                           SegSNR_dB=fmt(vals[2]),billed_B=fmt(fees[i,m]))
                for label,values in (("every1",vs1[m]),("lbrr",vsnf[m])):
                    for key,val in zip(("rel","LCB95","LCB99_375","positive"),values):
                        row[label+"_"+key] = fmt(val)
                for key,val in paired_shuffle.items():
                    row["shuffled_every1_vs_k4_"+key] = fmt(val) if m==SH1 else ""
                summary.append(row)
            rel = stats(1-d[:,[P4]]/eval_curve[:,i,:,0],weights)
            for a,v in enumerate(ALPHAS):
                u = train_curve[i,a]
                z = eval_curve[:,i,a].mean(0)
                cut = net(w)*v//16
                curves.append(dict(**base,alpha16=v,old_B=cut,new_B=net(w)-cut,
                    frozen=int(v==details[j]["alpha16"]),train_D=fmt(u[0]),train_LSD=fmt(u[1]),
                    train_SegSNR=fmt(u[2]),eval_D=fmt(z[0]),eval_LSD=fmt(z[1]),
                    eval_SegSNR=fmt(z[2]),rel_k4=fmt(rel[a,0]),LCB95=fmt(rel[a,1]),
                    LCB99_375=fmt(rel[a,2]),positive=int(rel[a,3]),
                    gain_lbrr=fmt(1-z[0]),gain_k4=fmt(1-means[i,P4,0])))

            if r==.98:
                contrasts = {k:summary_stats(1-d[:,cand]/d[:,ref],weights)
                             for k,cand,ref in (
                                 ("k4_vs_every1",P4,P1),("k4_vs_lbrr",P4,NF),
                                 ("every1_vs_k4_shuffled",SH1,SH4),
                                 ("asym43_vs_k3",9,5),("asym_opt_vs_k4",10,P4),
                                 ("k4_vs_wrong_content",P4,11),("reuse_vs_reserved",12,13))}
                main = list(contrasts.values())[:3]
                gain_nf,gain4 = 1-d[:,NF].mean(),1-d[:,P4].mean()
                tests.append(dict(**base,contrasts=contrasts,
                    pass95=all(a["LCB95"]>.01 for a in main),
                    pass99_375=all(a["LCB99_375"]>.01 for a in main),
                    gain_nf=float(gain_nf),gain4=float(gain4),
                    bypass=bool(gain_nf>=.99*gain4 and main[1]["LCB95"]<=0)))
    micro_count = sum(a["bypass"] for a in tests if a["wire_B"]<1024 and
                      a["fee_B"]*32==a["wire_B"])
    write_table("per_speaker_metrics",speaker_rows)
    write_table("rho_sweep_summary",summary)
    write_table("lbrr_and_micro_budget",curves)
    obj = dict(experiment="R007-EXP4",dataset="OpenSLR 31 dev-clean-2",manifest_sha256=DIGEST,
               gpu_hours=0,python=sys.version.split()[0],numpy=np.__version__,
               scipy=scipy.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION,
               dev_train=len(training),dev_eval=len(dev),samples_per_speaker=2*N*T,
               sequential_replay_checks=(len(training)+len(dev))*len(CASES)*T,
               trace_reps=REPS,rhos=RHOS,methods=NAMES,bootstrap=20000,seed=SEED,
               success_rate=np.mean([a[1] for a in evals],axis=0).tolist(),
               report_rate=np.mean([a[2] for a in evals],axis=0).tolist(),
               frozen=details,at_rho_098=tests,micro_points_meeting_veto=micro_count,
               engineering_veto=micro_count>=3,
               preregistered_pass=tests[0]["pass95"] and tests[0]["pass99_375"] and micro_count<3,
               rows=dict(per_speaker=len(speaker_rows),summary=len(summary),curves=len(curves)))
    (OUT/"dev_summary.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print("rho=.98 paired gates",[(t["wire_B"],t["fee_B"],t["pass95"]) for t in tests],
          "micro veto points",micro_count,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    theory()
    train_set,dev = manifest(args.local_dir)
    with mp.get_context("fork").Pool(min(args.workers,10)) as pool:
        training = pool.map(train,train_set)
        choices,details = freeze(training)
        print("frozen",choices,flush=True)
        evals = pool.map(evaluate,[(p,choices) for p in dev])
    report(dev,training,details,evals)


if __name__ == "__main__":
    main()
