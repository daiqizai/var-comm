"""Single-process R17-P1 Stage 1. Run with the verified Python, -I -B."""
import sys
import os
import time

BASE = "$SEMCOM_DATA_ROOT"
RUNTIME = BASE + "/var_comm_runtime_20261010"
PY = RUNTIME + "/envs/frozen_visual_py310/bin/python"
CACHE = BASE + "/code/.semcom_lead_cache"
DATA = CACHE + "/datasets_r17/eth3d/extracted/pipes"
HERE = os.getcwd()
assert sys.executable == PY and __debug__
assert HERE == BASE + "/code/var-comm-semcom-lead-20261227/experiments/R17-P1_eth3d_visibility_parity"
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", TMPDIR=CACHE+"/tmp", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
CAL = [DATA+"/dslr_calibration_"+kind for kind in ("jpg", "undistorted")]
DEP = DATA+"/ground_truth_depth/dslr_images/"
NAMES = [f"DSC_{n:04d}.JPG" for n in range(634, 648)]
INPUTS = {folder+"/"+f+".txt" for folder in CAL for f in ("cameras", "images")}
INPUTS.update(DEP+name for name in NAMES)
OUTPUTS = {HERE+"/"+name for name in ("pilot_summary.json", "PILOT_REPORT.md", "pilot_patterns.csv")}
SCRIPT = HERE+"/run_r17_p1_pilot.py"
events = []
# Positive allowlist also excludes holdouts whose names are not specified.
DENY = ("confirm", "locked", "ucihardataset/test", "playroom", "recycle", "teddy",
        "vintage", "cordv2test100", "funsdte50", "fsddhold")
def firewall(event, args):
    if event not in {"open", "os.stat", "os.lstat", "os.listdir", "os.scandir"}:
        return
    if isinstance(args[0], int):
        return
    raw = os.fsdecode(args[0])
    p = os.path.abspath(raw)
    key = "".join(c for c in (raw+" "+p).casefold() if c.isalnum() or c == "/")
    write = event == "open" and args[2] & (os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR)
    allowed = p in OUTPUTS or (not write and (p in INPUTS or p == SCRIPT or
               p.startswith(RUNTIME+"/") or p == RUNTIME or p == HERE))
    if not allowed or any(x in key for x in DENY):
        events.append([event, p])
        raise PermissionError("Pilot firewall", event, p)

sys.addaudithook(firewall)
# CPython does not emit these events on its own for the Python stat APIs.
def audited(name, fn):
    def wrapped(path, *args, **kw):
        if kw.get("dir_fd") is not None:
            raise PermissionError("dir_fd disallowed")
        sys.audit(name, path)
        return fn(path, *args, **kw)
    return wrapped
os.stat = audited("os.stat", os.stat)
os.lstat = audited("os.lstat", os.lstat)

import resource
resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
import csv
import json
import hashlib
import itertools
import numpy as np

cpu = time.process_time
W,H = 64,48
P = W*H
Y,X = np.indices((H,W)).reshape(2,-1)
TILES = np.arange(P).reshape(3,16,4,16).transpose(0,2,1,3).reshape(12,256)
PAIRS = list(itertools.combinations(range(4),2))
ERASURES = list(itertools.combinations(range(5),2))
B = np.arange(256, dtype=np.uint8)
ROWS = np.arange(256)
TOL = .04
SEED = 1701

def parse(folder):
    def lines(file):
        with open(folder+"/"+file+".txt") as f:
            return [line.split() for line in f if not line.startswith("#")]
    cam, = lines("cameras")
    im = lines("images")
    assert len(im) == 28
    poses = {}
    for rec in im[::2]:
        assert rec[8] == cam[0]
        w,x,y,z = np.asarray(rec[1:5],float)/np.linalg.norm(np.asarray(rec[1:5],float))
        r = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                      [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                      [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
        poses[os.path.basename(rec[9])] = np.c_[r,np.asarray(rec[5:8],float)]
    assert sorted(poses) == NAMES
    return cam[1],tuple(map(int,cam[2:4])),np.array(cam[4:],float),np.stack([poses[n] for n in NAMES])

def transform(a,b):
    r = b[:,:3] @ a[:,:3].T
    return r,b[:,3] - r@a[:,3]

def distort(x,y,params):
    fx,fy,cx,cy,k1,k2,p1,p2,k3,k4,sx,sy = params
    radius = np.hypot(x,y)
    k = np.arctan(radius)/np.maximum(radius,1e-20)
    u,v = x*k,y*k
    q = u*u+v*v
    radial = 1+q*(k1+q*(k2+q*(k3+k4*q)))
    cross = 2*u*v
    return (fx*(u*radial+p1*cross+p2*(q+2*u*u)+sx*q)+cx,
            fy*(v*radial+p2*cross+p1*(q+2*v*v)+sy*q)+cy)

def lookup(u,v):
    i,j = np.floor(u).astype(np.int32),np.floor(v).astype(np.int32)
    good = (i>=0)&(i<6048)&(j>=0)&(j<4032)
    return np.where(good, j*6048+i, -1)

def convention(raw,poses,K,params):
    # Uniform lattice of undistorted pixel centers. Compare to raw target
    # observations without clipping disagreements or filtering occlusions.
    fx,fy,cx,cy = K
    yy,xx = np.mgrid[24:4141:49,24:6220:49].reshape(2,-1)+.5
    rays = np.stack(((xx-cx)/fx,(yy-cy)/fy,np.ones_like(xx)))
    index = lookup(*distort(*rays[:2],params))
    stats = {}
    for is_ray,mode in enumerate(("z_depth","ray_dist")):
        errs = []
        matches = np.zeros((len(raw),len(raw)),int)
        for i,src in enumerate(raw):
            d = src[index]
            ok = (index>=0)&np.isfinite(d)&(d>0)
            vec = rays[:,ok]
            points = vec*d[ok]
            if is_ray:
                points /= np.linalg.norm(vec,axis=0)
            for j,target in enumerate(raw):
                if i == j:
                    continue
                r,t = transform(poses[i],poses[j])
                xyz = r@points+t[:,None]
                z = xyz[2]
                mask = (z>0)&(np.abs(xyz[0])<z)&(np.abs(xyz[1])<z)
                xyz = xyz[:,mask]
                idx = lookup(*distort(*(xyz[:2]/xyz[2]),params))
                obs = target[idx]
                keep = (idx>=0)&np.isfinite(obs)&(obs>0)
                pred = np.linalg.norm(xyz,axis=0) if is_ray else xyz[2]
                errs.append(abs(pred[keep]/obs[keep]-1))
                matches[i,j] = (errs[-1]<.03).sum()
        err = np.concatenate(errs)
        stats[mode] = dict(n=len(err),median_rel_err=float(np.median(err)),
                           fraction_below_1pct=float(np.mean(err<.01)),
                           directed_sample_matches_3pct=matches.tolist())
    return stats

def grids(raw,K,params):
    # Full-resolution inverse map, nearest raw sample, no depth interpolation.
    fx,fy,cx,cy = K
    index = np.empty((4141,6220),np.int32)
    x = (np.arange(6220)+.5-cx)/fx
    for start in range(0,4141,32):
        chunk = index[start:start+32]
        y = (np.arange(start,start+len(chunk))[:,None]+.5-cy)/fy
        chunk[:] = lookup(*distort(x,y,params))
    hole = index<0
    xb = np.arange(W+1)*6220//W
    yb = np.arange(H+1)*4141//H
    small = np.zeros((len(raw),P),np.float32)
    for out,src in zip(small,raw):
        full = src[index]
        valid = (~hole)&np.isfinite(full)&(full>0)
        for row,(y0,y1) in enumerate(zip(yb,yb[1:])):
            for col,(x0,x1) in enumerate(zip(xb,xb[1:])):
                mask = valid[y0:y1,x0:x1]
                if mask.sum()*4 >= mask.size:
                    vals = full[y0:y1,x0:x1][mask]
                    out[row*W+col] = np.median(vals,overwrite_input=True)
    return small

def rays(K):
    fx,fy,cx,cy = K
    return np.stack(((X+.5-cx)/fx,(Y+.5-cy)/fy,np.ones(P)))

def project(xyz,K):
    fx,fy,cx,cy = K
    xx,yy,z = xyz
    den = np.where(z>1e-8,z,1.)
    u,v = xx*(fx/den)+cx,yy*(fy/den)+cy
    inside = (z>1e-8)&(u>=0)&(v>=0)&(u<W)&(v<H)
    ids = np.where(inside,v,0).astype(int)*W+np.where(inside,u,0).astype(int)
    return u,v,z,ids,inside

def select(depth,poses,K):
    # Directed overlap uses only clean laser measurements, before encoding.
    n = len(depth)
    eligible = np.zeros((n,n,P),bool)
    overlap = np.zeros((n,n),int)
    ray = rays(K)
    for i,j in itertools.permutations(range(n),2):
        r,t = transform(poses[i],poses[j])
        _,_,z,ids,inframe = project((r@ray)*depth[i]+t[:,None],K)
        obs = depth[j,ids]
        valid = inframe & (depth[i]>0)&(obs>0)
        eligible[i,j] = valid & (z<=1.05*obs)
        overlap[i,j] = np.sum(valid & (abs(z-obs)<=.03*obs))
    mutual = np.minimum(overlap,overlap.T)
    # Keep direct mutual overlap primary. Break ties using clean directed
    # overlap with the growing group, excluding empty source grids.
    feasible = eligible.any(axis=1).sum(axis=1)
    for ref in np.argsort(-mutual.sum(axis=1),kind="stable"):
        if feasible[ref]<1024:
            continue
        src = []
        while len(src)<4:
            chosen = [ref]+src
            pool = [j for j in range(n) if j not in chosen and depth[j].any()]
            src.append(max(pool,key=lambda j:(mutual[ref,j],
                (overlap[chosen,j]+overlap[j,chosen]).sum(),-j)))
        mask = eligible[ref,src].any(axis=0)
        if mask.sum()>=1024:
            return src+[ref],mask,mutual,feasible,eligible[ref,src].sum(axis=1),overlap
    raise ValueError("No eligible group")

def fuse(depth,poses,K):
    # Per-view z-buffer. Fill gaps only with a point within one target pixel.
    # Median across views suppresses isolated foreground splats.
    surfaces = np.full((4,P),np.inf)
    for i,d in enumerate(depth):
        r,t = transform(poses[i],poses[4])
        u,v,z,ids,ok = project((r@rays(K))*d+t[:,None],K)
        ok &= d>0
        np.minimum.at(surfaces[i],ids[ok],z[ok])
        hole = ~np.isfinite(surfaces[i])
        ii = ids[ok]
        du,dv = u[ok]-X[ii]-.5,v[ok]-Y[ii]-.5
        nearest = np.full(P,np.inf)
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
            x,y = X[ii]+dx,Y[ii]+dy
            dist = (du-dx)**2+(dv-dy)**2
            good = (x>=0)&(x<W)&(y>=0)&(y<H)&(dist<=1.)
            dest = y[good]*W+x[good]
            ds = dist[good]
            use = hole[dest] & (ds<nearest[dest])
            np.minimum.at(nearest,dest[use],ds[use])
            use &= ds==nearest[dest]
            surfaces[i,dest[use]] = z[ok][good][use]
    surfaces.sort(axis=0)
    n = np.isfinite(surfaces).sum(axis=0)
    k = np.arange(P)
    return .5*(surfaces[np.maximum(n-1,0)//2,k]+surfaces[n//2,k])

def evaluator(gt,mask,poses,K):
    def error(depth):
        pred = fuse(depth,poses,K)
        return int(np.sum(mask & (abs(pred-gt)>.03*gt)))
    return error

def load_geometry():
    m,dim,params,poses = parse(CAL[0])
    m2,dim2,K,other = parse(CAL[1])
    assert m=="THIN_PRISM_FISHEYE" and dim==(6048,4032) and len(params)==12
    assert m2=="PINHOLE" and dim2==(6220,4141) and np.array_equal(poses,other)
    assert all(os.stat(DEP+n).st_size==6048*4032*4 for n in NAMES)
    raw = [np.memmap(DEP+n,dtype="<f4",mode="r",shape=(6048*4032,)) for n in NAMES]
    stats = convention(raw,poses,K,params)
    depth = grids(raw,K,params)
    K = (K*np.array([W/6220,H/4141]*2)).astype("<f4")
    ids,mask,mutual,feasible,coverage,overlap = select(depth,poses,K)
    group = [NAMES[i] for i in ids]
    p = poses[ids].astype("<f4")
    geom = dict(conventions=stats,views=group,valid_cells=dict(zip(NAMES,(depth>0).sum(axis=1).tolist())),
                eligible_ceiling_all_others=dict(zip(NAMES,feasible.tolist())),
                eligible_by_source=coverage.tolist(),all_directed_counts=overlap.tolist(),
                sample_overlap_from_V4=[stats["z_depth"]["directed_sample_matches_3pct"][ids[-1]][i] for i in ids[:4]],
                intrinsics=K.tolist(),mutual_counts=mutual[np.ix_(ids,ids)].tolist(),
                eligible=int(mask.sum()),eligible_indices=np.flatnonzero(mask).tolist())
    return geom,depth[ids[:4]].copy(),depth[ids[4]].copy(),mask,p,K

def quantize(d,bits,lo=.25,hi=64.):
    n = 2**bits-1
    h = np.log(float(hi)/float(lo))/(n-1)
    table = np.r_[0.,np.exp(np.linspace(np.log(float(lo)),np.log(float(hi)),n))].astype("<f4")
    scaled = np.log(np.clip(d.astype(float),lo,hi)/lo)/h
    codes = np.where(d>0,1+np.rint(scaled),0).astype(np.uint8)
    return codes,table,dict(bits=bits,lo=float(lo),hi=float(hi),ratio=float(hi)/float(lo),
                            log_step=float(h),step_ratio=float(np.exp(h)),
                            worst_relative_error=float(np.expm1(h/2)),
                            max_step_m=float(hi*(-np.expm1(-h))))

def gf_tables():
    # GF(2^8), polynomial x^8+x^4+x^3+x^2+1. Systematic [I; 111; 124].
    e = np.zeros(255,int)
    v = 1
    for j in range(255):
        e[j] = v
        v <<= 1
        if v>=256:
            v ^= 0x11d
    assert len(set(e))==255
    log = np.zeros(256,int)
    log[e] = np.arange(255)
    mul = e[(log[:,None]+log[None,:])%255].astype(np.uint8)
    mul[0] = mul[:,0] = 0
    gen = np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,2,4]],np.uint8)
    return gen,mul

def gf_mat(a,b):
    return np.bitwise_xor.reduce(MUL[a[:,:,None],b[None,:,:]],axis=1)

def inverses():
    dec = {}
    for pair in ERASURES:
        keep = [i for i in range(5) if i not in pair]
        m = np.c_[GEN[keep],np.eye(3,dtype=np.uint8)]
        for i in range(3):
            j = i+np.flatnonzero(m[i:,i])[0]
            m[[i,j]] = m[[j,i]]
            m[i] = MUL[np.flatnonzero(MUL[m[i,i]]==1)[0],m[i]]
            for k in range(3):
                if k!=i:
                    m[k] ^= MUL[m[k,i],m[i]]
        assert np.array_equal(gf_mat(m[:,3:],GEN[keep]),np.eye(3))
        dec[pair] = (keep,m[:,3:])
    return dec

def recover(packets,pair):
    keep,inv = DEC[pair]
    return gf_mat(inv,packets[keep])

def pack(a,bits,n):
    return np.packbits((a.ravel()[:,None]>>np.arange(bits-1,-1,-1))&1).reshape(n,-1)

def unpack(a,bits):
    return (np.unpackbits(a).reshape(-1,bits) @ (1<<np.arange(bits-1,-1,-1))).astype(np.uint8).reshape(4,256)

def xor_packets(x):
    return np.vstack([x,np.bitwise_xor.reduce(x,axis=0)])

def xor_audit():
    # Every possible ordered byte pair at every pair of camera positions.
    a,b = np.meshgrid(B,B)
    for i,j in PAIRS:
        x = np.stack([a^17,b^29,a^43,b^83])
        x[i],x[j] = a,b
        c,d = survivors((i,j))
        syndrome = np.bitwise_xor.reduce(x,axis=0)^x[c]^x[d]
        assert np.array_equal(syndrome,a^b) and np.array_equal(syndrome^a,b)

def survivors(pair):
    return [k for k in range(4) if k not in pair]

JOINT,MASK,OWN,PERM = "Joint","Masked-Partner","No-Parity-OwnVis","Permuted-Partner"
GLOBAL,ADAPT,HYB = "Global6-RS53","PaidAdaptive6-RS53","Hybrid7"
ARMS = (JOINT,MASK,OWN,PERM)
METHODS = ARMS+(GLOBAL,ADAPT,HYB)

def wire(name,q,poses,K,meta):
    # Payload contains 60 pose floats, shared K and any paid bounds.
    extra = np.array([meta["lo"],meta["hi"]],"<f4").tobytes() if name==ADAPT else b""
    payload = poses.tobytes()+K.tobytes()+extra
    assert len(payload)==256+len(extra)
    cal = [bytes([255,i,meta["bits"],len(extra)])+payload.ljust(320,b"\0") for i in range(3)]
    assert len(set(chunk[4:] for chunk in cal))==1
    floats = np.frombuffer(cal[0][4:],"<f4")
    assert np.array_equal(floats[:60],poses.ravel()) and np.array_equal(floats[60:64],K)
    if extra:
        assert floats[64:66].tolist()==[meta["lo"],meta["hi"]]
    stripes = []
    stream = cal.copy()
    for t,pixels in enumerate(TILES):
        x = q[:,pixels]
        if name==JOINT:
            packets = xor_packets(x)
            for j in range(4):
                assert np.array_equal(np.bitwise_xor.reduce(np.delete(packets,j,axis=0),axis=0),x[j])
        elif name==HYB:
            upper = gf_mat(GEN,pack(x>>4,3,3))
            lower = xor_packets(pack(x&15,4,4))
            packets = np.c_[upper,lower]
            assert np.array_equal((unpack(upper[:3],3)<<4)|unpack(lower[:4],4),x)
            for j in range(4):
                assert np.array_equal(np.bitwise_xor.reduce(np.delete(lower,j,axis=0),axis=0),lower[j])
            for pair in ERASURES:
                assert np.array_equal(unpack(recover(upper,pair),3),x>>4)
        else:
            packets = gf_mat(GEN,pack(x,6,3))
            for pair in ERASURES:
                assert np.array_equal(unpack(recover(packets,pair),6),x)
        assert packets.shape==(5,256) and packets.dtype==np.uint8
        frames = [bytes([t,i,meta["bits"],len(extra)])+p.tobytes() for i,p in enumerate(packets)]
        stream.extend(frames)
        stripes.append(np.stack([np.frombuffer(f[4:],np.uint8) for f in frames]))
    assert list(map(len,stream)) == [324]*3+[260]*60
    data = b"".join(stream)
    assert len(data)==16572
    meta.update(bytes=len(data),cal_used_B=len(payload),wire_sha256=hashlib.sha256(data).hexdigest())
    return np.stack(stripes)

def footprint(observed):
    # A violation must also clear the closest valid surface within one pixel.
    red = np.where(observed>0,observed,np.inf).reshape(H,W)
    low = np.minimum.reduce([p for p in np.lib.stride_tricks.sliding_window_view(
        np.pad(red,1,constant_values=np.inf),(H,W)).reshape(9,H,W)]).ravel()
    return np.where(observed>0,low,0.)

def visibility(i,pix,values,surviving,poses,K):
    # values is a shared candidate table or an array of per-pixel true depths.
    cost = np.zeros((len(pix),values.shape[-1]),np.int16)
    for j,obs in surviving.items():
        r,t = transform(poses[i],poses[j])
        xyz = (r@rays(K)[:,pix])[:,:,None]*values+t[:,None,None]
        _,_,z,idx,inside = project(xyz,K)
        cost += inside & (values>0) & (z < (1-TOL)*footprint(obs)[idx])
    return cost

def visibility_audit(q,table,poses,K):
    bad = valid = bad3 = valid3 = 0
    for i in range(4):
        pix = np.flatnonzero(q[i])
        other = {j:table[q[j]] for j in range(4) if i!=j}
        for js in itertools.combinations(other,2):
            v = visibility(i,pix,table[q[i,pix,None]],{j:other[j] for j in js},poses,K)
            bad += int((v>0).sum())
            valid += len(pix)
        bad3 += int((visibility(i,pix,table[q[i,pix,None]],other,poses,K)>0).sum())
        valid3 += len(pix)
    return dict(false_reject=bad/valid,rejected=bad,valid=valid,
                all_three_false_reject=bad3/valid3,all_three_rejected=bad3,all_three_valid=valid3)

def prior(received,pix,labels,bits=8):
    # Only adjacent intact tile borders. A unit pseudocount on both validity
    # outcomes stabilizes the invalid prior. Costs are Q10 fixed point.
    x,y = X[pix],Y[pix]
    edges = [(x%16+1,-1,x>=16),(16-x%16,1,x<48),(y%16+1,-W,y>=16),(16-y%16,W,y<32)]
    cost = np.zeros(labels.shape,dtype=float)
    weight = np.zeros((256,1))
    positive = np.zeros_like(weight)
    scale = (2**bits-2)/254.
    for distance,step,ok in edges:
        if not ok[0]:
            continue
        boundary = pix+distance*step
        assert not np.isin(boundary,pix).any()
        neighbor = received[boundary,None].astype(float)
        w = 4./distance[:,None]
        valid = (neighbor>0)*w
        weight += w
        positive += valid
        cost += valid*np.minimum(abs(labels-neighbor)/(8*scale),3.)
    pvalid = (positive+1)/(weight+2)
    u = np.where(labels==0,-np.log(1-pvalid),cost/np.maximum(positive,1)-np.log(pvalid))
    return np.rint(u*1024).astype(np.int32)

def hybrid_decode(stripe,pair,received,pix):
    # Three upper bits are exact. Optimize the uncertain lower nibbles
    # with XOR and the same boundary model, using no withheld measurements.
    a,b = pair
    c,d = survivors(pair)
    high = unpack(recover(stripe[:,:128],pair),3)<<4
    syn = stripe[4,128:]^stripe[c,128:]^stripe[d,128:]
    s = np.unpackbits(syn).reshape(256,4)@np.array([8,4,2,1],np.uint8)
    left = high[a,:,None]|B[:16]
    right = high[b,:,None]|(s[:,None]^B[:16])
    idx = (prior(received[a],pix,left,7)+prior(received[b],pix,right,7)).argmin(axis=1)
    return np.stack([left[ROWS,idx],right[ROWS,idx]])

def infer(stripe,pair,received,pix,table,poses,K,rng):
    a,b = pair
    c,d = survivors(pair)
    s = stripe[4]^stripe[c]^stripe[d]
    obs = {j: table[received[j]] for j in (c,d)}
    labels = np.broadcast_to(B,(256,256))
    u,v = [],[]
    for i in pair:
        u.append(prior(received[i],pix,labels))
        v.append(visibility(i,pix,table,obs,poses,K).astype(np.int32)*2048)
    zero = np.stack([(f[:,1:]==f[:,1,None]).all(axis=1) for f in v])
    la,lb = u[0]+v[0],u[1]+v[1]
    index = s[:,None]^labels
    def partner(f):
        return f[ROWS[:,None],index]
    total = la+partner(lb)
    best = total.argmin(axis=1).astype(np.uint8)
    joint = np.stack([best,s^best])
    # Independent factor-to-variable scatter of both min-sum messages.
    ma,mb = np.empty_like(la),np.empty_like(lb)
    np.put_along_axis(ma,index,lb,axis=1)
    np.put_along_axis(mb,index,la,axis=1)
    gap = max(abs((la+ma)-total).max(),abs((lb+mb)-partner(total)).max())/1024
    assert gap<=1e-6 and np.array_equal(joint[0]^joint[1],s)
    masked = np.stack([(la+partner(u[1])).argmin(1),(lb+partner(u[0])).argmin(1)])
    own = np.stack([la.argmin(1),lb.argmin(1)])
    random = np.stack([(la+partner(u[1]+rng.permuted(v[1],axis=1))).argmin(1),
                       (lb+partner(u[0]+rng.permuted(v[0],axis=1))).argmin(1)])
    return dict(zip(ARMS,[joint,masked.astype(np.uint8),own.astype(np.uint8),random.astype(np.uint8)])),zero,float(gap)

def receive(stripes,t,pair):
    out = stripes[t].copy()
    out[list(pair)] = 0
    return out

def interventions(q,wiredata,table,poses,K):
    masks = []
    frozen = []
    rng = np.random.default_rng(SEED)
    maxdiff = 0.
    for t,pix in enumerate(TILES):
        for pair in PAIRS:
            ix = np.ix_(pair,pix)
            rx = q[JOINT].copy()
            rx[ix] = 0
            pred,zero,gap = infer(receive(wiredata[JOINT],t,pair),pair,rx,pix,table[JOINT],poses[:4],K,rng)
            maxdiff = max(maxdiff,gap)
            masks.append(zero)
            for method in (GLOBAL,ADAPT):
                recovered = recover(receive(wiredata[method],t,pair),pair)
                pred[method] = unpack(recovered,6)[list(pair)]
            hybrid = q[HYB].copy()
            hybrid[ix] = 0
            pred[HYB] = hybrid_decode(receive(wiredata[HYB],t,pair),pair,hybrid,pix)
            frozen.append((t,pair,pred))
    masks = np.stack(masks)
    masks.setflags(write=False)
    return frozen,masks,maxdiff

def score(frozen,masks,q,table,depth,eval_error,clean,n):
    rows = []
    hits = {k:np.zeros((4,P),int) for k in METHODS}
    count = np.zeros((4,P),int)
    for (t,pair,pred),zero in zip(frozen,masks):
        pix = TILES[t]
        ix = np.ix_(pair,pix)
        count[ix] += zero
        gt = depth[ix]
        source_valid = zero & (gt>0)
        assert np.array_equal(pred[JOINT][0]^pred[JOINT][1],np.bitwise_xor.reduce(q[JOINT][ix],axis=0))
        for name in METHODS:
            base = JOINT if name in ARMS else name
            codes = q[base].copy()
            original = codes[ix]
            codes[ix] = pred[name]
            if name in (ADAPT,GLOBAL):
                assert np.array_equal(codes,q[name])
            exact = (original==pred[name]) & zero
            hits[name][ix] += exact
            reconstruction = table[base][codes]
            near = (abs(reconstruction[ix]-gt)<=.03*gt)&source_valid
            quant = table[base][original]
            near_q = (abs(reconstruction[ix]-quant)<=.03*quant)&source_valid
            err = eval_error(reconstruction)
            rows.append(dict(tile=t,A=pair[0],B=pair[1],method=name,eligible=n,
                             clean_errors=clean[name],clean_E_geo=clean[name]/n,
                             forced_errors=err,forced_E_geo=err/n,
                             zero_n=int(zero.sum()),zero_exact=int(exact.sum()),
                             zero_valid=int(source_valid.sum()),zero_valid_exact=int((exact&source_valid).sum()),
                             zero_within3_laser=int(near.sum()),zero_within3_quantized=int(near_q.sum())))
    assert len(rows)==72*len(METHODS)
    assert len({(r["tile"],r["A"],r["B"],r["method"]) for r in rows})==len(rows)
    def rate(k,m):
        return k/m if m else None
    aggregate = {}
    distinct = count>0
    for name in METHODS:
        data = [r for r in rows if r["method"]==name]
        def total(key):
            return sum(r[key] for r in data)
        z,v = total("zero_n"),total("zero_valid")
        aggregate[name] = dict(clean_E_geo=clean[name]/n,forced_E_geo=total("forced_errors")/(72*n),
           clean_errors=clean[name],forced_errors=total("forced_errors"),
           zero_exact=rate(total("zero_exact"),z),zero_exact_hits=total("zero_exact"),
           zero_exact_valid=rate(total("zero_valid_exact"),v),
           zero_exact_location_weighted=float((hits[name][distinct]/count[distinct]).mean()) if z else None,
           zero_within3_laser=rate(total("zero_within3_laser"),v),
           zero_within3_quantized=rate(total("zero_within3_quantized"),v))
    support = dict(distinct=int(distinct.sum()),distinct_valid=int((distinct&(depth>0)).sum()),
                   occurrences=int(count.sum()),valid_occurrences=int(count[depth>0].sum()),
                   mask_sha256=hashlib.sha256(masks.tobytes()).hexdigest())
    with open("pilot_patterns.csv","w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return aggregate,support

def mechanism(a):
    result = {}
    for key in ("zero_exact","zero_exact_valid","zero_exact_location_weighted",
                "zero_within3_laser","zero_within3_quantized","forced_E_geo"):
        direction = -1 if key=="forced_E_geo" else 1
        j,m,p = [a[name][key] for name in (JOINT,MASK,PERM)]
        gain = None if j is None else 100*direction*(j-m)
        residual = None if j is None else 100*direction*(p-m)
        destroyed = 1-residual/gain if gain is not None and gain>0 else None
        result[key] = dict(joint_gain_pp=gain,permuted_gain_pp=residual,
                           fraction_destroyed=destroyed,at_least_80pct=None if destroyed is None else destroyed>=.8)
    return result

def gates(s):
    g,a,z,m = s["geometry"],s["methods"],s["zero_support"],s["mechanism"]
    exact = m["zero_exact"]["joint_gain_pp"]
    budget = s["cpu_seconds"]
    c = g["conventions"]
    assets = (c["z_depth"]["median_rel_err"]<c["ray_dist"]["median_rel_err"] and
              c["z_depth"]["fraction_below_1pct"]>c["ray_dist"]["fraction_below_1pct"]
              and g["eligible"]>=1024 and not events)
    ok = {
        "S1_Asset_and_Time":assets and budget["total"]<=180 and budget["step1"]<=30 and
                            budget["step2"]<=30 and budget["steps3_4"]<=120,
        "S2_Clean_Fusion":g["clean_accuracy"]>=.90 and g["visibility"]["false_reject"]<=.01,
        "S3_ZeroSupport_Count":z["distinct"]>=256,
        "S4_ZeroSupport_Gain":exact is not None and exact>=5.,
        "S5_FifthView_Mechanism":a[JOINT]["forced_errors"]<a[MASK]["forced_errors"],
        "S6_Beat_Adaptive_6bit_RS53":any(a[JOINT][k]<a[ADAPT][k] for k in ("clean_errors","forced_errors"))
    }
    s["assets_valid"] = assets
    s["stop_conditions"] = {k:"PASS" if v else "STOP" for k,v in ok.items()}
    s["PILOT_VERDICT"] = "CONTINUE" if all(ok.values()) else "KILL_STOP"

def pct(x):
    return "N/A" if x is None else f"{100*x:.4f}%"

def pp(x):
    return "N/A" if x is None else f"{x+0.:+.5f} pp"

def report(s):
    g,a,z,m = s["geometry"],s["methods"],s["zero_support"],s["mechanism"]
    h = s["wire"][ADAPT]
    c = s["cpu_seconds"]
    v = g["visibility"]
    metrics = [f'Assets verified = {s["assets_valid"]}, ≤{c["total"]:.3f} / 180 CPU-s charged, {s["firewall_events"]} firewall events',
               f'FP32 accuracy {pct(g["clean_accuracy"])} (≥90%), clean false rejection {pct(v["false_reject"])} (≤1%)',
               f'{z["distinct"]} distinct locations (≥256)',
               f'{pp(m["zero_exact"]["joint_gain_pp"])} exact over Masked-Partner (≥+5 pp)',
               f'{pp(m["forced_E_geo"]["joint_gain_pp"])} reduction in forced E_geo (>0 pp)',
               f'Joint vs paid adaptive, clean {pct(a[JOINT]["clean_E_geo"])} vs {pct(a[ADAPT]["clean_E_geo"])}, forced {pct(a[JOINT]["forced_E_geo"])} vs {pct(a[ADAPT]["forced_E_geo"])}. Joint must win at least once.']
    lines = ["# R17-P1-PILOT · ETH3D pipes · DEV", "", "PILOT_VERDICT: "+s["PILOT_VERDICT"], "",
             "| Gate | Result | Observation and decision rule |","|---|---|---|"]
    for (gate,status),detail in zip(s["stop_conditions"].items(),metrics):
        lines.append(f"| {gate} | **{status}** | {detail} |")
    lines += ["","## Clean geometry","",
              " · ".join(f"V{i} = {n}" for i,n in enumerate(g["views"]))+". V4 was withheld from recovery.",
              "", "Both calibrations matched for all 14 images. A 49-pixel lattice of pinhole centers was projected between all ordered view pairs. The check retained positive, valid in-frame target samples including occlusions. The comparison uses relative error against the target sample.",""]
    for mode,r in g["conventions"].items():
        lines.append(f'- {mode} had {r["n"]:,} comparisons, median {r["median_rel_err"]:.7g} and {pct(r["fraction_below_1pct"])} below 1%.')
    lines += ["","The 6048 × 4032 THIN_PRISM_FISHEYE z maps were inverse-mapped with nearest sampling to 6220 × 4141 PINHOLE. Floor-partitioned cells used exact valid medians with at least 25% valid coverage. Intrinsics scaled by 64/6220 and 48/4141.",
              "", "Centrality sums the smaller of the two directional counts of valid depth agreements within 3% per camera pair. Sources rank by mutual V4 agreement, then by total directed agreement with the growing group, excluding empty grids. A valid V4 cell qualifies when at least one source has a valid observation at its projection and the point lies no more than 5% behind that observation. The frozen index list is in pilot_summary.json.",
              "",f'**Coverage limitation.** Only DSC_0646 can reach 1,024 cells even with all other sources. V0–V3 had {[g["valid_cells"][i] for i in g["views"][:4]]} valid cells and individually covered {g["eligible_by_source"]} eligible V4 cells. Thus V0 supplies the entire low-resolution denominator. A four-way direct overlap test at this scale is infeasible. The full-resolution lattice gave {g["sample_overlap_from_V4"]} directed matches from V4 within 3%.',
              "",f'The per-source z-buffer fills empty cells from the closest projection within one pixel, then takes the median across available views. Missing or >3% error counted against {g["eligible"]} cells, including {g["clean_errors"]} FP32 errors (E_geo {pct(g["clean_E_geo"])}).',
              "",f'The visibility test requires a valid center and uses 4% clearance from the closest valid depth in its 3 × 3 footprint. It rejected {v["rejected"]}/{v["valid"]} clean true 8-bit candidates across all survivor pairs. With all three other views it rejected {v["all_three_rejected"]}/{v["all_three_valid"]} ({pct(v["all_three_false_reject"])}).',
              "", "## Wire and decoding", "",
              "Each serialized stream used 12 × 5 × 260 + 3 × 324 = 16,572 bytes. Each calibration copy includes 60 float32 pose entries, four shared intrinsic floats and, for adaptive coding, two range floats, padded to 320 bytes plus a four-byte header. All depth headers also used four bytes.",
              "",f'The paid source-only range was [{h["lo"]:.9g}, {h["hi"]:.9g}] m, ratio {h["ratio"]:.9g}. The 62 intervals have h₆ = ln(ratio)/62 = {h["log_step"]:.10g}, multiplicative step {h["step_ratio"]:.10g}, maximum absolute spacing {h["max_step_m"]:.9g} m and worst relative rounding error {pct(h["worst_relative_error"])}.',
              "", "All other quantizers use 0.25–64 m. Code zero means invalid. XOR passed all 65,536 byte combinations at each of six camera pairs. Both 6-bit codes packed 768 bytes and recovered exactly for all ten packet pairs on every stripe using GF(256) with polynomial 0x11d. The hybrid uses three upper bits in 3 × 128 bytes and four lower bits in 4 × 128 bytes. This is the uniform split that fits the stated substripes. All upper bits survived any two losses. Missing lower nibbles were chosen jointly using XOR and the border prior.",
              "", "## Forced recovery", "",
              f'All 72 tile and pair interventions used the same {g["eligible"]} V4 cells. The zero-support mask was frozen before comparing predictions to truth. It contained {z["occurrences"]} occurrences ({z["valid_occurrences"]} laser-valid), representing {z["distinct"]} distinct locations ({z["distinct_valid"]} valid).',
              "", "| Method | Clean E_geo ↓ | Forced E_geo ↓ | Zero exact ↑ | Valid exact ↑ | Valid within 3% of laser ↑ | Valid within 3% of quantized ↑ |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name,r in a.items():
        lines.append("| "+name+" | "+" | ".join(pct(r[k]) for k in ("clean_E_geo","forced_E_geo","zero_exact","zero_exact_valid","zero_within3_laser","zero_within3_quantized"))+" |")
    lines += ["", "Exact rates pool erased occurrences, including invalid labels, in each method’s alphabet. Depth rates use only laser-valid occurrences. The control arms share the 8-bit stream. The classical methods use their own alphabets.",
              "",f'The Joint gain with equal weight per distinct location was {pp(m["zero_exact_location_weighted"]["joint_gain_pp"])}. The within-3% gain against laser depth was {pp(m["zero_within3_laser"]["joint_gain_pp"])}.',
              "", "Each missing symbol used adjacent intact tile borders with weights 4/distance, a smoothed validity prior and capped absolute label differences. Each surviving camera contributes two cost units for a free-space violation. Only C and D enter the shared visibility tables. The support test checks constancy on labels 1–255.",
              "",f'Each pattern evaluated all 256 XOR partners per pixel. The maximum discrepancy against min-sum messages was {s["min_sum_max_abs_diff"]:.3g}. Masked-Partner removes only partner visibility in each direction. No-Parity-OwnVis uses individual unaries. Permuted-Partner shuffles partner visibility labels independently per pixel and direction with seed {SEED}.',
              "", "### Permutation check","",
              "Gain destruction equals one minus permuted gain divided by Joint gain, both relative to Masked-Partner. A nonpositive Joint gain leaves destruction undefined. The target is at least 80%.",""]
    for k in ("zero_exact","zero_within3_laser","forced_E_geo"):
        r = m[k]
        status = {True:"PASS",False:"FAIL",None:"N/A"}[r["at_least_80pct"]]
        lines.append(f'- {k} had Joint gain {pp(r["joint_gain_pp"])}, permuted gain {pp(r["permuted_gain_pp"])} and destruction {pct(r["fraction_destroyed"])} ({status}).')
    lines += ["","## Execution","",f'The corrected process used {c["current_process"]:.3f} CPU-s through an initial report write. Cumulative charges include a conservative 19 CPU-s allowance for the first pass, coverage audit, startup checks and finalization. Step 1 charged {c["step1"]:.3f} / 30 CPU-s, step 2 charged {c["step2"]:.3f} / 30 CPU-s and steps 3–4 charged {c["steps3_4"]:.3f} / 120 CPU-s. CUDA was disabled, with 0.00 GPU-minutes. The input allowlist covers the four calibration files and 14 depth maps. Python stat and lstat calls explicitly emit audit events. No other scene was used.',
              "", "An initial lexicographic tie break admitted two empty source grids. That pass stopped at S4, S5 and S6 (−0.92188 pp exact gain, zero forced gain). The correction used clean overlap to resolve ties among nonempty sources. V4, eligibility, thresholds, costs and all codecs stayed fixed. The initial result is recorded in pilot_summary.json.",
              "", "The pilot follows the supplied six gates. The external review file was outside the authorized input set. Results apply only to this DEV scene and these interventions."]
    return "\n".join(lines)+"\n"

def save(summary,step2_end):
    now = cpu()
    summary["cpu_seconds"].update(total=now+19,current_process=now,steps3_4=now-step2_end+3.9)
    summary["firewall_events"] = len(events)
    gates(summary)
    with open("pilot_summary.json","w") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    with open("PILOT_REPORT.md","w") as f:
        f.write(report(summary))

def main():
    global GEN,MUL,DEC
    geometry,depth,gt,mask,poses,K = load_geometry()
    error = evaluator(gt,mask,poses,K)
    n = geometry["eligible"]
    fp = error(depth)
    q,table,wiredata,meta = {},{},{},{}
    q[JOINT],table[JOINT],meta[JOINT] = quantize(depth,8)
    vis = visibility_audit(q[JOINT],table[JOINT],poses[:4],K)
    geometry.update(clean_errors=fp,clean_E_geo=fp/n,clean_accuracy=1-fp/n,visibility=vis)
    step1 = cpu()
    print("Geometry",geometry["views"],geometry["conventions"],n,fp,vis,step1,flush=True)
    GEN,MUL = gf_tables()
    DEC = inverses()
    xor_audit()
    q[GLOBAL],table[GLOBAL],meta[GLOBAL] = quantize(depth,6)
    q[ADAPT],table[ADAPT],meta[ADAPT] = quantize(depth,6,float(depth[depth>0].min()),float(depth.max()))
    q[HYB],table[HYB],meta[HYB] = quantize(depth,7)
    clean = {}
    for name in q:
        wiredata[name] = wire(name,q[name],poses,K,meta[name])
        clean[name] = error(table[name][q[name]])
    for name in ARMS[1:]:
        clean[name] = clean[JOINT]
    step2 = cpu()
    print("Wire verified",clean,step2-step1,flush=True)
    trials,masks,gap = interventions(q,wiredata,table,poses,K)
    aggregate,support = score(trials,masks,q,table,depth,error,clean,n)
    s = dict(pilot="R17-P1-PILOT",scene="pipes",split="DEV",runtime=sys.executable,numpy=np.__version__,
             script_sha256=hashlib.sha256(open(SCRIPT,"rb").read()).hexdigest(),
             gpu_minutes=0.,firewall_events=len(events),cpu_seconds=dict(step1=step1+15,step2=step2-step1+.1,
                corrected_step1=step1,corrected_step2=step2-step1,prior_and_finalization_allowance=19.),
             initial_pass=dict(reason="lexical ties admitted empty sources",views=[647,634,635,636,646],
                source_valid_cells=[1142,23,0,0],eligible=1039,cpu_process_shell=8.724,coverage_audit_cpu=5.069,
                verdict="KILL_STOP",stops=["S4","S5","S6"],zero_occurrences=21044,distinct_zero=9806,
                script_sha256="1712678f4e3a26bd09a5dd2fcb6bf941c09743b6742405e3da361e0094a57a85",
                patterns_sha256="78e198005b5bc4f2fa0642e43d9b562acbbe5d3c34fed5f05199433c4e5f3322",
                clean_errors_forced_errors_zero_hits=dict(zip(METHODS,[[99,7458,19966],[99,7458,20160],
                  [99,8946,17802],[99,7698,19959],[244,17568,21044],[93,6696,21044],[172,12436,20992]]))),
             geometry=geometry,wire=meta,methods=aggregate,zero_support=support,mechanism=mechanism(aggregate),
             patterns=len(trials),pattern_rows=len(trials)*len(METHODS),min_sum_max_abs_diff=gap,
             audit=dict(xor_pair_byte_combinations=6*65536,rs53_two_losses_per_6bit_method=120,
                        hybrid_upper_roundtrips=120,rs54_single_losses_per_method=48,
                        parity_candidates=72*256*256,seed=SEED,visibility_tol=TOL))
    save(s,step2)
    save(s,step2)
    print(s["PILOT_VERDICT"],s["stop_conditions"],"CPU through final write",cpu())

if __name__=="__main__":
    main()
