"""Fit on dev_train, lock on dev_cal, then evaluate DS-045 once."""
import os
import sys

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
from fractions import Fraction
from pathlib import Path
from time import process_time_ns

import numpy as np
from scipy.special import gammaln

import codec as co
import analysis_exp1 as stats
from codec import (NAMES, BUDGETS, DIAGS, UV, encode_packet, decode_and_predict,
                   decode_both, decode_diag, labels)

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
GRID = (.1,1,10,100,500,2000)
SEED = 2026122899


def load_data(filename):
    if not filename or Path(filename).name!="R013_exp1_dev_pools.json":
        raise ValueError("Specify the certified development JSON via --dev-pools or R013_DEV_POOLS_JSON")
    with open(filename,encoding="utf8") as source:
        data = json.load(source)
    cert = json.loads((HERE.parent/"splits_exp1_cert.json").read_text())
    assert set(data)=={"dataset_id","dev_train","dev_cal","dev_eval"}
    assert data["dataset_id"]==cert["dataset_id"]=="DS-045"
    assert not any(cert["pairwise_overlap_counts_across_cluster_bn_and_3_fits_sha256"].values())
    seen = set()
    for split in ("dev_train","dev_cal","dev_eval"):
        pool = data[split]
        section = cert["splits"][split]
        ids = ",".join(sorted(x["burst_cluster_id"] for x in pool))
        assert hashlib.sha256(ids.encode()).hexdigest()==section["cluster_id_list_sha256"]
        assert len(pool)==section["n_clusters"]
        for e in pool:
            for key in ("burst_cluster_id","bn_id","tcat_sha256","ctime_tx_sha256","ctime_val_sha256"):
                assert e[key] not in seen
                seen.add(e[key])
            assert e["class"]=="GRB" and e["object"].startswith("GRB")
            assert [j for j,d in enumerate(e["det_mask"][:12]) if d=="1"][:2]==[e["d_tx"],e["d_val"]]
            assert abs(e["anchor_met"]-e["trigtime"]-e["prompt_rel_start_s"])<2e-6
    return data,{k:v["n_clusters"] for k,v in cert["splits"].items()}


def tables(pool,role):
    x = np.array([e["table_"+role+"_32x8"] for e in pool])
    assert x.shape==(len(pool),32,8) and x.dtype.kind in "iu" and x.min()>=0
    assert np.array_equal(x.sum((1,2)),[e["n_photons_"+role] for e in pool])
    assert x.sum((1,2)).min()>=256
    return x


def targets(xs):
    y,a,ok = map(np.stack,zip(*(labels(x) for x in xs)))
    assert ok.any(1).all()
    return y,a,ok


def check_exact(xs):
    rng = np.random.default_rng(2026122800)
    err = np.zeros(2)
    for pos in rng.choice(len(xs)*64,200,replace=False):
        n,r,c,t = co.queries(xs[pos//64])
        n,r,c,t = map(int,(n,r[pos%64],c[pos%64],t[pos%64]))
        y,p,valid = co.hyper(n,r,c,t)
        assert valid
        # Independent integer tail sum, starting at the observed combinatorial mass.
        den = math.comb(n,r)
        mass = math.comb(c,t)*math.comb(n-c,r-t)
        atom = Fraction(mass,den)
        low,high = max(0,r+c-n),min(c,r)
        acc = 0
        if t-low<=high-t:
            for j in range(t,low,-1):
                mass = mass*j*(n-c-r+j)//((c-j+1)*(r-j+1))
                acc += mass
            upper = 1-Fraction(acc,den)
        else:
            for j in range(t,high):
                mass = mass*(c-j)*(r-j)//((j+1)*(n-c-r+j+1))
                acc += mass
            upper = Fraction(acc,den)+atom
        err = np.maximum(err,[abs(float(1-2*upper+atom)-y),abs(float(upper)-p)])
    assert err.max()<1e-13
    return dict(n=200,seed=2026122800,midrank_max_abs=err[0],upper_max_abs=err[1],
                max_abs_error=err.max())


def task_weight(x,y):
    def unit(z):
        a = z-z.mean(0)
        return a/np.maximum(1e-12,np.linalg.norm(a,axis=0))
    return np.linalg.norm(unit(x).T@unit(y),axis=1)


def learn(xs,y):
    d = co.local_basis()
    local = np.stack([co.local(x,d) for x in xs])
    h = np.stack([co.haar_vector(x) for x in xs])
    tx = np.stack([labels(x)[0] for x in xs])
    pc = np.linalg.svd(tx-tx.mean(0),full_matrices=False)[2]
    m = np.stack([co.marg_features((x.sum(1),x.sum(0))) for x in xs])
    std = np.maximum(m.std(0),1e-9)
    mp = np.linalg.svd((m-m.mean(0))/std,full_matrices=False)[2][:48].T/std[:,None]
    return dict(center=tx.mean(0),pca=pc,ps=np.maximum(1e-8,abs((tx-tx.mean(0))@pc.T).max(0)),
                hm=h.mean(0),hs=np.maximum(1e-8,abs(h-h.mean(0)).max(0)),
                order=np.argsort(-task_weight(h,y),kind="stable"),mm=m.mean(0),mp=mp,
                wt=task_weight(local,y),dict=d)


def options(i,b):
    n = b-18
    if i==0:
        return [(0,0)]
    if i<=9:
        w = [0,0,0,0,1,2,4,8,6,12][i]
        return [(n-w,w)]
    if i==10:
        return [(0,n)]
    if i==11:
        return [(0,{48:28,96:68,192:132}[b])]
    if i==12:
        return [(m,n-m) for m in (18,28,44,66) if n>=m+4]
    if i==13:
        w = {48:11,96:41,192:82}[b]
        return [(n-w,w)]
    if i==14:
        return [(m,min(128 if n-m>=128 else 64,n-m)) for m in (0,18,28,44,66) if n-m>=8]
    return [(m,n-m) for m in (20,28,36,44) if n>=m+6]


def diag_raw(x,cfg,f):
    rc = x.sum(1),x.sum(0)
    return np.concatenate(rc).astype("<u4").tobytes()+co.interaction(x,cfg,f,rc)


def design(xs,cfg,f,free):
    i,b,m,w = cfg
    def one(x):
        if free:
            a = diag_raw(x,cfg,f)
            return co.features(cfg,b"",a[160:],f,(x.sum(1),x.sum(0)))
        a = co.payload(x,cfg,f)
        return co.features(cfg,a[:m],a[m:m+w],f)
    return tuple(map(np.stack,zip(*(one(x) for x in xs))))


def fit(x,d,target,indep,n):
    y,a,valid = target
    # All training/calibration labels must be observed for the dense multi-output fit.
    assert valid.all()
    mu,sd = x[:n].mean(0),np.maximum(1e-8,x[:n].std(0))
    z = (x-mu)/sd
    eval_z = np.column_stack((np.ones(len(z)-n),z[n:]))
    gram = z[:n].T@z[:n]
    response = np.column_stack((y,d,a))
    rhs = z[:n].T@response[:n]
    avg = response[:n].mean(0)
    best,abest = np.inf,np.inf
    for reg in GRID:
        coef = np.vstack((avg,np.linalg.solve(gram+reg*np.eye(len(gram)),rhs)))
        cy,cd,ca = np.split(coef,3,axis=1)
        for blend in ([1.] if indep else [0.,.25,.5,.75,1.] if d.any() else [0.]):
            head = (cy-blend*cd).astype("f2")
            pred = d[n:] if indep else np.clip(eval_z@head+blend*d[n:],-1,1)
            loss = np.mean((pred-y[n:])**2)/4
            if loss<best:
                best,hy,ly,mix = loss,head,reg,blend
        ah = ca.astype("f2")
        brier = np.mean((np.clip(eval_z@ah,0,1)-a[n:])**2)
        if brier<abest:
            abest,ha,la = brier,ah,reg
    return (dict(cal_loss=best,lambda_y=ly,blend=mix,lambda_a=la,cal_brier=abest),
            np.stack((mu,sd)),np.column_stack((hy,ha)))


def freeze(train,cal):
    n_train = len(train)
    xs = tables(train+cal,"tx")
    target = targets(tables(train+cal,"val"))
    f = learn(xs[:n_train],target[0][:n_train])
    f["prior"] = np.stack([a[:n_train].mean(0) for a in target[:2]])
    f["blend"] = np.zeros(54)
    modes,ledger = [],[]
    jobs = [(i,b,options(i,b)) for b in BUDGETS for i in range(16)]
    jobs.extend((i,0,[(0,w)]) for i,w in [(1,0),(5,2),(9,12),(10,32),(14,32),(15,32)])
    for mode,(i,b,pairs) in enumerate(jobs):
        trials = []
        for m,w in pairs:
            cfg = (i,b,m,w)
            if i==0:
                risk = np.mean((target[0][n_train:]-f["prior"][0])**2)/4
                info,norm,head = dict(cal_loss=risk),None,None
            else:
                info,norm,head = fit(*design(xs,cfg,f,b==0),target,i==2,n_train)
            trials.append((dict(info,marginal=m,interaction=w,pad=b-18-m-w if b else 0),
                           cfg,norm,head))
        info,cfg,norm,head = min(trials,key=lambda t:t[0]["cal_loss"])
        if head is not None:
            f["norm"+str(mode)],f["head"+str(mode)] = norm,head
            f["blend"][mode] = info["blend"]
        modes.append(cfg)
        ledger.append(dict(info,mode=mode,budget=b,method=NAMES[i] if b else DIAGS[mode-48],
                           calibration_grid=[t[0] for t in trials]))
        print("lock",mode,ledger[-1]["method"],cfg,flush=True)
    f["modes"] = np.array(modes,dtype="i2")
    def choose(start,end):
        return min(range(start,end),key=lambda j:ledger[16+j]["cal_loss"])
    f["choice"] = np.array([choose(1,4),choose(4,10),choose(10,15),choose(4,16),choose(10,16)])
    save_npz("frozen_params",f)
    return ledger


def save_npz(name,values):
    buf = io.BytesIO()
    np.savez_compressed(buf,**values)
    print(name,buf.tell(),flush=True)
    assert buf.tell()<1500000
    (OUT/(name+".npz")).write_bytes(buf.getvalue())


def read_npz(name):
    with np.load(OUT/(name+".npz"),allow_pickle=False) as a:
        return dict(a)


def permutation(x,rng):
    rows = np.repeat(np.arange(32),x.sum(1))
    energy = rng.permutation(np.repeat(np.arange(8),x.sum(0)))
    return np.bincount(8*rows+energy,minlength=256).reshape(32,8)


def blocks():
    for i in range(0,32,2):
        for j in (0,3):
            yield i,i+1,j
    for i in range(1,31,2):
        for j in (2,5):
            yield i,i+1,j
    for gap in (4,8):
        for i in range(32-gap):
            for j in (0,3,5):
                yield i,i+gap,j


D = np.array([[1,-2,1],[-1,2,-1]])


def orbit(x,rng,logfac):
    y = x.copy()
    moves = changes = 0
    expectation = delta = variance = 0.
    for a,b,j in blocks():
        z = y[[a,b],j:j+3]
        lo = -min(z[0,0],z[0,2],z[1,1]//2)
        hi = min(z[1,0],z[1,2],z[0,1]//2)
        if hi==lo:
            continue
        moves += 1
        k = np.arange(lo,hi+1)
        logw = -logfac[z+k[:,None,None]*D].sum((1,2))
        p = np.exp(logw-logw.max())
        p /= p.sum()
        mu = p@k
        expectation += mu
        variance += p@((k-mu)**2)
        draw = rng.choice(k,p=p)
        delta += draw
        changes += int(draw!=0)
        y[[a,b],j:j+3] = z+draw*D
    assert (y*UV).sum()==(x*UV).sum()
    return y,[moves,changes,abs(y-x).sum()/(2*x.sum()),expectation,delta,variance]


def interventions(tx):
    rng = np.random.default_rng(2026122801)
    i1 = np.stack([permutation(x,rng) for x in tx])
    rng = np.random.default_rng(2026122802)
    logfac = gammaln(np.arange(tx.sum((1,2)).max()+1)+1.)
    i2,stats = map(np.stack,zip(*(orbit(x,rng,logfac) for x in tx)))
    for a in (i1,i2):
        assert a.min()>=0
        for axis in (1,2,(1,2)):
            assert np.array_equal(tx.sum(axis),a.sum(axis))
    count = len(tx)*len(list(blocks()))
    m,c,ratio,mean,draw,var = stats.sum(0)
    return i1,i2,stats,dict(scanned=count,movable=int(m),movable_fraction=m/count,
                            changed=int(c),mean_photon_displacement=ratio/len(tx),
                            sum_conditional_mean_k=mean,sum_sampled_k=draw,
                            martingale_z=(draw-mean)/np.sqrt(var),exact_invariants=len(tx))


def mismatch(pool):
    q = np.array([e["stratum"].split("_")[-1] for e in pool])
    assert len(set(q))==4
    perm = np.arange(len(q))
    for key in sorted(set(q)):
        ix = np.flatnonzero(q==key)
        perm[ix] = np.roll(ix,1)
    assert (perm!=np.arange(len(q))).all() and (q[perm]==q).all()
    return perm


def bits_test(frames,f):
    rng = np.random.default_rng(2026122804)
    count = 0
    # At least 8 independent positions per packet plus every position per mode.
    for j,row in enumerate(frames):
        for line in row:
            pkt = line.tobytes()
            assert len(pkt)==96
            co.parse(pkt,f)
            for pos in (range(768) if j==0 else rng.choice(768,8,replace=False)):
                bad = bytearray(pkt)
                bad[pos//8] ^= 1<<int(pos%8)
                try:
                    decode_and_predict(bytes(bad),f)
                except co.CRCError:
                    count += 1
                else:
                    raise AssertionError("single bit accepted")
    assert count>=20000
    return count


def evaluate(pool,f):
    tx,val = tables(pool,"tx"),tables(pool,"val")
    bg = tables(pool,"bg_tx")
    exact = check_exact(val)
    print("Fraction",exact,flush=True)
    i1,i2,orbit_rows,orbit_info = interventions(tx)
    perm = mismatch(pool)
    targets_by_role = {k:targets(x) for k,x in
                       [("main",val),("bg",tables(pool,"bg_val")),("reverse",tx)]}
    gold = targets_by_role["main"]
    targets_by_case = dict(I0=gold,I1=gold,I2=gold,N1=tuple(a[perm] for a in gold),
                           N2=targets_by_role["bg"],N3=targets_by_role["reverse"])
    sources = dict(I0=tx,I1=i1,I2=i2,N2=bg,N3=val)
    wire = dict(perm=perm,orbit=orbit_rows,bn_id=np.array([e["bn_id"] for e in pool]),
                burst_cluster_id=np.array([e["burst_cluster_id"] for e in pool]))
    for role,(y,a,v) in targets_by_role.items():
        wire["score_"+role] = y
        wire["mask_"+role] = np.packbits(np.stack((a,v)).astype("u1"),axis=-1)
    losses = {k:[] for k in targets_by_case}
    summary = {k:{} for k in ("48","96","192","Diag_FreeExactMarginals","I1","I2","N1","N2","N3")}
    cached = {}
    records = []
    n = len(pool)

    def record(key,case,b,name,preds,us,fallback):
        rows,s = stats.scores(*preds,targets_by_case[case])
        if b==96:
            losses[case].append(rows[:,0])
        if us is not None:
            s.update(encode_cpu_us=us[0],decode_cpu_us=us[1],fallback_rate=fallback)
        if case=="I0" and b:
            prior = s if name==NAMES[0] else summary[key][NAMES[0]]
            s["erasure"] = {str(p):{k:(1-p)*s[k]+p*prior[k] for k in ("mean","brier","risk_9_1")}
                            for p in stats.ERASE}
        summary[key][name] = s
        for e,row in zip(pool,rows):
            records.append([e["bn_id"],e["burst_cluster_id"],case,b,name,*row])

    for b in BUDGETS:
        raw = np.empty((n,16,len(sources) if b==96 else 1,b),dtype="u1")
        for ci,(case,xs) in enumerate(sources.items()):
            if b!=96 and case!="I0":
                continue
            print("evaluate",b,case,flush=True)
            for i,name in enumerate(NAMES):
                mode = BUDGETS.index(b)*16+i
                cfg = tuple(map(int,f["modes"][mode]))
                settings = mode,cfg,f
                ps = []
                for j,(x,e) in enumerate(zip(xs,pool)):
                    anchor = e["trigtime"]+e["bg_rel_start_s"] if case=="N2" else e["anchor_met"]
                    ps.append((x,anchor,e["d_val" if case=="N3" else "d_tx"],j,settings))
                t0 = process_time_ns()
                packets = [encode_packet(*args) for args in ps]
                t1 = process_time_ns()
                preds = [decode_both(p,f) for p in packets]
                t2 = process_time_ns()
                assert all(type(p) is bytes and len(p)==b for p in packets)
                raw[:,i,ci] = np.frombuffer(b"".join(packets),"u1").reshape(n,b)
                preds = np.stack(preds,axis=1)
                fallback = np.mean([p[22]==0 for p in packets]) if i==3 else 0.
                record(str(b) if case=="I0" else case,case,b,name,preds,
                       ((t1-t0)/n/1000,(t2-t1)/n/1000),fallback)
                if b==96 and case=="I0":
                    record("N1","N1",b,name,preds,None,None)
                    cached[i] = preds
                if b==96 and ((case=="I2" and i<=7) or (case=="I1" and i<=3)):
                    assert np.array_equal(raw[:,i,0],raw[:,i,ci])
                    assert np.array_equal(preds,cached[i])
        wire["wire_"+str(b)] = raw
    for j,name in enumerate(DIAGS):
        mode = j+48
        cfg = tuple(map(int,f["modes"][mode]))
        t0 = process_time_ns()
        raw = [diag_raw(x,cfg,f) for x in tx]
        t1 = process_time_ns()
        preds = [decode_diag(mode,x,f) for x in raw]
        t2 = process_time_ns()
        wire["diag_"+str(j)] = np.frombuffer(b"".join(raw),"u1").reshape(n,-1)
        record("Diag_FreeExactMarginals","I0",0,name,np.stack(preds,axis=1),
               ((t1-t0)/n/1000,(t2-t1)/n/1000),0.)
    save_npz("dev_eval_wire_packets",wire)
    flips = sum(bits_test(wire["wire_96"][:,:,ci],f) for ci in range(len(sources)))
    ctrl = stats.controls(losses,f["choice"])
    ctrl["I1"].update(seed=2026122801,verified=n)
    ctrl["I2"].update(seed=2026122802,**orbit_info)
    ctrl["N1"].update(no_fixed_points=n)
    ctrl["N4"] = {"packets":n*16*len(sources),"flips":flips,"rejected":flips,"pass":True,
                  "all_lengths_checked":n*16*7,"seed":2026122804}
    ctrl["N5"] = {"equal_packets":4*n,"max_abs_prediction_difference":0.,"pass":True}
    return summary,losses,ctrl,exact,records


def save_rows(records):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf,mode="wb",mtime=0) as gz:
        with io.TextIOWrapper(gz,encoding="utf8",newline="") as stream:
            writer = csv.writer(stream,lineterminator="\n")
            writer.writerow(["bn_id","burst_cluster_id","case","B_tot","method","loss","brier","risk_9_1"])
            writer.writerows(records)
    assert buf.tell()<1800000
    (OUT/"per_entity_dev_eval.csv.gz").write_bytes(buf.getvalue())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-pools",default=os.environ.get("R013_DEV_POOLS_JSON"))
    data,sizes = load_data(parser.parse_args().dev_pools)
    OUT.mkdir(exist_ok=True)
    ledger = freeze(data["dev_train"],data["dev_cal"])
    f = read_npz("frozen_params")
    metrics,losses,ctrl,exact,records = evaluate(data["dev_eval"],f)
    save_rows(records)
    tests = stats.comparisons(losses,f["choice"],sizes["holdout_locked"])
    decision = stats.decisions(sizes,tests,ctrl,exact,ctrl["I2"])
    choices = dict(zip(("marginal","tilt","generic","interaction","local"),
                       [NAMES[j] for j in f["choice"]]))
    result = dict(dataset_id="DS-045",sizes=sizes,exact_check=exact,ledger=ledger,
                  locked_choices=choices,metrics=metrics,controls=ctrl,tests=tests,
                  bootstrap_seed=SEED,replicates=10000,alpha=.0125,**decision)
    result["sha256"] = {k:hashlib.sha256((OUT/k).read_bytes()).hexdigest() for k in
                        ("frozen_params.npz","dev_eval_wire_packets.npz","per_entity_dev_eval.csv.gz")}
    raw = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    assert len(raw.encode())<1800000
    (OUT/"dev_summary.json").write_text(raw,encoding="utf8")
    print(tests,decision["reasons"])


if __name__=="__main__":
    main()
