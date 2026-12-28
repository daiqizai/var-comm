"""Read-only replay. No training module, source tables or pool paths required."""
import os
import sys

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name] = "1"

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
from scipy.stats import binomtest, binom

from codec import BUDGETS, DIAGS, NAMES, CRCError, decode_and_predict, decode_both, decode_diag

OUT = Path(__file__).resolve().parent/"results"
worst = 0.


def check(actual,expected):
    global worst
    delta = np.max(np.abs(np.asarray(actual,float)-np.asarray(expected,float)))
    assert delta<1e-12,(delta,actual,expected)
    worst = max(worst,float(delta))


def crc_entry(x):
    x <<= 8
    for _ in range(8):
        x = ((x<<1)^(0x1021 if x&0x8000 else 0))&65535
    return x


TABLE = [crc_entry(x) for x in range(256)]


def crc(buf):
    state = 65535
    for x in buf:
        state = ((state<<8)&65535)^TABLE[(state>>8)^x]
    return state


def frame(p,j,i,b,ledger):
    assert len(p)==b
    seq,kind,flags,n,cs = struct.unpack("<HBBHH",p[:8])
    assert (seq,kind,flags,n)==(j,i,0,b-8)
    assert crc(p[:6]+p[8:])==cs
    assert math.isfinite(struct.unpack(">d",p[8:16])[0]) and p[16] in range(0,192,16)
    mode = 16*BUDGETS.index(b)+i
    assert p[17]==mode
    item = ledger[mode]
    end = 18+item["marginal"]+item["interaction"]
    assert end+item["pad"]==b and not any(p[end:])


def grade(pred,gold):
    y,p = pred
    true,a,valid = gold
    assert np.all(abs(y)<=1) and np.all((0<=p)&(p<=1))
    action = (p>=.1).astype(int)
    harm = (1-action)*9*a+action*(1-a)
    risk = np.minimum(1-p,9*p)
    rows,curves = [],[]
    for j,mask in enumerate(valid):
        err = (y[j,mask]-true[j,mask])*.5
        prob = p[j,mask]-a[j,mask]
        cost = harm[j,mask]
        rows.append((err@err/len(err),prob@prob/len(prob),cost.mean()))
        costs = cost[np.argsort(risk[j,mask],kind="stable")]
        curves.append([(k/len(costs),costs[:k].mean()) for k in
                       [math.ceil(q*len(costs)) for q in (.25,.5,.75,1)]])
    return np.array(rows),np.mean(curves,axis=0)


def check_tests(s,f,loss):
    m,t,g,i,l = map(int,f["choice"])
    main = loss["I0"]
    pairs = [(main[m],main[i]),(main[t],main[l]),(main[g],main[15]),(loss["I2"][15],main[15])]
    h = s["sizes"]["holdout_locked"]
    critical = min(k for k in range(h+1) if binomtest(k,h,alternative="greater").pvalue<=.0125)
    for j,(base,candidate) in enumerate(pairs,1):
        q = s["tests"]["C"+str(j)]
        d = base-candidate
        k = np.sum(d>(.001 if j==4 else .002))
        check([d.mean(),100*d.mean()/base.mean(),k,critical],
              [q["mean_difference"],q["relative_risk_reduction_pct"],q["K"],q["critical_k"]])
        check(binomtest(k,len(d),alternative="greater").pvalue,q["p_one_sided"])
        check(binom.pmf(np.arange(critical,h+1),h,k/len(d)).sum(),q["exact_binomial_power"])
        sample = np.random.default_rng(2026122899).choice(d,(10000,len(d)))
        check(np.percentile(sample.mean(axis=1),[.625,99.375]),q["bootstrap_ci_98_75"])
    for case,z in loss.items():
        ctrl = s["controls"][case]
        for j,name in enumerate(NAMES):
            check((z[j]-main[j]).mean(),ctrl["loss_change_from_I0"][name])
        for key,(u,v) in zip(("C1","C2","C3","proposed_over_marginal","proposed_over_tilt"),
                             [(m,i),(t,l),(g,15),(m,15),(t,15)]):
            check((z[u]-z[v]).mean(),ctrl["gain"][key])
    assert s["unlock_holdout"]==all(not v["triggered"] for v in s["abandonment"].values())
    assert not s["holdout_accessed"]


def main():
    assert crc(b"123456789")==0x29b1
    s = json.loads((OUT/"dev_summary.json").read_text())
    for name,digest in s["sha256"].items():
        assert name in ("per_entity_dev_eval.csv.gz","dev_eval_wire_packets.npz","frozen_params.npz")
        contents = (OUT/name).read_bytes()
        assert len(contents)<(1500000 if name.endswith("npz") else 1800000)
        assert hashlib.sha256(contents).hexdigest()==digest
    with np.load(OUT/"frozen_params.npz",allow_pickle=False) as a:
        f = dict(a)
    with np.load(OUT/"dev_eval_wire_packets.npz",allow_pickle=False) as a:
        wire = dict(a)
    entities = list(zip(wire["bn_id"],wire["burst_cluster_id"]))
    n = len(entities)
    assert n==s["sizes"]["dev_eval"]==len(set(entities))
    for j,item in enumerate(s["ledger"]):
        i,b,m,w = f["modes"][j]
        assert (b,m,w)==(item["budget"],item["marginal"],item["interaction"])
        assert item["method"]==(NAMES[i] if b else DIAGS[j-48])
        check(item["cal_loss"],min(x["cal_loss"] for x in item["calibration_grid"]))
    for (a,b),index in zip([(1,4),(4,10),(10,15),(4,16),(10,16)],f["choice"]):
        assert index==min(range(a,b),key=lambda j:s["ledger"][16+j]["cal_loss"])
    rows = {}
    with gzip.open(OUT/"per_entity_dev_eval.csv.gz","rt") as stream:
        for r in csv.DictReader(stream):
            key = (r["case"],int(r["B_tot"]),r["method"],r["bn_id"],r["burst_cluster_id"])
            assert key not in rows
            rows[key] = tuple(float(r[k]) for k in ("loss","brier","risk_9_1"))
    nrows = len(rows)
    perm = wire["perm"]
    assert np.array_equal(sorted(perm),np.arange(n)) and (perm!=np.arange(n)).all()
    loss = {k:[] for k in ("I0","I1","I2","N1","N2","N3")}

    def verify(case,b,name,pred):
        role = {"N2":"bg","N3":"reverse"}.get(case,"main")
        a,v = np.unpackbits(wire["mask_"+role],axis=-1).astype(bool)
        gold = (wire["score_"+role],a,v)
        if case=="N1":
            gold = tuple(t[perm] for t in gold)
        actual,curve = grade(pred,gold)
        check(actual,[rows.pop((case,b,name,*e)) for e in entities])
        key = ("Diag_FreeExactMarginals" if not b else str(b)) if case=="I0" else case
        z = s["metrics"][key][name]
        check([*actual.mean(0),np.median(actual[:,0]),np.std(actual[:,0],ddof=1)],
              [z[k] for k in ("mean","brier","risk_9_1","median","std")])
        check(curve,[[a["coverage"],a["risk"]] for a in z["selective"]])
        if b==96:
            loss[case].append(actual[:,0])
        if b and case=="I0":
            for p in (0,.1,.2,.3,.5):
                for k in ("mean","brier","risk_9_1"):
                    check(z["erasure"][str(p)][k],z[k]+p*(s["metrics"][key][NAMES[0]][k]-z[k]))

    frames = flips = 0
    for b in BUDGETS:
        raw = wire["wire_"+str(b)]
        cases = ("I0","I1","I2","N2","N3") if b==96 else ("I0",)
        assert raw.shape==(n,len(NAMES),len(cases),b)
        if b==96:
            assert np.array_equal(raw[:,:8,0],raw[:,:8,2])
            assert np.array_equal(raw[:,:4,0],raw[:,:4,1])
        for i,name in enumerate(NAMES):
            for ci,case in enumerate(cases):
                out = []
                for j,line in enumerate(raw[:,i,ci]):
                    p = line.tobytes()
                    frame(p,j,i,b,s["ledger"])
                    frames += 1
                    out.append(decode_both(p,f))
                    if b==96 and ci==0:
                        for pos in range(j%96,768,96):
                            bad = bytearray(p)
                            bad[pos//8] ^= 1<<(pos%8)
                            try:
                                decode_and_predict(bytes(bad),f)
                            except CRCError:
                                flips += 1
                            else:
                                raise AssertionError("CRC")
                pred = np.stack(out,axis=1)
                verify(case,b,name,pred)
                if case=="I0" and b==96:
                    original = pred
                    verify("N1",b,name,pred)
                if case=="I2" and i<=7:
                    assert np.array_equal(original,pred)
                if i==3:
                    key = str(b) if case=="I0" else case
                    check(np.mean(raw[:,i,ci,22]==0),s["metrics"][key][name]["fallback_rate"])
        print("replayed",b,flush=True)
    for i,name in enumerate(DIAGS):
        out = [decode_diag(48+i,x.tobytes(),f) for x in wire["diag_"+str(i)]]
        verify("I0",0,name,np.stack(out,axis=1))
    assert not rows and flips>=20000
    check_tests(s,f,loss)
    orbit = s["controls"]["I2"]
    check(wire["orbit"][:,2].mean(),orbit["mean_photon_displacement"])
    check(wire["orbit"][:,0].sum()/orbit["scanned"],orbit["movable_fraction"])
    print(f"PASS frames={frames} rows={nrows} CRC_rejections={flips} max_abs_error={worst:.3g}")


if __name__=="__main__":
    main()
