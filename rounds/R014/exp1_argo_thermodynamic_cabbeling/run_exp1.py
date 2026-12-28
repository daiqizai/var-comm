"""One locked evaluation, followed by replayable analysis from local receipts."""
import argparse
import json
import pickle
import numpy as np

if __package__:
    from . import codec as c
    from . import eos80 as e
    from . import profiles as p
    from .diagnostics import physical
    from .freeze import frozen,freeze,save
else:
    import codec as c
    import eos80 as e
    import profiles as p
    from diagnostics import physical
    from freeze import frozen,freeze,save

def entity(i,y,cov,f):
    packets=[c.encode(y,m,b,i,f) for b in (32,64) for m in range(12)]
    hats=np.stack([c.decode(pkt,f) for pkt in packets]).reshape(2,12,200)
    pairs,states=c.channel_entity(y,i,f,packets[-1][8:10])
    controls=[c.frame(254,0,i,9,bytes([k])) for k in range(3)]
    for k,pkt in enumerate(controls):
        q=c.decode(pkt,f)
        assert q==c.Q[k]
        choice=f["channel"][128][c.Q.index(q)]
        assert 9+sum(map(len,pairs[2*choice:2*choice+2]))==137
    return dict(packets=packets+pairs+controls,hats=hats,states=states,
                physics=physical(i,y,cov,hats,f))

def run(smoke):
    f,receipt=frozen()
    if smoke:
        records=p.manifest()["dev_train"]
        for i in [0,23,57]:
            y,cov=e.interpolate(p.raw_profile(records[i]),True)
            result=entity(i,y,cov,f)
            print(i,len(result["packets"]),{k:result["physics"][k] for k in ("fd","drift","rank","I1_drift")},flush=True)
        return
    target=p.CACHE/"evaluation.pkl"
    if target.exists():
        raise FileExistsError("locked evaluation already recorded, use analysis_exp1.py")
    y,cov=p.load("dev_eval")
    assert p.reads==[r["rel_nc_file"] for r in p.manifest()["dev_eval"]]
    drift=abs(y-e.inverse(e.coordinates(y,f["ref"]),f["ref"])).max()
    assert drift<1e-12
    results=[]
    for i,(v,a) in enumerate(zip(y,cov)):
        results.append(entity(i,v,a,f))
        if (i+1)%25==0:
            print("evaluated",i+1,flush=True)
    blob=pickle.dumps(dict(y=y,results=results),protocol=5)
    save(p.CACHE/"receipt.json",dict(sha256=p.sha(blob),model_sha256=receipt["model_sha256"],
           eval_roundtrip=drift,eval_reads=len(p.reads),open_manifest=p.DIGEST))
    target.write_bytes(blob)

def replay():
    f,training=frozen()
    receipt=json.loads((p.CACHE/"receipt.json").read_text())
    assert receipt["model_sha256"]==training["model_sha256"]
    data=(p.CACHE/"evaluation.pkl").read_bytes()
    assert p.sha(data)==receipt["sha256"]
    return f,training,receipt,pickle.loads(data)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    if not (p.CACHE/"frozen.pkl").exists():
        freeze()
        p.reads.clear()
    run(args.smoke)
    if not args.smoke:
        if __package__:
            from .analysis_exp1 import report
        else:
            from analysis_exp1 import report
        report()
