"""Training and selection only. Evaluation loads the resulting frozen dictionary."""
import pickle
import json
import numpy as np

if __package__:
    from . import codec as c
    from . import eos80 as e
    from . import profiles as p
else:
    import codec as c
    import eos80 as e
    import profiles as p

def native(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    return x.item()

def save(path,data):
    path.write_text(json.dumps(data,indent=2,default=native,allow_nan=False)+"\n")

def freeze():
    p.CACHE.mkdir(exist_ok=True)
    if (p.CACHE/"evaluation.pkl").exists():
        raise FileExistsError("refusing to replace the evaluated dictionary")
    train=p.load("dev_train")
    f=c.fit(train)
    err=np.abs(train-e.inverse(e.coordinates(train,f["ref"]),f["ref"])).max()
    checks=[e.check_information(train[i],f["ref"]) for i in np.random.default_rng(p.SEED).choice(len(train),4,replace=False)]
    assert err<1e-12 and max(checks)<1e-7
    cal=p.load("dev_cal")
    search={}
    for b in (32,64):
        search[b]=c.calibrate(cal,f,b)
        print("calibration",b,f["settings"][b],flush=True)
    channel=c.freeze_channel(cal,f)
    data=pickle.dumps(f,protocol=5)
    receipt=dict(model_sha256=p.sha(data),manifest_sha256=p.DIGEST,train_roundtrip=err,
                 W_relative_fd=checks,reference=f["ref"],search=search,settings=f["settings"],
                 channel_cal_states=channel,channel_choices=f["channel"],reads=len(p.reads))
    save(p.CACHE/"freeze.json",receipt)
    (p.CACHE/"frozen.pkl").write_bytes(data)
    print("frozen",f["channel"],flush=True)

def frozen():
    receipt=json.loads((p.CACHE/"freeze.json").read_text())
    data=(p.CACHE/"frozen.pkl").read_bytes()
    assert p.sha(data)==receipt["model_sha256"]
    return pickle.loads(data),receipt

if __name__=="__main__":
    freeze()
