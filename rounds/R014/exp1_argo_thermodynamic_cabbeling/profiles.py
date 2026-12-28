"""Pin the open manifest before constructing any individual profile path."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from scipy.io import netcdf_file
import numpy as np

if __package__:
    from . import eos80 as e
else:
    import eos80 as e

HERE=Path(__file__).resolve().parent
STATE=Path(os.environ.get("SEMCOM_LOCAL_STATE_DIR",str(HERE.parents[2].parent/"_semcom_local_state")))
RAW=STATE/"datasets"/"DS046_Argo_GDAC"/"raw"
CACHE=STATE/"tmp"/"R014_EXP1"
OUT=HERE/"results"
OPEN=STATE/"splits"/"R014_exp1_dev_splits.json"
CERT=json.loads((HERE.parent/"splits_exp1_cert.json").read_text())
DIGEST="19d8cd382608ac60f078d15cae04c39501e790e30b1776309ba9eb017e0a667b"
SEED=2026122814
allowed=set()
reads=[]

def firewall(event,args):
    if event!="open" or isinstance(args[0],int):
        return
    name=os.fsdecode(args[0])
    if "SEALED" in name or name.endswith(".nc"):
        if name not in allowed or args[1]!="r":
            raise PermissionError("outside authorized pool")
        reads.append(Path(name).name)

sys.addaudithook(firewall)
def sha(data):
    return hashlib.sha256(data).hexdigest()

def manifest():
    data=OPEN.read_bytes()
    if sha(data)!=DIGEST:
        raise ValueError("open manifest changed")
    pools=json.loads(data)["splits"]
    assert tuple(pools)==("dev_train","dev_cal","dev_eval")
    for key,group in pools.items():
        assert len(group)==CERT["split_counts"][key]
        assert sha(",".join(r["wmo_id"] for r in group).encode())==CERT["dev_split_wmo_sha256_digests"][key]
    for attr in ["wmo_id","sha256","rel_nc_file"]:
        assert len({r[attr] for group in pools.values() for r in group})==463
    return pools

def raw_profile(rec):
    name=rec["rel_nc_file"]
    assert name==f"D{rec['wmo_id']}_{rec['cycle']:03d}.nc"
    path=RAW/name
    if path.is_symlink():
        raise ValueError("unexpected link")
    allowed.add(str(path))
    try:
        data=path.read_bytes()
    finally:
        allowed.clear()
    assert sha(data)==rec["sha256"]
    with netcdf_file(io.BytesIO(data),mmap=False) as nc:
        def read(k):
            return nc.variables[k].data[0].copy()
        assert read("DATA_MODE")==b"D"
        assert b"".join(read("PLATFORM_NUMBER")).decode().strip()==rec["wmo_id"]
        keys=["PRES_ADJUSTED","PSAL_ADJUSTED","TEMP_ADJUSTED"]
        x=np.array([read(k) for k in keys+[k+"_ERROR" for k in keys[1:]]],float)
        q=np.array([read(k+"_QC") for k in keys])
    valid=(np.isfinite(x)&(x<9000)).all(0)&((x[3:]>0)&(x[3:]<1)).all(0)&np.isin(q,[b"1",b"2"]).all(0)
    assert (q[:,valid]==b"1").all(0).mean()>=.9
    x=x[:,valid]
    p,k=np.unique(x[0],return_index=True)
    assert len(p)>=80 and p[0]<=10 and p[-1]>=1000
    assert np.diff(p[p.searchsorted(10,side="right")-1:p.searchsorted(1000)+1]).max()<=25
    return x[:,k]

def load(pool):
    if pool=="dev_eval" and not (CACHE/"frozen.pkl").is_file():
        raise RuntimeError("freeze required")
    records=manifest()[pool]
    values=[e.interpolate(raw_profile(rec),pool=="dev_eval") for rec in records]
    if pool=="dev_eval":
        return tuple(map(np.stack,zip(*values)))
    return np.stack(values)
