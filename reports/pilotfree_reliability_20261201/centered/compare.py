"""Matched original/centered waveform contrasts with the registered image bank."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE/"result"
MAIN = HERE.parent/"result"
ARMS = ("blind","oracle","center_blind","center_oracle")
METRICS = ("psnr","dists")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_events(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows=list(csv.DictReader(f))
    result={}
    for r in rows:
        if r["arm"] not in ARMS:
            continue
        key=(int(r["snr_db"]),r["source_id"],int(r["repeat"]),r["arm"])
        assert key not in result
        result[key]=np.array([float(r[m]) for m in METRICS])
        assert np.isfinite(result[key]).all()
    return result


def write_rows(path,rows):
    with path.open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run():
    old=read_events(MAIN/"events.csv")
    new=read_events(RES/"center_events.csv")
    assert old.keys().isdisjoint(new) and len(old)==len(new)==4000
    old.update(new)
    ids=sorted(json.loads((RES/"common500.json").read_text())["ids"])
    assert len(ids)==len(set(ids))==500
    design=json.loads((HERE.parent/"analysis_design.json").read_text())["source_bootstrap"]
    rng=np.random.Generator(np.random.PCG64(design["seed"]))
    bank=rng.integers(0,500,(design["replicates"],500),dtype=np.int32)
    bank_hash=hashlib.sha256(bank.astype("<i4").tobytes()).hexdigest()
    order_hash=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    receipt=json.loads((HERE.parent/"analysis"/"analysis_receipt.json").read_text())
    assert receipt["source_order_sha256"]==order_hash and receipt["bootstrap_indices_le_i32_sha256"]==bank_hash
    means,pairs=[],[]
    for snr in (4,10):
        vectors={arm:np.array([(old[(snr,s,0,arm)]+old[(snr,s,1,arm)])/2 for s in ids]) for arm in ARMS}
        contrasts={"original_oracle_minus_blind":vectors["oracle"]-vectors["blind"],
            "centered_oracle_minus_blind":vectors["center_oracle"]-vectors["center_blind"],
            "original_minus_centered_blind":vectors["blind"]-vectors["center_blind"],
            "original_minus_centered_oracle":vectors["oracle"]-vectors["center_oracle"]}
        contrasts["centered_minus_original_oracle_increment"]=contrasts["centered_oracle_minus_blind"]-contrasts["original_oracle_minus_blind"]
        for name,vals in list(vectors.items())+list(contrasts.items()):
            is_mean=name in vectors
            for j,m in enumerate(METRICS):
                v=vals[:,j]
                ci=np.quantile(v[bank].mean(1),[.025,.975],method="linear")
                (means if is_mean else pairs).append(dict(snr_db=snr,metric=m,quantity=name,estimate=v.mean(),
                                        lower95=ci[0],upper95=ci[1],n_sources=len(v),repeats=2))
    out=HERE/"analysis"
    out.mkdir(exist_ok=True)
    write_rows(out/"means.csv",means)
    write_rows(out/"paired_contrasts.csv",pairs)
    with (out/"receipt.json").open("x",encoding="utf-8") as f:
        json.dump(dict(source_order_sha256=order_hash,bank_sha256=bank_hash,n_sources=500,replicates=len(bank),
                 main_events_sha256=digest(MAIN/"events.csv"),center_events_sha256=digest(RES/"center_events.csv"),
                 contrasts_sha256=digest(out/"paired_contrasts.csv"),arm_means_sha256=digest(out/"means.csv")),f,indent=2)


if __name__=="__main__":
    run()
