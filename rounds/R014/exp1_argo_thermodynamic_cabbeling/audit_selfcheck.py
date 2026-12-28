"""Engineering replay from serialized frames. Does not reconstruct the pools."""
import argparse
import csv
import gzip
import inspect
import json
import struct
import numpy as np

if __package__:
    from . import codec as c
    from . import eos80 as e
    from . import profiles as p
    from .diagnostics import isopycnal
    from .run_exp1 import replay
    from .freeze import save
    from . import numerical_checks
else:
    import codec as c
    import eos80 as e
    import profiles as p
    from diagnostics import isopycnal
    from run_exp1 import replay
    from freeze import save
    import numerical_checks

def privacy():
    banned=(b"/mnt"+b"/pfs",b"/roo"+b"t/",b"liu"+b"lu")
    for path in p.HERE.parent.rglob("*"):
        assert path.name!="__pycache__" and path.suffix!=".pyc"
        if path.is_file():
            assert not path.is_symlink()
            buf=path.read_bytes()
            if path.suffix==".gz":
                buf=gzip.decompress(buf)
            assert not any(key in buf for key in banned),path.name

def crc_reference(data):
    state=65535
    for byte in data:
        state^=byte<<8
        for _ in range(8):
            state=((state<<1)^(0x1021 if state&32768 else 0))&65535
    return state

def check_frame(pkt,slot,budget,f):
    assert type(pkt)==bytes and len(pkt)==budget
    magic,_,_,entity,size,crc=struct.unpack(">BBBH BH",pkt[:8])
    assert (magic,entity,size)==(164,slot,budget)
    assert crc_reference(pkt[:6]+pkt[8:])==crc
    buf=bytearray(pkt)
    for idx in range(len(pkt)):
        for bit in (1,2,4,8,16,32,64,128):
            buf[idx]^=bit
            try:
                c.decode(bytes(buf),f)
            except ValueError as exc:
                assert str(exc)=="CRC"
            else:
                raise AssertionError("accepted corruption")
            buf[idx]^=bit
    return len(pkt)*8

def rescore(y,hat):
    s,t=e.split(hat)
    r=e.sigma(s,t)
    mix=e.sigma((s[...,e.I]+s[...,e.J])/2,(t[...,e.I]+t[...,e.J])/2)-(r[...,e.I]+r[...,e.J])/2
    truth_r,truth_c=e.tasks(y)
    return (((r-truth_r)/.020)**2).mean(-1)/2+(((mix-truth_c)/.002)**2).mean(-1)/2

def audit():
    privacy()
    deriv=numerical_checks.derivatives()
    roundtrips=numerical_checks.coding()
    assert tuple(inspect.signature(c.decode).parameters)==("pkt_bytes","frozen_model")
    assert crc_reference(b"123456789")==0x29b1
    f,training,receipt,data=replay()
    records=p.manifest()["dev_eval"]
    assert len(data["results"])==receipt["eval_reads"]==len(records)
    assert training["reads"]==286
    assert max(training["W_relative_fd"]) < 1e-7
    assert max(training["train_roundtrip"],receipt["eval_roundtrip"]) < 1e-12
    assert receipt["open_manifest"]==training["manifest_sha256"]==p.DIGEST
    assert abs(e.rho(35,25)-1023.34306)<1e-5
    assert abs(e.theta(40,40,10000)-36.89073)<5e-5
    sizes=[32]*12+[64]*12+[64]*40+[68,69]*20+[9]*3
    flips=0
    drift=diff=pair_diff=0.
    rows=[]
    for i,(y,result) in enumerate(zip(data["y"],data["results"],strict=True)):
        packets=result["packets"]
        for pkt,budget in zip(packets,sizes,strict=True):
            flips+=check_frame(pkt,i,budget,f)
        assert [c.decode(pk,f) for pk in packets[-3:]]==list(c.Q)
        hats=np.stack([c.decode(pk,f) for pk in packets[:24]]).reshape(2,12,200)
        assert np.array_equal(hats,result["hats"])
        # Re-address each frame and recompute its CRC to detect any slot lookup.
        for pkt in packets[:24]:
            m,flag,_,b,body=c.parse(pkt)
            alt=c.frame(m,flag,65535,b,body)
            assert np.array_equal(c.decode(alt,f),hats[int(b==64),m])
        main=rescore(y,hats)
        rows.append(main)
        diff=max(diff,abs(main-e.loss(y,result["hats"])).max())
        drift=max(drift,isopycnal(y,f)[0])
        coords=[]
        for j in range(24,104,2):
            a,b=packets[j:j+2]
            if a[2] == 2:
                assert a[8:]==b[8:len(a)]
            coords.extend(c.pair_coordinates(ps,f) for ps in [(a,),(b,),(b,a)])
        pair=rescore(y,e.inverse(np.stack(coords),f["ref"])).reshape(2,20,3)
        pair_diff=max(pair_diff,abs(pair-result["states"][:,:,1:]).max())
        assert np.allclose(result["states"][:,:,0],rescore(y,c.decode_pair((),f)),atol=1e-12,rtol=0)
        if i%30==0:
            print("replayed",i+1,flush=True)
    assert diff<1e-12 and drift<1e-11 and pair_diff<1e-12 and not p.reads
    return dict(derivative_tests=deriv,packing_roundtrips=roundtrips,frames=len(records)*len(sizes),bits_flipped=flips,rejected=flips,
                rejection_fraction=1.,fixed_length=True,max_delta=diff,pair_max_delta=pair_diff,
                I1_max_drift=drift,privacy_scan="PASS",replay_nc_opens=len(p.reads),
                model_sha256=receipt["model_sha256"],evaluation_sha256=receipt["sha256"],
                replay_mean=np.mean(rows,0))

def compare_summary(a):
    path=p.OUT/"dev_summary.json"
    summary=json.loads(path.read_text())
    mean=[[summary["methods"][str(b)][name]["L"] for name in c.NAMES] for b in (32,64)]
    assert abs(np.array(mean)-a["replay_mean"]).max()<1e-12
    assert summary["unlock_holdout"] is False
    assert summary["evaluation"]["sha256"]==a["evaluation_sha256"]
    assert list(summary["gates"])==[f"K{i:02d}" for i in range(1,17)]
    assert summary["N4"]["bits_flipped"]==a["bits_flipped"]
    file=p.OUT/"per_entity_dev_eval.csv.gz"
    assert file.stat().st_size<500000
    with gzip.open(file,"rt") as fp:
        rows=list(csv.DictReader(fp))
    assert [r["wmo_id"] for r in rows]==[r["wmo_id"] for r in p.manifest()["dev_eval"]]
    for j,b in enumerate((32,64)):
        for m in range(12):
            assert abs(np.mean([float(r[f"L_{b}_{m}"]) for r in rows])-a["replay_mean"][j][m])<1e-12

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--read-only",action="store_true")
    args=parser.parse_args()
    a=audit()
    if args.read_only or (p.OUT/"dev_summary.json").exists():
        compare_summary(a)
    if not args.read_only:
        save(p.CACHE/"audit.json",a)
    print(a)
