"""Verify event denominators, gates, scientific/output identities and process receipts."""
import csv
import hashlib
import json
import os
from pathlib import Path
import stat
from PIL import Image

HERE=Path(__file__).resolve().parent
OUT=HERE/"access"
JOB=Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-tmp/liulu/liulu-var-comm/inband_followup_20261129_v1/job_access")
OLD=Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/analysis/var_comm_inband_image_frontiers_20261128/activity")
METHODS=("force_one","allow_empty","calibrated_F")


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open() as f:return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(r):
    return (r["condition"],int(r["draw"]),int(r["group"]),int(r["mask"]))


def main():
    reg=read(JOB/"registration.json");proc=read(JOB/"process.json");wait=read(JOB/"wait.json")
    assert wait["actual_wait"]==0 and wait["wall_seconds"]<reg["max_seconds"]
    pin=Path(f"/proc/{proc['child']}/stat")
    assert not pin.exists() or pin.read_text().split()[21]!=proc["start_ticks"]
    assert all(sha(HERE/n)==h for n,h in reg["hashes"].items())
    assert sha(OUT/"frame_decisions.csv")==sha(OLD/"mask_decisions.csv")
    by={key(r):r for r in table(OUT/"frame_decisions.csv")}
    active=table(OUT/"active_events.csv")
    got={(key(r),int(r["user"])) for r in active}
    assert len(by)==8000 and len(got)==len(active)==16000
    assert got=={(k,u) for k in by for u in range(4) if k[-1]&(1<<u)}
    for r in active:
        b=1<<int(r["user"]);assert all(int(r[m])==int(bool(int(by[key(r)][m])&b)) for m in METHODS)
    orphan=table(OUT/"false_outputs.csv");or_keys={(key(r),int(r["user"])) for r in orphan}
    assert len(orphan)==len(or_keys)
    assert or_keys=={(k,u) for k,frame in by.items() for u in range(4)
                     if not k[-1]&(1<<u) and any(int(frame[m])&(1<<u) for m in METHODS)}
    for r in orphan:
        assert all(int(r[m])==int(bool(int(by[key(r)][m])&(1<<int(r["user"])))) for m in METHODS)
    for r in table(OUT/"examples_manifest.csv"):
        f=OUT/r["path"]
        with Image.open(f) as im:
            assert im.mode=="RGB" and im.size==(256,256)
            if r["status"]=="missed":assert im.getextrema()==((128,128),)*3
    with Image.open(OUT/"weakest_examples.png") as im:
        assert im.size==(1112,1756)
    quals=table(OUT/"qualification.csv")
    assert len(quals)==64 and max(float(r["max_abs"]) for r in quals)<2.e-5
    files={}
    for p in sorted(OUT.rglob("*")):
        s=p.lstat()
        assert not p.is_symlink()
        if p.is_dir(): continue
        assert stat.S_ISREG(s.st_mode) and s.st_nlink==1
        files[str(p.relative_to(OUT))]={"bytes":s.st_size,"sha256":sha(p)}
    record={"owner":proc,"actual_exit":wait,"registration":reg,"sha256_audit":sha(Path(__file__)),
            "display_script_sha256":sha(HERE/"access_display.py"),"actual_counts":read(OUT/"complete.json"),
            "previous_decisions_csv_exact_byte_match":True,"gray_native":.5,"gray_display_uint8":128,
            "qualification_max_delivered_rgb_abs":max(float(r["max_abs"]) for r in quals),"files":files}
    with (OUT/"ledger.json").open("x") as f:json.dump(record,f,indent=2)


if __name__=="__main__":
    main()
