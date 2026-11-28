"""Prepare the reference side of the paired ShiftRx comparison from verified existing events."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(parent, out):
    ledger = json.loads((parent/"ledger.json").read_text())
    for name in ("common500_events.csv","common500.json","test_banks.json","freeze.json"):
        f = parent/"frontend"/name
        assert sha(f)==ledger["files"]["frontend/"+name]["sha256"]
    src = json.loads((parent/"frontend/common500.json").read_text())
    assert len(set(src["ids"]))==len(set(src["pixels"]))==500
    source_file=parent/"frontend/common500_events.csv"
    with source_file.open(newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["arm"]=="spread_raw"]
    keys={(int(r["source"]),int(r["snr"]),int(r["draw"])) for r in rows}
    assert len(rows)==len(keys)==2000
    assert keys=={(i,s,d) for i in range(500) for s in (4,10) for d in (281101,281102)}
    output=[]
    for r in rows:
        i=int(r["source"])
        assert abs(float(r["energy"])-1.)<4e-5 and all(math.isfinite(float(r[m])) for m in ("psnr","dists"))
        output.append({"source_id":src["ids"][i],"pixel_sha256":src["pixels"][i],
                       **{k:r[k] for k in ("source","snr","draw","energy","psnr","dists")}})
    out.mkdir(parents=True,exist_ok=False)
    with (out/"reference_events.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=output[0]);w.writeheader();w.writerows(output)
    design={"reference_parent":"fc38a19812f37e62dec89c161248801492dca62f","reference_source_sha256":sha(source_file),
        "frame_complex_coordinates":12288,"channel_blocks":32,"coordinates_per_block":384,
        "channel":"SISO correlated block fading, correlation 0.85, receiver-coordinate proper complex Gaussian noise",
        "power":"Mean complex energy 1 across 12,288 channel inputs per frame, including all auxiliary signals",
        "paired_banks":json.loads((parent/"frontend/test_banks.json").read_text()),"noise_variance":{"4":10**(-.4),"10":.1},
        "receiver":"received samples and preconfigured public parameters; log any CSI or adaptation examples separately",
        "external_mapping":"document native OFDM grid, timing, resource overhead (including any CP/guard), pilot power, user count and validation-only adaptation before treating outcomes as matched",
        "reference_rows_reused":len(rows),"external_rows_run":0,"source_level_reference_means":{
            str(s):{m:sum(float(r[m]) for r in rows if int(r["snr"])==s)/1000 for m in ("psnr","dists")} for s in (4,10)},
        "external_target":"Superimposed Pilot-Based Adaptive Semantic Communications for Wireless Image Transmission, DOI 10.1109/TWC.2026.3694102"}
    (out/"comparison_design.json").write_text(json.dumps(design,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parent",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();main(a.parent,a.out)
