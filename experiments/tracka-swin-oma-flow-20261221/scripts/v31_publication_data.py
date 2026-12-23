"""Shared, read-only view of the reviewed Step 2 release. No fallback to prior runs."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT/"figures"
CACHE = ROOT/"cache/step3"
JSON = ROOT/"results/results_v3_multiseed_complete.json"
MD = ROOT/"results/v3_multiseed_tables.md"
PIN = {
    JSON: "14a4b15498c065ffe2f5e53af2c86a5360157a99ebb0bf2803edfb7819e91c55",
    MD: "b7875bb26929ffe62393c1e1e069ab59c7bc79326dd76d95eb61e8f1dabaad74",
}
for path, digest in PIN.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Review changed benchmark before rebuilding the manuscript: {path.name}")
D = json.loads(JSON.read_text())
K, E, CO = D["channel_draws"]
C = list(D["conditions"])
W, Z, H, R, G, P, NC, GD, HD = D["methods"]
L, B, O, KN = "LMMSE", "BPG_EVM_clip12", "Dynamic112", "ZC_Bussgang"
LAT = D["latency"]["lengths"]
CAL = D["training"]["calibration"]


def check_protocol():
    """Reject mismatches between the protocol text, legends and the release schema."""
    assert D["status"] == "COMPLETE"
    assert (K,E,CO) == ("Kodak24","ImageNet_Ext200","COCO2017_Val200")
    assert (W,Z,H,R,G,P,NC,GD,HD) == ("Chu-WLDA","ZC-WLDA","Chu-ICL","RawZC-ICL",
                                      "RawGauss-ICL","Context","NoContext","Gauss-DR","ChuICL-DR")
    assert C == ["C1","C2","C3","C4","C5"]
    assert [D["conditions"][c][1] for c in C] == [10,12,8,10,4]
    assert D["conditions"]["C2"][2] == 1
    assert D["reuse"]["stale13"] == "C5"
    assert len(D["training"]["seeds"]) == 3
    assert (D["latency"]["warmup"], D["latency"]["repeats"]) == (10,40)
    assert "95%, average draws and seeds within image, BCa 9999 replicates RNG 20261223" in D["schema"]["inference"]
    for c in ("C2", "C4"):
        assert sorted(map(float, D["alpha"][c])) == [0, .25, .5, .75, 1]
    for lead, count in ((W,105), (P,60)):
        keys = (k for ds in D["channel_draws"] for c in C for k in D["paired"][ds][c])
        assert sum(key.startswith(lead + " − ") for key in keys) == count


check_protocol()


def row(c, tag, metric=0, ds=K):
    c = D["reuse"].get(c, c)
    if c in C and tag in D["core"][ds][c]:
        return D["core"][ds][c][tag][metric]
    assert ds == K and metric == 0
    return D["sweeps"][c][tag]


def pair(c, tag, metric=0, lead=W, ds=K):
    return D["paired"][ds][c][lead+" − "+tag][metric]


def latency(n, tag, mode="graph"):
    key = D["methods"].get(tag, tag) + ("_script" if tag == W else "")
    return LAT[str(n)][key]["equalizer_"+mode+"_ms"]


def accuracy():
    return 100*sum(s["frame_accuracy"] for s in D["fisher"])/len(D["fisher"])


def constellation():
    # Recreate the exact proportional projection before seven-digit serialization.
    q = [-math.log1p(-(m+.5)/4) for m in range(3)]
    cap = D["theory"]["powers"]["CO4"][-1]
    u = [x*(4-cap)/sum(q) for x in q]+[cap]
    assert all(abs(x-y) < 5e-7 for x,y in zip(u, D["theory"]["powers"]["CO4"]))
    a,b,c = u[0]+u[1],u[2],u[3]
    alpha = math.acos((a*a+b*b-c*c)/(2*a*b))
    beta = math.acos((a*a+c*c-b*b)/(2*a*c))
    angles = [0, math.pi, (math.pi-alpha)/2, (math.pi+beta)/2]
    z = [math.sqrt(v)*complex(math.cos(t), math.sin(t)) for v,t in zip(u,angles)]
    assert abs(sum(x*x for x in z)) < 1e-12
    return z


def gate_rates():
    rates = [[D["gates"][ds][c][2][0] for c in C] for ds in (K,E,CO)]
    assert all(r == [0,0,0,1,0] for r in rates)
    return max(x for r in rates for i,x in enumerate(r) if i != 3), min(r[3] for r in rates)
