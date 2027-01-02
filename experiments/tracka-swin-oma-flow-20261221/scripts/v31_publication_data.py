"""Shared, read-only view of the pinned V3.1, V3.2, and V3.3 multi-seed releases."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
CACHE = ROOT / "cache/step3"
JSON = ROOT / "results/results_v3_multiseed_complete.json"
MD = ROOT / "results/v3_multiseed_tables.md"
JSON32 = ROOT / "results/results_v32_round2_complete.json"
MD32 = ROOT / "results/v32_round2_tables.md"
JSON33 = ROOT / "results/results_v33_tccn_complete.json"
MD33 = ROOT / "results/v33_tccn_tables.md"
JSON_OFF = ROOT / "results/official_awgn_sweep.json"

PIN = {
    JSON: "14a4b15498c065ffe2f5e53af2c86a5360157a99ebb0bf2803edfb7819e91c55",
    MD: "b7875bb26929ffe62393c1e1e069ab59c7bc79326dd76d95eb61e8f1dabaad74",
    JSON32: "d69b1a4d1680c1dad9c339bf223b9c79fb3f6bef74417a5f6f56e28d960f2ec8",
    MD32: "a8a7333a2971778cdeaa5886bff95c94b18f84655bc5352b31d3a2d011bba6a1",
    JSON33: "a95f9b0dc27a86a2eac713dcc56cb145cd36baab7e46d49cfcc49ea3c2464745",
    MD33: "61eaf17296a1abcebc75afb0a153f3d871d8c8dcd9ac42f3c75e822b0227f6a5",
    JSON_OFF: "05cf77760d37068d82f7eeefa62562bb961aa8e0b5cb0ca27bd8c0d45a7b313d",
}
for path, digest in PIN.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Pinned benchmark digest mismatch: {path.name}")

D = json.loads(JSON.read_text())
D32 = json.loads(JSON32.read_text())
D33 = json.loads(JSON33.read_text())
D_OFF = json.loads(JSON_OFF.read_text())
K, E, CO = D["channel_draws"]
C = list(D["conditions"])
W, Z, H, R, G, P, NC, GD, HD = D["methods"]
L, B, O, KN = "LMMSE", "BPG_EVM_clip12", "Dynamic112", "ZC_Bussgang"
LAT = D["latency"]["lengths"]
CAL = D["training"]["calibration"]


def check_protocol():
    assert D["status"] == "COMPLETE" and D32["status"] == "COMPLETE"
    assert D33["status"] == "COMPLETE" and D_OFF["status"] == "COMPLETE"
    assert D32["v31_release_sha256"] == PIN[JSON] and D_OFF["v31_release_sha256"] == PIN[JSON]
    assert D33["v31_release_sha256"] == PIN[JSON] and D33["v32_release_sha256"] == PIN[JSON32]
    assert D32["new_checkpoints"] == 36 and D33["new_checkpoints"] == 6
    assert (K, E, CO) == ("Kodak24", "ImageNet_Ext200", "COCO2017_Val200")
    assert (W, Z, H, R, G, P, NC, GD, HD) == (
        "Chu-WLDA",
        "ZC-WLDA",
        "Chu-ICL",
        "RawZC-ICL",
        "RawGauss-ICL",
        "Context",
        "NoContext",
        "Gauss-DR",
        "ChuICL-DR",
    )
    assert C == ["C1", "C2", "C3", "C4", "C5"]
    assert [D["conditions"][c][1] for c in C] == [10, 12, 8, 10, 4]
    assert D["conditions"]["C2"][2] == 1
    assert len(D["training"]["seeds"]) == 3


check_protocol()


def row(c, tag, metric=0, ds=K):
    if ds == K and metric == 0 and tag == O and c in D_OFF["Official_Unpiloted_0pct"] and c != "C1":
        if c == "AWGN10":
            return D["core"][K]["C1"][O][0]
        return D_OFF["Official_Unpiloted_0pct"][c]
    c = D["reuse"].get(c, c)
    if c in C and tag in D["core"][ds][c]:
        return D["core"][ds][c][tag][metric]
    if c in C and tag in D32["core_v32"][ds][c]:
        return D32["core_v32"][ds][c][tag][metric]
    if c in C and tag in D33["expA_core_unscrambled_icl"][ds][c]["arms"]:
        return D33["expA_core_unscrambled_icl"][ds][c]["arms"][tag]["metrics"][metric]
    assert ds == K and metric == 0
    return D["sweeps"][c][tag]


def pair(c, tag, metric=0, lead=W, ds=K):
    return D["paired"][ds][c][lead + " − " + tag][metric]


def latency(n, tag, mode="graph"):
    key = D["methods"].get(tag, tag) + ("_script" if tag == W else "")
    return LAT[str(n)][key]["equalizer_" + mode + "_ms"]


def accuracy():
    return 100 * sum(s["frame_accuracy"] for s in D["fisher"]) / len(D["fisher"])


def constellation():
    q = [-math.log1p(-(m + 0.5) / 4) for m in range(3)]
    cap = D["theory"]["powers"]["CO4"][-1]
    u = [x * (4 - cap) / sum(q) for x in q] + [cap]
    assert all(abs(x - y) < 5e-7 for x, y in zip(u, D["theory"]["powers"]["CO4"]))
    a, b, c = u[0] + u[1], u[2], u[3]
    alpha = math.acos((a * a + b * b - c * c) / (2 * a * b))
    beta = math.acos((a * a + c * c - b * b) / (2 * a * c))
    angles = [0, math.pi, (math.pi - alpha) / 2, (math.pi + beta) / 2]
    z = [math.sqrt(v) * complex(math.cos(t), math.sin(t)) for v, t in zip(u, angles)]
    assert abs(sum(x * x for x in z)) < 1e-12
    return z


def gate_rates(saturated: bool = False):
    """Return (max proper-channel rate, min I/Q-channel rate) across 3 datasets; index 1 = g>0 active, index 2 = g>=0.999 saturated."""
    idx = 2 if saturated else 1
    rates = [[D["gates"][ds][c][idx][0] for c in C] for ds in (K, E, CO)]
    if saturated:
        assert all(r == [0, 0, 0, 1, 0] for r in rates)
    return max(x for r in rates for i, x in enumerate(r) if i != 3), min(r[3] for r in rates)
