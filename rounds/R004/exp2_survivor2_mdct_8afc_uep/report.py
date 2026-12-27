"""Pair-cluster percentile estimates and a fail-closed dev decision."""

import numpy as np
from frontier import evaluate
from metrics import SEED, DBS, DEPTHS
from mdct_codecs import MODES


def vectors(rows, stage):
    cells = {}
    for i, r in enumerate(rows):
        for t in r[stage]:
            key = (t.get("condition", "natural"), t["db"])
            for codec, m in t["metrics"].items():
                for field, v in m.items():
                    if field != "scores":
                        cells.setdefault((*key, codec, field), np.zeros(len(rows)))[i] += v / 2
    return cells


def summarize(rows, digest):
    n = len(rows)
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))

    def ci(x):
        return dict(
            mean=float(x.mean()), ci95=np.percentile(x[draws].mean(axis=1), [2.5, 97.5]).tolist()
        )

    one, two = (vectors(rows, s) for s in ("b1", "b2"))

    def get(c, k, field="D", cond="natural", db=-18):
        d = two if field in ("Acc8", "R_w") else one
        return d[cond, db, f"{c}_{k}", field]

    def grid(values):
        result = {}
        for (cond, db, name, key), x in values.items():
            result.setdefault(cond, {}).setdefault(str(db), {}).setdefault(name, {})[key] = float(
                x.mean()
            )
        return result

    a, b = grid(one), grid(two)["natural"]
    admission = {}
    for name, m in a["natural"]["-18"].items():
        admission[name] = (
            m["G_strong"] >= 0.70
            and m["corr_strong"] >= 0.70
            and abs(m["rms_bias_db"]) <= 1
            and m["corr_4_8kHz"] > 0.30
        )
    eligible = [c for c in MODES if all(admission[f"{c}_{k}"] for k in DEPTHS)]
    neural = "EnCodec"

    def interaction(c, f="D", cond="natural"):
        return get(c, 2, f, cond) - get(c, 8, f, cond)

    best = max(eligible or MODES, key=lambda c: interaction(c).mean())
    stats = {}
    losses = {}
    for c in (neural, *MODES, "R003_NarrowDCT"):
        for f in ("D", "S", "D_env"):
            stats[f"I_{f}_{c}"] = ci(interaction(c, f))
        losses[c] = interaction(c) - (interaction(c, cond="171") + interaction(c, cond="318")) / 2
        stats["L_" + c] = ci(losses[c])
    for c in MODES:
        for key, f in [("J", "D"), ("J_S", "S"), ("J_env", "D_env")]:
            stats[key + "_" + c] = ci(interaction(neural, f) - interaction(c, f))
        stats["Q_" + c] = ci(losses[neural] - losses[c])
        for f in ("R_w", "Acc8"):
            stats[f + "_interaction_" + c] = ci(interaction(c, f) - interaction(neural, f))
        stats["Acc8_K2_" + c] = ci(get(c, 2, "Acc8") - get(neural, 2, "Acc8"))
    for key in ("J", "J_S", "J_env", "Q", "R_w_interaction", "Acc8_interaction", "Acc8_K2"):
        stats[key] = stats[key + "_" + best]
    auc = {
        name: ci(np.mean([two["natural", db, name, "R_w"] for db in DBS], axis=0))
        for name in b["-18"]
    }
    controls = {
        name: ci(two["natural", -18, name, "R_w"])
        for name in ("raw", "strong", "silence", "mismatch")
    }
    controls["strong_Acc8"] = ci(two["natural", -18, "strong", "Acc8"])
    strong_by_corpus = {}
    for corpus in sorted({r["corpus"] for r in rows}):
        mask = np.array([r["corpus"] == corpus for r in rows])
        acc = two["natural", -18, "strong", "Acc8"][mask]
        strong_by_corpus[corpus] = dict(
            trials=2 * len(acc), hits=int(2 * acc.sum()), accuracy=float(acc.mean())
        )
    lo, hi = controls["strong_Acc8"]["ci95"]
    control_ok = abs(controls["mismatch"]["mean"]) < 0.02 and lo <= 0.125 <= hi
    frontier = evaluate(rows, ci)
    gain = frontier["averages"]["0.5"]
    gates = dict(
        B1_admission=bool(eligible),
        B1_J=stats["J"]["ci95"][0] >= 0.05,
        B1_phase=stats["J_env"]["mean"] > 0,
        B2_recovery=stats["R_w_interaction"]["ci95"][0] >= 0.05,
        B2_retrieval=stats["Acc8_K2"]["ci95"][0] >= 0.05
        or stats["Acc8_interaction"]["ci95"][0] >= 0.05,
        B3_vs_fixed=gain["blind_fixed"]["ci95"][0] > 0,
        B3_vs_shuffle=gain["blind_shuffle"]["ci95"][0] > 0,
    )
    b1 = all(v for k, v in gates.items() if k.startswith("B1"))
    b2 = b1 and control_ok and gates["B2_recovery"] and gates["B2_retrieval"]
    b3 = b2 and gates["B3_vs_fixed"] and gates["B3_vs_shuffle"]
    sizes = {name: [sz for r in rows for sz in r["packets"][name]] for name in rows[0]["packets"]}
    # These are the seven operational checks derived from the supplied task.
    # The external Section 3.5 criteria have not been supplied for certification.
    section_3_5_verified = False
    unlock = (
        n == 28
        and rows[0]["metadata"]["stage"] == "dev"
        and b3
        and all(gates.values())
        and section_3_5_verified
    )
    return dict(
        metadata=rows[0]["metadata"],
        per_pair_sha256=digest,
        n_pairs=n,
        n_speakers=n * 2,
        n_recordings=sum(r["file_count"] for r in rows),
        primary_db=-18,
        bootstrap=dict(seed=SEED, draws=10000, unit="pair", percentiles=[2.5, 97.5]),
        max_abs_pr_error=max([rows[0]["metadata"]["pr_random"]] + [r["pr_error"] for r in rows]),
        max_scramble_error=max(r["scramble_error"] for r in rows),
        packets={k: dict(count=len(v), min=min(v), max=max(v)) for k, v in sizes.items()},
        B1=a,
        admission=admission,
        eligible=eligible,
        TradBest=best if eligible else None,
        diagnostic_comparator=best,
        primary=stats,
        J_equivalent=bool(stats["J"]["ci95"][0] >= -0.03 and stats["J"]["ci95"][1] <= 0.03),
        B2=b,
        AUC_R=auc,
        controls=controls,
        strong_only_8afc_by_corpus=strong_by_corpus,
        controls_pass=control_ok,
        B3=frontier,
        gates=gates,
        cascade=dict(B1=b1, B2=b2, B3=b3),
        gate_spec="Provisional grouping. Section 3.5 thresholds unavailable.",
        section_3_5_verified=section_3_5_verified,
        all_7_holdout_unlock_gates_passed=unlock,
    )
