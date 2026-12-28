"""Wire-level exact state enumeration and paired sequence-level inference."""
from collections import defaultdict
import csv
import json
from math import ceil
import struct

import numpy as np

from models import early_state, predict, quantize, route
from theory import GRID
from wire import (CSI, F, L, RICH, SECOND_L, U, Receiver, decode_seismic,
                  packet, parse)

FU = "Pure_AlwaysReplicate_FU_18B"
FL0 = "Pure_AlwaysWait_FL_NoSilence_18B"
FL = "Pure_AlwaysWait_FL_OptSilence_18B"
BAND = "Heuristic_EarlyRiskBand_Routing_18B"
TOP = "Heuristic_TopVoIGain_Fixed_18B"
COMMON = "Optimal_SilenceAware_CommonFixed_18B"
MATCH = "Optimal_SilenceAware_Matched_18B"
STATIC = "Suboptimal_NoSilenceUpdate_Matched_18B"
SINGLE = "Diag_SingleLate_18B"
FREE = "Diag_FreeEarlySlot_minFL_UL_18B"
LATE = "Diag_LateReplicate_2s_18B"
CSI27 = "Diag_BilledCSI_27B"
FIXED = "Diag_Fixed3Slot_FUL_27B"
SEED = 20261228


def outcomes(p, b, wait, method):
    f, u, l, ll, rich = p
    if method == SINGLE:
        return [(rich,), (None,)], (.75, .25)
    if method == FIXED:
        # P(FU)=.5. L is always present on FU under the free-slot law.
        return [(f,u,l), (f,None,l), (None,u,l), (f,None,None), (None,u,None)], (
            .5, b, .25-b, .25-b, b)
    if method == LATE:
        a, z, joint = l, ll, 0.
    elif wait:
        swap = method == FREE and b > .125
        a, z, joint = (u, l, .25-b) if swap else (f, l, b)
    else:
        a, z, joint = f, u, 0.
    return [(a,z), (a,None), (None,z), (None,None)], (
        .5+joint, .25-joint, .25-joint, joint)


def account(packets, y, b, mask, method, rx):
    price = 27 if method in (FIXED, CSI27) else 18
    extra = 0
    if method == CSI27:
        control = packet(CSI, round(b*40))
        role, payload = parse(control)
        assert role == CSI and payload[0]/40 == b
        extra = len(control)
    alarm_counts = []
    for p, wait in zip(packets, mask, strict=True):
        states, weights = outcomes(p, b, wait, method)
        assert sum(map(len, states[0])) + extra == price
        assert min(weights) >= 0 and abs(sum(weights)-1) < 1e-15
        actions = [decode_seismic(list(s), b, rx) for s in states]
        # All channel masses have denominator 40. Round once, after summing
        # integer losses, so even a rare 20-unit miss has no cancellation.
        counts = [round(w*40) for w in weights]
        assert sum(counts) == 40
        alarm_counts.append(sum(n*a for n, a in zip(counts, actions)))
    alarm = np.array(alarm_counts)
    miss = (40-alarm)*y
    false = alarm*(1-y)
    return (20*miss+false)/40, miss/40, false/40, price


def sign_test(d):
    # Endpoint risks are multiples of 1/4. Paired differences are in eighths.
    units = np.rint(d*8).astype(int)
    assert np.array_equal(d, units/8)
    pmf = {0: 1}
    for v in abs(units[units != 0]):
        out = defaultdict(int)
        for total, count in pmf.items():
            out[total+int(v)] += count
            out[total-int(v)] += count
        pmf = out
    observed = int(units.sum())
    denom = sum(pmf.values())
    right = sum(n for x,n in pmf.items() if x >= observed)
    both = sum(n for x,n in pmf.items() if abs(x) >= abs(observed))
    return dict(one_sided=right/denom, two_sided=both/denom, numerator=right,
                denominator=denom, nonzero=int(np.count_nonzero(units)))


def inference(d, switch):
    g = len(d)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, g, size=(20000, g))
    boot = np.sort(d[indices].mean(axis=1))
    loo = (d.sum()-d)/(g-1)
    sigma = float(d.std(ddof=1))
    required = ceil(10.51*(sigma/.005)**2)
    v, rho = float(d.mean()), float(switch.mean())
    ci = dict(lcb_9875=float(boot[249]), ucb_9875=float(boot[19750]),
              lcb_95=float(boot[999]), ucb_95=float(boot[19000]))
    gates = dict(independent_G=g >= 150, point_above_MES=v > .005,
                 routing_change=rho >= .05, power=g >= max(50, required),
                 lcb_above_MES=ci["lcb_9875"] > .005,
                 positive_lcb_vs_locked_common=ci["lcb_9875"] > 0 and v > .005,
                 optimal_silence_allowed=True, public_long_term_b_only=True)
    unlock = (gates["independent_G"] and gates["point_above_MES"] and
              gates["routing_change"] and gates["power"] and
              (gates["lcb_above_MES"] or gates["positive_lcb_vs_locked_common"])
              and gates["optimal_silence_allowed"] and gates["public_long_term_b_only"])
    return dict(G=g, V_b=v, rho_switch=rho, switches=int(switch.sum()), delta_B=.005,
                bootstrap=dict(B=len(boot), seed=SEED, indices=[249,19750,999,19000], **ci),
                sigma_D=sigma, G_req=required, LOO_ext=[float(loo.min()), float(loo.max())],
                exact_sign_flip=sign_test(d), gates=gates, unlock_holdout=unlock)


def evaluate(x, y, rows, f, directory, overlap_ids):
    state = early_state(x[:, :6], f)
    q, delta, kappa = state
    pl = predict(x, f, "l")
    ql = quantize(pl)
    packets = [(packet(F, a), packet(U, a), packet(L, z), packet(SECOND_L, z),
                packet(RICH, struct.pack("<dBB", p, a, z)))
               for a,z,p in zip(q, ql, pl)]
    default = int(f["default"])
    joint = f["joint"] if f["joint_k"] else None
    none = np.zeros(len(y), dtype=bool)
    all_wait = ~none
    lo, hi, bd = f["band"]
    threshold, td = f["top"]
    risks, decisions, sweep = defaultdict(list), defaultdict(list), []

    def run(method, i, mask, d, record=True, source=None, both=joint):
        b = GRID[i]
        rx = Receiver((int(d),)*len(GRID), both)
        risk, miss, false, price = account(packets if source is None else source,
                                            y, b, mask, method, rx)
        if record:
            risks[method].append(risk)
            decisions[method].append(mask)
            sweep.append(dict(method=method, b=b, bytes=price, risk=risk.mean(),
                              expected_misses=miss.sum(), expected_false_alarms=false.sum(),
                              miss_rate=miss.sum()/y.sum(), false_alarm_rate=false.sum()/(1-y).sum(),
                              late_fraction=mask.mean(), silence_action=int(d),
                              joint_erasure_if_wait=(min(i, 10-i)/40 if method == FREE
                                  else .25 if method == SINGLE else 0. if method in (LATE,FIXED,FU)
                                  else b)))
        return risk

    for i, b in enumerate(GRID):
        m, s = f["matched"][i], f["static"][i]
        free = f["matched"][min(i, 10-i)]
        run(FU, i, none, default)
        run(FL0, i, all_wait, default)
        run(FL, i, all_wait, f["always_d"])
        run(BAND, i, (q/255 >= lo) & (q/255 <= hi), bd)
        run(TOP, i, delta > threshold, td)
        run(COMMON, i, route(state, f["common"]), f["common"][2])
        run(MATCH, i, route(state, m), m[2])
        run(STATIC, i, route(state, s), default)
        run(SINGLE, i, all_wait, default)
        run(FREE, i, route(state, free), free[2])
        run(LATE, i, all_wait, default)
        run(CSI27, i, route(state, m), m[2])
        run(FIXED, i, all_wait, default)
    with (directory/"b_correlation_sweep.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(sweep[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sweep)
    assert all(np.array_equal(r, decisions[COMMON][0]) for r in decisions[COMMON])
    assert np.array_equal(risks[FREE][0], risks[FREE][-1])
    assert np.allclose(risks[LATE], risks[LATE][0], rtol=0, atol=1e-15)

    def average(method):
        return (risks[method][0]+risks[method][-1])/2

    d = average(COMMON)-average(MATCH)
    switches = decisions[MATCH][0] != decisions[MATCH][-1]
    summary = inference(d, switches)
    summary["empirical_reference"] = dict(
        prior_default_risk=float(np.where(default, 1-y, 20*y).mean()),
        early_byte_risk=average(FU).mean(), late_byte_risk=average(LATE).mean(),
        early_brier=float(np.mean((q/255-y)**2)), late_brier=float(np.mean((ql/255-y)**2)),
        changed_losses=int(np.count_nonzero(d)), matched_wins=int((d>0).sum()),
        common_wins=int((d<0).sum()))
    summary.update(R_common=average(COMMON).mean(), R_matched=average(MATCH).mean(),
                   sweep=sweep, b_grid=GRID.tolist(), positives=int(y.sum()))
    keep = np.array([r["seq_cluster_id"] not in overlap_ids for r in rows])
    summary["excluding_overlapping_files"] = dict(G=int(keep.sum()), V_b=d[keep].mean(),
                                                  rho_switch=switches[keep].mean())
    # Counterfactual routing comparisons reuse the frozen grid and the decoder.
    def contrast(st, common, low, high, source=None, permuted=False, zero=False):
        masks, diffs = [], []
        for i in (low, high):
            m = f["matched"][i]
            masks.append(route(st, m))
            dc = f["perm_d"][-1] if permuted else common[2]
            dm = f["perm_d"][i] if permuted else m[2]
            def risk(mask, action):
                return run(MATCH, i, mask, action, False, source, None if zero else joint)
            diffs.append(risk(route(st, common), dc)-risk(masks[-1], dm))
        return (diffs[0]+diffs[1])/2, masks[0] != masks[1]

    def stats(pair):
        return dict(V_b=pair[0].mean(), rho_switch=pair[1].mean())

    zero_packets = [(a,u,packet(L,qe),ll,r) for (a,u,_,ll,r),qe in zip(packets,q)]
    nc1 = contrast((q, np.zeros_like(delta), kappa), f["common"], 0, 10, zero_packets, zero=True)
    nc2 = contrast(state, f["matched"][5], 5, 5)
    assert all(np.all(v == 0) for v in (*nc1, *nc2))
    perm = np.random.default_rng(SEED).permutation(len(y))
    nc5 = contrast((q, delta[perm], kappa), f["common"], 0, 10, permuted=True)
    nc6 = contrast(state, f["cap_common"], 0, 5)
    pure = [float((risks[FL0][i]-risks[FU][i]).mean()) for i in (0, 10)]
    static_common = [run(STATIC, i, route(state, f["static"][5]), default, False)
                     for i in (0, 10)]
    pure_fixed = min(average(FU).sum(), average(FL0).sum())/len(y)
    pure_matched = sum(min(risks[FU][i].sum(), risks[FL0][i].sum()) for i in (0,10))/(2*len(y))
    summary["negative_controls"] = dict(
        NC1_ZeroLateInnovation=stats(nc1), NC2_IdenticalChannelCorrelation=stats(nc2),
        NC3_LateReplicateAllowed=dict(V_b=float((risks[LATE][0]-risks[LATE][-1]).mean()),
                                     rho_switch=0., risk=average(LATE).mean()),
        NC4_ForbidSilenceUpdate=dict(pure_wait_minus_replicate=pure,
            pure_reversal=pure[0] < 0 < pure[1], pure_envelope_V_b=pure_fixed-pure_matched,
            pure_envelope_minus_matched=pure_matched-average(MATCH).mean(),
            static_conditional_V_b=(sum(static_common)/2-average(STATIC)).mean(),
            static_minus_optimal=(average(STATIC)-average(MATCH)).mean(),
            pure_wait_minus_matched=[(risks[FL0][i]-risks[MATCH][i]).mean() for i in (0,10)]),
        NC5_PermutedEarlyVoIGain=dict(**stats(nc5), seed=SEED, change=nc5[0].mean()-d.mean()),
        NC6_FreeEarlySlot_UL_Cap0125=dict(**stats(nc6), capped_pair=[0,.125],
            retained_fraction=nc6[0].mean()/d.mean() if d.mean() else None,
            actual_free_slot_endpoint_V_b=float((risks[FREE][0]-risks[FREE][-1]).mean())))
    summary["billed_CSI_minus_fixed3"] = (average(CSI27)-average(FIXED)).mean()
    with (directory/"per_entity_dev_eval.jsonl").open("w") as h:
        for j, row in enumerate(rows):
            obj = dict(seq_cluster_id=row["seq_cluster_id"], mseed_filename=row["mseed_filename"],
                       mseed_sha256=row["mseed_sha256"], y=int(y[j]), q_e=int(q[j]), q_l=int(ql[j]),
                       p_l=pl[j], delta=delta[j], kappa=kappa[j].tolist(),
                       D=d[j], switch=bool(switches[j]), D_permuted=nc5[0][j], D_cap=nc6[0][j],
                       permuted_index=int(perm[j]),
                       risk={k:[a[j] for a in v] for k,v in risks.items()},
                       wait={k:[bool(a[j]) for a in v] for k,v in decisions.items()})
            h.write(json.dumps(obj, allow_nan=False, separators=(",",":"))+"\n")
    return summary
