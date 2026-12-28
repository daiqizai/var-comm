#!/usr/bin/env python3
"""R32-C3: Training-Only Official FEVER Proof-Graph Structural Census & Conditional Exact Shapley Challenge.

Implements R32_adversarial_review.md Section 3.3 verbatim:
- S1 (<= 120s): Single supervised streaming acquisition of official https://fever.ai/download/fever/train.jsonl
  with strict <= 33 MiB transfer cap (including status line, headers, and any error bytes),
  SHA-256 verification, exact 145,449 unique training claims, label & evidence-tuple validation,
  strict quarantining (never silently dropping invalid tuples from a proof).
- S2 (<= 240s): Canonical minimal annotated evidence sets (literal JSON-decoded (page, sent_idx),
  no case-folding/redirects/fuzzy merging), exact denominators V, A, B, E_2, E_3, T (exact 6-vertex
  K_{1,2} + K_{1,2}), I_2 (disjoint union of >= 2 stars K_{1, m_c}, m_c >= 2, no extra components/edges).
  Binding integer prevalence stop: 100*|I_2| < |A| OR 1000*|I_2| < |V| (with worst-case quarantine bounds).
- S3 (<= 480s, ONLY if S2 passes; mandatory 6-vertex exact fixture always verified):
  Exact rational inclusion-exclusion Shapley with analytical singleton-proof integral (r-1)!s!/(r+s)!,
  65,536 live-union & 10M total-transition caps, exact tie-breaking + tie-robust failure tracking,
  6 mandatory equal-graph controls (Exact Shapley, Uniform, Score diversification, Exact randomized,
  Matched noisy control analytical multinomial equivalence, Oracle shortest proof).
- S4 (<= 600s): Claim-page bipartite connected components across BOTH verifiable labels using ALL valid
  annotated pages BEFORE strict-superset pruning; component size distribution, leave-largest-component-out,
  2,000 paired component-bootstrap replicates (PCG64 seed 3203, components ordered by smallest claim ID,
  linear 2.5th & 97.5th percentiles), disk self-replay <= 1e-12, and non-self-embedding sha256_ledger.json.
"""
import csv
import hashlib
import http.client
import json
import math
import os
import resource
import socket
import ssl
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

WT = "<WORKTREE>"
CACHE = "<PRIVATE_CACHE>"
DATA_DIR = os.path.join(CACHE, "datasets_r32", "fever")
EXP_DIR = os.path.join(WT, "experiments", "R32-C3_fever_proof_census")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(EXP_DIR, exist_ok=True)

OFFICIAL_URL = "https://fever.ai/download/fever/train.jsonl"
PROXY_HOST = "127.0.0.1"
PROXY_PORT = 21946
TRANSFER_CAP_BYTES = 33 * 1024 * 1024  # 33 MiB = 34,603,008 bytes
EXPECTED_TOTAL_CLAIMS = 145449
VALID_LABELS = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}

S1_DEADLINE_S = 105.0  # 120s minus 15s reserve
S2_DEADLINE_S = 225.0  # 240s minus 15s reserve
S3_DEADLINE_S = 465.0  # 480s minus 15s reserve
S4_DEADLINE_S = 585.0  # 600s minus 15s reserve

MAX_LIVE_UNION_STATES = 65536
MAX_AGG_UNION_TRANSITIONS = 10_000_000
BOOT_REPS = 2000
BOOT_SEED = 3203


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def elapsed_since_start(t0: float) -> float:
    return time.monotonic() - t0


def stage_ledger_append(path: str, seq_box: list, prev_box: list, attempt_id: str, t0: float, event: str, payload: dict):
    seq_box[0] += 1
    rec = {
        "attempt_id": attempt_id,
        "seq": seq_box[0],
        "utc": datetime.now(timezone.utc).isoformat(),
        "mono_s": round(elapsed_since_start(t0), 6),
        "event": event,
        "prev_sha256": prev_box[0],
        "payload": payload,
    }
    raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    d = hashlib.sha256(raw).hexdigest()
    rec["entry_sha256"] = d
    prev_box[0] = d
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def stream_official_fever_train(out_path: str, t0: float):
    """Single supervised HTTPS download via explicit proxy with exact header+body byte accounting <= 33 MiB."""
    if os.path.exists(out_path):
        raise RuntimeError(f"Refusing second acquisition or pre-existing uncharged file: {out_path}")

    parsed = urllib.parse.urlparse(OFFICIAL_URL)
    assert parsed.scheme == "https" and parsed.hostname == "fever.ai"

    total_wire_bytes = 0
    header_bytes = 0
    body_bytes = 0
    status = None
    content_type = None
    content_length_hdr = None

    ctx = ssl.create_default_context()
    conn = http.client.HTTPSConnection(PROXY_HOST, PROXY_PORT, timeout=60, context=ctx)
    conn.set_tunnel(parsed.hostname, 443)
    try:
        conn.request("GET", parsed.path, headers={"Host": parsed.hostname, "User-Agent": "R32-C3-FEVER-Census/1.0", "Accept-Encoding": "identity"})
        resp = conn.getresponse()
        status = resp.status
        # Account for HTTP status line + all response headers
        status_line = f"HTTP/{resp.version/10:.1f} {resp.status} {resp.reason}\r\n".encode("latin1")
        hdr_block = "".join(f"{k}: {v}\r\n" for k, v in resp.getheaders()).encode("latin1") + b"\r\n"
        header_bytes = len(status_line) + len(hdr_block)
        total_wire_bytes += header_bytes
        content_type = resp.getheader("Content-Type", "")
        content_length_hdr = resp.getheader("Content-Length")

        if status != 200:
            err_body = resp.read(min(65536, max(0, TRANSFER_CAP_BYTES - total_wire_bytes)))
            total_wire_bytes += len(err_body)
            raise RuntimeError(f"Non-200 response from official FEVER URL: status={status}, wire_bytes={total_wire_bytes}")

        if content_length_hdr is not None:
            cl = int(content_length_hdr)
            if total_wire_bytes + cl > TRANSFER_CAP_BYTES:
                raise RuntimeError(f"Declared Content-Length {cl} + headers {header_bytes} exceeds 33 MiB cap ({TRANSFER_CAP_BYTES})")

        tmp_path = out_path + ".part"
        hasher = hashlib.sha256()
        with open(tmp_path, "wb") as f:
            while True:
                if elapsed_since_start(t0) > S1_DEADLINE_S:
                    raise TimeoutError(f"S1 deadline exceeded during download at {elapsed_since_start(t0):.2f}s")
                chunk = resp.read(65536)
                if not chunk:
                    break
                total_wire_bytes += len(chunk)
                if total_wire_bytes > TRANSFER_CAP_BYTES:
                    raise RuntimeError(f"Streamed wire bytes {total_wire_bytes} exceeded 33 MiB cap ({TRANSFER_CAP_BYTES})")
                body_bytes += len(chunk)
                hasher.update(chunk)
                f.write(chunk)
        os.replace(tmp_path, out_path)
        sha = hasher.hexdigest()
    finally:
        conn.close()

    return {
        "url": OFFICIAL_URL,
        "http_status": status,
        "content_type": content_type,
        "declared_content_length": int(content_length_hdr) if content_length_hdr is not None else None,
        "header_bytes": header_bytes,
        "body_bytes": body_bytes,
        "total_wire_bytes": total_wire_bytes,
        "total_wire_mib": round(total_wire_bytes / 1048576.0, 6),
        "transfer_cap_bytes": TRANSFER_CAP_BYTES,
        "within_transfer_cap": (total_wire_bytes <= TRANSFER_CAP_BYTES),
        "sha256": sha,
    }


def is_exact_six_vertex_T(minimal_sets: list, vertices: set) -> bool:
    """Exact 6-vertex, two-disjoint-K_{1,2} motif."""
    if len(vertices) != 6 or len(minimal_sets) != 4:
        return False
    if any(len(p) != 2 for p in minimal_sets):
        return False
    adj = defaultdict(set)
    for p in minimal_sets:
        u, v = tuple(p)
        adj[u].add(v)
        adj[v].add(u)
    visited = set()
    comps = []
    for v in vertices:
        if v not in visited:
            stack = [v]
            comp = []
            visited.add(v)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            comps.append(comp)
    if len(comps) != 2:
        return False
    for comp in comps:
        if len(comp) != 3:
            return False
        degs = sorted(len(adj[x]) for x in comp)
        if degs != [1, 1, 2]:
            return False
    return True


def is_incompatible_multistar_I2(minimal_sets: list, vertices: set) -> bool:
    """Registered I_2 family: every minimal proof is a pair; simple graph is a disjoint union
    of >= 2 stars K_{1, m_c} each with 1 center and m_c >= 2 leaves; no extra components or edges."""
    if len(minimal_sets) < 4:
        return False
    if any(len(p) != 2 for p in minimal_sets):
        return False
    adj = defaultdict(set)
    for p in minimal_sets:
        u, v = tuple(p)
        adj[u].add(v)
        adj[v].add(u)
    if len(adj) != len(vertices):
        return False
    visited = set()
    n_comps = 0
    for v in vertices:
        if v not in visited:
            n_comps += 1
            stack = [v]
            comp = []
            visited.add(v)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            # Must be star K_{1, m_c} with m_c >= 2 -> |comp| >= 3, degs == [1, ..., 1, |comp|-1]
            csize = len(comp)
            if csize < 3:
                return False
            degs = sorted(len(adj[x]) for x in comp)
            if degs[-1] != csize - 1 or any(d != 1 for d in degs[:-1]):
                return False
    return n_comps >= 2


def exact_shapley_inclusion_exclusion(minimal_sets: list, agg_trans_box: list):
    """Exact rational Shapley values via merged-union inclusion-exclusion + analytical singleton integral.

    Returns (phi_dict, live_peak, transitions) or raises OverflowError if computational bounds exceeded.
    """
    verts = sorted({v for p in minimal_sets for v in p})
    v_to_idx = {v: i for i, v in enumerate(verts)}
    n = len(verts)

    singletons = []
    nonsingletons = []
    for p in minimal_sets:
        if len(p) == 1:
            singletons.append(v_to_idx[next(iter(p))])
        else:
            mask = 0
            for v in p:
                mask |= (1 << v_to_idx[v])
            nonsingletons.append(mask)

    s = len(singletons)
    # Build merged signed union states over nonsingleton minimal sets ONLY:
    # sum_{emptyset != J <= nonsing} (-1)^{|J|+1} * [U_J]
    states = {}  # bitmask -> signed integer coeff
    live_peak = 0
    local_trans = 0
    for m in nonsingletons:
        updates = defaultdict(int)
        updates[m] += 1
        for prev_mask, coeff in states.items():
            if coeff == 0:
                continue
            local_trans += 1
            agg_trans_box[0] += 1
            if agg_trans_box[0] > MAX_AGG_UNION_TRANSITIONS:
                raise OverflowError("Exceeded 10M aggregate union transitions")
            updates[prev_mask | m] -= coeff
        for k_mask, delta in updates.items():
            nv = states.get(k_mask, 0) + delta
            if nv == 0:
                states.pop(k_mask, None)
            else:
                states[k_mask] = nv
        if len(states) > live_peak:
            live_peak = len(states)
        if len(states) > MAX_LIVE_UNION_STATES:
            raise OverflowError(f"Exceeded {MAX_LIVE_UNION_STATES} live union states")

    # Note: Let S_0 be the set of s singletons (disjoint from all nonsingletons because minimal_sets is an antichain!).
    # Verify antichain disjointness of singletons from nonsingletons!
    sing_mask = 0
    for idx in singletons:
        sing_mask |= (1 << idx)
    for mask in states:
        assert (mask & sing_mask) == 0, "Antichain violation: singleton inside nonsingleton!"

    # For each nonsingleton vertex i:
    # By multilinear extension / integral representation:
    # v(x) = 1 - (1 - x_sing)^s * (1 - v_nonsing(x_ns))
    # For i in nonsingleton: dv/dx_i = (1 - t)^s * dv_nonsing/dx_i(t)
    # Since v_nonsing(t) = sum_U c_U t^{|U|}, dv_nonsing/dx_i(t) = sum_{U ni i} c_U t^{|U|-1}.
    # Integrating over t in [0, 1]: int_0^1 t^{r-1} (1-t)^s dt = (r-1)! s! / (r+s)!
    # For i in singletons: dv/dx_i = (1 - t)^{s-1} * (1 - v_nonsing(t))
    # Integrating: int_0^1 (1-t)^{s-1} dt - sum_U c_U int_0^1 t^r (1-t)^{s-1} dt
    #            = 1/s - sum_U c_U * r! (s-1)! / (r+s)!
    phi = [Fraction(0, 1) for _ in range(n)]
    fact = [math.factorial(x) for x in range(n + 2)]

    for mask, coeff in states.items():
        r = mask.bit_count()
        w_ns = Fraction(coeff * fact[r - 1] * fact[s], fact[r + s])
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            idx = lsb.bit_length() - 1
            phi[idx] += w_ns
            tmp ^= lsb

    if s > 0:
        w_sing = Fraction(1, s)
        for mask, coeff in states.items():
            r = mask.bit_count()
            w_sing -= Fraction(coeff * fact[r] * fact[s - 1], fact[r + s])
        for idx in singletons:
            phi[idx] = w_sing

    # Strict exact rational validation: nonnegative and sum == 1
    assert all(val >= 0 for val in phi), f"Negative Shapley value: {phi}"
    assert sum(phi, Fraction(0, 1)) == Fraction(1, 1), f"Shapley sum != 1: {sum(phi, Fraction(0, 1))}"
    return {verts[i]: phi[i] for i in range(n)}, live_peak, local_trans


def exact_shapley_direct_coalition_check(minimal_sets: list):
    """Direct 2^n coalition enumeration cross-check for n <= 15."""
    verts = sorted({v for p in minimal_sets for v in p})
    n = len(verts)
    assert n <= 15
    v_to_idx = {v: i for i, v in enumerate(verts)}
    p_masks = []
    for p in minimal_sets:
        m = 0
        for v in p:
            m |= (1 << v_to_idx[v])
        p_masks.append(m)

    # Precompute v(S) for all 2^n subsets
    val = [0] * (1 << n)
    for mask in range(1, 1 << n):
        for pm in p_masks:
            if (mask & pm) == pm:
                val[mask] = 1
                break

    fact = [math.factorial(x) for x in range(n + 1)]
    phi = [Fraction(0, 1) for _ in range(n)]
    denom = fact[n]
    for mask in range(1 << n):
        if val[mask] == 1:
            continue
        sz = mask.bit_count()
        weight = Fraction(fact[sz] * fact[n - sz - 1], denom)
        rem = ((1 << n) - 1) ^ mask
        tmp = rem
        while tmp:
            lsb = tmp & -tmp
            idx = lsb.bit_length() - 1
            if val[mask | lsb] == 1:
                phi[idx] += weight
            tmp ^= lsb
    return {verts[i]: phi[i] for i in range(n)}


def verify_mandatory_six_vertex_fixture():
    """Verify R32-REV Section 3.1 & 3.3 mandatory 6-vertex implementation fixture."""
    minimal_sets = [frozenset({0, 2}), frozenset({0, 3}), frozenset({1, 4}), frozenset({1, 5})]
    verts = {0, 1, 2, 3, 4, 5}
    assert is_exact_six_vertex_T(minimal_sets, verts)
    assert is_incompatible_multistar_I2(minimal_sets, verts)

    agg_box = [0]
    phi_ie, _, _ = exact_shapley_inclusion_exclusion(minimal_sets, agg_box)
    phi_dir = exact_shapley_direct_coalition_check(minimal_sets)
    assert phi_ie == phi_dir
    expected = {0: Fraction(3, 10), 1: Fraction(3, 10), 2: Fraction(1, 10), 3: Fraction(1, 10), 4: Fraction(1, 10), 5: Fraction(1, 10)}
    assert phi_ie == expected

    # Verify exact multinomial matched noisy control probabilities at M = 1, 2, 5, 10, 20, 21
    p = [Fraction(3, 10), Fraction(3, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)]
    dist = {(0, 0, 0, 0, 0, 0): 1.0}
    p_f = [float(x) for x in p]
    mc_exact = {}
    for m in range(1, 22):
        nxt = {}
        for st, pr in dist.items():
            for idx in range(6):
                lst = list(st)
                lst[idx] += 1
                key = tuple(sorted(lst[:2], reverse=True)) + tuple(sorted(lst[2:], reverse=True))
                nxt[key] = nxt.get(key, 0.0) + pr * p_f[idx]
        dist = nxt
        if m in (1, 2, 5, 10, 20, 21):
            exp_c = 0.0
            for st, pr in dist.items():
                vals = list(st)
                mx1 = max(vals)
                i1 = [i for i, v in enumerate(vals) if v == mx1]
                if len(i1) >= 2:
                    nh = sum(1 for i in i1 if i < 2)
                    nl = len(i1) - nh
                    phl = (nh * nl) / (len(i1) * (len(i1) - 1) / 2.0)
                else:
                    u = i1[0]
                    rem = [(i, v) for i, v in enumerate(vals) if i != u]
                    mx2 = max(v for _, v in rem)
                    i2 = [i for i, v in enumerate(vals) if i != u and v == mx2]
                    phl = (sum(1 for i in i2 if i >= 2) if u < 2 else sum(1 for i in i2 if i < 2)) / len(i2)
                exp_c += pr * 0.5 * phl
            mc_exact[m] = exp_c

    targets = {
        1: 0.32000000,
        2: 0.32000000,
        5: 0.29955200,
        10: 0.246431792,
        20: 0.151845660,
        21: 0.144184315,
    }
    for m, tgt in targets.items():
        assert abs(mc_exact[m] - tgt) < 1e-8, f"Fixture M={m} mismatch: {mc_exact[m]} vs {tgt}"

    # Verify exact selectors on 6-vertex fixture at k=2:
    sel = evaluate_claim_selectors_exact(minimal_sets, phi_ie, k=2)
    assert abs(sel["exact_shapley"] - 0.0) < 1e-12
    assert sel["tie_robust_failure"] is True
    assert abs(sel["uniform"] - (4.0 / 15.0)) < 1e-12
    assert abs(sel["score_diversification"] - 0.5) < 1e-12
    assert abs(sel["exact_randomized"] - 0.32) < 1e-12
    assert abs(sel["oracle"] - 1.0) < 1e-12
    return {"fixture_verified": True, "mc_exact_table": {str(k): round(v, 9) for k, v in mc_exact.items()}}


def evaluate_claim_selectors_exact(minimal_sets: list, phi_map: dict, k: int):
    """Exact expected completion probabilities for all registered selectors on a single claim in E_k."""
    import itertools

    verts = sorted(phi_map.keys())
    n = len(verts)
    k_eff = min(k, n)
    v_to_idx = {v: i for i, v in enumerate(verts)}
    p_masks = []
    for p in minimal_sets:
        m = 0
        for v in p:
            m |= (1 << v_to_idx[v])
        p_masks.append(m)

    def completes(mask: int) -> bool:
        for pm in p_masks:
            if (mask & pm) == pm:
                return True
        return False

    # 1. Exact Shapley top-k with uniform cutoff tie-breaking + tie-robust failure check
    sorted_scores = sorted(phi_map.values(), reverse=True)
    tau = sorted_scores[k_eff - 1]
    H = [i for i, v in enumerate(verts) if phi_map[v] > tau]
    T_tau = [i for i, v in enumerate(verts) if phi_map[v] == tau]
    r_need = k_eff - len(H)
    H_mask = 0
    for idx in H:
        H_mask |= (1 << idx)
    T_set = set(T_tau)
    HT_set = set(H) | T_set

    # Tie-robust failure: NO minimal proof satisfies P <= H U T_tau AND |P cap T_tau| <= k' - |H|
    any_allowed_proof = False
    for p in minimal_sets:
        p_idx = {v_to_idx[v] for v in p}
        if p_idx.issubset(HT_set) and len(p_idx & T_set) <= r_need:
            any_allowed_proof = True
            break
    tie_robust_failure = (not any_allowed_proof)

    # Exact probability under uniform draw of r_need from T_tau without replacement
    if r_need == 0:
        prob_exact_shap = 1.0 if completes(H_mask) else 0.0
    elif len(T_tau) == r_need:
        full_m = H_mask
        for idx in T_tau:
            full_m |= (1 << idx)
        prob_exact_shap = 1.0 if completes(full_m) else 0.0
    elif not any_allowed_proof:
        prob_exact_shap = 0.0
    else:
        # Compute via exact inclusion-exclusion over minimal proofs inside HT_set!
        # Any proof P inside HT_set needs P_T = P cap T_tau chosen in the r_need sample from T_tau
        rel_proofs = []
        for p in minimal_sets:
            p_idx = {v_to_idx[v] for v in p}
            if p_idx.issubset(HT_set) and len(p_idx & T_set) <= r_need:
                rel_proofs.append(frozenset(p_idx & T_set))
        # Deduplicate & strip supersets in rel_proofs
        rel_proofs = sorted(set(rel_proofs), key=len)
        min_rel = []
        for rp in rel_proofs:
            if not any(old.issubset(rp) for old in min_rel):
                min_rel.append(rp)
        if any(len(rp) == 0 for rp in min_rel):
            prob_exact_shap = 1.0
        else:
            # Exact hypergeometric inclusion-exclusion or direct comb if C(|T|, r_need) <= 50000
            t_len = len(T_tau)
            tot_c = math.comb(t_len, r_need)
            if tot_c <= 50000:
                good = 0
                for comb in itertools.combinations(T_tau, r_need):
                    cm = H_mask
                    for idx in comb:
                        cm |= (1 << idx)
                    if completes(cm):
                        good += 1
                prob_exact_shap = good / float(tot_c)
            else:
                # Inclusion-exclusion over min_rel subsets
                u_states = {}
                for rp in min_rel:
                    m_rp = 0
                    for idx in rp:
                        m_rp |= (1 << idx)
                    upd = defaultdict(int)
                    upd[m_rp] += 1
                    for pm, cf in u_states.items():
                        upd[pm | m_rp] -= cf
                    for km, dl in upd.items():
                        nv = u_states.get(km, 0) + dl
                        if nv == 0:
                            u_states.pop(km, None)
                        else:
                            u_states[km] = nv
                num = 0
                for pm, cf in u_states.items():
                    sz = pm.bit_count()
                    if sz <= r_need:
                        num += cf * math.comb(t_len - sz, r_need - sz)
                prob_exact_shap = num / float(tot_c)

    # 2. Uniform k'-subset of all n candidates (exact via inclusion-exclusion over minimal proofs <= k')
    tot_unif = math.comb(n, k_eff)
    rel_u = [p for p in minimal_sets if len(p) <= k_eff]
    if tot_unif <= 50000:
        good_u = 0
        for comb in itertools.combinations(range(n), k_eff):
            cm = 0
            for idx in comb:
                cm |= (1 << idx)
            if completes(cm):
                good_u += 1
        prob_uniform = good_u / float(tot_unif)
    else:
        u_st = {}
        for p in rel_u:
            m_p = 0
            for v in p:
                m_p |= (1 << v_to_idx[v])
            upd = defaultdict(int)
            upd[m_p] += 1
            for pm, cf in u_st.items():
                upd[pm | m_p] -= cf
            for km, dl in upd.items():
                nv = u_st.get(km, 0) + dl
                if nv == 0:
                    u_st.pop(km, None)
                else:
                    u_st[km] = nv
        num_u = 0
        for pm, cf in u_st.items():
            sz = pm.bit_count()
            if sz <= k_eff:
                num_u += cf * math.comb(n - sz, k_eff - sz)
        prob_uniform = num_u / float(tot_unif)

    # 3. Exact randomized: 1 Shapley-proportional draw i, then uniform k'-1 completion from N \ {i}
    prob_exact_rand = 0.0
    if k_eff == 1:
        for i, v in enumerate(verts):
            if completes(1 << i):
                prob_exact_rand += float(phi_map[v])
    else:
        denom_rem = math.comb(n - 1, k_eff - 1)
        for i, v in enumerate(verts):
            w_i = float(phi_map[v])
            if w_i == 0.0:
                continue
            bit_i = 1 << i
            if completes(bit_i):
                prob_exact_rand += w_i
                continue
            # Minimal proofs after fixing i
            rem_proofs = []
            for p in minimal_sets:
                p_idx = {v_to_idx[x] for x in p} - {i}
                if len(p_idx) <= k_eff - 1:
                    rem_proofs.append(frozenset(p_idx))
            rem_proofs = sorted(set(rem_proofs), key=len)
            min_r = []
            for rp in rem_proofs:
                if not any(old.issubset(rp) for old in min_r):
                    min_r.append(rp)
            if not min_r:
                continue
            if denom_rem <= 20000:
                rem_verts = [j for j in range(n) if j != i]
                g_i = 0
                for comb in itertools.combinations(rem_verts, k_eff - 1):
                    cm = bit_i
                    for j in comb:
                        cm |= (1 << j)
                    if completes(cm):
                        g_i += 1
                prob_exact_rand += w_i * (g_i / float(denom_rem))
            else:
                u_st = {}
                for rp in min_r:
                    m_p = 0
                    for idx in rp:
                        m_p |= (1 << idx)
                    upd = defaultdict(int)
                    upd[m_p] += 1
                    for pm, cf in u_st.items():
                        upd[pm | m_p] -= cf
                    for km, dl in upd.items():
                        nv = u_st.get(km, 0) + dl
                        if nv == 0:
                            u_st.pop(km, None)
                        else:
                            u_st[km] = nv
                num_i = 0
                for pm, cf in u_st.items():
                    sz = pm.bit_count()
                    if sz <= k_eff - 1:
                        num_i += cf * math.comb(n - 1 - sz, k_eff - 1 - sz)
                prob_exact_rand += w_i * (num_i / float(denom_rem))

    # 4. Score diversification: 1 uniformly selected remaining sentence per distinct score level, descending, cycling until full
    levels_dict = defaultdict(list)
    for i, v in enumerate(verts):
        levels_dict[phi_map[v]].append(i)
    levels = [levels_dict[sc] for sc in sorted(levels_dict.keys(), reverse=True)]
    # Determine exact quota q_L drawn uniformly without replacement from each score level L
    quotas = [0] * len(levels)
    rem_k = k_eff
    while rem_k > 0:
        for l_idx, grp in enumerate(levels):
            if rem_k == 0:
                break
            if quotas[l_idx] < len(grp):
                quotas[l_idx] += 1
                rem_k -= 1
    # Exact probability over Cartesian product of uniform draws of size quotas[l] from levels[l]
    # Because k_eff <= 3, at most 3 levels have nonzero quota; compute exact!
    active_lvls = [(levels[l_idx], quotas[l_idx]) for l_idx in range(len(levels)) if quotas[l_idx] > 0]
    total_div_combs = 1
    for grp, qt in active_lvls:
        total_div_combs *= math.comb(len(grp), qt)
    if total_div_combs <= 100000:
        good_d = 0
        iter_lists = [list(itertools.combinations(grp, qt)) for grp, qt in active_lvls]
        for prod in itertools.product(*iter_lists):
            cm = 0
            for tup in prod:
                for idx in tup:
                    cm |= (1 << idx)
            if completes(cm):
                good_d += 1
        prob_score_div = good_d / float(total_div_combs)
    else:
        # Exact inclusion-exclusion over product of hypergeometric strata
        lvl_of_v = {}
        for l_idx, (grp, _) in enumerate(active_lvls):
            for idx in grp:
                lvl_of_v[idx] = l_idx
        active_vset = set(lvl_of_v.keys())
        rel_d = []
        for p in minimal_sets:
            p_idx = {v_to_idx[v] for v in p}
            if p_idx.issubset(active_vset):
                cnt_l = Counter(lvl_of_v[idx] for idx in p_idx)
                if all(cnt_l[l_idx] <= active_lvls[l_idx][1] for l_idx in cnt_l):
                    rel_d.append(p_idx)
        u_st = {}
        for p_idx in rel_d:
            m_p = 0
            for idx in p_idx:
                m_p |= (1 << idx)
            upd = defaultdict(int)
            upd[m_p] += 1
            for pm, cf in u_st.items():
                upd[pm | m_p] -= cf
            for km, dl in upd.items():
                nv = u_st.get(km, 0) + dl
                if nv == 0:
                    u_st.pop(km, None)
                else:
                    u_st[km] = nv
        num_d = 0
        for pm, cf in u_st.items():
            cnt_l = Counter()
            tmp = pm
            while tmp:
                lsb = tmp & -tmp
                idx = lsb.bit_length() - 1
                cnt_l[lvl_of_v[idx]] += 1
                tmp ^= lsb
            ways = 1
            for l_idx, (grp, qt) in enumerate(active_lvls):
                need_l = cnt_l.get(l_idx, 0)
                if need_l > qt:
                    ways = 0
                    break
                ways *= math.comb(len(grp) - need_l, qt - need_l)
            num_d += cf * ways
        prob_score_div = num_d / float(total_div_combs)

    # 5. Oracle shortest proof (canonical sorted sentence tuples, filling unused slots canonically)
    shortest = min(minimal_sets, key=lambda p: (len(p), tuple(sorted(p))))
    oracle_set = list(sorted(shortest))
    for v in verts:
        if len(oracle_set) >= k_eff:
            break
        if v not in shortest:
            oracle_set.append(v)
    o_mask = 0
    for v in oracle_set[:k_eff]:
        o_mask |= (1 << v_to_idx[v])
    prob_oracle = 1.0 if completes(o_mask) else 0.0

    return {
        "exact_shapley": prob_exact_shap,
        "tie_robust_failure": tie_robust_failure,
        "uniform": prob_uniform,
        "score_diversification": prob_score_div,
        "exact_randomized": prob_exact_rand,
        "oracle": prob_oracle,
    }


def main():
    attempt_id = os.environ.get("R32_C3_ATTEMPT_ID", "direct")
    t0 = float(os.environ.get("R32_C3_START_MONO", str(time.monotonic())))
    stage_path = os.path.join(EXP_DIR, "stage_receipts.jsonl")
    if os.path.exists(stage_path) and os.path.getsize(stage_path) > 0:
        raise RuntimeError(f"Refusing overwrite of existing stage ledger: {stage_path}")
    seq_box = [0]
    prev_box = ["GENESIS"]

    stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S0_FIXTURE_START", {})
    fixture_res = verify_mandatory_six_vertex_fixture()
    stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S0_FIXTURE_PASS", fixture_res)

    # ---- S1: Acquisition & Schema Integrity (<= 120s) ----
    train_path = os.path.join(DATA_DIR, "train.jsonl")
    acq = stream_official_fever_train(train_path, t0)
    stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S1_DOWNLOAD_COMPLETE", acq)

    # Parse & validate all 145,449 claims
    seen_ids = set()
    label_counts = Counter()
    verifiable_records = []  # (claim_id, label, quarantined, quarantine_reason, raw_conjunctions, all_valid_pages)
    quarantined_reasons = Counter()
    total_claims = 0

    with open(train_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line_no % 20000 == 0 and elapsed_since_start(t0) > S1_DEADLINE_S:
                raise TimeoutError(f"S1 deadline exceeded during schema validation at line {line_no}")
            obj = json.loads(line)
            total_claims += 1
            cid = obj["id"]
            if cid in seen_ids:
                raise ValueError(f"Duplicate claim id {cid} at line {line_no}")
            seen_ids.add(cid)
            label = obj["label"]
            if label not in VALID_LABELS:
                raise ValueError(f"Unrecognized label {label!r} at claim {cid}")
            label_counts[label] += 1
            if label == "NOT ENOUGH INFO":
                continue

            ev = obj.get("evidence")
            quarantined = False
            q_reason = None
            raw_conjs = []
            valid_pages = set()
            if not isinstance(ev, list) or len(ev) == 0:
                quarantined = True
                q_reason = "empty_or_nonlist_evidence"
            else:
                for conj in ev:
                    if not isinstance(conj, list) or len(conj) == 0:
                        quarantined = True
                        q_reason = "empty_or_nonlist_conjunction"
                        break
                    cur_sents = []
                    for tup in conj:
                        if not isinstance(tup, list) or len(tup) != 4:
                            quarantined = True
                            q_reason = "bad_tuple_len"
                            break
                        _, _, page, sent_idx = tup
                        if not isinstance(page, str) or len(page) == 0:
                            quarantined = True
                            q_reason = "invalid_page"
                            break
                        if not isinstance(sent_idx, int) or isinstance(sent_idx, bool) or sent_idx < 0:
                            quarantined = True
                            q_reason = "invalid_sent_idx"
                            break
                        cur_sents.append((page, sent_idx))
                        valid_pages.add(page)
                    if quarantined:
                        break
                    raw_conjs.append(frozenset(cur_sents))

            if quarantined:
                quarantined_reasons[q_reason] += 1
                # Collect any valid pages from verifiable quarantined claim for component graph
                if isinstance(ev, list):
                    for conj in ev:
                        if isinstance(conj, list):
                            for tup in conj:
                                if isinstance(tup, list) and len(tup) == 4 and isinstance(tup[2], str) and len(tup[2]) > 0:
                                    valid_pages.add(tup[2])
            verifiable_records.append((cid, label, quarantined, q_reason, raw_conjs, valid_pages))

    if total_claims != EXPECTED_TOTAL_CLAIMS or len(seen_ids) != EXPECTED_TOTAL_CLAIMS:
        raise ValueError(f"Expected {EXPECTED_TOTAL_CLAIMS} unique claims, got {total_claims} / {len(seen_ids)}")

    V_count = len(verifiable_records)
    Q_count = sum(1 for r in verifiable_records if r[2])
    s1_summary = {
        "total_claims": total_claims,
        "unique_claim_ids": len(seen_ids),
        "label_counts": dict(label_counts),
        "verifiable_V": V_count,
        "nei_excluded": label_counts["NOT ENOUGH INFO"],
        "quarantined_verifiable_claims": Q_count,
        "quarantined_reasons": dict(quarantined_reasons),
        "elapsed_s": round(elapsed_since_start(t0), 4),
    }
    stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S1_SCHEMA_PASS", s1_summary)

    # ---- S2: Canonical Structural Census (<= 240s) ----
    if elapsed_since_start(t0) > S2_DEADLINE_S:
        raise TimeoutError("S2 deadline exceeded before start")

    A_count = 0
    B_count = 0
    E2_count = 0
    E3_count = 0
    T_count = 0
    I2_count = 0
    min_set_count_hist = Counter()
    min_proof_size_hist = Counter()
    max_vertices_in_claim = 0
    max_minimal_sets_in_claim = 0

    # Per-verifiable-claim compact census rows for S3, S4, and CSV export
    claim_census = []  # dicts
    minimal_antichains = {}  # cid -> minimal_sets list (for S3 if needed)

    for idx_r, (cid, label, quarantined, q_reason, raw_conjs, valid_pages) in enumerate(verifiable_records):
        if idx_r % 20000 == 0 and elapsed_since_start(t0) > S2_DEADLINE_S:
            raise TimeoutError(f"S2 deadline exceeded at verifiable claim {idx_r}")

        if quarantined:
            claim_census.append({
                "claim_id": cid, "label": label, "quarantined": 1,
                "n_minimal_sets": 0, "n_min_ge2": 0, "n_vertices": 0, "min_proof_len": 0,
                "in_A": 0, "in_B": 0, "in_E2": 0, "in_E3": 0, "in_T": 0, "in_I2": 0,
                "valid_pages": valid_pages,
            })
            continue

        # Deduplicate identical conjunctions, then strip strict supersets -> antichain P
        uniq = sorted(set(raw_conjs), key=len)
        antichain = []
        for cset in uniq:
            if not any(prev.issubset(cset) for prev in antichain):
                antichain.append(cset)

        verts = {v for p in antichain for v in p}
        n_m = len(antichain)
        n_ge2 = sum(1 for p in antichain if len(p) >= 2)
        min_len = min(len(p) for p in antichain)
        in_A = int(n_m >= 2)
        in_B = int(n_ge2 >= 2)
        in_E2 = int(min_len <= 2)
        in_E3 = int(min_len <= 3)
        in_T = int(is_exact_six_vertex_T(antichain, verts))
        in_I2 = int(is_incompatible_multistar_I2(antichain, verts))
        assert not (in_T and not in_I2), "Logical impossibility: T must be subset of I2!"

        A_count += in_A
        B_count += in_B
        E2_count += in_E2
        E3_count += in_E3
        T_count += in_T
        I2_count += in_I2
        min_set_count_hist[n_m] += 1
        for p in antichain:
            min_proof_size_hist[len(p)] += 1
        if len(verts) > max_vertices_in_claim:
            max_vertices_in_claim = len(verts)
        if n_m > max_minimal_sets_in_claim:
            max_minimal_sets_in_claim = n_m

        if in_E2 or in_E3:
            minimal_antichains[cid] = antichain

        claim_census.append({
            "claim_id": cid, "label": label, "quarantined": 0,
            "n_minimal_sets": n_m, "n_min_ge2": n_ge2, "n_vertices": len(verts), "min_proof_len": min_len,
            "in_A": in_A, "in_B": in_B, "in_E2": in_E2, "in_E3": in_E3, "in_T": in_T, "in_I2": in_I2,
            "valid_pages": valid_pages,
        })

    # Exact integer prevalence stop check + worst-case quarantine bounds
    # Point test: pass iff (100 * I2 >= A) AND (1000 * I2 >= V)
    point_pass_A = (100 * I2_count >= A_count)
    point_pass_V = (1000 * I2_count >= V_count)
    point_pass_s2 = point_pass_A and point_pass_V

    # Most favorable admissible bound for I2 (if all Q quarantined claims were in I2 and in A)
    I2_upper = I2_count + Q_count
    A_for_upper = A_count + Q_count  # wait: if a quarantined claim is in I2, it has >=4 minimal sets so it is ALSO in A!
    # Also check even looser bound (I2_upper vs A_count) for complete conservativeness
    favorable_pass_A_strict = (100 * I2_upper >= A_for_upper)
    favorable_pass_A_loose = (100 * I2_upper >= A_count)
    favorable_pass_V = (1000 * I2_upper >= V_count)
    favorable_pass_s2 = favorable_pass_A_loose and favorable_pass_V

    if not point_pass_s2 and not favorable_pass_s2:
        s2_decision = "STOP_RARE_CLOSED"
    elif not point_pass_s2 and favorable_pass_s2:
        s2_decision = "INCONCLUSIVE_DATA_QUARANTINE_AMBIGUITY"
    else:
        s2_decision = "PASS_TO_S3"

    s2_summary = {
        "V": V_count,
        "A": A_count,
        "B": B_count,
        "E_2": E2_count,
        "E_3": E3_count,
        "T_exact_6v_2xK12": T_count,
        "I_2_multistar": I2_count,
        "quarantined_Q": Q_count,
        "ratio_I2_over_A": (I2_count / A_count) if A_count > 0 else 0.0,
        "ratio_I2_over_V": (I2_count / V_count) if V_count > 0 else 0.0,
        "ratio_T_over_A": (T_count / A_count) if A_count > 0 else 0.0,
        "ratio_T_over_V": (T_count / V_count) if V_count > 0 else 0.0,
        "int_check_100_I2_ge_A": point_pass_A,
        "int_check_1000_I2_ge_V": point_pass_V,
        "worst_case_favorable_I2_over_A_strict": (I2_upper / A_for_upper) if A_for_upper > 0 else 0.0,
        "worst_case_favorable_I2_over_V": (I2_upper / V_count) if V_count > 0 else 0.0,
        "favorable_pass_s2": favorable_pass_s2,
        "s2_decision": s2_decision,
        "max_vertices_in_claim": max_vertices_in_claim,
        "max_minimal_sets_in_claim": max_minimal_sets_in_claim,
        "min_set_count_top10": dict(min_set_count_hist.most_common(10)),
        "min_proof_size_top10": dict(min_proof_size_hist.most_common(10)),
        "elapsed_s": round(elapsed_since_start(t0), 4),
    }
    stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S2_CENSUS_COMPLETE", s2_summary)

    # ---- S3: Conditional Exact Selector Challenge (ONLY if S2 == PASS_TO_S3) ----
    s3_summary = {"status": "SKIPPED_BY_S2_PREVALENCE_STOP"}
    if s2_decision == "PASS_TO_S3":
        agg_trans_box = [0]
        max_live_seen = 0
        s3_incomplete = False
        s3_reason = None
        sel_accum = {
            2: defaultdict(float),
            3: defaultdict(float),
        }
        sel_counts = {2: 0, 3: 0}
        tie_robust_fail_counts = {2: 0, 3: 0}
        exact_fail_nonzero_counts = {2: 0, 3: 0}
        cross_checked_n_le_15 = 0

        for rec in claim_census:
            if elapsed_since_start(t0) > S3_DEADLINE_S:
                raise TimeoutError("S3 deadline exceeded")
            if rec["quarantined"] or (not rec["in_E2"] and not rec["in_E3"]):
                continue
            cid = rec["claim_id"]
            antichain = minimal_antichains[cid]
            try:
                phi_map, live_pk, _ = exact_shapley_inclusion_exclusion(antichain, agg_trans_box)
                max_live_seen = max(max_live_seen, live_pk)
            except OverflowError as exc:
                s3_incomplete = True
                s3_reason = str(exc)
                break
            if rec["n_vertices"] <= 15 and cross_checked_n_le_15 < 500:
                phi_dir = exact_shapley_direct_coalition_check(antichain)
                assert phi_map == phi_dir, f"Inclusion-exclusion vs direct mismatch on claim {cid}"
                cross_checked_n_le_15 += 1

            for k_b in (2, 3):
                if (k_b == 2 and rec["in_E2"]) or (k_b == 3 and rec["in_E3"]):
                    res_k = evaluate_claim_selectors_exact(antichain, phi_map, k=k_b)
                    assert abs(res_k["oracle"] - 1.0) < 1e-12, f"Oracle != 1 on claim {cid} k={k_b}"
                    sel_counts[k_b] += 1
                    for pol in ("exact_shapley", "uniform", "score_diversification", "exact_randomized", "oracle"):
                        sel_accum[k_b][pol] += res_k[pol]
                    if res_k["tie_robust_failure"]:
                        tie_robust_fail_counts[k_b] += 1
                    if res_k["exact_shapley"] < 1.0 - 1e-12:
                        exact_fail_nonzero_counts[k_b] += 1

        if s3_incomplete:
            s3_summary = {
                "status": "INCOMPLETE_EXACT_CENSUS",
                "reason": s3_reason,
                "agg_union_transitions": agg_trans_box[0],
                "max_live_union_states": max_live_seen,
            }
        else:
            s3_summary = {
                "status": "COMPLETE",
                "agg_union_transitions": agg_trans_box[0],
                "max_live_union_states": max_live_seen,
                "cross_checked_direct_n_le_15": cross_checked_n_le_15,
                "by_k": {
                    str(k_b): {
                        "n_eligible": sel_counts[k_b],
                        "tie_robust_failure_count": tie_robust_fail_counts[k_b],
                        "any_failure_count": exact_fail_nonzero_counts[k_b],
                        "mean_completion": {
                            pol: sel_accum[k_b][pol] / float(sel_counts[k_b])
                            for pol in ("exact_shapley", "uniform", "score_diversification", "exact_randomized", "oracle")
                        },
                    }
                    for k_b in (2, 3)
                },
                "elapsed_s": round(elapsed_since_start(t0), 4),
            }
        stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S3_COMPLETE", s3_summary)
    else:
        stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S3_SKIPPED", {"s2_decision": s2_decision})

    # ---- S4: Claim-Page Bipartite Connected Components & 2,000-Draw PCG64(3203) Component Bootstrap ----
    if elapsed_since_start(t0) > S4_DEADLINE_S:
        raise TimeoutError("S4 deadline exceeded before start")

    # Union-Find over verifiable claim indices 0..V-1 via shared valid annotated pages BEFORE superset pruning
    parent = list(range(V_count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    page_first_claim = {}
    for idx_c, rec in enumerate(claim_census):
        for pg in rec["valid_pages"]:
            prev_c = page_first_claim.get(pg)
            if prev_c is None:
                page_first_claim[pg] = idx_c
            else:
                union(prev_c, idx_c)

    comps_map = defaultdict(list)
    for idx_c in range(V_count):
        comps_map[find(idx_c)].append(idx_c)

    # Order components strictly by smallest claim_id (Section 3.3 S4 verbatim!)
    comp_list = []
    for root, members in comps_map.items():
        min_cid = min(claim_census[i]["claim_id"] for i in members)
        comp_list.append((min_cid, members))
    comp_list.sort(key=lambda x: x[0])

    K_comp = len(comp_list)
    comp_V = np.zeros(K_comp, dtype=np.int64)
    comp_A = np.zeros(K_comp, dtype=np.int64)
    comp_B = np.zeros(K_comp, dtype=np.int64)
    comp_T = np.zeros(K_comp, dtype=np.int64)
    comp_I2 = np.zeros(K_comp, dtype=np.int64)
    comp_Q = np.zeros(K_comp, dtype=np.int64)
    comp_min_cids = np.zeros(K_comp, dtype=np.int64)

    for c_idx, (min_cid, members) in enumerate(comp_list):
        comp_min_cids[c_idx] = min_cid
        comp_V[c_idx] = len(members)
        comp_A[c_idx] = sum(claim_census[i]["in_A"] for i in members)
        comp_B[c_idx] = sum(claim_census[i]["in_B"] for i in members)
        comp_T[c_idx] = sum(claim_census[i]["in_T"] for i in members)
        comp_I2[c_idx] = sum(claim_census[i]["in_I2"] for i in members)
        comp_Q[c_idx] = sum(claim_census[i]["quarantined"] for i in members)

    # Save per-component CSV (compact, lossless for independent audit & self-replay!)
    comp_csv_path = os.path.join(EXP_DIR, "components_census.csv")
    with open(comp_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comp_rank", "min_claim_id", "V", "A", "B", "T", "I2", "Q"])
        for c_idx in range(K_comp):
            w.writerow([
                c_idx, int(comp_min_cids[c_idx]), int(comp_V[c_idx]), int(comp_A[c_idx]),
                int(comp_B[c_idx]), int(comp_T[c_idx]), int(comp_I2[c_idx]), int(comp_Q[c_idx]),
            ])

    # Also save all I2 / T motif-bearing claim details for forensic inspection
    motif_csv_path = os.path.join(EXP_DIR, "motif_claims.csv")
    with open(motif_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "label", "n_minimal_sets", "n_vertices", "in_T", "in_I2"])
        for rec in claim_census:
            if rec["in_I2"] or rec["in_T"]:
                w.writerow([rec["claim_id"], rec["label"], rec["n_minimal_sets"], rec["n_vertices"], rec["in_T"], rec["in_I2"]])

    # Component concentration & leave-largest-component-out
    largest_idx = int(np.argmax(comp_V))
    largest_size = int(comp_V[largest_idx])
    motif_bearing_comps = int(np.sum(comp_I2 > 0))
    T_bearing_comps = int(np.sum(comp_T > 0))
    top_i2_sorted = np.sort(comp_I2)[::-1]
    top1_i2_share = float(top_i2_sorted[0] / I2_count) if I2_count > 0 else 0.0
    top5_i2_share = float(np.sum(top_i2_sorted[:5]) / I2_count) if I2_count > 0 else 0.0
    top10_i2_share = float(np.sum(top_i2_sorted[:10]) / I2_count) if I2_count > 0 else 0.0

    loo_V = int(V_count - comp_V[largest_idx])
    loo_A = int(A_count - comp_A[largest_idx])
    loo_I2 = int(I2_count - comp_I2[largest_idx])
    loo_ratio_I2_A = (loo_I2 / loo_A) if loo_A > 0 else 0.0
    loo_ratio_I2_V = (loo_I2 / loo_V) if loo_V > 0 else 0.0

    # 2,000 paired component-bootstrap replicates (PCG64 seed=3203, linear 2.5th & 97.5th pct)
    rng = np.random.default_rng(np.random.PCG64(BOOT_SEED))
    boot_I2_A = np.empty(BOOT_REPS, dtype=np.float64)
    boot_I2_V = np.empty(BOOT_REPS, dtype=np.float64)
    boot_T_A = np.empty(BOOT_REPS, dtype=np.float64)
    boot_T_V = np.empty(BOOT_REPS, dtype=np.float64)
    zero_denom_A = 0
    zero_denom_V = 0

    for b in range(BOOT_REPS):
        draw = rng.integers(0, K_comp, size=K_comp)
        b_V = int(np.sum(comp_V[draw]))
        b_A = int(np.sum(comp_A[draw]))
        b_I2 = int(np.sum(comp_I2[draw]))
        b_T = int(np.sum(comp_T[draw]))
        if b_A == 0:
            zero_denom_A += 1
            boot_I2_A[b] = np.nan
            boot_T_A[b] = np.nan
        else:
            boot_I2_A[b] = b_I2 / float(b_A)
            boot_T_A[b] = b_T / float(b_A)
        if b_V == 0:
            zero_denom_V += 1
            boot_I2_V[b] = np.nan
            boot_T_V[b] = np.nan
        else:
            boot_I2_V[b] = b_I2 / float(b_V)
            boot_T_V[b] = b_T / float(b_V)

    def summarize_boot(arr, pt):
        if np.any(np.isnan(arr)):
            return {"point": float(pt), "ci95_low": None, "ci95_high": None, "zero_denom": True}
        return {
            "point": float(pt),
            "ci95_low": float(np.percentile(arr, 2.5, method="linear")),
            "ci95_high": float(np.percentile(arr, 97.5, method="linear")),
            "boot_mean": float(np.mean(arr)),
            "boot_sd": float(np.std(arr, ddof=1)),
            "zero_denom": False,
        }

    b_I2_A_stat = summarize_boot(boot_I2_A, s2_summary["ratio_I2_over_A"])
    b_I2_V_stat = summarize_boot(boot_I2_V, s2_summary["ratio_I2_over_V"])
    b_T_A_stat = summarize_boot(boot_T_A, s2_summary["ratio_T_over_A"])
    b_T_V_stat = summarize_boot(boot_T_V, s2_summary["ratio_T_over_V"])

    # Determine final permitted outcome verbatim from Section 3.3 S4
    if s2_decision == "STOP_RARE_CLOSED":
        final_outcome = "CLOSED_FEVER_MOTIF_RARE"
    elif s2_decision == "INCONCLUSIVE_DATA_QUARANTINE_AMBIGUITY":
        final_outcome = "INCONCLUSIVE_DATA"
    elif s3_summary.get("status") == "INCOMPLETE_EXACT_CENSUS":
        final_outcome = "INCOMPLETE_EXACT_CENSUS"
    elif zero_denom_A > 0 or zero_denom_V > 0:
        final_outcome = "INCONCLUSIVE_DEPENDENCE"
    elif b_I2_A_stat["ci95_low"] >= 0.01 and b_I2_V_stat["ci95_low"] >= 0.001:
        final_outcome = "STRUCTURAL_PREVALENCE_SUPPORTED"
    else:
        final_outcome = "INCONCLUSIVE_DEPENDENCE"

    # Fresh disk self-replay of component bootstrap from components_census.csv (<= 1e-12)
    re_V, re_A, re_I2, re_T = [], [], [], []
    with open(comp_csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            re_V.append(int(row["V"]))
            re_A.append(int(row["A"]))
            re_I2.append(int(row["I2"]))
            re_T.append(int(row["T"]))
    re_V, re_A, re_I2, re_T = map(np.array, (re_V, re_A, re_I2, re_T))
    assert int(re_V.sum()) == V_count and int(re_A.sum()) == A_count and int(re_I2.sum()) == I2_count and int(re_T.sum()) == T_count
    rng_re = np.random.default_rng(np.random.PCG64(BOOT_SEED))
    re_b1 = np.empty(BOOT_REPS, dtype=np.float64)
    re_b2 = np.empty(BOOT_REPS, dtype=np.float64)
    for b in range(BOOT_REPS):
        d_re = rng_re.integers(0, len(re_V), size=len(re_V))
        re_b1[b] = np.sum(re_I2[d_re]) / float(np.sum(re_A[d_re]))
        re_b2[b] = np.sum(re_I2[d_re]) / float(np.sum(re_V[d_re]))
    replay_diff = 0.0
    if not b_I2_A_stat["zero_denom"]:
        replay_diff = max(
            replay_diff,
            abs(float(np.percentile(re_b1, 2.5, method="linear")) - b_I2_A_stat["ci95_low"]),
            abs(float(np.percentile(re_b1, 97.5, method="linear")) - b_I2_A_stat["ci95_high"]),
        )
    if not b_I2_V_stat["zero_denom"]:
        replay_diff = max(
            replay_diff,
            abs(float(np.percentile(re_b2, 2.5, method="linear")) - b_I2_V_stat["ci95_low"]),
            abs(float(np.percentile(re_b2, 97.5, method="linear")) - b_I2_V_stat["ci95_high"]),
        )
    assert replay_diff <= 1e-12, f"Disk self-replay diff {replay_diff} > 1e-12"

    s4_summary = {
        "n_components": K_comp,
        "n_unique_valid_pages": len(page_first_claim),
        "component_size_stats": {
            "min": int(np.min(comp_V)),
            "median": float(np.median(comp_V)),
            "p90": float(np.percentile(comp_V, 90.0, method="linear")),
            "p99": float(np.percentile(comp_V, 99.0, method="linear")),
            "max": largest_size,
            "largest_comp_min_claim_id": int(comp_min_cids[largest_idx]),
            "largest_comp_V": int(comp_V[largest_idx]),
            "largest_comp_A": int(comp_A[largest_idx]),
            "largest_comp_I2": int(comp_I2[largest_idx]),
            "largest_comp_T": int(comp_T[largest_idx]),
        },
        "motif_bearing_components_I2": motif_bearing_comps,
        "motif_bearing_components_T": T_bearing_comps,
        "I2_concentration_top1_top5_top10": [top1_i2_share, top5_i2_share, top10_i2_share],
        "leave_largest_component_out": {
            "V": loo_V, "A": loo_A, "I2": loo_I2,
            "ratio_I2_over_A": loo_ratio_I2_A,
            "ratio_I2_over_V": loo_ratio_I2_V,
        },
        "bootstrap": {
            "reps": BOOT_REPS,
            "seed": BOOT_SEED,
            "rng": "PCG64",
            "I2_over_A": b_I2_A_stat,
            "I2_over_V": b_I2_V_stat,
            "T_over_A": b_T_A_stat,
            "T_over_V": b_T_V_stat,
        },
        "disk_self_replay_max_abs_diff": replay_diff,
        "final_outcome": final_outcome,
        "elapsed_s": round(elapsed_since_start(t0), 4),
    }
    stage_ledger_append(stage_path, seq_box, prev_box, attempt_id, t0, "S4_COMPLETE", s4_summary)

    summary = {
        "experiment_id": "R32-C3",
        "attempt_id": attempt_id,
        "contract_source": "rounds/R32/reviews/R32_adversarial_review.md Section 3.3",
        "locked_holdouts_touched": 0,
        "fever_dev_test_touched": False,
        "final_outcome": final_outcome,
        "fixture": fixture_res,
        "acquisition": acq,
        "S1": s1_summary,
        "S2": s2_summary,
        "S3": s3_summary,
        "S4": s4_summary,
    }
    summary_path = os.path.join(EXP_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Non-self-embedding external SHA-256 ledger
    ledger_targets = {
        "supervisor_script": os.path.join(EXP_DIR, "supervisor_r32_c3.py"),
        "runner_script": os.path.join(EXP_DIR, "run_r32_c3.py"),
        "fever_train_jsonl": train_path,
        "components_census_csv": comp_csv_path,
        "motif_claims_csv": motif_csv_path,
        "stage_receipts_jsonl": stage_path,
        "summary_json": summary_path,
    }
    ledger = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "attempt_id": attempt_id,
        "files": {
            k: {
                "basename": os.path.basename(p),
                "bytes": os.path.getsize(p),
                "sha256": sha256_file(p),
            }
            for k, p in ledger_targets.items()
        },
    }
    with open(os.path.join(EXP_DIR, "sha256_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)

    print(f"=== R32-C3 COMPLETE | FINAL_OUTCOME: {final_outcome} ===")
    print(f"Acquisition: {acq['total_wire_bytes']:,} B ({acq['total_wire_mib']:.4f} / 33.0 MiB), sha256={acq['sha256'][:16]}")
    print(f"S1: total={total_claims}, V={V_count}, NEI={label_counts['NOT ENOUGH INFO']}, Q_quarantined={Q_count}")
    print(f"S2: A={A_count}, B={B_count}, E2={E2_count}, E3={E3_count}, T={T_count}, I2={I2_count}")
    print(f"    I2/A = {s2_summary['ratio_I2_over_A']*100:.5f}% (threshold >= 1.00%, 100*I2={100*I2_count} vs A={A_count})")
    print(f"    I2/V = {s2_summary['ratio_I2_over_V']*100:.5f}% (threshold >= 0.10%, 1000*I2={1000*I2_count} vs V={V_count})")
    print(f"    S2 decision = {s2_decision} | S3 status = {s3_summary.get('status')}")
    print(f"S4: K_components={K_comp}, largest={largest_size}, I2_bearing_comps={motif_bearing_comps}, replay_diff={replay_diff:.2e}")
    print(f"    Bootstrap I2/A: {b_I2_A_stat['point']*100:.5f}% 95% CI [{b_I2_A_stat['ci95_low']*100:.5f}%, {b_I2_A_stat['ci95_high']*100:.5f}%]")
    print(f"    Bootstrap I2/V: {b_I2_V_stat['point']*100:.5f}% 95% CI [{b_I2_V_stat['ci95_low']*100:.5f}%, {b_I2_V_stat['ci95_high']*100:.5f}%]")


if __name__ == "__main__":
    main()
