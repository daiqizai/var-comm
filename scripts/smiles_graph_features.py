#!/usr/bin/env python3
"""Deterministic pure-Python SMILES molecular graph parser, Bemis-Murcko scaffold
extractor, and 32 objective MACCS-style topological substructure keys.

Used identically by scripts/prepare_and_verify_r7_datasets.py and
experiments/exp_r7_02_molecular_partial_address_tax/run_exp_r7_02.py to guarantee
100% deterministic graph canonicalization, scaffold-disjoint partitioning, and
zero-leakage structural fact extraction without external C++ toolkit drift.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, deque
from typing import Any

TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops]|=|#|:|-|/|\x5c|\(|\)|%\d\d|\d|@[A-Za-z0-9@]*|\+|\.)"
)

# Valence table for implicit hydrogen calculation on neutral organic subset atoms
ORGANIC_VALENCE: dict[str, tuple[int, ...]] = {
    "B": (3,),
    "C": (4,),
    "N": (3, 5),
    "O": (2,),
    "P": (3, 5),
    "S": (2, 4, 6),
    "F": (1,),
    "CL": (1,),
    "BR": (1,),
    "I": (1,),
}

FACT_KEY_NAMES_32: tuple[str, ...] = (
    "K01_has_ring_ge1",
    "K02_has_ring_ge2",
    "K03_has_ring_ge3",
    "K04_has_aromatic_atom",
    "K05_has_heteroaromatic_atom",
    "K06_has_5membered_ring",
    "K07_has_6membered_ring",
    "K08_has_fused_or_bridged_rings",
    "K09_has_nitrogen_ge1",
    "K10_has_nitrogen_ge2",
    "K11_has_oxygen_ge1",
    "K12_has_oxygen_ge2",
    "K13_has_oxygen_ge3",
    "K14_has_sulfur_or_phosphorus",
    "K15_has_halogen_any",
    "K16_has_chlorine",
    "K17_has_fluorine",
    "K18_has_carbonyl_C_eq_O",
    "K19_has_noncarbonyl_double_bond",
    "K20_has_triple_bond_or_nitrile",
    "K21_has_hbond_donor_NH_or_OH_ge1",
    "K22_has_hbond_donor_NH_or_OH_ge2",
    "K23_has_ether_or_ester_C_O_C",
    "K24_has_amide_or_urea_N_C_eq_O",
    "K25_has_branch_deg3_ge2",
    "K26_has_branch_deg3_ge4",
    "K27_has_quaternary_deg4_atom",
    "K28_has_rotatable_bond_ge2",
    "K29_has_rotatable_bond_ge4",
    "K30_has_heavy_atoms_ge16",
    "K31_has_heavy_atoms_ge22",
    "K32_has_hetero_to_carbon_ratio_ge025",
)


def parse_smiles_heavy_graph(smiles: str) -> dict[str, Any]:
    """Parse a SMILES string into a heavy-atom molecular graph with bond orders and H counts."""
    smi = smiles.strip()
    tokens = TOKEN_RE.findall(smi)
    if "".join(tokens) != smi:
        raise ValueError(f"Unrecognized SMILES token in {smi!r}")

    atoms: list[dict[str, Any]] = []
    adj: list[list[tuple[int, int]]] = []
    stack: list[int | None] = []
    prev: int | None = None
    pending_bond = 1
    pending_explicit = False
    rings: dict[str, tuple[int, int, bool]] = {}

    for tok in tokens:
        if tok == "(":
            stack.append(prev)
        elif tok == ")":
            prev = stack.pop()
        elif tok == ".":
            prev = None
            pending_bond = 1
            pending_explicit = False
        elif tok in ("-", "=", "#", ":", "/", "\\"):
            pending_bond = {"-": 1, "=": 2, "#": 3, ":": 4, "/": 1, "\\": 1}[tok]
            pending_explicit = tok in ("-", "=", "#", ":")
        elif tok.startswith("%") or tok.isdigit():
            assert prev is not None
            if tok in rings:
                other, rbond, rexpl = rings.pop(tok)
                if pending_explicit:
                    btype = pending_bond
                elif rexpl:
                    btype = rbond
                elif atoms[prev]["aromatic"] and atoms[other]["aromatic"]:
                    btype = 4
                else:
                    btype = 1
                adj[prev].append((other, btype))
                adj[other].append((prev, btype))
            else:
                rings[tok] = (prev, pending_bond, pending_explicit)
            pending_bond = 1
            pending_explicit = False
        elif tok.startswith("["):
            inner = tok[1:-1]
            m = re.search(r"(Br|Cl|Si|Se|As|Na|Ca|Li|Mg|Fe|Zn|[BCNOPSFIHcbnops])", inner)
            if not m:
                raise ValueError(f"Unsupported bracket atom {tok!r} in {smi!r}")
            raw_el = m.group(1)
            if raw_el == "H" and inner in ("H", "2H", "3H", "H+"):
                # Explicit hydrogen atom node: increment explicit H on prev if bonded
                if prev is not None:
                    atoms[prev]["explicit_h"] += 1
                pending_bond = 1
                pending_explicit = False
                continue
            is_arom = raw_el.islower()
            el = raw_el.upper()
            mh = re.search(r"H(\d*)", inner[m.end():])
            exp_h = (int(mh.group(1)) if mh.group(1) else 1) if mh else 0
            charge = 0
            mc_plus = re.search(r"\+(\d*)", inner)
            mc_minus = re.search(r"-(\d*)", inner)
            if mc_plus:
                charge = int(mc_plus.group(1)) if mc_plus.group(1) else inner.count("+")
            elif mc_minus:
                charge = -(int(mc_minus.group(1)) if mc_minus.group(1) else inner.count("-"))
            idx = len(atoms)
            atoms.append(
                {
                    "el": el,
                    "aromatic": is_arom,
                    "bracket": True,
                    "explicit_h": exp_h,
                    "charge": charge,
                }
            )
            adj.append([])
            if prev is not None:
                if pending_explicit:
                    btype = pending_bond
                elif is_arom and atoms[prev]["aromatic"]:
                    btype = 4
                else:
                    btype = 1
                adj[prev].append((idx, btype))
                adj[idx].append((prev, btype))
            prev = idx
            pending_bond = 1
            pending_explicit = False
        elif tok[0].isalpha():
            is_arom = tok.islower()
            el = tok.upper()
            idx = len(atoms)
            atoms.append(
                {
                    "el": el,
                    "aromatic": is_arom,
                    "bracket": False,
                    "explicit_h": 0,
                    "charge": 0,
                }
            )
            adj.append([])
            if prev is not None:
                if pending_explicit:
                    btype = pending_bond
                elif is_arom and atoms[prev]["aromatic"]:
                    btype = 4
                else:
                    btype = 1
                adj[prev].append((idx, btype))
                adj[idx].append((prev, btype))
            prev = idx
            pending_bond = 1
            pending_explicit = False

    if rings:
        raise ValueError(f"Unclosed SMILES ring markers {list(rings)} in {smi!r}")

    # Compute total H count per heavy atom
    n = len(atoms)
    for u in range(n):
        a = atoms[u]
        if a["bracket"]:
            a["total_h"] = a["explicit_h"]
        else:
            # Bond order sum (aromatic bond counts as 1.5, two aromatic bonds = 3)
            arom_cnt = sum(1 for _, b in adj[u] if b == 4)
            other_sum = sum(b for _, b in adj[u] if b != 4)
            # Standard SMILES organic subset implicit valence
            if a["aromatic"]:
                # Aromatic C has valence 4 -> 3 used by ring (if 2 arom bonds + 0 exo) => 1 H if deg==2 and no exo double
                used = other_sum + (3 if arom_cnt == 2 else (4 if arom_cnt >= 3 else 2))
                if a["el"] == "C":
                    a["total_h"] = max(0, 4 - used) + a["explicit_h"]
                else:
                    # unbracketed aromatic n, o, s have 0 implicit H in SMILES
                    a["total_h"] = a["explicit_h"]
            else:
                vals = ORGANIC_VALENCE.get(a["el"], (4,))
                used = other_sum
                target = next((v for v in vals if v >= used), vals[-1])
                a["total_h"] = max(0, target - used) + a["explicit_h"]

    return {"atoms": atoms, "adj": adj}


def _wl_canonical_hash(atoms: list[dict[str, Any]], adj: list[list[tuple[int, int]]], mask: list[bool]) -> str:
    """8-round Weisfeiler-Lehman canonical topological digest over masked subgraph."""
    kept = [u for u in range(len(atoms)) if mask[u]]
    if not kept:
        return "EMPTY"
    labels = {
        u: f"{atoms[u]['el']}:{int(atoms[u]['aromatic'])}:{atoms[u]['charge']}:{atoms[u]['total_h'] if len(kept)==len(atoms) else 0}:{sum(1 for v,_ in adj[u] if mask[v])}"
        for u in kept
    }
    for _ in range(8):
        nxt: dict[int, str] = {}
        for u in kept:
            nbrs = sorted(f"{b}:{labels[v]}" for v, b in adj[u] if mask[v])
            nxt[u] = labels[u] + "(" + ",".join(nbrs) + ")"
        vocab = {s: str(i) for i, s in enumerate(sorted(set(nxt.values())))}
        labels = {u: vocab[nxt[u]] for u in kept}
    # Combine exact sorted atom-neighborhood signatures into SHA-256
    final_sigs = []
    for u in kept:
        nbrs = sorted(f"{b}:{labels[v]}" for v, b in adj[u] if mask[v])
        final_sigs.append(f"{atoms[u]['el']}:{int(atoms[u]['aromatic'])}:{labels[u]}[{','.join(nbrs)}]")
    final_sigs.sort()
    payload = ";".join(final_sigs).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_canonical_mol_and_murcko(graph: dict[str, Any]) -> tuple[str, str]:
    """Return (mol_graph_sha256, murcko_scaffold_id)."""
    atoms = graph["atoms"]
    adj = graph["adj"]
    n = len(atoms)
    full_hash = _wl_canonical_hash(atoms, adj, [True] * n)

    # Bemis-Murcko topological framework: iteratively strip degree <= 1 terminal side-chain atoms
    alive = [True] * n
    changed = True
    while changed:
        changed = False
        for u in range(n):
            if not alive[u]:
                continue
            deg = sum(1 for v, _ in adj[u] if alive[v])
            if deg <= 1:
                alive[u] = False
                changed = True
    if not any(alive):
        scaffold_id = "MURCKO_ACYCLIC"
    else:
        scaffold_id = "MURCKO_" + _wl_canonical_hash(atoms, adj, alive)[:24]
    return full_hash, scaffold_id


def _ring_analysis(n: int, adj: list[list[tuple[int, int]]]) -> tuple[int, set[int], bool, bool, bool]:
    """Compute cyclomatic ring count, ring-member atoms, 5-ring presence, 6-ring presence, and fused/bridged rings."""
    visited = [False] * n
    n_edges = 0
    n_comp = 0
    for s in range(n):
        if not visited[s]:
            n_comp += 1
            q = deque([s])
            visited[s] = True
            while q:
                u = q.popleft()
                for v, _ in adj[u]:
                    if u < v:
                        n_edges += 1
                    if not visited[v]:
                        visited[v] = True
                        q.append(v)
    n_rings = max(0, n_edges - n + n_comp)
    if n_rings == 0:
        return 0, set(), False, False, False

    # For each edge (u, v), find shortest path length between u and v after removing edge (u, v)
    ring_atoms: set[int] = set()
    ring_edge_count_per_atom = Counter()
    has_5 = False
    has_6 = False
    for u in range(n):
        for v, _ in adj[u]:
            if u >= v:
                continue
            dist = [-1] * n
            dist[u] = 0
            q = deque([u])
            while q:
                cur = q.popleft()
                if cur == v:
                    break
                for nxt, _ in adj[cur]:
                    if (cur == u and nxt == v) or (cur == v and nxt == u):
                        continue
                    if dist[nxt] == -1:
                        dist[nxt] = dist[cur] + 1
                        q.append(nxt)
            if dist[v] != -1:
                cyc_len = dist[v] + 1
                ring_atoms.add(u)
                ring_atoms.add(v)
                ring_edge_count_per_atom[u] += 1
                ring_edge_count_per_atom[v] += 1
                if cyc_len == 5:
                    has_5 = True
                elif cyc_len == 6:
                    has_6 = True
    # An atom belonging to >= 3 cycle edges sits at a fused/bridged ring junction
    has_fused = any(cnt >= 3 for cnt in ring_edge_count_per_atom.values())
    return n_rings, ring_atoms, has_5, has_6, has_fused


def extract_32_structural_facts(graph: dict[str, Any]) -> list[int]:
    """Compute 32 deterministic binary molecular graph predicates in {0, 1}^32."""
    atoms = graph["atoms"]
    adj = graph["adj"]
    n = len(atoms)
    if n == 0:
        return [0] * 32

    n_rings, ring_atoms, has_5, has_6, has_fused = _ring_analysis(n, adj)
    els = [a["el"] for a in atoms]
    el_cnt = Counter(els)
    degs = [len(adj[u]) for u in range(n)]

    has_arom = any(a["aromatic"] for a in atoms)
    has_heteroarom = any(a["aromatic"] and a["el"] != "C" for a in atoms)
    n_N = el_cnt["N"]
    n_O = el_cnt["O"]
    n_SP = el_cnt["S"] + el_cnt["P"]
    n_hal = el_cnt["F"] + el_cnt["CL"] + el_cnt["BR"] + el_cnt["I"]

    has_carbonyl = False
    has_noncarb_dbl = False
    has_triple = False
    has_amide = False
    for u in range(n):
        for v, b in adj[u]:
            if u < v:
                if b == 3:
                    has_triple = True
                elif b == 2:
                    pair = {atoms[u]["el"], atoms[v]["el"]}
                    if pair == {"C", "O"}:
                        has_carbonyl = True
                        c_idx = u if atoms[u]["el"] == "C" else v
                        if any(atoms[w]["el"] == "N" for w, _ in adj[c_idx]):
                            has_amide = True
                    else:
                        has_noncarb_dbl = True

    has_coc = any(
        atoms[u]["el"] == "O"
        and len(adj[u]) == 2
        and all(atoms[v]["el"] == "C" and b == 1 for v, b in adj[u])
        for u in range(n)
    )
    n_hbd = sum(1 for u in range(n) if atoms[u]["el"] in ("N", "O") and atoms[u]["total_h"] >= 1)
    n_deg3 = sum(1 for d in degs if d >= 3)
    has_deg4 = any(d >= 4 for d in degs)

    # Rotatable bond: non-ring single bond between two non-terminal heavy atoms (deg >= 2)
    n_rot = 0
    for u in range(n):
        for v, b in adj[u]:
            if u < v and b == 1 and degs[u] >= 2 and degs[v] >= 2:
                # check if edge (u, v) is a bridge (not in a cycle)
                if not (u in ring_atoms and v in ring_atoms):
                    n_rot += 1
                else:
                    # could be single bond linking two separate rings!
                    dist = [-1] * n
                    dist[u] = 0
                    q = deque([u])
                    while q:
                        cur = q.popleft()
                        if cur == v:
                            break
                        for nxt, _ in adj[cur]:
                            if (cur == u and nxt == v) or (cur == v and nxt == u):
                                continue
                            if dist[nxt] == -1:
                                dist[nxt] = dist[cur] + 1
                                q.append(nxt)
                    if dist[v] == -1:
                        n_rot += 1

    n_C = max(1, el_cnt["C"])
    n_hetero = n - el_cnt["C"]

    vec = [
        int(n_rings >= 1),
        int(n_rings >= 2),
        int(n_rings >= 3),
        int(has_arom),
        int(has_heteroarom),
        int(has_5),
        int(has_6),
        int(has_fused),
        int(n_N >= 1),
        int(n_N >= 2),
        int(n_O >= 1),
        int(n_O >= 2),
        int(n_O >= 3),
        int(n_SP >= 1),
        int(n_hal >= 1),
        int(el_cnt["CL"] >= 1),
        int(el_cnt["F"] >= 1),
        int(has_carbonyl),
        int(has_noncarb_dbl),
        int(has_triple),
        int(n_hbd >= 1),
        int(n_hbd >= 2),
        int(has_coc),
        int(has_amide),
        int(n_deg3 >= 2),
        int(n_deg3 >= 4),
        int(has_deg4),
        int(n_rot >= 2),
        int(n_rot >= 4),
        int(n >= 16),
        int(n >= 22),
        int(n_hetero * 4 >= n_C),
    ]
    assert len(vec) == 32
    return vec
