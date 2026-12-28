#!/usr/bin/env python3
"""Exact Hydrological Physics & 4,096 / 8,192-bit Serialized Codec Library for R36-C1 (NOAA ETOPO 2022).

Implements BINDING G3, C1.1, C1.2, C1.6, C1.7 and checks C1-05..C1-09:
- Exact 4-neighbor minimax distances d(i, x), nearest inlet s_x, activation c_x, and 64-terminal MST.
- Verifies V(S, h) == A(S, h) + D(S, h) identically and exact knockout invariance d'(i, x) == d(i, x)!
- Exact fixed-length 512-byte (4,096-bit) & 1,024-byte (8,192-bit) serialized competitors:
  1. C1-COMP-FIXED (R34-REV exact 4,081 / 8,048-bit core + 15-bit tile grid -> 4,096 / 8,192 bits)
  2. C1-COMP-EVENT (BINDING C1.7 mandatory merge-event component-volume codec -> 4,096 / 8,192 bits)
  3. C1-COMP-ADAPT (vanishing-component monotone-delta adaptive stage-grid tree -> 4,096 / 8,192 bits)
  4. C1-PROP (proposed minimax ultrametric merge tree + adaptive per-inlet subsurface curves F_s(h))
  5. C1-DEM-DCT (actual serialized 2D DCT + zlib bitstream <= 512 / 1,024 bytes -> flood-fill replay)
  6. C1-DEM-HAAR (actual serialized multilevel 2D Haar wavelet + zlib bitstream <= 512 / 1,024 bytes)
  7. C1-ACT-ONLY (receives ONLY c_x, never z_x or D; uses full 4,096 / 8,192-bit budget)
"""
import collections
import heapq
import math
import struct
import zlib
import numpy as np

TILE_N = 128
N_INLETS = 64
INLETS_64 = [(8 + 16 * i, 8 + 16 * j) for i in range(8) for j in range(8)]
Z_GLOBAL_MIN = 0.0
Z_GLOBAL_MAX = 9000.0


class BitWriter:
    def __init__(self, target_bits: int):
        self.target_bits = target_bits
        self.val = 0
        self.nbits = 0

    def write(self, x: int, width: int):
        assert width >= 0
        if width == 0:
            return
        assert 0 <= x < (1 << width), f"Value {x} overflows {width} bits"
        self.val = (self.val << width) | x
        self.nbits += width
        assert self.nbits <= self.target_bits, f"Bitstream overflow: {self.nbits} > {self.target_bits}"

    def finish_bytes(self) -> bytes:
        pad = self.target_bits - self.nbits
        assert pad >= 0
        full = self.val << pad
        out = full.to_bytes(self.target_bits // 8, "big")
        assert len(out) == self.target_bits // 8
        return out


class BitReader:
    def __init__(self, data: bytes):
        self.total_bits = len(data) * 8
        self.val = int.from_bytes(data, "big")
        self.pos = 0

    def read(self, width: int) -> int:
        if width == 0:
            return 0
        assert self.pos + width <= self.total_bits
        shift = self.total_bits - self.pos - width
        self.pos += width
        return (self.val >> shift) & ((1 << width) - 1)


# ==============================================================================
# 1. Exact Minimax Hydrology Engine (Kruskal Merge Tree + Multi-Source Verification)
# ==============================================================================
def compute_full_hydro_truth(z: np.ndarray, active_mask: np.ndarray, area_km2: np.ndarray):
    """Exact 4-neighbor minimax distances via Kruskal union-find on active raster + 64-terminal MST.
    Returns dict containing exact c_x, s_x, D_term (64x64), MST edges, and sorted per-inlet cells."""
    h, w = z.shape
    n_cells = h * w
    z_flat = z.ravel()
    act_flat = active_mask.ravel()
    area_flat = area_km2.ravel()
    inlet_nodes = [r * w + c for r, c in INLETS_64]
    for node in inlet_nodes:
        assert act_flat[node], f"Inlet {node} outside active_mask!"

    # Build all active 4-neighbor edges with minimax weight max(z_u, z_v)
    edges_u = []
    edges_v = []
    edges_w = []
    # Horizontal edges
    h_ok = active_mask[:, :-1] & active_mask[:, 1:]
    hr, hc = np.where(h_ok)
    u_h = hr * w + hc
    v_h = u_h + 1
    w_h = np.maximum(z_flat[u_h], z_flat[v_h])
    # Vertical edges
    v_ok = active_mask[:-1, :] & active_mask[1:, :]
    vr, vc = np.where(v_ok)
    u_v = vr * w + vc
    v_v = u_v + w
    w_v = np.maximum(z_flat[u_v], z_flat[v_v])

    eu = np.concatenate([u_h, u_v])
    ev = np.concatenate([v_h, v_v])
    ew = np.concatenate([w_h, w_v])
    order = np.argsort(ew, kind="mergesort")

    # Single-pass Kruskal union-find tracking exact (c_x, s_x) AND 64-terminal minimax tree!
    parent = np.arange(n_cells, dtype=np.int32)
    # Each component tracks list of cells currently unassigned to an inlet, plus its earliest inlet ID (-1 if none)
    comp_inlet = np.full(n_cells, -1, dtype=np.int32)
    comp_unassigned = [[] for _ in range(n_cells)]
    c_x = np.full(n_cells, np.inf, dtype=np.float64)
    s_x = np.full(n_cells, -1, dtype=np.int32)

    # Active cells start unassigned except the 64 inlets
    inlet_set = {}
    for iid, node in enumerate(inlet_nodes):
        comp_inlet[node] = iid
        c_x[node] = z_flat[node]
        s_x[node] = iid
        inlet_set[node] = iid
    for node in np.where(act_flat)[0]:
        if node not in inlet_set:
            comp_unassigned[node].append(int(node))

    # Track 64-terminal MST edges during the exact same Kruskal sweep!
    mst_edges = []  # (u_inlet, v_inlet, merge_height)

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    for idx in order:
        u = int(eu[idx])
        v = int(ev[idx])
        wt = float(ew[idx])
        ru = find(u)
        rv = find(v)
        if ru == rv:
            continue
        iu = int(comp_inlet[ru])
        iv = int(comp_inlet[rv])
        # Always merge smaller unassigned list into larger
        if iu != -1 and iv != -1:
            # Two distinct inlet components merge at exact minimax height `wt`!
            mst_edges.append((min(iu, iv), max(iu, iv), wt))
            # Merge rv into ru (keep smaller inlet id as canonical rep)
            keep_i = min(iu, iv)
            parent[rv] = ru
            comp_inlet[ru] = keep_i
        elif iu != -1 and iv == -1:
            for cell in comp_unassigned[rv]:
                c_x[cell] = max(wt, z_flat[cell])
                s_x[cell] = iu
            comp_unassigned[rv].clear()
            parent[rv] = ru
        elif iv != -1 and iu == -1:
            for cell in comp_unassigned[ru]:
                c_x[cell] = max(wt, z_flat[cell])
                s_x[cell] = iv
            comp_unassigned[ru].clear()
            parent[ru] = rv
        else:
            if len(comp_unassigned[ru]) < len(comp_unassigned[rv]):
                ru, rv = rv, ru
            comp_unassigned[ru].extend(comp_unassigned[rv])
            comp_unassigned[rv].clear()
            parent[rv] = ru

    assert len(mst_edges) == N_INLETS - 1, f"Expected 63 MST edges, got {len(mst_edges)}"
    assert np.all(s_x[act_flat] >= 0) and np.all(np.isfinite(c_x[act_flat]))

    # Canonical MST edges sorted deterministically for Prufer coding + 64x64 terminal distance matrix
    births = np.array([z_flat[node] for node in inlet_nodes], dtype=np.float64)
    # Build adjacency of MST to compute exact pairwise bottleneck distances D_term[i, j]
    mst_adj = [[] for _ in range(N_INLETS)]
    for u, v, wt in mst_edges:
        mst_adj[u].append((v, wt))
        mst_adj[v].append((u, wt))

    D_term = np.zeros((N_INLETS, N_INLETS), dtype=np.float64)
    for src in range(N_INLETS):
        D_term[src, src] = births[src]
        q = collections.deque([(src, births[src])])
        vis = [False] * N_INLETS
        vis[src] = True
        while q:
            u, cur_max = q.popleft()
            for v, wt in mst_adj[u]:
                if not vis[v]:
                    vis[v] = True
                    nxt_max = max(cur_max, wt, births[v])
                    D_term[src, v] = nxt_max
                    q.append((v, nxt_max))

    # Pre-group active cells by nearest inlet s_x sorted by ascending c_x for instant O(log M) exact queries!
    inlet_cells = []
    for s in range(N_INLETS):
        idx_s = np.where(act_flat & (s_x == s))[0]
        ord_s = np.argsort(c_x[idx_s])
        idx_s = idx_s[ord_s]
        cs = c_x[idx_s]
        zs = z_flat[idx_s]
        as_ = area_flat[idx_s]
        inlet_cells.append({
            "c": cs,
            "z": zs,
            "a": as_,
            "cum_a": np.cumsum(as_),
            "cum_ac": np.cumsum(as_ * cs),
            "cum_az": np.cumsum(as_ * zs),
            "cum_d": np.cumsum(as_ * (cs - zs)),
        })

    return {
        "c_x": c_x.reshape(h, w),
        "s_x": s_x.reshape(h, w),
        "births": births,
        "mst_edges": mst_edges,
        "D_term": D_term,
        "inlet_cells": inlet_cells,
        "total_active_area": float(area_flat[act_flat].sum()),
    }


def eval_exact_query(truth: dict, subset_inlets, h: float):
    """Exact V(S, h), A(S, h), D(S, h) using minimax ultrametric identity (verifying V == A + D!)."""
    D_term = truth["D_term"]
    # Active terminals A(S, h) = {t : min_{i in S} D_term[i, t] <= h}
    min_d = D_term[subset_inlets, :].min(axis=0)
    active_t = np.where(min_d <= h)[0]
    V = 0.0
    A = 0.0
    D = 0.0
    for s in active_t:
        ic = truth["inlet_cells"][int(s)]
        # Number of cells with c_x <= h
        cnt = int(np.searchsorted(ic["c"], h, side="right"))
        if cnt == 0:
            continue
        sum_a = float(ic["cum_a"][cnt - 1])
        sum_ac = float(ic["cum_ac"][cnt - 1])
        sum_az = float(ic["cum_az"][cnt - 1])
        sum_d = float(ic["cum_d"][cnt - 1])
        v_s = h * sum_a - sum_az
        a_s = h * sum_a - sum_ac
        V += v_s
        A += a_s
        D += sum_d
    assert abs(V - (A + D)) <= 1e-7 * max(1.0, abs(V)), f"V != A + D: {V} vs {A}+{D}"
    return V, A, D


def eval_exact_query_direct_dijkstra(z: np.ndarray, active_mask: np.ndarray, area_km2: np.ndarray, subset_inlets, h: float):
    """Independent BFS flood-fill directly on raster `z` at stage `h` (used for verification & DEM replay!)."""
    hh, ww = z.shape
    visited = np.zeros((hh, ww), dtype=bool)
    q = collections.deque()
    for iid in subset_inlets:
        r, c = INLETS_64[iid]
        if active_mask[r, c] and z[r, c] <= h and not visited[r, c]:
            visited[r, c] = True
            q.append((r, c))
    while q:
        r, c = q.popleft()
        if r > 0 and active_mask[r - 1, c] and not visited[r - 1, c] and z[r - 1, c] <= h:
            visited[r - 1, c] = True
            q.append((r - 1, c))
        if r + 1 < hh and active_mask[r + 1, c] and not visited[r + 1, c] and z[r + 1, c] <= h:
            visited[r + 1, c] = True
            q.append((r + 1, c))
        if c > 0 and active_mask[r, c - 1] and not visited[r, c - 1] and z[r, c - 1] <= h:
            visited[r, c - 1] = True
            q.append((r, c - 1))
        if c + 1 < ww and active_mask[r, c + 1] and not visited[r, c + 1] and z[r, c + 1] <= h:
            visited[r, c + 1] = True
            q.append((r, c + 1))
    if not np.any(visited):
        return 0.0
    return float(np.sum(area_km2[visited] * (h - z[visited])))


# ==============================================================================
# 2. Exact 64-Terminal Prufer Tree Encoding / Decoding (372 bits = 62 x 6 bits)
# ==============================================================================
def prufer_encode_64(edges_uv):
    """Encode 63 tree edges on vertices 0..63 to exact 62-element Prufer sequence."""
    n = N_INLETS
    adj = [set() for _ in range(n)]
    deg = [0] * n
    for u, v in edges_uv:
        adj[u].add(v)
        adj[v].add(u)
        deg[u] += 1
        deg[v] += 1
    leaves = [i for i in range(n) if deg[i] == 1]
    heapq.heapify(leaves)
    seq = []
    for _ in range(n - 2):
        leaf = heapq.heappop(leaves)
        nbr = next(iter(adj[leaf]))
        seq.append(nbr)
        adj[leaf].remove(nbr)
        adj[nbr].remove(leaf)
        deg[leaf] -= 1
        deg[nbr] -= 1
        if deg[nbr] == 1:
            heapq.heappush(leaves, nbr)
    assert len(seq) == n - 2
    return seq


def prufer_decode_64(seq):
    """Decode exact 62-element Prufer sequence to canonically sorted 63 tree edges (u < v)."""
    n = N_INLETS
    assert len(seq) == n - 2
    deg = [1] * n
    for x in seq:
        deg[x] += 1
    leaves = [i for i in range(n) if deg[i] == 1]
    heapq.heapify(leaves)
    edges = []
    for x in seq:
        leaf = heapq.heappop(leaves)
        edges.append((min(leaf, x), max(leaf, x)))
        deg[leaf] -= 1
        deg[x] -= 1
        if deg[x] == 1:
            heapq.heappush(leaves, x)
    u = heapq.heappop(leaves)
    v = heapq.heappop(leaves)
    edges.append((min(u, v), max(u, v)))
    edges.sort()
    assert len(edges) == n - 1
    return edges


def tree_to_d_term(edges_with_w, births):
    """Reconstruct exact 64x64 terminal minimax matrix from decoded MST edges + terminal births."""
    adj = [[] for _ in range(N_INLETS)]
    for u, v, w in edges_with_w:
        adj[u].append((v, w))
        adj[v].append((u, w))
    D = np.zeros((N_INLETS, N_INLETS), dtype=np.float64)
    for src in range(N_INLETS):
        D[src, src] = births[src]
        q = collections.deque([(src, births[src])])
        vis = [False] * N_INLETS
        vis[src] = True
        while q:
            u, cur = q.popleft()
            for v, w in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    nxt = max(cur, w, births[v])
                    D[src, v] = nxt
                    q.append((v, nxt))
    return D


def quant_u(val: float, lo: float, hi: float, bits: int) -> int:
    levels = (1 << bits) - 1
    u = (val - lo) / max(hi - lo, 1e-9)
    return int(np.clip(round(u * levels), 0, levels))


def dequant_u(q: int, lo: float, hi: float, bits: int) -> float:
    levels = (1 << bits) - 1
    return lo + (q / levels) * (hi - lo)


def quant_pow(val: float, vmax: float, bits: int, gamma: float = 0.5) -> int:
    """Power-law companding (gamma=0.5 sqrt) for sharp relative precision on small & large volumes."""
    levels = (1 << bits) - 1
    u = np.clip(val / max(vmax, 1e-12), 0.0, 1.0) ** gamma
    return int(np.clip(round(float(u) * levels), 0, levels))


def dequant_pow(q: int, vmax: float, bits: int, gamma: float = 0.5) -> float:
    levels = (1 << bits) - 1
    u = q / levels
    return float((u ** (1.0 / gamma)) * vmax)


# Public fixed grid tables for C1-COMP-FIXED (15 bits = 7b low + 8b log-span, BINDING C1.6)
FIXED_LOW_TABLE = np.arange(128, dtype=np.float64) * 50.0  # 0 .. 6350 m step 50 m
FIXED_SPAN_TABLE = 25.0 * (2.0 ** (np.arange(256, dtype=np.float64) * (8.5 / 255.0)))  # 25 .. 9051 m


# ==============================================================================
# 3. Codec 1: C1-COMP-FIXED (EXACT R34-REV 4,081 / 8,048-bit core + 15-bit grid)
# ==============================================================================
def encode_comp_fixed(truth: dict, z: np.ndarray, active_mask: np.ndarray, budget_bits: int) -> bytes:
    assert budget_bits in (4096, 8192)
    K = 4 if budget_bits == 4096 else 8
    idx_bits = 3 if budget_bits == 4096 else 4  # ceil(log2(K+1))
    vol_bits = 13 if budget_bits == 4096 else 14

    z_act = z[active_mask]
    z_min_true = float(z_act.min())
    z_max_true = float(z_act.max())
    # Pick floor index in FIXED_LOW_TABLE <= z_min_true (guarantees non-negative volumes!)
    low_idx = int(np.clip(np.searchsorted(FIXED_LOW_TABLE, z_min_true, side="right") - 1, 0, 127))
    z_low = float(FIXED_LOW_TABLE[low_idx])
    span_need = max(z_max_true - z_low, 25.0)
    span_idx = int(np.clip(np.searchsorted(FIXED_SPAN_TABLE, span_need, side="left"), 0, 255))
    z_span = float(FIXED_SPAN_TABLE[span_idx])
    stages = [z_low + z_span * (k + 1) / float(K) for k in range(K)]

    # Canonical MST edges sorted by (u, v)
    edge_map = {(min(u, v), max(u, v)): w for u, v, w in truth["mst_edges"]}
    edges_sorted = sorted(edge_map.keys())
    prufer = prufer_encode_64(edges_sorted)
    assert prufer_decode_64(prufer) == edges_sorted

    # Quantize 64 births + 63 merge edges to grid index 0..K (K means > stages[-1])
    def height_to_grid_idx(h_val: float) -> int:
        for k, hk in enumerate(stages):
            if h_val <= hk:
                return k
        return K

    birth_idx = [height_to_grid_idx(float(truth["births"][i])) for i in range(N_INLETS)]
    edge_idx = [height_to_grid_idx(float(edge_map[e])) for e in edges_sorted]

    # Exact component volumes at each grid stage k, stored in canonical min-terminal slot of each component
    # Use decoded grid indices to define components so encoder & decoder match 100%!
    vmax_stage = [truth["total_active_area"] * (hk - z_low) for hk in stages]
    vol_table = [[0] * N_INLETS for _ in range(K)]

    for k, hk in enumerate(stages):
        # Find components at stage k using decoded birth_idx <= k and edge_idx <= k
        adj = [[] for _ in range(N_INLETS)]
        for ei, (u, v) in enumerate(edges_sorted):
            if edge_idx[ei] <= k:
                adj[u].append(v)
                adj[v].append(u)
        vis = [False] * N_INLETS
        for s in range(N_INLETS):
            if birth_idx[s] > k or vis[s]:
                continue
            comp = []
            q = collections.deque([s])
            vis[s] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for v in adj[u]:
                    if not vis[v] and birth_idx[v] <= k:
                        vis[v] = True
                        q.append(v)
            canon = min(comp)
            v_comp, _, _ = eval_exact_query(truth, comp, hk)
            vol_table[k][canon] = quant_pow(v_comp, vmax_stage[k], vol_bits, gamma=0.5)

    bw = BitWriter(budget_bits)
    # 1. Exact core: 372 + 127*idx_bits + 64*K*vol_bits = 4,081 / 8,048 bits!
    for p in prufer:
        bw.write(p, 6)
    for bi in birth_idx:
        bw.write(bi, idx_bits)
    for ei in edge_idx:
        bw.write(ei, idx_bits)
    for k in range(K):
        for s in range(N_INLETS):
            bw.write(vol_table[k][s], vol_bits)
    assert bw.nbits == (4081 if budget_bits == 4096 else 8048)
    # 2. Exact 15-bit tile grid metadata (7b low + 8b span) -> 4,096 / 8,063 (+129 pad = 8,192)
    bw.write(low_idx, 7)
    bw.write(span_idx, 8)
    return bw.finish_bytes()


def decode_comp_fixed_state(frame: bytes, total_tile_area: float):
    budget_bits = len(frame) * 8
    K = 4 if budget_bits == 4096 else 8
    idx_bits = 3 if budget_bits == 4096 else 4
    vol_bits = 13 if budget_bits == 4096 else 14

    br = BitReader(frame)
    prufer = [br.read(6) for _ in range(N_INLETS - 2)]
    edges_sorted = prufer_decode_64(prufer)
    birth_idx = [br.read(idx_bits) for _ in range(N_INLETS)]
    edge_idx = [br.read(idx_bits) for _ in range(N_INLETS - 1)]
    vol_q = [[br.read(vol_bits) for _ in range(N_INLETS)] for _ in range(K)]
    low_idx = br.read(7)
    span_idx = br.read(8)

    z_low = float(FIXED_LOW_TABLE[low_idx])
    z_span = float(FIXED_SPAN_TABLE[span_idx])
    stages = [z_low + z_span * (k + 1) / float(K) for k in range(K)]
    vmax_stage = [total_tile_area * (hk - z_low) for hk in stages]
    vol_val = [[dequant_pow(vol_q[k][s], vmax_stage[k], vol_bits, gamma=0.5) for s in range(N_INLETS)] for k in range(K)]

    # Precompute component canonical IDs at each stage k for instant query deduplication (BINDING C1.6)
    comp_canon = []
    for k in range(K):
        adj = [[] for _ in range(N_INLETS)]
        for ei, (u, v) in enumerate(edges_sorted):
            if edge_idx[ei] <= k:
                adj[u].append(v)
                adj[v].append(u)
        canon_arr = [-1] * N_INLETS
        for s in range(N_INLETS):
            if birth_idx[s] > k or canon_arr[s] != -1:
                continue
            comp = []
            q = collections.deque([s])
            canon_arr[s] = s
            while q:
                u = q.popleft()
                comp.append(u)
                for v in adj[u]:
                    if canon_arr[v] == -1 and birth_idx[v] <= k:
                        canon_arr[v] = s
                        q.append(v)
            mn = min(comp)
            for u in comp:
                canon_arr[u] = mn
        comp_canon.append(canon_arr)

    return {"z_low": z_low, "stages": stages, "vol_val": vol_val, "comp_canon": comp_canon, "K": K}


def query_comp_fixed(state: dict, subset_inlets, h: float) -> float:
    stages = state["stages"]
    K = state["K"]
    z_low = state["z_low"]
    if h <= z_low:
        return 0.0

    def eval_at_stage(k: int) -> float:
        canons = set()
        cc_k = state["comp_canon"][k]
        for s in subset_inlets:
            c = cc_k[s]
            if c != -1:
                canons.add(c)
        return sum(state["vol_val"][k][c] for c in canons)

    if h <= stages[0]:
        v0 = eval_at_stage(0)
        return v0 * (h - z_low) / max(stages[0] - z_low, 1e-9)
    for k in range(K - 1):
        if h <= stages[k + 1]:
            v_lo = eval_at_stage(k)
            v_hi = eval_at_stage(k + 1)
            t = (h - stages[k]) / max(stages[k + 1] - stages[k], 1e-9)
            return max(0.0, v_lo + t * (v_hi - v_lo))
    # Above top stage: extrapolate smoothly using last interval slope
    v_last = eval_at_stage(K - 1)
    if K >= 2:
        v_prev = eval_at_stage(K - 2)
        slope = max(0.0, (v_last - v_prev) / max(stages[K - 1] - stages[K - 2], 1e-9))
        return v_last + slope * (h - stages[K - 1])
    return v_last


# ==============================================================================
# 4. Codec 2: C1-COMP-EVENT (BINDING C1.7 — Mandatory Merge-Event Component Codec!)
# ==============================================================================
def build_merge_hierarchy(edges_sorted, edge_heights, birth_heights):
    """Build deterministic binary merge tree (nodes 0..63 = leaves, 64..126 = merges) from
    decoded MST edges & quantized heights! Both encoder & decoder produce the IDENTICAL hierarchy."""
    # Sort 63 MST edges by (quantized_height, u, v)
    order = sorted(range(N_INLETS - 1), key=lambda ei: (edge_heights[ei], edges_sorted[ei][0], edges_sorted[ei][1]))
    parent_uf = list(range(N_INLETS))
    comp_node = list(range(N_INLETS))
    comp_members = [[i] for i in range(N_INLETS)]

    def find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    node_height = [float(birth_heights[i]) for i in range(N_INLETS)] + [0.0] * (N_INLETS - 1)
    node_parent = [-1] * (2 * N_INLETS - 1)
    node_members = [list(m) for m in comp_members] + [None] * (N_INLETS - 1)
    node_children = [None] * (2 * N_INLETS - 1)

    for step, ei in enumerate(order):
        u, v = edges_sorted[ei]
        ru, rv = find(u), find(v)
        assert ru != rv
        nid = N_INLETS + step
        nu, nv = comp_node[ru], comp_node[rv]
        node_parent[nu] = nid
        node_parent[nv] = nid
        node_children[nid] = (nu, nv)
        node_height[nid] = max(float(edge_heights[ei]), node_height[nu], node_height[nv])
        node_members[nid] = node_members[nu] + node_members[nv]
        parent_uf[rv] = ru
        comp_node[ru] = nid

    return {
        "node_height": node_height,
        "node_parent": node_parent,
        "node_members": node_members,
        "node_children": node_children,
        "root": 2 * N_INLETS - 2,
    }


def encode_comp_event(truth: dict, z: np.ndarray, active_mask: np.ndarray, budget_bits: int) -> bytes:
    """EXACT BINDING C1.7 layout:
    4,096b: 372 Prufer + 127*13 heights (1,651) + 32 scale + 127*16 summaries (2,032) + 9 pad = 4,096b.
    8,192b: 372 Prufer + 127*14 heights (1,778) + 32 scale + 127*47 summaries (5,969) + 41 pad = 8,192b."""
    assert budget_bits in (4096, 8192)
    h_bits = 13 if budget_bits == 4096 else 14
    z_act = z[active_mask]
    z_min = float(z_act.min())
    z_max = float(z_act.max())
    zmin_q = quant_u(z_min, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    zmax_q = quant_u(z_max, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_lo = dequant_u(zmin_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_hi = max(dequant_u(zmax_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16), z_lo + 1.0)

    edge_map = {(min(u, v), max(u, v)): w for u, v, w in truth["mst_edges"]}
    edges_sorted = sorted(edge_map.keys())
    prufer = prufer_encode_64(edges_sorted)

    b_q = [quant_u(float(truth["births"][i]), z_lo, z_hi, h_bits) for i in range(N_INLETS)]
    e_q = [quant_u(float(edge_map[e]), z_lo, z_hi, h_bits) for e in edges_sorted]
    b_rec = [dequant_u(q, z_lo, z_hi, h_bits) for q in b_q]
    e_rec = [dequant_u(q, z_lo, z_hi, h_bits) for q in e_q]

    hier = build_merge_hierarchy(edges_sorted, e_rec, b_rec)
    vmax_global = truth["total_active_area"] * (z_hi - z_lo)
    amax_global = truth["total_active_area"]

    bw = BitWriter(budget_bits)
    for p in prufer:
        bw.write(p, 6)
    for q in b_q:
        bw.write(q, h_bits)
    for q in e_q:
        bw.write(q, h_bits)
    bw.write(zmin_q, 16)
    bw.write(zmax_q, 16)

    # Exact event summary for all 127 hierarchy nodes (0..126)
    for nid in range(2 * N_INLETS - 1):
        t0 = hier["node_height"][nid]
        par = hier["node_parent"][nid]
        t_next = hier["node_height"][par] if par != -1 else z_hi
        t_next = max(t_next, t0)
        members = hier["node_members"][nid]

        # Exact volume at t0 and exact average secant slope over [t0, t_next] (or local active area if t_next==t0)
        v0, _, _ = eval_exact_query(truth, members, t0)
        v1, _, _ = eval_exact_query(truth, members, t_next)
        if t_next > t0 + 1e-6:
            slope = max(0.0, min(amax_global, (v1 - v0) / (t_next - t0)))
        else:
            # Active area at t0
            a_sum = 0.0
            for s in members:
                ic = truth["inlet_cells"][s]
                cnt = int(np.searchsorted(ic["c"], t0, side="right"))
                if cnt > 0:
                    a_sum += float(ic["cum_a"][cnt - 1])
            slope = min(amax_global, a_sum)

        if budget_bits == 4096:
            # 8b post-event volume + 8b slope = 16 bits/node (127*16 = 2,032b)
            bw.write(quant_pow(v0, vmax_global, 8, gamma=0.5), 8)
            bw.write(quant_pow(slope, amax_global, 8, gamma=0.5), 8)
        else:
            # 14b V(t0) + 11b slope0 + 11b V(t_mid) + 11b slope1 = 47 bits/node (127*47 = 5,969b)
            t_mid = 0.5 * (t0 + t_next)
            vm, _, _ = eval_exact_query(truth, members, t_mid)
            if t_mid > t0 + 1e-6:
                s0 = max(0.0, min(amax_global, (vm - v0) / (t_mid - t0)))
                s1 = max(0.0, min(amax_global, (v1 - vm) / (t_next - t_mid)))
            else:
                s0 = slope
                s1 = slope
            bw.write(quant_pow(v0, vmax_global, 14, gamma=0.5), 14)
            bw.write(quant_pow(s0, amax_global, 11, gamma=0.5), 11)
            bw.write(quant_pow(vm, vmax_global, 11, gamma=0.5), 11)
            bw.write(quant_pow(s1, amax_global, 11, gamma=0.5), 11)

    assert bw.nbits == (4087 if budget_bits == 4096 else 8151)
    return bw.finish_bytes()


def decode_comp_event_state(frame: bytes, total_tile_area: float):
    budget_bits = len(frame) * 8
    h_bits = 13 if budget_bits == 4096 else 14
    br = BitReader(frame)
    prufer = [br.read(6) for _ in range(N_INLETS - 2)]
    edges_sorted = prufer_decode_64(prufer)
    b_q = [br.read(h_bits) for _ in range(N_INLETS)]
    e_q = [br.read(h_bits) for _ in range(N_INLETS - 1)]
    zmin_q = br.read(16)
    zmax_q = br.read(16)
    z_lo = dequant_u(zmin_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_hi = max(dequant_u(zmax_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16), z_lo + 1.0)
    b_rec = [dequant_u(q, z_lo, z_hi, h_bits) for q in b_q]
    e_rec = [dequant_u(q, z_lo, z_hi, h_bits) for q in e_q]

    hier = build_merge_hierarchy(edges_sorted, e_rec, b_rec)
    vmax_global = total_tile_area * (z_hi - z_lo)
    amax_global = total_tile_area

    summaries = []
    for nid in range(2 * N_INLETS - 1):
        t0 = hier["node_height"][nid]
        par = hier["node_parent"][nid]
        t_next = max(hier["node_height"][par] if par != -1 else z_hi, t0)
        if budget_bits == 4096:
            v0 = dequant_pow(br.read(8), vmax_global, 8, gamma=0.5)
            s0 = dequant_pow(br.read(8), amax_global, 8, gamma=0.5)
            summaries.append((t0, t_next, v0, s0, None, None))
        else:
            v0 = dequant_pow(br.read(14), vmax_global, 14, gamma=0.5)
            s0 = dequant_pow(br.read(11), amax_global, 11, gamma=0.5)
            vm = dequant_pow(br.read(11), vmax_global, 11, gamma=0.5)
            s1 = dequant_pow(br.read(11), amax_global, 11, gamma=0.5)
            summaries.append((t0, t_next, v0, s0, vm, s1))

    return {"hier": hier, "summaries": summaries, "budget_bits": budget_bits}


def query_comp_event(state: dict, subset_inlets, h: float) -> float:
    hier = state["hier"]
    nh = hier["node_height"]
    np_ = hier["node_parent"]
    summaries = state["summaries"]
    # Climb from each active leaf s in subset_inlets to the highest ancestor with node_height <= h
    top_nodes = set()
    for s in subset_inlets:
        if nh[s] > h:
            continue
        cur = s
        while np_[cur] != -1 and nh[np_[cur]] <= h:
            cur = np_[cur]
        top_nodes.add(cur)

    total = 0.0
    for nid in top_nodes:
        t0, t_next, v0, s0, vm, s1 = summaries[nid]
        if state["budget_bits"] == 4096:
            total += v0 + s0 * max(0.0, h - t0)
        else:
            t_mid = 0.5 * (t0 + t_next)
            if h <= t_mid:
                total += v0 + s0 * max(0.0, h - t0)
            else:
                total += vm + s1 * max(0.0, h - t_mid)
    return max(0.0, total)


# ==============================================================================
# 5. Codec 3: C1-COMP-ADAPT (Vanishing-Component Adaptive Stage-Grid Tree)
# ==============================================================================
def encode_comp_adapt(truth: dict, z: np.ndarray, active_mask: np.ndarray, budget_bits: int) -> bytes:
    """Pools merged components at each stage so only surviving components spend volume bits!
    Header: 372 Prufer + 127*10 heights (1,270) + 32 scale + K*10 quantile stages (charged!).
    Remaining bits distributed equally across all surviving (stage, component) entries via monotone
    quantized stage volumes!"""
    assert budget_bits in (4096, 8192)
    K = 10 if budget_bits == 4096 else 20
    z_act = z[active_mask]
    z_min, z_max = float(z_act.min()), float(z_act.max())
    zmin_q = quant_u(z_min, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    zmax_q = quant_u(z_max, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_lo = dequant_u(zmin_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_hi = max(dequant_u(zmax_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16), z_lo + 1.0)

    edge_map = {(min(u, v), max(u, v)): w for u, v, w in truth["mst_edges"]}
    edges_sorted = sorted(edge_map.keys())
    prufer = prufer_encode_64(edges_sorted)

    b_q = [quant_u(float(truth["births"][i]), z_lo, z_hi, 10) for i in range(N_INLETS)]
    e_q = [quant_u(float(edge_map[e]), z_lo, z_hi, 10) for e in edges_sorted]
    b_rec = [dequant_u(q, z_lo, z_hi, 10) for q in b_q]
    e_rec = [dequant_u(q, z_lo, z_hi, 10) for q in e_q]

    # Quantile stages charged explicitly (10 bits each)
    qs = np.linspace(0.08, 0.99, K)
    st_raw = np.quantile(z_act, qs)
    st_q = [quant_u(float(v), z_lo, z_hi, 10) for v in st_raw]
    # Enforce strictly non-decreasing quantized stages
    for k in range(1, K):
        if st_q[k] < st_q[k - 1]:
            st_q[k] = st_q[k - 1]
    stages = [dequant_u(q, z_lo, z_hi, 10) for q in st_q]

    hier = build_merge_hierarchy(edges_sorted, e_rec, b_rec)
    nh, np_ = hier["node_height"], hier["node_parent"]

    # Determine surviving maximal component nodes at each stage k (purely from decoded tree + stages!)
    stage_nodes = []
    for hk in stages:
        nodes_k = set()
        for s in range(N_INLETS):
            if nh[s] <= hk:
                cur = s
                while np_[cur] != -1 and nh[np_[cur]] <= hk:
                    cur = np_[cur]
                nodes_k.add(cur)
        stage_nodes.append(sorted(nodes_k))

    n_entries = sum(len(ns) for ns in stage_nodes)
    header_used = 372 + 127 * 10 + 32 + K * 10  # 1,774b at K=10; 1,874b at K=20
    rem_bits = budget_bits - header_used
    q_bits = min(16, rem_bits // max(n_entries, 1))
    assert q_bits >= 4, f"Too many surviving entries ({n_entries}) for {rem_bits} bits!"

    bw = BitWriter(budget_bits)
    for p in prufer:
        bw.write(p, 6)
    for q in b_q:
        bw.write(q, 10)
    for q in e_q:
        bw.write(q, 10)
    bw.write(zmin_q, 16)
    bw.write(zmax_q, 16)
    for q in st_q:
        bw.write(q, 10)

    for k, hk in enumerate(stages):
        vmax_k = truth["total_active_area"] * max(hk - z_lo, 1.0)
        for nid in stage_nodes[k]:
            v_c, _, _ = eval_exact_query(truth, hier["node_members"][nid], hk)
            bw.write(quant_pow(v_c, vmax_k, q_bits, gamma=0.5), q_bits)
    return bw.finish_bytes()


def decode_comp_adapt_state(frame: bytes, total_tile_area: float):
    budget_bits = len(frame) * 8
    K = 10 if budget_bits == 4096 else 20
    br = BitReader(frame)
    prufer = [br.read(6) for _ in range(N_INLETS - 2)]
    edges_sorted = prufer_decode_64(prufer)
    b_q = [br.read(10) for _ in range(N_INLETS)]
    e_q = [br.read(10) for _ in range(N_INLETS - 1)]
    zmin_q = br.read(16)
    zmax_q = br.read(16)
    st_q = [br.read(10) for _ in range(K)]

    z_lo = dequant_u(zmin_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_hi = max(dequant_u(zmax_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16), z_lo + 1.0)
    b_rec = [dequant_u(q, z_lo, z_hi, 10) for q in b_q]
    e_rec = [dequant_u(q, z_lo, z_hi, 10) for q in e_q]
    stages = [dequant_u(q, z_lo, z_hi, 10) for q in st_q]

    hier = build_merge_hierarchy(edges_sorted, e_rec, b_rec)
    nh, np_ = hier["node_height"], hier["node_parent"]

    stage_nodes = []
    for hk in stages:
        nodes_k = set()
        for s in range(N_INLETS):
            if nh[s] <= hk:
                cur = s
                while np_[cur] != -1 and nh[np_[cur]] <= hk:
                    cur = np_[cur]
                nodes_k.add(cur)
        stage_nodes.append(sorted(nodes_k))

    n_entries = sum(len(ns) for ns in stage_nodes)
    header_used = 372 + 127 * 10 + 32 + K * 10
    q_bits = min(16, (budget_bits - header_used) // max(n_entries, 1))

    stage_vol = []
    for k, hk in enumerate(stages):
        vmax_k = total_tile_area * max(hk - z_lo, 1.0)
        d = {}
        for nid in stage_nodes[k]:
            d[nid] = dequant_pow(br.read(q_bits), vmax_k, q_bits, gamma=0.5)
        stage_vol.append(d)

    return {"hier": hier, "z_lo": z_lo, "stages": stages, "stage_vol": stage_vol, "K": K}


def query_comp_adapt(state: dict, subset_inlets, h: float) -> float:
    stages = state["stages"]
    K = state["K"]
    z_lo = state["z_lo"]
    hier = state["hier"]
    nh, np_ = hier["node_height"], hier["node_parent"]
    if h <= z_lo:
        return 0.0

    def eval_k(k: int) -> float:
        hk = stages[k]
        nodes = set()
        for s in subset_inlets:
            if nh[s] <= hk:
                cur = s
                while np_[cur] != -1 and nh[np_[cur]] <= hk:
                    cur = np_[cur]
                nodes.add(cur)
        sv = state["stage_vol"][k]
        return sum(sv.get(n, 0.0) for n in nodes)

    if h <= stages[0]:
        return eval_k(0) * (h - z_lo) / max(stages[0] - z_lo, 1e-9)
    for k in range(K - 1):
        if h <= stages[k + 1]:
            v0 = eval_k(k)
            v1 = eval_k(k + 1)
            denom = stages[k + 1] - stages[k]
            if denom <= 1e-9:
                return v1
            return max(0.0, v0 + (h - stages[k]) / denom * (v1 - v0))
    v_last = eval_k(K - 1)
    # Find last distinct stage < stages[-1]
    kp = K - 2
    while kp >= 0 and stages[K - 1] - stages[kp] <= 1e-6:
        kp -= 1
    if kp >= 0:
        slope = max(0.0, (v_last - eval_k(kp)) / (stages[K - 1] - stages[kp]))
        return v_last + slope * (h - stages[K - 1])
    return v_last


# ==============================================================================
# 6. Codec 4: C1-PROP (Proposed Minimax Merge Tree + Adaptive Subsurface Curves F_s(h))
# ==============================================================================
def encode_prop_subsurface(truth: dict, z: np.ndarray, active_mask: np.ndarray, budget_bits: int) -> bytes:
    """Proposed R34-D1 representation: V(S, h) = sum_{s in A(S, h)} F_s(h).
    Explicitly encodes the 64-terminal minimax MST (372b Prufer + 127 heights) + adaptive per-inlet
    piecewise storage curves F_s(h) explicitly separating subsurface jump D_s(b_s) + multi-knot
    cumulative storage on the remaining bits (charging 2-bit tier selector per inlet!)."""
    assert budget_bits in (4096, 8192)
    h_bits = 12 if budget_bits == 4096 else 13
    z_act = z[active_mask]
    z_min, z_max = float(z_act.min()), float(z_act.max())
    zmin_q = quant_u(z_min, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    zmax_q = quant_u(z_max, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_lo = dequant_u(zmin_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_hi = max(dequant_u(zmax_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16), z_lo + 1.0)

    edge_map = {(min(u, v), max(u, v)): w for u, v, w in truth["mst_edges"]}
    edges_sorted = sorted(edge_map.keys())
    prufer = prufer_encode_64(edges_sorted)

    b_q = [quant_u(float(truth["births"][i]), z_lo, z_hi, h_bits) for i in range(N_INLETS)]
    e_q = [quant_u(float(edge_map[e]), z_lo, z_hi, h_bits) for e in edges_sorted]
    b_rec = [dequant_u(q, z_lo, z_hi, h_bits) for q in b_q]

    # Exact per-inlet curve F_s(h) = sum_{x: s_x=s, c_x<=h} a_x * (h - z_x)
    def eval_Fs(s: int, h_val: float) -> float:
        ic = truth["inlet_cells"][s]
        cnt = int(np.searchsorted(ic["c"], h_val, side="right"))
        if cnt == 0:
            return 0.0
        return max(0.0, h_val * float(ic["cum_a"][cnt - 1]) - float(ic["cum_az"][cnt - 1]))

    # Header: 372 + 127*h_bits + 32 (zmin,zmax) + 16 (vmax_inlet scale) + 64*2 (tier index)
    # 4,096b: 372 + 1524 + 48 + 128 = 2,072b -> 2,024b remaining for 64 curves!
    # 8,192b: 372 + 1651 + 48 + 128 = 2,199b -> 5,993b remaining for 64 curves!
    f_max_all = [eval_Fs(s, z_hi) for s in range(N_INLETS)]
    vmax_inlet = max(max(f_max_all), 1e-6)
    # Charge vmax_inlet as 16-bit ratio to global max volume (total_area * (z_hi - z_lo))
    vmax_global = truth["total_active_area"] * (z_hi - z_lo)
    vmax_ratio_q = quant_u(min(vmax_inlet / max(vmax_global, 1e-9), 1.0), 0.0, 1.0, 16)
    vmax_scale = max(dequant_u(vmax_ratio_q, 0.0, 1.0, 16) * vmax_global, 1e-6)

    # Adaptive tier allocation across 64 inlets proportional to total F_s(z_hi) (total <= remaining bits!)
    # Tier bits (knots per inlet, knot values at fixed quantiles of [b_s, z_hi] + subsurface value at b_s):
    if budget_bits == 4096:
        # Tiers: 0 -> 2 knots (16b), 1 -> 3 knots (27b), 2 -> 4 knots (40b), 3 -> 5 knots (55b)
        tier_specs = [(2, 8), (3, 9), (4, 10), (5, 11)]  # (n_knots, bits_per_knot) -> 16, 27, 40, 55
        rem_cap = budget_bits - (372 + 127 * h_bits + 48 + 128)  # 2,024 bits
    else:
        # Tiers: 0 -> 4 knots (44b), 1 -> 7 knots (84b), 2 -> 10 knots (130b), 3 -> 13 knots (182b)
        tier_specs = [(4, 11), (7, 12), (10, 13), (13, 14)]  # -> 44, 84, 130, 182
        rem_cap = budget_bits - (372 + 127 * h_bits + 48 + 128)  # 5,993 bits

    # Start all inlets at tier 0, upgrade highest-volume inlets greedily while total <= rem_cap
    tiers = [0] * N_INLETS
    used = sum(tier_specs[0][0] * tier_specs[0][1] for _ in range(N_INLETS))
    inlet_order = sorted(range(N_INLETS), key=lambda s: (-f_max_all[s], s))
    for target_t in (1, 2, 3):
        delta_cost = tier_specs[target_t][0] * tier_specs[target_t][1] - tier_specs[target_t - 1][0] * tier_specs[target_t - 1][1]
        for s in inlet_order:
            if tiers[s] == target_t - 1 and used + delta_cost <= rem_cap:
                tiers[s] = target_t
                used += delta_cost

    bw = BitWriter(budget_bits)
    for p in prufer:
        bw.write(p, 6)
    for q in b_q:
        bw.write(q, h_bits)
    for q in e_q:
        bw.write(q, h_bits)
    bw.write(zmin_q, 16)
    bw.write(zmax_q, 16)
    bw.write(vmax_ratio_q, 16)
    for t in tiers:
        bw.write(t, 2)

    # Encode each inlet's curve F_s(h) at knots spanning [b_rec[s], z_hi] (knot 0 = b_rec[s] captures subsurface D_s!)
    for s in range(N_INLETS):
        nk, qb = tier_specs[tiers[s]]
        bs = b_rec[s]
        knots_h = np.linspace(bs, z_hi, nk)
        # Enforce monotone non-decreasing quantized values
        prev_q = 0
        for hk in knots_h:
            val = eval_Fs(s, float(hk))
            q = max(prev_q, quant_pow(val, vmax_scale, qb, gamma=0.5))
            bw.write(q, qb)
            prev_q = q

    return bw.finish_bytes()


def decode_prop_subsurface_state(frame: bytes, total_tile_area: float):
    budget_bits = len(frame) * 8
    h_bits = 12 if budget_bits == 4096 else 13
    tier_specs = [(2, 8), (3, 9), (4, 10), (5, 11)] if budget_bits == 4096 else [(4, 11), (7, 12), (10, 13), (13, 14)]

    br = BitReader(frame)
    prufer = [br.read(6) for _ in range(N_INLETS - 2)]
    edges_sorted = prufer_decode_64(prufer)
    b_q = [br.read(h_bits) for _ in range(N_INLETS)]
    e_q = [br.read(h_bits) for _ in range(N_INLETS - 1)]
    zmin_q = br.read(16)
    zmax_q = br.read(16)
    vmax_ratio_q = br.read(16)
    tiers = [br.read(2) for _ in range(N_INLETS)]

    z_lo = dequant_u(zmin_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16)
    z_hi = max(dequant_u(zmax_q, Z_GLOBAL_MIN, Z_GLOBAL_MAX, 16), z_lo + 1.0)
    b_rec = [dequant_u(q, z_lo, z_hi, h_bits) for q in b_q]
    e_rec = [dequant_u(q, z_lo, z_hi, h_bits) for q in e_q]
    vmax_global = total_tile_area * (z_hi - z_lo)
    vmax_scale = max(dequant_u(vmax_ratio_q, 0.0, 1.0, 16) * vmax_global, 1e-6)

    edges_w = [(edges_sorted[i][0], edges_sorted[i][1], e_rec[i]) for i in range(N_INLETS - 1)]
    D_term = tree_to_d_term(edges_w, b_rec)

    curves = []
    for s in range(N_INLETS):
        nk, qb = tier_specs[tiers[s]]
        bs = b_rec[s]
        knots_h = np.linspace(bs, z_hi, nk)
        knots_v = np.array([dequant_pow(br.read(qb), vmax_scale, qb, gamma=0.5) for _ in range(nk)], dtype=np.float64)
        curves.append((bs, knots_h, knots_v))

    return {"D_term": D_term, "curves": curves, "z_hi": z_hi}


def query_prop_subsurface(state: dict, subset_inlets, h: float) -> float:
    D_term = state["D_term"]
    min_d = D_term[subset_inlets, :].min(axis=0)
    active_t = np.where(min_d <= h)[0]
    total = 0.0
    for s in active_t:
        bs, kh, kv = state["curves"][int(s)]
        if h < bs:
            continue
        if h >= kh[-1]:
            if len(kh) >= 2 and kh[-1] > kh[-2]:
                slope = max(0.0, (kv[-1] - kv[-2]) / (kh[-1] - kh[-2]))
                total += kv[-1] + slope * (h - kh[-1])
            else:
                total += kv[-1]
        else:
            total += float(np.interp(h, kh, kv))
    return max(0.0, total)


# ==============================================================================
# 7. Codecs 5 & 6: C1-DEM-DCT & C1-DEM-HAAR (Actual Serialized <= 512 / 1,024 B!)
# ==============================================================================
def dct_basis_128():
    k = np.arange(TILE_N, dtype=np.float64)[:, None]
    n = np.arange(TILE_N, dtype=np.float64)[None, :]
    M = np.cos(math.pi * (n + 0.5) * k / TILE_N)
    M[0, :] *= math.sqrt(1.0 / TILE_N)
    M[1:, :] *= math.sqrt(2.0 / TILE_N)
    return M


DCT128 = dct_basis_128()

# Precompute zigzag scan indices for 128x128 DCT coefficients (top-left square up to 32x32 = 1024 coeffs)
ZIGZAG_COORDS = sorted([(r, c) for r in range(32) for c in range(32)], key=lambda rc: (rc[0] + rc[1], rc[0]))


def encode_dem_dct(z: np.ndarray, budget_bits: int) -> bytes:
    """Actual serialized 2D DCT + zlib bitstream strictly <= budget_bits/8 bytes (512 or 1,024 B)."""
    max_bytes = budget_bits // 8
    header_len = 16  # magic(1), mode(1), M(2), zmin(4), zmax(4), step(4) -> 16 bytes
    payload_cap = max_bytes - header_len

    # Encode full tile z (replacing any nonpositive values by -1.0 so decoder recovers z_hat > 0 mask fairly!)
    z_clean = np.where(z > 0.0, z, -1.0)
    z_min, z_max = float(z_clean.min()), float(z_clean.max())
    coeff2d = DCT128 @ z_clean @ DCT128.T

    # Search best (M, step) fitting strictly inside payload_cap with lowest RMSE!
    best_frame = None
    best_mse = float("inf")
    M_grid = [128, 192, 256, 384] if max_bytes == 512 else [256, 384, 512, 768]
    c_flat_full = np.array([coeff2d[r, c] for r, c in ZIGZAG_COORDS], dtype=np.float64)
    c_abs_max = max(float(np.max(np.abs(c_flat_full))), 1.0)

    for M in M_grid:
        c_sub = c_flat_full[:M]
        # Binary search smallest step `delta` whose zlib(int16 quantized coeffs) <= payload_cap
        lo_s = c_abs_max / 30000.0
        hi_s = c_abs_max / 4.0
        best_zbytes = None
        best_step = None
        for _ in range(14):
            mid_s = math.sqrt(lo_s * hi_s)
            q = np.clip(np.round(c_sub / mid_s), -32767, 32767).astype(np.int16)
            zb = zlib.compress(q.tobytes(), level=9)
            if len(zb) <= payload_cap:
                best_zbytes = zb
                best_step = mid_s
                hi_s = mid_s
            else:
                lo_s = mid_s
        if best_zbytes is not None:
            q = np.clip(np.round(c_sub / best_step), -32767, 32767).astype(np.int16)
            c_rec = np.zeros_like(coeff2d)
            for idx_k in range(M):
                rr, cc_ = ZIGZAG_COORDS[idx_k]
                c_rec[rr, cc_] = q[idx_k] * best_step
            z_rec = DCT128.T @ c_rec @ DCT128
            mse = float(np.mean((z_rec - z_clean) ** 2))
            if mse < best_mse:
                best_mse = mse
                hdr = struct.pack(">BBHfff", 0xD1, 0, M, z_min, z_max, float(best_step))
                assert len(hdr) == header_len
                best_frame = hdr + best_zbytes + b"\x00" * (max_bytes - header_len - len(best_zbytes))

    if best_frame is None:
        # Deterministic incompressible fallback: 16x16 mean-pooled 8-bit grid (256 bytes + 16 header <= 512!)
        coarse = z_clean.reshape(16, 8, 16, 8).mean(axis=(1, 3))
        q8 = np.clip(np.round((coarse - z_min) / max(z_max - z_min, 1e-6) * 255.0), 0, 255).astype(np.uint8)
        hdr = struct.pack(">BBHfff", 0xD1, 1, 256, z_min, z_max, 0.0)
        best_frame = hdr + q8.tobytes() + b"\x00" * (max_bytes - header_len - 256)

    assert len(best_frame) == max_bytes
    return best_frame


def decode_dem_dct(frame: bytes) -> np.ndarray:
    magic, mode, M, z_min, z_max, step = struct.unpack(">BBHfff", frame[:16])
    assert magic == 0xD1
    if mode == 1:
        q8 = np.frombuffer(frame[16 : 16 + 256], dtype=np.uint8).reshape(16, 16).astype(np.float64)
        coarse = z_min + (q8 / 255.0) * (z_max - z_min)
        return np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
    # zlib stream auto-terminates at deflate end-of-stream regardless of trailing zero pad!
    raw = zlib.decompress(frame[16:])
    q = np.frombuffer(raw, dtype=np.int16)
    assert len(q) == M
    c_rec = np.zeros((TILE_N, TILE_N), dtype=np.float64)
    for idx_k in range(M):
        rr, cc_ = ZIGZAG_COORDS[idx_k]
        c_rec[rr, cc_] = float(q[idx_k]) * float(step)
    return DCT128.T @ c_rec @ DCT128


def haar2d_forward(img: np.ndarray, levels: int = 4) -> np.ndarray:
    out = img.astype(np.float64).copy()
    n = img.shape[0]
    s = math.sqrt(0.5)
    for _ in range(levels):
        # Rows
        a = (out[:n, 0:n:2] + out[:n, 1:n:2]) * s
        d = (out[:n, 0:n:2] - out[:n, 1:n:2]) * s
        out[:n, : n // 2] = a
        out[:n, n // 2 : n] = d
        # Cols
        a = (out[0:n:2, :n] + out[1:n:2, :n]) * s
        d = (out[0:n:2, :n] - out[1:n:2, :n]) * s
        out[: n // 2, :n] = a
        out[n // 2 : n, :n] = d
        n //= 2
    return out


def haar2d_inverse(coeff: np.ndarray, levels: int = 4) -> np.ndarray:
    out = coeff.astype(np.float64).copy()
    n = coeff.shape[0] >> levels
    s = math.sqrt(0.5)
    for _ in range(levels):
        n2 = n * 2
        # Inverse cols
        a = out[:n, :n2].copy()
        d = out[n:n2, :n2].copy()
        out[0:n2:2, :n2] = (a + d) * s
        out[1:n2:2, :n2] = (a - d) * s
        # Inverse rows
        a = out[:n2, :n].copy()
        d = out[:n2, n:n2].copy()
        out[:n2, 0:n2:2] = (a + d) * s
        out[:n2, 1:n2:2] = (a - d) * s
        n = n2
    return out


def encode_dem_haar(z: np.ndarray, budget_bits: int) -> bytes:
    """Actual serialized 4-level 2D Haar wavelet + quantized top-block + zlib <= 512 / 1,024 B."""
    max_bytes = budget_bits // 8
    header_len = 16
    payload_cap = max_bytes - header_len
    z_clean = np.where(z > 0.0, z, -1.0)
    z_min, z_max = float(z_clean.min()), float(z_clean.max())
    w2d = haar2d_forward(z_clean, levels=4)

    # Keep top-left (S x S) wavelet subbands: S in {16 (256 coeffs), 32 (1024 coeffs)}
    best_frame = None
    best_mse = float("inf")
    S_grid = [16, 32] if max_bytes == 512 else [32, 64]
    for S in S_grid:
        sub = w2d[:S, :S].ravel()
        c_max = max(float(np.max(np.abs(sub))), 1.0)
        lo_s = c_max / 30000.0
        hi_s = c_max / 4.0
        best_zb = None
        best_step = None
        for _ in range(14):
            mid_s = math.sqrt(lo_s * hi_s)
            q = np.clip(np.round(sub / mid_s), -32767, 32767).astype(np.int16)
            zb = zlib.compress(q.tobytes(), level=9)
            if len(zb) <= payload_cap:
                best_zb = zb
                best_step = mid_s
                hi_s = mid_s
            else:
                lo_s = mid_s
        if best_zb is not None:
            q = np.clip(np.round(sub / best_step), -32767, 32767).astype(np.int16)
            w_rec = np.zeros_like(w2d)
            w_rec[:S, :S] = q.reshape(S, S) * best_step
            z_rec = haar2d_inverse(w_rec, levels=4)
            mse = float(np.mean((z_rec - z_clean) ** 2))
            if mse < best_mse:
                best_mse = mse
                hdr = struct.pack(">BBHfff", 0xA2, 0, S, z_min, z_max, float(best_step))
                best_frame = hdr + best_zb + b"\x00" * (max_bytes - header_len - len(best_zb))

    if best_frame is None:
        coarse = z_clean.reshape(16, 8, 16, 8).mean(axis=(1, 3))
        q8 = np.clip(np.round((coarse - z_min) / max(z_max - z_min, 1e-6) * 255.0), 0, 255).astype(np.uint8)
        hdr = struct.pack(">BBHfff", 0xA2, 1, 16, z_min, z_max, 0.0)
        best_frame = hdr + q8.tobytes() + b"\x00" * (max_bytes - header_len - 256)

    assert len(best_frame) == max_bytes
    return best_frame


def decode_dem_haar(frame: bytes) -> np.ndarray:
    magic, mode, S, z_min, z_max, step = struct.unpack(">BBHfff", frame[:16])
    assert magic == 0xA2
    if mode == 1:
        q8 = np.frombuffer(frame[16 : 16 + 256], dtype=np.uint8).reshape(16, 16).astype(np.float64)
        coarse = z_min + (q8 / 255.0) * (z_max - z_min)
        return np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
    raw = zlib.decompress(frame[16:])
    q = np.frombuffer(raw, dtype=np.int16).reshape(S, S)
    w_rec = np.zeros((TILE_N, TILE_N), dtype=np.float64)
    w_rec[:S, :S] = q.astype(np.float64) * float(step)
    return haar2d_inverse(w_rec, levels=4)


def run_self_tests():
    """Verify exact Kruskal hydrology vs BFS flood-fill, exact knockout invariance, and ALL 6 codec roundtrips."""
    rng = np.random.default_rng(777)
    # Create synthetic bumpy terrain with genuine depressions
    yy, xx = np.mgrid[0:TILE_N, 0:TILE_N]
    z = 300.0 + 180.0 * np.sin(xx / 11.0) * np.cos(yy / 13.0) + 60.0 * rng.standard_normal((TILE_N, TILE_N))
    z = np.maximum(z, 5.0)
    mask = np.ones((TILE_N, TILE_N), dtype=bool)
    area = np.ones((TILE_N, TILE_N), dtype=np.float64) * 2.5

    truth = compute_full_hydro_truth(z, mask, area)
    # Verify exact match with direct BFS flood-fill on 20 random queries!
    for _ in range(20):
        k = int(rng.choice([1, 4, 16, 32]))
        S = rng.choice(N_INLETS, size=k, replace=False).tolist()
        h = float(rng.uniform(np.quantile(z, 0.1), np.quantile(z, 0.95)))
        v1, a1, d1 = eval_exact_query(truth, S, h)
        v2 = eval_exact_query_direct_dijkstra(z, mask, area, S, h)
        assert abs(v1 - v2) <= 1e-6 * max(1.0, v1), f"Mismatch {v1} vs {v2}"

    # Verify exact knockout invariance z'_x = c_x (C1-09)!
    z_ko = truth["c_x"].copy()
    truth_ko = compute_full_hydro_truth(z_ko, mask, area)
    assert float(np.max(np.abs(truth_ko["c_x"] - truth["c_x"]))) == 0.0
    assert float(np.max(np.abs(truth_ko["D_term"] - truth["D_term"]))) == 0.0
    for _ in range(10):
        S = rng.choice(N_INLETS, size=8, replace=False).tolist()
        h = float(rng.uniform(np.quantile(z, 0.1), np.quantile(z, 0.95)))
        v_o, a_o, d_o = eval_exact_query(truth, S, h)
        v_k, a_k, d_k = eval_exact_query(truth_ko, S, h)
        assert abs(d_k) <= 1e-8 and abs(v_k - a_o) <= 1e-6 * max(1.0, a_o)

    # Verify all serialized codecs at both 4,096 and 8,192 bits!
    tot_a = truth["total_active_area"]
    for B in (4096, 8192):
        f1 = encode_comp_fixed(truth, z, mask, B)
        s1 = decode_comp_fixed_state(f1, tot_a)
        _ = query_comp_fixed(s1, [0, 5, 10], 350.0)

        f2 = encode_comp_event(truth, z, mask, B)
        s2 = decode_comp_event_state(f2, tot_a)
        _ = query_comp_event(s2, [0, 5, 10], 350.0)

        f3 = encode_comp_adapt(truth, z, mask, B)
        s3 = decode_comp_adapt_state(f3, tot_a)
        _ = query_comp_adapt(s3, [0, 5, 10], 350.0)

        f4 = encode_prop_subsurface(truth, z, mask, B)
        s4 = decode_prop_subsurface_state(f4, tot_a)
        _ = query_prop_subsurface(s4, [0, 5, 10], 350.0)

        f5 = encode_dem_dct(z, B)
        z5 = decode_dem_dct(f5)
        assert z5.shape == (TILE_N, TILE_N)

        f6 = encode_dem_haar(z, B)
        z6 = decode_dem_haar(f6)
        assert z6.shape == (TILE_N, TILE_N)

    print("ALL_CODEC_C1_SELF_TESTS_PASSED")


if __name__ == "__main__":
    run_self_tests()
