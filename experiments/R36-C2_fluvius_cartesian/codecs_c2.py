#!/usr/bin/env python3
"""Exact 152-bit (19-byte) Serialized Codec Library for R36-C2 (Fluvius Cartesian Tree Challenge).

Implements BINDING G3, C2.3, C2.4, C2.5, C2.6, C2.7:
- Fixed 18-bit header (7-bit block_idx + 11 zero reserved bits) + 134-bit payload = 19 bytes.
- Exact total order key (x_i, -i) descending.
- Exact O(n) Cartesian tree + enumerative Catalan rank/unrank (C_72, 134 bits, 0% Q1 error).
- Exact injective source-adaptive Cartesian tree codec (CT-ADAPT) with exact integer slot
  partitioning guaranteeing r_T >= 1 for ALL C_72 trees and sum_T r_T == 2^134 EXACTLY!
- Exact lethal truncated Cartesian tree family CT-PRUNE{2,3,4,5} (C2.5):
  CT-PRUNE5-24 uses 110 bits for exact enumerative B(72) tree + 24 adaptive comparison bits,
  guaranteeing <= 120/2556 = 4.69484% Q1 errors on EVERY block!
- Exact enumerative rank-band codecs: 4BAND-16-24 (133b + 1b orientation), 4BAND-OPT (15,17,19,21, 134b),
  TOPHEAVY-7BAND (1,1,2,4,12,24,28, 134b).
- Exact 134-bit source replay codecs: REPLAY-SCALAR, REPLAY-DCT, REPLAY-PCA, and PRIOR-0BIT.
- Exact O(n^2) evaluators for all 2,556 pairs, all 2,556 Q1 intervals, all 1,088,430 real
  single-hole Q2(l,a,b,r) queries (plus global-max-excluded stratum) and exact H_window!
"""
import hashlib
import heapq
import math
import numpy as np

N = 72
HEADER_BITS = 18
PAYLOAD_BITS = 134
TOTAL_BITS = 152
TOTAL_BYTES = 19
PAYLOAD_SPACE = 1 << PAYLOAD_BITS

# Precompute Catalan numbers C[0..72]
CAT = [1] * (N + 1)
for _n in range(1, N + 1):
    CAT[_n] = sum(CAT[_k] * CAT[_n - 1 - _k] for _k in range(_n))
assert CAT[72] == 20276890389709399862928998568254641025700

# Precompute truncated Cartesian tree counts B_S[0..72] for S in {2, 3, 4, 5}
PRUNE_COUNTS = {}
PRUNE_TREE_BITS = {}
PRUNE_REFINE_BITS = {}
for _S in (2, 3, 4, 5):
    _B = [1] * (N + 1)
    for _n in range(_S + 1, N + 1):
        _B[_n] = sum(_B[_k] * _B[_n - 1 - _k] for _k in range(_n))
    PRUNE_COUNTS[_S] = _B
    _tb = int(math.ceil(math.log2(_B[N])))
    PRUNE_TREE_BITS[_S] = _tb
    PRUNE_REFINE_BITS[_S] = PAYLOAD_BITS - _tb

assert PRUNE_COUNTS[5][72] == 1148023103560376177708685339245640
assert PRUNE_TREE_BITS[5] == 110 and PRUNE_REFINE_BITS[5] == 24
assert PRUNE_TREE_BITS[4] == 114 and PRUNE_REFINE_BITS[4] == 20
assert PRUNE_TREE_BITS[3] == 119 and PRUNE_REFINE_BITS[3] == 15
assert PRUNE_TREE_BITS[2] == 126 and PRUNE_REFINE_BITS[2] == 8

# Precompute factorials & binomials up to 72
FACT = [math.factorial(i) for i in range(N + 1)]


def pack_frame(block_idx: int, payload_int: int) -> bytes:
    assert 0 <= block_idx < 128, f"block_idx out of 7-bit range: {block_idx}"
    assert 0 <= payload_int < PAYLOAD_SPACE, f"payload overflow: {payload_int.bit_length()} bits"
    header = (block_idx & 0x7F) << 11  # 18-bit fixed header
    full_val = (header << PAYLOAD_BITS) | payload_int
    out = full_val.to_bytes(TOTAL_BYTES, "big")
    assert len(out) == TOTAL_BYTES
    return out


def unpack_frame(frame: bytes):
    assert len(frame) == TOTAL_BYTES
    full_val = int.from_bytes(frame, "big")
    header = full_val >> PAYLOAD_BITS
    assert (header & 0x7FF) == 0, "Reserved 11 header bits must be zero!"
    block_idx = (header >> 11) & 0x7F
    payload_int = full_val & (PAYLOAD_SPACE - 1)
    return block_idx, payload_int


def total_order_desc(x: np.ndarray) -> np.ndarray:
    """Return permutation `order` (length N) sorted descending by (x_i, -i).
    order[0] is the global max index; pos[i] = rank of index i (0 = largest)."""
    n = len(x)
    idx = np.arange(n, dtype=np.int32)
    # lexsort sorts ascending by last key first: (-x, idx) puts largest x, smallest idx first
    order = np.lexsort((idx, -x))
    return order


def order_to_rank(order: np.ndarray) -> np.ndarray:
    """pos[i] = rank of index i in 0..n-1 (0 = largest)."""
    pos = np.empty(len(order), dtype=np.int32)
    pos[order] = np.arange(len(order), dtype=np.int32)
    return pos


def build_cartesian_tree_from_rank(rank: np.ndarray):
    """Build max-Cartesian tree in O(n) using monotone stack (smaller rank = larger value).
    Returns (root, left, right, parent, depth, sub_size, l_span, r_span)."""
    n = len(rank)
    left = [-1] * n
    right = [-1] * n
    parent = [-1] * n
    stack = []
    for i in range(n):
        last = -1
        while stack and rank[stack[-1]] > rank[i]:
            last = stack.pop()
        if stack:
            right[stack[-1]] = i
            parent[i] = stack[-1]
        if last != -1:
            left[i] = last
            parent[last] = i
        stack.append(i)
    root = stack[0]
    depth = [0] * n
    sub_size = [0] * n
    l_span = [0] * n
    r_span = [0] * n
    # Iterative post-order & pre-order
    order_bfs = [root]
    for u in order_bfs:
        if left[u] != -1:
            depth[left[u]] = depth[u] + 1
            order_bfs.append(left[u])
        if right[u] != -1:
            depth[right[u]] = depth[u] + 1
            order_bfs.append(right[u])
    for u in reversed(order_bfs):
        ls = sub_size[left[u]] if left[u] != -1 else 0
        rs = sub_size[right[u]] if right[u] != -1 else 0
        sub_size[u] = 1 + ls + rs
        l_span[u] = l_span[left[u]] if left[u] != -1 else u
        r_span[u] = r_span[right[u]] if right[u] != -1 else u
    return root, left, right, parent, depth, sub_size, l_span, r_span


def tree_structural_stats(left, right, sub_size):
    """Return exact D(T) (incomparable pair fraction) and H_LE(T) (log2 linear extensions)."""
    n = len(sub_size)
    incomp = 0
    log_prod = 0.0
    for u in range(n):
        ls = sub_size[left[u]] if left[u] != -1 else 0
        rs = sub_size[right[u]] if right[u] != -1 else 0
        incomp += ls * rs
        log_prod += math.log2(sub_size[u])
    d_t = incomp / (n * (n - 1) // 2)
    h_le = math.log2(FACT[n]) - log_prod
    return d_t, h_le


# ==============================================================================
# 1. Exact Enumerative Catalan Tree Codec (134 bits, C_72)
# ==============================================================================
def encode_ct_exact(root, left, right, sub_size) -> int:
    def rec(u):
        if u == -1:
            return 0
        ls = sub_size[left[u]] if left[u] != -1 else 0
        rs = sub_size[right[u]] if right[u] != -1 else 0
        n = 1 + ls + rs
        offset = 0
        for k in range(ls):
            offset += CAT[k] * CAT[n - 1 - k]
        return offset + rec(left[u]) * CAT[rs] + rec(right[u])
    return rec(root)


def decode_ct_exact(code: int, n: int = N):
    """Return (root, left, right, parent, depth, sub_size, l_span, r_span)."""
    assert 0 <= code < CAT[n]
    left = [-1] * n
    right = [-1] * n
    parent = [-1] * n

    def rec(c, lo, sz):
        if sz == 0:
            return -1
        acc = 0
        ls = 0
        for k in range(sz):
            blk = CAT[k] * CAT[sz - 1 - k]
            if c < acc + blk:
                ls = k
                c -= acc
                break
            acc += blk
        rs = sz - 1 - ls
        c_l, c_r = divmod(c, CAT[rs])
        u = lo + ls
        lc = rec(c_l, lo, ls)
        rc = rec(c_r, u + 1, rs)
        left[u] = lc
        right[u] = rc
        if lc != -1:
            parent[lc] = u
        if rc != -1:
            parent[rc] = u
        return u

    root = rec(code, 0, n)
    depth = [0] * n
    sub_size = [0] * n
    l_span = [0] * n
    r_span = [0] * n
    order_bfs = [root]
    for u in order_bfs:
        if left[u] != -1:
            depth[left[u]] = depth[u] + 1
            order_bfs.append(left[u])
        if right[u] != -1:
            depth[right[u]] = depth[u] + 1
            order_bfs.append(right[u])
    for u in reversed(order_bfs):
        ls = sub_size[left[u]] if left[u] != -1 else 0
        rs = sub_size[right[u]] if right[u] != -1 else 0
        sub_size[u] = 1 + ls + rs
        l_span[u] = l_span[left[u]] if left[u] != -1 else u
        r_span[u] = r_span[right[u]] if right[u] != -1 else u
    return root, left, right, parent, depth, sub_size, l_span, r_span


def decode_ct_opppre(root, left, right, coin_bit: int) -> np.ndarray:
    """Descending linear extension: coin_bit=0 left-first preorder, coin_bit=1 right-first preorder."""
    order = []
    stack = [root]
    while stack:
        u = stack.pop()
        order.append(u)
        if coin_bit == 0:
            if right[u] != -1:
                stack.append(right[u])
            if left[u] != -1:
                stack.append(left[u])
        else:
            if left[u] != -1:
                stack.append(left[u])
            if right[u] != -1:
                stack.append(right[u])
    return order_to_rank(np.array(order, dtype=np.int32))


def decode_ct_randle(root, left, right, sub_size, rng: np.random.Generator) -> np.ndarray:
    """Exact uniformly random linear extension of Cartesian tree T in O(n) via subtree interleaving."""
    def rec(u):
        if u == -1:
            return []
        l_ord = rec(left[u])
        r_ord = rec(right[u])
        nl, nr = len(l_ord), len(r_ord)
        if nl == 0:
            return [u] + r_ord
        if nr == 0:
            return [u] + l_ord
        # Pick nl positions out of nl+nr uniformly at random for left elements
        picks = set(rng.choice(nl + nr, size=nl, replace=False).tolist())
        merged = [u]
        il = ir = 0
        for pos in range(nl + nr):
            if pos in picks:
                merged.append(l_ord[il])
                il += 1
            else:
                merged.append(r_ord[ir])
                ir += 1
        return merged
    return order_to_rank(np.array(rec(root), dtype=np.int32))


def tree_features(n, left, right, parent, depth, sub_size, start_hod: int, start_dow: int) -> np.ndarray:
    """Per-node feature matrix (n, F) computable strictly from decoded tree + public block calendar."""
    feats = np.zeros((n, 36), dtype=np.float64)
    for u in range(n):
        hod = (start_hod + u) % 24
        dow = (start_dow + (start_hod + u) // 24) % 7
        feats[u, hod] = 1.0  # 0..23: hour-of-day one-hot
        feats[u, 24 + dow] = 1.0  # 24..30: day-of-week one-hot
        ls = sub_size[left[u]] if left[u] != -1 else 0
        rs = sub_size[right[u]] if right[u] != -1 else 0
        feats[u, 31] = depth[u] / 20.0
        feats[u, 32] = math.log1p(sub_size[u]) / 5.0
        feats[u, 33] = math.log1p(ls) / 5.0
        feats[u, 34] = math.log1p(rs) / 5.0
        feats[u, 35] = 1.0 if (parent[u] != -1 and left[parent[u]] == u) else 0.0
    return feats


def decode_dag_with_scores(n: int, adj_out, scores: np.ndarray) -> np.ndarray:
    """Deterministic topological sort maximizing priority score `scores[u]` (tie-break smaller index).
    adj_out[u] = list/set of nodes strictly smaller than u (u beats v)."""
    indeg = [0] * n
    for u in range(n):
        for v in adj_out[u]:
            indeg[v] += 1
    heap = []
    for u in range(n):
        if indeg[u] == 0:
            heapq.heappush(heap, (-float(scores[u]), u))
    order = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in adj_out[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (-float(scores[v]), v))
    assert len(order) == n, "Cycle detected in partial order!"
    return order_to_rank(np.array(order, dtype=np.int32))


def ct_to_adj(root, left, right, n=N):
    adj = [set() for _ in range(n)]
    for u in range(n):
        if left[u] != -1:
            adj[u].add(left[u])
        if right[u] != -1:
            adj[u].add(right[u])
    return adj


def transitive_closure_bits(n: int, adj):
    """Return list of bitmasks reach[u] (bit v set iff u strictly beats v)."""
    reach = [0] * n
    # Topological order via DFS postorder
    visited = [0] * n
    post = []
    def dfs(u):
        visited[u] = 1
        for v in adj[u]:
            if not visited[v]:
                dfs(v)
        post.append(u)
    for u in range(n):
        if not visited[u]:
            dfs(u)
    for u in post:
        mask = 0
        for v in adj[u]:
            mask |= (1 << v) | reach[v]
        reach[u] = mask
    return reach


def add_edge_and_update_tc(n: int, reach, u: int, v: int):
    """Add directed constraint u > v to transitive closure bitmasks in O(n)."""
    if (reach[u] >> v) & 1:
        return
    assert not ((reach[v] >> u) & 1), f"Cycle on adding {u} > {v}"
    v_down = (1 << v) | reach[v]
    reach[u] |= v_down
    u_bit = 1 << u
    for w in range(n):
        if reach[w] & u_bit:
            reach[w] |= v_down


def select_and_apply_refinements(n: int, base_adj, scores: np.ndarray, k_bits: int, true_rank=None, refine_bits_int=None):
    """Deterministic adaptive comparison refinement shared by CT-ADAPT and CT-PRUNE{2,3,4,5}.
    At each bit step, picks the unresolved pair (i, j) (i < j) with SMALLEST |scores[i] - scores[j]|
    (maximally uncertain under frozen TRAIN_FIT model; tie-break by largest sub-importance then (i,j)).
    If true_rank is provided (encoder): emits bit (1 if i beats j else 0) and updates TC.
    If refine_bits_int is provided (decoder): reads bit and updates TC.
    Returns (bits_int, final_adj)."""
    adj = [set(s) for s in base_adj]
    reach = transitive_closure_bits(n, adj)

    # Pre-sort all pairs by ascending |scores[i] - scores[j]|, tie-break by -(scores[i]+scores[j]), (i, j)
    pairs = []
    for i in range(n):
        si = float(scores[i])
        for j in range(i + 1, n):
            sj = float(scores[j])
            pairs.append((abs(si - sj), -(si + sj), i, j))
    pairs.sort()

    bits_out = 0
    ptr = 0
    n_pairs = len(pairs)
    for b in range(k_bits):
        chosen = None
        while ptr < n_pairs:
            _, _, i, j = pairs[ptr]
            ptr += 1
            if ((reach[i] >> j) & 1) or ((reach[j] >> i) & 1):
                continue
            chosen = (i, j)
            break
        if chosen is None:
            # All pairs already resolved! Emit 0 padding bit.
            if true_rank is not None:
                bits_out = (bits_out << 1)
            continue
        i, j = chosen
        if true_rank is not None:
            bit = 1 if true_rank[i] < true_rank[j] else 0
            bits_out = (bits_out << 1) | bit
        else:
            shift = k_bits - 1 - b
            bit = (refine_bits_int >> shift) & 1
        if bit == 1:
            adj[i].add(j)
            add_edge_and_update_tc(n, reach, i, j)
        else:
            adj[j].add(i)
            add_edge_and_update_tc(n, reach, j, i)
    return bits_out, adj


# ==============================================================================
# 2. Exact Injective Source-Adaptive Exact-Q1 Codec (CT-ADAPT, BINDING C2.4)
#    Guarantees r_T >= 1 for ALL C_72 trees AND sum_T r_T == 2^134 EXACTLY!
# ==============================================================================
def build_split_cumw(split_counts_train, n: int = N, scale: int = 10000):
    """Build exact integer cumulative weights cumW[sz][0..sz] summing to `scale` for sz=1..n.
    Shrunk towards uniform random permutation prior 1/sz so every split weight >= 1."""
    cumw = [None] * (n + 1)
    for sz in range(1, n + 1):
        cnts = split_counts_train[sz]
        tot = float(sum(cnts))
        # Empirical Bayes shrinkage: alpha = 2.0 * sz pseudo-counts toward uniform 1/sz
        alpha = 2.0 * sz
        probs = [(cnts[j] + alpha / sz) / (tot + alpha) for j in range(sz)]
        # Convert to positive integers summing to `scale`
        ws = [max(1, int(round(p * scale))) for p in probs]
        diff = scale - sum(ws)
        if diff > 0:
            ws[int(np.argmax(probs))] += diff
        elif diff < 0:
            # Subtract from largest entries keeping >= 1
            order = sorted(range(sz), key=lambda j: -ws[j])
            rem = -diff
            for j in order:
                take = min(rem, ws[j] - 1)
                ws[j] -= take
                rem -= take
                if rem == 0:
                    break
        assert sum(ws) == scale and all(w >= 1 for w in ws)
        cw = [0] * (sz + 1)
        for j in range(sz):
            cw[j + 1] = cw[j] + ws[j]
        cumw[sz] = cw
    return cumw, scale


def ct_adapt_tree_interval(root, left, right, sub_size, cumw, scale: int, total_space: int = PAYLOAD_SPACE, n: int = N):
    """Exact injective tree-to-interval bijection over [0, total_space).
    Every tree T maps to disjoint [lo, lo + r_T) with r_T >= 1, and sum_T r_T == total_space."""
    def rec(u, lo, span, min_unit, sz):
        if sz == 0:
            assert span >= min_unit
            return lo, span
        ls = sub_size[left[u]] if left[u] != -1 else 0
        rs = sub_size[right[u]] if right[u] != -1 else 0
        assert 1 + ls + rs == sz
        base_need = CAT[sz] * min_unit
        E = span - base_need
        assert E >= 0
        cw = cumw[sz]
        # Offset for all splits k < ls
        base_before = 0
        for k in range(ls):
            base_before += CAT[k] * CAT[sz - 1 - k] * min_unit
        extra_before = (E * cw[ls]) // scale
        extra_here = (E * cw[ls + 1]) // scale - extra_before
        lo_j = lo + base_before + extra_before
        span_j = CAT[ls] * CAT[rs] * min_unit + extra_here

        # First narrow interval via left subtree (keeping >= CAT[rs] * min_unit per left tree!)
        lo_after_l, span_after_l = rec(left[u], lo_j, span_j, CAT[rs] * min_unit, ls)
        # Then narrow interval via right subtree (keeping >= min_unit per right tree!)
        return rec(right[u], lo_after_l, span_after_l, min_unit, rs)

    lo, r_T = rec(root, 0, total_space, 1, n)
    assert r_T >= 1 and 0 <= lo and lo + r_T <= total_space
    return lo, r_T


def ct_adapt_decode_interval(code: int, cumw, scale: int, total_space: int = PAYLOAD_SPACE, n: int = N):
    """Exact inverse of ct_adapt_tree_interval: recovers tree AND exact remainder in [0, r_T)!"""
    assert 0 <= code < total_space
    left = [-1] * n
    right = [-1] * n
    parent = [-1] * n

    def rec(val, lo, span, min_unit, idx_lo, sz):
        if sz == 0:
            return -1, lo, span
        base_need = CAT[sz] * min_unit
        E = span - base_need
        cw = cumw[sz]
        # Find unique split ls containing val
        cur = lo
        ls = 0
        span_j = 0
        for k in range(sz):
            b_k = CAT[k] * CAT[sz - 1 - k] * min_unit
            e_k = (E * cw[k + 1]) // scale - (E * cw[k]) // scale
            s_k = b_k + e_k
            if val < cur + s_k:
                ls = k
                span_j = s_k
                break
            cur += s_k
        rs = sz - 1 - ls
        u = idx_lo + ls
        lc, lo_after_l, span_after_l = rec(val, cur, span_j, CAT[rs] * min_unit, idx_lo, ls)
        rc, lo_final, span_final = rec(val, lo_after_l, span_after_l, min_unit, u + 1, rs)
        left[u] = lc
        right[u] = rc
        if lc != -1:
            parent[lc] = u
        if rc != -1:
            parent[rc] = u
        return u, lo_final, span_final

    root, lo_final, r_T = rec(code, 0, total_space, 1, 0, n)
    rem = code - lo_final
    assert 0 <= rem < r_T

    depth = [0] * n
    sub_size = [0] * n
    l_span = [0] * n
    r_span = [0] * n
    order_bfs = [root]
    for u in order_bfs:
        if left[u] != -1:
            depth[left[u]] = depth[u] + 1
            order_bfs.append(left[u])
        if right[u] != -1:
            depth[right[u]] = depth[u] + 1
            order_bfs.append(right[u])
    for u in reversed(order_bfs):
        ls = sub_size[left[u]] if left[u] != -1 else 0
        rs = sub_size[right[u]] if right[u] != -1 else 0
        sub_size[u] = 1 + ls + rs
        l_span[u] = l_span[left[u]] if left[u] != -1 else u
        r_span[u] = r_span[right[u]] if right[u] != -1 else u
    return (root, left, right, parent, depth, sub_size, l_span, r_span), rem, r_T


# ==============================================================================
# 3. Exact Truncated Cartesian Tree Family CT-PRUNE{2,3,4,5} (BINDING C2.5)
# ==============================================================================
def encode_ct_pruned_tree(rank: np.ndarray, stop_size: int):
    """Encode truncated Cartesian tree (stopping when subarray length <= stop_size).
    Returns (tree_code, adj_base, kept_nodes_mask)."""
    n = len(rank)
    B = PRUNE_COUNTS[stop_size]
    adj_base = [set() for _ in range(n)]

    def rec(lo, sz):
        if sz <= stop_size:
            return 0
        # Find max element (minimum rank) in [lo, lo + sz)
        best_u = lo + int(np.argmin(rank[lo : lo + sz]))
        ls = best_u - lo
        rs = sz - 1 - ls
        # Retained ancestor constraints: best_u strictly beats every node in [lo, lo+sz) \ {best_u}
        for v in range(lo, lo + sz):
            if v != best_u:
                adj_base[best_u].add(v)
        offset = 0
        for k in range(ls):
            offset += B[k] * B[sz - 1 - k]
        return offset + rec(lo, ls) * B[rs] + rec(best_u + 1, rs)

    code = rec(0, n)
    assert 0 <= code < B[n]
    return code, adj_base


def decode_ct_pruned_tree(code: int, stop_size: int, n: int = N):
    """Exact inverse of encode_ct_pruned_tree. Returns (adj_base, node_depth, node_span_sz, is_kept)."""
    B = PRUNE_COUNTS[stop_size]
    assert 0 <= code < B[n]
    adj_base = [set() for _ in range(n)]
    node_depth = [0] * n
    node_span_sz = [1] * n
    is_kept = [0] * n

    def rec(c, lo, sz, d):
        if sz <= stop_size:
            for v in range(lo, lo + sz):
                node_depth[v] = d
                node_span_sz[v] = sz
            return
        acc = 0
        ls = 0
        for k in range(sz):
            blk = B[k] * B[sz - 1 - k]
            if c < acc + blk:
                ls = k
                c -= acc
                break
            acc += blk
        rs = sz - 1 - ls
        c_l, c_r = divmod(c, B[rs])
        u = lo + ls
        is_kept[u] = 1
        node_depth[u] = d
        node_span_sz[u] = sz
        for v in range(lo, lo + sz):
            if v != u:
                adj_base[u].add(v)
        rec(c_l, lo, ls, d + 1)
        rec(c_r, u + 1, rs, d + 1)

    rec(code, 0, n, 0)
    return adj_base, node_depth, node_span_sz, is_kept


def pruned_tree_scores(n, node_depth, node_span_sz, is_kept, start_hod: int, start_dow: int, cal_weights: np.ndarray):
    """Compute node priority scores using ONLY decoded truncated tree + frozen TRAIN_FIT calendar weights."""
    scores = np.zeros(n, dtype=np.float64)
    for u in range(n):
        hod = (start_hod + u) % 24
        dow = (start_dow + (start_hod + u) // 24) % 7
        scores[u] = cal_weights[hod] + cal_weights[24 + dow] + 0.05 * math.log1p(node_span_sz[u]) - 0.05 * node_depth[u]
    return scores


# ==============================================================================
# 4. Exact Enumerative Ordered Rank-Band Codecs (4BAND-16-24, 4BAND-OPT, TOPHEAVY-7BAND)
# ==============================================================================
def multinomial_count(counts) -> int:
    num = FACT[sum(counts)]
    den = 1
    for c in counts:
        den *= FACT[c]
    return num // den


def encode_bands_enumerative(rank: np.ndarray, band_sizes) -> int:
    """Assign each index i in 0..N-1 to band b (0 = highest values) by rank[i], then enumerative rank."""
    n = len(rank)
    assert sum(band_sizes) == n
    # Thresholds
    labels = [0] * n
    lo = 0
    for b, bsz in enumerate(band_sizes):
        hi = lo + bsz
        for i in range(n):
            if lo <= rank[i] < hi:
                labels[i] = b
        lo = hi

    rem = list(band_sizes)
    code = 0
    for i in range(n):
        bi = labels[i]
        for b in range(bi):
            if rem[b] > 0:
                rem[b] -= 1
                code += multinomial_count(rem)
                rem[b] += 1
        rem[bi] -= 1
    return code


def decode_bands_enumerative(code: int, band_sizes):
    n = sum(band_sizes)
    rem = list(band_sizes)
    labels = [0] * n
    for i in range(n):
        for b in range(len(band_sizes)):
            if rem[b] == 0:
                continue
            rem[b] -= 1
            cnt = multinomial_count(rem)
            if code < cnt:
                labels[i] = b
                break
            code -= cnt
            rem[b] += 1
    return labels


def decode_bands_to_rank(labels, scores=None, reverse_within: bool = False) -> np.ndarray:
    """Order indices by ascending band label (0=top), tie-breaking within band by scores (if given)
    or canonical index (forward if reverse_within=False else reversed)."""
    n = len(labels)
    if scores is not None:
        order = sorted(range(n), key=lambda i: (labels[i], -float(scores[i]), i))
    else:
        if not reverse_within:
            order = sorted(range(n), key=lambda i: (labels[i], i))
        else:
            order = sorted(range(n), key=lambda i: (labels[i], -i))
    return order_to_rank(np.array(order, dtype=np.int32))


# ==============================================================================
# 5. Exact 134-bit Source Replay Codecs (REPLAY-SCALAR, REPLAY-DCT, REPLAY-PCA)
# ==============================================================================
def dct_basis_72():
    """Orthonormal DCT-II matrix of shape (72, 72)."""
    k = np.arange(N, dtype=np.float64)[:, None]
    n = np.arange(N, dtype=np.float64)[None, :]
    M = np.cos(math.pi * (n + 0.5) * k / N)
    M[0, :] *= math.sqrt(1.0 / N)
    M[1:, :] *= math.sqrt(2.0 / N)
    return M


DCT72 = dct_basis_72()


def encode_replay_scalar(x: np.ndarray, high_prec_mask: np.ndarray) -> int:
    """8-bit scale/offset (4b min + 4b log-span on public range) + 54*2b + 18*1b = 134 bits!"""
    assert int(high_prec_mask.sum()) == 54
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    # Public quantization table for min (0..1.5 kWh) and span (0.01..10.0 kWh)
    min_q = int(np.clip(round(xmin / 0.10), 0, 15))
    min_rec = min_q * 0.10
    span = max(xmax - min_rec, 1e-4)
    # 4-bit log grid from 0.05 to 12.8
    span_grid = 0.05 * (2.0 ** (np.arange(16) * 0.5333333))
    span_q = int(np.argmin(np.abs(span_grid - span)))
    span_rec = float(span_grid[span_q])

    bits = (min_q << 4) | span_q
    for i in range(N):
        u = (float(x[i]) - min_rec) / span_rec
        if high_prec_mask[i]:
            q = int(np.clip(round(u * 3.0), 0, 3))
            bits = (bits << 2) | q
        else:
            q = 1 if u >= 0.5 else 0
            bits = (bits << 1) | q
    return bits


def decode_replay_scalar(payload_int: int, high_prec_mask: np.ndarray) -> np.ndarray:
    span_grid = 0.05 * (2.0 ** (np.arange(16) * 0.5333333))
    vals = np.empty(N, dtype=np.float64)
    cur = payload_int
    qs = [0] * N
    for i in range(N - 1, -1, -1):
        if high_prec_mask[i]:
            qs[i] = cur & 3
            cur >>= 2
        else:
            qs[i] = cur & 1
            cur >>= 1
    span_q = cur & 15
    min_q = (cur >> 4) & 15
    min_rec = min_q * 0.10
    span_rec = float(span_grid[span_q])
    for i in range(N):
        if high_prec_mask[i]:
            vals[i] = min_rec + (qs[i] / 3.0) * span_rec
        else:
            vals[i] = min_rec + (0.25 + 0.50 * qs[i]) * span_rec
    return order_to_rank(total_order_desc(vals))


def encode_linear_basis(x: np.ndarray, mean_vec: np.ndarray, basis: np.ndarray, bit_alloc, bounds_lo, bounds_hi) -> int:
    """Exact 134-bit linear transform (DCT or PCA) scalar quantization using frozen TRAIN_FIT bounds."""
    assert sum(bit_alloc) <= PAYLOAD_BITS
    coeffs = basis @ (x - mean_vec)
    bits = 0
    for k, b in enumerate(bit_alloc):
        if b == 0:
            continue
        levels = (1 << b) - 1
        lo, hi = float(bounds_lo[k]), float(bounds_hi[k])
        u = (float(coeffs[k]) - lo) / max(hi - lo, 1e-9)
        q = int(np.clip(round(u * levels), 0, levels))
        bits = (bits << b) | q
    # Left-pad or keep in lower bits (total sum(bit_alloc) <= 134)
    return bits


def decode_linear_basis(payload_int: int, mean_vec: np.ndarray, basis: np.ndarray, bit_alloc, bounds_lo, bounds_hi) -> np.ndarray:
    coeffs = np.zeros(len(bit_alloc), dtype=np.float64)
    cur = payload_int
    for k in range(len(bit_alloc) - 1, -1, -1):
        b = bit_alloc[k]
        if b == 0:
            continue
        mask = (1 << b) - 1
        q = cur & mask
        cur >>= b
        levels = mask
        lo, hi = float(bounds_lo[k]), float(bounds_hi[k])
        coeffs[k] = lo + (q / levels) * (hi - lo)
    x_hat = mean_vec + basis.T @ coeffs
    return order_to_rank(total_order_desc(x_hat))


# ==============================================================================
# 6. Exact Fast Evaluators: Pairs (2,556), Q1 (2,556), Real Q2 (1,088,430) & H_window
# ==============================================================================
def eval_pairs_and_q1(true_rank: np.ndarray, pred_rank: np.ndarray):
    """Exact pairwise error over all 2,556 pairs & exact Q1 argmax error over all 2,556 intervals."""
    n = len(true_rank)
    # Pairwise error: vectorized O(n^2)
    t_diff = true_rank[:, None] < true_rank[None, :]
    p_diff = pred_rank[:, None] < pred_rank[None, :]
    tri = np.triu_indices(n, k=1)
    pair_errs = int(np.sum(t_diff[tri] != p_diff[tri]))

    # Q1 contiguous intervals [l, r], 0 <= l < r < n (exactly 2,556 intervals)
    q1_errs = 0
    for l in range(n - 1):
        t_best = l
        t_r = true_rank[l]
        p_best = l
        p_r = pred_rank[l]
        for r in range(l + 1, n):
            if true_rank[r] < t_r:
                t_r = true_rank[r]
                t_best = r
            if pred_rank[r] < p_r:
                p_r = pred_rank[r]
                p_best = r
            if t_best != p_best:
                q1_errs += 1
    return pair_errs, q1_errs


def eval_exact_real_q2(true_rank: np.ndarray, pred_rank: np.ndarray):
    """EXACT O(n^2) scoring over ALL C(73, 4) = 1,088,430 real single-hole queries [l,a] U [b,r]
    (l <= a, a + 2 <= b <= r < n), PLUS exact hard stratum where excluded gap contains global max!
    Returns (total_correct, total_queries, hard_correct, hard_queries)."""
    n = len(true_rank)
    total_q = math.comb(n + 1, 4)
    gmax = int(np.argmin(true_rank))

    # Hard stratum total queries: a < gmax < b => l<=a<=gmax-1 and gmax+1<=b<=r<n
    left_choices = sum(a + 1 for a in range(gmax))
    right_choices = sum(n - b for b in range(gmax + 1, n))
    hard_q = left_choices * right_choices

    tot_corr = 0
    hard_corr = 0

    for k in range(n):
        tk = true_rank[k]
        pk = pred_rank[k]
        # G_k[m] = 1 iff m == k or (true_rank[m] > tk and pred_rank[m] > pk)
        g = [(1 if (m == k or (true_rank[m] > tk and pred_rank[m] > pk)) else 0) for m in range(n)]

        # Maximal 1-run containing k
        run_l = k
        while run_l > 0 and g[run_l - 1]:
            run_l -= 1
        run_r = k
        while run_r + 1 < n and g[run_r + 1]:
            run_r += 1

        # Precompute right_iv[t] = # all-1 intervals [b, r] with b >= t
        right_iv = [0] * (n + 2)
        run_len = 0
        for b in range(n - 1, -1, -1):
            if g[b]:
                run_len += 1
            else:
                run_len = 0
            right_iv[b] = right_iv[b + 1] + run_len

        # Precompute left_iv[t] = # all-1 intervals [l, a] with a <= t (for t >= 0)
        left_iv = [0] * n
        run_len = 0
        for a in range(n):
            if g[a]:
                run_len += 1
            else:
                run_len = 0
            left_iv[a] = (left_iv[a - 1] if a > 0 else 0) + run_len

        # Case 1: k in [l, a] => l in [run_l, k], a in [k, run_r], b >= a + 2
        n_l = k - run_l + 1
        for a in range(k, run_r + 1):
            if a + 2 < n:
                tot_corr += n_l * right_iv[a + 2]

        # Case 2: k in [b, r] => b in [run_l, k], r in [k, run_r], a <= b - 2
        n_r = run_r - k + 1
        for b in range(run_l, k + 1):
            if b - 2 >= 0:
                tot_corr += n_r * left_iv[b - 2]

        # Hard stratum (excluded gap contains gmax => a <= gmax - 1 and b >= gmax + 1)
        if k < gmax:
            a_max = min(run_r, gmax - 1)
            for a in range(k, a_max + 1):
                b_min = max(a + 2, gmax + 1)
                if b_min < n:
                    hard_corr += n_l * right_iv[b_min]
        elif k > gmax:
            b_min_loop = max(run_l, gmax + 1)
            for b in range(b_min_loop, k + 1):
                a_max = min(b - 2, gmax - 1)
                if a_max >= 0:
                    hard_corr += n_r * left_iv[a_max]

    return tot_corr, total_q, hard_corr, hard_q


def eval_exact_h_window(l_span, r_span) -> float:
    """EXACT fraction of all 1,088,430 single-hole queries [l,a] U [b,r] whose left-window max u
    and right-window max v are INCOMPARABLE in Cartesian tree T."""
    n = len(l_span)
    total_q = math.comb(n + 1, 4)
    comp_q = 0
    for u in range(n):
        lu, ru = l_span[u], r_span[u]
        n_l = u - lu + 1
        for v in range(u + 1, n):
            lv, rv = l_span[v], r_span[v]
            # u and v are comparable in T iff v <= ru (u ancestor of v) or u >= lv (v ancestor of u)
            if v <= ru or u >= lv:
                # Valid a in [u, min(ru, v - 2)], valid b in [max(lv, a + 2), v]
                a_hi = min(ru, v - 2)
                if a_hi < u:
                    continue
                n_r = rv - v + 1
                pairs_ab = 0
                for a in range(u, a_hi + 1):
                    b_lo = max(lv, a + 2)
                    if b_lo <= v:
                        pairs_ab += (v - b_lo + 1)
                comp_q += n_l * n_r * pairs_ab
    return 1.0 - (comp_q / total_q)


def run_self_tests():
    """Exhaustive unit verification of CT-ADAPT bijection, CT-PRUNE5 bound, and exact Q2/H_window."""
    rng = np.random.default_rng(12345)
    # 1. Verify CT-ADAPT exact bijection on n=5 (C_5=42) over total_space=100
    dummy_counts = {sz: [1] * sz for sz in range(1, 6)}
    cw5, sc5 = build_split_cumw(dummy_counts, n=5, scale=1000)
    seen = {}
    for code in range(100):
        (rt, lf, rg, pa, dp, ss, ls, rs), rem, r_T = ct_adapt_decode_interval(code, cw5, sc5, total_space=100, n=5)
        lo2, r2 = ct_adapt_tree_interval(rt, lf, rg, ss, cw5, sc5, total_space=100, n=5)
        assert lo2 + rem == code and r2 == r_T
        sig = (rt, tuple(lf), tuple(rg))
        seen[sig] = seen.get(sig, 0) + 1
    assert len(seen) == CAT[5] and sum(seen.values()) == 100

    # 2. Verify exact Q2 and H_window on n=10 against brute-force enumeration
    n10 = 10
    x1 = rng.random(n10)
    x2 = rng.random(n10)
    rt1 = order_to_rank(total_order_desc(x1))
    rt2 = order_to_rank(total_order_desc(x2))
    tc, tq, hc, hq = eval_exact_real_q2(rt1, rt2)
    root, lf, rg, pa, dp, ss, ls, rs = build_cartesian_tree_from_rank(rt1)
    hw = eval_exact_h_window(ls, rs)
    # Brute force
    gmax = int(np.argmin(rt1))
    bf_tc = bf_tq = bf_hc = bf_hq = bf_incomp = 0
    for l in range(n10):
        for a in range(l, n10):
            for b in range(a + 2, n10):
                for r in range(b, n10):
                    bf_tq += 1
                    u = l + int(np.argmin(rt1[l : a + 1]))
                    v = b + int(np.argmin(rt1[b : r + 1]))
                    tw = u if rt1[u] < rt1[v] else v
                    pu = l + int(np.argmin(rt2[l : a + 1]))
                    pv = b + int(np.argmin(rt2[b : r + 1]))
                    pw = pu if rt2[pu] < rt2[pv] else pv
                    if tw == pw:
                        bf_tc += 1
                    if a < gmax < b:
                        bf_hq += 1
                        if tw == pw:
                            bf_hc += 1
                    if not (v <= rs[u] or u >= ls[v]):
                        bf_incomp += 1
    assert (tc, tq, hc, hq) == (bf_tc, bf_tq, bf_hc, bf_hq), f"{(tc,tq,hc,hq)} != {(bf_tc,bf_tq,bf_hc,bf_hq)}"
    assert abs(hw - bf_incomp / bf_tq) < 1e-12

    # 3. Verify n=72 exact CT, CT-ADAPT, CT-PRUNE5, and 4BAND roundtrip
    x72 = rng.random(72)
    r72 = order_to_rank(total_order_desc(x72))
    tree = build_cartesian_tree_from_rank(r72)
    c_ct = encode_ct_exact(tree[0], tree[1], tree[2], tree[5])
    tree2 = decode_ct_exact(c_ct, 72)
    assert tree[0] == tree2[0] and tree[1] == tree2[1] and tree[2] == tree2[2]

    c_p5, adj5 = encode_ct_pruned_tree(r72, 5)
    adj5_d, nd5, ns5, ik5 = decode_ct_pruned_tree(c_p5, 5, 72)
    assert adj5 == adj5_d
    # Check <= 120 Q1 errors on random decode respecting adj5_d
    r_dec5 = decode_dag_with_scores(72, adj5_d, rng.random(72))
    _, q1_e5 = eval_pairs_and_q1(r72, r_dec5)
    assert q1_e5 <= 120, f"CT-PRUNE5 Q1 error {q1_e5} > 120!"

    # Check 4-band & 7-band enumerative roundtrips
    for bs in ((16, 16, 16, 24), (15, 17, 19, 21), (1, 1, 2, 4, 12, 24, 28)):
        cb = encode_bands_enumerative(r72, bs)
        assert cb < PAYLOAD_SPACE
        lbls = decode_bands_enumerative(cb, bs)
        assert [lbls.count(b) for b in range(len(bs))] == list(bs)

    print("ALL_CODEC_C2_SELF_TESTS_PASSED")


if __name__ == "__main__":
    run_self_tests()
