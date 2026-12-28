"""Exact finite-horizon DP. Time is integral in caller-provided ticks."""
from itertools import combinations
from heapq import heappush, heappop
from functools import lru_cache
import numpy as np

ACTIONS = range(4)
ARRIVALS = (6, 7, 9, 10)


@lru_cache(None)
def tables(length, max_batch):
    # Integer codes for depth tuples, with an extra invalid row.
    base = length+1
    place = base**np.arange(4)
    count = base**4
    depths = np.arange(count)[:, None] // place % base
    moves = {}
    for size in range(1, max_batch+1):
        dest = []
        for batch in combinations(ACTIONS, size):
            idx = np.arange(count) + place[list(batch)].sum()
            idx[(depths[:, batch] == length).any(1)] = count
            dest.append(idx)
        moves[size] = np.array(dest, dtype=np.int32)
    moves[0] = np.arange(count, dtype=np.int32)[None]
    return depths, moves


def solve(costs, deadline, pmf, utility, arrivals=ARRIVALS):
    """Solve independent problems in parallel, one per column.

    pmf[j,i] is P(T_i | forecast_j). utility[j,a,k] includes the action prior.
    A batch is nonpreemptive. Waiting jumps to the next packet opportunity.
    At arrival the true action becomes known. Its path continues at B=1 up
    to the deadline or the reference endpoint. Only a no-packet observation
    can lead to another speculative decision. No realized T is an input.
    """
    length = utility.shape[2]-1
    unit = costs[0]
    times = [q*unit for q in arrivals]
    assert np.allclose(pmf.sum(axis=1), 1) and np.all(pmf >= 0)
    assert deadline >= times[-1] and min(costs) >= unit
    depths, moves = tables(length, len(costs))
    count = len(depths)
    cols = len(pmf)
    cidx = np.arange(cols)
    # Arrived flag = True, marginalizing the now observable action.
    paid = {}
    def arrived(left):
        left = min(left, length)
        if left not in paid:
            paid[left] = sum(utility[:, a, np.minimum(length, depths[:, a]+left)].T
                             for a in ACTIONS)
        return paid[left]

    # Forward reachability over (t, depths, flag=False).
    pending = {0: np.zeros(count+1, bool)}
    pending[0][0] = True
    queue = [0]
    graph = {}
    while queue:
        t = heappop(queue)
        active = np.flatnonzero(pending.pop(t)[:count])
        if not len(active):
            continue
        next_arr = next(v for v in times if v > t)
        edges = []
        for size in moves:
            end = t+costs[size-1] if size else next_arr
            if end > deadline:
                continue
            edges.append((size, end))
            if end < times[-1]:
                if end not in pending:
                    pending[end] = np.zeros(count+1, bool)
                    heappush(queue, end)
                pending[end][moves[size][:, active]] = True
        graph[t] = active, edges
    # Store unnormalized expected reward on {T > t}. This multiplies the
    # conditional Bellman equation by survival probability at each node.
    values, choices = {}, {}
    uses = {t: 0 for t in graph}
    for _, edges in graph.values():
        for _, end in edges:
            if end in uses:
                uses[end] += 1
    for t, (active, edges) in reversed(graph.items()):
        best = np.full((len(active), cols), -np.inf)
        sel = np.zeros((len(active), cols), np.uint8)
        for size, end in edges:
            dest = moves[size][:, active]
            crossed = [i for i, v in enumerate(times) if t < v <= end]
            if end in values:
                future = values[end][dest]
                uses[end] -= 1
                if not uses[end]:
                    del values[end]
            else:
                future = np.zeros((*dest.shape, cols))
            if crossed:
                reward = arrived((deadline-end)//unit)
                future += reward[np.minimum(dest, count-1)] * pmf[:, crossed].sum(1)
            future[dest == count] = -np.inf
            for n, scores in enumerate(future):
                take = scores > best+1e-13
                best[take] = scores[take]
                sel[take] = 16*size+n
        choices[t] = sel
        values[t] = np.full((count+1, cols), -np.inf)
        values[t][active] = best
    # The entire no-arrival spine is fixed before replay. One list per problem.
    plans = []
    for col in cidx:
        t = code = 0
        spine = []
        while t < times[-1]:
            idx, edges = graph[t]
            size, n = divmod(int(choices[t][idx.searchsorted(code), col]), 16)
            t = dict(edges)[size]
            code = int(moves[size][n, code])
            spine.append((int(t), tuple(map(int, depths[code]))))
        plans.append(spine)
    return values[0][0], plans, sum(len(v[0]) for v in graph.values())


def toy():
    # Arrival after slot 4, or after one more slot of optimal continuation.
    rows = {}
    errors = []
    for d, expected in [((1,1,1,1), (1,.25)), ((2,1,1,0), (.75,.5)),
                        ((2,2,0,0), (.5,.5)), ((3,1,0,0), (.5,.5))]:
        early = sum(x >= 1 for x in d)/4
        late = max(sum(x+(a == j) >= 2 for j, x in enumerate(d))/4 for a in ACTIONS)
        rows[str(d)] = [early, late]
        errors.extend(abs(x-y) for x, y in zip((early,late), expected))
    p = np.linspace(0, 1, 101)
    pmf = np.stack([p, 1-p], 1)
    utility = np.zeros((len(p), 4, 4))
    utility[:, :, 3] = .25
    optimum, _, states = solve([1], 6, pmf, utility, (4,5))
    w, d = list(rows.values())[:2]
    crossover = (d[1]-w[1])/(w[0]-w[1]-d[0]+d[1])
    truth = np.maximum(.25+.75*p, .5+.25*p)
    err = max(*errors, abs(crossover-.5), float(abs(optimum-truth).max()))
    assert err < 1e-9
    return dict(rows=rows, p_early_crossover=crossover, error=err, points=len(p),
                states=states, passed=True)
