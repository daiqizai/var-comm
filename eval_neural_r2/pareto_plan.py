"""Extend the R2 design without changing the original plan or matched peaks."""
from functools import lru_cache
from plan import *
from schedule import save, driver

MATCHES = D / 'matches_frozen.json'

def design():
    for label, batch in groups({}):
        frozen = [j._replace(arm=F) for j in batch if j.arm == S]
        yield label, frozen, any(j.arm == M for j in batch)

def sweeps():
    return list(dict.fromkeys(j for _, batch, _ in design() for j in batch))

@lru_cache(None)
def charge(j):
    return sum(row['charged'] for row in j.read()['rows'])

def reuse(j):
    if j.path().exists():
        return True
    for arm in (A3, M):
        src = j._replace(arm=arm)
        if src.path().exists():
            data = src.read()
            data.update(job=j, identical_to=src.key())
            save(j.path(), data)
            return True
    return False

def match_step():
    history, peaks, pending = {}, {}, {}
    for label, target, match in design():
        if not match:
            continue
        total = sum(map(charge, target))
        count = len(target) * ds.SPECS[target[0].suite][0]
        hist = history[label] = []
        peak = target[0].peak
        while True:
            batch = [j._replace(arm=MF, peak=peak) for j in target]
            todo = [j for j in batch if not reuse(j)]
            if todo:
                pending.update(dict.fromkeys(todo))
                break
            measured = sum(map(charge, batch))
            hist.append(dict(peak=peak, frames=count, total_RE_Frozen=total,
                             total_RE_A3=measured, mean_RE_S2=total/count,
                             mean_RE_A3=measured/count, difference=(measured-total)/count))
            if measured >= total:
                peaks[label] = peak
                break
            peak += 8
    save(MATCHES, dict(peaks=peaks, history=history))
    return list(pending)

if __name__ == '__main__':
    driver(sweeps, match_step, 'pareto')
