"""Complete the CPU x265 grant curves. Never write into the R1/R2 conventional trees."""
import json
from collections import OrderedDict
from multiprocessing import Pool
import conv_r2 as cv
from plan import D, X, T, grants, ds

B3 = 'B3_H265_OLLA_RPS'
B6 = 'B6_VVC_OLLA_RPS'
CONV = cv.HERE / 'results_conv_r2.json'
CACHE = D / 'b3_grants'

def location(j):
    if j['name'] in cv.NEW[X]:
        if cv.path(j).exists():
            return j, cv.path(j), 'R2'
        return j, CACHE / (cv.key(j)+'.json'), 'R2 extension'
    old = dict(j, split=cv.OLD[X])
    assert ds.location(X,j['name']).samefile(cv.old.location(old['split'],j['name']))
    return old, cv.ROOT/'runtime_r1/eval_conv/jobs'/(cv.key(old)+'.json'), 'R1'

def grants_for(name):
    for p in grants:
        if p != 1024:  # Nominal grant supplied directly by results_conv_r2.json
            for r in (T, 'AWGN_9dB'):
                yield dict(cv.job(X, name, B3, r, 0), n_re=p)

def compute(name):
    index = OrderedDict()
    frames = ds.frames(X, name)
    for j in grants_for(name):
        stored, path, origin = location(j)
        if path.exists():
            continue
        assert origin == 'R2 extension'
        trace = cv.trace(j)
        log, out, yuv, stats = cv.run_link(dict(j, split=cv.OLD[X]), frames, trace, index)
        raw = dict(job=stored, log=log, quality=cv.measure(frames, out, yuv), stats=stats)
        cv.verify_trace(raw, trace)
        cv.metrics(raw)
        cv.dump(path, raw)
        print(name, j['n_re'], j['regime'], flush=True)

def supplemental():
    for name in ds.names(X):
        for j in grants_for(name):
            stored, path, origin = location(j)
            raw = json.loads(path.read_bytes())
            assert raw['job'] == stored
            cv.verify_trace(raw, cv.trace(j))
            yield dict(j, origin=origin, job_id=cv.key(stored), metrics=cv.metrics(raw))

if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    todo = [n for n in ds.names(X) if any(not location(j)[1].exists() for j in grants_for(n))]
    if todo:
        with Pool(3) as pool:
            pool.map(compute, todo, chunksize=1)
