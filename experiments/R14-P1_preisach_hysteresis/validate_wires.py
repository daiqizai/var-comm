import sys


def firewall(event, args):
    for a in args:
        if isinstance(a, (str, bytes)):
            s = (a.decode(errors='ignore') if isinstance(a, bytes) else a).lower().replace('\\', '/')
            if 'confirm' in s or 'locked' in s or 'uci har dataset/test' in s:
                if event.startswith(('os.', 'pathlib.', 'shutil.', 'glob.', 'subprocess.')) or event == 'open':
                    raise PermissionError('forbidden path')


sys.addaudithook(firewall)
import time
start = time.perf_counter()
import run_r14_p1 as r
import csv
import json
from pathlib import Path
import numpy as np

# Reconstruct all receiver inputs from TRAIN, the frozen configuration and
# transmitted bits. Use numeric inclusive comparisons for the reference.
def read(name):
    return json.loads(Path(name+'.json').read_text())


def decode_pwl(s,top,b):
    n = (len(s)//2+20)//(10+b)
    out = []
    for _ in range(2):
        i = [0]+[int(s[t:t+10],2) for t in range(0,10*(n-2),10)]+[1023]
        s = s[10*(n-2):]
        a = [int(s[t:t+b],2)*top/(2**b-1) for t in range(0,b*n,b)]
        s = s[b*n:]
        out.append(np.interp(np.arange(1024),i,a))
    assert not s
    return np.array(out)


def execute(x):
    y = np.zeros((2,1024,496),bool)
    lower,upper = r.th[r.lo],r.th[r.hi]
    for t in range(1024):
        v = x[:,t,None]
        y[:,t] = np.where(v>=upper,True,np.where(v<=lower,False,y[:,t-1]))
    return y


def verify():
    summary = read('summary_metrics')
    settings = summary['settings']
    assert summary['script_sha256']==r.sha(Path('run_r14_p1.py').read_bytes())
    train = np.array([r.extract(i)[1] for i in summary['subjects'][0]])
    r.th = np.quantile(train,np.arange(1,33)/33)
    assert np.array_equal(r.th,summary['thresholds'])
    models = {}
    centers = {}
    r.torch.use_deterministic_algorithms(True)
    gpu_start = time.perf_counter()
    for c in r.caps:
        centers[c] = r.fit(train,2**(c//256)).cpu().numpy()
        assert r.sha(centers[c].tobytes())==settings['VQ/'+str(c)]['centroid_sha256']
    gpu_stop = time.perf_counter()
    truths = {i:execute(np.asarray(r.extract(i)[1])) for i in summary['subjects'][2]}
    midpoint = np.r_[r.th[0]-1,(r.th[1:]+r.th[:-1])/2,r.th[-1]+1]
    long = read('memory')['long_indices']
    streams = read('wire_bits')
    n = 0
    for row in csv.DictReader(open('per_subject_results.csv')):
        sid,c,name,p = (row[k] for k in ('subject','budget','method','permutation'))
        s = streams.pop('/'.join([sid,c,name,p]))
        c = int(c)
        assert r.sha(s.encode())==row['stream_sha256'] and len(s)==int(row['bits'])<=c
        if name in r.directs:
            mode = 0 if s[0]=='0' else int(s[1:8],2)+1
            if (name,mode) not in models:
                models[name,mode] = r.Direct(r.ranks(train),mode,settings[name]['order'],name==r.directs[1])
            m = models[name,mode]
            costs = settings[name]['interpolation_CAL_errors'][r.caps.index(c)]
            interp = ['nearest','linear'][np.argmin(costs)]
            x = midpoint[np.rint(r.expand(m.idx,m.run(stream=s),interp)).astype(int)]
        elif name=='DPCM-Rice':
            choice = np.argmin(settings[name][r.caps.index(c)])
            x = midpoint[r.rice_decode(s,['nearest','linear'][choice])]
        elif name=='PWL-Peak':
            conf = settings[name+'/'+str(c)]
            x = decode_pwl(s,conf['top'],conf['width'])
        else:
            w = c//256
            x = centers[c][[int(s[j:j+w],2) for j in range(0,c,w)]].reshape(2,1024)
        err = (execute(x)!=truths[int(sid)]).sum((0,1))
        assert err.sum()==int(row['errors']) and err[long].sum()==int(row['long_errors'])
        assert err.sum()-err[long].sum()==int(row['short_errors'])
        n += 1
    assert n==1512 and not streams
    report = dict(streams=n,mismatches=0,regenerated_codebooks=3,
                  cpu_s=time.process_time(),gpu_compute_interval_s=gpu_stop-gpu_start,
                  wall_s=time.perf_counter()-start)
    r.save('wire_validation.json',report)
    print(report)


if __name__=='__main__':
    verify()
