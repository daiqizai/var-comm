"""In-memory engineering checks. Never writes or estimates dev results."""
from hashlib import sha256
from io import BytesIO, StringIO
import csv
import json
from itertools import combinations
from unittest.mock import Mock

import numpy as np
from scipy.io import wavfile

from acoustics import C, extract, fit
import channel as ch
from evaluate import (N, BASE, SHUFFLE, METHODS, calibration, evaluate, graph,
                      moments, transmit)
from report import report, summarize_delta, gates, MAIN


def codec_tests(rng):
    for cap in (64,738,820,864,943,1023):
        k = ch.index_count(cap)
        for count in (44,k):
            cost = rng.random(N)
            msg = ch.indexes(cost,count,cap)
            assert len(msg)<=cap
            assert np.array_equal(np.flatnonzero(ch.read_indexes(msg,count)),
                                  np.sort(cost.argsort()[:count]))
    for bits in [np.zeros(N,np.uint8),rng.integers(2,size=N,dtype=np.uint8)]:
        msg,n = ch.prefix(bits,864)
        assert np.array_equal(ch.restore(msg,n),bits[:n])
        assert n==(6904 if bits.any() else N)
        raw = np.packbits(bits).tobytes()
        for flag,encoded in enumerate((raw,None,ch.zlib.compress(raw),ch.zstd(raw))):
            if encoded is not None:
                assert np.array_equal(ch.restore(bytes([flag])+encoded,N),bits)
    for m in (6912,8192):
        cap,groups = ch.budget(m)
        data = rng.bytes(cap)
        tx = ch.send(data,2,1,m,3,22)
        assert sum(map(len,tx))==groups*1280
        def rx(removed):
            return ch.receive([p for j,p in enumerate(tx) if j not in removed],2,1,m,3)
        assert rx([])==(data,22)
        for j in range(len(tx)):
            assert rx([j])==(data,22)
        for j,l in combinations(range(len(tx)),2):
            assert rx([j,l])==((data,22) if j//5!=l//5 else None)
        for i in [0,8,12,155]:
            p = bytearray(tx[0])
            p[i] ^= 1
            assert ch.receive([bytes(p),*tx[2:]],2,1,m,3) is None
        # Forged packet checksum still fails the independent block checksum.
        p[12:16] = ch.struct.pack('<I',ch.zlib.crc32(p[:12]+p[16:]))
        assert ch.receive([bytes(p),*tx[1:]],2,1,m,3) is None


def graph_tests(rng):
    for rate in C['rates']:
        for extra in (0,512):
            m = round(rate*N)-extra
            h = graph(m)
            a,b,c = np.sort(h.h,axis=0)
            assert np.all((a<b)&(b<c))
            assert len(np.unique(np.r_[a*m+b,b*m+c,a*m+c]))==3*N
            x = np.zeros(N,np.uint8)
            x[rng.choice(N,40,replace=False)] = 1
            expected = np.bincount(h.h[:,x==1].ravel(),minlength=m)%2
            assert np.array_equal(h.syndrome(x),expected)
            est,ok,it = h.decode(expected.astype(np.uint8),0.04,None,C['bp'])
            assert ok and np.array_equal(est,x) and it<=50
    bits = rng.integers(2,size=(2,N),dtype=np.uint8)
    p = rng.random((2,N))
    for method in range(6):
        u = np.full((2,10),.15)
        u[:,0] = .01
        runs = list(transmit(method,bits,p,6912,0,u,[0,.1,.2],.45))
        assert runs[0][1] and runs[1][1] and not runs[2][1]
        assert np.array_equal(runs[0][2][0],runs[1][2][0])
        assert not runs[2][2][0].any()
        if method<4:
            assert runs[0][2][1:3]==(False,50) and not runs[0][2][0].any()
        if method==4:
            assert np.array_equal(runs[0][2][0][:6904],bits[0,:6904]^bits[1,:6904])
            assert not runs[0][2][0][6904:].any()


def acoustic_tests(rng):
    for n in (13999,16000,17001):
        f = BytesIO()
        wavfile.write(f,16000,rng.integers(-20000,20000,n,dtype=np.int16))
        path = Mock()
        path.name = 'fixture.wav'
        path.read_bytes.return_value = f.getvalue()
        item = (path,sha256(f.getvalue()).hexdigest(),'fixture')
        x = extract(item)
        assert x.shape==(4,811) and np.isfinite(x).all() and np.array_equal(extract(item),x)
        assert not np.array_equal(x[0],x[-1])
    x = rng.normal(size=(512,10))
    train = np.arange(512)<256
    for n in (8,2):
        y = np.arange(512)%n
        p,stats = fit(x,y,train,~train,~train)
        assert p.shape==(256,n) and np.allclose(p.sum(axis=1),1) and stats['T']>0


def integration(rng):
    # Generated categorical vectors exercise every arm of a single pair.
    y = np.tile(np.arange(8),120)
    pools = dict(who=np.repeat(np.arange(120),8), y=y,
                 info={'g_rand':[0,0,1,1,0,0,1,1]})
    for k,n in [('P8',8),('P2',2),('P2rand',2)]:
        pools[k] = rng.dirichlet(np.ones(n),size=(len(y),4))
    g = np.array(C['g'])
    assert np.allclose(moments(g,g,g),[0.,1.,0.])
    priors = calibration(pools)
    result = evaluate(0,pools,priors)
    for name in METHODS:
        a,b = [result[(arm,*MAIN,name)]
               for arm in (BASE,SHUFFLE)]
        assert a['block_e_A']==b['block_e_A'] and a['block_e_B']==b['block_e_B']
        assert np.isclose(a['p_obs'],(13*a['eta_0']+1-a['eta_1'])/14)
    files = report([result]*40,{'test_only':True})
    assert all(len(v.encode())<1500000 for v in files.values())
    assert not json.loads(files['dev_summary.json'])['unlock_holdout']
    for k,n in [('rate_snr_sweep.csv',360),('per_pair_metrics.csv',1440)]:
        assert len(list(csv.DictReader(StringIO(files[k]))))==n
    draws = np.random.default_rng(20260901).integers(40,size=(20000,40))
    diff = rng.normal(size=(40,4))
    expected = np.sort([diff[i].mean(axis=0).min() for i in draws])
    stats = summarize_delta(diff,draws)
    assert stats['LCB_99.375']==expected[124] and stats['LCB_95']==expected[999]
    assert np.isclose(stats['LOO_worst'], min(np.delete(diff,j,axis=0).mean(axis=0).min()
                                              for j in range(40)))
    a = {'mean':.005,'LCB_99.375':.001}
    b = {'mean':.002,'LCB_99.375':.00001}
    scenario = dict(vs_FineMAP=a,vs_killers_min=b,bp_success_gain={'mean':.10})
    assert gates(scenario)['double_gate']
    b['LCB_99.375'] = 0
    assert not gates(scenario)['double_gate']


if __name__=='__main__':
    rng = np.random.default_rng(99)
    for test in (codec_tests,graph_tests,acoustic_tests,integration):
        test(rng)
        print(test.__name__,'PASS',flush=True)
