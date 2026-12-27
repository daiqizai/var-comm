#!/usr/bin/env python3
"""Independent raw-log verifier. No experiment imports or model execution."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

def safe(path):
    p = Path(path)
    for q in (str(p),str(p.absolute())):
        if any(s in q.lower() for s in ('holdout_locked','ud-test')):
            raise ValueError('Locked path rejected')
    if any(s in str(p.resolve()).lower() for s in ('holdout_locked','ud-test')):
        raise ValueError('Locked path rejected')
    return p

def digest(path):
    return hashlib.sha256(safe(path).read_bytes()).hexdigest()

def load(path):
    return json.loads(safe(path).read_bytes())

errors = []
def check(u,v):
    assert math.isfinite(u) and math.isfinite(v)
    errors.append(abs(u-v))

def compare(obj,x,y,complement=False):
    if not y[0]:
        assert obj is None
        return
    v = x[y!=0]/y[y!=0]
    if complement:
        v = 1-v
    check(obj['estimate'],v[0])
    lo,hi = np.percentile(v[1:],[2.5,97.5])
    check(obj['ci95'][0],lo)
    check(obj['ci95'][1],hi)

def validate_masks(logs,ks):
    observed = {}
    for ci,(L,p) in enumerate((l,p) for l in (1,3,2,4) for p in (.05,.10)):
        ch = ('iid' if L==1 else f'GE{L}')+'_'+str(round(100*p))
        total = lost = 0
        assert len(logs[ch])==len(ks)
        for bid,(log,k) in enumerate(zip(logs[ch],ks)):
            assert log['k']==k and len(log['draws'])==8
            rng = np.random.default_rng([20261228,bid,ci])
            for row in log['draws']:
                mask = np.unpackbits(np.frombuffer(bytes.fromhex(row),dtype=np.uint8))
                prev = False
                for j,u in enumerate(rng.random(k+5)):
                    prob = p if not j or L==1 else (1-1/L if prev else p/(1-p)/L)
                    prev = u<prob
                    assert prev==mask[j]
                lost += int(mask[:k].sum())
                total += k
        observed[ch] = lost/total
    return observed

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--raw_dir',required=True)
    cli.add_argument('--manifest',required=True)
    cli.add_argument('--split',choices=['preflight','dev','holdout'],default='dev')
    args = cli.parse_args()
    raw = safe(args.raw_dir)
    split = args.split
    public = Path(__file__).resolve().parent
    folder = raw if split=='preflight' else public
    lock = folder/('preflight_lock.json' if split=='preflight' else 'calibration_lock.json')
    result = load(folder/(split+'_summary.json'))
    meta = result['meta']
    assert meta==load(raw/(split+'_meta.json'))
    assert digest(lock)==meta['lock_sha256']==load(raw/(split+'_lock_receipt.json'))['sha256']
    assert meta['code']==load(lock)['code']
    for name,h in meta['code'].items():
        assert digest(public/name)==h
    assert meta['seed']==20261228 and meta['draws']==8 and meta['bootstrap']==10000
    assert meta['manifest_sha256']==digest(args.manifest)==load(lock)['manifest_sha256']
    manifest = load(args.manifest)
    assert digest(manifest['train_conllu_path'])==meta['train_sha256']==manifest['train_conllu_sha256']
    path = raw/(split+'_per_doc.jsonl')
    assert digest(path)==meta['raw_sha256']
    docs = list(map(json.loads,path.read_bytes().splitlines()))
    n = len(docs)
    assert n==meta['doc_count']==len({d['doc_id'] for d in docs})
    if split!='holdout':
        target = manifest['dev_eval_docs'] if split=='dev' else manifest['dev_cal_docs'][:8]
        assert n==(318 if split=='dev' else 8)
        assert [t['doc_id'] for t in target]==[d['doc_id'] for d in docs]
        assert all(d['span'][1]-d['span'][0]==t['utf8_bytes']+1 for d,t in zip(docs,target))
        if split=='dev':
            assert digest(manifest['dev_conllu_path'])==meta['eval_sha256']==manifest['dev_conllu_sha256']
    assert [d['span'][0] for d in docs]==[0]+[d['span'][1] for d in docs[:-1]]
    length = docs[-1]['span'][1]
    packets = (length+59)//60
    ks = [min(104,packets-i) for i in range(0,packets,104)]
    audit = result['capacity']
    assert audit==load(raw/(split+'_capacity.json'))
    assert audit['utf8_bytes']==length and audit['source_bytes']==packets*64
    assert audit['source_packets']==packets and audit['padding']==packets*60-length
    logpath = raw/(split+'_masks.json')
    assert digest(logpath)==meta['mask_sha256']
    observed = validate_masks(load(logpath),ks)
    rng = np.random.default_rng(20261228)
    W = np.concatenate([np.ones((1,n)),rng.multinomial(n,[1/n]*n,10000)])
    for g,o in result['stage_A'].items():
        x = np.array([d['A'].get(g,[[0]*4]*4) for d in docs])
        pairs = x[:,0,:2].sum(1)
        if not pairs.sum():
            assert o is None
            continue
        assert o['pairs']==int(pairs.sum()) and o['clusters']==np.count_nonzero(pairs)
        total = W@pairs
        for name,index in [('posterior',0),('MAP',2)]:
            gaps = []
            for j,prior in enumerate(('A0_Uniform','A1_Unigram','A2_Context5gram','A3_ShuffledContext')):
                f,r = x[:,j,index:index+2].T
                assert np.allclose(f+r,pairs,rtol=0,atol=1e-10)
                if j==0:
                    assert np.array_equal(f,r)
                s = o[name][prior]
                check(s['forward'],f.sum()/total[0])
                check(s['reverse'],r.sum()/total[0])
                gaps.append(f-r)
                compare(s['D_text'],W@gaps[-1],total)
            compare(o[name]['D_ctx'],W@(gaps[2]-gaps[1]),total)
    for kind,gate in result['gates'].items():
        if gate is None:
            assert result['stage_A']['pooled'] is None
            continue
        a = result['stage_A']
        pos = [c for c in ('NUM','PROPN','NEG') if a[c] and
               a[c][kind]['A2_Context5gram']['D_text']['estimate']>0]
        d = a['pooled'][kind]['A2_Context5gram']['D_text']['ci95']
        c = a['pooled'][kind]['D_ctx']['ci95']
        assert gate==dict(D_pass=d[0]>=.05,excess_pass=c[0]>=.03,positive=pos,
                          joint_pass=d[0]>=.05 and c[0]>=.03 and len(pos)>=2,
                          D_equivalent=min(d)>=-.02 and max(d)<=.02,
                          excess_equivalent=min(c)>=-.02 and max(c)<=.02)
    groups = meta['group_order']
    m = len(groups)
    den = W@np.array([d['targets']+[d['words']] for d in docs])*8
    for i,g in enumerate(groups):
        assert den[0,i]==8*audit['targets'][g]['tokens']
    cases = ['0/0']+[f'{b}/{a}' for b in (1,2,5) for a in range(1,10)]
    assert set(result['stage_B'])=={f'{c}/{k}' for c in observed for k in cases}
    contrasts = {}
    for ch in observed:
        keys = [ch+'/'+k for k in cases]
        v = np.array([[d['B'][key] for key in keys] for d in docs])
        assert np.all(v>=0) and np.all(v[:,:,m:2*m]<=v[:,:,:m])
        assert np.all(v[:,:,:m]<=8*np.array([d['targets'] for d in docs])[:,None,:])
        for i,g in enumerate(groups+['WER_general']):
            nums = W@v[:,:,i if i<m else -1]
            if g in ('all','R','OOV','low'):
                for b in (1,2,5):
                    for arm,control in ((3,1),(5,1),(6,1),(5,3),(6,3),(8,7)):
                        first,second = (f'{b}/{a}' for a in (arm,control))
                        if not nums[0,0]:
                            continue
                        diff = nums[:,cases.index(second)]-nums[:,cases.index(first)]
                        values = diff[nums[:,0]>0]/nums[nums[:,0]>0,0]
                        q = result['stage_B']
                        check(values[0],q[ch+'/'+first][g]['Q']['estimate']-
                              q[ch+'/'+second][g]['Q']['estimate'])
                        assert np.allclose(diff,W@(v[:,cases.index(second),i]-
                                                  v[:,cases.index(first),i]),rtol=0,atol=0)
                        contrasts[f'{ch}/{b}/{g}/T{arm}-T{control}'] = dict(
                            delta_Q=values[0],ci95=np.quantile(values[1:],[.025,.975]).tolist())
            if i<m:
                active = W@v[:,:,i+m]
            for j,key in enumerate(keys):
                s = result['stage_B'][key]
                if i==m:
                    compare(s[g],nums[:,j],den[:,i])
                    bill = meta['wire'][cases[j]]
                    b = int(cases[j].split('/')[0])
                    extra = sum(math.floor(k*b/100) for k in ks)
                    assert bill['extra_packets']==extra
                    check(s['wire_overhead'],extra/packets)
                    check(s['encode_cpu_ms'],bill['encode_ns']/1e6)
                    check(s['decode_cpu_ms'],meta['decode_ns_8'][key]/8000000)
                else:
                    compare(s[g]['FER'],nums[:,j],den[:,i])
                    compare(s[g]['active'],active[:,j],den[:,i])
                    compare(s[g]['Q'],nums[:,j],nums[:,0],True)
    e = max(errors)
    assert e<1e-12,e
    report = dict(E_max=e,comparisons=len(errors),documents=n,split=split,
                  observed_source_loss=observed,summary_sha256=digest(folder/(split+'_summary.json')))
    safe(folder/(split+'_paired.json')).write_text(json.dumps(contrasts,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,indent=2))
    safe(folder/(split+'_verification.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
