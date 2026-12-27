#!/usr/bin/env python3
import argparse, json, os, sys, time, math
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
from language import SEED, LM, documents, sha, align, stage_a, tune_receiver
from wire import (K,P,SIZE,CHANNELS,ARMS,BUDGETS,features,encode,receive,infer,
                  masks,sources,count)
from audit import GROUPS,capacity,groups,touches

def guard(path,confirm=False):
    p = Path(path)
    for q in (p,p.absolute()):
        if not confirm and any(s in str(q).casefold() for s in ('holdout_locked','ud-test')):
            raise ValueError('Locked path rejected')
    if not confirm and any(s in str(p.resolve()).casefold() for s in ('holdout_locked','ud-test')):
        raise ValueError('Locked path rejected')
    return p

def load_file(m,split,confirm=False):
    data = guard(m[split+'_conllu_path'],confirm).read_bytes()
    if sha(data)!=m[split+'_conllu_sha256']:
        raise ValueError('input SHA-256 mismatch')
    return data

def dump(path,obj,exclusive=False):
    with path.open('x' if exclusive else 'w') as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')

def fingerprint():
    return {name:sha(Path(__file__).with_name(name).read_bytes())
            for name in ('run_exp4.py','wire.py','language.py','audit.py','report.py')}

def tune(lm,docs):
    data,_,tokens = align(docs,lm,False)
    feats = features(lm,data)
    rx = tune_receiver(lm,tokens)
    scores = Counter()
    # Calibration objective uses surface-only feedback on rare regex matches.
    for bid,ft in enumerate(feats):
        buf = data[bid*SIZE:(bid+1)*SIZE]
        src = sources(bid,buf)
        targets = [(i*P+t,i*P+t+len(x)) for i,t,x,s,f in ft
                   if f and s>=-math.log2(2*lm.unk)]
        if not targets:
            continue
        for b in BUDGETS:
            r = count(len(src),b)
            for arm in range(2,7):
                for wt in ((2,10,30,80) if arm>=5 else (0,)):
                    key = (b,arm,wt)
                    scores[key] += 0
                    if not r:
                        continue
                    extra = encode(src,ft,arm,r,wt)
                    for ch in list(CHANNELS)[:4]:
                        for loss in masks(bid,len(src),ch):
                            got = transmit(src,extra,loss,arm)
                            scores[key] += sum(got[a:z]==buf[a:z] for a,z in targets)
    selected = {}
    for b in BUDGETS:
        sub = {k:v for k,v in scores.items() if k[0]==b}
        best = {a:max((k for k in sub if k[1]==a),key=sub.get,default=(b,a,10))
                for a in range(2,7)}
        chosen = max(range(2,7),key=lambda a:scores[best[a]])
        selected[str(b)] = dict(best=chosen,packet=best[5][2],compact=best[6][2])
    return dict(rx=rx,weights=selected,calibration_scores={'/'.join(map(str,k)):v for k,v in scores.items()})

def transmit(src,extra,loss,arm):
    return receive([x for i,x in enumerate(src) if not loss[i]],
                   [x for i,x in enumerate(extra,len(src)) if not loss[i]],arm)

def packetize(lm,data,tokens,lock,fs):
    slots = touches(tokens)
    enc = {}
    tick = time.process_time_ns
    start = tick()
    src = [sources(bid,data[bid*SIZE:(bid+1)*SIZE]) for bid in range(len(fs))]
    elapsed = tick()-start
    assert len(src)<=256 and b''.join(p[4:4+p[3]] for s in src for p in s)==data
    assert all(len(p)==64 for s in src for p in s)
    for b,arms in [(0,[0])]+[(b,range(1,10)) for b in BUDGETS]:
        for arm in arms:
            conf = lock['weights'].get(str(b),{})
            codec = {7:1,8:conf.get('best')}.get(arm,arm)
            start = tick()
            if codec in (3,4,5,6):
                feat = features(lm,data)
            else:
                feat = fs
            weight = conf.get('compact' if codec==6 else 'packet',0)
            ex = []
            for bid,s in enumerate(src):
                oracle = [len(slots.get(bid*K+i,())) for i in range(len(s))] if codec==9 else None
                ex.append(encode(s,feat[bid],codec,count(len(s),b),weight,oracle))
            dur = tick()-start+elapsed
            for s,e in zip(src,ex):
                assert len(e)==count(len(s),b) and all(len(p)==64 for p in e)
            enc[f'{b}/{arm}'] = (codec,ex,arm in (7,8),dur)
    return src,enc

def distance(ref,hyp):
    # Myers bit-vector unit-cost Levenshtein.
    if ref==hyp:
        return 0
    if not ref:
        return len(hyp)
    m = len(ref)
    eq = {}
    for i,w in enumerate(ref):
        eq[w] = eq.get(w,0)|(1<<i)
    high,score,pos,neg = 1<<(m-1),m,-1,0
    for w in hyp:
        x = eq.get(w,0)|neg
        d = (((x&pos)+pos)^pos)|x
        plus = neg|~(d|pos)
        minus = pos&d
        score += bool(plus&high)-bool(minus&high)
        plus,minus = (plus<<1)|1,minus<<1
        pos,neg = minus|~(plus|d),plus&d
    return score

def layout(tokens,n):
    membership,rows = [],[]
    for d,_,a,b,_,st,cats,_ in tokens:
        if cats:
            for g in groups(st,cats):
                membership.append((len(rows),d*len(GROUPS)+GROUPS.index(g)))
            rows.append((a,b))
    idx,flat = np.array(membership,dtype=int).T
    starts,ends = np.array(rows).T
    def aggregate(v):
        return np.bincount(flat[v[idx]],minlength=n*len(GROUPS)).reshape(n,-1)
    return starts,ends,aggregate,aggregate(np.ones(len(rows),bool))

def channel(ch):
    lm,data,spans,tokens,src,enc,lock = STATE
    n = len(spans)
    a,z,agg,_ = layout(tokens,n)
    ref = np.frombuffer(data,np.uint8)
    words = [data[x:y].split() for x,y in spans]
    @lru_cache(maxsize=4096)
    def edits(d,x):
        return distance(words[d],x.split())
    all_masks = [masks(bid,len(s),ch) for bid,s in enumerate(src)]
    result = {}
    for key,(codec,ex,cal,_) in enc.items():
        rx = lock['rx']
        mix,t = (rx['unigram_mix'],rx['abstain']) if cal else (0.,0.)
        counters = np.zeros((n,2*len(GROUPS)+1),dtype=np.int64)
        ns = 0
        for j in range(8):
            start = time.process_time_ns()
            got = b''.join(transmit(s,e,m[j],codec) for s,e,m in zip(src,ex,all_masks))
            out,active = infer(lm,got,mix,t)
            ns += time.process_time_ns()-start
            # Only offline scoring uses reference spans and total length.
            wrong = np.cumsum(np.frombuffer(out,np.uint8,count=len(data))!=ref,dtype=np.int32)
            wrong = np.insert(wrong,0,0)
            guess = np.insert(np.cumsum(np.frombuffer(active,np.uint8),dtype=np.int32),0,0)
            err = wrong[z]>wrong[a]
            counters[:,:len(GROUPS)] += agg(err)
            counters[:,len(GROUPS):-1] += agg(err & (guess[z]>guess[a]))
            for d,(x,y) in enumerate(spans):
                if wrong[x]!=wrong[y]:
                    counters[d,-1] += edits(d,out[x:y])
        result[ch+'/'+key] = (counters,ns)
    log = [dict(k=len(s),draws=[np.packbits(row).tobytes().hex() for row in mat])
           for s,mat in zip(src,all_masks)]
    return result,log

def execute(lm,docs,lock,raw,public,prefix,workers,info):
    global STATE
    from report import summarize
    data,spans,tokens = align(docs,lm,True)
    assert b'\0' not in data
    fs = features(lm,data)
    print('Auditing capacity before encoding',flush=True)
    audit = capacity(data,tokens,fs)
    dump(raw/(prefix+'_capacity.json'),audit)
    a,pools = stage_a(lm,tokens,len(docs))
    src,enc = packetize(lm,data,tokens,lock,fs)
    _,_,_,tot = layout(tokens,len(docs))
    rows = [dict(doc_id=d[0],span=list(spans[i]),words=len(d[1].split()),
                 targets=tot[i].tolist(),A=a[i],B={}) for i,d in enumerate(docs)]
    STATE = lm,data,spans,tokens,src,enc,lock
    timings,logs = {},{}
    print('Running paired channels',flush=True)
    if workers>1:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        pool = ProcessPoolExecutor(max_workers=min(8,workers),mp_context=multiprocessing.get_context('fork'))
        outputs = pool.map(channel,CHANNELS)
    else:
        outputs = map(channel,CHANNELS)
    for ch,(res,log) in zip(CHANNELS,outputs):
        logs[ch] = log
        for key,(mat,ns) in res.items():
            timings[key] = ns
            for row,v in zip(rows,mat.tolist()):
                row['B'][key] = v
        print('Completed',ch,flush=True)
    if workers>1:
        pool.shutdown()
    dump(raw/(prefix+'_masks.json'),logs)
    dest = raw/(prefix+'_per_doc.jsonl')
    with dest.open('w') as f:
        for row in rows:
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    timing = {key:dict(encode_ns=t,extra_packets=sum(map(len,ex)),codec=codec)
              for key,(codec,ex,_,t) in enc.items()}
    meta = dict(**info,doc_count=len(docs),seed=SEED,draws=8,bootstrap=10000,
                K_src=K,group_order=GROUPS,arm_order=ARMS,channels=CHANNELS,
                pool_types=pools,wire=timing,decode_ns_8=timings,
                raw_sha256=sha(dest.read_bytes()),mask_sha256=sha((raw/(prefix+'_masks.json')).read_bytes()))
    dump(raw/(prefix+'_meta.json'),meta)
    summary = summarize(rows,meta,audit)
    dump(public/(prefix+'_summary.json'),summary)
    print('Finished',prefix,summary['gates'],flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--raw_dir',required=True)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--eval_split',choices=['dev','holdout'],default='dev')
    parser.add_argument('--holdout_manifest')
    parser.add_argument('--lock_file')
    parser.add_argument('--allow_holdout_confirm',action='store_true')
    parser.add_argument('--holdout_confirm',action='store_true')
    args = parser.parse_args()
    confirm = args.eval_split=='holdout'
    if confirm:
        if not (args.allow_holdout_confirm and args.holdout_confirm and args.holdout_manifest
                and args.lock_file and not args.preflight):
            parser.error('Stage 5 requires both confirmation flags, manifest and lock')
    elif any((args.holdout_manifest,args.holdout_confirm,args.allow_holdout_confirm,args.lock_file)):
        parser.error('Confirmation options are Stage 5 only')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        parser.error('CPU-only execution requires empty CUDA_VISIBLE_DEVICES')
    public = guard(Path(__file__).resolve().parent)
    raw = guard(args.raw_dir)
    assert raw.is_dir() and raw.resolve()!=public
    manifest = guard(args.manifest).read_bytes()
    m = json.loads(manifest)
    assert m['experiment']=='R004-EXP4' and m['dataset']=='UD-English-EWT'
    train = load_file(m,'train')
    assert len(m['lm_train_docs'])==440 and len(m['dev_cal_docs'])==100
    train_ids = [v['doc_id'] for v in m['lm_train_docs']+m['dev_cal_docs']]
    assert len(set(train_ids))==540
    lm = LM(documents(train,m['lm_train_docs']))
    prefix = 'holdout' if confirm else 'preflight' if args.preflight else 'dev'
    path = guard(args.lock_file) if confirm else (raw/'preflight_lock.json' if args.preflight else public/'calibration_lock.json')
    frozen = dict(manifest_sha256=sha(manifest),train_sha256=sha(train),code=fingerprint(),
                  seed=SEED,K_src=K,fit_docs=440,cal_docs=8 if args.preflight else 100)
    if confirm or path.exists():
        lock = json.loads(path.read_bytes())
        assert all(lock[k]==v for k,v in frozen.items())
    else:
        cal = documents(train,m['dev_cal_docs'][:frozen['cal_docs']])
        lock = dict(**frozen,**tune(lm,cal))
        dump(path,lock,True)
    digest = sha(path.read_bytes())
    dump(raw/(prefix+'_lock_receipt.json'),dict(sha256=digest))
    print('Frozen lock SHA-256',digest,flush=True)
    if confirm:
        prior = json.loads((public/'dev_summary.json').read_bytes())
        assert prior['meta']['lock_sha256']==digest
        hm = json.loads(guard(args.holdout_manifest,True).read_bytes())
        key = 'test' if 'test_conllu_path' in hm else 'holdout'
        subset = next(hm[k] for k in ('holdout_docs','test_docs','holdout_eval_docs','test_eval_docs') if k in hm)
        dump(public/'stage5_started.json',dict(lock_sha256=digest),True)
        blob = load_file(hm,key,True)
    elif args.preflight:
        subset = m['dev_cal_docs'][:8]
        blob = train
    else:
        subset = m['dev_eval_docs']
        assert len(subset)==318
        blob = load_file(m,'dev')
    ids = [v['doc_id'] for v in subset]
    assert len(set(ids))==len(ids)
    if not args.preflight:
        assert not set(ids).intersection(train_ids)
    info = dict(split=prefix,lock_sha256=digest,eval_sha256=sha(blob),
                train_sha256=sha(train),manifest_sha256=sha(manifest),code=fingerprint())
    execute(lm,documents(blob,subset,True),lock,raw,raw if args.preflight else public,prefix,args.workers,info)
    assert sha(path.read_bytes())==digest

if __name__=='__main__':
    main()
