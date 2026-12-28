"""External diagnostic, never used by the Stage B gates."""
import guard
import hashlib
import json
import time
from itertools import combinations
from functools import lru_cache
from collections import defaultdict
import numpy as np
from common import KEYS, dump, save
from filesystem import GorillaFileSystem, parse, repairs

WIDTHS = (2,4,8)
METHODS = ('E','S','P')


def load():
    with open(guard.MANIFEST) as f:
        manifest = json.load(f)
    with open(guard.DATA,'rb') as f:
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest()==manifest['dev_only_jsonl_sha256']
    rows = list(map(json.loads,raw.splitlines()))
    assert len(rows)==manifest['session_count']==120
    assert sorted(r['id'] for r in rows)==sorted(manifest['session_ids'])
    assert len(set(r['cfg_hash'] for r in rows))==manifest['unique_clusters']==115
    fs = [r for r in rows if 'GorillaFileSystem' in r['involved_classes']]
    assert len(fs)==manifest['fs_session_count']==31
    return manifest,fs


def encode(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':')).encode()


@lru_cache(maxsize=8192)
def slot(call):
    data = encode(call)
    assert len(data)<=510
    return len(data).to_bytes(2,'big') + data.ljust(510,b'\0')


@lru_cache(maxsize=8192)
def parity(call):
    # Bytewise XOR of fixed slots, then CRC-8 projection. Linear over GF(2).
    r = 0
    for x in slot(call):
        r ^= x
        for _ in range(8):
            r = ((r<<1) ^ (7 if r & 128 else 0)) & 255
    return r


def tags(domain,key):
    return [hashlib.blake2b(key,person=domain,key=k,digest_size=1).digest()[0] for k in KEYS]


def syndrome(seq):
    s = 0
    for c in seq:
        s ^= parity(c)
    return [s]


def map_scores(labels,tag_array,received,true_id,k):
    result = []
    for b in WIDTHS:
        scores = []
        for j,t in enumerate(received):
            match = ((tag_array[:,j] ^ t) & ((1<<b)-1))==0
            counts = np.bincount(labels[match],minlength=k)
            if true_id<0 or not counts[true_id] or counts[true_id]!=counts.max():
                scores.append(0.)
            else:
                scores.append(1./(counts==counts.max()).sum())
        result.append(float(np.mean(scores)))
    return result


def frame(fs,received,truth,true_state,true_returns):
    true_out = (true_state,true_returns[-1])
    true_full = (true_state,true_returns)
    keys,strict = {},{}
    strict_labels,strict_tags = [],[]
    labels,syntax,linear,execution = [],[],[],[]
    supported = False
    for seq,state,returns in repairs(fs,received):
        supported |= seq==truth
        key = (state,returns[-1])
        full = (state,returns)
        if full not in strict:
            strict[full] = len(strict)
            strict_tags.append(tags(b'all-returns',encode(full)))
        strict_labels.append(strict[full])
        if key not in keys:
            keys[key] = len(keys)
            execution.append(tags(b'outcome',encode(key)))
        labels.append(keys[key])
        syntax.append(tags(b'syntax',encode(seq)))
        linear.append(syndrome(seq))
    n,k = len(labels),len(keys)
    labels = np.asarray(labels,dtype=int)
    tid = keys.get(true_out,-1)
    counts = np.bincount(labels)
    # exp(H(program | outcome)), uniform over valid repairs.
    effective = float(np.exp(np.average(np.log(counts),weights=counts))) if n else 0.
    row = dict(valid=n,outcomes=k,support=int(supported),outcome_support=int(tid>=0),
               ratio=n/k if k else 0.,effective=effective,all_returns=n/len(strict) if n else 0.,
               true_count=int(counts[tid]) if tid>=0 else 0,
               multi_mass=float(counts[counts>1].sum()/n) if n else 0.)
    sid = strict.get(true_full,-1)
    row['strict_true_count'] = strict_labels.count(sid)
    row['true_multi'] = int(row['true_count']>=2)
    row['strict_true_multi'] = int(row['strict_true_count']>=2)
    strict_labels = np.array(strict_labels,dtype=int)
    for arm,table,sent in zip(METHODS,(
            np.asarray(execution,dtype='u1').reshape(-1,16)[labels],
            np.asarray(syntax,dtype='u1').reshape(-1,16),
            np.asarray(linear,dtype='u1').reshape(-1,1)),
            (tags(b'outcome',encode(true_out)),tags(b'syntax',encode(truth)),syndrome(truth))):
        for b,v in zip(WIDTHS,map_scores(labels,table,sent,tid,k)):
            row[arm+str(b)] = v
        if arm=='E':
            table = np.asarray(strict_tags,dtype='u1').reshape(-1,16)[strict_labels]
            sent = tags(b'all-returns',encode(true_full))
        for b,v in zip(WIDTHS,map_scores(strict_labels,table,sent,sid,len(strict))):
            row['strict_'+arm+str(b)] = v
    return row


def aggregate(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['cluster'],r['session'],r['erased']].append(r)
    rows = []
    for (cluster,session,d),rs in groups.items():
        fields = list(rs[0])[list(rs[0]).index('valid'):]
        row = dict(cluster=cluster,session=session,erased=d,length=rs[0]['length'],
                   masks=len(rs),empty=sum(v['valid']==0 for v in rs))
        row.update({k:float(np.mean([v[k] for v in rs])) for k in fields})
        rows.append(row)
    save('stage_c_per_session',rows)
    clusters = sorted({r['cluster'] for r in rows})
    rng = np.random.default_rng(912003)
    idx = rng.integers(len(clusters),size=(19999,len(clusters)))
    summary = {}
    for d in (1,2):
        values = {}
        for k in fields:
            values[k] = np.array([np.mean([r[k] for r in rows if r['cluster']==g and r['erased']==d])
                                  for g in clusters])
        cell = {k:float(np.mean(v)) for k,v in values.items()}
        cell['masks'] = sum(r['masks'] for r in rows if r['erased']==d)
        cell['empty'] = sum(r['empty'] for r in rows if r['erased']==d)
        cell['paired_pp'] = {}
        for b in WIDTHS:
            for a in ('S','P'):
                v = 100*(values['E'+str(b)]-values[a+str(b)])
                cell['paired_pp'][f'E-{a}_{b}'] = [float(v.mean()),*np.quantile(v[idx].mean(1),[.025,.975])]
        summary[d] = cell
    return len(clusters),summary


def run():
    start = time.monotonic()
    manifest,rows = load()
    records,excluded = [],[]
    for r in rows:
        fs = GorillaFileSystem(r['initial_config']['GorillaFileSystem'])
        seq = tuple(c for turn in r['ground_truth'] for raw in turn if (c:=parse(raw)))
        check = fs.clone()
        returns = []
        for c in seq:
            slot(c)
            returns.append(check.call(c))
        if len(seq)<3:
            excluded.append(r['id'])
            continue
        for d in (1,2):
            for holes in combinations(range(len(seq)),d):
                received = tuple(None if i in holes else c for i,c in enumerate(seq))
                scores = frame(fs,received,seq,check.state(),tuple(returns))
                records.append(dict(session=r['id'],cluster=r['cfg_hash'],length=len(seq),
                                    erased=d,positions=' '.join(map(str,holes)),**scores))
        print(r['id'],len(seq),len(records),round(time.monotonic()-start,2),flush=True)
    save('stage_c_frames',records)
    nc,summary = aggregate(records)
    dump('stage_c_bfcl_summary',dict(sha256=manifest['dev_only_jsonl_sha256'],sessions=120,
         fs_sessions=len(rows),excluded=excluded,eligible=len(rows)-len(excluded),clusters=nc,
         frames=len(records),valid_repairs=sum(r['valid'] for r in records),slot_bits=4096,
         tag_bits=WIDTHS,feedback=0,metadata=0,bootstrap_seed=912003,bootstrap_draws=19999,
         by_erasure=summary,seconds=time.monotonic()-start))


if __name__=='__main__':
    run()
