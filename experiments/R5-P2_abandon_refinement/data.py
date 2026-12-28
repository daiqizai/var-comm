import seal
from seal import read, digest, FILES, TABLES
import csv, json, re, io, os, itertools
import numpy as np
HASHES=['0ba028aecd00721ce05de19977d93907321d10f49d560691dc9dfedb34f846be',
        'eae61c364bf82c4333b01c52dbf161fcc6212a69f0cedaa2b6ad18c1336204d6',
        '79612f007ed746e63ccf30cd6a9fe0f74fca64115f976e66d026042b8fe6d42e',
        '27c2f679a7ca7808648291a1f23ba955504984340d09cd7bd1d5c8d505fa0559']
RATES={'chartqa':[(2,4),(1,2),(2,3)], 'celeba':[(2,4),(1,3),(2,3),(3,4)], 'clinc':[(3,6),(2,5)]}
PA=list(itertools.permutations(range(3)))
PF=list(itertools.permutations(range(4)))
ATTR=['Smiling','Mouth_Slightly_Open','Big_Lips','Black_Hair','Blond_Hair','Wavy_Hair','Bangs','High_Cheekbones','Narrow_Eyes']
def get(i):
    b=read(FILES[i])
    assert digest(b)==HASHES[i]
    return b

def numeric(x):
    x=x.strip().replace('−','-')
    if re.fullmatch(r'[-+]?\d{1,3}(,\d{3})+(\.\d+)?',x): x=x.replace(',','')
    try: v=float(x.rstrip('%'))
    except ValueError: return np.nan
    return v if np.isfinite(v) else np.nan

def charts(meta):
    manifest=json.loads(get(0))
    assert len(set(x['file'] for x in manifest))==len(manifest)==1056
    rows=[]; multi=[]; anymulti=0; yearmulti=0
    with open('chartqa_filter.csv','w') as out:
        w=csv.writer(out)
        w.writerow(['file','column_0based','n_valid_cols','aligned_multicol','year_headers'])
        for item in manifest:
            name=item['file']
            assert re.fullmatch('[^/]+[.]csv',name)
            path=TABLES+name
            assert not os.path.islink(path)
            seal.allow.add(path)
            raw=read(path)
            assert digest(raw)==item['sha256']
            head,*body=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
            cols=np.array([[numeric(r[j]) if j<len(r) else np.nan for r in body] for j in range(len(head))])
            valid=np.flatnonzero(np.isfinite(cols).sum(axis=1)>=4)
            aligned=False; years=False
            if len(valid):
                v=cols[valid[0]]
                vals=v[np.isfinite(v)][:4]
                p=tuple(np.argsort(-vals,kind='stable'))
                rank=PA.index(tuple(i-(i>p[0]) for i in p[1:]))
                denom=np.abs(vals).max()
                rows.append((name,p[0],rank,np.ptp(vals)/denom if denom else 0,PF.index(p)))
                if len(valid)>=2:
                    anymulti+=1
                    last=cols[valid[-1]]
                    idx=np.flatnonzero(np.isfinite(v+last))[:4]
                    years=all(re.fullmatch(r'(?:19|20)\d\d',head[j].strip()) for j in valid[[0,-1]])
                    if len(idx)==4:
                        aligned=True; yearmulti+=years
                        growth=last[idx]-v[idx]
                        multi.append((name,np.argmax(v[idx]),PF.index(tuple(np.argsort(-growth,kind='stable')))))
            w.writerow([name,valid[0] if len(valid) else '',len(valid),aligned,years])
    meta['chartqa']=dict(total=len(manifest),kept=len(rows),dropped=len(manifest)-len(rows),
                         multiple_valid=anymulti,aligned=len(multi),aligned_year_headers=yearmulti)
    ids,a,rank,spread,full=map(np.array,zip(*rows))
    folds=split(len(a))
    yield 'chartqa',ids,folds,a,rank,4,12,spread
    yield 'chartqa_nested',ids,folds,a,full,4,24,None
    if anymulti>=200:
        ids,a,b=map(np.array,zip(*multi))
        yield 'chartqa_growth',ids,split(len(a)),a,b,4,24,None

def split(n):
    return np.random.default_rng(512052).permutation(n)%5

def faces(meta):
    import pyarrow.parquet as pq
    raw=io.BytesIO(get(1))
    schema=pq.read_schema(raw)
    t=pq.read_table(raw,columns=ATTR,use_threads=False)
    assert t.num_rows==2451
    meta['celeba']=dict(n=len(t),columns=schema.names,celeb_id='celeb_id' in schema.names)
    def pack(ix):
        z=np.zeros(len(t),int)
        for j in ix:
            x=t[ATTR[j]].to_numpy()
            assert set(x)<={0,1,-1}
            z=z*2+(x>0)
        return z
    ids=np.arange(len(t))
    yield 'celeba',ids,split(len(t)),pack(range(3)),pack(range(3,7)),8,16,None
    yield 'celeba_nested',ids,split(len(t)),pack([0,1]),pack([0,1,7,8]),4,16,None

def clinc(meta):
    dev=json.loads(get(2)); tr=json.loads(get(3))
    rows=[x for x in dev if x['intent']!='oos']
    vocab=sorted(set(x['intent'] for x in rows))
    assert len(tr)==15044 and len(dev)==3100 and len(rows)==3000 and len(vocab)==150
    assert set(vocab)<=set(x['intent'] for x in tr)
    b=np.array([vocab.index(x['intent']) for x in rows])
    assert (np.bincount(b)==20).all()
    f=np.empty(len(b),int)
    rng=np.random.default_rng(512052)
    for j in range(150): f[b==j]=rng.permutation(20)%5
    meta['clinc']=dict(n=len(rows),excluded_oos=100,train_schema=list(tr[0]),dev_schema=list(dev[0]),
                       domain='balanced orbit representative, sorted intents in blocks of 15',vocab=vocab)
    yield 'clinc',np.array([x['id'] for x in rows]),f,b//15,b,10,150,None

def scores(task,loss,M,N):
    if loss=='exact': return np.eye(M),np.eye(N)
    def ham(x):
        v=np.array(x)
        return (v[:,None,:]==v[None,:,:]).mean(axis=2)
    def bits(k): return [[int(z) for z in f'{i:0{(k-1).bit_length()}b}'] for i in range(k)]
    if task=='celeba': return ham(bits(M)),ham(bits(N))
    assert task=='chartqa'
    rank=[[p.index(i)<p.index(j) for i,j in ((0,1),(0,2),(1,2))] for p in PA for _ in range(2)]
    bins=[[i%2] for i in range(12)]
    if loss=='kendall': return np.eye(4),.5*(ham(rank)+ham(bins))
    assert loss=='hamming'
    return ham(bits(4)),ham(np.c_[rank,bins])
