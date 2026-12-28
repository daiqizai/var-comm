"""Read only the nine protocol sessions. Supports a complete outer or a complete inner UCI archive.
A growing outer archive can also be consumed through the last protocol member. Every decoded
member must be complete, pass its CRC and match its own pinned SHA-256 if supplied."""
from pathlib import Path
import csv,struct,zlib,os,io,hashlib,sys,time
import numpy as np
R=Path(__file__).resolve().parent
E=R/'evidence';E.mkdir(exist_ok=True)
ids=np.array([1,2,3,4,5,6,7,9,10,11,12,13,16,17,18,19,20,24])
def members(path,watch):
    with path.open('rb') as f:
        def take(n):
            while path.stat().st_size < f.tell()+n:
                if not watch:raise ValueError('incomplete protocol archive')
                time.sleep(5)
            v=f.read(n);assert len(v)==n
            return v
        seen=set()
        while len(seen)<9:
            head=struct.unpack('<4sHHHHHIIIHH',take(30))
            assert head[0]==b'PK\x03\x04' and head[2]&9==0
            crc,n,b,name_n,extra=head[6:]
            fn=take(name_n).decode();take(extra)
            if fn=='PAMAP2_Dataset.zip':
                assert head[3]==0;continue
            if not fn.startswith('PAMAP2_Dataset/Protocol/'):
                take(n);continue
            p=int(Path(fn).stem.removeprefix('subject'))
            assert p not in seen and p in range(101,110)
            block=take(n);assert head[3]==8
            u=zlib.decompress(block,-15)
            assert len(u)==b and zlib.crc32(u)==crc
            del block
            seen.add(p)
            yield p,u,fn
            del u
def parse(p,v):
    # UCI columns numbered from 1. 39-41 ankle, 5-7 hand, 22-24 chest.
    a=np.loadtxt(io.BytesIO(v),usecols=(0,1,38,39,40,4,5,6,21,22,23),dtype='f8')
    t=a[:,0];labels=a[:,1].astype('i8')
    assert (a[:,1]==labels).all() and np.isin(labels,np.r_[0,ids]).all()
    assert np.isfinite(t).all()
    delta=np.diff(t);cut=np.r_[True,(delta<=0)|(delta>.015)]
    src=a[:,2:8].copy();chest=a[:,8:11];n=len(a);filled=[]
    for start in [0,3]:
        value=src[:,start:start+3];ok=np.isfinite(value).all(1)
        j=np.arange(n)
        prev=np.maximum.accumulate(np.where(ok,j,-1))
        mask=(~ok)&(prev>=np.maximum.accumulate(j*cut))&(j-prev<=10)&(prev>=0)
        value[~ok]=np.nan;value[mask]=value[prev[mask]]
        filled.append(int(mask.sum()))
    good=np.isfinite(src).all(1)
    begins=np.flatnonzero(good & (cut|np.r_[True,~good[:-1]]))
    ends=np.flatnonzero(good & (np.r_[cut[1:],True]|np.r_[~good[1:],True]))+1
    assert len(begins)==len(ends) and int((ends-begins).sum())==int(good.sum())
    rows=[];bad=0;short=0
    for idx,(l,e) in enumerate(zip(begins,ends)):
        k=np.arange(l+39,e,20)
        if not len(k):short+=1;continue
        ix=k[:,None]-np.arange(39,-1,-1)
        raw=src[ix];target=np.linalg.norm(chest[ix],axis=2).std(1)
        feats=np.c_[raw.mean(1),np.linalg.norm(raw.reshape(len(ix),40,2,3),axis=-1).std(1)]
        y=np.where(labels[k]>0,np.searchsorted(ids,labels[k]),-1)
        bad+=int((~np.isfinite(target)).sum())
        rows.append(np.c_[np.full(len(k),p),np.full(len(k),p*1000000+idx),k,t[k],y,feats,target])
    u=np.vstack(rows)
    assert np.isfinite(u[:,:-1]).all()
    audit=dict(person=p,rows=n,cut=int(cut.sum()-1),invalid_ankle=int((~np.isfinite(a[:,2:5]).all(1)).sum()),
               invalid_arm=int((~np.isfinite(a[:,5:8]).all(1)).sum()),ffill_ankle=filled[0],ffill_arm=filled[1],
               dropped=int((~good).sum()),segments=len(begins),short=short,ticks=len(u),missing_target=bad,
               missing_label=int((u[:,4]<0).sum()),dt_min=round(float(delta.min()),7),dt_max=round(float(delta.max()),7))
    return u,audit
def main(path,watch=False):
    allrows=[];audit=[];proof=[]
    for p,b,name in members(path,watch):
        h=hashlib.sha256(b).hexdigest()
        u,s=parse(p,b);del b
        proof.append(h+'  '+name+'\n')
        allrows.append(u);audit.append(s)
        print(p,s,h,flush=True)
    dest=E/'input.sha256'
    if dest.exists():assert dest.read_text()==''.join(proof)
    dest.write_text(''.join(proof))
    v=np.vstack(allrows)
    assert np.all(np.diff(v[:,0])>=0)
    np.savez_compressed(E/'series.npz',person=v[:,0].astype('i8'),seq=v[:,1].astype('i8'),tick=v[:,2].astype('i8'),
             stamp=v[:,3],label=v[:,4].astype('i8'),features=v[:,5:13],target=v[:,13])
    with (E/'participants.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
    print('Extracted',len(v),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else R/'raw/outer.zip','--watch' in sys.argv)
