"""UCI Daily and Sports Activities. Keep acquisitions strictly separate."""
from pathlib import Path
import numpy as np,sys,zipfile,csv,hashlib
def main(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(9807)
    h=hashlib.sha256()
    with src.open('rb') as f:
        while chunk:=f.read(2**20):h.update(chunk)
    audit=[];data=[];jump=[]
    with zipfile.ZipFile(src) as z:
        valid=[s for s in z.namelist() if s.endswith('.txt') and s.startswith('data/')]
        assert len(valid)==9120 and len(set(valid))==9120
        for p in range(1,9):
            for a in range(1,20):
                v=[]
                for i in range(1,61):
                    key=f'data/a{a:02d}/p{p}/s{i:02d}.txt'
                    m=np.fromstring(z.read(key).decode().strip().replace('\r','').replace('\n',','),sep=',')
                    assert m.size==125*45 and np.isfinite(m).all()
                    v.append(m.reshape(125,45)[:,[27,28,29,9,10,11,0,1,2]])
                v=np.stack(v);u=v[:,:,:6];shuf=u[rng.permutation(60)]
                E=lambda x:np.linalg.norm(x,axis=-1).ravel()
                j=[E(np.diff(u,axis=1)),E(u[1:,0]-u[:-1,-1]),E(shuf[1:,0]-shuf[:-1,-1])]
                jump.append(j)
                med=[np.median(t) for t in j]
                audit.append((p,a,*med))
                k=np.arange(9,7500,5);ix=k[:,None]-np.arange(9,-1,-1)
                data9=v.reshape(7500,9)[ix];x=data9[:,:,:6]
                cols=np.c_[x.mean(1),np.linalg.norm(x.reshape(len(k),10,2,3),axis=-1).std(1)]
                target=np.linalg.norm(data9[:,:,6:],axis=-1).std(1)
                data.append(np.c_[np.full(len(k),p),np.full(len(k),100*p+a),k,np.full(len(k),a-1),cols,target])
            print('read',p,flush=True)
    b=np.vstack(data)
    assert b.shape==(227848,13) and np.isfinite(b).all()
    d={k:b[:,i].astype('i8') for i,k in enumerate(('person','seq','tick','label'))}
    np.savez_compressed(dest/'series.npz',**d,features=b[:,4:12],target=b[:,-1])
    with (dest/'jumps.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['person','activity','within','boundary','shuffled'])
        w.writerows(audit)
        pooled=[np.median(np.concatenate(k)) for k in zip(*jump)]
        w.writerow(['all','all',*pooled])
    (dest/'input.sha256').write_text(h.hexdigest()+'  dsads.zip\n')
    print(b.shape,pooled,h.hexdigest())
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
