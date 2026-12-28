import guard
import io
from dataclasses import dataclass
from PIL import Image
import numpy as np

DIGESTS = dict(fit='f72318830d55691901ca2df46ec2e8a411bdb48d6591f696bba510a4b290972f',
               dev='d619cad29e91cba8db1193124abbdb695003706a65a58bc96a9ac4ccca86d9b0',
               usc='742323d9b2cfd7215d075f0192fcf35039366355c0a6339fbcc427489248e1dd')


def records(key):
    raw = guard.FILES[key].read_bytes()
    assert guard.sha(raw) == DIGESTS[key]
    rows = guard.json.loads(raw)['canonical_32_physical_textures' if key=='usc' else 'records']
    if key=='usc':
        assert {r['stem'] for r in rows} == {f'1.{k}.{i:02d}' for k,n in
            [(3,13),(4,12),(5,7)] for i in range(1,n+1)}
    assert len({r['sha256'] for r in rows}) == len(rows) == (32 if key=='usc' else 128)
    return rows


@dataclass
class Population:
    x: np.ndarray
    t: np.ndarray
    g: np.ndarray
    ids: list
    total: int

    def __post_init__(self):
        self.count = np.bincount(self.g, minlength=len(self.ids))
        assert self.count.min() > 0 and len(set(self.ids)) == len(self.ids)
        self.w = 1./(len(self.ids)*self.count[self.g])
        self.u = np.column_stack([np.cos(self.t),np.sin(self.t)])
        self.v = np.column_stack([np.cos(2*self.t),np.sin(2*self.t)])
        self.norm = np.einsum('ij,ij->i',self.x,self.x)/256

    def half(self):
        n = len(self.ids)//2
        i = self.g<n
        return Population(self.x[i],self.t[i],self.g[i],self.ids[:n],self.total)


def extract(key, thresholds=None):
    chunks, ids = [], []
    for j,row in enumerate(records(key)):
        data = guard.Path(row['path']).read_bytes()
        assert guard.sha(data)==row['sha256']
        with Image.open(io.BytesIO(data)) as img:
            assert img.size == (row['width'], row['height'])
            y = np.asarray(img.convert('L'),dtype=float)/255
        ids.append(row.get('base_texture_group',row.get('filename')))
        h,w = np.array(y.shape)//16
        p = y[:16*h,:16*w].reshape(h,16,w,16).transpose(0,2,1,3).reshape(-1,16,16)
        dy,dx = np.gradient(p,axis=(1,2))
        a,b,c = [q.mean((1,2)) for q in (dx*dx,dy*dy,dx*dy)]
        t = (.5*np.arctan2(2*c,a-b))%np.pi
        coh = np.hypot(a-b,2*c)/np.maximum(a+b,1e-30)
        x = p.reshape(-1,256)
        chunks.append((x-x.mean(1,keepdims=True),t,np.full(len(t),j),a+b,coh))
    x,t,g,e,h = map(np.concatenate,zip(*chunks))
    if thresholds is None:
        assert key=='fit'
        thresholds = [np.quantile(e,.10),np.quantile(h,.35)]
    keep = (e>thresholds[0]) & (h>thresholds[1])
    pop = Population(x[keep],t[keep],g[keep],ids,len(x))
    print(key,len(x),len(pop.t),pop.count.min(),thresholds,flush=True)
    return pop, thresholds
