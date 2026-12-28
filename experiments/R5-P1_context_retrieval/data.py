import io
import numpy as np
from PIL import Image


def read(z):
    return np.array(Image.open(io.BytesIO(z['bytes'])))


def grid(a,n):
    h,w=a.shape
    rows=8 if n==64 else 4
    cols=n//rows
    return (a.reshape(2,h//2,2,w//2).transpose(0,2,1,3)
            .reshape(4,rows,h//2//rows,cols,w//2//cols).sum((2,4)).reshape(4,n))


def luminance(rgb):
    return rgb.astype(np.int32) @ np.array([299,587,114],dtype=np.int32)


def descriptor(gray,n):
    g=grid(gray,n)
    return (n*g>g.sum(1,keepdims=True)).astype('uint8')


def extract(table,key,spec,sanity):
    rows=[]
    levels={n:[] for n in spec['n']}
    edges=[]
    parents={}
    shapes=[]
    densities=[]
    for i,item in enumerate(table.to_pylist() if not sanity else table.slice(0,2).to_pylist()):
        names=['imageA','imageB','label'] if key=='levir' else ['image1','image2','mask']
        a,b,z=[read(item[k]) for k in names]
        assert a.shape==b.shape and a.shape[:2]==z.shape and z.min()>=0 and z.max()<=(255 if key=='levir' else 1)
        h,w=z.shape
        densities.append((z>(127 if key=="levir" else 0)).mean())
        shapes.append((h,w))
        step=256 if key=='levir' else spec['oscd_tile']
        if key=='levir':
            paths=[item[k]['path'].split('.')[0] for k in names]
            assert len(set(paths))==1 and h==w==256
            parent,j=paths[0].rsplit('_',1)
            parents.setdefault(parent,[]).append((i//16,int(j)))
            gray=luminance(a)/1000
            edges.append((int(j),gray[0],gray[-1],gray[:,0],gray[:,-1],gray.mean()))
        for y in range(0,h-step+1,step):
            for x in range(0,w-step+1,step):
                window=np.s_[y:y+step,x:x+step]
                old=luminance(a[window])
                now=luminance(b[window])
                label=z[window]>(127 if key=='levir' else 0)
                group=i//16 if key=='levir' else i
                rows.append((i,group,parent if key=='levir' else str(i),y,x,label.mean()))
                for n in levels:
                    levels[n].append((descriptor(old,n),descriptor(now,n),grid(label,n)))
    meta=dict(sizes=shapes if key=='oscd' else shapes[0],tiles=len(rows),tile_side=step,
              covered_fraction=len(rows)*step**2/sum(h*w for h,w in shapes))
    if key=="oscd":
        meta["full_city_change_fractions"]=densities
    if not sanity and key=='levir':
        assert len(parents)==64 and all(sorted(v)==[(i,j) for j in range(16)]
                                        for i,v in enumerate(parents.values()))
        e=[sorted(edges[j:j+16],key=lambda v:v[0]) for j in range(0,1024,16)]
        def borders(shift,swap):
            errs=[]
            for i,block in enumerate(e):
                for j,v in enumerate(block):
                    for off,src,dst in [(1,4,3),(4,2,1)]:
                        if (off==1 and j%4==3) or (off==4 and j>=12):
                            continue
                        other=e[(i+shift)%64][j+off]
                        errs.append(np.abs(v[6-src if swap else src]-other[4-dst if swap else dst]).mean())
            return np.mean(errs)
        means=np.array([row[-1] for row in edges])
        diff=np.abs(np.diff(means))
        between=np.arange(1,1024)%16==0
        meta.update(verified_parents=len(e),within_intensity_gap=diff[~between].mean(),
                    across_intensity_gap=diff[between].mean(),row_major_border=borders(0,False),
                    column_major_border=borders(0,True),next_parent_border=borders(1,True))
    return rows,levels,meta


def rough(v):
    n=v.shape[-1]
    g=v.reshape(len(v),4,8 if n==64 else 4,-1)
    return np.concatenate([(g[:,:,1:]!=g[:,:,:-1]).reshape(len(v),-1),
                           (g[:,:,:,1:]!=g[:,:,:,:-1]).reshape(len(v),-1)],1).mean(1)


def lengths(d,y,train):
    n=d.shape[-1]
    cols=4 if n==16 else 8
    # Within-quadrant causal grid. Sentinel 2 at top/left edges.
    def neighbor(a,k):
        b=np.roll(a,k,axis=-1)
        b[...,np.arange(n)%cols==0 if k==1 else np.arange(n)<k]=2
        return b
    ctx=y.astype(int)
    for k in (1,cols):
        for a in (y,d):
            ctx=ctx*3+neighbor(a,k)
    hist=np.bincount((2*ctx[train]+d[train]).ravel(),minlength=324).reshape(-1,2)+.5
    p=hist[:,1]/hist.sum(1)
    return -np.log2(np.where(d,p[ctx],1-p[ctx])).mean(2)
